"""Regenerate every result: MiniGrad vs PyTorch on MNIST, accuracy and speed.

    python scripts/run_all.py                  # the full experiment
    python scripts/run_all.py --estimate-only  # only print how long it would take
    python scripts/run_all.py --quick          # 1 epoch, 1 seed: checks the pipeline works

Steps
1. Calibrate: time 100 training batches and one test evaluation for every
   (framework, network, thread setting), and print an estimate of the total run time.
2. Record the machine and software versions in results/env.json.
3. Timing runs: for each framework, network and thread setting (1 thread, and the
   default thread count), train 1 warm-up epoch plus 3 timed epochs (seed 0). The
   reported time per epoch is the median of the timed epochs, measured with
   time.perf_counter around the training pass. CSVs go to results/timing/.
4. Accuracy runs: train each framework and network for 10 epochs with seeds 0, 1, 2
   at the default thread count. Per-epoch CSVs go to results/runs/.
5. Write results/summary.csv and results/summary.md, and draw three figures into
   docs/figures/: loss_curves.png, test_accuracy.png and time_per_epoch.png.
6. Refresh the README's generated blocks with scripts/make_tables.py (not in --quick mode).

Every training run is a subprocess, so its thread limits (OMP_NUM_THREADS,
MKL_NUM_THREADS, OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS, plus
torch.set_num_threads for PyTorch) are in place before NumPy or torch is imported.
For the default thread count those variables are removed, so each library picks its own.
Runs are sequential: two at once would compete for the same cores.

Hyperparameters are the spec's: lr 0.1, momentum 0.9, batch size 64. Both frameworks
start from identical weights and see identical batches (see scripts/torch_baseline.py).
"""

import argparse
import csv
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"

ARCHS = {"784-128-10": [128], "784-256-128-10": [256, 128]}
FRAMEWORKS = {"minigrad": ("MiniGrad", "train_mnist.py"), "pytorch": ("PyTorch", "torch_baseline.py")}
THREAD_SETTINGS = ("1", "default")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
HYPER = {"lr": 0.1, "momentum": 0.9, "batch_size": 64}
N_TRAIN = 60_000
BATCHES_PER_EPOCH = math.ceil(N_TRAIN / HYPER["batch_size"])
CALIBRATION_BATCHES = 100
BENCHMARK_PREFIX = "BENCHMARK "  # must match train_mnist.py


# ---------------------------------------------------------------- subprocesses

def child_env(threads):
    """The environment for a training subprocess: thread limits set, or all removed."""
    env = os.environ.copy()
    for var in THREAD_VARS:
        env.pop(var, None)
        if threads != "default":
            env[var] = threads
    env["PYTHONUNBUFFERED"] = "1"
    return env


def command(framework, arch, threads, *extra):
    """The command line for one training subprocess."""
    cmd = [sys.executable, str(SCRIPTS / FRAMEWORKS[framework][1]), "--hidden", *map(str, ARCHS[arch]),
           "--lr", str(HYPER["lr"]), "--momentum", str(HYPER["momentum"]),
           "--batch-size", str(HYPER["batch_size"]), *extra]
    if framework == "pytorch" and threads != "default":
        cmd += ["--threads", threads]
    return cmd


@dataclass
class Job:
    """One training subprocess: what to train, with how many threads, and where to save it."""

    kind: str  # "timing" or "accuracy"
    framework: str
    arch: str
    threads: str
    seed: int
    epochs: int
    out: Path

    def describe(self):
        """A one-line label for progress output."""
        what = f"seed {self.seed}" if self.kind == "accuracy" else "timing"
        threads = "1 thread" if self.threads == "1" else "default threads"
        return f"{FRAMEWORKS[self.framework][0]:8s} {self.arch:15s} {what:7s} {threads:15s} {plural(self.epochs, 'epoch')}"


def plan(args):
    """Every training run, in the order they will run: timing runs first, then accuracy runs."""
    jobs = []
    # Timing first, while the machine is cool, and with the frameworks alternating so
    # neither gets a systematically warmer machine.
    for arch in ARCHS:
        for threads in THREAD_SETTINGS:
            for fw in FRAMEWORKS:
                label = "1thread" if threads == "1" else "default"
                jobs.append(Job("timing", fw, arch, threads, 0, args.warmup + args.timed,
                                args.results / "timing" / f"{fw}_{arch}_{label}.csv"))
    for arch in ARCHS:
        for seed in args.seeds:
            for fw in FRAMEWORKS:
                jobs.append(Job("accuracy", fw, arch, "default", seed, args.epochs,
                                args.results / "runs" / f"{fw}_{arch}_seed{seed}.csv"))
    return jobs


def calibrate():
    """Time each configuration briefly; return {(fw, arch, threads): (batch_s, eval_s, startup_s)}."""
    costs = {}
    for arch in ARCHS:
        for threads in THREAD_SETTINGS:
            for fw in FRAMEWORKS:
                start = time.perf_counter()
                proc = subprocess.run(
                    command(fw, arch, threads, "--seed", "0", "--benchmark-batches", str(CALIBRATION_BATCHES)),
                    env=child_env(threads), cwd=ROOT, capture_output=True, text=True)
                wall = time.perf_counter() - start
                if proc.returncode != 0:
                    sys.exit(f"Calibration of {fw} {arch} ({threads} threads) failed:\n{proc.stdout}{proc.stderr}")
                line = next(l for l in proc.stdout.splitlines() if l.startswith(BENCHMARK_PREFIX))
                b = json.loads(line[len(BENCHMARK_PREFIX):])
                # Start-up (imports, loading MNIST) is what the child spent outside the timed parts.
                timed = (CALIBRATION_BATCHES + 5) * b["batch_seconds"] + b["eval_seconds"]
                costs[fw, arch, threads] = (b["batch_seconds"], b["eval_seconds"], max(wall - timed, 0.0))
                print(f"  {FRAMEWORKS[fw][0]:8s} {arch:15s} {threads:>7s} threads: "
                      f"{b['batch_seconds'] * 1e3:6.2f} ms/batch -> ~{b['batch_seconds'] * BATCHES_PER_EPOCH:5.1f} s/epoch",
                      flush=True)
    return costs


def estimate(job, costs):
    """Predicted seconds for a job: start-up plus per-epoch training and evaluation."""
    batch, evaluation, startup = costs[job.framework, job.arch, job.threads]
    return startup + job.epochs * (BATCHES_PER_EPOCH * batch + evaluation)


def plural(n, word):
    """'1 epoch', '3 epochs'."""
    return f"{n} {word}" + ("" if n == 1 else "s")


def fmt_duration(seconds):
    """Seconds as '7m 51s' or '1h 02m 03s'."""
    seconds = round(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


# ---------------------------------------------------------------- environment

def cpu_name():
    """The processor's marketing name, read from the OS (falls back to platform.processor())."""
    try:
        system = platform.system()
        if system == "Windows":
            import winreg
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        if system == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def ram_bytes():
    """Total physical memory in bytes, or None if the OS will not say."""
    try:
        system = platform.system()
        if system == "Windows":
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                """The MEMORYSTATUSEX struct that GlobalMemoryStatusEx fills in."""

                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys
        if system == "Darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                      capture_output=True, text=True, check=True).stdout)
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception:
        return None


def git(*args):
    """Output of a git command in the repo, or None if git fails."""
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def env_info():
    """Collected in a child with the default thread environment, so the defaults are real."""
    import matplotlib
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT))
    import minigrad

    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        blas = {k: blas.get(k) for k in ("name", "version", "openblas configuration") if blas.get(k)}
    except Exception:
        blas = None
    ram = ram_bytes()
    return {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {
            "processor": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "ram_gb": round(ram / 2**30, 1) if ram else None,
            "os": platform.platform(),
            "architecture": platform.machine(),
        },
        "software": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "numpy": np.__version__,
            "numpy_blas": blas,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
            "minigrad": minigrad.__version__,
        },
        "threads": {
            "torch_default_intra_op": torch.get_num_threads(),
            "torch_default_inter_op": torch.get_num_interop_threads(),
            "numpy_default": "library default (no thread variables set)",
            "limited_runs_set": {var: "1" for var in THREAD_VARS} | {"torch.set_num_threads": 1},
        },
        "git": {
            "commit": git("rev-parse", "HEAD"),
            "uncommitted_changes_to_tracked_files": bool(git("status", "--porcelain", "--untracked-files=no")),
        },
    }


def record_env(path):
    """Write env.json (collected in a default-thread child) and return it as a dict."""
    proc = subprocess.run([sys.executable, __file__, "--env-info"], env=child_env("default"),
                          cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"Could not record the environment:\n{proc.stderr}")
    info = json.loads(proc.stdout)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2) + "\n")
    m, s = info["machine"], info["software"]
    print(f"{m['processor']}, {m['logical_cpus']} logical CPUs, {m['ram_gb']} GB RAM; Python {s['python']}, "
          f"NumPy {s['numpy']}, PyTorch {s['torch']} ({info['threads']['torch_default_intra_op']} default threads)")
    return info


# ---------------------------------------------------------------- summary

def read_rows(path):
    """A per-epoch CSV as a list of dicts of floats."""
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def summarise(jobs, warmup):
    """One row per (framework, network)."""
    rows = []
    for arch in ARCHS:
        for fw in FRAMEWORKS:
            runs = [read_rows(j.out) for j in jobs
                    if j.kind == "accuracy" and j.framework == fw and j.arch == arch]
            accs = [r[-1]["test_accuracy"] for r in runs]
            losses = [r[-1]["train_loss"] for r in runs]
            row = {"framework": FRAMEWORKS[fw][0], "architecture": arch, "seeds": len(runs),
                   "epochs": int(runs[0][-1]["epoch"]),
                   "test_accuracy_mean": statistics.mean(accs),
                   "test_accuracy_std": statistics.stdev(accs) if len(accs) > 1 else float("nan"),
                   "final_train_loss_mean": statistics.mean(losses)}
            for threads in THREAD_SETTINGS:
                job = next(j for j in jobs if j.kind == "timing" and j.framework == fw
                           and j.arch == arch and j.threads == threads)
                timed = [r["epoch_seconds"] for r in read_rows(job.out)[warmup:]]
                key = "seconds_per_epoch_1_thread" if threads == "1" else "seconds_per_epoch_default_threads"
                row[key] = statistics.median(timed)
            row["timed_epochs"] = len(timed)
            rows.append(row)
    return rows


def write_summary(rows, info, args, wall_seconds):
    """Write summary.csv and summary.md."""
    with open(args.results / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    from make_tables import results_table, slowdown_table  # the README's tables use the same code

    m, s, t = info["machine"], info["software"], info["threads"]
    lines = [
        "# Results",
        "",
        "Generated by `scripts/run_all.py`" + (" in **--quick mode: not real results**" if args.quick else "")
        + f" on {info['recorded_utc'][:10]}. Do not edit by hand.",
        "",
        *results_table(rows),
        "",
        "MiniGrad's time per epoch relative to PyTorch's (how many times slower):",
        "",
        *slowdown_table(rows),
    ]
    seeds = ", ".join(map(str, args.seeds))
    lines += [
        "",
        "## How these numbers were made",
        "",
        f"- MNIST, {plural(args.epochs, 'epoch')}, batch size {HYPER['batch_size']}, SGD with learning rate {HYPER['lr']} "
        f"and momentum {HYPER['momentum']}, He initialisation, float32.",
        "- Both frameworks start from identical weights and see identical batches in the same order.",
        f"- Test accuracy: after the last epoch, mean ± sample standard deviation over seeds {seeds}. "
        "Final train loss: mean over the last epoch's batches, averaged over seeds.",
        f"- Time per epoch: median of {plural(args.timed, 'timed epoch')} after "
        f"{plural(args.warmup, 'warm-up epoch')}, seed 0, "
        "timed with `time.perf_counter` around the training pass (shuffle, forward, backward, update); "
        "evaluation is not included.",
        f"- 1 thread: {', '.join(THREAD_VARS)} = 1 before Python starts, and `torch.set_num_threads(1)`. "
        f"Default threads: those variables unset; PyTorch used {t['torch_default_intra_op']} threads, "
        "NumPy's BLAS its own default.",
        f"- Machine: {m['processor']}, {m['logical_cpus']} logical CPUs, {m['ram_gb']} GB RAM, {m['os']}.",
        f"- Software: Python {s['python']}, NumPy {s['numpy']}"
        + (f" ({s['numpy_blas']['name']} {s['numpy_blas'].get('version', '')})".rstrip() if s["numpy_blas"] else "")
        + f", PyTorch {s['torch']}. Full details in `results/env.json`.",
        f"- Total wall time of the run: {fmt_duration(wall_seconds)}.",
        "",
    ]
    (args.results / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- figures

COLORS = {"minigrad": "#257de0", "pytorch": "#f47230"}  # categorical slots 1 and 2
STYLES = {"minigrad": dict(linestyle="-", marker="o"), "pytorch": dict(linestyle="--", marker="s")}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def figure_style():
    """Set matplotlib's non-interactive backend and house style; return pyplot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "lines.linewidth": 2, "lines.markersize": 5,
    })
    return plt


def per_epoch(jobs, fw, arch, column):
    """Epoch numbers and one list of column values per seed."""
    runs = [read_rows(j.out) for j in jobs if j.kind == "accuracy" and j.framework == fw and j.arch == arch]
    epochs = [int(r["epoch"]) for r in runs[0]]
    values = [[r[column] for r in run] for run in runs]
    return epochs, values


def draw_curves(plt, jobs, column, path, ylabel, title, scale=1.0, log=False, target=None):
    """One panel per network: each seed faintly, the mean of seeds boldly, per framework."""
    fig, axes = plt.subplots(1, len(ARCHS), figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, arch in zip(axes, ARCHS):
        for fw, (label, _) in FRAMEWORKS.items():
            epochs, values = per_epoch(jobs, fw, arch, column)
            columns = list(zip(*values))
            mean = [scale * statistics.mean(c) for c in columns]
            for run in values:  # each seed, faint, so spread is visible
                ax.plot(epochs, [scale * v for v in run], color=COLORS[fw], linewidth=1, alpha=0.3,
                        linestyle=STYLES[fw]["linestyle"])
            ax.plot(epochs, mean, color=COLORS[fw], label=f"{label} (mean of {plural(len(values), 'seed')})",
                    markeredgecolor="white", markeredgewidth=1, **STYLES[fw])
        if target is not None and arch == "784-128-10":
            ax.axhline(target, color=TEXT_2, linewidth=1, linestyle=":")
            ax.annotate(f"{target:g}% target", (1, target), xycoords=("axes fraction", "data"),
                        xytext=(-4, 4), textcoords="offset points", ha="right", color=TEXT_2, fontsize=9)
        ax.set_title(f"MLP {arch}", loc="left")
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        if log:
            from matplotlib.ticker import FuncFormatter
            ax.set_yscale("log")
            plain = FuncFormatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(plain)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_timing(plt, rows, info, path):
    """Grouped bars of median seconds per epoch: one panel per thread setting."""
    labels = {"1": "1 thread",
              "default": f"Default threads (PyTorch {info['threads']['torch_default_intra_op']}, NumPy: BLAS default)"}
    keys = {"1": "seconds_per_epoch_1_thread", "default": "seconds_per_epoch_default_threads"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    width = 0.38
    for ax, threads in zip(axes, THREAD_SETTINGS):
        for k, (fw, (label, _)) in enumerate(FRAMEWORKS.items()):
            xs = [i + (k - 0.5) * (width + 0.02) for i in range(len(ARCHS))]
            ys = [next(r for r in rows if r["architecture"] == a and r["framework"] == label)[keys[threads]]
                  for a in ARCHS]
            bars = ax.bar(xs, ys, width=width, color=COLORS[fw], label=label, zorder=2)
            ax.bar_label(bars, labels=[f"{y:.2f} s" for y in ys], padding=3, color=TEXT, fontsize=9)
        ax.set_xticks(range(len(ARCHS)), [f"MLP {a}" for a in ARCHS])
        ax.set_title(labels[threads], loc="left")
        ax.margins(y=0.12)
    axes[0].set_ylabel("Seconds per epoch (median)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Training time per epoch on CPU (lower is better)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_figures(jobs, rows, info, figures_dir):
    """Draw loss_curves.png, test_accuracy.png and time_per_epoch.png."""
    plt = figure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    draw_curves(plt, jobs, "train_loss", figures_dir / "loss_curves.png", "Mean training loss per epoch (log scale)",
                "Training loss: MiniGrad vs PyTorch (same initial weights, same batches)", log=True)
    draw_curves(plt, jobs, "test_accuracy", figures_dir / "test_accuracy.png", "Test accuracy (%)",
                "Test accuracy after each epoch", scale=100, target=97)
    draw_timing(plt, rows, info, figures_dir / "time_per_epoch.png")


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    """Command-line options; --quick overrides epochs, seeds, warm-up and timed epochs."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=10, help="epochs per accuracy run (default 10)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds for accuracy runs (default 0 1 2)")
    p.add_argument("--warmup", type=int, default=1, help="untimed warm-up epochs per timing run (default 1)")
    p.add_argument("--timed", type=int, default=3, help="timed epochs per timing run (default 3)")
    p.add_argument("--quick", action="store_true",
                   help="smoke test: 1 epoch, seed 0, timing runs of 1 epoch with no warm-up")
    p.add_argument("--estimate-only", action="store_true", help="calibrate, print the estimate, and stop")
    p.add_argument("--results", type=Path, default=RESULTS, help="results directory (default results/)")
    p.add_argument("--figures", type=Path, default=FIGURES, help="figures directory (default docs/figures/)")
    p.add_argument("--env-info", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.quick:
        args.epochs, args.seeds, args.warmup, args.timed = 1, [0], 0, 1
    if args.timed < 1 or args.epochs < 1 or args.warmup < 0:
        p.error("--epochs and --timed must be at least 1, --warmup at least 0")
    return args


def main(argv=None):
    """Calibrate, estimate, run every job, then write the summaries and figures."""
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # summary.md contains ±; Windows consoles default to cp1252
    if args.env_info:
        print(json.dumps(env_info()))
        return

    jobs = plan(args)
    print(f"Calibrating ({CALIBRATION_BATCHES} batches per configuration, {BATCHES_PER_EPOCH} batches per epoch)...",
          flush=True)
    start = time.perf_counter()
    costs = calibrate()
    print(f"Calibration took {fmt_duration(time.perf_counter() - start)}.\n")

    estimates = [estimate(j, costs) for j in jobs]
    total = sum(estimates)
    for kind in ("timing", "accuracy"):
        group = [e for j, e in zip(jobs, estimates) if j.kind == kind]
        print(f"  {len(group):2d} {kind} runs: ~{fmt_duration(sum(group))}")
    print(f"Estimated run time from here: ~{fmt_duration(total)} "
          f"(expect the real time to be up to about 20% longer as the machine warms up)."
          + ("\n--quick: 1 epoch, 1 seed. These results are only a check that the pipeline works." if args.quick else ""),
          flush=True)
    if args.estimate_only:
        return

    print()
    start = time.perf_counter()
    info = record_env(args.results / "env.json")
    for k, (job, est) in enumerate(zip(jobs, estimates), 1):
        print(f"\n[{k}/{len(jobs)}] {job.describe()}  (est. {fmt_duration(est)}, "
              f"elapsed {fmt_duration(time.perf_counter() - start)})", flush=True)
        job.out.parent.mkdir(parents=True, exist_ok=True)
        cmd = command(job.framework, job.arch, job.threads,
                      "--seed", str(job.seed), "--epochs", str(job.epochs), "--out", str(job.out))
        if subprocess.run(cmd, env=child_env(job.threads), cwd=ROOT).returncode != 0:
            sys.exit(f"Run failed: {' '.join(cmd)}")

    rows = summarise(jobs, args.warmup)
    wall = time.perf_counter() - start
    write_summary(rows, info, args, wall)
    draw_figures(jobs, rows, info, args.figures)
    print(f"\nDone in {fmt_duration(wall)} (estimated {fmt_duration(total)}).")
    print(f"Wrote {args.results / 'env.json'}, {args.results / 'summary.csv'}, {args.results / 'summary.md'},")
    print(f"      per-epoch CSVs in {args.results / 'runs'} and {args.results / 'timing'},")
    print(f"      figures in {args.figures}.\n")
    print((args.results / "summary.md").read_text(encoding="utf-8"))
    if not args.quick and args.results.resolve() == RESULTS.resolve():
        from make_tables import main as update_readme
        update_readme([])  # the README's tables, findings and machine details


if __name__ == "__main__":
    main()
