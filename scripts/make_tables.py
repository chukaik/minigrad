"""Write the README's results tables and machine details from the results files.

    python scripts/make_tables.py          # rewrite the generated blocks in README.md
    python scripts/make_tables.py --check  # exit 1 if README.md is out of date

Reads results/summary.csv, results/env.json and the wall time in results/summary.md,
all written by scripts/run_all.py (which calls this script when it finishes).
Only the text between these markers in README.md is replaced:

    <!-- BEGIN GENERATED: name -->
    <!-- END GENERATED: name -->

for name in results, findings and machine. Everything else in the README is
hand-written and left alone. run_all.py renders summary.md's tables with the same
functions, so the two files always agree.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
README = ROOT / "README.md"

TARGET_ACCURACY = 0.97  # the spec's success criterion for the 784-128-10 network
TARGET_ARCH = "784-128-10"


# ---------------------------------------------------------------- shared with run_all.py

def accuracy_cell(row):
    """Test accuracy in percent as '97.72 ± 0.17' (no spread for a single seed)."""
    std = row["test_accuracy_std"]
    return f"{100 * row['test_accuracy_mean']:.2f}" + ("" if math.isnan(std) else f" ± {100 * std:.2f}")


def results_table(rows):
    """The main table: accuracy, loss and seconds per epoch for each framework and network."""
    lines = ["| Framework | Network | Test accuracy (%) | Final train loss | s/epoch, 1 thread | s/epoch, default threads |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['framework']} | {r['architecture']} | {accuracy_cell(r)} | "
                     f"{r['final_train_loss_mean']:.4f} | {r['seconds_per_epoch_1_thread']:.2f} | "
                     f"{r['seconds_per_epoch_default_threads']:.2f} |")
    return lines


def slowdowns(rows):
    """{network: (1-thread ratio, default-threads ratio)} of MiniGrad's time over PyTorch's."""
    out = {}
    for arch in dict.fromkeys(r["architecture"] for r in rows):
        mg, pt = (next(r for r in rows if r["architecture"] == arch and r["framework"] == fw)
                  for fw in ("MiniGrad", "PyTorch"))
        out[arch] = tuple(mg[k] / pt[k] for k in ("seconds_per_epoch_1_thread", "seconds_per_epoch_default_threads"))
    return out


def slowdown_table(rows):
    """How many times longer MiniGrad takes per epoch than PyTorch."""
    lines = ["| Network | 1 thread | default threads |", "|---|---|---|"]
    for arch, (one, default) in slowdowns(rows).items():
        lines.append(f"| {arch} | {one:.1f}x | {default:.1f}x |")
    return lines


# ---------------------------------------------------------------- reading the results

def load_rows(path=RESULTS / "summary.csv"):
    """summary.csv with numeric columns as numbers (an empty std becomes NaN)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("framework", "architecture"):
                r[k] = float(v) if v not in ("", "nan") else float("nan")
    return rows


def load_wall_time(path=RESULTS / "summary.md"):
    """The 'Total wall time of the run' that run_all.py wrote into summary.md."""
    match = re.search(r"Total wall time of the run: ([^.\n]+)\.", path.read_text(encoding="utf-8"))
    if not match:
        sys.exit(f"No 'Total wall time of the run' line in {path}")
    return match.group(1)


def check_not_quick(path=RESULTS / "summary.md"):
    """Refuse to publish smoke-test numbers."""
    if "--quick mode" in path.read_text(encoding="utf-8"):
        sys.exit(f"{path} comes from a --quick run; run the full experiment before updating the README.")


# ---------------------------------------------------------------- the README blocks

def results_block(rows, hyper):
    """Setup line, the main table and the slowdown table."""
    seeds = int(rows[0]["seeds"])
    return [
        f"MNIST, {int(rows[0]['epochs'])} epochs, batch size {hyper['batch_size']}, SGD with learning rate "
        f"{hyper['lr']} and momentum {hyper['momentum']}. Test accuracy is after the last epoch, as mean ± "
        f"sample standard deviation over {seeds} seeds. Time per epoch is the median of "
        f"{int(rows[0]['timed_epochs'])} timed epochs after a warm-up epoch, training pass only.",
        "",
        *results_table(rows),
        "",
        "MiniGrad's time per epoch divided by PyTorch's:",
        "",
        *slowdown_table(rows),
    ]


def findings_block(rows):
    """The headline facts, worded from the numbers so they cannot go stale."""
    def get(fw, arch):
        return next(r for r in rows if r["framework"] == fw and r["architecture"] == arch)

    archs = list(dict.fromkeys(r["architecture"] for r in rows))
    lines = []

    mg = get("MiniGrad", TARGET_ARCH)
    met = mg["test_accuracy_mean"] >= TARGET_ACCURACY
    lines.append(f"- MiniGrad's {TARGET_ARCH} network reaches {accuracy_cell(mg)}% test accuracy, "
                 f"{'meeting' if met else 'short of'} the {100 * TARGET_ACCURACY:g}% target in the spec.")

    gaps = []
    for arch in archs:
        m, p = get("MiniGrad", arch), get("PyTorch", arch)
        gap = 100 * (m["test_accuracy_mean"] - p["test_accuracy_mean"])
        smaller = abs(gap) < 100 * min(m["test_accuracy_std"], p["test_accuracy_std"])
        gaps.append((arch, gap, smaller))
    detail = "; ".join(f"{gap:+.2f} points on {arch}" for arch, gap, _ in gaps)
    if all(s for *_, s in gaps):
        verdict = "each smaller than either framework's standard deviation across seeds"
    else:
        verdict = "not all smaller than the standard deviation across seeds"
    lines.append(f"- MiniGrad's accuracy minus PyTorch's: {detail} ({verdict}).")

    ratios = slowdowns(rows)
    one = [r[0] for r in ratios.values()]
    default = [r[1] for r in ratios.values()]
    lines.append(f"- MiniGrad takes {min(one):.1f}x to {max(one):.1f}x as long as PyTorch per epoch with 1 thread, "
                 f"and {min(default):.1f}x to {max(default):.1f}x with the default thread count.")

    slower = [a for a in archs if get("MiniGrad", a)["seconds_per_epoch_default_threads"]
              > get("MiniGrad", a)["seconds_per_epoch_1_thread"]]
    if slower:
        pairs = "; ".join(f"{get('MiniGrad', a)['seconds_per_epoch_default_threads']:.2f} s against "
                          f"{get('MiniGrad', a)['seconds_per_epoch_1_thread']:.2f} s on {a}" for a in slower)
        lines.append(f"- MiniGrad is slower with the default thread count than with 1 thread ({pairs}); "
                     "see Limitations.")
    return lines


def machine_block(info, wall_time):
    """Processor, memory, OS and versions from env.json."""
    m, s, t = info["machine"], info["software"], info["threads"]
    blas = s.get("numpy_blas") or {}
    blas = f" with {blas['name']} {blas.get('version', '')}".rstrip() if blas.get("name") else ""
    return [
        f"- Processor: {m['processor']}, {m['logical_cpus']} logical CPUs",
        f"- Memory: {m['ram_gb']} GB",
        f"- Operating system: {m['os']}",
        f"- Python {s['python']}, NumPy {s['numpy']}{blas}, PyTorch {s['torch']} "
        f"({t['torch_default_intra_op']} threads by default)",
        f"- Recorded {info['recorded_utc'][:10]}; the full run took {wall_time}.",
    ]


def render(readme_text, blocks):
    """Replace the text between each pair of markers; fail if a marker pair is missing."""
    for name, lines in blocks.items():
        pattern = re.compile(rf"(<!-- BEGIN GENERATED: {name} -->\n).*?(<!-- END GENERATED: {name} -->)", re.S)
        if not pattern.search(readme_text):
            sys.exit(f"README.md has no '<!-- BEGIN/END GENERATED: {name} -->' markers")
        readme_text = pattern.sub(lambda mt: mt.group(1) + "\n".join(lines) + "\n" + mt.group(2), readme_text)
    return readme_text


def build(readme_text):
    """README text with every generated block filled in from the results files."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_all import HYPER  # the hyperparameters run_all.py trained with

    check_not_quick()
    rows = load_rows()
    info = json.loads((RESULTS / "env.json").read_text(encoding="utf-8"))
    return render(readme_text, {
        "results": results_block(rows, HYPER),
        "findings": findings_block(rows),
        "machine": machine_block(info, load_wall_time()),
    })


def main(argv=None):
    """Rewrite README.md, or with --check report whether it is up to date."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="exit 1 if README.md differs from the results files")
    args = p.parse_args(argv)

    current = README.read_text(encoding="utf-8")
    updated = build(current)
    if args.check:
        if updated != current:
            sys.exit("README.md is out of date with results/: run python scripts/make_tables.py")
        print("README.md matches results/.")
        return
    if updated != current:
        README.write_text(updated, encoding="utf-8", newline="\n")
        print(f"Updated {README}")
    else:
        print("README.md already up to date.")


if __name__ == "__main__":
    main()
