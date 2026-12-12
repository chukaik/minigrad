"""Train an MLP on MNIST with MiniGrad and save per-epoch results as CSV.

Example:
    python scripts/train_mnist.py --hidden 128 --epochs 10 --lr 0.1 --batch-size 64 --seed 0

Writes results/mnist_<sizes>_seed<seed>.csv with columns
    epoch, train_loss, test_accuracy, epoch_seconds
train_loss is the mean loss over the epoch's batches. epoch_seconds times the
training pass only (shuffling, forward, backward and update), not the evaluation.

scripts/torch_baseline.py trains the same network in PyTorch and shares this
script's options and CSV format.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from minigrad import Tensor  # noqa: E402
from minigrad.data import MNISTDownloadError, load_mnist  # noqa: E402
from minigrad.nn import MLP, softmax_cross_entropy  # noqa: E402
from minigrad.optim import SGD  # noqa: E402

BENCHMARK_PREFIX = "BENCHMARK "


def parse_args(argv=None, description=__doc__, extra=None):
    """The options both training scripts share; extra(parser) may add more."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    if extra:
        extra(p)
    p.add_argument("--hidden", type=int, nargs="*", default=[128],
                   help="hidden layer sizes, e.g. --hidden 256 128 (default: 128)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None,
                   help="CSV path (default: results/<prefix>_<sizes>_seed<seed>.csv)")
    p.add_argument("--benchmark-batches", type=int, default=0, metavar="N",
                   help="instead of training, time N training batches and one test evaluation, "
                        "print them as one JSON line and exit (used by run_all.py's time estimate)")
    return p.parse_args(argv)


def setup(args, prefix):
    """Load MNIST and work out the network sizes and the output path."""
    try:
        data = load_mnist()
    except MNISTDownloadError as e:
        sys.exit(str(e))
    sizes = [data[0].shape[1], *args.hidden, 10]
    name = "-".join(map(str, sizes))
    out = args.out or ROOT / "results" / f"{prefix}_{name}_seed{args.seed}.csv"
    return data, sizes, name, out


def seeded_rngs(seed):
    """One seed fixes everything: the initial weights and the order of every epoch."""
    init_rng, shuffle_rng = np.random.default_rng(seed).spawn(2)
    return init_rng, shuffle_rng


def write_csv(out, rows):
    """Write the per-epoch rows to out, creating its folder if needed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(train_batch, evaluate, order, batch_size, n_batches, warmup=5):
    """Time n_batches training steps (after a few untimed ones) and one evaluation."""
    starts = range(0, len(order), batch_size)
    for i in list(starts)[:warmup]:
        train_batch(order[i:i + batch_size])
    timed = list(starts)[warmup:warmup + n_batches]
    start = time.perf_counter()
    for i in timed:
        train_batch(order[i:i + batch_size])
    batch_seconds = (time.perf_counter() - start) / len(timed)
    start = time.perf_counter()
    evaluate()
    eval_seconds = time.perf_counter() - start
    print(BENCHMARK_PREFIX + json.dumps({"batch_seconds": batch_seconds, "eval_seconds": eval_seconds}),
          flush=True)


def train(args, name, out, n_train, train_batch, evaluate, shuffle_rng, framework):
    """The epoch loop shared by MiniGrad and PyTorch: shuffle, train, evaluate, save."""
    print(f"{framework} MLP {name}, {args.epochs} epochs, lr {args.lr}, momentum {args.momentum}, "
          f"batch {args.batch_size}, seed {args.seed}", flush=True)
    rows = []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        order = shuffle_rng.permutation(n_train)
        total, batches = 0.0, 0
        for i in range(0, n_train, args.batch_size):
            total += train_batch(order[i:i + args.batch_size])
            batches += 1
        seconds = time.perf_counter() - start

        row = {"epoch": epoch, "train_loss": total / batches,
               "test_accuracy": evaluate(), "epoch_seconds": seconds}
        rows.append(row)
        print(f"epoch {epoch:2d}  loss {row['train_loss']:.4f}  "
              f"test acc {row['test_accuracy']:.4f}  {seconds:.2f} s", flush=True)
        write_csv(out, rows)  # rewrite each epoch so a stopped run keeps its rows
    print(f"Saved {out}", flush=True)


def accuracy(model, x, y, batch_size=1000):
    """Fraction of x that model classifies as y, evaluated in batches."""
    correct = 0
    for i in range(0, len(x), batch_size):
        logits = model(Tensor(x[i:i + batch_size])).data
        correct += int((logits.argmax(axis=1) == y[i:i + batch_size]).sum())
    return correct / len(x)


def main(argv=None):
    """Train (or benchmark) one network in MiniGrad and save its per-epoch CSV."""
    args = parse_args(argv)
    (x_train, y_train, x_test, y_test), sizes, name, out = setup(args, "mnist")

    init_rng, shuffle_rng = seeded_rngs(args.seed)
    model = MLP(sizes, rng=init_rng)
    opt = SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    def train_batch(idx):
        """One SGD step on the examples at idx; returns the batch loss."""
        opt.zero_grad()
        loss = softmax_cross_entropy(model(Tensor(x_train[idx])), y_train[idx])
        loss.backward()
        opt.step()
        return loss.item()

    def evaluate():
        """Accuracy on the test set."""
        return accuracy(model, x_test, y_test)

    if args.benchmark_batches:
        benchmark(train_batch, evaluate, shuffle_rng.permutation(len(x_train)),
                  args.batch_size, args.benchmark_batches)
        return
    train(args, name, out, len(x_train), train_batch, evaluate, shuffle_rng, "MiniGrad")


if __name__ == "__main__":
    main()
