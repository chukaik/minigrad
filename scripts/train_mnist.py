"""Train an MLP on MNIST with MiniGrad and save per-epoch results as CSV.

Example:
    python scripts/train_mnist.py --hidden 128 --epochs 10 --lr 0.1 --batch-size 64 --seed 0

Writes results/mnist_<sizes>_seed<seed>.csv with columns
    epoch, train_loss, test_accuracy, epoch_seconds
train_loss is the mean loss over the epoch's batches. epoch_seconds times the
training pass only (shuffling, forward, backward and update), not the evaluation.
"""

import argparse
import csv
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


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hidden", type=int, nargs="*", default=[128],
                   help="hidden layer sizes, e.g. --hidden 256 128 (default: 128)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None,
                   help="CSV path (default: results/mnist_<sizes>_seed<seed>.csv)")
    return p.parse_args(argv)


def accuracy(model, x, y, batch_size=1000):
    correct = 0
    for i in range(0, len(x), batch_size):
        logits = model(Tensor(x[i:i + batch_size])).data
        correct += int((logits.argmax(axis=1) == y[i:i + batch_size]).sum())
    return correct / len(x)


def main(argv=None):
    args = parse_args(argv)
    try:
        x_train, y_train, x_test, y_test = load_mnist()
    except MNISTDownloadError as e:
        sys.exit(str(e))

    sizes = [x_train.shape[1], *args.hidden, 10]
    name = "-".join(map(str, sizes))
    out = args.out or ROOT / "results" / f"mnist_{name}_seed{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    # One seed fixes everything: the initial weights and the order of every epoch.
    init_rng, shuffle_rng = np.random.default_rng(args.seed).spawn(2)
    model = MLP(sizes, rng=init_rng)
    opt = SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    print(f"MLP {name}, {args.epochs} epochs, lr {args.lr}, momentum {args.momentum}, "
          f"batch {args.batch_size}, seed {args.seed}")
    rows = []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        order = shuffle_rng.permutation(len(x_train))
        total, batches = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            opt.zero_grad()
            loss = softmax_cross_entropy(model(Tensor(x_train[idx])), y_train[idx])
            loss.backward()
            opt.step()
            total += loss.item()
            batches += 1
        seconds = time.perf_counter() - start

        row = {"epoch": epoch, "train_loss": total / batches,
               "test_accuracy": accuracy(model, x_test, y_test), "epoch_seconds": seconds}
        rows.append(row)
        print(f"epoch {epoch:2d}  loss {row['train_loss']:.4f}  "
              f"test acc {row['test_accuracy']:.4f}  {seconds:.2f} s")

        with open(out, "w", newline="") as f:  # rewrite each epoch so a stopped run keeps its rows
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)

    print(f"Saved {out}")


if __name__ == "__main__":
    main()
