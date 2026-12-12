"""Train the same MLP on MNIST in PyTorch (CPU), for comparison with MiniGrad.

Example:
    python scripts/torch_baseline.py --hidden 128 --epochs 10 --seed 0 --threads 1

Everything except the framework matches scripts/train_mnist.py:
- the same options and defaults (lr 0.1, momentum 0.9, batch size 64);
- the same initial weights: they are drawn by MiniGrad's own MLP (He initialisation)
  from the same seeded generator and copied into torch.nn.Linear layers, so both
  networks start bit-for-bit identical;
- the same batches in the same order: each epoch's shuffle is drawn from the same
  NumPy generator;
- the same loss (mean softmax cross-entropy) and update rule (torch.optim.SGD with
  momentum, no dampening, no Nesterov, which is MiniGrad's SGD);
- the same float32 arithmetic, the same CSV columns, and the same timing (the
  training pass only, not the evaluation).

Writes results/torch_<sizes>_seed<seed>.csv unless --out is given.

Thread limits: --threads N calls torch.set_num_threads(N). To limit threads fully,
also set OMP_NUM_THREADS and MKL_NUM_THREADS before starting Python; scripts/run_all.py
does both.
"""

import numpy as np

from train_mnist import benchmark, parse_args, seeded_rngs, setup, train

from minigrad.nn import MLP  # noqa: E402  (train_mnist put the repo root on sys.path)


def build_model(sizes, init_rng):
    """An nn.Sequential of Linear and ReLU layers holding MiniGrad's initial weights."""
    import torch
    from torch import nn

    reference = MLP(sizes, rng=init_rng)  # draws W ~ N(0, 2/fan_in), b = 0, in float32
    layers = []
    for k, layer in enumerate(reference.layers):
        linear = nn.Linear(*layer.W.shape)
        with torch.no_grad():
            # MiniGrad computes x @ W with W of shape (in, out); torch stores the transpose.
            linear.weight.copy_(torch.from_numpy(np.ascontiguousarray(layer.W.data.T)))
            linear.bias.copy_(torch.from_numpy(layer.b.data))
        layers.append(linear)
        if k < len(reference.layers) - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def main(argv=None):
    """Train (or benchmark) one network in PyTorch and save its per-epoch CSV."""
    args = parse_args(argv, description=__doc__, extra=lambda p: p.add_argument(
        "--threads", type=int, default=None,
        help="call torch.set_num_threads(N) before training (default: PyTorch's own choice)"))

    import torch
    import torch.nn.functional as F

    if args.threads is not None:
        torch.set_num_threads(args.threads)

    (x_train, y_train, x_test, y_test), sizes, name, out = setup(args, "torch")

    init_rng, shuffle_rng = seeded_rngs(args.seed)
    model = build_model(sizes, init_rng)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    x_train_t, y_train_t = torch.from_numpy(x_train), torch.from_numpy(y_train)
    x_test_t, y_test_t = torch.from_numpy(x_test), torch.from_numpy(y_test)

    def train_batch(idx):
        """One SGD step on the examples at idx; returns the batch loss."""
        idx = torch.from_numpy(idx)
        opt.zero_grad()
        loss = F.cross_entropy(model(x_train_t[idx]), y_train_t[idx])
        loss.backward()
        opt.step()
        return loss.item()

    def evaluate(batch_size=1000):
        """Accuracy on the test set."""
        correct = 0
        with torch.no_grad():
            for i in range(0, len(x_test_t), batch_size):
                logits = model(x_test_t[i:i + batch_size])
                correct += int((logits.argmax(dim=1) == y_test_t[i:i + batch_size]).sum())
        return correct / len(x_test_t)

    print(f"torch {torch.__version__}, {torch.get_num_threads()} intra-op threads", flush=True)
    if args.benchmark_batches:
        benchmark(train_batch, evaluate, shuffle_rng.permutation(len(x_train)),
                  args.batch_size, args.benchmark_batches)
        return
    train(args, name, out, len(x_train), train_batch, evaluate, shuffle_rng, "PyTorch")


if __name__ == "__main__":
    main()
