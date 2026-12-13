# MiniGrad

[![tests](https://github.com/chukaik/minigrad/actions/workflows/tests.yml/badge.svg)](https://github.com/chukaik/minigrad/actions/workflows/tests.yml)

## Overview

MiniGrad is a small reverse-mode automatic differentiation library in plain NumPy: a `Tensor` records the operations that produced it, and `backward()` walks that graph in reverse topological order to compute gradients. On top of it are a linear layer, a multilayer perceptron, a fused softmax cross-entropy loss and SGD with momentum, which together are enough to train fully connected networks on MNIST. Every gradient is checked against finite differences and against PyTorch, and the same networks are trained in both libraries from identical initial weights to compare accuracy and speed on a laptop CPU.

## Why I built it

I had used machine learning libraries for a while, but mostly as black boxes. I could call `loss.backward()`, yet I could not have explained what it computes or how. I built MiniGrad to answer that for myself: to write the computation graph, the backward pass and every gradient by hand, and then prove each one against finite differences and PyTorch.

I also wanted numbers instead of assumptions. I am interested in running machine learning efficiently on modest hardware, so I measured how far a plain NumPy implementation falls behind PyTorch on my own laptop, and tried to explain where the gap comes from.

## How it works

The core is [minigrad/tensor.py](minigrad/tensor.py); the layers, loss and optimiser are in [minigrad/nn.py](minigrad/nn.py) and [minigrad/optim.py](minigrad/optim.py).

### The graph

A `Tensor` wraps a NumPy array (`data`) and, once `backward()` has run, its gradient (`grad`). Every operation on tensors returns a new tensor that remembers its inputs (`_parents`) and a closure (`_backward`). Given the gradient of the loss with respect to the output, the closure adds each input's share to that input's `grad`. Constants, meaning tensors with `requires_grad=False`, are not recorded. The graph is therefore built as a side effect of running the forward pass, as in PyTorch's eager mode.

### Why reverse mode

Training needs the gradient of one scalar, the loss, with respect to every parameter. Reverse mode gets all of them from a single backward pass, whose cost is a small constant multiple of the forward pass. Forward mode propagates derivatives with respect to one input direction per pass, so it would need one pass per parameter: 101,770 passes for the 784-128-10 network.

### Topological order

`backward()` first sorts the graph with an iterative depth-first search, so that every tensor appears after all the tensors it was computed from. It then calls the closures in reverse order, from the loss back to the parameters. The order matters when a value is used more than once. Suppose $h$ feeds two branches $a$ and $b$, and $L = a + b$. Then $h$'s gradient is only complete once both $a$ and $b$ have pushed their contributions into it. Reverse topological order guarantees that every consumer of $h$ runs before $h$ passes its gradient on to its own inputs. The test `test_shared_intermediate_needs_topological_order` builds exactly this case. The search is iterative rather than recursive, so deep graphs do not hit Python's recursion limit.

### Gradient accumulation

Closures add into `grad` instead of assigning to it. This is the multivariate chain rule: if $x$ is used by several operations $y_1, \dots, y_k$, then

```math
\frac{\partial L}{\partial x} = \sum_{c=1}^{k} \frac{\partial L}{\partial y_c}\,\frac{\partial y_c}{\partial x}.
```

At the start of each `backward()`, the gradients of intermediate tensors are reset. Leaf tensors (the parameters) keep accumulating across calls, as in PyTorch, so the training loop calls `zero_grad()` before each step.

### Derivations

Write $\bar{v} = \partial L / \partial v$ for the gradient of the scalar loss $L$ with respect to $v$; it has the same shape as $v$. Each backward closure receives $\bar{y}$ for its output $y$ and computes $\bar{x}$ for each input $x$.

**Matrix multiply.** Let $Y = XW$ with $X \in \mathbb{R}^{n \times d}$ and $W \in \mathbb{R}^{d \times m}$. Then $Y_{ij} = \sum_k X_{ik} W_{kj}$, and each $X_{ik}$ affects the whole row $Y_{i\cdot}$, so

```math
\bar{X}_{ik} = \sum_{j} \bar{Y}_{ij}\, W_{kj}, \qquad \bar{W}_{kj} = \sum_{i} X_{ik}\, \bar{Y}_{ij},
```

which in matrix form is

```math
\bar{X} = \bar{Y} W^{\top}, \qquad \bar{W} = X^{\top} \bar{Y}.
```

The shapes confirm it: $(n \times m)(m \times d) = n \times d$, the shape of $X$; and $(d \times n)(n \times m) = d \times m$, the shape of $W$. For batched inputs the code transposes only the last two axes, and then undoes any broadcasting of the batch axes (see below).

**ReLU.** $y = \max(x, 0)$ element-wise, so $\partial y / \partial x$ is 1 where $x > 0$ and 0 where $x < 0$:

```math
\bar{x} = \bar{y} \odot \mathbb{1}[x > 0].
```

ReLU has no derivative at $x = 0$; MiniGrad uses 0 there, as PyTorch does.

**Softmax cross-entropy.** Take logits $Z \in \mathbb{R}^{n \times C}$ for $n$ examples and $C$ classes, and correct classes $y_1, \dots, y_n$. The loss is the mean negative log-probability of the correct class:

```math
L = \frac{1}{n} \sum_{i=1}^{n} \ell_i, \qquad
\ell_i = -\log p_{i y_i}, \qquad
p_{ij} = \frac{e^{z_{ij}}}{\sum_{k} e^{z_{ik}}}.
```

Taking the logarithm of the softmax first gives $\ell_i = -z_{i y_i} + \log \sum_k e^{z_{ik}}$, which is easy to differentiate:

```math
\frac{\partial \ell_i}{\partial z_{ij}} = -\mathbb{1}[j = y_i] + \frac{e^{z_{ij}}}{\sum_k e^{z_{ik}}} = p_{ij} - \mathbb{1}[j = y_i],
\qquad\text{so}\qquad
\bar{Z} = \frac{1}{n}\bigl(P - \operatorname{onehot}(y)\bigr).
```

This is the simplification that makes it worth fusing softmax and cross-entropy into one operation. Chaining the two separately would form, for each example, the $C \times C$ softmax Jacobian $\partial p_{ik} / \partial z_{ij} = p_{ik}(\mathbb{1}[k = j] - p_{ij})$, and multiply it by $\partial \ell_i / \partial p_{i y_i} = -1 / p_{i y_i}$. That is more work, and it divides by a probability that can underflow to zero. The fused gradient costs $O(C)$ per example and never divides.

The forward pass is kept stable with the log-sum-exp identity. With $m_i = \max_k z_{ik}$,

```math
\log \sum_k e^{z_{ik}} = m_i + \log \sum_k e^{z_{ik} - m_i}.
```

Every exponent on the right is at most 0, so no term can overflow. The largest term is $e^0 = 1$, so the sum is at least 1 and its logarithm is finite. Large logits therefore cannot produce `inf` or `nan`.

**Undoing broadcasting.** When NumPy broadcasts, it copies an input along some axes. In the backward pass, every copy's gradient must be added back into the one value it came from. For example, adding a bias $b \in \mathbb{R}^{m}$ to every row of $X \in \mathbb{R}^{n \times m}$ gives $Y_{ij} = X_{ij} + b_j$, and $b_j$ appears in all $n$ rows, so

```math
\bar{b}_j = \sum_{i=1}^{n} \bar{Y}_{ij}.
```

In general, NumPy aligns shapes from the right. If an input of shape $s$ was broadcast to an output of shape $S$, its gradient is $\bar{Y}$ with two kinds of axes summed out:

1. the leading axes that broadcasting prepended, because $s$ had fewer dimensions; and
2. every axis $a$ where $s_a = 1$ but $S_a > 1$, summed with `keepdims` so that the axis stays at size 1.

The function `unbroadcast` in [minigrad/tensor.py](minigrad/tensor.py) does exactly this. Every binary operation, and the batch axes of matrix multiply, pass their input gradients through it.

### Checking the gradients

The tests in [tests/](tests/) compare every operation's gradient, broadcasting cases included, with central finite differences $\bigl(f(x + h) - f(x - h)\bigr) / 2h$ with $h = 10^{-6}$, and require a relative error below $10^{-6}$. These checks run in float64. The rounding error of a finite difference is roughly the machine epsilon divided by $h$: about $2 \times 10^{-10}$ in float64, but about $10^{-1}$ in float32, which would swamp any real mistake. The tests also compare gradients with PyTorch's on random inputs. Those comparisons are skipped where PyTorch is not installed, as in CI.

## Usage

```python
import numpy as np
from minigrad import Tensor
from minigrad.nn import MLP, softmax_cross_entropy
from minigrad.optim import SGD
model = MLP([784, 128, 10], rng=np.random.default_rng(0))      # He-initialised 784-128-10 network
opt = SGD(model.parameters(), lr=0.1, momentum=0.9)
x, y = np.random.rand(64, 784).astype(np.float32), np.random.randint(0, 10, size=64)
loss = softmax_cross_entropy(model(Tensor(x)), y)               # forward pass builds the graph
opt.zero_grad(); loss.backward(); opt.step()                    # one training step
print(loss.item(), model.layers[0].W.grad.shape)                # loss value, (784, 128)
```

To train on MNIST, which is downloaded into `data/` on first use: `python scripts/train_mnist.py --hidden 128 --epochs 10`.

## Results

Both networks were trained in MiniGrad and in PyTorch on the same laptop. Within each seed, the two frameworks start from the same initial weights and see the same batches in the same order, so the only difference is the framework. Every number below is written by [scripts/make_tables.py](scripts/make_tables.py) from the files in [results/](results/); none is typed by hand.

<!-- BEGIN GENERATED: results -->
MNIST, 10 epochs, batch size 64, SGD with learning rate 0.1 and momentum 0.9. Test accuracy is after the last epoch, as mean ± sample standard deviation over 3 seeds. Time per epoch is the median of 3 timed epochs after a warm-up epoch, training pass only.

| Framework | Network | Test accuracy (%) | Final train loss | s/epoch, 1 thread | s/epoch, default threads |
|---|---|---|---|---|---|
| MiniGrad | 784-128-10 | 97.72 ± 0.17 | 0.0207 | 1.14 | 2.45 |
| PyTorch | 784-128-10 | 97.78 ± 0.11 | 0.0191 | 1.09 | 1.12 |
| MiniGrad | 784-256-128-10 | 97.61 ± 0.14 | 0.0356 | 3.16 | 4.78 |
| PyTorch | 784-256-128-10 | 97.72 ± 0.20 | 0.0324 | 2.10 | 1.79 |

MiniGrad's time per epoch divided by PyTorch's:

| Network | 1 thread | default threads |
|---|---|---|
| 784-128-10 | 1.1x | 2.2x |
| 784-256-128-10 | 1.5x | 2.7x |
<!-- END GENERATED: results -->

Main findings:

<!-- BEGIN GENERATED: findings -->
- MiniGrad's 784-128-10 network reaches 97.72 ± 0.17% test accuracy, meeting the 97% target in the spec.
- MiniGrad's accuracy minus PyTorch's: -0.07 points on 784-128-10; -0.11 points on 784-256-128-10 (each smaller than either framework's standard deviation across seeds).
- MiniGrad takes 1.1x to 1.5x as long as PyTorch per epoch with 1 thread, and 2.2x to 2.7x with the default thread count.
- MiniGrad is slower with the default thread count than with 1 thread (2.45 s against 1.14 s on 784-128-10; 4.78 s against 3.16 s on 784-256-128-10); see Limitations.
<!-- END GENERATED: findings -->

![Training loss per epoch for MiniGrad and PyTorch, one panel per network](docs/figures/loss_curves.png)

*Training loss per epoch: the mean over seeds (bold) and each seed (faint). The curves start together, because the two frameworks begin from the same weights and batches, and then separate slightly as float32 rounding differences accumulate.*

![Test accuracy after each epoch for MiniGrad and PyTorch, one panel per network](docs/figures/test_accuracy.png)

*Test accuracy after each epoch. The dotted line is the spec's target for the 784-128-10 network.*

![Median seconds per training epoch, with 1 thread and with the default thread count](docs/figures/time_per_epoch.png)

*Median time per training epoch, with 1 thread and with each library's default thread count.*

### Machine

<!-- BEGIN GENERATED: machine -->
- Processor: Intel(R) Core(TM) i7-8665U CPU @ 1.90GHz, 8 logical CPUs
- Memory: 15.8 GB
- Operating system: Windows-11-10.0.26100-SP0
- Python 3.12.10, NumPy 2.5.5 with scipy-openblas 0.3.34.237.2, PyTorch 2.15.0+cpu (4 threads by default)
- Recorded 2026-12-11; the full run took 7m 51s.
<!-- END GENERATED: machine -->

Full details are in [results/env.json](results/env.json); per-epoch CSVs for every run are in [results/runs/](results/runs/) and [results/timing/](results/timing/).

## Reproducing

From a fresh clone, with Python 3.12:

```bash
git clone https://github.com/chukaik/minigrad.git
cd minigrad
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest
python scripts/run_all.py
```

`requirements-dev.txt` installs the CPU build of PyTorch, which only the comparison needs. `run_all.py` downloads MNIST into `data/` on its first run. Before training, it prints an estimate of the run time; `python scripts/run_all.py --estimate-only` prints the estimate and stops. On the laptop above, the full run took the time shown under Machine.

The script then rewrites everything under `results/` and `docs/figures/`, and the generated blocks of this README. Run `git diff` to see how your machine's numbers differ. `python scripts/make_tables.py --check` reports whether the README matches the results files.

## Limitations

- **CPU only.** Tensors are NumPy arrays, so there is no GPU support.
- **No convolutions.** Only fully connected layers exist. The backward pass is not itself differentiable, so there are no second derivatives either.
- **float32 training.** Both frameworks train in float32; float64 is used only for the gradient checks. There is no mixed precision.
- **Slower than PyTorch, mostly at the default thread count.** On one thread the gap is small (see Results), because both libraries spend most of each step in the same BLAS matrix multiplies. What remains comes from:
  - *Python overhead.* Each operation is a Python call that allocates a new `Tensor` and a closure, and every `backward()` re-sorts the graph; PyTorch's autograd engine runs in C++. This cost grows with the number of operations, which is consistent with the larger gap on the deeper network.
  - *No fused kernels.* MiniGrad computes `x @ W + b` and then ReLU as separate passes over memory, each allocating a temporary array, and does the same in the backward pass. PyTorch combines steps; its linear layer, for example, computes the matrix multiply and the bias in one `addmm` call.
  - *Threading.* With the default thread count the gap widens, because MiniGrad becomes slower than it is on one thread. NumPy's OpenBLAS starts a thread per logical CPU, while PyTorch uses one per physical core, and for matrices this small, coordinating threads appears to cost more than it saves. I have not profiled this; it is the most likely explanation, not a measured one..
- **One laptop.** All numbers come from a single machine, and timings are medians of only three epochs from one seed. A different CPU, BLAS library, power setting or room temperature will change them; speeds at the default thread count in particular varied noticeably between runs during development. The ratios to PyTorch are more meaningful than the absolute times.

## References

- Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind. "Automatic Differentiation in Machine Learning: a Survey". *Journal of Machine Learning Research* 18(153):1–43, 2018. <https://jmlr.org/papers/v18/17-468.html>
- PyTorch documentation, in particular *Autograd mechanics* (<https://pytorch.org/docs/stable/notes/autograd.html>), `torch.optim.SGD` and `torch.nn.functional.cross_entropy` (<https://pytorch.org/docs/stable/>).
- Andrej Karpathy, *micrograd* (<https://github.com/karpathy/micrograd>): a tiny scalar-valued autograd engine and the inspiration for this project. MiniGrad differs in working on whole NumPy arrays, which is where broadcasting and the matrix-multiply gradients come in.
