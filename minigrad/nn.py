"""Neural network layers built on Tensor."""

import numpy as np

from minigrad.tensor import Tensor


def softmax_cross_entropy(logits, labels):
    """Mean cross-entropy of softmax(logits) against integer class labels.

    logits  Tensor of shape (batch, classes)
    labels  integer array of shape (batch,), values in [0, classes)

    Softmax and log are fused into one step and computed with log-sum-exp:
        log softmax(x)_k = (x_k - m) - log(sum_j exp(x_j - m)),   m = max_j x_j
    Subtracting the row maximum leaves the answer unchanged but keeps every exp()
    at or below 1, so large logits cannot overflow.

    Backward, written by hand instead of chaining exp/sum/log:
        d(loss)/d(logits) = (softmax(logits) - one_hot(labels)) / batch
    """
    labels = np.asarray(labels.data if isinstance(labels, Tensor) else labels)
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D (batch, classes), got shape {logits.shape}")
    if labels.shape != (logits.shape[0],):
        raise ValueError(f"labels must have shape ({logits.shape[0]},), got {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"labels must be integers, got {labels.dtype}")

    x = logits.data
    n = x.shape[0]
    rows = np.arange(n)
    shifted = x - x.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -log_probs[rows, labels].mean()
    out = logits._make(np.asarray(loss, dtype=x.dtype), (logits,))

    def _backward():
        grad = np.exp(log_probs)  # softmax
        grad[rows, labels] -= 1.0  # minus one-hot
        logits._accumulate(out.grad * grad / n)

    out._backward = _backward
    return out


class Linear:
    """y = x @ W + b, with W of shape (in_features, out_features).

    He initialisation: W ~ Normal(0, 2 / in_features), b = 0. The factor 2 makes up
    for ReLU zeroing about half its inputs, so activations keep roughly the same
    variance from layer to layer.
    """

    def __init__(self, in_features, out_features, rng=None, dtype=np.float32):
        """rng: a NumPy Generator for the initial weights (a fresh one if None)."""
        rng = np.random.default_rng() if rng is None else rng
        std = np.sqrt(2.0 / in_features)
        self.W = Tensor(rng.standard_normal((in_features, out_features)) * std,
                        requires_grad=True, dtype=dtype)
        self.b = Tensor(np.zeros(out_features), requires_grad=True, dtype=dtype)

    def __call__(self, x):
        """Apply the layer to a batch x of shape (batch, in_features)."""
        return x @ self.W + self.b

    def parameters(self):
        """The trainable tensors: [W, b]."""
        return [self.W, self.b]


class MLP:
    """Linear layers with ReLU between them (none after the last, which outputs logits).

    MLP([784, 128, 10]) is 784 inputs -> 128 hidden units -> 10 logits.
    """

    def __init__(self, sizes, rng=None, dtype=np.float32):
        """sizes: layer widths from input to output; rng draws every layer's weights."""
        if len(sizes) < 2:
            raise ValueError("MLP needs at least an input and an output size")
        rng = np.random.default_rng() if rng is None else rng
        self.layers = [Linear(a, b, rng=rng, dtype=dtype) for a, b in zip(sizes[:-1], sizes[1:])]

    def __call__(self, x):
        """Logits for a batch x (a Tensor or an array)."""
        if not isinstance(x, Tensor):
            x = Tensor(x, dtype=self.layers[0].W.dtype)
        for layer in self.layers[:-1]:
            x = layer(x).relu()
        return self.layers[-1](x)

    def parameters(self):
        """Every layer's W and b, in order."""
        return [p for layer in self.layers for p in layer.parameters()]
