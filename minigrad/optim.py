"""Optimisers that update parameters from their gradients."""

import numpy as np


class SGD:
    """Stochastic gradient descent with momentum.

    For each parameter p with gradient g:
        v = momentum * v + g      (a running, decaying sum of past gradients)
        p = p - lr * v
    With momentum = 0 this is plain gradient descent. This is the same update rule
    PyTorch's torch.optim.SGD uses (no dampening, no Nesterov).
    """

    def __init__(self, parameters, lr=0.1, momentum=0.0):
        """parameters: Tensors to update; one velocity buffer is kept per parameter."""
        self.parameters = list(parameters)
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1)")
        self.lr = lr
        self.momentum = momentum
        self.velocity = [np.zeros_like(p.data) for p in self.parameters]

    def step(self):
        """Move every parameter one step; parameters without a gradient are left alone."""
        for p, v in zip(self.parameters, self.velocity):
            if p.grad is None:
                continue
            v *= self.momentum
            v += p.grad
            p.data -= self.lr * v

    def zero_grad(self):
        """Clear every parameter's gradient before the next backward pass."""
        for p in self.parameters:
            p.zero_grad()
