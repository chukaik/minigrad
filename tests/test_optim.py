"""Tests for SGD with momentum, and a small end-to-end training run."""

import numpy as np
import pytest

from minigrad import Tensor
from minigrad.nn import MLP, softmax_cross_entropy
from minigrad.optim import SGD


def test_sgd_momentum_update_by_hand():
    # Constant gradient 1, lr 0.1, momentum 0.5:
    # velocity 1, 1.5, 1.75  ->  p = 0 - 0.1, -0.25, -0.425
    p = Tensor([0.0], requires_grad=True, dtype=np.float64)
    opt = SGD([p], lr=0.1, momentum=0.5)
    for expected in [-0.1, -0.25, -0.425]:
        opt.zero_grad()
        p.grad = np.array([1.0])
        opt.step()
        np.testing.assert_allclose(p.data, [expected])


def test_sgd_without_momentum_is_plain_gradient_descent():
    p = Tensor([1.0, 2.0], requires_grad=True, dtype=np.float64)
    opt = SGD([p], lr=0.5)
    (p * p).sum().backward()  # grad = 2p
    opt.step()
    np.testing.assert_allclose(p.data, [0.0, 0.0])


def test_sgd_skips_parameters_without_grad_and_zero_grad_clears():
    a = Tensor([1.0], requires_grad=True)
    b = Tensor([1.0], requires_grad=True)
    opt = SGD([a, b], lr=0.1, momentum=0.9)
    (a * 2).sum().backward()
    opt.step()
    np.testing.assert_allclose(b.data, [1.0])
    opt.zero_grad()
    assert a.grad is None and b.grad is None


def test_sgd_rejects_bad_settings():
    p = Tensor([0.0], requires_grad=True)
    with pytest.raises(ValueError):
        SGD([p], lr=0)
    with pytest.raises(ValueError):
        SGD([p], lr=0.1, momentum=1.0)


def test_mlp_matches_torch_after_training_steps():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    model = MLP([4, 8, 3], rng=rng, dtype=np.float64)
    x = rng.standard_normal((10, 4))
    y = rng.integers(0, 3, 10)

    t_params = [torch.tensor(p.data.copy(), requires_grad=True) for p in model.parameters()]
    t_opt = torch.optim.SGD(t_params, lr=0.1, momentum=0.9)
    opt = SGD(model.parameters(), lr=0.1, momentum=0.9)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    for _ in range(5):
        opt.zero_grad()
        softmax_cross_entropy(model(Tensor(x, dtype=np.float64)), y).backward()
        opt.step()

        t_opt.zero_grad()
        W1, b1, W2, b2 = t_params
        torch.nn.functional.cross_entropy((tx @ W1 + b1).relu() @ W2 + b2, ty).backward()
        t_opt.step()

    for p, t in zip(model.parameters(), t_params):
        np.testing.assert_allclose(p.data, t.detach().numpy(), rtol=1e-10, atol=1e-12)


def test_loss_falls_on_synthetic_data_within_50_steps():
    # Three Gaussian blobs in 2-D, one per class: easy to separate.
    rng = np.random.default_rng(0)
    centres = np.array([[2.0, 0.0], [-1.0, 1.7], [-1.0, -1.7]])
    y = rng.integers(0, 3, 120)
    x = centres[y] + 0.5 * rng.standard_normal((120, 2))

    model = MLP([2, 16, 3], rng=rng)
    opt = SGD(model.parameters(), lr=0.1, momentum=0.9)
    losses = []
    for _ in range(50):
        opt.zero_grad()
        loss = softmax_cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < 0.1 * losses[0]
    accuracy = (model(x).data.argmax(axis=1) == y).mean()
    assert accuracy > 0.95
