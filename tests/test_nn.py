"""Tests for softmax_cross_entropy, Linear and MLP."""

import numpy as np
import pytest

from gradcheck import check_grad
from minigrad import Tensor
from minigrad.nn import MLP, Linear, softmax_cross_entropy


def naive_cross_entropy(logits, labels):
    """Textbook formula, fine for small logits."""
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(labels)), labels]).mean()


def test_softmax_cross_entropy_value():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((6, 4))
    labels = rng.integers(0, 4, 6)
    out = softmax_cross_entropy(Tensor(logits, dtype=np.float64), labels)
    assert out.shape == ()
    np.testing.assert_allclose(out.item(), naive_cross_entropy(logits, labels), rtol=1e-12)


@pytest.mark.parametrize("batch, classes", [(1, 3), (5, 4), (8, 10)])
def test_softmax_cross_entropy_gradient(batch, classes):
    rng = np.random.default_rng(batch)
    logits = rng.standard_normal((batch, classes)) * 3
    labels = rng.integers(0, classes, batch)
    assert check_grad(lambda z: softmax_cross_entropy(z, labels), logits) < 1e-6


def test_softmax_cross_entropy_gradient_formula():
    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    labels = np.array([2, 0])
    z = Tensor(logits, requires_grad=True, dtype=np.float64)
    softmax_cross_entropy(z, labels).backward()
    softmax = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    one_hot = np.eye(3)[labels]
    np.testing.assert_allclose(z.grad, (softmax - one_hot) / 2, rtol=1e-12)


def test_softmax_cross_entropy_is_stable_for_large_logits():
    # Naively exp(1000) overflows to inf. Shifting by the row maximum must not change
    # the answer: logits [1000, 1001, 1002] give the same loss as [0, 1, 2].
    big = Tensor([[1000.0, 1001.0, 1002.0]], requires_grad=True)
    small = Tensor([[0.0, 1.0, 2.0]], requires_grad=True)
    loss_big = softmax_cross_entropy(big, [0])
    loss_small = softmax_cross_entropy(small, [0])
    loss_big.backward()
    loss_small.backward()
    assert np.isfinite(loss_big.item()) and np.isfinite(big.grad).all()
    np.testing.assert_allclose(loss_big.item(), loss_small.item(), rtol=1e-6)
    np.testing.assert_allclose(big.grad, small.grad, rtol=1e-5, atol=1e-7)


def test_softmax_cross_entropy_rejects_bad_labels():
    z = Tensor(np.zeros((3, 4)), requires_grad=True)
    with pytest.raises(ValueError):
        softmax_cross_entropy(z, [0, 1])
    with pytest.raises(TypeError):
        softmax_cross_entropy(z, np.array([0.0, 1.0, 2.0]))


def test_linear_shapes_and_he_init():
    layer = Linear(1000, 300, rng=np.random.default_rng(0))
    assert layer.W.shape == (1000, 300) and layer.b.shape == (300,)
    assert layer.W.dtype == np.float32
    np.testing.assert_allclose(layer.W.data.std(), np.sqrt(2 / 1000), rtol=0.02)
    assert np.all(layer.b.data == 0)
    assert layer(Tensor(np.ones((7, 1000)))).shape == (7, 300)
    assert layer.parameters() == [layer.W, layer.b]


def test_mlp_shapes_parameters_and_seeding():
    model = MLP([4, 8, 6, 3], rng=np.random.default_rng(0))
    assert model(np.zeros((5, 4))).shape == (5, 3)
    params = model.parameters()
    assert [p.shape for p in params] == [(4, 8), (8,), (8, 6), (6,), (6, 3), (3,)]
    assert all(p.requires_grad for p in params)
    same = MLP([4, 8, 6, 3], rng=np.random.default_rng(0))
    for a, b in zip(params, same.parameters()):
        np.testing.assert_array_equal(a.data, b.data)


def test_mlp_gradient_through_loss():
    rng = np.random.default_rng(1)
    model = MLP([3, 5, 4], rng=rng, dtype=np.float64)
    x = rng.standard_normal((6, 3))
    labels = rng.integers(0, 4, 6)
    W1, b1, W2, b2 = (p.data for p in model.parameters())

    def f(W1, b1, W2, b2):
        return softmax_cross_entropy((Tensor(x, dtype=np.float64) @ W1 + b1).relu() @ W2 + b2, labels)

    assert check_grad(f, W1, b1, W2, b2) < 1e-6
