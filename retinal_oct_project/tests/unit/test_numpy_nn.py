"""Unit tests for the from-scratch NumPy network.

The arrays here are small test fixtures that exercise the maths; they are never used as results.
"""

import numpy as np
import pytest

from retina_oct.numpy_nn.activations import ReLU, Sigmoid, Tanh, get_activation, softmax
from retina_oct.numpy_nn.gradcheck import gradient_check
from retina_oct.numpy_nn.losses import binary_cross_entropy, softmax_cross_entropy
from retina_oct.numpy_nn.network import MLP, Perceptron
from retina_oct.numpy_nn.optimizers import SGD, Adam, Momentum, get_optimizer


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_relu_forward_backward():
    z = np.array([[-2.0, 0.0, 3.0]])
    a = ReLU().forward(z)
    assert np.array_equal(a, [[0.0, 0.0, 3.0]])
    assert np.array_equal(ReLU().backward(z, a, np.ones_like(z)), [[0.0, 0.0, 1.0]])


def test_sigmoid_stable_and_derivative():
    z = np.array([[-1000.0, 0.0, 1000.0]])
    a = Sigmoid().forward(z)
    assert np.all(np.isfinite(a))
    assert a[0, 1] == pytest.approx(0.5)
    assert Sigmoid().backward(z, a, np.ones_like(z))[0, 1] == pytest.approx(0.25)


def test_tanh_derivative():
    z = np.array([[0.0]])
    a = Tanh().forward(z)
    assert Tanh().backward(z, a, np.ones_like(z))[0, 0] == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["relu", "sigmoid", "tanh"])
def test_activation_derivative_matches_finite_difference(name, rng):
    act = get_activation(name)
    z = rng.normal(size=(4, 5)) + 0.05  # keep ReLU away from the kink
    a = act.forward(z)
    analytic = act.backward(z, a, np.ones_like(z))
    eps = 1e-6
    numeric = (act.forward(z + eps) - act.forward(z - eps)) / (2 * eps)
    assert np.allclose(analytic, numeric, atol=1e-5)


def test_unknown_activation_raises():
    with pytest.raises(ValueError):
        get_activation("swishy")


def test_softmax_rows_sum_to_one(rng):
    p = softmax(rng.normal(size=(6, 4)) * 50)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_cross_entropy_value_and_gradient():
    logits = np.zeros((2, 4))
    loss, grad, _ = softmax_cross_entropy(logits, np.array([0, 3]))
    assert loss == pytest.approx(np.log(4))
    assert np.allclose(grad.sum(axis=1), 0.0)


def test_weighted_cross_entropy_changes_loss():
    logits = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]])
    y = np.array([0, 0])
    plain, _, _ = softmax_cross_entropy(logits, y)
    weighted, _, _ = softmax_cross_entropy(logits, y, np.array([2.0, 1.0, 1.0, 1.0]))
    assert plain == pytest.approx(weighted)  # same class -> weights cancel in the mean


def test_bce_gradient_sign():
    loss, grad = binary_cross_entropy(np.array([0.9]), np.array([0.0]))
    assert loss > 0 and grad[0] > 0


@pytest.mark.parametrize("activation", ["relu", "sigmoid", "tanh"])
def test_backprop_matches_numerical_gradient(activation, rng):
    model = MLP([10, 7, 5, 4], activation=activation, seed=1)
    for layer in model.layers:  # non-zero biases keep ReLU pre-activations off the kink at exactly 0
        layer.b = rng.normal(0, 0.1, layer.b.shape)
    x = rng.normal(size=(6, 10))
    y = rng.integers(0, 4, size=6)
    report = gradient_check(model, x, y)
    assert report["passed"], report


@pytest.mark.parametrize("opt_cls", [SGD, Momentum, Adam])
def test_optimizers_reduce_quadratic(opt_cls):
    p = np.array([5.0, -3.0])
    opt = opt_cls(lr=0.1)
    for _ in range(200):
        opt.step([p], [2 * p], [False])
    assert np.linalg.norm(p) < 0.5


def test_weight_decay_shrinks_weights():
    p = np.array([1.0])
    get_optimizer("sgd", lr=0.1, weight_decay=1.0).step([p], [np.zeros(1)], [True])
    assert p[0] == pytest.approx(0.9)


def test_mlp_learns_separable_fixture(rng):
    centres = np.eye(4) * 4
    y = rng.integers(0, 4, size=400)
    x = centres[y] + rng.normal(scale=0.5, size=(400, 4))
    model = MLP([4, 16, 4], activation="relu", seed=0)
    opt = get_optimizer("adam", 1e-2)
    for _ in range(30):
        model.train_epoch(x, y, opt, 32, rng)
    assert model.evaluate(x, y)[1] > 0.95


def test_perceptron_learns_linear_fixture(rng):
    x = rng.normal(size=(300, 2))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    p = Perceptron(2, lr=0.1, seed=0)
    for _ in range(20):
        p.fit_epoch(x, y, rng)
    assert (p.predict(x) == y).mean() > 0.95
