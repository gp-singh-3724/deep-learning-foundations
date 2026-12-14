"""Checker for P00b. Run from the repo root:  .venv/bin/python practice/p00b_derivatives/check.py

Every test compares YOUR formula with the checker's own nudging, so a wrong formula cannot pass."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exercise as ex  # noqa: E402

passed, total = 0, 0
sig = lambda z: 1 / (1 + np.exp(-z))


def nd(f, x, h=1e-6):
    x = np.array(x, dtype=float); g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        o = x[i]; x[i] = o + h; fp = f(x); x[i] = o - h; fm = f(x); x[i] = o; g[i] = (fp - fm) / (2 * h)
    return g


def close(a, b, what, tol=1e-6):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{what}: shape {a.shape}, expected {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0
    assert err < tol, f"{what}: yours {np.round(a, 5)}, nudging says {np.round(b, 5)}"


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        fn(); passed += 1; print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def t_num():
    close(ex.num_deriv(lambda x: x ** 2, 3.0), 6.0, "d/dx x² at 3", 1e-8)
    close(ex.num_deriv(np.sin, 1.0), np.cos(1.0), "d/dx sin x at 1", 1e-9)
    assert abs(ex.num_deriv(np.sin, 1.0) - np.cos(1.0)) < 1e-9, "use the CENTRAL difference (forward is ~1e-6 off)"


def t_sig():
    z = np.array([-3.0, -0.5, 0.0, 0.7, 4.0])
    close(ex.sigmoid_prime(z), nd(lambda q: sig(q).sum(), z), "sigmoid_prime")
    close(ex.sigmoid_prime(0.0), 0.25, "sigmoid_prime(0)")


def t_relu():
    z = np.array([-2.0, -0.1, 0.3, 5.0])
    close(ex.relu_prime(z), [0.0, 0.0, 1.0, 1.0], "relu_prime")


def t_neuron():
    for w, b, x, y in [(0.8, -0.3, 1.5, 1.0), (-1.2, 0.4, 0.6, 0.0), (2.0, 1.0, -0.7, 1.0)]:
        C = lambda q: (sig(q[0] * x + q[1]) - y) ** 2
        close(ex.neuron_grads(w, b, x, y), nd(C, [w, b]), f"(dC/dw, dC/db) at w={w}, b={b}, x={x}, y={y}")


def t_grad():
    f = lambda p: p[0] ** 2 * p[1] + 3 * p[1]
    for p in [np.array([2.0, 1.0]), np.array([-1.5, 0.3])]:
        close(ex.grad_f(p.copy()), nd(f, p), f"gradient at {p}")


def t_linear():
    rng = np.random.default_rng(0)
    W, x, b, y = rng.normal(size=(3, 4)), rng.normal(size=4), rng.normal(size=3), np.array([0.0, 1.0, 0.0])
    C = lambda W, x, b: np.sum((sig(W @ x + b) - y) ** 2)
    a = sig(W @ x + b); delta = 2 * (a - y) * a * (1 - a)
    dW, db, dx = ex.linear_backward(W, x, delta)
    close(dW, nd(lambda q: C(q, x, b), W), "dC/dW")
    close(db, nd(lambda q: C(W, x, q), b), "dC/db")
    close(dx, nd(lambda q: C(W, q, b), x), "dC/dx")


def t_softmax():
    rng = np.random.default_rng(1)
    for _ in range(3):
        z = rng.normal(size=5) * 3; lab = int(rng.integers(5))
        C = lambda q: -np.log(np.exp(q - q.max())[lab] / np.exp(q - q.max()).sum())
        close(ex.softmax_ce_grad(z.copy(), lab), nd(C, z), "softmax + cross-entropy gradient")
    big = ex.softmax_ce_grad(np.array([1000.0, 0.0]), 0)
    assert np.all(np.isfinite(big)), "overflow: subtract z.max() before np.exp"


print("P00b - derivatives")
test("num_deriv (central difference)", t_num, "(f(x + h) - f(x - h)) / (2 * h)")
test("sigmoid_prime", t_sig, "s = 1/(1+np.exp(-z)); return s * (1 - s)")
test("relu_prime", t_relu, "(z > 0).astype(float)")
test("neuron_grads (chain rule)", t_neuron, "z = w*x + b; a = sigma(z); dC/dw = 2(a-y) * a(1-a) * x;  dC/db: same with 1 instead of x")
test("grad_f (partial derivatives)", t_grad, "df/dx: treat y as a constant. df/dy: treat x as a constant")
test("linear_backward (matrices)", t_linear, "np.outer(delta, x), delta, W.T @ delta")
test("softmax_ce_grad", t_softmax, "p = softmax(z); p[label] -= 1")
print(f"\n{passed}/{total} passed" + ("  -> P00b complete! Move on to P00c." if passed == total else ""))
