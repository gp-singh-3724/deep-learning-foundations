"""Checker for P02c. Run from the repo root:  .venv/bin/python practice/p02c_logistic_regression/check.py"""
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets  # noqa: E402
import exercise as ex  # noqa: E402

passed, total = 0, 0
results = {}


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)    # overflow / log(0) counts as a failure
            fn()
        passed += 1; print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def ref_cost(w, b, X, Y):
    z = (w.T @ X + b).ravel(); y = Y.ravel()
    return float(np.mean(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)))


def t_sigmoid():
    assert abs(float(ex.sigmoid(0.0)) - 0.5) < 1e-12, "sigmoid(0) should be 0.5"
    z = np.array([-2.0, 0.5, 3.0])
    assert np.allclose(ex.sigmoid(z), 1 / (1 + np.exp(-z))), "wrong values for [-2, 0.5, 3]"
    s = ex.sigmoid(np.array([-1000.0, 1000.0]))
    assert np.allclose(s, [0.0, 1.0]) and np.all(np.isfinite(s)), f"sigmoid([-1000, 1000]) gave {s}"


def t_standardize():
    rng = np.random.default_rng(1)
    A = rng.normal(5, 3, size=(4, 50)); B = rng.normal(5, 3, size=(4, 20))
    As, Bs = ex.standardize(A, B)
    assert As.shape == A.shape and Bs.shape == B.shape, "shapes must not change"
    assert np.allclose(As.mean(axis=1), 0) and np.allclose(As.std(axis=1), 1), "each TRAIN row needs mean 0, std 1"
    exp = (B - A.mean(axis=1, keepdims=True)) / A.std(axis=1, keepdims=True)
    assert np.allclose(Bs, exp), "the TEST set must use the TRAIN mean and std"


def t_init():
    w, b = ex.initialize_with_zeros(3)
    assert np.shape(w) == (3, 1) and not np.any(w) and float(b) == 0.0, f"got w {np.shape(w)}, b {b}"


def t_propagate():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3, 7)); Y = (rng.random((1, 7)) > 0.5).astype(float)
    w = rng.normal(size=(3, 1)); b = 0.3
    grads, cost = ex.propagate(w, b, X, Y)
    assert abs(cost - ref_cost(w, b, X, Y)) < 1e-9, f"cost {cost} != expected {ref_cost(w, b, X, Y)}"
    dw, db = np.asarray(grads["dw"]), float(grads["db"])
    assert dw.shape == (3, 1), f"dw shape should be (3, 1), got {dw.shape}"
    eps, num = 1e-6, np.zeros((3, 1))
    for i in range(3):                       # the checker NUDGES each weight: your formula must agree
        wp, wm = w.copy(), w.copy(); wp[i] += eps; wm[i] -= eps
        num[i] = (ref_cost(wp, b, X, Y) - ref_cost(wm, b, X, Y)) / (2 * eps)
    numb = (ref_cost(w, b + eps, X, Y) - ref_cost(w, b - eps, X, Y)) / (2 * eps)
    assert np.allclose(dw, num, atol=1e-7), f"dw {dw.ravel()} but nudging gives {num.ravel()}"
    assert abs(db - numb) < 1e-7, f"db {db} but nudging gives {numb}"


def train(name, data, lr, iters, need, scale):
    Xtr, Ytr, Xte, Yte = data
    if scale:
        Xtr, Xte = ex.standardize(Xtr, Xte)
    w, b = ex.initialize_with_zeros(Xtr.shape[0])
    w, b, costs = ex.optimize(w, b, Xtr, Ytr, iters, lr)
    assert len(costs) == iters, f"costs should have {iters} entries, got {len(costs)}"
    assert costs[-1] < costs[0], "the cost went UP: check the sign of the update"
    p = ex.predict(w, b, Xte)
    assert np.shape(p) == np.shape(Yte), f"predict shape {np.shape(p)} != {np.shape(Yte)}"
    acc = 100 * np.mean(p == Yte); tr = 100 * np.mean(ex.predict(w, b, Xtr) == Ytr)
    print(f"        {name}: train {tr:.1f}%  test {acc:.1f}%  (final cost {costs[-1]:.4f})")
    assert acc >= need, f"test accuracy {acc:.1f}% < {need}%"
    results[name] = (w, b, costs, Xtr, Ytr, acc)


def draw():
    if len(results) < 3:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    w, b, _, X, Y, acc = results["toy"]
    g1, g2 = np.meshgrid(np.linspace(X[0].min() - 1, X[0].max() + 1, 200), np.linspace(X[1].min() - 1, X[1].max() + 1, 200))
    P = ex.sigmoid(w[0, 0] * g1 + w[1, 0] * g2 + b)
    cs = ax[0].contourf(g1, g2, P, levels=20, cmap="RdBu_r", alpha=0.6); fig.colorbar(cs, ax=ax[0], label="P(y=1)")
    ax[0].contour(g1, g2, P, levels=[0.5], colors="k")
    ax[0].scatter(X[0], X[1], c=Y.ravel(), cmap="RdBu_r", edgecolor="k", s=14)
    ax[0].set_title(f"toy: YOUR line w^T x + b = 0 (test {acc:.1f}%)"); ax[0].set_xlabel("x1 (scaled)"); ax[0].set_ylabel("x2 (scaled)")
    for k in results:
        c = results[k][2]; ax[1].plot(np.array(c) / c[0], label=k)
    ax[1].set_yscale("log"); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("cost / first cost"); ax[1].legend()
    ax[1].set_title("YOUR gradient descent: cost falls")
    w = results["mnist_3v5"][0]; v = np.abs(w).max()
    im = ax[2].imshow(w.reshape(28, 28), cmap="RdBu_r", vmin=-v, vmax=v); fig.colorbar(im, ax=ax[2])
    ax[2].set_title(f"mnist 3 vs 5: YOUR 784 weights as an image\nred = votes '5', blue = votes '3' (test {results['mnist_3v5'][5]:.1f}%)")
    ax[2].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "my_logreg.png"), dpi=120); plt.close(fig)
    print("        -> drew practice/p02c_logistic_regression/my_logreg.png  (open it!)")


print("P02c - logistic regression")
test("sigmoid", t_sigmoid, "for z >= 0 use 1/(1+e^-z), for z < 0 use e^z/(1+e^z); np.where needs care, or use np.exp(-np.logaddexp(0, -z))")
test("standardize", t_standardize, "mu = X_train.mean(axis=1, keepdims=True); sd = X_train.std(axis=1, keepdims=True)")
test("initialize_with_zeros", t_init, "np.zeros((dim, 1)), 0.0")
test("propagate", t_propagate, "dJ/dz = A - Y (derive it!); dw = X @ (A - Y).T / m; db = mean(A - Y). For the cost, clip A into [1e-12, 1-1e-12] before log")
test("toy (2 features)", lambda: train("toy", datasets.load_toy(), 0.5, 500, 92, True), "check optimize: update w AND b every iteration")
test("breast cancer (30 features)", lambda: train("cancer", datasets.load_cancer(), 0.5, 2000, 93, True), "did you standardize? raw features range from 0.001 to 4000")
test("mnist 3 vs 5 (784 pixels)", lambda: train("mnist_3v5", datasets.load_mnist_3v5(), 0.1, 500, 94, False), "pixels are already 0..1: no standardizing here")
draw()
print(f"\n{passed}/{total} passed" + ("  -> P02c complete! Compare: one neuron, no hidden layer, already this good." if passed == total else ""))
