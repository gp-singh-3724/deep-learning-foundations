"""Checker for P00a. Run from the repo root:  .venv/bin/python practice/p00a_linear_algebra/check.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exercise as ex  # noqa: E402

passed, total = 0, 0
rng = np.random.default_rng(0)


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        fn(); passed += 1; print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def close(a, b, what, tol=1e-9):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{what}: shape {a.shape}, expected {b.shape}"
    assert np.max(np.abs(a - b)) < tol, f"{what}: yours {np.round(a, 4)}, expected {np.round(b, 4)}"


def t_dot():
    close(ex.dot(np.array([3.0, 4.0]), np.array([4.0, 3.0])), 24.0, "(3,4)·(4,3)")
    a, b = rng.normal(size=50), rng.normal(size=50)
    close(ex.dot(a, b), a @ b, "random vectors")
    close(ex.dot(np.array([3.0, 4.0]), np.array([-4.0, 3.0])), 0.0, "perpendicular vectors")


def t_cos():
    close(ex.cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 1.0])), np.cos(np.pi / 4), "(1,0) vs (1,1): 45°")
    close(ex.cosine_similarity(np.array([2.0, 2.0]), np.array([5.0, 5.0])), 1.0, "same direction, different lengths")
    close(ex.cosine_similarity(np.array([1.0, 2.0]), np.array([-1.0, -2.0])), -1.0, "opposite")


def t_rows():
    W, x = rng.normal(size=(3, 5)), rng.normal(size=5)
    close(ex.matvec_rows(W, x), W @ x, "W x (row view)")


def t_cols():
    W, x = rng.normal(size=(4, 2)), rng.normal(size=2)
    close(ex.matvec_cols(W, x), W @ x, "W x (column view)")


def t_matmul():
    A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    close(ex.matmul(A, B), A @ B, "A B")
    try:
        ex.matmul(A, rng.normal(size=(3, 2)))
    except ValueError:
        return
    raise AssertionError("(3×4)(3×2) must raise ValueError: the inner sizes 4 and 3 don't match")


def t_collapse():
    W1, b1, W2, b2 = rng.normal(size=(16, 8)), rng.normal(size=16), rng.normal(size=(5, 16)), rng.normal(size=5)
    W, b = ex.collapse_linear(W1, b1, W2, b2)
    close(np.shape(W), (5, 8), "shape of the combined W")
    for _ in range(3):
        x = rng.normal(size=8)
        close(W @ x + b, W2 @ (W1 @ x + b1) + b2, "one layer vs two", 1e-8)


def t_power():
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    lam, v = ex.power_iteration(A)
    close(lam, 3.0, "top eigenvalue of [[2,1],[1,2]]", 1e-6)
    close(np.abs(v), [1 / np.sqrt(2)] * 2, "its eigenvector (up to sign)", 1e-6)
    M = rng.normal(size=(6, 6)); S = M @ M.T
    lam, v = ex.power_iteration(S, steps=2000)
    close(lam, np.linalg.eigvalsh(S).max(), "top eigenvalue of a random symmetric matrix", 1e-6)
    close(S @ v, lam * v, "A v = λ v", 1e-5)


def t_lowrank():
    W = rng.normal(size=(8, 6))
    for k in [1, 3, 6]:
        Wk = ex.low_rank(W, k)
        close(np.shape(Wk), W.shape, "shape")
        assert np.linalg.matrix_rank(Wk) == k, f"rank should be {k}, got {np.linalg.matrix_rank(Wk)}"
        S = np.linalg.svd(W, compute_uv=False)
        close(np.linalg.norm(W - Wk), np.sqrt(np.sum(S[k:] ** 2)), f"rank-{k} error should be the Eckart–Young minimum", 1e-8)


print("P00a - linear algebra")
test("dot", t_dot, "a loop over i, adding a[i] * b[i]")
test("cosine_similarity", t_cos, "dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)))")
test("matvec_rows", t_rows, "np.array([dot(W[i], x) for i in range(W.shape[0])])")
test("matvec_cols", t_cols, "start from zeros(m), then add x[j] * W[:, j] for every j")
test("matmul", t_matmul, "check A.shape[1] == B.shape[0]; C[i, j] = dot(A[i], B[:, j])")
test("collapse_linear", t_collapse, "W = W2 @ W1, b = W2 @ b1 + b2")
test("power_iteration", t_power, "v = np.ones(n); loop: v = A @ v; v /= np.linalg.norm(v). Then lam = v @ (A @ v)")
test("low_rank", t_lowrank, "U, S, Vt = svd(W); return U[:, :k] @ np.diag(S[:k]) @ Vt[:k]")
print(f"\n{passed}/{total} passed" + ("  -> P00a complete! Move on to P00b." if passed == total else ""))
