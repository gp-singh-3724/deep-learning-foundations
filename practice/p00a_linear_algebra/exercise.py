"""P00a - Linear algebra (recap).

Write each operation YOURSELF with plain Python loops or simple NumPy (sums, indexing). Do NOT use @, np.dot,
np.matmul or np.linalg in your answers unless the docstring says you may: the checker compares you against them.
Run from the repo root:
    .venv/bin/python practice/p00a_linear_algebra/check.py

Rules: don't read 00a-linear-algebra-recap/code/checks.py until the checker passes.
"""
import numpy as np


def dot(a, b):
    """sum_i a[i] * b[i] for two 1-D arrays of the same length.  (README §2)"""
    # TODO
    dot_product = 0
    for i in range(len(a)):
        dot_product += a[i] * b[i]
    return dot_product


def cosine_similarity(a, b):
    """cos(theta) = a.b / (|a| |b|). Use your dot().  (README §2)"""
    # TODO
    raise NotImplementedError


def matvec_rows(W, x):
    """W @ x by the ROW view: output i = dot(row i of W, x).  Shape (m, n) @ (n,) -> (m,).  (README §3)"""
    # TODO
    raise NotImplementedError


def matvec_cols(W, x):
    """W @ x by the COLUMN view: x[0]*column 0 + x[1]*column 1 + ...  (README §3)"""
    # TODO
    raise NotImplementedError


def matmul(A, B):
    """A @ B with loops: entry (i, j) = dot(row i of A, column j of B).
    Raise ValueError if the inner sizes don't match.  (README §4)
    """
    # TODO
    raise NotImplementedError


def collapse_linear(W1, b1, W2, b2):
    """Two linear layers with NO activation, x -> W2 (W1 x + b1) + b2, are ONE layer W x + b.
    Return (W, b). You may use @ here.  (README §4)
    """
    # TODO
    raise NotImplementedError


def power_iteration(A, steps=200):
    """Largest eigenvalue (by size) and its eigenvector of a symmetric matrix A, by repeated multiplication:
    start from v = ones, then repeat: v = A @ v; v = v / |v|.  Finally lambda = v . (A v).
    Return (lambda, v). You may use @ and np.linalg.norm here.  (README §6)
    """
    # TODO
    raise NotImplementedError


def low_rank(W, k):
    """Best rank-k approximation of W. You may use np.linalg.svd(W, full_matrices=False) here:
    keep the top k singular values and vectors and multiply them back together.  (README §7)
    """
    # TODO
    raise NotImplementedError
