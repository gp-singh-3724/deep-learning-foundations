"""P00b - Derivatives (calculus recap).

Write each derivative BY HAND (from the rules in 00b-calculus-recap/README.md), not by nudging, except in
num_deriv, which IS nudging. The checker then tests your formulas against nudging. Run from the repo root:
    .venv/bin/python practice/p00b_derivatives/check.py

Rules: NumPy only. Don't read 00b-calculus-recap/code/checks.py until the checker passes.
"""
import numpy as np


def num_deriv(f, x, h=1e-5):
    """The derivative of f at x by CENTRAL difference: (f(x+h) - f(x-h)) / (2h).  (README §1)"""
    # TODO
    raise NotImplementedError


def sigmoid_prime(z):
    """d/dz sigma(z). Write it using sigma itself. Must work for numbers and arrays.  (README §2)"""
    # TODO
    raise NotImplementedError


def relu_prime(z):
    """d/dz max(0, z): 1 where z > 0, else 0. Must work for arrays. Return floats.  (README §2)"""
    # TODO
    raise NotImplementedError


def neuron_grads(w, b, x, y):
    """One neuron and its cost:  C = (sigma(w*x + b) - y)**2   (all plain numbers).
    Return (dC/dw, dC/db) using the CHAIN RULE: dC/da * da/dz * dz/dw.  (README §3)
    """
    # TODO
    raise NotImplementedError


def grad_f(p):
    """f(x, y) = x**2 * y + 3*y, at the point p = np.array([x, y]).
    Return the gradient np.array([df/dx, df/dy]).  (README §4)
    """
    # TODO
    raise NotImplementedError


def linear_backward(W, x, delta):
    """A layer z = W @ x + b, and delta = dC/dz (shape (n_out,)) is given.
    Return (dC/dW, dC/db, dC/dx), with shapes W.shape, (n_out,), x.shape.  (README §5)
    Hint: one is an outer product, one is delta itself, one needs W transposed.
    """
    # TODO
    raise NotImplementedError


def softmax_ce_grad(z, label):
    """p = softmax(z) = exp(z) / sum(exp(z));  C = -log(p[label]).
    Return dC/dz (same shape as z). Subtract z.max() before exp to avoid overflow.  (README §2, §5)
    """
    # TODO
    raise NotImplementedError
