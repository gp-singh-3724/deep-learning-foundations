"""P02c - Logistic regression (Andrew Ng, DLS Course 1, Week 2).

Logistic regression is ONE neuron with a sigmoid:   z = w^T x + b,   a = sigma(z) = P(y = 1 | x)
and the cross-entropy cost:   J = -(1/m) * sum[ y log a + (1 - y) log(1 - a) ]

Before you code propagate(): derive dJ/dz for ONE example on paper with the chain rule
(dJ/da * da/dz). The answer is surprisingly short. Then dJ/dw and dJ/db follow from z = w^T x + b.

Shapes (column convention, like Ng):  X (n_x, m)   Y (1, m)   w (n_x, 1)   b a plain number

Fill in every TODO (NumPy only, no loops over examples), then run from the repo root:
    .venv/bin/python practice/p02c_logistic_regression/check.py
The checker trains YOUR model on three datasets (see datasets.py) and draws practice/p02c_logistic_regression/my_logreg.png
"""
import numpy as np


def sigmoid(z):
    """1 / (1 + e^(-z)), element-wise, for a number or an array.
    Must not overflow or warn for z = -1000 or z = +1000 (hint: np.exp of a huge positive number overflows).
    """
    # TODO
    raise NotImplementedError


def standardize(X_train, X_test):
    """Make every feature (every ROW) have mean 0 and standard deviation 1, using the TRAINING set's
    mean and std for BOTH sets (the test set must not leak into the scaling).
    Return (X_train_scaled, X_test_scaled).
    """
    # TODO
    raise NotImplementedError


def initialize_with_zeros(dim):
    """Return w of shape (dim, 1) filled with zeros, and b = 0.0.
    (For logistic regression zeros are fine. Ask yourself why they are NOT fine for a hidden layer.)
    """
    # TODO
    raise NotImplementedError


def propagate(w, b, X, Y):
    """One forward and one backward pass over all m examples.
    Forward:  A = sigmoid(w^T X + b)  shape (1, m);  cost J as in the module docstring (a plain float).
    Backward: dw = dJ/dw shape (n_x, 1),  db = dJ/db a plain float.
    Return ({"dw": dw, "db": db}, cost).
    """
    # TODO
    raise NotImplementedError


def optimize(w, b, X, Y, num_iterations, learning_rate):
    """Gradient descent: repeat num_iterations times  w <- w - lr * dw,  b <- b - lr * db.
    Return (w, b, costs) where costs is a list with the cost of EVERY iteration (length num_iterations).
    """
    # TODO
    raise NotImplementedError


def predict(w, b, X):
    """Return an array of shape (1, m) holding 1.0 where sigmoid(w^T X + b) > 0.5, else 0.0."""
    # TODO
    raise NotImplementedError
