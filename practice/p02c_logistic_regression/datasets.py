"""Three binary datasets for logistic regression (given: nothing to write here).

Column convention, like Andrew Ng's course:  X has shape (n_x, m), one example per COLUMN;  Y has shape (1, m), 0 or 1.

1. toy        : two 2-D clouds of points. 2 features, so you can SEE the line the model learns.
2. cancer     : Breast Cancer Wisconsin (diagnostic), 569 tumours, 30 measured features. Y = 1 means malignant.
3. mnist_3v5  : MNIST digits 3 and 5 only, flattened to 784 pixels (0..1). Y = 1 means "it is a 5".
                Same shape of problem as Ng's cat / non-cat images: a flattened image in, one probability out.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_toy(m=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal([-1.0, -0.5], 0.8, size=(m // 2, 2))       # class 0
    b = rng.normal([1.2, 1.0], 0.8, size=(m // 2, 2))         # class 1
    X = np.vstack([a, b]).T
    Y = np.hstack([np.zeros(m // 2), np.ones(m // 2)])[None, :]
    p = rng.permutation(m)
    X, Y = X[:, p], Y[:, p]
    n = int(0.8 * m)
    return X[:, :n], Y[:, :n], X[:, n:], Y[:, n:]


def load_cancer(seed=0):
    from sklearn.datasets import load_breast_cancer      # bundled with scikit-learn: no download
    d = load_breast_cancer()
    X = d.data.T.astype(np.float64)                       # (30, 569)
    Y = (1 - d.target)[None, :].astype(np.float64)        # sklearn uses 1 = benign; we flip so 1 = malignant
    p = np.random.default_rng(seed).permutation(X.shape[1])
    X, Y = X[:, p], Y[:, p]
    n = int(0.8 * X.shape[1])
    return X[:, :n], Y[:, :n], X[:, n:], Y[:, n:]


def load_mnist_3v5():
    from common_data import load_mnist
    X, _, y, Xt, _, yt = load_mnist()
    keep, keept = np.isin(y, [3, 5]), np.isin(yt, [3, 5])
    return (X[:, keep], (y[keep] == 5)[None, :].astype(np.float64),
            Xt[:, keept], (yt[keept] == 5)[None, :].astype(np.float64))
