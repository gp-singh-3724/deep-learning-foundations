"""P00c - Probability (recap).

Write each function YOURSELF with basic NumPy (np.exp, np.log, np.sum, np.mean, ...). Do not use scipy.
Run from the repo root:
    .venv/bin/python practice/p00c_probability/check.py

Rules: don't read 00c-probability-recap/code/checks.py until the checker passes.
"""
import numpy as np


def mean_var(x):
    """Return (mean, variance) of a 1-D array, using Var = E[x^2] - E[x]^2. No np.mean / np.var shortcuts for
    the variance: compute it from the formula.  (README §2)
    """
    # TODO
    raise NotImplementedError


def bayes_posterior(prior, sensitivity, specificity):
    """P(condition | positive test).
    prior = P(condition), sensitivity = P(positive | condition), specificity = P(negative | no condition).
    Use Bayes: P(A|B) = P(B|A) P(A) / P(B), where P(positive) comes from BOTH ways of testing positive.  (README §1)
    """
    # TODO
    raise NotImplementedError


def softmax(z, T=1.0):
    """Softmax of a 1-D array of scores with temperature T: p_i = exp(z_i/T) / sum_j exp(z_j/T).
    Must not overflow for z = [1000, 999]: subtract the max first.  (README §4)
    """
    # TODO
    raise NotImplementedError


def cross_entropy(z, label):
    """Cross-entropy cost for raw scores z (1-D) and the correct class index `label`:  -log softmax(z)[label].
    Compute it STABLY as logsumexp(z) - z[label], where logsumexp(z) = m + log(sum(exp(z - m))), m = max(z).
    Must work for z = [1000, 0] with label 1 (answer 1000).  (README §6)
    """
    # TODO
    raise NotImplementedError


def entropy_bits(p):
    """Entropy of a probability vector p in BITS: -sum p log2 p, treating 0 * log 0 as 0.  (README §6)"""
    # TODO
    raise NotImplementedError


def kl_divergence(p, q):
    """KL(p || q) = sum p log(p / q) in nats (natural log), treating terms with p = 0 as 0.  (README §6)"""
    # TODO
    raise NotImplementedError


def expected_calibration_error(conf, correct, bins=10):
    """ECE: split predictions into `bins` equal-width confidence bins (0-0.1, 0.1-0.2, ...; a confidence of exactly
    1.0 goes in the last bin). For each non-empty bin: |accuracy in bin - mean confidence in bin|, weighted by the
    fraction of predictions in that bin. Sum them.
    conf: 1-D array of confidences in [0, 1];  correct: 1-D boolean array.  (README §7)
    """
    # TODO
    raise NotImplementedError
