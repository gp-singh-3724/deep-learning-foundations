"""Checker for P00c. Run from the repo root:  .venv/bin/python practice/p00c_probability/check.py"""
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
    assert np.all(np.isfinite(a)), f"{what}: got non-finite values {a} (overflow?)"
    assert np.max(np.abs(a - b)) < tol, f"{what}: yours {np.round(a, 5)}, expected {np.round(b, 5)}"


def t_meanvar():
    x = rng.exponential(2.0, 1000)
    m, v = ex.mean_var(x)
    close([m, v], [x.mean(), x.var()], "(mean, variance)", 1e-8)
    close(ex.mean_var(np.array([2.0, 4.0, 6.0])), [4.0, 8 / 3], "[2, 4, 6]")


def t_bayes():
    close(ex.bayes_posterior(0.01, 0.95, 0.95), 0.95 * 0.01 / (0.95 * 0.01 + 0.05 * 0.99), "1% prior, 95%/95% test (≈ 0.161)")
    close(ex.bayes_posterior(0.5, 0.9, 0.9), 0.9, "50% prior, 90%/90% test")
    close(ex.bayes_posterior(0.1, 1.0, 0.8), 0.1 / (0.1 + 0.2 * 0.9), "perfect sensitivity, 80% specificity")


def t_softmax():
    z = np.array([2.0, 1.0, 0.1])
    e = np.exp(z) / np.exp(z).sum()
    close(ex.softmax(z), e, "softmax([2, 1, 0.1])")
    close(np.sum(ex.softmax(rng.normal(size=7))), 1.0, "sums to 1")
    close(ex.softmax(np.array([1000.0, 999.0])), [1 / (1 + np.exp(-1)), 1 - 1 / (1 + np.exp(-1))], "no overflow for [1000, 999]")
    close(ex.softmax(z, T=2.0), np.exp(z / 2) / np.exp(z / 2).sum(), "temperature 2")


def t_ce():
    z = np.array([2.0, 0.5, -1.0, 0.3])
    close(ex.cross_entropy(z, 2), -np.log(np.exp(z[2]) / np.exp(z).sum()), "cross_entropy(z, 2)")
    close(ex.cross_entropy(np.array([1000.0, 0.0]), 1), 1000.0, "stable for [1000, 0], label 1", 1e-6)
    close(ex.cross_entropy(np.array([0.0, 0.0, 0.0, 0.0]), 0), np.log(4), "equal scores → log K")


def t_entropy():
    close(ex.entropy_bits(np.array([0.5, 0.5])), 1.0, "fair coin")
    close(ex.entropy_bits(np.full(10, 0.1)), np.log2(10), "uniform over 10")
    close(ex.entropy_bits(np.array([1.0, 0.0, 0.0])), 0.0, "certain outcome (0 log 0 = 0)")
    close(ex.entropy_bits(np.array([0.5, 0.25, 0.25])), 1.5, "[1/2, 1/4, 1/4]")


def t_kl():
    p, q = np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.3, 0.2])
    close(ex.kl_divergence(p, q), np.sum(p * np.log(p / q)), "KL(p‖q)")
    close(ex.kl_divergence(p, p), 0.0, "KL(p‖p) = 0")
    close(ex.kl_divergence(np.array([1.0, 0.0]), np.array([0.5, 0.5])), np.log(2), "terms with p = 0 count as 0")
    assert ex.kl_divergence(p, q) != ex.kl_divergence(q, p), "KL should NOT be symmetric"


def t_ece():
    conf = np.array([0.95, 0.95, 0.95, 0.95, 0.55, 0.55, 1.0]); correct = np.array([1, 1, 1, 0, 1, 0, 1], dtype=bool)
    exp = (4 / 7) * abs(0.75 - 0.95) + (2 / 7) * abs(0.5 - 0.55) + (1 / 7) * abs(1.0 - 1.0)
    close(ex.expected_calibration_error(conf, correct), exp, "small hand example")
    c = rng.uniform(0, 1, 20000); ok = rng.random(20000) < c
    assert ex.expected_calibration_error(c, ok) < 0.02, "a perfectly calibrated random model should have ECE ≈ 0"
    assert ex.expected_calibration_error(np.full(1000, 0.99), np.arange(1000) < 600) > 0.38, "99% confident but 60% right → ECE 0.39"


print("P00c - probability")
test("mean_var", t_meanvar, "m = np.sum(x) / len(x);  v = np.sum(x**2) / len(x) - m**2")
test("bayes_posterior", t_bayes, "P(pos) = sens*prior + (1 - spec)*(1 - prior);  return sens*prior / P(pos)")
test("softmax", t_softmax, "z = z / T; e = np.exp(z - z.max()); return e / e.sum()")
test("cross_entropy", t_ce, "m = z.max(); return m + np.log(np.sum(np.exp(z - m))) - z[label]")
test("entropy_bits", t_entropy, "keep only p > 0, then -np.sum(p * np.log2(p))")
test("kl_divergence", t_kl, "m = p > 0; np.sum(p[m] * np.log(p[m] / q[m]))")
test("expected_calibration_error", t_ece, "bin index = np.minimum((conf * bins).astype(int), bins - 1)")
print(f"\n{passed}/{total} passed" + ("  -> P00c complete! Move on to P01." if passed == total else ""))
