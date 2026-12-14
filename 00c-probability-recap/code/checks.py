"""Probability recap: every claim in the README, checked numerically (exact formulas, or simulation with a tolerance).

Run from the repo root:  .venv/bin/python 00c-probability-recap/code/checks.py
"""
import numpy as np

rng = np.random.default_rng(0)


def ok(name, a, b, tol=1e-9):
    err = float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))
    print(f"   ✓ {name:72s} {np.round(np.asarray(a, dtype=float), 4)!s:>10} vs {np.round(np.asarray(b, dtype=float), 4)!s:>10}")
    assert err < tol, f"{name}: diff {err}"


def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()


# -----------------------------------------------------------------------------
def s1_basics():
    print("\n§1 PROBABILITY, CONDITIONAL PROBABILITY, BAYES")
    die = rng.integers(1, 7, 600_000)
    ok("P(die = 6) ≈ 1/6 (600,000 throws)", np.mean(die == 6), 1 / 6, 2e-3)
    ok("P(even AND > 3) = P({4, 6}) = 2/6", np.mean((die % 2 == 0) & (die > 3)), 2 / 6, 3e-3)
    ok("P(> 3 | even) = P(> 3 and even) / P(even) = (2/6)/(3/6)", np.mean(die[die % 2 == 0] > 3), 2 / 3, 3e-3)
    prior, sens, spec = 0.01, 0.95, 0.95             # a rare condition, a test that is 95% right both ways
    post = sens * prior / (sens * prior + (1 - spec) * (1 - prior))
    sick = rng.random(2_000_000) < prior
    pos = np.where(sick, rng.random(sick.size) < sens, rng.random(sick.size) < 1 - spec)
    ok("Bayes: P(sick | positive test), prior 1%, test 95% accurate → only ~16%", np.mean(sick[pos]), post, 4e-3)


# -----------------------------------------------------------------------------
def s2_expectation():
    print("\n§2 EXPECTATION AND VARIANCE")
    x = rng.exponential(2.0, 2_000_000)               # a skewed distribution: mean 2, variance 4
    ok("E[X] of an exponential(scale 2) = 2", x.mean(), 2.0, 1e-2)
    ok("Var[X] = E[X²] − E[X]² = 4", np.mean(x ** 2) - x.mean() ** 2, 4.0, 3e-2)
    y = rng.normal(5, 3, x.size)
    ok("linearity: E[3X + 2Y + 1] = 3E[X] + 2E[Y] + 1 = 17", np.mean(3 * x + 2 * y + 1), 17.0, 3e-2)
    ok("Var[aX] = a² Var[X]: Var[3X] = 9 × 4 = 36", np.var(3 * x), 36.0, 0.3)
    ok("independent: Var[X + Y] = Var X + Var Y = 4 + 9", np.var(x + y), 13.0, 0.1)
    n = 784
    s = rng.normal(size=(20_000, n)) @ np.ones(n)
    ok("sum of n independent N(0,1): Var = n, so std = √n = 28 (n = 784)", s.std(), np.sqrt(n), 0.4)
    w, a = rng.normal(0, 1 / np.sqrt(n), (20_000, n)), rng.normal(size=(20_000, n))
    ok("neuron at init: Var[Σ wᵢaᵢ] = n·Var(w)·Var(a) = 1 when Var(w) = 1/n", np.var(np.sum(w * a, 1)), 1.0, 0.03)


# -----------------------------------------------------------------------------
def s3_lln_clt():
    print("\n§3 AVERAGES: LAW OF LARGE NUMBERS AND CENTRAL LIMIT THEOREM")
    sigma = 2.0                                        # std of the exponential(2)
    for B in [1, 4, 32, 256]:
        means = rng.exponential(2.0, (40_000, B)).mean(1)
        ok(f"mean of B = {B:3d} samples: std = σ/√B = {sigma / np.sqrt(B):.3f}", means.std(), sigma / np.sqrt(B), 0.02)
    means = rng.exponential(2.0, (200_000, 64)).mean(1)
    z = (means - 2) / (2 / 8)
    ok("CLT: the mean of 64 skewed samples is ~ Gaussian: P(|Z| < 1.96) ≈ 0.95", np.mean(np.abs(z) < 1.96), 0.95, 6e-3)
    print("   → a mini-batch gradient is a mean of B per-image gradients: unbiased, with noise ∝ 1/√B (Chapter 3, Q5)")


# -----------------------------------------------------------------------------
def s4_softmax():
    print("\n§4 SOFTMAX: scores → probabilities")
    z = np.array([2.0, 1.0, 0.1, -1.0])
    p = softmax(z)
    ok("softmax sums to 1", p.sum(), 1.0)
    ok("all entries positive", (p > 0).all(), True)
    ok("adding a constant to every score changes nothing", softmax(z + 100), p, 1e-12)
    ok("ratios depend only on score DIFFERENCES: p₀/p₁ = e^(z₀−z₁) = e", p[0] / p[1], np.e, 1e-12)
    ok("temperature T → large: approaches uniform (T = 1000)", softmax(z, 1000), np.full(4, 0.25), 1e-3)
    ok("temperature T → 0: approaches argmax one-hot (T = 0.01)", softmax(z, 0.01), [1, 0, 0, 0], 1e-12)
    ok("2 classes: softmax([z, 0])[0] = sigmoid(z)", softmax([1.3, 0.0])[0], 1 / (1 + np.exp(-1.3)), 1e-12)
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp([1000.0, 999.0]) / np.exp([1000.0, 999.0]).sum()
    print(f"   naive exp(1000)/Σ gives {naive}  (overflow);  stable version (subtract the max) gives {softmax([1000.0, 999.0])}")


# -----------------------------------------------------------------------------
def s5_likelihood():
    print("\n§5 LIKELIHOOD: where cost functions come from")
    data = rng.normal(3.0, 1.5, 500)
    mus = np.linspace(1, 5, 4001)
    nll = [np.sum(0.5 * ((data - m) / 1.5) ** 2 + np.log(1.5 * np.sqrt(2 * np.pi))) for m in mus]
    ok("Gaussian maximum likelihood: best μ (by search) = the sample mean", mus[int(np.argmin(nll))], data.mean(), 1e-3)
    mse = [np.mean((data - m) ** 2) for m in mus]
    ok("…and the same μ minimises the squared error (MSE = Gaussian NLL + const)", mus[int(np.argmin(mse))], mus[int(np.argmin(nll))])
    ok("Gaussian MLE of σ² = mean of squared deviations", np.mean((data - data.mean()) ** 2), np.var(data))
    flips = rng.random(1000) < 0.3
    ps = np.linspace(0.01, 0.99, 9801)
    bnll = [-np.sum(flips * np.log(p) + (~flips) * np.log(1 - p)) for p in ps]
    ok("coin: best p = fraction of heads (binary cross-entropy = Bernoulli NLL)", ps[int(np.argmin(bnll))], flips.mean(), 1e-4)
    probs = rng.uniform(0.5, 0.99, 10000)
    print(f"   why logs: the product of 10,000 probabilities (one per training example) = {np.prod(probs)}, the smallest number a float64 can hold (underflow: the information is gone);"
          f" the sum of their logs = {np.sum(np.log(probs)):.1f} (fine)")


# -----------------------------------------------------------------------------
def s6_information():
    print("\n§6 ENTROPY, CROSS-ENTROPY, KL DIVERGENCE")
    H = lambda p: -np.sum(p[p > 0] * np.log2(p[p > 0]))
    ok("fair coin: entropy = 1 bit", H(np.array([0.5, 0.5])), 1.0)
    ok("uniform over 10 digits: entropy = log₂ 10 bits (the maximum)", H(np.full(10, 0.1)), np.log2(10))
    ok("certain outcome: entropy = 0", H(np.array([1.0, 0, 0])), 0.0)
    p = np.array([0.7, 0.2, 0.1]); q = np.array([0.5, 0.3, 0.2])
    CE = -np.sum(p * np.log(q)); Hn = -np.sum(p * np.log(p)); KL = np.sum(p * np.log(p / q))
    ok("cross-entropy = entropy + KL:  H(p, q) = H(p) + KL(p‖q)", CE, Hn + KL)
    print(f"   KL(p‖q) = {KL:.4f},  KL(q‖p) = {np.sum(q * np.log(q / p)):.4f}  → not symmetric (not a true distance)")
    kls = [np.sum(a * np.log(a / b)) for a, b in (rng.dirichlet(np.ones(5), 2) for _ in range(10000))]
    ok("KL ≥ 0 always (10,000 random pairs: smallest value ≥ 0)", min(kls) >= 0, True)
    z = np.array([2.0, 0.5, -1.0, 0.3]); y = 2
    ok("one-hot target: cross-entropy = −log p(correct class)", -np.sum(np.eye(4)[y] * np.log(softmax(z))), -np.log(softmax(z)[y]))
    lse = z.max() + np.log(np.sum(np.exp(z - z.max())))
    ok("computed stably as  logsumexp(z) − z_y", lse - z[y], -np.log(softmax(z)[y]), 1e-12)
    g = np.zeros(4)
    for i in range(4):
        e = np.zeros(4); e[i] = 1e-6
        g[i] = ((lse_ := (lambda v: np.log(np.sum(np.exp(v)))))(z + e) - (z + e)[y] - (lse_(z - e) - (z - e)[y])) / 2e-6
    ok("its gradient = softmax(z) − onehot(y)  (calculus recap §2)", g, softmax(z) - np.eye(4)[y], 1e-8)


if __name__ == "__main__":
    s1_basics(); s2_expectation(); s3_lln_clt(); s4_softmax(); s5_likelihood(); s6_information()
    print("\nAll claims checked. ✓")
