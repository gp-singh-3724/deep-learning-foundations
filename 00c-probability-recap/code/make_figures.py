"""Figures for the probability recap, including measured MNIST experiments:
  - how uncertain (entropy) the network is on images it gets right vs wrong            (p5)
  - calibration: when it says 90%, is it right 90% of the time? + temperature scaling  (p6)

Run from the repo root:  .venv/bin/python 00c-probability-recap/code/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
DATA = os.path.join(os.path.dirname(HERE), "data")
C1, C2, C3, C4 = "#4C72B0", "#DD8452", "#55A868", "#C44E52"
rng = np.random.default_rng(0)


def softmax(Z, T=1.0):
    Z = Z / T; E = np.exp(Z - Z.max(0)); return E / E.sum(0)


def p1_distributions():
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].bar(["0 (tails)", "1 (heads)"], [0.7, 0.3], color=[C1, C2]); ax[0].set_ylim(0, 1)
    ax[0].set_title("Bernoulli(p = 0.3): one yes/no event\n(dropout keeps each neuron with prob p)", fontsize=10)
    probs = np.array([0.02, 0.01, 0.05, 0.03, 0.6, 0.02, 0.01, 0.06, 0.05, 0.15])
    ax[1].bar(range(10), probs, color=C1); ax[1].set_xticks(range(10)); ax[1].set_xlabel("digit")
    ax[1].set_title("Categorical: one of K classes, probs sum to 1\n(a classifier's output: 'probably a 4, maybe a 9')", fontsize=10)
    x = np.linspace(-4, 4, 400)
    for mu, s, col in [(0, 1, C1), (0, 0.5, C3), (1.5, 1, C4)]:
        ax[2].plot(x, np.exp(-0.5 * ((x - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi)), color=col, lw=2, label=f"N(μ={mu}, σ={s})")
    ax[2].hist(rng.normal(0, 1, 20000), bins=60, density=True, color=C1, alpha=.25, label="20,000 samples of N(0,1)")
    ax[2].legend(fontsize=8); ax[2].set_title("Gaussian (normal): the bell curve\n(weight initialisation, noise)", fontsize=10)
    ax[3].hist(rng.uniform(-1, 1, 20000), bins=40, density=True, color=C2, alpha=.6); ax[3].set_xlim(-1.5, 1.5)
    ax[3].set_title("Uniform(−1, 1): every value equally likely\n(another common initialisation)", fontsize=10)
    for a in ax:
        a.grid(alpha=.3); a.set_ylabel("probability (density)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p1_distributions.png"), dpi=130); plt.close(fig)


def p2_averages():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for B, col in [(1, C4), (4, C2), (32, C3), (256, C1)]:
        m = rng.exponential(2.0, (40000, B)).mean(1)
        ax[0].hist(m, bins=120, range=(0, 8), density=True, histtype="step", lw=2, color=col, label=f"mean of B = {B}: std {m.std():.2f}")
    ax[0].axvline(2, color="k", ls=":"); ax[0].legend(fontsize=8)
    ax[0].set_title("Averages of a SKEWED quantity: centred on the truth (2),\nspread shrinks like σ/√B, shape becomes a bell (CLT)", fontsize=10)
    n = rng.exponential(2.0, 5000); run = np.cumsum(n) / np.arange(1, 5001)
    ax[1].semilogx(np.arange(1, 5001), run, color=C1); ax[1].axhline(2, color="k", ls=":")
    ax[1].set_xlabel("number of samples averaged"); ax[1].set_ylabel("running average")
    ax[1].set_title("Law of large numbers: the average\nsettles on the expectation", fontsize=10)
    ns = np.array([4, 16, 64, 256, 784, 2048])
    stds = [np.std(rng.normal(size=(4000, n)).sum(1)) for n in ns]
    ax[2].loglog(ns, stds, "o-", color=C4, label="std of a sum of n independent N(0,1)")
    ax[2].loglog(ns, np.sqrt(ns), "k:", label="√n"); ax[2].legend(fontsize=8); ax[2].set_xlabel("n")
    ax[2].set_title("Variances add, so a sum of n terms has std √n\n(why init divides by √n; why SGD noise ∝ 1/√B)", fontsize=10)
    for a in ax:
        a.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p2_averages.png"), dpi=130); plt.close(fig)


def p3_softmax():
    z = np.array([3.0, 1.0, 0.2, -1.0, 2.2])
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    ax[0].bar(range(5), z, color=C2); ax[0].axhline(0, color="k", lw=.5); ax[0].set_title("raw scores z ('logits')\nany real numbers", fontsize=10)
    for a, T in zip(ax[1:], [0.3, 1.0, 5.0]):
        p = softmax(z[:, None], T).ravel(); a.bar(range(5), p, color=C1); a.set_ylim(0, 1)
        a.set_title(f"softmax with temperature T = {T}\n" + ("sharp: almost argmax" if T < 1 else "flat: almost uniform" if T > 1 else "the standard: pᵢ = e^zᵢ / Σ e^zⱼ"), fontsize=10)
        for i, v in enumerate(p):
            a.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for a in ax:
        a.set_xticks(range(5)); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_softmax.png"), dpi=130); plt.close(fig)


def p4_likelihood():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    data = rng.normal(3.0, 1.5, 40)
    xs = np.linspace(-2, 8, 300)
    for mu, col in [(1.5, C4), (data.mean(), C3), (4.5, C2)]:
        pdf = np.exp(-0.5 * ((xs - mu) / 1.5) ** 2) / (1.5 * np.sqrt(2 * np.pi))
        ll = np.sum(-0.5 * ((data - mu) / 1.5) ** 2 - np.log(1.5 * np.sqrt(2 * np.pi)))
        ax[0].plot(xs, pdf, color=col, lw=2, label=f"μ = {mu:.2f}: log-likelihood {ll:.1f}")
    ax[0].plot(data, np.zeros_like(data) + 0.005, "k|", ms=15, label="40 observed values")
    ax[0].legend(fontsize=8); ax[0].set_title("Likelihood: how probable is the DATA under each model?\nBest model = highest likelihood", fontsize=10)
    mus = np.linspace(0, 6, 300)
    ax[1].plot(mus, [np.sum(0.5 * ((data - m) / 1.5) ** 2) for m in mus], color=C1, lw=2, label="negative log-likelihood (Gaussian)")
    ax[1].plot(mus, [len(data) / 2 / 1.5 ** 2 * np.mean((data - m) ** 2) for m in mus], "k:", lw=2, label="squared error (scaled)")
    ax[1].axvline(data.mean(), color=C3, ls="--", label=f"minimum = sample mean {data.mean():.2f}")
    ax[1].set_xlabel("μ"); ax[1].legend(fontsize=8)
    ax[1].set_title("Minimising Gaussian NLL = minimising squared error:\nthe MSE cost IS maximum likelihood with Gaussian noise", fontsize=10)
    p = np.linspace(0.001, 1, 400)
    ax[2].plot(p, -np.log(p), color=C4, lw=2)
    for pv in [0.9, 0.5, 0.1, 0.01]:
        ax[2].plot(pv, -np.log(pv), "o", color=C4); ax[2].text(pv + 0.03, -np.log(pv) + 0.1, f"p = {pv} → cost {-np.log(pv):.2f}", fontsize=8)
    ax[2].set_xlabel("probability given to the CORRECT class"); ax[2].set_ylabel("−log p"); ax[2].set_ylim(0, 6)
    ax[2].set_title("Cross-entropy cost = −log p(correct):\nconfidently wrong is punished hardest", fontsize=10)
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p4_likelihood.png"), dpi=130); plt.close(fig)


def load():
    tr = datasets.MNIST(DATA, train=True, download=True); te = datasets.MNIST(DATA, train=False, download=True)
    f = lambda d: d.data.numpy().reshape(-1, 784).T / 255.0
    return f(tr), tr.targets.numpy(), f(te), te.targets.numpy()


def train(X, Y, epochs, hidden=256, lr=0.1, seed=0):
    r = np.random.default_rng(seed)
    W1 = r.normal(0, np.sqrt(2 / 784), (hidden, 784)); b1 = np.zeros((hidden, 1))
    W2 = r.normal(0, np.sqrt(2 / hidden), (10, hidden)); b2 = np.zeros((10, 1))
    for _ in range(epochs):
        order = r.permutation(X.shape[1])
        for k in range(0, X.shape[1], 64):
            i = order[k:k + 64]; x = X[:, i]; T = np.eye(10)[Y[i]].T
            h = np.maximum(0, W1 @ x + b1); P = softmax(W2 @ h + b2); d2 = (P - T) / len(i); d1 = (W2.T @ d2) * (h > 0)
            W2 -= lr * d2 @ h.T; b2 -= lr * d2.sum(1, keepdims=True); W1 -= lr * d1 @ x.T; b1 -= lr * d1.sum(1, keepdims=True)
    return lambda X: W2 @ np.maximum(0, W1 @ X + b1) + b2                 # returns the logits


def ece(P, Y, bins=10):
    conf, pred = P.max(0), P.argmax(0); e, rows = 0.0, []
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            a, c = np.mean(pred[m] == Y[m]), conf[m].mean(); e += m.mean() * abs(a - c); rows.append((lo + 0.5 / bins, a, c, m.sum()))
    return e, rows


def p5_p6_mnist(X, Y, Xt, Yt):
    Xtr, Ytr, Xv, Yv = X[:, :10000], Y[:10000], X[:, 50000:], Y[50000:]
    logits = train(Xtr, Ytr, epochs=60)                         # 10,000 images, 60 epochs: memorised → overconfident
    Lv, Lt = logits(Xv), logits(Xt)
    P = softmax(Lt); pred = P.argmax(0); right = pred == Yt
    H = -np.sum(P * np.log2(P + 1e-12), 0)
    print(f"p5: test accuracy {100 * right.mean():.2f}%. Entropy of the prediction: right answers {H[right].mean():.3f} bits, "
          f"wrong answers {H[~right].mean():.3f} bits (max possible log2(10) = 3.32)")
    print(f"    mean confidence: right answers {P.max(0)[right].mean():.3f}, wrong answers {P.max(0)[~right].mean():.3f}")
    nll = lambda L, Yy, T: -np.mean(np.log(softmax(L, T)[Yy, np.arange(len(Yy))] + 1e-12))
    Ts = np.linspace(0.5, 5, 451); Tbest = Ts[int(np.argmin([nll(Lv, Yv, T) for T in Ts]))]
    e1, r1 = ece(P, Yt); e2, r2 = ece(softmax(Lt, Tbest), Yt)
    print(f"p6: calibration error (ECE) {100 * e1:.2f}% → temperature T = {Tbest:.2f} (fitted on 10,000 held-out images) → {100 * e2:.2f}%;"
          f" test NLL {nll(Lt, Yt, 1):.3f} → {nll(Lt, Yt, Tbest):.3f}; accuracy unchanged {100 * np.mean(softmax(Lt, Tbest).argmax(0) == Yt):.2f}%")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].hist(H[right], bins=50, range=(0, 2.5), density=True, alpha=.6, color=C3, label=f"right ({right.sum():,}): mean {H[right].mean():.2f} bits")
    ax[0].hist(H[~right], bins=50, range=(0, 2.5), density=True, alpha=.6, color=C4, label=f"wrong ({(~right).sum():,}): mean {H[~right].mean():.2f} bits")
    ax[0].set_yscale("log"); ax[0].set_xlabel("entropy of the predicted distribution (bits)"); ax[0].legend(fontsize=8)
    ax[0].set_title("Uncertainty (entropy) of each test prediction:\nthe network is far less sure when it is wrong", fontsize=10)
    for a, rows, e, name in [(ax[1], r1, e1, "as trained (T = 1)"), (ax[2], r2, e2, f"after temperature scaling (T = {Tbest:.2f})")]:
        c = [r[0] for r in rows]; acc = [r[1] for r in rows]; conf = [r[2] for r in rows]
        a.bar(c, acc, width=0.09, color=C1, alpha=.8, label="actual accuracy in the bin")
        a.bar(c, np.array(conf) - np.array(acc), bottom=acc, width=0.09, color=C4, alpha=.35, label="gap to stated confidence")
        a.plot([0, 1], [0, 1], "k--", label="perfectly honest"); a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.set_xlabel("confidence the network states"); a.set_ylabel("how often it is right"); a.legend(fontsize=8, loc="upper left")
        a.set_title(f"Reliability diagram, {name}\ncalibration error (ECE) = {100 * e:.2f}%", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p5_mnist_uncertainty_calibration.png"), dpi=130); plt.close(fig)


def p6_information():
    p = np.array([0.6, 0.25, 0.1, 0.05]); q = np.array([0.25, 0.25, 0.25, 0.25])
    H = lambda d: -np.sum(d * np.log2(d)); CE = -np.sum(p * np.log2(q)); KL = np.sum(p * np.log2(p / q))
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.9))
    w = 0.38
    ax[0].bar(np.arange(4) - w / 2, p, w, color=C1, label=f"p (truth): entropy H(p) = {H(p):.2f} bits")
    ax[0].bar(np.arange(4) + w / 2, q, w, color=C2, label=f"q (model): entropy H(q) = {H(q):.2f} bits")
    ax[0].legend(fontsize=8); ax[0].set_xticks(range(4)); ax[0].set_title("Two distributions over 4 outcomes", fontsize=10)
    ax[1].barh(["cross-entropy H(p,q)", "= entropy H(p)", "+ KL(p‖q)"], [CE, H(p), KL], color=[C4, C1, C2])
    for i, v in enumerate([CE, H(p), KL]):
        ax[1].text(v + 0.03, i, f"{v:.3f} bits", va="center")
    ax[1].invert_yaxis(); ax[1].set_xlim(0, 2.5)
    ax[1].set_title("Cross-entropy = unavoidable surprise (entropy)\n+ extra surprise from using the wrong model (KL)", fontsize=10)
    ps = np.linspace(0.001, 0.999, 400)
    ax[2].plot(ps, -(ps * np.log2(ps) + (1 - ps) * np.log2(1 - ps)), color=C1, lw=2)
    ax[2].set_xlabel("P(heads)"); ax[2].set_ylabel("entropy (bits)")
    ax[2].set_title("Entropy of a coin: 0 when certain,\n1 bit (max) when 50/50", fontsize=10)
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p6_information.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    p1_distributions(); p2_averages(); p3_softmax(); p4_likelihood(); p6_information()
    p5_p6_mnist(*load())
    print("figures written to", FIG)
