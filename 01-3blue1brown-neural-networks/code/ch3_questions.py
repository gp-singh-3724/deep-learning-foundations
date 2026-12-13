"""Experiments that answer my questions after Chapter 3 (backpropagation, intuitively).

  Q1 the cost VALUE vs its SENSITIVITY (gradient); why the choice of cost matters    -> figures/q3a_cost_vs_gradient.png
  Q2 backprop is the gradient calculator, not the loop: speed vs nudging each knob   (printed table)
  Q3 the exact relationship between the b, W and a gradients                         -> figures/q3c_levers.png
  Q4 weight = strength of a connection? bias = threshold?                            -> figures/q3d_weight_bias_meaning.png
  Q5 mini-batches and stochastic gradient descent                                    -> figures/q3e_minibatch.png

Pure NumPy on the CPU, so every formula is visible. The network is the video's 784-16-16-10 sigmoid network.
Run from the repo root:  .venv/bin/python 01-3blue1brown-neural-networks/code/ch3_questions.py
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures")
DATA = os.path.join(os.path.dirname(HERE), "data")
SIZES = [784, 16, 16, 10]


def load():
    tr = datasets.MNIST(DATA, train=True, download=True)
    te = datasets.MNIST(DATA, train=False, download=True)
    f = lambda d: (d.data.numpy().reshape(-1, 784).T / 255.0)        # columns = images (3Blue1Brown convention)
    return f(tr), tr.targets.numpy(), f(te), te.targets.numpy()


sig = lambda z: 1 / (1 + np.exp(-z))


def init(seed=0):
    rng = np.random.default_rng(seed)
    W = [rng.normal(0, 1, (n, m)) / np.sqrt(m) for m, n in zip(SIZES[:-1], SIZES[1:])]
    return W, [np.zeros((n, 1)) for n in SIZES[1:]]


def forward(W, b, X):
    a, zs = [X], []
    for Wl, bl in zip(W, b):
        zs.append(Wl @ a[-1] + bl); a.append(sig(zs[-1]))
    return a, zs


def cost(W, b, X, Y, kind="mse"):
    out = forward(W, b, X)[0][-1]; T = np.eye(10)[Y].T
    if kind == "mse":
        return np.mean(np.sum((out - T) ** 2, 0))
    return np.mean(-np.sum(T * np.log(out + 1e-12) + (1 - T) * np.log(1 - out + 1e-12), 0))


def backprop(W, b, X, Y, kind="mse"):
    """Returns dC/dW, dC/db (averaged over the columns of X) and the deltas dC/dz per layer and per image."""
    a, zs = forward(W, b, X); T = np.eye(10)[Y].T
    d = 2 * (a[-1] - T) * a[-1] * (1 - a[-1]) if kind == "mse" else (a[-1] - T)   # cross-entropy: sigma' cancels
    gW, gb, deltas = [None] * 3, [None] * 3, [None] * 3
    for l in range(2, -1, -1):
        deltas[l] = d
        gW[l] = d @ a[l].T / X.shape[1]; gb[l] = d.mean(1, keepdims=True)
        if l:
            d = (W[l].T @ d) * a[l] * (1 - a[l])
    return gW, gb, deltas, a


def acc(W, b, X, Y):
    return 100 * np.mean(forward(W, b, X)[0][-1].argmax(0) == Y)


def sgd(W, b, X, Y, batch, lr, epochs, kind="mse", seed=0, every=None, probe=None):
    rng = np.random.default_rng(seed); n = X.shape[1]; seen, log = 0, []
    for _ in range(epochs):
        order = rng.permutation(n)
        for k in range(0, n, batch):
            i = order[k:k + batch]
            gW, gb, _, _ = backprop(W, b, X[:, i], Y[i], kind)
            for l in range(3):
                W[l] -= lr * gW[l]; b[l] -= lr * gb[l]
            seen += len(i)
            if every and (seen // every) != ((seen - len(i)) // every):
                log.append((seen, probe(W, b)))
    return log


# ---------------------------------------------------------------------------
def q1(X, Y, Xt, Yt):
    W, b = init(); sgd(W, b, X, Y, 32, 3.0, 1)
    Xs, Ys = X[:, :1000], Y[:1000]
    C0 = cost(W, b, Xs, Ys); gW, gb, _, _ = backprop(W, b, Xs, Ys)
    g = np.concatenate([x.ravel() for x in gW + gb])
    print(f"Q1 trained 1 epoch. The COST is ONE number: C = {C0:.4f}.  The GRADIENT is {g.size:,} numbers, one per knob.")
    big = np.unravel_index(np.abs(gW[1]).argmax(), gW[1].shape)
    zero = tuple(np.argwhere(Xs.max(1) == 0)[0]) + (0,)             # a pixel that is black in all 1,000 images
    eps = 0.05
    for name, l, (j, k) in [("most sensitive weight", 1, big), ("weight from an always-black pixel", 0, (0, zero[0]))]:
        W[l][j, k] += eps; C1 = cost(W, b, Xs, Ys); W[l][j, k] -= eps
        print(f"   nudge the {name:34s} by {eps}: predicted ΔC = {gW[l][j, k] * eps:+.6f}, measured ΔC = {C1 - C0:+.6f}")

    W1, b1 = init(); W2, b2 = init()
    probe = lambda W, b: acc(W, b, Xt, Yt)
    lm = sgd(W1, b1, X, Y, 32, 3.0, 3, "mse", every=10000, probe=probe)
    lc = sgd(W2, b2, X, Y, 32, 0.5, 3, "ce", every=10000, probe=probe)
    print(f"   same network, same start, 3 epochs: squared-error cost → {lm[-1][1]:.2f}%, cross-entropy cost → {lc[-1][1]:.2f}%"
          f"   (after 10,000 images: {lm[0][1]:.1f}% vs {lc[0][1]:.1f}%)")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    cf = lambda w: 0.15 * w ** 4 - w ** 2 + 0.3 * w + 2.5
    dC = lambda w: 0.6 * w ** 3 - 2 * w + 0.3
    w = np.linspace(-3, 3, 300); ax[0].plot(w, cf(w), "k")
    roots = np.sort(np.roots([0.15, 0, -1, 0.3, 2.5 - 1.6]).real)      # every weight where the cost is exactly 1.6
    for w0, col, dx, dy in [(roots[0], "#C44E52", 0.3, 1.2), (roots[1], "#4C72B0", 0.2, -0.9)]:
        c0 = cf(w0)
        ax[0].plot(w0, c0, "o", color=col); ax[0].plot([w0 - .4, w0 + .4], [c0 - .4 * dC(w0), c0 + .4 * dC(w0)], color=col, lw=2.5)
        ax[0].text(w0 + dx, c0 + dy, f"C = {c0:.2f}\nslope = {dC(w0):+.2f}", color=col, fontsize=9)
    wm = np.sort(np.roots([0.6, 0, -2, 0.3]).real)[0]
    ax[0].plot(wm, cf(wm), "o", color="#55A868"); ax[0].text(wm + 0.15, cf(wm) - 0.25, "minimum: slope 0", color="#55A868", fontsize=9)
    ax[0].set_ylim(-0.3, 5); ax[0].set_xlabel("one weight"); ax[0].set_ylabel("cost C")
    ax[0].set_title("Same cost VALUE, different SENSITIVITY.\nThe slope (gradient) says how much a knob matters")
    a = np.linspace(0.001, 0.999, 300)
    ax[1].semilogy(a, np.abs(2 * (a - 1) * a * (1 - a)), label="squared error: |2(a−y)·σ'(z)|")
    ax[1].semilogy(a, np.abs(a - 1), label="cross-entropy: |a − y|")
    ax[1].set_xlabel("output a (the correct answer is y = 1)"); ax[1].set_ylabel("|∂C/∂z|: size of the push")
    ax[1].set_title("The choice of cost decides the push.\nConfidently wrong (a≈0): squared error barely pushes"); ax[1].legend(fontsize=8)
    ax[1].grid(alpha=.3)
    ax[2].plot([s / 1000 for s, _ in lm], [v for _, v in lm], "o-", label="squared error (video)")
    ax[2].plot([s / 1000 for s, _ in lc], [v for _, v in lc], "o-", label="cross-entropy")
    ax[2].set_xlabel("training images seen (thousands)"); ax[2].set_ylabel("test accuracy (%)")
    ax[2].set_title("Same network, same start, different cost"); ax[2].legend(); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q3a_cost_vs_gradient.png"), dpi=130); plt.close(fig)
    return W, b


# ---------------------------------------------------------------------------
def q2(W, b, X, Y):
    Xs, Ys = X[:, :1000], Y[:1000]
    t = time.perf_counter(); [forward(W, b, Xs) for _ in range(20)]; tf = (time.perf_counter() - t) / 20
    t = time.perf_counter(); [backprop(W, b, Xs, Ys) for _ in range(20)]; tb = (time.perf_counter() - t) / 20
    gW, gb, _, _ = backprop(W, b, Xs, Ys)
    params = [p for p in W + b]; num = []; eps = 1e-5
    t = time.perf_counter()
    for p in params:
        flat = p.ravel(); g = np.empty_like(flat)
        for i in range(flat.size):
            old = flat[i]; flat[i] = old + eps; cp = cost(W, b, Xs, Ys); flat[i] = old - eps; cm = cost(W, b, Xs, Ys)
            flat[i] = old; g[i] = (cp - cm) / (2 * eps)
        num.append(g)
    tn = time.perf_counter() - t
    bp = np.concatenate([x.ravel() for x in gW + gb]); nm = np.concatenate(num)
    err = np.linalg.norm(bp - nm) / np.linalg.norm(bp + nm)
    print(f"Q2 one gradient over 1,000 images:  forward pass {tf * 1e3:.2f} ms | backprop (forward + backward) {tb * 1e3:.2f} ms"
          f" | nudging each of the 13,002 knobs {tn:.1f} s")
    print(f"   backprop is {tn / tb:,.0f}× faster and gives the same numbers (relative difference {err:.1e})")
    print(f"   training = 1,875 steps per epoch → backprop {1875 * tb:.1f} s/epoch, nudging {1875 * tn / 3600:.1f} hours/epoch")


# ---------------------------------------------------------------------------
def q3(W, b, X, Y):
    x, y = X[:, [0]], Y[[0]]                                # one image (a 5)
    gW, gb, deltas, a = backprop(W, b, x, y)
    j = int(np.abs(gb[0]).argmax())
    pred = (gb[0] @ a[0].T)                                  # dC/db_j × a_k
    print(f"Q3 one image, layer 1: max |dC/dw_jk − a_k·dC/db_j| = {np.abs(gW[0] - pred).max():.1e}   (exactly equal)")
    nz = np.mean(np.abs(gW[0][j]) > 0) * 100
    print(f"   neuron {j} of layer 1: only {nz:.1f}% of its 784 weights get any gradient (the lit pixels); the rest get exactly 0")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].imshow(x.reshape(28, 28), cmap="gray"); ax[0].set_title(f"one training image (label {y[0]})\n= activations a_k of layer 0")
    m = np.abs(gW[0][j]).max()
    ax[1].imshow(gW[0][j].reshape(28, 28), cmap="RdBu_r", vmin=-m, vmax=m)
    ax[1].set_title(f"∂C/∂w for the 784 weights into\nhidden neuron {j}: = a_k × ∂C/∂b_j")
    for q in ax[:2]:
        q.axis("off")
    ax[2].plot(1e4 * pred.ravel(), 1e4 * gW[0].ravel(), ".", ms=3, alpha=.5)
    ax[2].plot([1e4 * pred.min(), 1e4 * pred.max()], [1e4 * pred.min(), 1e4 * pred.max()], "r--", lw=1, label="exactly equal")
    ax[2].set_xlabel("a_k × ∂C/∂b_j  (×10⁻⁴)"); ax[2].set_ylabel("∂C/∂w_jk from backprop  (×10⁻⁴)")
    ax[2].set_title("All 12,544 layer-1 weights:\nweight gradient = input × bias gradient"); ax[2].legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q3c_levers.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def q4(W, b, Xt):
    a, zs = forward(W, b, Xt)
    A1, A2 = a[1], a[2]
    corr = np.corrcoef(np.vstack([A1, A2]))[16:, :16]       # corr(a^(2)_j, a^(1)_k)
    r = np.corrcoef(W[1].ravel(), corr.ravel())[0, 1]
    print(f"Q4 layer 1 → layer 2: correlation between weight w_jk and how a_k, a_j actually co-vary on test images: r = {r:.2f}")
    j = int(np.argmax(A2.std(1)))
    wa = W[1][j] @ A1                                          # weighted sum without bias
    fire = np.mean(wa + b[1][j, 0] > 0) * 100
    print(f"   layer-2 neuron {j}: bias {b[1][j, 0]:+.2f} → it switches on (a > 0.5) when Σ w·a > {-b[1][j, 0]:.2f}; "
          f"that happens for {fire:.1f}% of test images")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].scatter(W[1].ravel(), corr.ravel(), s=8, alpha=.6)
    ax[0].axhline(0, color="gray", lw=.5); ax[0].axvline(0, color="gray", lw=.5)
    ax[0].set_xlabel("weight w_jk (layer 1 → layer 2)"); ax[0].set_ylabel("correlation of a_k and a_j over test images")
    ax[0].set_title(f"Weight ≈ how strongly (and with what sign)\nneuron k pushes neuron j.  r = {r:.2f}: related, not identical")
    ax[1].hist(wa, bins=60, color="#4C72B0", alpha=.8)
    ax[1].axvline(-b[1][j, 0], color="r", lw=2, label=f"threshold = −bias = {-b[1][j, 0]:.2f}")
    ax[1].set_xlabel(f"weighted sum Σ w·a into layer-2 neuron {j} (one value per test image)"); ax[1].set_ylabel("images")
    ax[1].set_title(f"Bias = threshold: right of the line the neuron fires\n({fire:.0f}% of test images)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q3d_weight_bias_meaning.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def q5(X, Y, Xt, Yt):
    W, b = init(); sgd(W, b, X, Y, 32, 3.0, 1)               # look at gradients of a partly trained network
    full = np.concatenate([x.ravel() for x in sum(backprop(W, b, X, Y)[:2], [])])
    rng = np.random.default_rng(0); Bs = [1, 4, 16, 64, 256, 1024, 4096]; cos, rel = [], []
    for B in Bs:
        c, r = [], []
        for _ in range(200 if B <= 256 else 40):
            i = rng.choice(X.shape[1], B, replace=False)
            g = np.concatenate([x.ravel() for x in sum(backprop(W, b, X[:, i], Y[i])[:2], [])])
            c.append(g @ full / np.linalg.norm(g) / np.linalg.norm(full)); r.append(np.linalg.norm(g - full) / np.linalg.norm(full))
        cos.append(np.mean(c)); rel.append(np.sqrt(np.mean(np.square(r))))   # RMS error
        print(f"Q5 batch {B:5d}: mini-batch gradient vs the true (60,000-image) gradient: direction similarity {cos[-1]:.2f}, "
              f"error {rel[-1]:.2f}")

    runs = {}
    for B, lr in [(1, 0.3), (32, 3.0), (1000, 3.0), (60000, 3.0)]:
        W, b = init(); t = time.perf_counter()
        log = sgd(W, b, X, Y, B, lr, 3, every=6000, probe=lambda W, b: acc(W, b, Xt[:, :2000], Yt[:2000]))
        dt = time.perf_counter() - t
        if not log or log[-1][0] != 180000:
            log.append((180000, acc(W, b, Xt[:, :2000], Yt[:2000])))
        final = acc(W, b, Xt, Yt); runs[B] = (log, dt, final)
        print(f"Q5 batch {B:5d} (lr {lr}): {3 * -(-60000 // B):7,d} steps in 3 epochs, {dt:6.1f} s ({dt / 3 * 1e6 / 60000:6.1f} µs per image)"
              f" → test accuracy {final:.2f}%")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].loglog(Bs, rel, "o-", label="measured error of the mini-batch gradient")
    ax[0].loglog(Bs, rel[0] / np.sqrt(Bs), "k--", label="1/√B (theory, from B = 1)")
    ax[0].set_xlabel("mini-batch size B"); ax[0].set_ylabel("‖g_B − g‖ / ‖g‖")
    ax[0].set_title("A mini-batch gives a NOISY estimate of the true gradient;\nnoise shrinks only like 1/√B"); ax[0].legend()
    ax[0].grid(alpha=.3, which="both")
    for B, (log, dt, final) in runs.items():
        ax[1].plot([s / 1000 for s, _ in log], [v for _, v in log], "o-", ms=3,
                   label=f"B = {B:,}: {3 * -(-60000 // B):,} steps, {dt:.0f} s → {final:.1f}%")
    ax[1].set_xlabel("training images processed (thousands) = same amount of compute"); ax[1].set_ylabel("test accuracy (%)")
    ax[1].set_title("Same compute (3 epochs): many cheap noisy steps\nbeat a few exact ones"); ax[1].legend(fontsize=8)
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q3e_minibatch.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    X, Y, Xt, Yt = load()
    W, b = q1(X, Y, Xt, Yt)
    q2(W, b, X, Y)
    q3(W, b, X, Y)
    q4(W, b, Xt)
    q5(X, Y, Xt, Yt)
