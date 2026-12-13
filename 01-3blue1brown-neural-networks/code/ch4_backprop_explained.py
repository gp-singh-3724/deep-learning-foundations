"""Chapter 4: the chain rule, backpropagation and gradient descent, written out in full and checked.

  Part A  the chain rule on the video's tiny chain (one neuron per layer), every derivative printed  -> figures/q4a_chain_rule_graph.png
  Part B  backprop for the full 784-16-16-10 network: every partial derivative, every shape
          checked against finite differences AND against PyTorch's autograd                           -> figures/q4b_backprop_flow.png
  Part C  gradient descent (mini-batch SGD) training loop                                              -> figures/q4c_gradient_descent.png
  Part D  animations                                                                                   -> figures/backprop.gif, figures/gradient_descent.gif

Notation (3Blue1Brown):  z^(l) = W^(l) a^(l-1) + b^(l),   a^(l) = sigma(z^(l)),   C0 = sum_j (a_j^(L) - y_j)^2
                         delta^(l) = dC0/dz^(l)   ("how much the cost wants z to change")

Run from the repo root:  .venv/bin/python 01-3blue1brown-neural-networks/code/ch4_backprop_explained.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import torch
from torchvision import datasets

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures")
DATA = os.path.join(os.path.dirname(HERE), "data")


def sigma(z):
    return 1 / (1 + np.exp(-z))


def sigma_prime(z):
    s = sigma(z)
    return s * (1 - s)                      # d/dz [1/(1+e^-z)] = e^-z/(1+e^-z)^2 = sigma(z)(1 - sigma(z))


# =============================================================================
# Part A: the chain rule on a chain of single neurons (the start of the video)
# =============================================================================
def part_a():
    a0, y = 1.0, 1.0
    w = {1: 0.5, 2: -1.2, 3: 1.5}
    b = {1: -0.2, 2: 0.4, 3: -0.3}

    def run(w, b):
        a, z = {0: a0}, {}
        for l in (1, 2, 3):
            z[l] = w[l] * a[l - 1] + b[l]
            a[l] = sigma(z[l])
        return z, a, (a[3] - y) ** 2

    z, a, C = run(w, b)
    print("PART A  the chain rule on   a0 → [w1,b1] → a1 → [w2,b2] → a2 → [w3,b3] → a3 → C = (a3 − y)²")
    for l in (1, 2, 3):
        print(f"   forward layer {l}: z{l} = w{l}·a{l-1} + b{l} = {w[l]}·{a[l-1]:.4f} + {b[l]} = {z[l]:+.4f}    a{l} = σ(z{l}) = {a[l]:.4f}")
    print(f"   cost C = (a3 − y)² = ({a[3]:.4f} − {y})² = {C:.6f}")

    # backward: every local derivative, then multiply along the chain
    dC_da3 = 2 * (a[3] - y)
    print(f"\n   backward:  ∂C/∂a3 = 2(a3 − y) = {dC_da3:+.4f}")
    grads, dC_da = {}, dC_da3
    for l in (3, 2, 1):
        da_dz = sigma_prime(z[l])
        delta = dC_da * da_dz                                      # ∂C/∂z_l
        grads[f"w{l}"] = delta * a[l - 1]                          # ∂z_l/∂w_l = a_{l-1}
        grads[f"b{l}"] = delta * 1                                 # ∂z_l/∂b_l = 1
        print(f"   layer {l}: ∂a{l}/∂z{l} = σ'(z{l}) = {da_dz:.4f}   →  δ{l} = ∂C/∂z{l} = ∂C/∂a{l}·σ'(z{l}) = {delta:+.5f}")
        print(f"            ∂C/∂w{l} = δ{l}·a{l-1} = {grads[f'w{l}']:+.5f}      ∂C/∂b{l} = δ{l}·1 = {grads[f'b{l}']:+.5f}")
        dC_da = delta * w[l]                                       # ∂z_l/∂a_{l-1} = w_l   → hand the error back
        if l > 1:
            print(f"            ∂C/∂a{l-1} = δ{l}·w{l} = {dC_da:+.5f}   (passed back to layer {l-1})")

    print("\n   written out in full, the chain for the FIRST weight is a product of 7 local derivatives:")
    print("   ∂C/∂w1 = ∂z1/∂w1 · ∂a1/∂z1 · ∂z2/∂a1 · ∂a2/∂z2 · ∂z3/∂a2 · ∂a3/∂z3 · ∂C/∂a3")
    print(f"          = a0 · σ'(z1) · w2 · σ'(z2) · w3 · σ'(z3) · 2(a3−y)"
          f" = {a0 * sigma_prime(z[1]) * w[2] * sigma_prime(z[2]) * w[3] * sigma_prime(z[3]) * dC_da3:+.5f}")

    eps, worst = 1e-6, 0
    for name in grads:
        l = int(name[1]); d = w if name[0] == "w" else b
        d[l] += eps; Cp = run(w, b)[2]; d[l] -= 2 * eps; Cm = run(w, b)[2]; d[l] += eps
        worst = max(worst, abs((Cp - Cm) / (2 * eps) - grads[name]))
    print(f"   check against nudging each knob by ±{eps}: largest difference {worst:.1e}  → the chain rule is exact\n")
    draw_chain(a0, y, w, b, z, a, C, dC_da3, grads)


def draw_chain(a0, y, w, b, z, a, C, dC_da3, grads):
    fig, ax = plt.subplots(figsize=(15, 5.2)); ax.axis("off"); ax.set_xlim(-0.6, 14.6); ax.set_ylim(-3.6, 3.3)
    nodes = [("a0", 0, a0, None)]
    dz = {}; dCda = {3: dC_da3}
    for l in (3, 2, 1):
        dz[l] = dCda[l] * sigma_prime(z[l])
        dCda[l - 1] = dz[l] * w[l]
    for l in (1, 2, 3):
        nodes += [(f"z{l}", 4 * l - 2, z[l], dz[l]), (f"a{l}", 4 * l, a[l], dCda[l])]
    nodes.append(("C", 14, C, 1.0))
    pos = {n: x for n, x, _, _ in nodes}
    for n, x, v, g in nodes:
        col = "#F2C14E" if n == "C" else ("#9ECAE9" if n.startswith("a") else "#C9E4C5")
        ax.add_patch(plt.Circle((x, 0), 0.48, color=col, ec="k", zorder=3)); ax.text(x, 0, n, ha="center", va="center", fontsize=13, zorder=4)
        ax.text(x, 0.72, f"{v:+.3f}", ha="center", color="#1F4E9A", fontsize=10)
        if g is not None:
            ax.text(x, -0.82, f"∂C/∂{n}\n{g:+.4f}", ha="center", va="top", color="#B2182B", fontsize=9)
    edges = [("a0", "z1", "w1")]
    for l in (1, 2, 3):
        edges.append((f"z{l}", f"a{l}", f"σ'(z{l})\n={sigma_prime(z[l]):.3f}"))
        if l < 3:
            edges.append((f"a{l}", f"z{l+1}", f"w{l+1}\n={w[l+1]:g}"))
    edges.append(("a3", "C", "2(a3−y)\n" + f"={dC_da3:+.3f}"))
    edges[0] = ("a0", "z1", f"w1\n={w[1]:g}")
    for s, t, lab in edges:
        ax.annotate("", xy=(pos[t] - 0.5, 0), xytext=(pos[s] + 0.5, 0), arrowprops=dict(arrowstyle="->", lw=1.6))
        ax.text((pos[s] + pos[t]) / 2, -0.28, lab, ha="center", va="top", fontsize=8, color="#555")
    for l in (1, 2, 3):
        x = 4 * l - 2
        for dx, p, val in [(-0.55, "w", w[l]), (0.55, "b", b[l])]:
            ax.add_patch(plt.Rectangle((x + dx - 0.35, 2.0), 0.7, 0.55, color="#EEE", ec="k"))
            ax.text(x + dx, 2.27, f"{p}{l}={val:g}", ha="center", va="center", fontsize=8)
            ax.annotate("", xy=(x + dx * 0.4, 0.5), xytext=(x + dx, 2.0), arrowprops=dict(arrowstyle="->", lw=1, color="gray"))
            ax.text(x + dx, 2.68, f"∂C/∂{p}{l}\n{grads[f'{p}{l}']:+.4f}", ha="center", va="bottom", fontsize=8, color="#B2182B")
    ax.annotate("", xy=(13.5, -2.6), xytext=(0.5, -2.6), arrowprops=dict(arrowstyle="->", lw=2, color="#1F4E9A"))
    ax.text(7, -2.45, "FORWARD: compute every value (blue), left to right", ha="center", color="#1F4E9A", fontsize=10)
    ax.annotate("", xy=(0.5, -3.0), xytext=(13.5, -3.0), arrowprops=dict(arrowstyle="->", lw=2, color="#B2182B"))
    ax.text(7, -3.15, "BACKWARD: multiply the local derivatives on the edges (grey), right to left → ∂C/∂ everything (red)",
            ha="center", va="top", color="#B2182B", fontsize=10)
    ax.set_title("The chain rule on the video's chain of single neurons (y = 1). Each red number = the red number to its right × the edge's local derivative",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q4a_chain_rule_graph.png"), dpi=130); plt.close(fig)


# =============================================================================
# Part B: the full network. Every partial derivative, vectorised over a mini-batch
# =============================================================================
SIZES = [784, 16, 16, 10]


def init(seed=0):
    rng = np.random.default_rng(seed)
    W = [None] + [rng.normal(0, 1, (n, m)) / np.sqrt(m) for m, n in zip(SIZES[:-1], SIZES[1:])]   # W[1], W[2], W[3]
    b = [None] + [np.zeros((n, 1)) for n in SIZES[1:]]
    return W, b


def forward(W, b, X):
    """X: (784, B), one image per column. Returns z[l] and a[l] for l = 0..3 (they are needed by backward)."""
    a, z = [X], [None]
    for l in (1, 2, 3):
        z.append(W[l] @ a[l - 1] + b[l])            # (n_l, n_{l-1}) @ (n_{l-1}, B) + (n_l, 1)  →  (n_l, B)
        a.append(sigma(z[l]))
    return z, a


def cost(W, b, X, Y):
    T = np.eye(10)[Y].T                              # one-hot targets y, shape (10, B)
    return np.mean(np.sum((forward(W, b, X)[1][3] - T) ** 2, axis=0))      # C = average over images of C0


def backward(W, b, X, Y, verbose=False):
    """Backpropagation. Returns dC/dW[l], dC/db[l] for l = 1..3, each the same shape as W[l], b[l]."""
    B = X.shape[1]
    z, a = forward(W, b, X)
    T = np.eye(10)[Y].T
    dW, db, delta = [None] * 4, [None] * 4, [None] * 4
    dC_da = 2 * (a[3] - T)                                         # ∂C0/∂a^(3)                         (10, B)
    for l in (3, 2, 1):
        delta[l] = dC_da * sigma_prime(z[l])                       # δ^(l) = ∂C0/∂a^(l) ⊙ σ'(z^(l))       (n_l, B)
        dW[l] = delta[l] @ a[l - 1].T / B                          # ∂C/∂W^(l) = δ^(l) a^(l-1)ᵀ, averaged (n_l, n_{l-1})
        db[l] = delta[l].mean(axis=1, keepdims=True)               # ∂C/∂b^(l) = δ^(l), averaged          (n_l, 1)
        dC_da = W[l].T @ delta[l]                                  # ∂C0/∂a^(l-1) = W^(l)ᵀ δ^(l)         (n_{l-1}, B)
        if verbose:
            print(f"   layer {l}: δ^({l}) {str(delta[l].shape):10s} ∂C/∂W^({l}) {str(dW[l].shape):10s} "
                  f"∂C/∂b^({l}) {str(db[l].shape):8s} then ∂C/∂a^({l-1}) = W^({l})ᵀδ^({l}) {dC_da.shape}")
    return dW, db, delta, z, a


def part_b(X, Y):
    W, b = init()
    Xb, Yb = X[:, :32], Y[:32]
    print("PART B  backprop on the 784-16-16-10 network, one mini-batch of 32 images")
    dW, db, *_ = backward(W, b, Xb, Yb, verbose=True)

    eps, worst = 1e-5, 0
    rng = np.random.default_rng(1)
    for l in (1, 2, 3):
        for _ in range(20):
            j, k = rng.integers(W[l].shape[0]), rng.integers(W[l].shape[1])
            W[l][j, k] += eps; Cp = cost(W, b, Xb, Yb); W[l][j, k] -= 2 * eps; Cm = cost(W, b, Xb, Yb); W[l][j, k] += eps
            num = (Cp - Cm) / (2 * eps); worst = max(worst, abs(num - dW[l][j, k]) / max(1e-12, abs(num) + abs(dW[l][j, k])))
    print(f"   check 1, finite differences on 60 random weights: worst relative error {worst:.1e}")

    tW = [None] + [torch.tensor(W[l], requires_grad=True) for l in (1, 2, 3)]
    tb = [None] + [torch.tensor(b[l], requires_grad=True) for l in (1, 2, 3)]
    h = torch.tensor(Xb)
    for l in (1, 2, 3):
        h = torch.sigmoid(tW[l] @ h + tb[l])
    C = ((h - torch.tensor(np.eye(10)[Yb].T)) ** 2).sum(0).mean(); C.backward()
    diff = max(max(np.abs(tW[l].grad.numpy() - dW[l]).max(), np.abs(tb[l].grad.numpy() - db[l]).max()) for l in (1, 2, 3))
    print(f"   check 2, PyTorch autograd (what every framework does automatically): largest difference {diff:.1e}")
    print(f"   paths from one layer-1 weight to the cost: 16 × 10 = 160; backprop shares them through δ instead of"
          f" summing 160 products per weight\n")


# =============================================================================
# Part C: gradient descent (mini-batch SGD)
# =============================================================================
def gradient_descent(W, b, X, Y, lr=3.0, batch=32, epochs=3, seed=0, callback=None):
    rng = np.random.default_rng(seed); step = 0
    for _ in range(epochs):
        order = rng.permutation(X.shape[1])                   # shuffle every epoch
        for k in range(0, X.shape[1], batch):
            i = order[k:k + batch]
            dW, db, *_ = backward(W, b, X[:, i], Y[i])        # 1. backprop: the gradient
            for l in (1, 2, 3):                               # 2. step downhill: w ← w − η ∂C/∂w
                W[l] -= lr * dW[l]
                b[l] -= lr * db[l]
            step += 1
            if callback:
                callback(step, W, b)
    return W, b


def accuracy(W, b, X, Y):
    return 100 * np.mean(forward(W, b, X)[1][3].argmax(0) == Y)


def part_c_and_d(X, Y, Xt, Yt):
    W, b = init()
    probe = Xt[:, :2000], Yt[:2000]
    keep = sorted(set([0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800, 1200, 1875, 2500, 3750, 5625]))
    snaps, curve = [], []

    def cb(step, W, b):
        if step % 25 == 0 or step in keep:
            curve.append((step, cost(W, b, *probe)))
        if step in keep:
            snaps.append((step, [w.copy() for w in W[1:]], [x.copy() for x in b[1:]]))

    cb(0, W, b)
    gradient_descent(W, b, X, Y, callback=cb)
    print(f"PART C  gradient descent: 3 epochs, 5,625 steps of 32 images, lr 3 → test accuracy {accuracy(W, b, Xt, Yt):.2f}%")
    return W, b, snaps, curve


# =============================================================================
# Figures and animations
# =============================================================================
def pick_image(W, b, Xt, Yt):
    z, a = forward(W, b, Xt[:, :500])
    wrong = np.where(a[3].argmax(0) != Yt[:500])[0]
    return int(wrong[0])


def backprop_flow_png(W, b, Xt, Yt, idx):
    x, y = Xt[:, [idx]], Yt[[idx]]
    dW, db, delta, z, a = backward(W, b, x, y)
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5))
    ax[0, 0].imshow(x.reshape(28, 28), cmap="gray"); ax[0, 0].set_title(f"$a^{{(0)}}$: the image (label {y[0]})")
    for c, l in zip((1, 2, 3), (1, 2, 3)):
        ax[0, c].bar(range(SIZES[l]), a[l].ravel(), color="#4C72B0")
        ax[0, c].set_ylim(0, 1); ax[0, c].set_title(f"$a^{{({l})}} = \\sigma(W^{{({l})}} a^{{({l-1})}} + b^{{({l})}})$"); ax[0, c].set_xticks(range(0, SIZES[l], 3 if SIZES[l] > 10 else 1))
    ax[0, 3].bar(range(10), np.eye(10)[y[0]], fill=False, edgecolor="k", lw=1.5, label="target y")
    ax[0, 3].set_title(f"$a^{{(3)}}$ (predicts {a[3].argmax()}, should be {y[0]})"); ax[0, 3].legend(fontsize=8); ax[0, 3].set_xticks(range(10))
    j = int(np.abs(delta[1]).argmax())
    m = np.abs(dW[1][j]).max()
    ax[1, 0].imshow(dW[1][j].reshape(28, 28), cmap="RdBu_r", vmin=-m, vmax=m)
    ax[1, 0].set_title(f"$\\partial C/\\partial W^{{(1)}}_{{{j},:}} = \\delta^{{(1)}}_{{{j}}}\\, a^{{(0)T}}$\n(the 784 weights into neuron {j})", fontsize=10)
    for c, l in zip((1, 2, 3), (1, 2, 3)):
        d = delta[l].ravel()
        ax[1, c].bar(range(SIZES[l]), d, color=np.where(d > 0, "#C44E52", "#4C72B0"))
        ax[1, c].axhline(0, color="k", lw=.5); ax[1, c].set_xticks(range(0, SIZES[l], 3 if SIZES[l] > 10 else 1))
    ax[1, 3].set_title(r"$\delta^{(3)} = 2(a^{(3)} - y)\odot\sigma'(z^{(3)})$", fontsize=10); ax[1, 3].set_xticks(range(10))
    ax[1, 2].set_title(r"$\delta^{(2)} = W^{(3)T}\delta^{(3)}\odot\sigma'(z^{(2)})$", fontsize=10)
    ax[1, 1].set_title(r"$\delta^{(1)} = W^{(2)T}\delta^{(2)}\odot\sigma'(z^{(1)})$", fontsize=10)
    for q in (ax[0, 0], ax[1, 0]):
        q.axis("off")
    fig.text(0.5, 0.955, "FORWARD  →  compute activations layer by layer", ha="center", color="#1F4E9A", fontsize=13, weight="bold")
    fig.text(0.5, 0.475, "←  BACKWARD: errors δ flow from the output to the first layer (red = cost wants z lower, blue = higher)",
             ha="center", color="#B2182B", fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.subplots_adjust(hspace=0.55)
    fig.savefig(os.path.join(FIG, "q4b_backprop_flow.png"), dpi=130); plt.close(fig)


def backprop_gif(W, b, Xt, Yt, idx):
    """A drawn network (image → 16 → 16 → 10 → cost). Forward frames colour neurons by activation,
    backward frames colour neurons by δ and connections by their gradient ∂C/∂w = δ·a."""
    x, y = Xt[:, [idx]], Yt[[idx]]
    dW, db, delta, z, a = backward(W, b, x, y)
    X0 = [0.0, 1.0, 2.0, 3.0]; ys = {l: np.linspace(-1, 1, SIZES[l]) for l in (1, 2, 3)}
    frames = [("forward", 1), ("forward", 2), ("forward", 3), ("cost", 3), ("backward", 3), ("backward", 2), ("backward", 1), ("update", 0)]
    text = {
        ("forward", 1): "FORWARD 1/3:  a⁽¹⁾ = σ(W⁽¹⁾a⁽⁰⁾ + b⁽¹⁾)",
        ("forward", 2): "FORWARD 2/3:  a⁽²⁾ = σ(W⁽²⁾a⁽¹⁾ + b⁽²⁾)",
        ("forward", 3): "FORWARD 3/3:  a⁽³⁾ = σ(W⁽³⁾a⁽²⁾ + b⁽³⁾)",
        ("cost", 3): f"COST:  C₀ = Σ (a⁽³⁾ − y)² = {np.sum((a[3].ravel() - np.eye(10)[y[0]]) ** 2):.3f}   (should be {y[0]}, says {a[3].argmax()})",
        ("backward", 3): "BACKWARD 1/3:  δ⁽³⁾ = 2(a⁽³⁾ − y) ⊙ σ'(z⁽³⁾);   ∂C/∂W⁽³⁾ = δ⁽³⁾a⁽²⁾ᵀ",
        ("backward", 2): "BACKWARD 2/3:  δ⁽²⁾ = W⁽³⁾ᵀδ⁽³⁾ ⊙ σ'(z⁽²⁾);   ∂C/∂W⁽²⁾ = δ⁽²⁾a⁽¹⁾ᵀ",
        ("backward", 1): "BACKWARD 3/3:  δ⁽¹⁾ = W⁽²⁾ᵀδ⁽²⁾ ⊙ σ'(z⁽¹⁾);   ∂C/∂W⁽¹⁾ = δ⁽¹⁾a⁽⁰⁾ᵀ",
        ("update", 0): "GRADIENT DESCENT STEP:  every W ← W − η ∂C/∂W,  b ← b − η ∂C/∂b   …then the next mini-batch",
    }
    fig = plt.figure(figsize=(11, 6))

    def draw(fi):
        fig.clf(); ax = fig.add_axes([0.0, 0.0, 1, 0.88]); ax.axis("off"); ax.set_xlim(-0.7, 4.3); ax.set_ylim(-1.45, 1.15)
        kind, L = frames[fi]
        fig.text(0.5, 0.94, text[(kind, L)], ha="center", fontsize=12, weight="bold",
                 color="#B2182B" if kind == "backward" else ("#1F4E9A" if kind == "forward" else "k"))
        img_ax = fig.add_axes([0.035, 0.3, 0.13, 0.27]); img_ax.imshow(x.reshape(28, 28), cmap="gray"); img_ax.axis("off")
        img_ax.set_title("a⁽⁰⁾", fontsize=9)
        for l in (2, 3):                                     # connections layer l-1 → l
            G = dW[l] if (kind == "backward" and L == l) or kind == "update" else None
            gm = np.abs(dW[l]).max()
            for j in range(SIZES[l]):
                for k in range(SIZES[l - 1]):
                    if G is not None:
                        g = G[j, k]; ax.plot([X0[l - 1], X0[l]], [ys[l - 1][k], ys[l][j]], color="#C44E52" if g > 0 else "#4C72B0",
                                             lw=0.3 + 2.5 * abs(g) / gm, alpha=0.15 + 0.85 * abs(g) / gm)
                    else:
                        ax.plot([X0[l - 1], X0[l]], [ys[l - 1][k], ys[l][j]], color="#DDD", lw=0.3)
        for j in range(16):
            ax.plot([0.25, X0[1]], [0, ys[1][j]], color="#C44E52" if (kind in ("backward", "update") and L in (1, 0)) else "#DDD", lw=0.3)
        for l in (1, 2, 3):
            for j in range(SIZES[l]):
                if kind == "forward" and l > L:
                    fc = "white"
                elif kind in ("backward", "update") and l >= max(L, 1):
                    d = delta[l][j, 0] / np.abs(delta[l]).max()
                    fc = plt.cm.RdBu_r(0.5 + 0.5 * d)
                else:
                    fc = plt.cm.Greys(0.1 + 0.8 * a[l][j, 0])
                ax.add_patch(plt.Circle((X0[l], ys[l][j]), 0.045, fc=fc, ec="k", lw=0.6, zorder=3))
            ax.text(X0[l], -1.12, f"layer {l}\n({SIZES[l]})", ha="center", va="top", fontsize=9)
        for j in range(10):
            ax.text(X0[3] + 0.09, ys[3][j], f"{j}" + (" ← y" if j == y[0] else ""), va="center", fontsize=8)
        if kind != "forward":
            ax.add_patch(plt.Rectangle((3.7, -0.15), 0.45, 0.3, fc="#F2C14E", ec="k")); ax.text(3.925, 0, "C", ha="center", va="center", fontsize=13)
            for j in range(10):
                ax.plot([X0[3] + 0.45, 3.7], [ys[3][j], 0], color="#EEE", lw=0.5)
        leg = "neurons: grey = activation" if kind == "forward" else "neurons: δ (red = push z down, blue = push z up)\nconnections: ∂C/∂w (thicker = bigger)"
        ax.text(-0.65, 1.1, leg, fontsize=8, va="top")

    anim = FuncAnimation(fig, draw, frames=len(frames))
    anim.save(os.path.join(FIG, "backprop.gif"), writer=PillowWriter(fps=0.7)); plt.close(fig)


def gd_gif_and_png(snaps, curve, Xt, Yt, idx):
    x, y = Xt[:, [idx]], Yt[[idx]]
    # toy 2-knob landscape to show the geometry of each step
    H = np.diag([1.0, 6.0]); wstar = np.array([0.0, 0.0]); p = np.array([-2.7, 1.3]); path = [p.copy()]
    for _ in range(len(snaps) - 1):
        p = p - 0.28 * H @ (p - wstar); path.append(p.copy())
    path = np.array(path)
    G1, G2 = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-1.6, 1.6, 200)); CC = 0.5 * (G1 ** 2 + 6 * G2 ** 2)
    steps = np.array([s for s, _ in curve]); costs = np.array([c for _, c in curve])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

    def draw(fi):
        for q in ax:
            q.cla()
        ax[0].contour(G1, G2, CC, levels=15, cmap="viridis", linewidths=0.8)
        ax[0].plot(path[:fi + 1, 0], path[:fi + 1, 1], "o-", color="#C44E52", ms=4)
        if fi + 1 < len(path):
            g = H @ (path[fi] - wstar)
            ax[0].annotate("", xy=path[fi] - 0.28 * g, xytext=path[fi], arrowprops=dict(arrowstyle="->", color="k", lw=2))
        ax[0].set_title("Each step: w ← w − η∇C\n(two knobs, so we can see it)", fontsize=10); ax[0].set_xlabel("w₁"); ax[0].set_ylabel("w₂")
        step, Ws, bs = snaps[fi]
        m = steps <= max(step, 1)
        ax[1].semilogx(np.maximum(steps[m], 1), costs[m], color="#4C72B0"); ax[1].set_xlim(1, 6000); ax[1].set_ylim(0, costs.max() * 1.05)
        ax[1].set_xlabel("step (log scale)"); ax[1].set_ylabel("cost on 2,000 test images")
        ax[1].set_title(f"The real network, 13,002 knobs: step {step:,}", fontsize=10); ax[1].grid(alpha=.3)
        Wl = [None] + Ws; bl = [None] + bs
        out = forward(Wl, bl, x)[1][3].ravel()
        ax[2].bar(range(10), out, color=["#55A868" if j == y[0] else "#999" for j in range(10)]); ax[2].set_ylim(0, 1)
        ax[2].set_xticks(range(10)); ax[2].set_title(f"Its output for one test image (label {y[0]})", fontsize=10)
        ins = ax[2].inset_axes([0.7, 0.6, 0.28, 0.38]); ins.imshow(x.reshape(28, 28), cmap="gray"); ins.axis("off")
        fig.suptitle("GRADIENT DESCENT: repeat (backprop → step downhill) thousands of times", fontsize=12, weight="bold")
        fig.tight_layout()

    anim = FuncAnimation(fig, draw, frames=len(snaps))
    anim.save(os.path.join(FIG, "gradient_descent.gif"), writer=PillowWriter(fps=2.5))
    draw(len(snaps) - 1); fig.savefig(os.path.join(FIG, "q4c_gradient_descent.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    tr = datasets.MNIST(DATA, train=True, download=True); te = datasets.MNIST(DATA, train=False, download=True)
    X, Y = tr.data.numpy().reshape(-1, 784).T / 255.0, tr.targets.numpy()
    Xt, Yt = te.data.numpy().reshape(-1, 784).T / 255.0, te.targets.numpy()
    part_a()
    part_b(X, Y)
    W, b, snaps, curve = part_c_and_d(X, Y, Xt, Yt)
    # a test image the network gets WRONG after 200 steps, so the backward pass has something to fix
    W200 = [None] + snaps[[s for s, *_ in snaps].index(200)][1]; b200 = [None] + snaps[[s for s, *_ in snaps].index(200)][2]
    idx = pick_image(W200, b200, Xt, Yt)
    backprop_flow_png(W200, b200, Xt, Yt, idx)
    backprop_gif(W200, b200, Xt, Yt, idx)
    gd_gif_and_png(snaps, curve, Xt, Yt, idx)
    print(f"PART D  figures written (test image #{idx}, label {Yt[idx]})")
