"""Figures used in FAQ.md (deep-learning foundations).

  faq/figures/weighted_vote.png    how one layer affects the next
  faq/figures/knobs_gradient.png   weights as radio knobs, tuned by gradient descent
  faq/figures/symmetric.png        when A equals its transpose, and what that buys you
  faq/figures/dot_vs_elementwise.png  dot product vs element-wise product, and the broadcasting trap
  faq/figures/inverse.png          invertible, singular and nearly singular maps
  faq/figures/why_eigen.png        eigenvectors in PCA, eigenvalues setting the learning-rate limit
  faq/figures/gd_variants.png      batch vs stochastic vs mini-batch gradient descent

Run from the repo root:  .venv/bin/python faq/make_faq_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

def weighted_vote():
    """How neuron j of the next layer combines the previous layer."""
    acts = [0.9, 0.1, 0.8, 0.6]; ws = [2.0, 1.5, -2.5, 0.5]; b = -0.5
    z = sum(a * w for a, w in zip(acts, ws)) + b; out = 1 / (1 + np.exp(-z))
    fig, ax = plt.subplots(figsize=(11, 5)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(-0.5, 5.5)
    for i, (a, w) in enumerate(zip(acts, ws)):
        y = 4.5 - i * 1.3
        ax.add_patch(plt.Circle((1.2, y), 0.42, fc=plt.cm.Greys(a), ec="k"))
        ax.text(1.2, y, f"{a}", ha="center", va="center", fontsize=10, color="white" if a > 0.5 else "black")
        ax.text(0.1, y, f"a{i}", fontsize=11, va="center")
        ax.plot([1.62, 6.0], [y, 2.55], color="#4C72B0" if w > 0 else "#C44E52", lw=1 + 2 * abs(w))
        ax.text(3.2, y - 0.05 + (2.55 - y) * 0.35, f"w = {w:+}", fontsize=9, color="#4C72B0" if w > 0 else "#C44E52",
                bbox=dict(fc="white", ec="none"))
    ax.add_patch(plt.Circle((6.5, 2.55), 0.6, fc=plt.cm.Greys(out), ec="k"))
    ax.text(6.5, 2.55, f"{out:.2f}", ha="center", va="center", color="white" if out > 0.5 else "black", fontsize=11)
    ax.text(6.5, 3.4, "neuron j", ha="center", fontsize=10)
    ax.text(7.4, 4.6, "z = Σ wₖ·aₖ + b\n  = 0.9·2 + 0.1·1.5 + 0.8·(−2.5) + 0.6·0.5 + (−0.5)\n"
            f"  = {z:.2f}\n\naⱼ = σ(z) = {out:.2f}", fontsize=10, va="top")
    ax.text(7.4, 1.4, "blue = positive weight: EXCITES\nred = negative weight: INHIBITS\nthickness = strength\n"
            "bias b = −0.5: the threshold", fontsize=9.5, va="top")
    ax.set_title("One layer affects the next by a WEIGHTED VOTE: every neuron of layer l−1 votes for neuron j of layer l")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "weighted_vote.png"), dpi=130); plt.close(fig)


def knobs_gradient():
    """Two knobs (weights) and the cost they produce; gradient descent turns both at once."""
    w1, w2 = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-3, 3, 300))
    C = (w1 - 1) ** 2 + 2.5 * (w2 + 0.5) ** 2 + 0.6 * np.sin(2 * w1) * np.cos(w2)
    dC = lambda a, b: np.array([2 * (a - 1) + 1.2 * np.cos(2 * a) * np.cos(b), 5 * (b + 0.5) - 0.6 * np.sin(2 * a) * np.sin(b)])
    p = np.array([-2.6, 2.4]); path = [p.copy()]
    for _ in range(40):
        p = p - 0.08 * dC(*p); path.append(p.copy())
    path = np.array(path)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    cs = ax[0].contourf(w1, w2, C, levels=30, cmap="viridis"); fig.colorbar(cs, ax=ax[0], label="cost C (how wrong)")
    ax[0].plot(path[:, 0], path[:, 1], "w.-", lw=1.5); ax[0].plot(*path[0], "wo", ms=9); ax[0].plot(*path[-1], "r*", ms=16)
    for k in [0, 3, 8]:
        g = -dC(*path[k]); g = g / np.linalg.norm(g) * 0.7
        ax[0].annotate("", path[k] + g, path[k], arrowprops=dict(arrowstyle="-|>", color="#FFD27F", lw=2))
    ax[0].text(path[0][0] + 0.15, path[0][1] + 0.2, "random start", color="white")
    ax[0].text(path[-1][0] + 0.2, path[-1][1] - 0.4, "tuned", color="red")
    ax[0].set_xlabel("knob 1 = weight w₁"); ax[0].set_ylabel("knob 2 = weight w₂")
    ax[0].set_title("Turning knobs = weights. Yellow arrow = −gradient:\nwhich way to turn BOTH knobs, and how much")
    a = ax[1]; a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)
    rows = [("", "Radio", "Neural network"), ("knobs", "1", "13,002 (weights + biases)"),
            ("tuned for", "one station", "all 60,000 images at once"), ("how to tune", "listen, adjust", "gradient: all knobs at once"),
            ("brute force", "easy", "10^13002 settings: impossible"), ("the sound", "what you hear", "activations (not knobs!)")]
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            a.text([0.1, 3.0, 5.6][j], 9 - i * 1.4, t, fontsize=10, weight="bold" if i == 0 or j == 0 else "normal")
    a.set_title("Where the radio analogy holds and where it breaks")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "knobs_gradient.png"), dpi=130); plt.close(fig)


def symmetric():
    """A = Aᵀ: mirror image across the diagonal; a symmetric matrix stretches along perpendicular axes."""
    A = np.array([[4., 1., 2.], [1., 3., 0.], [2., 0., 5.]])
    B = np.array([[4., 1., 2.], [7., 3., 0.], [-2., 6., 5.]])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for a, M, title in [(ax[0], A, "Symmetric: A = Aᵀ\n(a_ij = a_ji, mirror across the diagonal)"),
                        (ax[1], B, "Not symmetric: B ≠ Bᵀ\n(b₂₁ = 7 but b₁₂ = 1)")]:
        a.imshow(M, cmap="Blues", vmin=-3, vmax=8)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{M[i, j]:g}", ha="center", va="center", fontsize=15,
                       weight="bold" if i == j else "normal")
        a.plot([-0.5, 2.5], [-0.5, 2.5], "r--", lw=1.5)
        a.set_xticks(range(3)); a.set_yticks(range(3))
        a.set_xticklabels(["col 1", "col 2", "col 3"]); a.set_yticklabels(["row 1", "row 2", "row 3"])
        a.set_title(title)
    S = np.array([[3., 1.], [1., 2.]])
    t = np.linspace(0, 2 * np.pi, 200); circ = np.stack([np.cos(t), np.sin(t)])
    ell = S @ circ
    lam, V = np.linalg.eigh(S)
    a = ax[2]
    a.plot(*circ, color="grey", lw=1, label="unit circle")
    a.plot(*ell, color="tab:blue", lw=2, label="after S = [[3,1],[1,2]]")
    for k, c in zip(range(2), ["tab:red", "tab:green"]):
        v = V[:, k] * lam[k]
        a.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5))
        a.text(v[0] * 1.15 + 0.1, v[1] * 1.15 - 0.45, f"λ = {lam[k]:.2f}", color=c, fontsize=11, weight="bold")
    a.set_aspect("equal"); a.grid(alpha=0.3); a.set_xlim(-4, 4); a.set_ylim(-4, 4)
    a.legend(loc="lower right", fontsize=9)
    a.set_title("Why it matters: a symmetric matrix stretches\nalong perpendicular axes (real λ, orthogonal v)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "symmetric.png"), dpi=130); plt.close(fig)


def dot_vs_elementwise():
    """u·v = sum(u⊙v): same multiplications, different output; matrices; the broadcasting trap."""
    u = np.array([1, 2, 3]); v = np.array([4, 5, 6])
    A = np.array([[1, 2], [3, 4]]); B = np.array([[5, 6], [7, 8]])
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))

    def grid(a, M, x0, y0, label, color="#DCE9F7"):
        M = np.atleast_2d(M)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                a.add_patch(plt.Rectangle((x0 + j, y0 - i), 0.95, 0.95, fc=color, ec="grey"))
                a.text(x0 + j + 0.47, y0 - i + 0.47, f"{M[i, j]:g}", ha="center", va="center", fontsize=13)
        a.text(x0 + M.shape[1] / 2 - 0.02, y0 + 1.25, label, ha="center", fontsize=11, weight="bold")

    a = ax[0]; a.axis("off"); a.set_xlim(-0.5, 13); a.set_ylim(-3.6, 2.8)
    grid(a, u[:, None], 0, 1, "u"); a.text(1.45, -0.5, "⊙", fontsize=20, ha="center", va="center")
    grid(a, v[:, None], 2, 1, "v"); a.text(3.45, -0.5, "=", fontsize=20, ha="center", va="center")
    grid(a, (u * v)[:, None], 4, 1, "u ⊙ v", "#FCE3C8")
    a.annotate("", (8.2, -0.05), (5.2, -0.05), arrowprops=dict(arrowstyle="-|>", lw=2))
    a.text(6.7, 0.25, "add them up", ha="center", fontsize=10)
    grid(a, np.array([[u @ v]]), 8.4, 0, "u · v", "#D6F0D6")
    a.text(6.3, -3.2, "element-wise: a VECTOR (same shape)\ndot: ONE NUMBER = sum of the element-wise product",
           ha="center", fontsize=10)
    a.set_title("Vectors: same multiplications, different output")

    a = ax[1]; a.axis("off"); a.set_xlim(-0.5, 13); a.set_ylim(-4.2, 2.8)
    grid(a, A, 0, 1, "A"); grid(a, B, 3, 1, "B")
    grid(a, A @ B, 7.5, 1, "A @ B  (row · column)", "#D6F0D6")
    grid(a, A * B, 7.5, -2.2, "A * B  (A ⊙ B, cell by cell)", "#FCE3C8")
    a.text(3, -2.6, "(A @ B)₁₁ = 1·5 + 2·7 = 19\n(A ⊙ B)₁₁ = 1·5 = 5", fontsize=11, ha="center")
    a.set_title("Matrices: @ is many dot products; * is cell by cell")

    a = ax[2]; a.axis("off"); a.set_xlim(-0.5, 13); a.set_ylim(-4.2, 2.8)
    c = np.array([[1], [2], [3]]); r = np.array([[4, 5, 6]])
    grid(a, c, 0, 1, "(3,1)"); a.text(1.5, -0.5, "*", fontsize=20, ha="center", va="center")
    grid(a, r, 2, 0, "(1,3)"); a.text(5.5, -0.5, "=", fontsize=20, ha="center", va="center")
    grid(a, c * r, 6.3, 1, "(3,3)  silently!", "#F7D0D0")
    a.text(6.3, -3.4, "NumPy broadcasts * instead of erroring.\nAlways assert the shape you expect.", fontsize=10, ha="center")
    a.set_title("The trap: * with mismatched shapes broadcasts")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "dot_vs_elementwise.png"), dpi=130); plt.close(fig)


def inverse():
    """What A does to the unit square, and whether A⁻¹ can undo it."""
    cases = [(np.array([[4., 7.], [2., 6.]]), "Invertible: A = [[4,7],[2,6]]\ndet = 10: area ×10, A⁻¹ squeezes it back"),
             (np.array([[1., 2.], [2., 4.]]), "Singular: A = [[1,2],[2,4]]\ndet = 0: flattened onto a line, no way back"),
             (np.array([[1., 2.], [2., 4.001]]), "Nearly singular: [[1,2],[2,4.001]]\ndet = 0.001, cond ≈ 25,000: A⁻¹ has entries ~4000")]
    sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], float)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, (M, title) in zip(ax, cases):
        img = M @ sq
        a.fill(*sq, color="lightgrey", alpha=0.7, label="unit square (area 1)")
        a.fill(*img, color="tab:blue", alpha=0.35, label="after A")
        a.plot(*img, color="tab:blue", lw=2)
        for k, c in zip(range(2), ["tab:red", "tab:green"]):
            a.annotate("", M[:, k], (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2))
            a.text(*(M[:, k] + np.array([0.15, -0.5])), f"column {k + 1}", color=c, fontsize=10)
        a.set_aspect("equal"); a.grid(alpha=0.3)
        if M[0, 0] == 4: a.set_xlim(-1, 12); a.set_ylim(-1, 9)
        else: a.set_xlim(-0.5, 5); a.set_ylim(-0.5, 7)
        if M[1, 1] == 4:
            a.plot([2], [4], "ko", ms=7)
            a.text(2.2, 4.4, "A·[2,0] = A·[0,1] = [2,4]\ntwo inputs, one output:\nA⁻¹ can't know which", fontsize=10)
        a.set_title(title); a.legend(loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "inverse.png"), dpi=130); plt.close(fig)


def why_eigen():
    """Two places eigen-things decide what happens: PCA directions, and the largest learning rate that works."""
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[3, 1.6], [1.6, 1.2]], 400)
    C = np.cov(X.T); lam, V = np.linalg.eigh(C)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    a = ax[0]
    a.scatter(*X.T, s=6, alpha=0.4, color="grey")
    for k, c in zip([1, 0], ["tab:red", "tab:green"]):
        v = V[:, k] * 2 * np.sqrt(lam[k])
        a.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=3))
        a.text(*(v * 1.1 + np.array([0.1, 0.1])), f"eigenvector {2 - k}\nλ = {lam[k]:.2f} (variance)", color=c, fontsize=10)
    a.set_aspect("equal"); a.grid(alpha=0.3); a.set_xlim(-6, 6); a.set_ylim(-4.5, 4.5)
    a.set_title(f"PCA: eigenvectors of the covariance = main directions\nkeep eigenvector 1 → {lam[1] / lam.sum():.0%} of the variance in 1 number")
    a = ax[1]
    H = np.diag([1.0, 10.0])
    w1, w2 = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 200))
    a.contour(w1, w2, 0.5 * (w1 ** 2 + 10 * w2 ** 2), levels=15, cmap="Greys", linewidths=0.8)
    for lr, c in [(0.15, "tab:blue"), (0.21, "tab:red")]:
        w = np.array([-2.8, 0.25]); path = [w.copy()]
        for _ in range(12):
            w = w - lr * H @ w; path.append(w.copy())
        path = np.array(path)
        a.plot(*path.T, "o-", color=c, ms=4, lw=1.5,
               label=f"lr = {lr}: {'converges' if lr * 10 < 2 else 'diverges'} (1 − lr·λmax = {1 - lr * 10:+.1f})")
    a.set_xlim(-3, 3); a.set_ylim(-2, 2); a.grid(alpha=0.3); a.legend(loc="lower right", fontsize=9)
    a.set_xlabel("w₁ (Hessian eigenvalue 1)"); a.set_ylabel("w₂ (Hessian eigenvalue 10)")
    a.set_title("Gradient descent: the largest Hessian eigenvalue\nsets the learning-rate limit, lr < 2/λmax = 0.2")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "why_eigen.png"), dpi=130); plt.close(fig)


def gd_variants():
    """Same problem, same start: full-batch, stochastic (B=1) and mini-batch (B=32) gradient descent."""
    rng = np.random.default_rng(0)
    m = 2000
    x = rng.normal(0, 1, m); y = 3 * x + 2 + rng.normal(0, 1, m)
    def loss(w, b): return 0.5 * np.mean((w * x + b - y) ** 2)
    def grad(w, b, idx):
        e = w * x[idx] + b - y[idx]
        return np.array([np.mean(e * x[idx]), np.mean(e)])
    runs = {}
    for name, B, lr, c in [("Batch GD (B = 2000, all data)", m, 0.3, "tab:blue"),
                           ("Stochastic GD (B = 1)", 1, 0.02, "tab:red"),
                           ("Mini-batch GD (B = 32)", 32, 0.1, "tab:green")]:
        th = np.array([-2.0, -3.0]); path = [th.copy()]; seen = [0]; L = [loss(*th)]
        for epoch in range(3):
            perm = rng.permutation(m)
            for k in range(0, m, B):
                idx = perm[k:k + B]
                th = th - lr * grad(*th, idx)
                path.append(th.copy()); seen.append(seen[-1] + len(idx)); L.append(loss(*th))
        runs[name] = (np.array(path), np.array(seen), np.array(L), c, B)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
    W, Bb = np.meshgrid(np.linspace(-2.5, 4.5, 200), np.linspace(-3.5, 3.5, 200))
    Z = 0.5 * (np.mean(x ** 2) * W ** 2 + 2 * np.mean(x) * W * Bb + Bb ** 2 - 2 * np.mean(x * y) * W - 2 * np.mean(y) * Bb + np.mean(y ** 2))
    a = ax[0]
    a.contour(W, Bb, Z, levels=20, cmap="Greys", linewidths=0.7)
    for name, (P, S, L, c, B) in runs.items():
        k = min(len(P), 400)
        a.plot(P[:k, 0], P[:k, 1], "-", color=c, lw=1.6 if B > 1 else 0.8, alpha=0.9, label=name)
        a.plot(P[:k, 0], P[:k, 1], ".", color=c, ms=3)
    a.plot(3, 2, "k*", ms=14); a.text(3.1, 2.15, "minimum", fontsize=10)
    a.set_xlabel("w"); a.set_ylabel("b"); a.legend(loc="lower right", fontsize=9)
    a.set_title("Same start, same loss surface (first 400 steps)\nbatch: smooth but only 3 steps in 3 epochs · SGD: many noisy steps")
    a = ax[1]
    for name, (P, S, L, c, B) in runs.items():
        a.plot(S / m, L, color=c, lw=1.5, label=name)
    a.axhline(loss(3, 2), color="k", ls="--", lw=1, label="noise floor (best possible)")
    a.set_yscale("log"); a.set_xlabel("epochs (passes over the data) = compute spent")
    a.set_ylabel("training loss"); a.legend(fontsize=9); a.grid(alpha=0.3)
    a.set_title("Per example seen: SGD drops fastest but keeps jittering;\nbatch needs many epochs; mini-batch is fast AND settles\n(1 epoch = 1 batch step = 63 mini-batch steps = 2000 SGD steps)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "gd_variants.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    weighted_vote()
    knobs_gradient()
    symmetric()
    dot_vs_elementwise()
    inverse()
    why_eigen()
    gd_variants()
