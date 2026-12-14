"""Figures for the linear algebra recap, including two measured MNIST experiments:
  - cosine similarity between the average images of the 10 digits                         (la1)
  - SVD compression of a TRAINED weight matrix: accuracy vs rank                          (la5)

Run from the repo root:  .venv/bin/python 00a-linear-algebra-recap/code/make_figures.py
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


def load():
    tr = datasets.MNIST(DATA, train=True, download=True); te = datasets.MNIST(DATA, train=False, download=True)
    f = lambda d: d.data.numpy().reshape(-1, 784).T / 255.0
    return f(tr), tr.targets.numpy(), f(te), te.targets.numpy()


def arrow(ax, v, col, label, origin=(0, 0), at=None, ls="-"):
    ax.annotate("", xy=(origin[0] + v[0], origin[1] + v[1]), xytext=origin, arrowprops=dict(arrowstyle="->", lw=2.2, color=col, ls=ls))
    if label:
        ax.text(*(at if at else (origin[0] + v[0] * 1.04, origin[1] + v[1] * 1.04 + 0.15)), label, color=col, fontsize=10)


def la1_vectors(X, Y):
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
    a, b = np.array([3.0, 1.0]), np.array([1.0, 2.0])
    arrow(ax[0], a, C1, "a = (3, 1)", at=(1.6, 0.05)); arrow(ax[0], b, C2, "b = (1, 2)", at=(-0.3, 2.2))
    arrow(ax[0], b, C2, "", origin=a, ls="--"); arrow(ax[0], a + b, "k", "a + b = (4, 3)", at=(2.4, 3.3)); arrow(ax[0], -0.5 * a, C3, "−½a", at=(-1.9, -0.85))
    ax[0].set_xlim(-2, 5); ax[0].set_ylim(-1, 4); ax[0].set_aspect("equal"); ax[0].grid(alpha=.3)
    ax[0].set_title("A vector = a list of numbers = an arrow.\nAdd tip-to-tail; multiply to stretch/flip", fontsize=10)
    a, b = np.array([3.5, 1.0]), np.array([1.5, 2.5])
    u = a / np.linalg.norm(a); proj = (b @ u) * u
    arrow(ax[1], a, C1, "a"); arrow(ax[1], b, C2, "b")
    ax[1].plot([b[0], proj[0]], [b[1], proj[1]], "k:"); ax[1].plot([0, proj[0]], [0, proj[1]], color=C4, lw=4, alpha=.6)
    ax[1].text(proj[0] * 0.35, proj[1] * 0.35 - 0.45, "length = b·â\n(projection)", color=C4, fontsize=9)
    th = np.linspace(np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0]), 30)
    ax[1].plot(0.8 * np.cos(th), 0.8 * np.sin(th), "k", lw=1); ax[1].text(0.9, 0.55, "θ", fontsize=11)
    ax[1].set_xlim(-0.5, 4.2); ax[1].set_ylim(-1, 3.2); ax[1].set_aspect("equal"); ax[1].grid(alpha=.3)
    ax[1].set_title(f"Dot product a·b = Σ aᵢbᵢ = |a||b|cos θ = {a @ b:.2f}\n= how much b points along a", fontsize=10)
    means = np.stack([X[:, Y == d].mean(1) for d in range(10)])
    nm = means / np.linalg.norm(means, axis=1, keepdims=True); S = nm @ nm.T
    im = ax[2].imshow(S, cmap="viridis", vmin=0.3, vmax=1); plt.colorbar(im, ax=ax[2], fraction=0.046)
    ax[2].set_xticks(range(10)); ax[2].set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            ax[2].text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if S[i, j] < 0.7 else "k")
    off = S + np.eye(10) * -9; i, j = np.unravel_index(off.argmax(), S.shape); i2, j2 = np.unravel_index((S + np.eye(10) * 9).argmin(), S.shape)
    ax[2].set_title(f"Cosine similarity of the average digit images\n(784-D vectors): most alike {i}&{j} ({S[i, j]:.2f}), least {i2}&{j2} ({S[i2, j2]:.2f})", fontsize=10)
    ns = np.array([4, 16, 64, 256, 784, 2048]); rng = np.random.default_rng(0)
    raw = [np.std([rng.normal(size=n) @ rng.normal(size=n) for _ in range(1000)]) for n in ns]
    sc = [np.std([rng.normal(size=n) @ (rng.normal(size=n) / np.sqrt(n)) for _ in range(1000)]) for n in ns]
    ax[3].loglog(ns, raw, "o-", color=C4, label="w·x, entries N(0,1): std grows like √n")
    ax[3].loglog(ns, np.sqrt(ns), "k:", label="√n")
    ax[3].loglog(ns, sc, "o-", color=C3, label="w scaled by 1/√n (Xavier): std stays 1")
    ax[3].set_xlabel("vector length n (inputs to a neuron)"); ax[3].set_ylabel("std of the dot product"); ax[3].legend(fontsize=8)
    ax[3].grid(alpha=.3, which="both"); ax[3].set_title("Why initial weights are divided by √n_in:\na sum of n random terms grows like √n", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "la1_vectors_dot.png"), dpi=130); plt.close(fig)
    print(f"la1: most similar average digits {i}&{j}: {S[i, j]:.3f}; least {i2}&{j2}: {S[i2, j2]:.3f}")


def la2_transformations():
    mats = [("identity", np.eye(2)), ("rotation 30°", np.array([[np.cos(.52), -np.sin(.52)], [np.sin(.52), np.cos(.52)]])),
            ("stretch x2, squash y½", np.array([[2, 0], [0, .5]])), ("shear", np.array([[1, 1], [0, 1]])),
            ("rank 1: squash onto a line", np.array([[1, 2], [0.5, 1]]))]
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.2))
    g = np.linspace(-2, 2, 9); t = np.linspace(-2, 2, 50)
    face = np.array([[-.6, .6], [.6, .6], [.6, -.2], [0, -.6], [-.6, -.2], [-.6, .6]]).T
    for a, (name, M) in zip(ax, mats):
        for c in g:
            for P, col in [(np.vstack([np.full_like(t, c), t]), "#BBB"), (np.vstack([t, np.full_like(t, c)]), "#BBB")]:
                Q = M @ P; a.plot(Q[0], Q[1], color=col, lw=0.6)
        F = M @ face; a.fill(F[0], F[1], color=C2, alpha=.6)
        for v, col, lab in [(M[:, 0], C4, "col 1 = W·(1,0)"), (M[:, 1], C1, "col 2 = W·(0,1)")]:
            a.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2.5, color=col))
        a.set_xlim(-3, 3); a.set_ylim(-3, 3); a.set_aspect("equal")
        a.set_title(f"{name}\nW = {np.round(M, 2).tolist()}\ndet = {np.linalg.det(M):.2f}, rank = {np.linalg.matrix_rank(M)}", fontsize=9)
    ax[0].plot([], [], color=C4, lw=2.5, label="where (1,0) lands = column 1"); ax[0].plot([], [], color=C1, lw=2.5, label="where (0,1) lands = column 2")
    ax[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("A matrix is a function that moves every point. It keeps grid lines straight and evenly spaced (linear). "
                 "Its columns say where the axes land; det = how much area scales", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(FIG, "la2_transformations.png"), dpi=130); plt.close(fig)


def la3_matmul_views():
    rng = np.random.default_rng(4); W = np.round(rng.normal(size=(3, 4)), 1); x = np.round(rng.random(4), 1); y = W @ x
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.3))
    for a in ax:
        a.axis("off"); a.set_xlim(0, 15); a.set_ylim(-1, 5)

    def grid(a, M, x0, y0, hl=None, hc=None, col=None):
        for (i, j), v in np.ndenumerate(M):
            fc = "white"
            if hl is not None and i == hl:
                fc = "#FDE2C4"
            if hc is not None and j == hc:
                fc = "#D6E6F5"
            a.add_patch(plt.Rectangle((x0 + j, y0 - i), 1, 1, fc=fc, ec="k"))
            a.text(x0 + j + .5, y0 - i + .5, f"{v:g}", ha="center", va="center", fontsize=9)
    grid(ax[0], W, 0.5, 3, hl=0); grid(ax[0], x[:, None], 5.5, 3.5); ax[0].text(7, 2.5, "=", fontsize=20)
    grid(ax[0], np.round(y, 2)[:, None], 8, 3, hl=0)
    ax[0].text(9.5, 3.5, f"y₁ = row 1 · x\n= {' + '.join(f'({W[0, j]:g})({x[j]:g})' for j in range(4))}\n= {y[0]:.2f}", fontsize=9, va="center")
    ax[0].text(7.5, -0.6, "ROW VIEW: each output = a dot product = one neuron's weighted sum", ha="center", fontsize=11, color=C2)
    grid(ax[1], W, 0.5, 3, hc=0); grid(ax[1], x[:, None], 5.5, 3.5); ax[1].text(7, 2.5, "=", fontsize=20)
    ax[1].text(8, 2.5, "  " + "  +  ".join(f"{x[j]:g}·col{j + 1}" for j in range(4)) + f"\n\n  = {np.round(y, 2).tolist()}", fontsize=9, va="center")
    ax[1].text(7.5, -0.6, "COLUMN VIEW: the output = a mix of W's columns, weighted by the inputs", ha="center", fontsize=11, color=C1)
    fig.suptitle("Two ways to read y = W x  (W: 3×4, x: 4 numbers → y: 3 numbers). Same answer; both are useful", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "la3_matvec_views.png"), dpi=130); plt.close(fig)


def la4_eigen():
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    A = np.array([[2.0, 1.0], [1.0, 2.0]]); lam, Q = np.linalg.eigh(A)
    th = np.linspace(0, 2 * np.pi, 200); circ = np.vstack([np.cos(th), np.sin(th)]); E = A @ circ
    ax[0].plot(circ[0], circ[1], color="#999", label="unit circle"); ax[0].plot(E[0], E[1], color="k", label="after A")
    for k, col in [(1, C4), (0, C3)]:
        v = Q[:, k]; ax[0].annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2, color=col, alpha=.5))
        ax[0].annotate("", xy=lam[k] * v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2.5, color=col))
        ax[0].text(*((lam[k] * v * 1.08 + np.array([0.05, 0.1])) if k == 1 else np.array([-3.2, 1.0])), f"eigenvector, λ = {lam[k]:g}", color=col, fontsize=9)
    for ang in [0.3, 1.2, 2.0]:
        p = np.array([np.cos(ang), np.sin(ang)]); ax[0].annotate("", xy=A @ p, xytext=p, arrowprops=dict(arrowstyle="->", color="#BBB"))
    ax[0].set_aspect("equal"); ax[0].set_xlim(-3.4, 3.4); ax[0].set_ylim(-3.4, 3.4); ax[0].legend(fontsize=8, loc="lower right"); ax[0].grid(alpha=.3)
    ax[0].set_title("A = [[2,1],[1,2]] turns the circle into an ellipse.\nEigenvectors keep their direction, only stretch: Av = λv", fontsize=10)
    rng = np.random.default_rng(0)
    for s, col in [(0.9, C1), (1.0, C3), (1.1, C4)]:
        M = s * np.linalg.qr(rng.normal(size=(64, 64)))[0]; h = rng.normal(size=64); n0 = np.linalg.norm(h); r = [1]
        for _ in range(60):
            h = M @ h; r.append(np.linalg.norm(h) / n0)
        ax[1].semilogy(r, color=col, lw=2, label=f"all |λ| = {s}: ×{r[-1]:.1e} after 60")
    ax[1].set_xlabel("number of layers (multiplications)"); ax[1].set_ylabel("signal size (relative)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    ax[1].set_title("Multiply by the same matrix again and again:\nsize ~ λ^depth → vanishing or exploding signals", fontsize=10)
    H = np.array([[2.0, 3.0], [3.0, 10.0]]); lh, Qh = np.linalg.eigh(H)
    G1, G2 = np.meshgrid(np.linspace(-2, 2, 200), np.linspace(-2, 2, 200))
    ax[2].contour(G1, G2, 0.5 * (H[0, 0] * G1 ** 2 + 2 * H[0, 1] * G1 * G2 + H[1, 1] * G2 ** 2), levels=12, cmap="viridis")
    for k, col in [(0, C3), (1, C4)]:
        v = Qh[:, k] * 1.6; ax[2].plot([-v[0], v[0]], [-v[1], v[1]], color=col, lw=2.5, label=f"eigenvector, curvature λ = {lh[k]:.0f}")
    ax[2].set_aspect("equal"); ax[2].legend(fontsize=8, loc="lower right")
    ax[2].set_title("Hessian of a cost bowl: eigenvectors = the bowl's axes,\neigenvalues = curvature along them (η < 2/λmax)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "la4_eigen.png"), dpi=130); plt.close(fig)


def train(X, Y, hidden=64, epochs=3, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / 784), (hidden, 784)); b1 = np.zeros((hidden, 1))
    W2 = rng.normal(0, np.sqrt(2 / hidden), (10, hidden)); b2 = np.zeros((10, 1))
    for _ in range(epochs):
        order = rng.permutation(X.shape[1])
        for k in range(0, X.shape[1], 64):
            i = order[k:k + 64]; x = X[:, i]; T = np.eye(10)[Y[i]].T
            h = np.maximum(0, W1 @ x + b1); z = W2 @ h + b2
            p = np.exp(z - z.max(0)); p /= p.sum(0); d2 = (p - T) / len(i)
            d1 = (W2.T @ d2) * (h > 0)
            W2 -= lr * d2 @ h.T; b2 -= lr * d2.sum(1, keepdims=True); W1 -= lr * d1 @ x.T; b1 -= lr * d1.sum(1, keepdims=True)
    return W1, b1, W2, b2


def acc(W1, b1, W2, b2, X, Y):
    return 100 * np.mean((W2 @ np.maximum(0, W1 @ X + b1) + b2).argmax(0) == Y)


def la5_svd(X, Y, Xt, Yt):
    W1, b1, W2, b2 = train(X, Y)
    full = acc(W1, b1, W2, b2, Xt, Yt)
    U, S, Vt = np.linalg.svd(W1, full_matrices=False)
    ks = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]; accs = []
    print(f"la5: trained 784-64-10 ReLU network: {full:.2f}% test. Layer 1 is 64×784 = {64 * 784:,} weights")
    for k in ks:
        Wk = U[:, :k] @ np.diag(S[:k]) @ Vt[:k]; a = acc(Wk, b1, W2, b2, Xt, Yt); accs.append(a)
        print(f"     rank {k:2d}: {k * (64 + 784):6,} numbers ({100 * k * (64 + 784) / (64 * 784):5.1f}% of the layer) → {a:.2f}%")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    rng = np.random.default_rng(3); idx = rng.choice(Xt.shape[1], 64, replace=False)
    coll = np.vstack([np.hstack([Xt[:, idx[r * 8 + c]].reshape(28, 28) for c in range(8)]) for r in range(8)])
    u, s, vt = np.linalg.svd(coll)
    tiles = []
    for k in [1, 5, 20, 60, 224]:
        tiles.append(np.clip(u[:, :k] @ np.diag(s[:k]) @ vt[:k], 0, 1))
    ax[0].imshow(np.hstack([np.pad(t, ((0, 0), (0, 6)), constant_values=1) for t in tiles]), cmap="gray"); ax[0].axis("off")
    for n, k in enumerate([1, 5, 20, 60, 224]):
        ax[0].text(n * 230 + 112, 240, f"rank {k}\n{100 * k * 448 / 224 ** 2:.0f}% of the numbers" if k < 224 else "original", ha="center", va="top", fontsize=8)
    ax[0].set_title("SVD keeps the k most important 'rank-1 layers' of a matrix\n(here a 224×224 image of 64 test digits)", fontsize=10)
    ax[1].plot(range(1, 65), S, "o-", ms=3, color=C1); ax[1].set_ylim(0, S[0] * 1.1); ax[1].grid(alpha=.3)
    ax[1].set_xlabel("index"); ax[1].set_ylabel("singular value σ")
    ax[1].set_title("Singular values of the TRAINED layer 1 (64×784):\nthey fall steadily; the top ones stretch ~3× more", fontsize=10)
    ax[2].plot(ks, accs, "o-", color=C4); ax[2].axhline(full, color="gray", ls="--", label=f"full matrix: {full:.1f}%")
    ax[2].set_xlabel("rank k kept"); ax[2].set_ylabel("test accuracy (%)"); ax[2].legend(); ax[2].grid(alpha=.3)
    i16 = ks.index(16)
    ax[2].set_title(f"Compress layer 1 to rank k, no retraining.\nRank 16 = {100 * 16 * 848 / 50176:.0f}% of the weights → {accs[i16]:.1f}%", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "la5_svd.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    X, Y, Xt, Yt = load()
    la1_vectors(X, Y); la2_transformations(); la3_matmul_views(); la4_eigen(); la5_svd(X, Y, Xt, Yt)
    print("figures written to", FIG)
