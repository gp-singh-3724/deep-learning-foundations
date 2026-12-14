"""Figures for the calculus recap. Run from the repo root:  .venv/bin/python 00b-calculus-recap/code/make_figures.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIG, exist_ok=True)
sigma = lambda z: 1 / (1 + np.exp(-z))
C1, C2, C3, C4 = "#4C72B0", "#DD8452", "#55A868", "#C44E52"


def c1_derivative():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    f = lambda x: x ** 2; x0 = 1.0; xs = np.linspace(-0.2, 2.6, 200)
    ax[0].plot(xs, f(xs), "k", lw=2, label="f(x) = x²")
    for h, col in [(1.5, C4), (0.8, C2), (0.3, C3)]:
        s = (f(x0 + h) - f(x0)) / h
        ax[0].plot(xs, f(x0) + s * (xs - x0), color=col, lw=1, ls="--", label=f"h = {h}: slope (f(x+h)−f(x))/h = {s:.1f}")
        ax[0].plot([x0 + h], [f(x0 + h)], "o", color=col)
    ax[0].plot(xs, f(x0) + 2 * (xs - x0), color=C1, lw=2.5, label="h → 0: tangent, slope f'(1) = 2")
    ax[0].plot([x0], [f(x0)], "ko", ms=8)
    ax[0].set_ylim(-1, 6.5); ax[0].legend(fontsize=8, loc="upper left"); ax[0].grid(alpha=.3)
    ax[0].set_title("The derivative = the slope you get as the step h shrinks to 0\n"
                    r"$f'(x) = \lim_{h\to 0}\,\frac{f(x+h)-f(x)}{h}$", fontsize=11)
    hs = np.logspace(-14, 0, 200)
    fwd = np.abs((np.sin(1 + hs) - np.sin(1)) / hs - np.cos(1))
    cen = np.abs((np.sin(1 + hs) - np.sin(1 - hs)) / (2 * hs) - np.cos(1))
    ax[1].loglog(hs, fwd, color=C2, label="forward  (f(x+h) − f(x)) / h:  error ∝ h")
    ax[1].loglog(hs, cen, color=C1, label="central  (f(x+h) − f(x−h)) / 2h:  error ∝ h²")
    ax[1].axvline(1e-5, color="gray", ls=":"); ax[1].text(1.3e-5, 1e-13, "h = 1e-5\n(our gradient checks)", fontsize=8)
    ax[1].text(1e-13, 1e-2, "rounding\nerror wins", fontsize=9, color="gray"); ax[1].text(3e-3, 1e-9, "curve\nbends", fontsize=9, color="gray")
    ax[1].set_xlabel("step h"); ax[1].set_ylabel("error vs the true derivative cos(1)"); ax[1].legend(fontsize=8, loc="lower left")
    ax[1].set_title("Computing a derivative by nudging (f = sin, x = 1):\ncentral differences are far more accurate", fontsize=11)
    ax[1].grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "c1_derivative.png"), dpi=130); plt.close(fig)


def c2_activations():
    z = np.linspace(-6, 6, 400)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for a, f, d, name, dname in [
        (ax[0], sigma(z), sigma(z) * (1 - sigma(z)), "σ(z) = 1/(1+e⁻ᶻ)", "σ'(z) = σ(z)(1−σ(z))  ≤ 0.25"),
        (ax[1], np.tanh(z), 1 - np.tanh(z) ** 2, "tanh(z)", "tanh'(z) = 1 − tanh²(z)  ≤ 1"),
        (ax[2], np.maximum(0, z), (z > 0).astype(float), "ReLU(z) = max(0, z)", "ReLU'(z) = 1 if z > 0 else 0")]:
        a.plot(z, f, "k", lw=2, label=name); a.plot(z, d, color=C4, lw=2, label=dname)
        a.axhline(0, color="gray", lw=.5); a.legend(fontsize=8, loc="upper left"); a.grid(alpha=.3); a.set_xlabel("z")
    ax[0].set_ylim(-0.1, 1.15); ax[1].set_ylim(-1.15, 1.6); ax[2].set_ylim(-0.3, 4)
    ax[0].set_title("sigmoid: slope never above 0.25\n→ the gradient shrinks at every layer", fontsize=10)
    ax[1].set_title("tanh: steeper, still flat at the ends", fontsize=10)
    ax[2].set_title("ReLU: slope exactly 1 when on\n→ no shrinking (why deep nets use it)", fontsize=10)
    a = np.linspace(0.01, 0.99, 300)
    ax[3].semilogy(a, np.abs(2 * (a - 1) * a * (1 - a)), color=C1, lw=2, label="squared error: |2(a−y)·σ'(z)|")
    ax[3].semilogy(a, np.abs(a - 1), color=C2, lw=2, label="cross-entropy: |a − y|  (σ' cancels)")
    ax[3].set_xlabel("output a  (correct answer y = 1)"); ax[3].set_ylabel("|∂C/∂z|"); ax[3].legend(fontsize=8); ax[3].grid(alpha=.3)
    ax[3].set_title("Cost derivatives after a sigmoid: when\nbadly wrong (a≈0), cross-entropy pushes hardest", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "c2_activations.png"), dpi=130); plt.close(fig)


def node(ax, x, y, label, val=None, grad=None, col="#9ECAE9", r=0.42):
    ax.add_patch(plt.Circle((x, y), r, fc=col, ec="k", zorder=3)); ax.text(x, y, label, ha="center", va="center", fontsize=11, zorder=4)
    if val is not None:
        ax.text(x, y + r + 0.12, val, ha="center", color="#1F4E9A", fontsize=9)
    if grad is not None:
        ax.text(x, y - r - 0.12, grad, ha="center", va="top", color="#B2182B", fontsize=9)


def arrow(ax, p, q, label="", r=0.45, off=0.22):
    v = np.subtract(q, p); v = v / np.linalg.norm(v)
    ax.annotate("", xy=tuple(np.subtract(q, r * v)), xytext=tuple(np.add(p, r * v)), arrowprops=dict(arrowstyle="->", lw=1.5))
    m = np.add(p, q) / 2
    ax.text(m[0], m[1] + off, label, ha="center", fontsize=8.5, color="#555")


def c3_chain_rule():
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    for a in ax:
        a.axis("off")
    a = ax[0]; a.set_xlim(-0.6, 9.6); a.set_ylim(-2.2, 2)
    x = 1.2; u = x ** 2; y = np.sin(u)
    node(a, 0, 0, "x", f"{x}", f"dy/dx = {np.cos(u) * 2 * x:.3f}")
    node(a, 4.5, 0, "u", f"u = x² = {u:.2f}", f"dy/du = {np.cos(u):.3f}", "#C9E4C5")
    node(a, 9, 0, "y", f"y = sin u = {y:.3f}", "dy/dy = 1", "#F2C14E")
    arrow(a, (0, 0), (4.5, 0), f"du/dx = 2x = {2 * x}")
    arrow(a, (4.5, 0), (9, 0), f"dy/du = cos u = {np.cos(u):.3f}")
    a.text(4.5, -1.6, f"dy/dx = dy/du × du/dx = {np.cos(u):.3f} × {2 * x} = {np.cos(u) * 2 * x:.3f}", ha="center", fontsize=11, color="#B2182B")
    a.set_title("ONE path: rates MULTIPLY along the chain\n(y = sin(x²))", fontsize=11)
    b = ax[1]; b.set_xlim(-0.6, 9.6); b.set_ylim(-2.6, 2.6)
    x = 0.9; u, v = x ** 2, np.sin(x)
    node(b, 0, 0, "x", f"{x}", f"dy/dx = {v * 2 * x + u * np.cos(x):.3f}")
    node(b, 4.5, 1.4, "u", f"u = x² = {u:.2f}", col="#C9E4C5"); node(b, 4.5, -1.4, "v", None, f"v = sin x = {v:.3f}", "#C9E4C5")
    node(b, 9, 0, "y", f"y = u·v = {u * v:.3f}", col="#F2C14E")
    arrow(b, (0, 0), (4.5, 1.4), f"du/dx = 2x = {2 * x:.1f}", off=0.3); arrow(b, (0, 0), (4.5, -1.4), f"dv/dx = cos x = {np.cos(x):.3f}", off=-0.55)
    arrow(b, (4.5, 1.4), (9, 0), f"∂y/∂u = v = {v:.3f}", off=0.3); arrow(b, (4.5, -1.4), (9, 0), f"∂y/∂v = u = {u:.2f}", off=-0.55)
    b.text(4.5, -2.45, f"dy/dx = (∂y/∂u)(du/dx) + (∂y/∂v)(dv/dx) = {v:.3f}×{2 * x:.1f} + {u:.2f}×{np.cos(x):.3f} = {v * 2 * x + u * np.cos(x):.3f}",
           ha="center", fontsize=10.5, color="#B2182B")
    b.set_title("SEVERAL paths: multiply along each path, then ADD the paths\n(y = x²·sin x; this is where Σ in backprop comes from)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "c3_chain_rule.png"), dpi=130); plt.close(fig)


def c4_gradient():
    f = lambda x, y: 0.5 * x ** 2 + 1.5 * y ** 2 + 0.6 * x * y
    X, Y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2.2, 2.2, 200))
    fig = plt.figure(figsize=(15, 4.8))
    a = fig.add_subplot(1, 3, 1, projection="3d")
    a.plot_surface(X, Y, f(X, Y), cmap="viridis", alpha=0.75, linewidth=0)
    xs = np.linspace(-3, 3, 50); a.plot(xs, np.full_like(xs, 1.0), f(xs, 1.0), color=C4, lw=3, label="slice y = 1: ∂f/∂x is its slope")
    ys = np.linspace(-2.2, 2.2, 50); a.plot(np.full_like(ys, -1.5), ys, f(-1.5, ys), color=C2, lw=3, label="slice x = −1.5: ∂f/∂y is its slope")
    a.set_xlabel("x"); a.set_ylabel("y"); a.set_zlabel("f"); a.legend(fontsize=7, loc="upper left")
    a.set_title("Partial derivative = slope along ONE axis,\nholding the others fixed", fontsize=10)
    b = fig.add_subplot(1, 3, 2)
    b.contour(X, Y, f(X, Y), levels=14, cmap="viridis")
    P, Q = np.meshgrid(np.linspace(-2.6, 2.6, 9), np.linspace(-1.9, 1.9, 7))
    b.quiver(P, Q, P + 0.6 * Q, 3 * Q + 0.6 * P, color=C4, angles="xy", scale=45, width=0.004)
    b.set_aspect("equal"); b.set_title("∇f = (∂f/∂x, ∂f/∂y) at every point:\npoints straight uphill, at right angles to the contours", fontsize=10)
    b.set_xlabel("x"); b.set_ylabel("y")
    c = fig.add_subplot(1, 3, 3)
    p = np.array([1.5, 1.0]); g = np.array([p[0] + 0.6 * p[1], 3 * p[1] + 0.6 * p[0]])
    th = np.linspace(0, 2 * np.pi, 360); rates = g[0] * np.cos(th) + g[1] * np.sin(th)
    c.plot(np.degrees(th), rates, color=C1, lw=2); c.axhline(0, color="gray", lw=.5)
    best = np.degrees(np.arctan2(g[1], g[0])) % 360
    c.axvline(best, color=C4, ls="--"); c.text(best + 8, rates.max() * 0.55, f"max = |∇f| = {np.linalg.norm(g):.2f}\nin the gradient's direction", fontsize=8, color=C4, bbox=dict(fc="white", ec="none", alpha=0.9))
    c.axvline((best + 180) % 360, color=C3, ls="--"); c.text((best + 180) % 360 - 8, rates.min() * 0.55, s="most negative:\n−∇f (gradient descent)", ha="right", fontsize=8, color=C3, bbox=dict(fc="white", ec="none", alpha=0.9))
    c.set_xlabel("direction u (degrees)"); c.set_ylabel("rate of change ∇f · u"); c.grid(alpha=.3)
    c.set_title(f"At (1.5, 1): how fast f changes in each direction.\nSteepest = gradient (Cauchy–Schwarz)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "c4_gradient.png"), dpi=130); plt.close(fig)


def c5_matrix():
    rng = np.random.default_rng(3)
    d = rng.normal(size=(3, 1)); x = rng.random((4, 1))
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw=dict(width_ratios=[1, 4, 0.6, 4]))
    m = np.abs(d @ x.T).max()
    ax[0].imshow(d, cmap="RdBu_r", vmin=-2, vmax=2); ax[0].set_title("δ = ∂C/∂z\n(3, 1)", fontsize=10)
    ax[1].imshow(x.T, cmap="Greys", vmin=0, vmax=1); ax[1].set_title("xᵀ: the inputs\n(1, 4)", fontsize=10)
    ax[2].axis("off"); ax[2].text(0.5, 0.5, "=", fontsize=30, ha="center", va="center")
    ax[3].imshow(d @ x.T, cmap="RdBu_r", vmin=-m, vmax=m); ax[3].set_title("∂C/∂W = δ xᵀ\n(3, 4): same shape as W", fontsize=10)
    for (i, j), v in np.ndenumerate(d):
        ax[0].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
    for (i, j), v in np.ndenumerate(x.T):
        ax[1].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="red")
    for (i, j), v in np.ndenumerate(d @ x.T):
        ax[3].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Entry (j, k) of the weight gradient = δ_j × x_k: \"how much neuron j's output should change\" × \"how active input k was\"",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "c5_matrix_gradient.png"), dpi=130); plt.close(fig)


def c6_taylor():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    xs = np.linspace(-1.5, 2.5, 300); x0 = 0.5
    ax[0].plot(xs, np.cos(xs), "k", lw=2, label="f(x) = cos x")
    ax[0].plot(xs, np.cos(x0) - np.sin(x0) * (xs - x0), color=C2, lw=1.5, label="1st order: f + f'·h  (the tangent)")
    ax[0].plot(xs, np.cos(x0) - np.sin(x0) * (xs - x0) - 0.5 * np.cos(x0) * (xs - x0) ** 2, color=C1, lw=1.5, label="2nd order: + ½ f''·h²  (adds curvature)")
    ax[0].plot(x0, np.cos(x0), "ko"); ax[0].set_ylim(-1.5, 1.5); ax[0].legend(fontsize=8, loc="lower left"); ax[0].grid(alpha=.3)
    ax[0].set_title("Taylor: zoom in, every smooth function looks\nlike a line (1st order), then a parabola (2nd)", fontsize=10)
    for lam, col in [(0.5, C3), (2, C1), (8, C4)]:
        ax[1].plot(xs, 0.5 * lam * (xs - 0.5) ** 2, color=col, lw=2, label=f"f'' = λ = {lam}")
    ax[1].set_ylim(0, 3); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    ax[1].set_title("The second derivative = curvature:\nhow fast the slope itself changes", fontsize=10)
    lam = 2.0
    for eta, col in [(0.3, C3), (0.85, C1), (1.05, C4)]:
        w = 1.0; path = [w]
        for _ in range(12):
            w = w - eta * lam * w; path.append(w)
        ax[2].plot(path, "o-", color=col, ms=3, label=f"η = {eta}: ×(1 − ηλ) = ×{1 - eta * lam:+.1f} per step")
    ax[2].axhline(0, color="gray", lw=.5); ax[2].set_ylim(-3, 3); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
    ax[2].set_xlabel("step"); ax[2].set_ylabel("distance from the minimum")
    ax[2].set_title("Gradient descent on C = ½λw², λ = 2:\nconverges only if η < 2/λ = 1", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "c6_taylor_curvature.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    c1_derivative(); c2_activations(); c3_chain_rule(); c4_gradient(); c5_matrix(); c6_taylor()
    print("figures written to", FIG)
