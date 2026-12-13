"""Figures used in FAQ.md (deep-learning foundations).

  faq/figures/weighted_vote.png    how one layer affects the next
  faq/figures/knobs_gradient.png   weights as radio knobs, tuned by gradient descent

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


if __name__ == "__main__":
    weighted_vote()
    knobs_gradient()
