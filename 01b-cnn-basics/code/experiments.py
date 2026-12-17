"""Experiments + figures for CNN basics (01b). Run from the repo root (~5 min on a laptop CPU):
    .venv/bin/python 01b-cnn-basics/code/experiments.py

E1  MLP vs CNN on MNIST: accuracy, parameters, MACs, activation memory
E2  shift the test digits by d pixels (never seen in training): who copes?
E3  scramble the pixel order (same fixed permutation for train and test): who cares?
E4  what the CNN learned: first-layer kernels and feature maps
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
DATA = os.path.join(os.path.dirname(HERE), "data")
C = {"MLP": "#4C72B0", "CNN": "#C44E52", "CNN-GAP": "#55A868"}
torch.set_num_threads(max(1, os.cpu_count() - 1))

tr, te = datasets.MNIST(DATA, train=True, download=True), datasets.MNIST(DATA, train=False, download=True)
X = (tr.data.float() / 255).unsqueeze(1); Y = tr.targets; Xt = (te.data.float() / 255).unsqueeze(1); Yt = te.targets


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=130); plt.close(fig); print("   saved", name)


# --------------------------------------------------------------------------------------------------------- models
def make(name):
    if name == "MLP":                                   # the 3Blue1Brown-style network, a bit wider
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    if name == "CNN":                                   # two conv blocks, then one fully-connected layer
        return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(16 * 7 * 7, 10))
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # CNN-GAP: no FC layer;
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # a 10-channel conv, then
                         nn.Conv2d(32, 10, 3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten())  # average over space


def train(name, Xtr, seed, epochs=3):
    torch.manual_seed(seed); m = make(name); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr))
        for k in range(0, len(Xtr), 128):
            i = perm[k:k + 128]; loss = F.cross_entropy(m(Xtr[i]), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def acc(m, Xe):
    return 100 * sum((m(Xe[k:k + 2000]).argmax(1) == Yt[k:k + 2000]).sum().item() for k in range(0, len(Xe), 2000)) / len(Xe)


def costs(m):
    """Parameters, multiply-accumulates and the largest activation tensor for one 28×28 image (via forward hooks)."""
    macs, acts = [0], [784]
    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            macs[0] += out.numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):
            macs[0] += mod.in_features * mod.out_features
        acts.append(out.numel())
    hs = [l.register_forward_hook(hook) for l in m if not isinstance(l, nn.Sequential)]
    with torch.no_grad():
        m(torch.zeros(1, 1, 28, 28))
    for h in hs:
        h.remove()
    return sum(p.numel() for p in m.parameters()), macs[0], max(acts)


def shift(Xe, dx, dy=0):
    out = torch.zeros_like(Xe)
    H = Xe.shape[-1]
    out[..., max(dy, 0):H + min(dy, 0), max(dx, 0):H + min(dx, 0)] = Xe[..., max(-dy, 0):H - max(dy, 0), max(-dx, 0):H - max(dx, 0)]
    return out


# --------------------------------------------------------------------------------------------------------- concept figures
def fig_sliding():
    x = np.array([[0, 0, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 1, 1, 1]], float)
    k = np.array([[-1, 0, 1]] * 3, float)
    y = np.array([[np.sum(x[i:i + 3, j:j + 3] * k) for j in range(3)] for i in range(3)])
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [5, 3, 3]})
    for a, M, t in [(ax[0], x, "input 5×5 (a vertical edge)"), (ax[1], k, "kernel 3×3 (9 weights)"), (ax[2], y, "output 3×3")]:
        a.imshow(M, cmap="RdBu_r" if a is not ax[0] else "Greys", vmin=-3 if a is ax[2] else -1, vmax=3 if a is ax[2] else 1)
        for (i, j), v in np.ndenumerate(M):
            a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=13, color=("w" if v > 0.5 else "k") if a is ax[0] else ("k" if abs(v) < 2 else "w"))
        a.set_title(t, fontsize=11); a.set_xticks([]); a.set_yticks([])
    ax[0].add_patch(Rectangle((-0.5, -0.5), 3, 3, fill=False, ec="#DD8452", lw=3))
    ax[2].add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="#DD8452", lw=3))
    fig.suptitle("Slide the kernel over the input; at each position: multiply element-wise and add.\n"
                 "Orange: top-left patch · kernel = (0·−1 + 0·0 + 1·1) × 3 rows = 3.  Big output = 'my pattern is here'.", fontsize=10)
    save(fig, "c1_convolution_sliding.png")


def fig_hand_kernels():
    img = Xt[0, 0].numpy()
    ks = {"vertical edges": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], "horizontal edges": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
          "blur": [[1 / 9] * 3] * 3, "sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]}
    fig, ax = plt.subplots(2, 5, figsize=(14, 6.6), gridspec_kw={"hspace": 0.35})
    ax[0, 0].imshow(img, cmap="gray"); ax[0, 0].set_title(f"input (a '{Yt[0].item()}')"); ax[1, 0].axis("off")
    for c, (n, k) in enumerate(ks.items(), 1):
        k = np.array(k, float); out = F.conv2d(torch.tensor(img)[None, None], torch.tensor(k, dtype=torch.float32)[None, None], padding=1)[0, 0]
        ax[1, c].imshow(k, cmap="RdBu_r", vmin=-abs(k).max(), vmax=abs(k).max()); ax[1, c].set_title(f"kernel: {n}", fontsize=9)
        for (i, j), v in np.ndenumerate(k):
            ax[1, c].text(j, i, f"{v:.2g}", ha="center", va="center", fontsize=9)
        ax[0, c].imshow(out, cmap="RdBu_r" if "edge" in n else "gray"); ax[0, c].set_title(f"feature map: {n}", fontsize=9)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Hand-designed kernels (classic image processing). A CNN LEARNS its kernels instead.", fontsize=11)
    save(fig, "c2_hand_designed_kernels.png")


# --------------------------------------------------------------------------------------------------------- experiments
if __name__ == "__main__":
    print("concept figures"); fig_sliding(); fig_hand_kernels()
    names, seeds, R = ["MLP", "CNN", "CNN-GAP"], [0, 1], {}
    EPOCHS = {"MLP": 3, "CNN": 3, "CNN-GAP": 8}       # GAP learns slowly: at 3 epochs it was only 91% (under-trained)
    shifts = list(range(0, 7))
    print("\nE1/E2: train each model (MLP, CNN 3 epochs; CNN-GAP 8), 2 seeds, then test on shifted digits")
    models = {}
    for n in names:
        rs = []
        for s in seeds:
            m = train(n, X, s, epochs=EPOCHS[n]); models.setdefault(n, m)
            rs.append([np.mean([acc(m, shift(Xt, sx * d, sy * d)) for sx, sy in [(1, 0), (-1, 0), (0, 1), (0, -1)]]) if d else acc(m, Xt)
                       for d in shifts])
        R[n] = np.array(rs).mean(0); p, mac, a = costs(models[n])
        print(f"   {n:8s} params {p:7,}  MACs {mac:9,}  largest activation {a:6,} values   clean {R[n][0]:.2f}%   "
              + "  ".join(f"shift {d}: {R[n][d]:5.1f}%" for d in shifts[1:]))
    cost = {n: costs(models[n]) for n in names}

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for n in names:
        ax.plot(shifts, R[n], "o-", color=C[n], lw=2, label=f"{n} ({cost[n][0]:,} params, clean {R[n][0]:.1f}%)")
    ax.set_xlabel("test digits shifted by d pixels (average of left/right/up/down); training saw NO shifted digits")
    ax.set_ylabel("test accuracy (%)"); ax.grid(alpha=.3); ax.legend(); ax.set_ylim(0, 100)
    ax.set_title("Shift the digit: the CNN's shared kernels still find the strokes; the MLP's pixel-wise weights don't", fontsize=10)
    save(fig, "e2_shift_robustness.png")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, i, t in zip(ax, range(3), ["parameters (memory: Flash)", "MACs per image (compute: time, energy)", "largest activation (working memory: RAM)"]):
        v = [cost[n][i] for n in names]; a.bar(names, v, color=[C[n] for n in names]); a.set_yscale("log"); a.set_title(t, fontsize=10)
        for j, x in enumerate(v):
            a.text(j, x * 1.15, f"{x:,}", ha="center", fontsize=9)
        a.grid(alpha=.3, axis="y"); a.set_ylim(top=max(v) * 4)
    fig.suptitle("CNNs: far fewer weights, but MORE computation and more RAM for activations: the edge-device trade-off", fontsize=11)
    save(fig, "e1_costs.png")

    print("\nE3: scramble the pixels with one fixed permutation (train and test), 3 epochs, seed 0")
    perm = torch.randperm(784, generator=torch.Generator().manual_seed(0))
    Xp, Xtp = X.reshape(-1, 784)[:, perm].reshape(-1, 1, 28, 28), Xt.reshape(-1, 784)[:, perm].reshape(-1, 1, 28, 28)
    P, N0 = {}, {}
    for n in ["MLP", "CNN"]:                     # same seed for both, so only the pixel order differs
        N0[n] = acc(models[n], Xt); P[n] = acc(train(n, Xp, 0), Xtp); print(f"   {n}: normal {N0[n]:.2f}%  →  scrambled {P[n]:.2f}%")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1, 2.2]})
    ax[0].imshow(Xt[0, 0], cmap="gray"); ax[0].set_title("normal"); ax[1].imshow(Xtp[0, 0], cmap="gray"); ax[1].set_title("same digit, pixels scrambled")
    for a in ax[:2]:
        a.axis("off")
    xx = np.arange(2)
    ax[2].bar(xx - 0.2, [N0["MLP"], P["MLP"]], 0.4, color=C["MLP"], label="MLP")
    ax[2].bar(xx + 0.2, [N0["CNN"], P["CNN"]], 0.4, color=C["CNN"], label="CNN")
    for i, (a, b) in enumerate([(N0["MLP"], N0["CNN"]), (P["MLP"], P["CNN"])]):
        ax[2].text(i - 0.2, a + 1, f"{a:.1f}", ha="center", fontsize=9); ax[2].text(i + 0.2, b + 1, f"{b:.1f}", ha="center", fontsize=9)
    ax[2].set_xticks(xx); ax[2].set_xticklabels(["normal pixels", "scrambled pixels"]); ax[2].set_ylim(0, 105); ax[2].legend(loc="lower left")
    ax[2].set_title("The MLP doesn't care about pixel order; the CNN depends on neighbours being neighbours", fontsize=10)
    ax[2].set_ylabel("test accuracy (%)"); ax[2].grid(alpha=.3, axis="y")
    save(fig, "e3_scrambled_pixels.png")

    print("\nE4: what the CNN learned")
    m = models["CNN"]; k = m[0].weight.detach()[:, 0]; img = Xt[0:1]
    with torch.no_grad():
        fmap = F.relu(m[0](img))[0]
    fig, ax = plt.subplots(2, 9, figsize=(15, 3.8))
    ax[0, 0].imshow(img[0, 0], cmap="gray"); ax[0, 0].set_title("input", fontsize=9); ax[1, 0].axis("off")
    for c in range(8):
        v = k[c].abs().max()
        ax[0, c + 1].imshow(k[c], cmap="RdBu_r", vmin=-v, vmax=v); ax[0, c + 1].set_title(f"kernel {c}", fontsize=9)
        ax[1, c + 1].imshow(fmap[c], cmap="magma"); ax[1, c + 1].set_title(f"feature map {c}", fontsize=9)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("The 8 learned first-layer kernels (red +, blue −) and what each detects in a digit (after ReLU)", fontsize=11)
    save(fig, "e4_learned_kernels.png")
