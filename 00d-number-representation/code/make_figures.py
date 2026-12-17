"""Figures for the number-representation recap (00d), including a pilot of the bit-flip question on MNIST.
Run from the repo root:  .venv/bin/python 00d-number-representation/code/make_figures.py      (~1 min)
"""
import os
import struct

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
C1, C2, C3, C4 = "#4C72B0", "#DD8452", "#55A868", "#C44E52"


def f32_bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


def bits_f32(b):
    return struct.unpack(">f", struct.pack(">I", b))[0]


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=130); plt.close(fig); print("saved", name)


# ---- n1: unsigned vs two's complement ------------------------------------------------------------------------------
def n1_twos():
    pat = np.arange(256); s = pat.astype(np.uint8).view(np.int8)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(pat, pat, color=C1, lw=2, label="uint8: pattern read as 0..255")
    ax.plot(pat, s, color=C4, lw=2, label="int8 (two's complement): same pattern read as −128..127")
    for p, txt, xy in [(127, "01111111 = 127", (60, 150)), (128, "10000000 = −128", (150, -110)), (255, "11111111 = −1 (uint8: 255)", (150, 40))]:
        ax.annotate(txt, (p, int(np.array([p], np.uint8).view(np.int8)[0])), xytext=xy, fontsize=9,
                    arrowprops=dict(arrowstyle="->", color="gray"))
    ax.axhline(0, color="k", lw=0.6); ax.axvline(128, color="gray", ls=":")
    ax.set_xlabel("the 8-bit pattern, counted as 0 … 255"); ax.set_ylabel("value it stands for")
    ax.set_title("Same 8 bits, two meanings: the top bit is worth +128 (uint8) or −128 (int8)", fontsize=11)
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=.3)
    save(fig, "n1_unsigned_vs_twos_complement.png")


# ---- n2: float32 layout ----------------------------------------------------------------------------------------------
def n2_float():
    fig, axes = plt.subplots(2, 1, figsize=(12, 3.8))
    for ax, x in zip(axes, [0.15625, 0.05]):
        b = format(f32_bits(x), "032b")
        for i, ch in enumerate(b):
            col = "#F2B8B8" if i == 0 else ("#BBD4F0" if i < 9 else "#C9E8C9")
            ax.add_patch(Rectangle((i, 0), 1, 1, facecolor=col, edgecolor="k", lw=0.6))
            ax.text(i + 0.5, 0.5, ch, ha="center", va="center", fontsize=10, family="monospace")
        e = int(b[1:9], 2); m = 1 + int(b[9:], 2) / 2 ** 23
        ax.text(0.5, 1.65, "sign", ha="center", fontsize=8); ax.text(5, 1.2, f"exponent = {e} → 2^({e}−127) = 2^{e - 127}", ha="center", fontsize=8)
        ax.text(20.5, 1.2, f"mantissa → 1.{b[9:]}₂ = {m:.10f}", ha="center", fontsize=8)
        ax.text(33, 0.5, f"= +{m:.6f} × 2^{e - 127} = {np.float32(x):.10g}", va="center", fontsize=10)
        ax.set_xlim(-0.5, 46); ax.set_ylim(-0.2, 1.95); ax.axis("off")
    fig.suptitle("float32 = 1 sign bit · 8 exponent bits · 23 mantissa bits.   value = (−1)^sign × 1.mantissa × 2^(exponent − 127)\n"
                 "0.05 is NOT exact: its binary fraction never ends, so it is rounded (stored value printed on the right)", fontsize=10)
    save(fig, "n2_float32_layout.png")


# ---- n3: precision vs magnitude --------------------------------------------------------------------------------------
def n3_precision():
    x = np.logspace(-4, 4, 400)
    ulp = lambda x, mbits: 2.0 ** (np.floor(np.log2(x)) - mbits)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for mb, name, c in [(23, "float32 (23 mantissa bits)", C1), (10, "float16 (10)", C3), (7, "bfloat16 (7)", C2)]:
        ax.loglog(x, ulp(x, mb), color=c, lw=2, label=name)
    s = 0.02; xi = x[x <= 127 * s]
    ax.loglog(xi, np.full_like(xi, s), color=C4, lw=3, label="int8 with scale 0.02 (range ±2.54)")
    ax.axvline(65504, color=C3, ls=":", lw=1); ax.text(65504 * 0.6, 1e-6, "float16 max\n65,504", fontsize=8, ha="right")
    ax.set_xlabel("size of the number |x|"); ax.set_ylabel("gap to the next representable number")
    ax.set_title("Floats: the gap GROWS with the number (relative precision). int8: one fixed gap, fixed range", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=.3, which="both")
    save(fig, "n3_precision_vs_magnitude.png")


# ---- n4: a single bit flip in one weight -----------------------------------------------------------------------------
def n4_single_flip():
    w = np.float32(0.05); b = f32_bits(float(w))
    fv = np.array([bits_f32(b ^ (1 << i)) for i in range(32)])
    s = 0.02; q = np.array([round(0.05 / s)], np.int8).view(np.uint8)[0]
    iv = np.array([int(np.array([q ^ (1 << i)], np.uint8).view(np.int8)[0]) * s for i in range(8)])
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [2.3, 1]})
    err = np.abs(fv - float(w)); cols = [C3] * 23 + [C1] * 8 + [C4]
    ax[0].bar(range(32), np.maximum(err, 1e-12), color=cols)
    ax[0].set_yscale("log"); ax[0].set_xlabel("bit flipped (0 = lowest mantissa bit … 22 | 23–30 exponent | 31 sign)")
    ax[0].set_ylabel("|change in the weight|"); ax[0].grid(alpha=.3, axis="y")
    ax[0].set_title(f"float32 weight 0.05: flip bit 30 → {fv[30]:.1e}", fontsize=11)
    ax[1].bar(range(8), np.abs(iv - 2 * s), color=[C3] * 7 + [C4])
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-12, 1e38); ax[1].set_xlabel("bit flipped (7 = sign/top bit)")
    ax[1].set_title("int8 weight (stored as 2 × 0.02):\nworst flip changes it by 2.56", fontsize=11); ax[1].grid(alpha=.3, axis="y")
    save(fig, "n4_single_bit_flip.png")


# ---- n5: pilot experiment on MNIST ------------------------------------------------------------------------------------
def n5_mnist_pilot():
    torch.manual_seed(0)
    tr, te = datasets.MNIST(DATA, train=True, download=True), datasets.MNIST(DATA, train=False, download=True)
    X = tr.data.reshape(-1, 784).float() / 255; Y = tr.targets; Xt = te.data.reshape(-1, 784).float() / 255; yt = te.targets
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(3):
        perm = torch.randperm(60000)
        for k in range(0, 60000, 128):
            i = perm[k:k + 128]; loss = F.cross_entropy(model(X[i]), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
    W = [model[0].weight.detach().numpy().copy(), model[2].weight.detach().numpy().copy()]
    B = [model[0].bias.detach().numpy(), model[2].bias.detach().numpy()]

    def accuracy(Ws):
        with np.errstate(all="ignore"):
            h = np.maximum(Xt.numpy() @ Ws[0].T + B[0], 0); out = h @ Ws[1].T + B[1]
        out = np.nan_to_num(out, nan=-np.inf)
        return 100 * np.mean(out.argmax(1) == yt.numpy())

    scales = [np.abs(w).max(axis=1, keepdims=True) / 127 for w in W]               # per output neuron
    Q = [np.clip(np.round(w / s), -127, 127).astype(np.int8) for w, s in zip(W, scales)]
    base_f, base_q = accuracy(W), accuracy([q.astype(np.float32) * s for q, s in zip(Q, scales)])
    n_w = sum(w.size for w in W)
    rng = np.random.default_rng(0); ks = [1, 3, 10, 30, 100, 300, 1000]; R = {"float32": [], "int8": []}
    for k in ks:
        rf, rq = [], []
        for _ in range(30):
            Wf = [w.copy() for w in W]; Qi = [q.copy() for q in Q]
            for _ in range(k):                          # each flip: a random weight, a random bit
                j = rng.integers(n_w); L = 0 if j < W[0].size else 1; jj = j if L == 0 else j - W[0].size
                fv = Wf[L].reshape(-1).view(np.uint32); fv[jj] ^= np.uint32(1 << int(rng.integers(32)))
                qv = Qi[L].reshape(-1).view(np.uint8); qv[jj] ^= np.uint8(1 << int(rng.integers(8)))
            rf.append(accuracy(Wf)); rq.append(accuracy([q.astype(np.float32) * s for q, s in zip(Qi, scales)]))
        R["float32"].append(rf); R["int8"].append(rq)
        print(f"   {k:5d} flips: float32 median {np.median(rf):6.2f}% worst {np.min(rf):6.2f}%   |   "
              f"int8 median {np.median(rq):6.2f}% worst {np.min(rq):6.2f}%")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, c, base in [("float32", C1, base_f), ("int8", C4, base_q)]:
        a = np.array(R[name]); med = np.median(a, 1); lo = a.min(1)
        ax.plot(ks, med, "o-", color=c, lw=2, label=f"{name} weights: median of 30 trials (clean {base:.2f}%)")
        ax.fill_between(ks, lo, med, color=c, alpha=.15, label=f"{name}: down to the worst trial")
    ax.set_xscale("log"); ax.set_xlabel(f"random bit flips in the weights (out of {n_w:,} weights)")
    ax.set_ylabel("MNIST test accuracy (%)"); ax.set_ylim(0, 100); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Pilot: the same trained network, weights stored as float32 vs int8, random bits flipped", fontsize=11)
    save(fig, "n5_mnist_bitflip_pilot.png")
    return base_f, base_q


if __name__ == "__main__":
    n1_twos(); n2_float(); n3_precision(); n4_single_flip()
    print("MNIST pilot (784-128-10, 3 epochs):"); print("   clean accuracy float32 / int8: %.2f%% / %.2f%%" % n5_mnist_pilot())
