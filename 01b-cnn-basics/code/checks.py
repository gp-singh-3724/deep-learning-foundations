"""Checks every claim in the CNN basics chapter (01b), comparing my from-scratch NumPy code with PyTorch.
Run from the repo root:   .venv/bin/python 01b-cnn-basics/code/checks.py
"""
import numpy as np
import torch
import torch.nn.functional as F

ok_all = True
rng = np.random.default_rng(0)


def ok(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(f"  {'✓' if cond else '✗'} {msg}")


# ------------------------------------------------------------------------------------------- from-scratch reference code
def conv2d_single(x, k):
    """One channel, stride 1, no padding: slide k over x, dot product at each position (cross-correlation)."""
    H, W = x.shape; kh, kw = k.shape
    out = np.zeros((H - kh + 1, W - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(x[i:i + kh, j:j + kw] * k)
    return out


def conv2d(x, w, b, stride=1, pad=0):
    """x (C_in, H, W), w (C_out, C_in, k, k), b (C_out,) → (C_out, H_out, W_out)."""
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad))); C, H, W = x.shape; Co, _, k, _ = w.shape
    Ho, Wo = (H - k) // stride + 1, (W - k) // stride + 1
    out = np.zeros((Co, Ho, Wo))
    for o in range(Co):
        for i in range(Ho):
            for j in range(Wo):
                out[o, i, j] = np.sum(x[:, i * stride:i * stride + k, j * stride:j * stride + k] * w[o]) + b[o]
    return out


def im2col(x, k, stride=1):
    """Every k×k×C patch becomes one column → conv = one matrix multiply (how real libraries and CMSIS-NN do it)."""
    C, H, W = x.shape; Ho, Wo = (H - k) // stride + 1, (W - k) // stride + 1
    cols = np.zeros((C * k * k, Ho * Wo))
    for i in range(Ho):
        for j in range(Wo):
            cols[:, i * Wo + j] = x[:, i * stride:i * stride + k, j * stride:j * stride + k].reshape(-1)
    return cols, Ho, Wo


def maxpool(x, p=2):
    C, H, W = x.shape
    return x[:, :H // p * p, :W // p * p].reshape(C, H // p, p, W // p, p).max(axis=(2, 4))


def out_size(n, k, s=1, p=0):
    return (n + 2 * p - k) // s + 1


def T(a):
    return torch.tensor(a, dtype=torch.float64)


# ------------------------------------------------------------------------------------------- checks
def s2_conv():
    print("§2 The convolution operation")
    x = np.arange(25, dtype=float).reshape(5, 5); k = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], float)
    y = conv2d_single(x, k)
    ok(y.shape == (3, 3), "5×5 input, 3×3 kernel, no padding → 3×3 output (5 − 3 + 1)")
    ok(np.allclose(y, -6), f"vertical-edge kernel on a left-to-right ramp gives the same value everywhere: {y[0, 0]:.0f}")
    ok(np.isclose(y[0, 0], np.sum(x[:3, :3] * k)), "each output = dot product of the kernel with one 3×3 patch")
    ok(np.allclose(y, F.conv2d(T(x)[None, None], T(k)[None, None])[0, 0].numpy()),
       "PyTorch's conv2d computes exactly this (it is cross-correlation: the kernel is NOT flipped)")
    step = np.zeros((6, 6)); step[:, 3:] = 1
    e = conv2d_single(step, k)
    ok(np.allclose(e[:, 0], 0) and np.allclose(e[:, 1], -3) and np.allclose(e[:, 2], -3) and np.allclose(e[:, 3], 0),
       "on an image with a vertical edge, the kernel responds ONLY where the edge is (−3), 0 on flat regions")


def s3_channels():
    print("§3 Channels, padding, stride: shapes, parameters, MACs")
    for n, k, s, p, exp in [(28, 3, 1, 1, 28), (28, 3, 1, 0, 26), (28, 5, 1, 0, 24), (28, 3, 2, 1, 14), (224, 7, 2, 3, 112)]:
        got = F.conv2d(torch.zeros(1, 1, n, n), torch.zeros(1, 1, k, k), stride=s, padding=p).shape[-1]
        ok(out_size(n, k, s, p) == exp == got, f"out = ⌊(n + 2p − k)/s⌋ + 1: n={n} k={k} s={s} p={p} → {exp}")
    x = rng.normal(size=(3, 8, 8)); w = rng.normal(size=(4, 3, 3, 3)); b = rng.normal(size=4)
    ref = F.conv2d(T(x)[None], T(w), T(b), stride=2, padding=1)[0].numpy()
    ok(np.allclose(conv2d(x, w, b, 2, 1), ref), "multi-channel conv (3 in → 4 out, stride 2, pad 1) matches PyTorch")
    ok(np.isclose(conv2d(x, w, b)[1, 2, 3], np.sum(x[:, 2:5, 3:6] * w[1]) + b[1]),
       "one output value sums over ALL input channels: Σ_c Σ_i Σ_j x[c, ·, ·]·w[o, c, ·, ·] + b[o]")
    conv = torch.nn.Conv2d(16, 32, 3)
    ok(sum(p.numel() for p in conv.parameters()) == 3 * 3 * 16 * 32 + 32 == 4640, "params = k·k·C_in·C_out + C_out = 3·3·16·32 + 32 = 4,640")
    ok(28 * 28 * 3 * 3 * 16 * 32 == 3_612_672, "MACs = H_out·W_out·k·k·C_in·C_out = 28·28·3·3·16·32 = 3.61 M (same weights reused at 784 positions)")
    n_fc = (16 * 28 * 28) * (32 * 28 * 28)
    ok(n_fc == 314_703_872, f"a fully-connected layer between the same two 28×28 feature maps: {n_fc / 1e6:.1f} M weights "
       f"({n_fc / 4640:,.0f}× more; 1.26 GB in float32)")


def s4_pool_rf():
    print("§4 Pooling and the receptive field")
    x = rng.normal(size=(2, 6, 6))
    ok(np.allclose(maxpool(x), F.max_pool2d(T(x)[None], 2)[0].numpy()), "2×2 max pooling matches PyTorch: 6×6 → 3×3, no parameters")
    rf = 1; jump = 1
    for k, s in [(3, 1), (2, 2), (3, 1), (2, 2)]:          # conv3, pool2, conv3, pool2 (the SmallCNN of the experiments)
        rf += (k - 1) * jump; jump *= s
    ok(rf == 10, f"receptive field after conv3 → pool2 → conv3 → pool2 = {rf} pixels: each deeper neuron sees a bigger patch")
    # measure it: which input pixels change one output of the second conv? (avg-pool: max-pool only passes the winner's gradient)
    torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 3), torch.nn.AvgPool2d(2), torch.nn.Conv2d(1, 1, 3))
    xi = torch.randn(1, 1, 20, 20, requires_grad=True); net(xi)[0, 0, 2, 2].backward()
    nz = (xi.grad[0, 0].abs() > 0).nonzero()
    span = (nz[:, 0].max() - nz[:, 0].min() + 1).item()
    ok(span == 8, f"measured by gradients: one output of conv3→pool2→conv3 depends on an {span}×{span} input region (theory: 3, +1, +2·2 = 8)")


def s5_equivariance():
    print("§5 Weight sharing → translation equivariance")
    x = np.zeros((1, 12, 12)); x[0, 3:6, 3:6] = rng.normal(size=(3, 3)); w = rng.normal(size=(2, 1, 3, 3)); b = np.zeros(2)
    xs = np.roll(x, (2, 3), axis=(1, 2))
    ok(np.allclose(np.roll(conv2d(x, w, b, pad=1), (2, 3), axis=(1, 2)), conv2d(xs, w, b, pad=1)),
       "conv(shift(x)) = shift(conv(x)): move the input 2 down, 3 right → the feature map moves the same way")
    p1, p2 = maxpool(conv2d(x, w, b, pad=1)), maxpool(conv2d(np.roll(x, 1, axis=2), w, b, pad=1))
    ok(not np.allclose(p1, p2), "pooling gives only PARTIAL invariance: a 1-pixel shift still changes the pooled map")
    ok(np.isclose(p1.max(), p2.max()), "…but the strongest response anywhere (global max) is unchanged")


def s6_backward():
    print("§6 Backpropagation through a convolution")
    x = rng.normal(size=(3, 7, 7)); w = rng.normal(size=(2, 3, 3, 3)); b = rng.normal(size=2)
    xt, wt, bt = T(x).requires_grad_(), T(w).requires_grad_(), T(b).requires_grad_()
    y = F.conv2d(xt[None], wt, bt)[0]; g = rng.normal(size=y.shape); y.backward(T(g))
    dW = np.stack([np.stack([conv2d_single(x[c], g[o]) for c in range(3)]) for o in range(2)])
    ok(np.allclose(dW, wt.grad.numpy()), "∂L/∂W[o,c] = x[c] ⋆ ∂L/∂Y[o]  (a convolution of the INPUT with the upstream gradient)")
    ok(np.allclose(g.sum(axis=(1, 2)), bt.grad.numpy()), "∂L/∂b[o] = sum of ∂L/∂Y[o] over all positions (the bias was used at every position)")
    gp = np.pad(g, ((0, 0), (2, 2), (2, 2)))
    dX = np.stack([sum(conv2d_single(gp[o], w[o, c, ::-1, ::-1]) for o in range(2)) for c in range(3)])
    ok(np.allclose(dX, xt.grad.numpy()), "∂L/∂X[c] = Σ_o (zero-padded ∂L/∂Y[o]) ⋆ (kernel w[o,c] rotated 180°): a 'full' convolution")


def s7_im2col():
    print("§7 Convolution as one matrix multiply (im2col)")
    x = rng.normal(size=(3, 9, 9)); w = rng.normal(size=(5, 3, 3, 3)); b = rng.normal(size=5)
    cols, Ho, Wo = im2col(x, 3)
    y = (w.reshape(5, -1) @ cols + b[:, None]).reshape(5, Ho, Wo)
    ok(cols.shape == (27, 49), "im2col: each of the 7×7 = 49 positions becomes a column of 3·3·3 = 27 numbers")
    ok(np.allclose(y, conv2d(x, w, b)), "W (5×27) @ cols (27×49) = the convolution: the fast path (BLAS / GPU / CMSIS-NN)")
    ok(cols.size / x.size == 27 * 49 / 243, f"the cost: im2col copies each pixel up to 9 times ({cols.size / x.size:.1f}× the input memory here)")


def s8_depthwise():
    print("§8 Depthwise-separable convolution (MobileNet)")
    Ci, Co, k = 32, 64, 3
    std = torch.nn.Conv2d(Ci, Co, k, bias=False); dw = torch.nn.Conv2d(Ci, Ci, k, groups=Ci, bias=False); pw = torch.nn.Conv2d(Ci, Co, 1, bias=False)
    ps, pd = std.weight.numel(), dw.weight.numel() + pw.weight.numel()
    ok(ps == 18432 and pd == 288 + 2048, f"params: standard {ps:,} vs depthwise + pointwise {pd:,}")
    ok(np.isclose(pd / ps, 1 / Co + 1 / k ** 2), f"ratio = 1/C_out + 1/k² = {pd / ps:.3f} → {ps / pd:.1f}× fewer params and MACs")


if __name__ == "__main__":
    for f in [s2_conv, s3_channels, s4_pool_rf, s5_equivariance, s6_backward, s7_im2col, s8_depthwise]:
        f()
    print("\nAll claims checked. ✓" if ok_all else "\nSome checks FAILED ✗")
