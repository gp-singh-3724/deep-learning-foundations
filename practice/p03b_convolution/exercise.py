"""P03b - Convolution from scratch (CNN basics, chapter 01b).

Write each function YOURSELF with NumPy and plain loops. Not allowed: torch, scipy, np.convolve,
np.lib.stride_tricks. Speed doesn't matter; correctness does.
Run from the repo root:
    .venv/bin/python practice/p03b_convolution/check.py

Shapes follow PyTorch: an image is (C, H, W); conv weights are (C_out, C_in, k, k).
Rules: don't read 01b-cnn-basics/code/checks.py until the checker passes.
"""
import numpy as np


def output_size(n, k, stride=1, pad=0):
    """Output width of a convolution on an n-wide input.  output_size(28, 3, 1, 1) == 28.  (README §3)"""
    # TODO
    raise NotImplementedError


def conv2d_single(x, k):
    """x (H, W), k (kh, kw): stride 1, no padding, NOT flipped (cross-correlation).
    out[i, j] = sum over the patch x[i:i+kh, j:j+kw] times k.  (README §2)"""
    # TODO
    raise NotImplementedError


def conv2d(x, w, b, stride=1, pad=0):
    """x (C_in, H, W), w (C_out, C_in, k, k), b (C_out,) → (C_out, H_out, W_out).
    Pad with zeros first (np.pad is allowed). Each output sums over ALL input channels.  (README §3)"""
    # TODO
    raise NotImplementedError


def maxpool2d(x, p=2):
    """x (C, H, W) → (C, H//p, W//p): the max of each non-overlapping p×p block.  (README §4)"""
    # TODO
    raise NotImplementedError


def conv_cost(h_out, w_out, k, c_in, c_out):
    """Return (parameters including biases, MACs) of one conv layer.  (README §3)"""
    # TODO
    raise NotImplementedError


def im2col(x, k, stride=1):
    """x (C, H, W) → cols of shape (C*k*k, H_out*W_out): column number i*W_out + j is the patch at (i, j),
    flattened in (channel, row, col) order, i.e. x[:, ...].reshape(-1).  (README §7)"""
    # TODO
    raise NotImplementedError


def conv2d_im2col(x, w, b, stride=1):
    """The same convolution as ONE matrix multiply: w reshaped to (C_out, C_in*k*k) @ im2col(x).  (README §7)"""
    # TODO
    raise NotImplementedError


def conv2d_backward(x, w, dy):
    """Stride 1, no padding. Given the upstream gradient dy = ∂L/∂Y, shape (C_out, H_out, W_out), return
    (dx, dw, db) with the shapes of x, w and b.  (README §6)
      db[o]       = sum of dy[o]
      dw[o, c]    = conv2d_single(x[c], dy[o])
      dx[c]       = sum over o of conv2d_single(dy[o] zero-padded by k-1 on every side, w[o, c] rotated 180°)
    Use your conv2d_single."""
    # TODO
    raise NotImplementedError


def depthwise_separable_ratio(c_out, k):
    """(params of depthwise k×k + pointwise 1×1) / (params of a standard k×k conv), biases ignored.  (README §8)"""
    # TODO
    raise NotImplementedError
