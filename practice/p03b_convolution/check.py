"""Checker for P03b: compares your convolution code with PyTorch. Run from the repo root:
    .venv/bin/python practice/p03b_convolution/check.py
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exercise as ex  # noqa: E402

rng = np.random.default_rng(0)
passed, total = 0, 0


def T(a):
    return torch.tensor(a, dtype=torch.float64)


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        fn(); passed += 1; print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def close(a, b, what):
    a = np.asarray(a); b = np.asarray(b)
    assert a.shape == b.shape, f"{what}: shape {a.shape}, expected {b.shape}"
    assert np.allclose(a, b, atol=1e-9), f"{what}: largest difference {np.abs(a - b).max():.3g}"


def t_size():
    for n, k, s, p in [(28, 3, 1, 1), (28, 3, 1, 0), (28, 5, 1, 0), (28, 3, 2, 1), (224, 7, 2, 3), (7, 3, 2, 0)]:
        exp = F.conv2d(torch.zeros(1, 1, n, n), torch.zeros(1, 1, k, k), stride=s, padding=p).shape[-1]
        assert ex.output_size(n, k, s, p) == exp, f"output_size({n}, {k}, {s}, {p}) = {ex.output_size(n, k, s, p)}, expected {exp}"


def t_single():
    x = np.arange(25, dtype=float).reshape(5, 5); k = np.array([[1, 0, -1]] * 3, float)
    close(ex.conv2d_single(x, k), np.full((3, 3), -6.0), "conv2d_single on the 5×5 ramp")
    x, k = rng.normal(size=(9, 7)), rng.normal(size=(3, 2))
    close(ex.conv2d_single(x, k), F.conv2d(T(x)[None, None], T(k)[None, None])[0, 0].numpy(), "conv2d_single, 9×7 with a 3×2 kernel")


def t_conv():
    for s, p in [(1, 0), (1, 1), (2, 1), (2, 0)]:
        x, w, b = rng.normal(size=(3, 9, 9)), rng.normal(size=(4, 3, 3, 3)), rng.normal(size=4)
        close(ex.conv2d(x, w, b, s, p), F.conv2d(T(x)[None], T(w), T(b), stride=s, padding=p)[0].numpy(), f"conv2d stride={s} pad={p}")


def t_pool():
    x = rng.normal(size=(2, 6, 8))
    close(ex.maxpool2d(x), F.max_pool2d(T(x)[None], 2)[0].numpy(), "maxpool2d 6×8")
    close(ex.maxpool2d(x, 3), F.max_pool2d(T(x)[None], 3)[0].numpy(), "maxpool2d p=3 (8 is not divisible by 3: drop the remainder)")


def t_cost():
    assert ex.conv_cost(28, 28, 3, 16, 32) == (4640, 3612672), f"conv_cost(28, 28, 3, 16, 32) = {ex.conv_cost(28, 28, 3, 16, 32)}"
    assert ex.conv_cost(14, 14, 3, 8, 16) == (1168, 225792), "conv_cost(14, 14, 3, 8, 16)"


def t_im2col():
    x, w, b = rng.normal(size=(3, 8, 8)), rng.normal(size=(5, 3, 3, 3)), rng.normal(size=5)
    cols = ex.im2col(x, 3)
    assert np.asarray(cols).shape == (27, 36), f"im2col shape {np.asarray(cols).shape}, expected (27, 36)"
    close(cols[:, 0], x[:, 0:3, 0:3].reshape(-1), "column 0 = the top-left patch")
    close(cols[:, 7], x[:, 1:4, 1:4].reshape(-1), "column 7 = the patch at row 1, col 1 (7 = 1·6 + 1)")
    for s in [1, 2]:
        close(ex.conv2d_im2col(x, w, b, s), F.conv2d(T(x)[None], T(w), T(b), stride=s)[0].numpy(), f"conv2d_im2col stride={s}")


def t_back():
    x, w, b = rng.normal(size=(3, 7, 6)), rng.normal(size=(2, 3, 3, 3)), rng.normal(size=2)
    xt, wt, bt = T(x).requires_grad_(), T(w).requires_grad_(), T(b).requires_grad_()
    y = F.conv2d(xt[None], wt, bt)[0]; dy = rng.normal(size=tuple(y.shape)); y.backward(T(dy))
    dx, dw, db = ex.conv2d_backward(x, w, dy)
    close(db, bt.grad.numpy(), "db"); close(dw, wt.grad.numpy(), "dw"); close(dx, xt.grad.numpy(), "dx")


def t_dw():
    assert abs(ex.depthwise_separable_ratio(64, 3) - (288 + 2048) / 18432) < 1e-12, "depthwise_separable_ratio(64, 3)"
    assert abs(ex.depthwise_separable_ratio(256, 3) - (1 / 256 + 1 / 9)) < 1e-12, "depthwise_separable_ratio(256, 3)"


print("P03b - convolution from scratch")
test("output_size", t_size, "(n + 2*pad - k) // stride + 1")
test("conv2d_single", t_single, "two loops over output positions; np.sum(patch * k)")
test("conv2d (channels, stride, padding)", t_conv, "pad x, then out[o, i, j] = sum(x[:, i*s:i*s+k, j*s:j*s+k] * w[o]) + b[o]")
test("maxpool2d", t_pool, "crop to a multiple of p, then take the max of each block")
test("conv_cost", t_cost, "params = k*k*c_in*c_out + c_out;  MACs = h_out*w_out*k*k*c_in*c_out")
test("im2col + conv as a matrix multiply", t_im2col, "cols[:, i*W_out + j] = x[:, rows, cols].reshape(-1); then w.reshape(C_out, -1) @ cols + b[:, None]")
test("conv2d_backward (dx, dw, db)", t_back, "rotate 180° with w[o, c][::-1, ::-1]; pad dy with np.pad(dy[o], k-1)")
test("depthwise_separable_ratio", t_dw, "(c_in*k*k + c_in*c_out) / (c_in*c_out*k*k): c_in cancels → 1/c_out + 1/k²")
print(f"\n{passed}/{total} passed" + ("  -> P03b complete!" if passed == total else ""))
