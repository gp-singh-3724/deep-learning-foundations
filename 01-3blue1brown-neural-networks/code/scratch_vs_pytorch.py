"""The SAME neural network written twice: (A) entirely from scratch, (B) with PyTorch. Compare them side by side.

    Network (3Blue1Brown):  784 → 16 → 16 → 10, sigmoid everywhere, cost = squared error, mini-batch SGD

    A. FROM SCRATCH (NumPy only)              B. WITH LIBRARIES (PyTorch)
    A1 read MNIST's raw bytes yourself         B1 torchvision.datasets.MNIST
    A2 create W and b yourself                 B2 nn.Linear (creates W and b inside)
    A3 forward:  z = W @ a + b, a = σ(z)       B3 nn.Sequential(nn.Linear, nn.Sigmoid, ...)
    A4 cost:     mean of Σ (a − y)²            B4 ((a − y) ** 2).sum(1).mean()   (or nn.MSELoss)
    A5 backward: the 4 backprop equations       B5 loss.backward()   ← autograd does all of A5
    A6 update:   W −= lr · dW                  B6 torch.optim.SGD(...).step()

Both start from IDENTICAL weights. Part 1 proves they compute the same gradients; part 2 trains both on the same
mini-batches, so their accuracy should match almost exactly; the difference is in how much YOU had to write.

Run from the repo root:
    .venv/bin/python 01-3blue1brown-neural-networks/code/scratch_vs_pytorch.py
    .venv/bin/python 01-3blue1brown-neural-networks/code/scratch_vs_pytorch.py --epochs 5 --lr 1.0 --hidden 32,32

TRY IT YOURSELF (change something in BOTH versions and notice how much work each needs):
    1. --hidden 64 or --hidden 32,32,32 : more or deeper layers. (Both adapt automatically.)
    2. --lr 0.1 and --lr 30 : too slow / unstable. Same effect in both, because it is the same maths.
    3. Switch sigmoid → ReLU.  B: replace nn.Sigmoid() by nn.ReLU() (one word).
                               A: change act() AND act_prime(): you must derive the new derivative yourself.
    4. Switch the cost to cross-entropy with softmax.  B: one line (F.cross_entropy on raw scores).
                               A: new cost AND a new output-layer delta (= a − y; see 00b-calculus-recap §5).
    5. Break A on purpose (e.g. forget "/ n" in backward) and watch part 1 catch the bug.
"""
import argparse
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(HERE), "data")
RAW = os.path.join(DATA, "MNIST", "raw")


# =====================================================================================================================
# A. FROM SCRATCH: only NumPy (arrays and maths). Every step is written out.
# =====================================================================================================================

# ---- A1. Data: read MNIST's raw file format (IDX) byte by byte ------------------------------------------------------
def read_idx(path):
    """IDX format: 4-byte magic number (its last byte = number of dimensions), then each dimension's size as a
    4-byte big-endian integer, then the raw bytes (one unsigned byte per pixel or label)."""
    with open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_scratch():
    X = read_idx(os.path.join(RAW, "train-images-idx3-ubyte")).reshape(-1, 784) / 255.0    # (60000, 784), 0..1
    y = read_idx(os.path.join(RAW, "train-labels-idx1-ubyte")).astype(int)                  # (60000,)
    Xt = read_idx(os.path.join(RAW, "t10k-images-idx3-ubyte")).reshape(-1, 784) / 255.0
    yt = read_idx(os.path.join(RAW, "t10k-labels-idx1-ubyte")).astype(int)
    Y = np.zeros((len(y), 10)); Y[np.arange(len(y)), y] = 1.0                                # one-hot by hand
    return X, Y, Xt, yt


# ---- activation and its derivative ----------------------------------------------------------------------------------
def act(z):
    return 1.0 / (1.0 + np.exp(-z))                      # sigmoid


def act_prime(z):
    s = act(z)
    return s * (1 - s)                                   # sigmoid'(z) = σ(z)(1 − σ(z))  (you derive this yourself)


class ScratchNet:
    # ---- A2. Parameters ---------------------------------------------------------------------------------------------
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, 1, (n, m)) / np.sqrt(m) for m, n in zip(sizes[:-1], sizes[1:])]   # Xavier
        self.b = [np.zeros((n, 1)) for n in sizes[1:]]

    # ---- A3. Forward pass -------------------------------------------------------------------------------------------
    def forward(self, X):
        """X: (784, batch), one image per column. Keeps every z and a: backprop needs them."""
        a, zs, acts = X, [], [X]
        for W, b in zip(self.W, self.b):
            z = W @ a + b
            a = act(z)
            zs.append(z); acts.append(a)
        return zs, acts

    # ---- A4. Cost ---------------------------------------------------------------------------------------------------
    def cost(self, X, Y):
        a = self.forward(X)[1][-1]
        return np.mean(np.sum((a - Y) ** 2, axis=0))     # average over images of Σ_j (a_j − y_j)²

    # ---- A5. Backward pass: the four backprop equations ------------------------------------------------------------
    def backward(self, X, Y):
        zs, acts = self.forward(X)
        n = X.shape[1]
        dW, db = [None] * len(self.W), [None] * len(self.b)
        delta = 2 * (acts[-1] - Y) * act_prime(zs[-1])                  # output layer: δ = ∂C/∂z
        for L in range(len(self.W) - 1, -1, -1):
            dW[L] = delta @ acts[L].T / n                                 # ∂C/∂W = δ · (previous a)ᵀ
            db[L] = delta.mean(axis=1, keepdims=True)                     # ∂C/∂b = δ
            if L > 0:
                delta = (self.W[L].T @ delta) * act_prime(zs[L - 1])     # pass δ back one layer
        return dW, db

    # ---- A6. Update -------------------------------------------------------------------------------------------------
    def step(self, dW, db, lr):
        for L in range(len(self.W)):
            self.W[L] -= lr * dW[L]
            self.b[L] -= lr * db[L]

    def predict(self, X):
        return self.forward(X)[1][-1].argmax(axis=0)


# =====================================================================================================================
# B. WITH LIBRARIES: PyTorch builds, differentiates and updates the network for you.
# =====================================================================================================================
import torch                                    # noqa: E402  (imported here so part A clearly uses only NumPy)
import torch.nn as nn                           # noqa: E402
from torchvision import datasets                # noqa: E402

torch.set_default_dtype(torch.float64)          # same precision as NumPy, so the two can be compared exactly


# ---- B1. Data ------------------------------------------------------------------------------------------------------
def load_torch():
    tr = datasets.MNIST(DATA, train=True, download=True)
    te = datasets.MNIST(DATA, train=False, download=True)
    X = tr.data.reshape(-1, 784).double() / 255.0
    Y = nn.functional.one_hot(tr.targets, 10).double()
    return X, Y, te.data.reshape(-1, 784).double() / 255.0, te.targets


# ---- B2 + B3. Parameters and forward pass in one object --------------------------------------------------------------
def make_torch_net(sizes):
    layers = []
    for m, n in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(m, n), nn.Sigmoid()]      # nn.Linear holds W (n×m) and b (n), computes W a + b
    return nn.Sequential(*layers)


# ---- B4. Cost ------------------------------------------------------------------------------------------------------
def torch_cost(model, X, Y):
    """X: (batch, 784), one image per ROW (PyTorch's convention: batch first)."""
    return ((model(X) - Y) ** 2).sum(dim=1).mean()


# B5 = loss.backward()      B6 = torch.optim.SGD(model.parameters(), lr).step()     (see train_both below)


# =====================================================================================================================
# Comparing them
# =====================================================================================================================
def copy_scratch_into_torch(net, model):
    """Give both networks IDENTICAL starting weights."""
    linears = [m for m in model if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for lin, W, b in zip(linears, net.W, net.b):
            lin.weight.copy_(torch.from_numpy(W)); lin.bias.copy_(torch.from_numpy(b.ravel()))


def part1_same_gradients(net, model, X, Y):
    print("PART 1 · Same starting weights, same 64 images: do both compute the same gradients?")
    xb, yb = X[:64], Y[:64]
    dW, db = net.backward(xb.T, yb.T)                                   # A5: your backprop
    model.zero_grad()
    loss = torch_cost(model, torch.from_numpy(xb), torch.from_numpy(yb))
    loss.backward()                                                     # B5: autograd
    linears = [m for m in model if isinstance(m, nn.Linear)]
    print(f"   cost:  scratch {net.cost(xb.T, yb.T):.10f}   PyTorch {loss.item():.10f}")
    for L, lin in enumerate(linears):
        ew = np.abs(dW[L] - lin.weight.grad.numpy()).max(); eb = np.abs(db[L].ravel() - lin.bias.grad.numpy()).max()
        print(f"   layer {L + 1}: largest difference in ∂C/∂W {ew:.1e}, in ∂C/∂b {eb:.1e}")
    print("   → identical up to rounding: your backprop IS what loss.backward() computes.\n")


def train_both(net, model, X, Y, Xt, yt, epochs, batch, lr):
    print(f"PART 2 · Train both: {epochs} epochs, mini-batches of {batch}, learning rate {lr}, the SAME batch order")
    opt = torch.optim.SGD(model.parameters(), lr=lr)                    # B6
    Xg, Yg, Xtg = torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(Xt)
    rng = np.random.default_rng(42); t_a = t_b = 0.0
    print(f"   {'epoch':>5s} | {'scratch: cost':>14s} {'accuracy':>9s} | {'PyTorch: cost':>14s} {'accuracy':>9s}")
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(X))
        t0 = time.perf_counter()
        for k in range(0, len(order), batch):                           # A: forward, backward, update by hand
            idx = order[k:k + batch]
            dW, db = net.backward(X[idx].T, Y[idx].T)
            net.step(dW, db, lr)
        t_a += time.perf_counter() - t0
        t0 = time.perf_counter()
        for k in range(0, len(order), batch):                           # B: the library does each step
            idx = torch.from_numpy(order[k:k + batch])
            loss = torch_cost(model, Xg[idx], Yg[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        t_b += time.perf_counter() - t0
        with torch.no_grad():
            cb = torch_cost(model, Xg[:10000], Yg[:10000]).item(); ab = 100 * (model(Xtg).argmax(1) == yt).double().mean().item()
        ca = net.cost(X[:10000].T, Y[:10000].T); aa = 100 * np.mean(net.predict(Xt.T) == yt.numpy())
        print(f"   {ep:5d} | {ca:14.4f} {aa:8.2f}% | {cb:14.4f} {ab:8.2f}%")
    print(f"\n   training time:  scratch {t_a:.1f} s   PyTorch {t_b:.1f} s   (both on the CPU, float64)")
    print("   Epoch 1 matches exactly; afterwards the two drift apart a little: rounding differences of ~1e-17 (part 1)\n"
          "   grow over thousands of updates. Same maths, same quality of result.\n"
          "   Speed: for a network this tiny, PyTorch's per-call overhead can make it SLOWER than plain NumPy. Its real\n"
          "   advantages: far less code, gradients for free for ANY network you invent, and the same code on a GPU\n"
          "   (.to('mps') or .to('cuda')), where big networks run many times faster.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3.0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--hidden", default="16,16", help="hidden layer sizes, e.g. 16,16 or 64 or 32,32,32")
    a = p.parse_args()
    sizes = [784] + [int(h) for h in a.hidden.split(",")] + [10]

    X, Y, Xt, yt = load_scratch()                       # A1
    Xb, Yb, Xtb, ytb = load_torch()                     # B1
    assert np.allclose(X, Xb.numpy()) and np.allclose(Y, Yb.numpy()), "the two loaders disagree"
    print(f"Data: both loaders give the same {X.shape[0]:,} training images ✓ (A read the raw bytes itself)\n")

    net = ScratchNet(sizes)                             # A2
    model = make_torch_net(sizes)                       # B2 + B3
    copy_scratch_into_torch(net, model)
    n_a = sum(w.size + b.size for w, b in zip(net.W, net.b)); n_b = sum(q.numel() for q in model.parameters())
    print(f"Network {sizes}: scratch {n_a:,} parameters, PyTorch {n_b:,} parameters\n")

    part1_same_gradients(net, model, X, Y)
    train_both(net, model, X, Y, Xt, ytb, a.epochs, a.batch, a.lr)


if __name__ == "__main__":
    main()
