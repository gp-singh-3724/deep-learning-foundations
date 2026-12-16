"""Checker for P05. Run from the repo root:  .venv/bin/python practice/p05_autograd_engine/check.py
Compares your engine's gradients with PyTorch's (float64)."""
import math
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exercise as ex  # noqa: E402

V = ex.Value
passed, total = 0, 0


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        fn(); passed += 1; print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def T(x):
    return torch.tensor(float(x), dtype=torch.float64, requires_grad=True)


def close(a, b, what, tol=1e-9):
    assert abs(a - b) < tol * max(1, abs(b)), f"{what}: yours {a:.8f}, expected {b:.8f}"


def compare(build, inputs, label):
    """build(*vars) must work for both Values and torch tensors."""
    vs = [V(x) for x in inputs]; ts = [T(x) for x in inputs]
    out_v, out_t = build(*vs), build(*ts)
    out_v.backward(); out_t.backward()
    close(out_v.data, out_t.item(), f"{label}: value")
    for i, (v, t) in enumerate(zip(vs, ts)):
        close(v.grad, t.grad.item(), f"{label}: gradient of input {i}")


def t_add():
    compare(lambda a, b: a + b, [2.0, -3.0], "a + b")
    compare(lambda a, b: a + 5 + b, [1.5, 0.5], "a + 5 + b (plain number)")
    compare(lambda a: 3 + a, [1.0], "3 + a (number on the left)")


def t_mul():
    compare(lambda a, b: a * b, [2.0, -3.0], "a * b")
    compare(lambda a: a * 4, [1.5], "a * 4")
    compare(lambda a, b: a * b - a / b, [3.0, -2.0], "a * b - a / b")


def t_pow():
    compare(lambda a: a ** 3, [1.7], "a ** 3")
    compare(lambda a: a ** -1, [2.5], "a ** -1")
    compare(lambda a: a ** 0.5, [4.0], "a ** 0.5")


def t_act():
    tanh = lambda a: a.tanh(); relu = lambda a: a.relu()
    compare(tanh, [0.8], "tanh(a)")
    compare(tanh, [-2.0], "tanh(-2)")
    compare(relu, [1.3], "relu(positive)")
    compare(relu, [-1.3], "relu(negative)")


def t_reuse():
    compare(lambda a: a * a, [3.0], "a * a  (a used twice)")
    compare(lambda a: a + a, [3.0], "a + a  (a used twice)")
    def two_paths(a, b):
        c = a * b; d = c + a; e = c * d
        return e.tanh() if isinstance(e, V) else torch.tanh(e)
    compare(two_paths, [0.4, -0.7], "c = a*b; d = c + a; tanh(c * d)  (two paths)")
    def deep(a):
        x = a
        for _ in range(30):
            x = x * 0.9 + a * 0.1
        return x
    compare(deep, [1.2], "30-step chain reusing a")


def t_neuron():
    random.seed(0)
    n = ex.Neuron(3)
    n.w = [V(0.5), V(-1.0), V(2.0)]; n.b = V(0.1)
    out = n([1.0, 2.0, -0.5])
    close(out.data, math.tanh(0.5 - 2.0 - 1.0 + 0.1), "tanh(w · x + b)")
    lin = ex.Neuron(2, nonlin=False); lin.w = [V(1.0), V(2.0)]; lin.b = V(-1.0)
    close(lin([3.0, 4.0]).data, 10.0, "nonlin=False gives the plain sum")


def t_mlp():
    random.seed(1)
    m = ex.MLP(3, [4, 4, 1])
    ps = m.parameters()
    assert len(ps) == 41, f"MLP(3, [4, 4, 1]) should have 41 parameters, got {len(ps)}"
    x = [2.0, 3.0, -1.0]
    out = m(x)
    assert isinstance(out, V), "a 1-neuron output layer should return a single Value, not a list"
    # same network in torch
    tp = [torch.tensor(p.data, dtype=torch.float64, requires_grad=True) for p in ps]
    it = iter(tp); h = [torch.tensor(v, dtype=torch.float64) for v in x]
    for li, layer in enumerate(m.layers):
        nxt = []
        for neuron in layer.neurons:
            s = sum(next(it) * hi for hi in h) + next(it)
            nxt.append(torch.tanh(s) if li < len(m.layers) - 1 else s)
        h = nxt
    loss_t = (h[0] - 1.0) ** 2; loss_v = (out - 1.0) ** 2
    loss_t.backward(); loss_v.backward()
    close(loss_v.data, loss_t.item(), "MLP loss")
    for i, (p, t) in enumerate(zip(ps, tp)):
        close(p.grad, t.grad.item(), f"gradient of parameter {i}")


def t_train():
    random.seed(2)
    xs = [[0, 0], [0, 1], [1, 0], [1, 1]]; ys = [-1.0, 1.0, 1.0, -1.0]      # XOR, as ±1
    m = ex.MLP(2, [8, 8, 1])
    losses = ex.train(m, xs, ys, steps=300, lr=0.05)
    assert len(losses) == 300 and all(isinstance(l, float) for l in losses), "return one plain float per step"
    assert losses[-1] < 0.05, f"final loss {losses[-1]:.4f} should be < 0.05 (did you zero the grads each step?)"
    preds = [m(x).data for x in xs]
    assert all((p > 0) == (y > 0) for p, y in zip(preds, ys)), f"XOR not learned: predictions {preds}"
    print(f"        XOR learned: loss {losses[0]:.3f} → {losses[-1]:.4f}; predictions {[round(p, 2) for p in preds]}")


print("P05 - your own autograd engine")
test("Value + (add)", t_add, "out = Value(self.data + other.data, (self, other), '+'); its _backward adds out.grad to BOTH children")
test("Value * (mul)", t_mul, "d(a*b)/da = b: self.grad += other.data * out.grad")
test("Value ** k", t_pow, "d(a^k)/da = k a^(k-1)")
test("tanh and relu", t_act, "tanh' = 1 - tanh²;  relu' = 1 if the output > 0 else 0")
test("reuse and two paths (backward)", t_reuse, "use += (not =) in every _backward; order nodes topologically before going backwards")
test("Neuron", t_neuron, "act = sum(wi * xi) + b, then .tanh() only if self.nonlin")
test("MLP: parameters and gradients vs PyTorch", t_mlp, "Layer: [n(x) for n in neurons], unwrap if one; MLP: x = layer(x) for each layer")
test("train on XOR", t_train, "zero every p.grad BEFORE loss.backward(); loss = sum((p - y)**2) / len(ys)")
print(f"\n{passed}/{total} passed" + ("  -> P05 complete! Now watch Karpathy's micrograd video and compare." if passed == total else ""))
