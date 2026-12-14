"""Calculus recap: every rule in the README, checked numerically.

The idea: a derivative is a prediction ("if I nudge x by h, f changes by about f'(x)·h"). So every rule can be
tested by actually nudging and comparing. If a formula were wrong, the check would fail.

Run from the repo root:  .venv/bin/python 00b-calculus-recap/code/checks.py
"""
import numpy as np

np.set_printoptions(precision=5, suppress=True)


def num_deriv(f, x, h=1e-5):
    """Central difference: (f(x+h) - f(x-h)) / 2h. Error shrinks like h², not h."""
    return (f(x + h) - f(x - h)) / (2 * h)


def num_grad(f, X, h=1e-6):
    """Gradient of a scalar function f with respect to EVERY entry of the array X (any shape), by nudging each one."""
    X = X.astype(float); G = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        old = X[idx]
        X[idx] = old + h; fp = f(X)
        X[idx] = old - h; fm = f(X)
        X[idx] = old; G[idx] = (fp - fm) / (2 * h)
    return G


def report(name, exact, numeric):
    err = np.max(np.abs(np.asarray(exact) - np.asarray(numeric)))
    if np.size(exact) > 4:                                   # a matrix: just say how well every entry agrees
        print(f"   {name:58s} all {np.size(exact)} entries agree with nudging, largest diff {err:.1e}")
    else:
        print(f"   {name:58s} formula {np.round(exact, 5)!s:>12}   nudging {np.round(numeric, 5)!s:>12}   diff {err:.1e}")
    assert err < 1e-5, name


sigma = lambda z: 1 / (1 + np.exp(-z))


# -----------------------------------------------------------------------------
def s1_derivative():
    print("\n§1 THE DERIVATIVE = slope = sensitivity")
    f, x = (lambda x: x ** 2), 3.0
    for h in [1.0, 0.1, 0.01, 0.001]:
        print(f"   f(x) = x², x = 3:  (f(x+h) − f(x)) / h with h = {h:<6} = {(f(x + h) - f(x)) / h:.6f}   → 6 as h → 0")
    print("   forward vs central difference, f = sin, x = 1 (true derivative cos 1):")
    for h in [1e-1, 1e-3, 1e-5, 1e-8, 1e-11]:
        fwd = (np.sin(1 + h) - np.sin(1)) / h; cen = (np.sin(1 + h) - np.sin(1 - h)) / (2 * h)
        print(f"      h = {h:7.0e}:  forward error {abs(fwd - np.cos(1)):.1e}   central error {abs(cen - np.cos(1)):.1e}")
    print("   (too big h: the curve bends. too small h: computer rounding. h ≈ 1e-5 is the sweet spot for central)")

    print("   the rules:")
    x = 1.7
    report("power      d/dx x⁵ = 5x⁴", 5 * x ** 4, num_deriv(lambda x: x ** 5, x))
    report("constant   d/dx 7·x³ = 21x²", 21 * x ** 2, num_deriv(lambda x: 7 * x ** 3, x))
    report("sum        d/dx (x² + x³) = 2x + 3x²", 2 * x + 3 * x ** 2, num_deriv(lambda x: x ** 2 + x ** 3, x))
    report("product    d/dx x²·sin x = 2x·sin x + x²·cos x", 2 * x * np.sin(x) + x ** 2 * np.cos(x),
           num_deriv(lambda x: x ** 2 * np.sin(x), x))
    report("quotient   d/dx sin x / x = (x cos x − sin x)/x²", (x * np.cos(x) - np.sin(x)) / x ** 2,
           num_deriv(lambda x: np.sin(x) / x, x))
    report("exp        d/dx eˣ = eˣ", np.exp(x), num_deriv(np.exp, x))
    report("log        d/dx ln x = 1/x", 1 / x, num_deriv(np.log, x))
    print("   linear approximation f(x+h) ≈ f(x) + f'(x)·h  (f = x³, x = 1.7): error shrinks like h²")
    for h in [0.1, 0.01, 0.001]:
        print(f"      h = {h:<6}: true {(1.7 + h) ** 3:.7f}   prediction {1.7 ** 3 + 3 * 1.7 ** 2 * h:.7f}   error {abs((1.7 + h) ** 3 - 1.7 ** 3 - 3 * 1.7 ** 2 * h):.1e}")


# -----------------------------------------------------------------------------
def s2_activations():
    print("\n§2 DERIVATIVES OF THE FUNCTIONS NETWORKS USE")
    for z in [-2.0, 0.0, 1.5]:
        report(f"sigmoid    σ'(z) = σ(z)(1 − σ(z)),  z = {z:+}", sigma(z) * (1 - sigma(z)), num_deriv(sigma, z))
    zs = np.linspace(-10, 10, 100001)
    print(f"   largest σ'(z) anywhere: {np.max(sigma(zs) * (1 - sigma(zs))):.4f} at z = {zs[np.argmax(sigma(zs) * (1 - sigma(zs)))]:.2f}"
          "   (≤ 0.25 → the vanishing gradient)")
    report("tanh       tanh'(z) = 1 − tanh²(z),  z = 0.7", 1 - np.tanh(0.7) ** 2, num_deriv(np.tanh, 0.7))
    relu = lambda z: np.maximum(0, z)
    report("ReLU       ReLU'(z) = 1 if z > 0,  z = 0.7", 1.0, num_deriv(relu, 0.7))
    report("ReLU       ReLU'(z) = 0 if z < 0,  z = −0.7", 0.0, num_deriv(relu, -0.7))
    a, y = 0.3, 1.0
    report("squared error  d/da (a − y)² = 2(a − y)", 2 * (a - y), num_deriv(lambda a: (a - y) ** 2, a))
    ce = lambda a: -(y * np.log(a) + (1 - y) * np.log(1 - a))
    report("cross-entropy  d/da −[y ln a + (1−y) ln(1−a)] = (a−y)/(a(1−a))", (a - y) / (a * (1 - a)), num_deriv(ce, a))
    z = -0.85
    report("cross-entropy after a sigmoid: d/dz = a − y  (σ' cancels!)", sigma(z) - y, num_deriv(lambda z: ce(sigma(z)), z))


# -----------------------------------------------------------------------------
def s3_chain_rule():
    print("\n§3 THE CHAIN RULE: rates multiply")
    x = 1.2
    report("d/dx sin(x²) = cos(x²) · 2x", np.cos(x ** 2) * 2 * x, num_deriv(lambda x: np.sin(x ** 2), x))
    report("d/dx e^(3x+1) = e^(3x+1) · 3", np.exp(3 * x + 1) * 3, num_deriv(lambda x: np.exp(3 * x + 1), x))
    w, b, x, y = 0.8, -0.3, 1.5, 1.0
    z = w * x + b; a = sigma(z)
    print(f"   one neuron + cost: C = (σ(w·x + b) − y)², w = {w}, b = {b}, x = {x}, y = {y}")
    print(f"      forward:  z = {z:.4f}   a = σ(z) = {a:.4f}   C = {(a - y) ** 2:.5f}")
    print(f"      local:    ∂C/∂a = 2(a−y) = {2 * (a - y):.4f}   ∂a/∂z = σ'(z) = {a * (1 - a):.4f}   ∂z/∂w = x = {x}   ∂z/∂b = 1")
    report("      ∂C/∂w = 2(a−y) · σ'(z) · x", 2 * (a - y) * a * (1 - a) * x, num_deriv(lambda w: (sigma(w * x + b) - y) ** 2, w))
    report("      ∂C/∂b = 2(a−y) · σ'(z) · 1", 2 * (a - y) * a * (1 - a), num_deriv(lambda b: (sigma(w * x + b) - y) ** 2, b))
    print("   several paths: y = u·v with u = x², v = sin x. x reaches y along TWO paths, so ADD them:")
    x = 0.9
    u, v = x ** 2, np.sin(x)
    report("      dy/dx = ∂y/∂u·du/dx + ∂y/∂v·dv/dx = v·2x + u·cos x", v * 2 * x + u * np.cos(x),
           num_deriv(lambda x: x ** 2 * np.sin(x), x))
    print("      (that is the product rule: it is just the chain rule with two paths)")


# -----------------------------------------------------------------------------
def s4_gradient():
    print("\n§4 PARTIAL DERIVATIVES AND THE GRADIENT")
    f = lambda p: p[0] ** 2 * p[1] + 3 * p[1]
    p = np.array([2.0, 1.0])
    grad = np.array([2 * p[0] * p[1], p[0] ** 2 + 3])
    report("f(x,y) = x²y + 3y:  ∇f = (2xy, x² + 3) at (2, 1)", grad, num_grad(f, p))
    rng = np.random.default_rng(0)
    best = max((rng.normal(size=2) for _ in range(20000)), key=lambda u: f(p + 1e-4 * u / np.linalg.norm(u)))
    best /= np.linalg.norm(best)
    print(f"   steepest uphill direction found by trying 20,000 random directions: {best}")
    print(f"   gradient direction ∇f / |∇f|:                                     {grad / np.linalg.norm(grad)}")
    u = np.array([0.6, 0.8])
    report("directional derivative: rate along unit u = ∇f · u", grad @ u, (f(p + 1e-6 * u) - f(p - 1e-6 * u)) / 2e-6)


# -----------------------------------------------------------------------------
def s5_matrices():
    print("\n§5 VECTORS AND MATRICES: one layer z = W x + b, then a scalar cost C")
    rng = np.random.default_rng(1)
    W, x, b, y = rng.normal(size=(3, 4)), rng.normal(size=4), rng.normal(size=3), np.array([0.0, 1.0, 0.0])
    C = lambda W, x, b: np.sum((sigma(W @ x + b) - y) ** 2)
    z = W @ x + b; a = sigma(z)
    delta = 2 * (a - y) * a * (1 - a)                               # ∂C/∂z, shape (3,)
    print(f"   δ = ∂C/∂z = 2(a − y) ⊙ σ'(z) = {delta}   shape {delta.shape}")
    report("∂C/∂W = δ xᵀ (outer product), shape (3, 4)", np.outer(delta, x), num_grad(lambda W: C(W, x, b), W))
    report("∂C/∂b = δ, shape (3,)", delta, num_grad(lambda b: C(W, x, b), b))
    report("∂C/∂x = Wᵀ δ, shape (4,)", W.T @ delta, num_grad(lambda x: C(W, x, b), x))
    Jac = np.stack([num_grad(lambda x, i=i: (W @ x + b)[i], x) for i in range(3)])
    report("Jacobian of z = Wx + b with respect to x is W itself", W, Jac)
    X = rng.normal(size=(4, 5)); Y = np.eye(3)[rng.integers(0, 3, 5)].T
    Cb = lambda W: np.mean(np.sum((sigma(W @ X + b[:, None]) - Y) ** 2, axis=0))
    A = sigma(W @ X + b[:, None]); D = 2 * (A - Y) * A * (1 - A)
    report("a batch of 5 images (columns): ∂C/∂W = Δ Xᵀ / 5", D @ X.T / 5, num_grad(Cb, W))
    zz = rng.normal(size=4); t = np.eye(4)[2]
    softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    report("softmax + cross-entropy: ∂C/∂z = p − y", softmax(zz) - t, num_grad(lambda z: -np.log(softmax(z)[2]), zz))


# -----------------------------------------------------------------------------
def s6_taylor():
    print("\n§6 SECOND DERIVATIVE, CURVATURE, TAYLOR")
    f, x0, h = np.cos, 0.5, 0.3
    one = f(x0) - np.sin(x0) * h; two = one - 0.5 * np.cos(x0) * h ** 2
    print(f"   cos(0.8) = {np.cos(0.8):.6f};  1st-order guess {one:.6f} (error {abs(one - np.cos(.8)):.1e});"
          f"  2nd-order guess {two:.6f} (error {abs(two - np.cos(.8)):.1e})")
    report("f''(x): second derivative of x⁴ = 12x²  at x = 1.3", 12 * 1.3 ** 2, num_deriv(lambda x: num_deriv(lambda t: t ** 4, x, 1e-4), 1.3, 1e-4))
    Hf = lambda p: p[0] ** 2 + 3 * p[0] * p[1] + 5 * p[1] ** 2
    H = np.array([[2.0, 3.0], [3.0, 10.0]])
    Hn = np.stack([num_grad(lambda q, i=i: num_grad(Hf, q)[i], np.array([0.4, -0.2]), 1e-4) for i in range(2)])
    report("Hessian of x² + 3xy + 5y² = [[2, 3], [3, 10]]", H, Hn)
    lam = np.linalg.eigvalsh(H)
    print(f"   its eigenvalues (curvatures along the principal directions): {lam}  → both > 0: a bowl (minimum)")
    print(f"   learning-rate limit for gradient descent on it: η < 2/λmax = {2 / lam.max():.4f}")
    for eta in [0.9 * 2 / lam.max(), 1.1 * 2 / lam.max()]:
        p = np.array([1.0, 1.0])
        for _ in range(100):
            p = p - eta * (H @ p)
        print(f"      η = {eta:.4f}: after 100 steps |w| = {np.linalg.norm(p):.2e}  ({'converged' if np.linalg.norm(p) < 1 else 'DIVERGED'})")


if __name__ == "__main__":
    s1_derivative(); s2_activations(); s3_chain_rule(); s4_gradient(); s5_matrices(); s6_taylor()
    print("\nAll formulas agree with nudging. ✓")
