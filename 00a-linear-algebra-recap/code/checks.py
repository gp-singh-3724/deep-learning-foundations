"""Linear algebra recap: every claim in the README, checked numerically.

Run from the repo root:  .venv/bin/python 00a-linear-algebra-recap/code/checks.py
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=4, suppress=True)


def ok(name, a, b, tol=1e-9):
    err = float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))
    print(f"   ✓ {name:70s} (diff {err:.1e})")
    assert err < tol, name


# -----------------------------------------------------------------------------
def s1_vectors():
    print("\n§1 VECTORS")
    a, b = np.array([3.0, 4.0]), np.array([1.0, -2.0])
    print(f"   a = {a}, b = {b}:  a + b = {a + b},  2a = {2 * a},  |a| = {np.linalg.norm(a)}")
    ok("L2 norm |a| = sqrt(a·a) = sqrt(3² + 4²) = 5", np.linalg.norm(a), 5.0)
    ok("L1 norm = |3| + |4| = 7", np.abs(a).sum(), 7.0)
    ok("distance |a − b| = sqrt(2² + 6²)", np.linalg.norm(a - b), np.sqrt(40))
    print("   an MNIST image is a vector with 784 entries; our network's 13,002 parameters are one vector too")


# -----------------------------------------------------------------------------
def s2_dot():
    print("\n§2 THE DOT PRODUCT")
    a, b = np.array([3.0, 4.0]), np.array([4.0, 3.0])
    ok("a·b = Σ aᵢbᵢ = 3·4 + 4·3 = 24", a @ b, 24.0)
    theta = np.arccos(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"   angle between them: {np.degrees(theta):.2f}°")
    ok("a·b = |a||b| cos θ (checked against the angle measured with atan2)",
       a @ b, 25 * np.cos(np.arctan2(4, 3) - np.arctan2(3, 4)))
    ok("perpendicular → dot product 0: (3,4)·(−4,3)", a @ np.array([-4.0, 3.0]), 0.0)
    u = b / np.linalg.norm(b)
    ok("projection of a onto direction u has length a·u", a @ u, np.linalg.norm(a) * np.cos(theta))
    w, x, bias = np.array([2.0, 1.5, -2.5, 0.5]), np.array([0.9, 0.1, 0.8, 0.6]), -0.5
    print(f"   a neuron IS a dot product: w·a + b = {w @ x + bias:.2f}  (the FAQ's weighted-vote example, z = −0.25)")
    print("   dot product of two random vectors with N(0,1) entries grows like sqrt(n):")
    for n in [16, 784, 10000]:
        d = [rng.normal(size=n) @ rng.normal(size=n) for _ in range(2000)]
        d2 = [rng.normal(size=n) @ (rng.normal(size=n) / np.sqrt(n)) for _ in range(2000)]
        print(f"      n = {n:6d}: std of w·x = {np.std(d):7.2f}  (sqrt(n) = {np.sqrt(n):6.2f});   with w scaled by 1/sqrt(n): {np.std(d2):.2f}")
    print("      → that is exactly why Xavier/He initialisation divides the weights by sqrt(n_in)")


# -----------------------------------------------------------------------------
def s3_matrices():
    print("\n§3 A MATRIX IS A FUNCTION: x → W x")
    W = rng.normal(size=(3, 4)); x = rng.normal(size=4)
    rows = np.array([W[i] @ x for i in range(3)])                    # view 1: each output = row · x
    cols = sum(x[j] * W[:, j] for j in range(4))                     # view 2: output = mix of columns
    ok("row view:    (Wx)ᵢ = (row i of W) · x", W @ x, rows)
    ok("column view: Wx = x₁·col₁ + x₂·col₂ + x₃·col₃ + x₄·col₄", W @ x, cols)
    y = rng.normal(size=4); c = 2.7
    ok("linear: W(x + y) = Wx + Wy", W @ (x + y), W @ x + W @ y)
    ok("linear: W(c·x) = c·Wx", W @ (c * x), c * (W @ x))
    R = np.array([[0, -1], [1, 0]])
    ok("the columns of W are where the basis vectors land: R·(1,0) = column 1", R @ np.array([1, 0]), R[:, 0])
    S = np.array([[2.0, 0], [0, 0.5]])
    ok("det = area scale factor: det [[2,0],[0,0.5]] = 1 (stretch × squash)", np.linalg.det(S), 1.0)


# -----------------------------------------------------------------------------
def s4_matmul():
    print("\n§4 MATRIX MULTIPLICATION = DOING ONE FUNCTION AFTER ANOTHER")
    A, B, x = rng.normal(size=(3, 5)), rng.normal(size=(5, 4)), rng.normal(size=4)
    ok("(AB)x = A(Bx): the product IS the composition", (A @ B) @ x, A @ (B @ x))
    C = np.zeros((3, 4))
    for i in range(3):
        for j in range(4):
            C[i, j] = A[i] @ B[:, j]
    ok("(AB)ᵢⱼ = (row i of A) · (column j of B)", A @ B, C)
    P, Q = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    print(f"   order matters: largest |PQ − QP| = {np.abs(P @ Q - Q @ P).max():.2f}  (not 0)")
    ok("(AB)ᵀ = BᵀAᵀ (the order flips)", (A @ B).T, B.T @ A.T)
    m, n, p = 16, 784, 32
    print(f"   cost of (m×n)(n×p): m·n·p multiply-adds. One batch of 32 images through layer 1: 16·784·32 = {m * n * p:,} MACs")
    W1, b1, W2, b2 = rng.normal(size=(16, 784)), rng.normal(size=16), rng.normal(size=(10, 16)), rng.normal(size=10)
    X = rng.random((784, 5))
    two = W2 @ (W1 @ X + b1[:, None]) + b2[:, None]
    one = (W2 @ W1) @ X + (W2 @ b1 + b2)[:, None]
    ok("two linear layers with NO activation = ONE layer: W = W₂W₁, b = W₂b₁ + b₂", two, one, 1e-8)
    print("      → without a nonlinearity, depth adds nothing (Chapter 1: 'no activation' = a linear classifier, 92.1%)")


# -----------------------------------------------------------------------------
def s5_rank_inverse():
    print("\n§5 TRANSPOSE, IDENTITY, INVERSE, RANK")
    A = rng.normal(size=(4, 4))
    ok("A A⁻¹ = I", A @ np.linalg.inv(A), np.eye(4), 1e-8)
    x = rng.normal(size=4); y = A @ x
    ok("solving Ax = y gives x back (use np.linalg.solve, not inv)", np.linalg.solve(A, y), x, 1e-8)
    u, v = rng.normal(size=(4, 1)), rng.normal(size=(1, 4))
    print(f"   outer product u vᵀ is 4×4 but has rank {np.linalg.matrix_rank(u @ v)}: every column is a multiple of u")
    print(f"   rank-1 matrix has det {np.linalg.det(u @ v):.1e} → squashes 4-D space onto a line, no inverse")
    W1 = rng.normal(size=(16, 784)); W2 = rng.normal(size=(10, 16))
    print(f"   a 16×784 matrix (the shape of our layer 1): rank {np.linalg.matrix_rank(W1)} → the 784-D image is squeezed into at most 16 dimensions")
    print(f"   rank(W₂W₁) = {np.linalg.matrix_rank(W2 @ W1)} ≤ min(rank W₂, rank W₁): a narrow layer is a bottleneck")
    m, n, k = 512, 512, 32
    print(f"   low-rank factorisation W ≈ U V (U: {m}×{k}, V: {k}×{n}): {k * (m + n):,} numbers instead of {m * n:,}"
          f" ({m * n / (k * (m + n)):.0f}× fewer). This is the idea behind LoRA and low-rank compression")


# -----------------------------------------------------------------------------
def s6_eigen():
    print("\n§6 EIGENVALUES AND EIGENVECTORS: directions that only get stretched")
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    lam, Q = np.linalg.eigh(A)
    print(f"   A = [[2,1],[1,2]]: eigenvalues {lam}, eigenvectors (columns) \n{Q}")
    for i in range(2):
        ok(f"A v = λ v for v = {Q[:, i]}, λ = {lam[i]:g}", A @ Q[:, i], lam[i] * Q[:, i])
    ok("symmetric A = Q Λ Qᵀ (rotate, stretch along axes, rotate back)", Q @ np.diag(lam) @ Q.T, A)
    ok("Q is orthogonal: QᵀQ = I (eigenvectors at right angles)", Q.T @ Q, np.eye(2))
    ok("det A = product of eigenvalues", np.linalg.det(A), np.prod(lam))
    ok("trace A (sum of diagonal) = sum of eigenvalues", np.trace(A), np.sum(lam))
    v = np.array([1.0, 0.0])
    for _ in range(50):
        v = A @ v; v /= np.linalg.norm(v)
    ok("power iteration: multiply by A again and again → the top eigenvector", abs(v), abs(Q[:, 1]), 1e-9)
    print("   repeated multiplication = a deep LINEAR network (or an RNN over time): the size of the signal ~ λmax^depth")
    for s in [0.9, 1.0, 1.1]:
        M = s * np.linalg.qr(rng.normal(size=(64, 64)))[0]           # orthogonal matrix scaled by s: every |λ| = s
        h = rng.normal(size=64); n0 = np.linalg.norm(h)
        for _ in range(50):
            h = M @ h
        print(f"      all |λ| = {s}: after 50 layers the signal is {np.linalg.norm(h) / n0:.2e} × its start")
    H = np.array([[2.0, 3.0], [3.0, 10.0]])
    print(f"   Hessian [[2,3],[3,10]] (calculus recap §6): eigenvalues {np.linalg.eigvalsh(H)} = curvatures → η < 2/11")


# -----------------------------------------------------------------------------
def s7_svd():
    print("\n§7 SVD: EVERY matrix = rotate · stretch · rotate")
    W = rng.normal(size=(6, 4))
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    ok("W = U Σ Vᵀ", U @ np.diag(S) @ Vt, W)
    ok("U and V have orthonormal columns", np.r_[(U.T @ U).ravel(), (Vt @ Vt.T).ravel()], np.r_[np.eye(4).ravel(), np.eye(4).ravel()])
    ok("singular values² = eigenvalues of WᵀW", np.sort(S ** 2), np.linalg.eigvalsh(W.T @ W))
    for k in [1, 2, 3]:
        Wk = U[:, :k] @ np.diag(S[:k]) @ Vt[:k]
        ok(f"best rank-{k} approximation: error = sqrt(sum of the dropped σ²) (Eckart–Young)",
           np.linalg.norm(W - Wk), np.sqrt(np.sum(S[k:] ** 2)))
    ok("the L2 'size' of a matrix (largest stretch) = largest singular value", np.linalg.norm(W, 2), S[0])


if __name__ == "__main__":
    s1_vectors(); s2_dot(); s3_matrices(); s4_matmul(); s5_rank_inverse(); s6_eigen(); s7_svd()
    print("\nAll claims checked. ✓")
