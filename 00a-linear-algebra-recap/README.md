# 00a · Linear algebra recap: only what deep learning needs

A neural network is mostly **matrix multiplications** with a simple nonlinear function in between. An image is a
**vector**, a layer is a **matrix**, a neuron is a **dot product**, a mini-batch is a matrix of vectors, and
compression, initialisation and training stability are all questions about **eigenvalues and singular values**. This
page builds those ideas from zero, each with a picture and a deep-learning use.

Every claim is **checked numerically** by [`code/checks.py`](code/checks.py). Figures and the two MNIST experiments:
[`code/make_figures.py`](code/make_figures.py). Practice: **[P00a](../practice/p00a_linear_algebra/exercise.py)**,
where you write the operations yourself. Next: [00b · Calculus recap](../00b-calculus-recap/README.md).

```bash
.venv/bin/python 00a-linear-algebra-recap/code/checks.py          # every claim, checked
.venv/bin/python practice/p00a_linear_algebra/check.py            # your own code
```

```mermaid
flowchart LR
    V["§1 Vectors"] --> D["§2 Dot product<br/>= one neuron"]
    D --> M["§3 Matrix = function<br/>= one layer"]
    M --> MM["§4 Matrix multiply<br/>= stacking layers"]
    MM --> R["§5 Rank, inverse<br/>bottlenecks"]
    R --> E["§6 Eigenvalues<br/>stability, curvature"]
    E --> S["§7 SVD<br/>compression"]
    D -.-> I(["initialisation 1/√n"])
    MM -.-> L(["why we need activations"])
    E -.-> VG(["vanishing / exploding"])
    S -.-> C(["low-rank compression, LoRA"])
```

**Watch alongside (optional, highly recommended):** 3Blue1Brown, *Essence of Linear Algebra*, chapters 1–4, 7, 9, 14:
https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab

---

## §1 Vectors

A **vector** is an ordered list of numbers, $x = (x_1, x_2, \ldots, x_n)$. Think of it as a point, or as an arrow from
the origin to that point, in $n$-dimensional space.

| Operation | Formula | Picture |
|---|---|---|
| addition | $(a + b)_i = a_i + b_i$ | put the arrows tip to tail |
| scaling | $(c\,a)_i = c\,a_i$ | stretch (or flip, if $c < 0$) |
| length (L2 norm) | $\lVert a\rVert = \sqrt{\sum a_i^2}$ | Pythagoras in $n$ dimensions |
| L1 norm | $\lVert a\rVert_1 = \sum \lvert a_i\rvert$ | "taxicab" length |
| distance | $\lVert a - b\rVert$ | length of the arrow from $b$ to $a$ |

Example: $\lVert(3, 4)\rVert = \sqrt{9 + 16} = 5$ (checked).

**In deep learning, everything is a vector:**
- an MNIST image: 784 numbers (pixel brightnesses);
- a layer's activations: 16 numbers;
- all 13,002 weights and biases of our network: **one** vector, and gradient descent moves that one point through a
  13,002-dimensional space.
- The norms appear as regularisers: weight decay adds $\lambda\lVert w\rVert^2$; L1 ($\lambda\lVert w\rVert_1$) pushes
  weights to exactly zero, which is a form of pruning.

---

## §2 The dot product = one neuron

$$
a\cdot b = \sum_i a_i b_i = \lVert a\rVert\,\lVert b\rVert\cos\theta
$$

Two definitions, one number. The first is how you compute it; the second says what it **means**: how much the two
vectors point the same way.

![vectors and dot product](figures/la1_vectors_dot.png)

| $\cos\theta$ | $a\cdot b$ | Meaning |
|---|---|---|
| 1 | $\lVert a\rVert\lVert b\rVert$ (largest) | same direction |
| 0 | 0 | perpendicular ("orthogonal"): unrelated |
| −1 | most negative | opposite |

- **Projection:** $a\cdot\hat u$ (with $\hat u$ a unit vector) is the length of $a$'s shadow along $\hat u$.
- **Cosine similarity:** $\cos\theta = \dfrac{a\cdot b}{\lVert a\rVert\lVert b\rVert}$, which ignores length and
  compares direction only. Measured on MNIST (panel 3): the *average* 4 and the average 9 have cosine similarity
  **0.93** (most alike, and a classic confusion); the average 0 and 1 have **0.45** (least alike). Search engines,
  face recognition and LLM embeddings all compare vectors this way.

**A neuron is a dot product:** $z = w\cdot a + b$. It measures *how well the input matches the pattern stored in the
weights*, then adds the bias. The FAQ's weighted-vote example: $(2, 1.5, -2.5, 0.5)\cdot(0.9, 0.1, 0.8, 0.6) - 0.5 =
-0.25$ (checked).

**Why weights are initialised with $1/\sqrt{n}$** (panel 4). A dot product of two random vectors is a sum of $n$
random terms, and such a sum grows like $\sqrt n$. Measured std: 3.8, 28.3 and 99.5 for $n$ = 16, 784 and 10,000
($\sqrt n$ = 4, 28, 100). Dividing the weights by $\sqrt{n_\text{in}}$ keeps it at about 1 whatever the layer width:
that is **Xavier / He initialisation**.

---

## §3 A matrix is a function: one layer

A matrix $W$ with $m$ rows and $n$ columns takes a vector with $n$ numbers and returns one with $m$ numbers:
$x \mapsto Wx$. **Two ways to read it**, and both matter:

![two views of matrix-vector multiplication](figures/la3_matvec_views.png)

- **Row view:** $(Wx)_i = (\text{row } i)\cdot x$. Each output is a dot product, i.e. **each row is one neuron's
  weights**. A layer of 16 neurons is a matrix with 16 rows.
- **Column view:** $Wx = x_1\,\text{col}_1 + \cdots + x_n\,\text{col}_n$. The output is a **mix of the columns**,
  weighted by the inputs. Column $j$ is "what input $j$ contributes to every output".

**Linear** means two things (both checked): $W(x + y) = Wx + Wy$ and $W(cx) = c\,Wx$. Geometrically, grid lines stay
straight, parallel and evenly spaced, and the origin stays put:

![linear transformations](figures/la2_transformations.png)

- **The columns are where the axes land:** $W(1, 0) = $ column 1, $W(0, 1) = $ column 2. Knowing where the axes go
  tells you where *every* point goes.
- **The determinant** is how much the matrix scales area (volume in higher dimensions). Rotation and shear: 1. The
  rank-1 matrix squashes the whole plane onto a line: det 0, and information is lost for good.

**In our network**, layer 1 is a $16\times784$ matrix: a function from image space (784-D) to a 16-D feature space.
Then $\sigma$ bends the result, which no matrix can do.

---

## §4 Matrix multiplication = doing one function after another

$$
(AB)_{ij} = \sum_k A_{ik}B_{kj} = (\text{row } i \text{ of } A)\cdot(\text{column } j \text{ of } B)
$$

**What it means:** $AB$ is the single matrix that does "first $B$, then $A$": $(AB)x = A(Bx)$ (checked).

| Fact | Why it matters |
|---|---|
| shapes: $(m\times n)(n\times p) = (m\times p)$; the inner sizes must match | 90% of deep-learning bugs are shape bugs |
| cost: $m\cdot n\cdot p$ multiply-adds (MACs) | layer 1 on a batch of 32: $16\cdot784\cdot32$ = **401,408 MACs** ([what a MAC is](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/FAQ.md#q-what-is-a-mac-is-it-a-good-metric-to-measure)) |
| **order matters:** $AB \ne BA$ in general | rotate-then-stretch ≠ stretch-then-rotate (measured difference 3.7) |
| $(AB)^\top = B^\top A^\top$ (the order flips) | this is why backprop uses $W^\top$ going backwards |
| a batch: put images as columns of $X$, compute $WX$ | one matrix multiply processes the whole mini-batch, which is why GPUs are fast |

**The most important consequence: why networks need activation functions.** Two linear layers with nothing in between:

$$
W_2(W_1x + b_1) + b_2 = \underbrace{(W_2W_1)}_{W}\,x + \underbrace{(W_2b_1 + b_2)}_{b}
$$

That is **one** linear layer (checked, to $10^{-13}$). Stack 100 linear layers and you still have one matrix. Depth
only adds power because of the nonlinearity ($\sigma$, ReLU) in between. Chapter 1 measured exactly this: the network
with no activation scored 92.1%, about the same as a single linear layer (91.8%).

---

## §5 Transpose, inverse, rank

- **Transpose** $W^\top$: rows become columns. If $W$ maps 784 → 16, then $W^\top$ maps 16 → 784, i.e. it runs a
  layer *backwards*. That is exactly what backprop needs: $\partial C/\partial a^{(l-1)} = W^\top\delta$.
- **Identity** $I$: does nothing ($Ix = x$). **Inverse** $A^{-1}$: undoes $A$ ($A^{-1}A = I$). Only square matrices
  with $\det \ne 0$ have one. In code, solve $Ax = y$ with `np.linalg.solve`, never by computing the inverse.
- **Rank** = the number of independent directions in the output = the dimension of everything $W$ can produce.
  - A $16\times784$ layer has rank at most 16: it squeezes the 784-D image into (at most) 16 dimensions.
  - An **outer product** $uv^\top$ is a full-size matrix of rank 1 (every column is a multiple of $u$). The weight
    gradient $\delta\,a^\top$ of one image is exactly this.
  - $\text{rank}(AB) \le \min(\text{rank }A, \text{rank }B)$: **a narrow layer is a bottleneck** for everything after it.

**Low-rank factorisation** (an efficient-ML technique). If $W$ ($m\times n$) is close to rank $k$, store it as
$U$ ($m\times k$) times $V$ ($k\times n$): $k(m + n)$ numbers instead of $mn$. For $512\times512$ at $k = 32$: 32,768
numbers instead of 262,144, **8× fewer**, and fewer MACs too. **LoRA**, the standard way to fine-tune large models,
learns only such a small $UV$ update. It only saves anything when $k < mn/(m + n)$ (§7 shows the break-even).

---

## §6 Eigenvalues and eigenvectors: directions that only get stretched

Most vectors change direction when multiplied by $A$. An **eigenvector** doesn't; it only gets stretched by its
**eigenvalue** $\lambda$:

$$
\boxed{A v = \lambda v}
$$

![eigenvalues](figures/la4_eigen.png)

Example: $A = \begin{pmatrix}2 & 1\\1 & 2\end{pmatrix}$ has eigenvectors $(1, 1)/\sqrt2$ with $\lambda = 3$ and
$(-1, 1)/\sqrt2$ with $\lambda = 1$ (checked). It turns the unit circle into an ellipse whose axes are the eigenvectors.

**Symmetric matrices** (like the Hessian and $W^\top W$) are the nicest case: real eigenvalues, perpendicular
eigenvectors, and $A = Q\Lambda Q^\top$, i.e. "rotate, stretch along the axes, rotate back". Also:
$\det A = \prod\lambda_i$ and $\text{trace }A = \sum\lambda_i$ (checked).

**Where it matters in deep learning:**
1. **Repeated multiplication** (panel 2). Multiply by the same matrix $L$ times and the size of the signal goes like
   $\lambda^L$. Measured over 50 layers: all $|\lambda| = 0.9$ shrinks the signal to $5\times10^{-3}$, $|\lambda| = 1.1$
   grows it 117×. This is the **vanishing / exploding** problem of deep networks and RNNs, and why good initialisation
   keeps each layer's "gain" near 1.
2. **Power iteration**: multiply any vector by $A$ again and again and it lines up with the top eigenvector (checked).
   This is how the largest Hessian eigenvalue is estimated in practice.
3. **The Hessian's eigenvalues are the curvatures** of the cost (panel 3): all positive = a minimum, mixed = a saddle,
   and the largest sets the learning-rate limit $\eta < 2/\lambda_{max}$ ([calculus recap §6](../00b-calculus-recap/README.md#6-second-derivative-curvature-taylor)).

---

## §7 SVD: every matrix = rotate · stretch · rotate

Eigenvectors need a square matrix. The **singular value decomposition** works for *any* matrix, including a
$64\times784$ layer:

$$
W = U\,\Sigma\,V^\top = \sum_{i=1}^{r}\sigma_i\,u_i v_i^\top
$$

- $V^\top$ rotates the input, $\Sigma$ stretches along the axes by the **singular values** $\sigma_1 \ge \sigma_2 \ge
  \ldots \ge 0$, and $U$ rotates into the output space.
- Equivalently, $W$ is a sum of **rank-1 layers** $\sigma_i u_i v_i^\top$, from most to least important.
- $\sigma_i^2$ are the eigenvalues of $W^\top W$; $\sigma_1$ is the largest factor by which $W$ can stretch any vector
  (all checked).

**Eckart–Young theorem:** keeping the top $k$ terms gives the **best possible** rank-$k$ approximation, with error
$\sqrt{\sigma_{k+1}^2 + \sigma_{k+2}^2 + \cdots}$ (checked exactly).

![SVD](figures/la5_svd.png)

**Measured: compressing a trained layer.** A 784-64-10 ReLU network trained for 3 epochs (95.56% on test). Replace
layer 1 (64×784) by its rank-$k$ approximation, with **no retraining**:

| Rank $k$ | Numbers stored | % of the layer | Test accuracy |
|---|---|---|---|
| 1 | 848 | 1.7% | 20.4% |
| 4 | 3,392 | 6.8% | 63.2% |
| 8 | 6,784 | 13.5% | 78.3% |
| 12 | 10,176 | 20.3% | 93.2% |
| **16** | **13,568** | **27.0%** | **94.5%** |
| 24 | 20,352 | 40.6% | 95.2% |
| 64 (full rank) | 54,272 | 108% | 95.6% |

Rank 16 keeps 27% of the numbers and loses about 1 point. Fine-tuning afterwards usually recovers most of that. Note
the last row: storing all 64 factors as $U$ and $V$ is *bigger* than the original. The break-even is
$k = mn/(m+n) = 59$. The singular values (middle panel) fall steadily rather than dropping off a cliff, so here
compression is a smooth trade-off rather than free.

**Links to efficient ML:** low-rank factorisation and LoRA (above); the spectral norm $\sigma_1$ controls how much a
layer can amplify noise (used in quantization and robustness analysis); pruning removes entries, SVD removes
*directions*.

---

## Cheat sheet

| Concept | Formula | In a network |
|---|---|---|
| vector | list of $n$ numbers | image, activations, all the parameters |
| norm | $\lVert x\rVert = \sqrt{\sum x_i^2}$ | weight decay, gradient clipping |
| dot product | $\sum a_ib_i = \lVert a\rVert\lVert b\rVert\cos\theta$ | one neuron |
| init scale | std of $w\cdot x$ grows like $\sqrt n$ | Xavier/He: divide by $\sqrt{n_\text{in}}$ |
| matrix × vector | rows · x, or a mix of columns | one layer |
| matrix × matrix | composition; cost $mnp$ MACs | stacking layers; a mini-batch |
| no activation | $W_2W_1 = $ one matrix | depth needs nonlinearity |
| transpose | $(AB)^\top = B^\top A^\top$ | backprop goes back through $W^\top$ |
| rank | independent output directions | bottlenecks; outer-product gradients are rank 1 |
| eigen | $Av = \lambda v$ | vanishing/exploding ($\lambda^L$), Hessian curvature |
| SVD | $W = U\Sigma V^\top$, best rank-$k$ = top $k$ terms | low-rank compression, LoRA |

## Check questions

1. What is the cosine similarity of $(1, 0)$ and $(1, 1)$? What angle is that?
2. Layer 1 has $W$ of shape $(16, 784)$ and the batch $X$ is $(784, 32)$. What shape is $WX$? How many MACs?
3. Why does a network with 10 linear layers and no activations score the same as logistic regression?
4. Write $\begin{pmatrix}1 & 2\\3 & 4\end{pmatrix}\begin{pmatrix}5\\6\end{pmatrix}$ by the row view and by the
   column view. Do you get the same answer?
5. What is the rank of $\delta a^\top$ (the weight gradient for one image)? What about the average over a batch of 32?
6. A 20-layer linear network has every eigenvalue magnitude equal to 0.8. Roughly how much smaller is the output signal
   than the input?
7. A $1000\times1000$ layer is replaced by rank 50. How many numbers are stored now? At which $k$ is there no saving?
8. Why can't you take the eigen-decomposition of a $64\times784$ matrix, but you can take its SVD?

## Where each idea appears in this repo

| Idea | Used in |
|---|---|
| dot product = neuron | [3B1B Ch 1, Q3](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-1), P01 |
| $1/\sqrt n$ initialisation | [3B1B Ch 1, Q5](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-1) |
| layer = matrix, batch = matrix | `nn_from_scratch.py`, P01, P03 |
| no activation = linear | [3B1B Ch 1, Q1](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-1) |
| $W^\top$ in backprop, outer-product gradients | [3B1B Ch 4 discussion](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-4), [calculus recap §5](../00b-calculus-recap/README.md#5-vectors-and-matrices-the-part-most-courses-skip) |
| eigenvalues of the Hessian | [3B1B Ch 2 discussion](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-2) |
| MACs, compression | [efficient-ml-learning](https://github.com/gp-singh-3724/efficient-ml-learning) |
