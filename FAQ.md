# FAQ: Deep learning foundations

Questions I asked while learning deep learning, with the answers. Each one has a diagram, and most are backed by an
experiment I ran (code in this repo). Grouped by topic, newest at the bottom of each topic.

**Topics:** [Resources](#resources) · [Maths foundations](#maths-foundations) · [Neural network basics](#neural-network-basics) · [Learning and gradient descent](#learning-and-gradient-descent) · [Backpropagation](#backpropagation) · [Data and behaviour](#data-and-behaviour) · [Biology-inspired ideas](#biology-inspired-ideas) · [Transformers and LLMs](#transformers-and-llms) · [Writing ML code](#writing-ml-code)

> Efficient / edge AI questions (pruning, accelerators, MACs, roofline, sensors) are in the sister repo
> **[efficient-ml-learning](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/FAQ.md)**.

---

## Resources

### Q: Which playlist is good for deep learning, including the mathematics?
*Asked 12 Dec 2026*

```mermaid
flowchart LR
    S["1. SEE IT<br/>3Blue1Brown<br/>~3 h"] --> B["2. BUILD IT<br/>Karpathy Zero to Hero<br/>~15 h"]
    B --> P["3. PROVE IT<br/>Prince UDL book +<br/>Strang 18.065 + MML book"]
    P --> A["4. APPLY IT<br/>Stanford CS231n"]
    A --> E["Then: MIT 6.5940<br/>EfficientML.ai"]
    M["Core maths: linear algebra · vector calculus ·<br/>probability · optimisation"] -.-> B
    M -.-> P
```

There is no single playlist that is best at both intuition and mathematics, so combine them in this order:
**see it → build it → prove it → apply it.**

| Step | Resource | Why | Length |
|---|---|---|---|
| 1. See it | **3Blue1Brown, "Neural networks"**: [playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | Visual intuition for neurons, gradient descent and backprop. Chapter 4 is the **backpropagation calculus**. | ~3 h |
| 2. Build it | **Andrej Karpathy, "Neural Networks: Zero to Hero"**: [playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) · [code](https://github.com/karpathy/nn-zero-to-hero) | Builds an autograd engine (micrograd) from scratch, then up to a GPT. You derive every gradient by hand in code. **The single best course here.** | ~15 h |
| 3. Prove it (book) | **Simon Prince, *Understanding Deep Learning*** (MIT Press 2023, free): [udlbook.com](https://udlbook.com) · [GitHub](https://github.com/udlbook/udlbook) | The clearest *mathematical* DL textbook: loss functions from maximum likelihood, backprop with matrices, initialisation, why deep networks generalise. Has Python notebooks. | per chapter |
| 3. Prove it (maths base) | **MIT 18.065, Gilbert Strang, *Matrix Methods in Data Analysis, Signal Processing, and Machine Learning***: [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k) | Linear algebra *for* ML: SVD, low-rank approximation (a compression method!), gradient descent, SGD, backprop and CNN lectures. | 34 lectures |
| 3. Reference | **Deisenroth, Faisal, Ong, *Mathematics for Machine Learning*** (free PDF): [mml-book.com](https://mml-book.com) | Fill gaps: Ch. 2–4 linear algebra, **Ch. 5 vector calculus** (the maths of backprop), Ch. 6 probability, Ch. 7 optimisation. | as needed |
| 4. Apply it | **Stanford CS231n, *Deep Learning for Computer Vision*** (2025): [playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) · [course site](https://cs231n.stanford.edu) | CNNs in depth, the models we prune and quantize. Its assignments (backprop through conv and BatchNorm by hand) are excellent maths practice. | ~18 lectures |
| Then | **MIT 6.5940 EfficientML.ai** (see [which MIT lectures cover efficient ML](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/FAQ.md#q-which-mit-lectures-cover-quantization-and-the-rest-of-efficient-ml)) | Making those networks small and fast: pruning, quantization, TinyML. | |

**The core maths to master** (in order):
1. Linear algebra: matrix multiply as a linear map, rank, eigen-decomposition, SVD.
2. Multivariable calculus: gradients, the Jacobian, the **chain rule for vectors**. Backprop is the chain rule applied efficiently.
3. Probability: likelihood. Cross-entropy loss *is* negative log-likelihood.
4. Optimisation: gradient descent, SGD, momentum, Adam; the Hessian and curvature (used in [pruning §5](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/01-pruning/README.md#5-criteria-which-weights-to-prune)).

**Suggested pace** at ~6 h/week: 3Blue1Brown (1 week) → Karpathy (6–8 weeks), reading Prince chapters 1–7 and 18.065
alongside → CS231n.


### Q: What about MIT 6.191? (and 6.S191?)
*Asked 12 Dec 2026*

```mermaid
flowchart TB
    subgraph SW["Software track: deep learning"]
      direction LR
      s1["6.S191 Intro to DL<br/>(overview bootcamp)"] --> s2[Karpathy / Prince / CS231n] --> s3[6.5940 EfficientML.ai]
    end
    subgraph HW["Hardware track: chips"]
      direction LR
      h1["6.191 Computation Structures<br/>(gates → RISC-V CPU → caches)"] --> h2["6.5930 Hardware for<br/>Deep Learning"] --> h3[accelerator / co-design]
    end
    s3 -.-> X(("Efficient / edge AI<br/>research"))
    h3 -.-> X
```

The two numbers look alike but are completely different courses.

**MIT 6.S191: *Introduction to Deep Learning*** ([introtodeeplearning.com](https://introtodeeplearning.com), with lecture videos on its YouTube channel)
- A fast, broad **bootcamp**: about 10 lectures plus coding labs. It covers foundations, sequence models and transformers, CNNs,
  generative models, reinforcement learning, and guest talks. It is refreshed every year (2025 edition: March–May).
- **Good for:** a quick map of the whole field and hands-on labs.
- **Not good for:** mathematics. It shows the equations but does not derive them.
- **Where it fits:** watch it *before* Karpathy as a 1–2 week overview, or skip it. It does **not** replace Karpathy +
  Prince + Strang for the maths.

**MIT 6.191 (formerly 6.004): *Computation Structures*** ([6191.mit.edu](https://6191.mit.edu) · free videos of the
2017 version on [MIT OCW](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/))
- **Not deep learning: computer architecture from the bottom up.** It starts at transistors, then logic gates,
  combinational and sequential circuits, finite-state machines, RISC-V assembly, a processor you design yourself,
  pipelining, caches, virtual memory and the OS.
- **Very relevant for the hardware side of efficient ML.** It is the foundation for understanding
  [accelerators](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/FAQ.md#q-what-is-an-accelerator-i-hear-the-word-a-lot), the
  [memory hierarchy and roofline](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/FAQ.md#q-explain-the-roofline-model-with-a-diagram), and why data movement costs more than compute.
- **Where it fits:** the first step of a hardware track: 6.191 → MIT 6.5930 *Hardware Architecture for Deep
  Learning* (Sze & Emer) → MIT 6.5940 EfficientML.ai.

| | 6.S191 | 6.191 |
|---|---|---|
| Topic | deep learning (software) | computer architecture (hardware) |
| Depth of maths | light | digital logic, not calculus |
| Use it for | an overview of DL | understanding chips, accelerators, memory |

---

### Q: Does Karpathy's micrograd video cover the mathematics too?
*Asked 18 Dec 2026* · [video](https://www.youtube.com/watch?v=VMj-3S1tku0)

Yes, but **intuitively and one number at a time** (scalars), not with matrices. He builds the maths up from scratch:
the derivative as "nudge the input by a tiny $h$ and see how much the output moves" $(f(x+h) - f(x))/h$; the chain rule
as *local gradient × upstream gradient*; backprop **by hand** through a small expression graph; the derivative of
$\tanh$ ($1 - \tanh^2$); why gradients **add up** when a value is used twice; then he automates all of it (`Value`
class, topological sort) and checks it against PyTorch. No matrix calculus: for the matrix version
($\delta\, a^T$, $W^T\delta$, as in `nn_from_scratch.py`), see his later video *"Building makemore Part 4: Becoming a
Backprop Ninja"* (same playlist), where he backpropagates by hand through tensors.

```mermaid
flowchart LR
    V1["micrograd video:<br/>scalars, chain rule,<br/>local × upstream"] --> P5["P05: my own<br/>Value class"]
    P5 --> MY["nn_from_scratch.py:<br/>same rules as<br/>matrices (δ aᵀ, Wᵀδ)"]
    MY --> V5["makemore Part 4:<br/>backprop through tensors"]
```

### Q: What can I follow for more intuition about matrices?
*Asked 18 Dec 2026* · goes with [00a Linear algebra recap](00a-linear-algebra-recap/README.md)

In this order (intuition first, then rigour, then the deep-learning-specific part):
1. **3Blue1Brown, *Essence of Linear Algebra*** (16 short videos): a matrix as a *transformation of space*, matrix
   multiplication as doing one transformation after another, determinant, inverse, eigenvectors.
   https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab
2. **Immersive Linear Algebra** (free interactive book; drag the figures): http://immersivemath.com/ila/index.html
3. **Gilbert Strang, MIT 18.06SC** (lectures + problem sets; the four ways to multiply matrices, rank, SVD):
   https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/
4. **Parr & Howard, *The Matrix Calculus You Need for Deep Learning***: why $\partial W = \delta a^T$ and $W^T\delta$
   have the shapes they do. https://explained.ai/matrix-calculus/
5. ***Mathematics for Machine Learning*** (Deisenroth et al., free PDF), ch. 2–5: https://mml-book.github.io/

Do [P00a](practice/p00a_linear_algebra/exercise.py) alongside: writing matrix × vector and matrix × matrix by hand is
what makes it stick.

```mermaid
flowchart LR
    A["3B1B Essence of LA<br/>(see it)"] --> B["Immersive LA<br/>(play with it)"] --> C["Strang 18.06<br/>(rigour)"]
    C --> D["Matrix calculus for DL<br/>(backprop shapes)"]
    A -.-> P["P00a: write it<br/>by hand"]
```

### Q: Is there an Andrew Ng course for the mathematics of neural networks?
*Asked 19 Dec 2026, while watching Karpathy video 1*

```mermaid
flowchart LR
    K["Karpathy micrograd<br/>ONE number at a time<br/>(scalars, .grad)"] --> N["Ng, DLS Course 1, weeks 2–4<br/>the SAME maths with matrices<br/>(shapes, dW = dZ·Aᵀ/m)"]
    N --> C["Ng, CS229 lectures 11–12<br/>the full derivation<br/>(university level)"]
```

Yes, two:

| Course | What for me | Where |
|---|---|---|
| **Deep Learning Specialization, Course 1: "Neural Networks and Deep Learning"** (DeepLearning.AI) | The best match. Week 2: logistic regression as a tiny network, derivatives on a computation graph (the same idea as micrograd). Week 3: one hidden layer, **vectorised** forward and backprop, **matrix shapes**. Week 4: deep networks, $dW^{[l]} = \frac{1}{m} dZ^{[l]} A^{[l-1]T}$. | [Coursera](https://www.coursera.org/learn/neural-networks-deep-learning) (auditing is free); the lectures may also be on YouTube: search "DeepLearningAI C1W3" (not checked) |
| **Stanford CS229 (Autumn 2018)**, Lecture 11 "Introduction to Neural Networks" and Lecture 12 "Backprop & Improving Neural Networks" | The full derivation at university level, with the CS229 deep-learning notes | [Stanford Online playlist (via Class Central)](https://classcentral.com/course/youtube-stanford-cs229-machine-learning-full-course-taught-by-andrew-ng-autumn-2018-107761) |

**The intuition lessons specifically** (asked again: "the one where Andrew explains the mathematical intuition"):

| Course | Lessons | Free at |
|---|---|---|
| DLS Course 1, week 2 | "Derivatives", "More Derivative Examples", "Computation Graph", ["Derivatives with a Computation Graph"](https://learn.deeplearning.ai/courses/neural-networks-deep-learning/lesson/rsymv/derivatives-with-a-computation-graph) | learn.deeplearning.ai |
| DLS Course 1, week 3 | ["Backpropagation Intuition (Optional)"](https://learn.deeplearning.ai/courses/neural-networks-deep-learning/lesson/p8ufp/backpropagation-intuition) | learn.deeplearning.ai |
| Machine Learning Specialization, Course 2 "Advanced Learning Algorithms", week 2 (optional) | "What is a derivative?", ["Computation graph"](https://learn.deeplearning.ai/courses/advanced-learning-algorithms/lesson/vu8v5/computation-graph), ["Larger neural network example"](https://learn.deeplearning.ai/courses/advanced-learning-algorithms/lesson/bb8yq/larger-neural-network-example) | learn.deeplearning.ai |

Ng designed these to need **no calculus background**: a derivative is "nudge the input by 0.001, see how much the
output moves", and backprop is walking a computation graph right to left. The same picture as micrograd.

**How it fits with Karpathy:** Karpathy works with **single numbers** (each `Value` has one `.grad`), which makes the
chain rule visible. Ng does the **same maths with whole matrices**, which is how real code (and our
`nn_from_scratch.py`) is written, and it answers shape questions like "why is $W$ (out, in)?". Watch Ng's Course 1
weeks 3–4 **after** Karpathy video 1, not instead of it: the scalar picture first, then the matrix version.

### Q: I want the mathematical *intuition* (libraries do the calls for me). Which YouTube series builds it?
*Asked 19 Dec 2026*

```mermaid
flowchart LR
    C["3B1B Essence of Calculus<br/>ch 1–4: what a derivative IS,<br/>sum / product / chain rule as pictures"] --> M["Karpathy micrograd<br/>the same rules in code<br/>(.grad, local × upstream)"]
    L["3B1B Essence of Linear Algebra<br/>matrix = transformation of space"] --> N["Ng / nn_from_scratch.py<br/>the same in matrices"]
    S["StatQuest Neural Networks<br/>slow, numbers worked by hand"] -.-> M
```

The series is **3Blue1Brown**: intuition through animation, almost no formula-pushing.

| Series | Watch | Gives the intuition for |
|---|---|---|
| **3Blue1Brown, *Essence of Calculus*** ([topic page](https://3blue1brown.com/topics/calculus)) | chapters 1–4, ~1.5 h. Key video: ["Visualizing the chain rule and product rule"](https://3blue1brown.com/lessons/chain-rule-and-product-rule) | what a derivative *is* (a ratio of tiny nudges), why `+` passes the gradient through unchanged, why `*` swaps the other input in, why the chain rule multiplies: exactly the rules micrograd codes |
| **3Blue1Brown, *Essence of Linear Algebra*** | chapters 1–4 (see the matrix entry above) | why a layer is "a matrix transforming space" |
| **3Blue1Brown, *Neural networks* ch 3–4** | already watched; rewatch ch 4 after Karpathy video 1 | backprop calculus for a whole network |
| **StatQuest, *Neural Networks*** (Josh Starmer; [playlist](https://www.classcentral.com/course/youtube-neural-networks-45644)) | "The Chain Rule", "Gradient Descent, Step-by-Step", "Neural Networks Pt. 2: Backpropagation Main Ideas" | the slowest version: every number worked out by hand. Good when one step doesn't click |

**The test of intuition** (better than more videos): before running `backward()`, say each `.grad` out loud from the
rules alone. "`+` copies the gradient, `*` gives each input the *other* input times the gradient, `tanh` multiplies by
$1 - t^2$." If you can, you have the intuition; the library is then just doing what you already know.

### Q: I have *Deep Learning* (Goodfellow et al.) and *The Elements of Statistical Learning* (Hastie et al.) in print. Does that change the strategy?
*Asked 21 Dec 2026*

```mermaid
flowchart LR
    GF1["Goodfellow ch 2–4<br/>linear algebra, probability,<br/>numerical computation"] --> S0["S0 Maths"]
    ESL["ESL 3.2, 4.4, 7.3,<br/>12.1–12.3, 14.5<br/>(second pass)"] --> S12["S1–S2 Classical ML<br/>for quantum ML"]
    C["CS229 notes<br/>(first pass)"] --> S12
    GF2["Goodfellow ch 6<br/>(6.5 backprop)"] --> S3["S3 Neural nets"]
    GF3["Goodfellow ch 7, 8, 9, 11<br/>replaces DLS Course 2"] --> S4["S4 Depth and CNNs"]
    K["Karpathy 7<br/>(book predates transformers)"] --> S4
```

Yes, a little: they become the **maths texts**, but they slot into the plan rather than replacing it. Read the
chapter right before the exercise that uses it, never cover to cover.

| Book | What it is | Where it goes |
|---|---|---|
| **Goodfellow, Bengio, Courville, *Deep Learning*** (2016; free at [deeplearningbook.org](https://www.deeplearningbook.org)) | Part I is the best compact maths-for-DL text there is. Part II is rigorous on backprop, regularisation and optimisation. | **Ch 2–4 now** (linear algebra, probability and information theory, numerical computation), then ch 6 (backprop) in S3, ch 7–9 and 11 in S4. Ch 7–8 replace Ng's DLS Course 2: same topics, fuller derivations. |
| **Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*** (2nd ed.; free at [the authors' page](https://hastie.su.domains/ElemStatLearn/)) | Statistical depth on the classical methods. Dense: it assumes you met the idea once already. | A **second pass** after the CS229 notes, only for the topics quantum ML compares against: 3.2 least squares, 4.4 logistic regression, 7.1–7.3 bias-variance, 12.1–12.3 SVMs and kernels, 14.5.1 PCA. |

**Order for each topic:** CS229 notes (short, derivation-led) → the book section → your exercise. CS229 first because ESL
reads much faster once the idea is familiar.

**What the books don't change:**
- **Exercises stay the core.** A chapter read without its P-exercise fades in weeks.
- **Transformers still come from Karpathy 7.** Goodfellow was written in 2016, before attention took over.
- **Off this path:** Goodfellow Part III, and ESL's trees, boosting and graphical models.

**How to read them for depth:** redo every derivation on paper before reading the book's version, and check one result
numerically in NumPy per section.

### Q: How do I run a Jupyter notebook (for the Karpathy videos)?
*Asked 19 Dec 2026*

```mermaid
flowchart LR
    NB["notebook .ipynb<br/>= a list of cells"] --> C1["cell 1: import math"]
    NB --> C2["cell 2: class Value: ..."]
    NB --> C3["cell 3: a = Value(2.0)"]
    C1 & C2 & C3 -->|"Shift+Enter<br/>runs ONE cell"| K["kernel = one Python process<br/>(the repo's .venv)<br/>keeps every variable in memory"]
    K -->|"output appears<br/>under the cell"| NB
```

A notebook is a file of **cells**. Each cell is run on its own, and all cells share **one running Python process**
(the *kernel*). Variables made in one cell stay in memory for the next, which is why Karpathy can build `Value`
step by step and inspect it after every change.

**In VS Code**
1. Open the repo folder: `File → Open Folder… → ~/Up-Skilling/deep-learning-foundations`.
2. Create the notebook: `File → New File… → Jupyter Notebook`, save it as `02-karpathy-zero-to-hero/01-micrograd/micrograd.ipynb`.
3. Click **Select Kernel** (top right) → **Python Environments** → the one under `.venv` (Python 3.12). Only needed once per notebook.
4. Type in a cell, press **Shift+Enter**: it runs and moves to the next cell. Output appears under the cell.

**In the browser (JupyterLab)**
```bash
cd ~/Up-Skilling/deep-learning-foundations
.venv/bin/jupyter lab          # opens the browser; stop with Ctrl+C in this terminal
```
In the left file panel open `02-karpathy-zero-to-hero/01-micrograd/`, then **File → New → Notebook** (kernel: Python 3).

**Keys worth knowing**

| Key | Does |
|---|---|
| `Shift+Enter` | run the cell, go to the next |
| `Ctrl+Enter` | run the cell, stay on it |
| `Esc` then `A` / `B` | new cell above / below |
| `Esc` then `D D` | delete the cell |
| `Esc` then `M` / `Y` | make the cell Markdown (notes) / code |

**The one trap: order and memory.** The kernel remembers what you *ran*, not what is on screen. If you edit the
`Value` class in cell 2 but don't re-run it, cell 3 still uses the old class. When things behave strangely:
**Restart** the kernel (toolbar), then **Run All** from the top. A notebook that works after "Restart + Run All" is
a correct notebook.

**Notebook or `.py` file?** A notebook is for exploring step by step, like the videos. Once a piece works (the
finished `Value` class), copy it into a `.py` file you can import and test, as in the practice exercises.

## Maths foundations

### Q: Under what conditions are a matrix and its transpose equal?
*Asked 21 Dec 2026* · Goodfellow *Deep Learning* §2.3 and §2.7 · [00a linear algebra recap](00a-linear-algebra-recap/README.md)

![symmetric matrices](faq/figures/symmetric.png)

**When A = Aᵀ, A is called *symmetric*.** Two conditions, both needed:

1. **A is square (n × n).** Transposing turns m × n into n × m, so the two can only be equal if m = n.
2. **a_ij = a_ji for every i, j.** Each entry equals its mirror image across the main diagonal. The diagonal itself
   can be anything, because a_ii mirrors onto itself.

Examples: every diagonal matrix (including I); [[3, 1], [1, 2]] is symmetric; [[1, 2], [3, 4]] is not (2 ≠ 3).

**Symmetric matrices you will meet constantly:**
- **AᵀA and AAᵀ, for any A, even non-square:** (AᵀA)ᵀ = Aᵀ(Aᵀ)ᵀ = AᵀA. This is how XᵀX appears in least squares.
- **Covariance matrices:** Cov(xᵢ, xⱼ) = Cov(xⱼ, xᵢ). PCA works on one.
- **Hessians:** ∂²f/∂wᵢ∂wⱼ = ∂²f/∂wⱼ∂wᵢ, for smooth f.
- **Kernel matrices:** K_ij = k(xᵢ, xⱼ) = k(xⱼ, xᵢ). Used by SVMs and quantum kernels.
- **A + Aᵀ is always symmetric.** Any square A splits into a symmetric part ½(A + Aᵀ) plus a skew-symmetric part ½(A − Aᵀ).

**Not automatically symmetric:** the product AB of two symmetric matrices. (AB)ᵀ = BᵀAᵀ = BA, so AB is
symmetric only if A and B commute (AB = BA).

**Why it matters, the spectral theorem:** a real symmetric matrix has **real eigenvalues** and **perpendicular
eigenvectors**, so it factors as A = QΛQᵀ with Q orthogonal. Geometrically (right panel), it stretches space along
perpendicular axes, with no rotation mixed in. That is exactly why PCA's principal axes come out perpendicular.

**The quantum version:** with complex entries, the matching condition is A = A† (conjugate transpose), called
*Hermitian*. Measurable quantities in quantum mechanics are Hermitian, which is why they have real eigenvalues:
measurement results are real numbers. This is chapter 00e, before S2.

**Check it yourself in NumPy:**
```python
A = np.random.randn(5, 3)
np.allclose(A.T @ A, (A.T @ A).T)          # True, for any A
lam, Q = np.linalg.eigh(np.array([[3., 1.], [1., 2.]]))
lam, Q.T @ Q                                # real eigenvalues; QᵀQ = I (perpendicular)
```

### Q: Are the dot product and the element-wise product the same?
*Asked 21 Dec 2026* · Goodfellow *Deep Learning* §2.1–2.2 · [00a linear algebra recap](00a-linear-algebra-recap/README.md)

![dot vs element-wise](faq/figures/dot_vs_elementwise.png)

**No. They do the same multiplications, but give different outputs.**

| | Element-wise (Hadamard) product | Dot product |
|---|---|---|
| Written | u ⊙ v | u · v = uᵀv |
| Result | a **vector**, the same shape as u and v | **one number** (a scalar) |
| u = [1, 2, 3], v = [4, 5, 6] | [4, 10, 18] | 4 + 10 + 18 = **32** |
| NumPy | `u * v` | `u @ v` or `np.dot(u, v)` |

The link between them: **u · v = sum(u ⊙ v)**. The dot product is the element-wise product, then a sum.

**For matrices:**
- **A ⊙ B (`A * B`) multiplies cell by cell.** It needs the same shapes.
- **A @ B is a grid of dot products:** entry (i, j) = (row i of A) · (column j of B). It needs inner sizes to match, (m × n)(n × p).
- For A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]]: A @ B = [[19, 22], [43, 50]], but A ⊙ B = [[5, 12], [21, 32]].

**What the dot product means:** u · v = ‖u‖ ‖v‖ cos θ. It measures how aligned two vectors are: zero when they
are perpendicular, largest when they point the same way. A neuron's z = w · x + b is exactly this: how well the input
lines up with the pattern in w. The element-wise product has no such meaning; it just scales each entry.

**Where each shows up in a network:**
- **Forward pass:** Z = WX + b is matrix multiplication (dot products).
- **Backprop through an activation:** dZ = dA ⊙ g′(Z) is element-wise, because each unit's activation depends only
  on its own z.
- **Masks** (pruning, dropout): W ⊙ M, element-wise.

**The NumPy trap:** `*` with mismatched shapes doesn't fail. It broadcasts: (3, 1) * (1, 3) silently becomes (3, 3).
When you mean a dot product, use `@`, and assert the shape you expect.

**The quantum version:** for complex vectors, the inner product conjugates the first one: ⟨u|v⟩ = Σ uᵢ* vᵢ, so that
⟨v|v⟩ = ‖v‖² is real and non-negative. In NumPy that's `np.vdot(u, v)`. Covered in 00e.

**Worked example with symbols** (asked next): A = [[a1, b1, c1], [a2, b2, c2], [a3, b3, c3]],
B = [[x1, y1, z1], [x2, y2, z2], [x3, y3, z3]].

```
A ⊙ B = | a1·x1  b1·y1  c1·z1 |        each cell times the cell in the same place
        | a2·x2  b2·y2  c2·z2 |
        | a3·x3  b3·y3  c3·z3 |

A @ B = | a1x1+b1x2+c1x3   a1y1+b1y2+c1y3   a1z1+b1z2+c1z3 |    entry (i, j) = row i of A · column j of B
        | a2x1+b2x2+c2x3   a2y1+b2y2+c2y3   a2z1+b2z2+c2z3 |
        | a3x1+b3x2+c3x3   a3y1+b3y2+c3y3   a3z1+b3z2+c3z3 |
```

Each entry of A ⊙ B is **one** product; each entry of A @ B is a **sum of three** (n multiplications per entry, so
n³ = 27 in all, versus 9 for ⊙). A third product, the **Frobenius inner product** ⟨A, B⟩ = Σ (A ⊙ B) = a1x1 + b1y1 + … + c3z3,
treats the matrices as two 9-long vectors and gives one number. It equals trace(AᵀB). Checked with SymPy.

### Q: Do both the element-wise and the matrix product need shapes (m × n)(n × p), with n in common?
*Asked 21 Dec 2026*

```mermaid
flowchart LR
    subgraph EW["Element-wise A ⊙ B"]
        e1["A: m × n"] --- e2["B: m × n<br/>(SAME shape)"] --> e3["result: m × n"]
    end
    subgraph MM["Matrix product A @ B"]
        m1["A: m × n"] --- m2["B: n × p<br/>(inner sizes match)"] --> m3["result: m × p"]
    end
```

**No. Only the matrix product has that rule.**

| | Element-wise A ⊙ B (`*`) | Matrix product A @ B |
|---|---|---|
| Shapes needed | **identical**: (m × n) and (m × n) | **inner sizes equal**: (m × **n**) and (**n** × p) |
| Result shape | m × n | m × p (the outer sizes) |
| Why | each cell needs a partner in the same position | row i of A (length n) is dotted with column j of B (length n) |
| 2 × 3 with 2 × 3 | ✓ gives 2 × 3 | ✗ inner sizes 3 ≠ 2 |
| 2 × 3 with 3 × 4 | ✗ no partner for most cells | ✓ gives 2 × 4 |
| Vector dot u · v | | both length n, read as (1 × n)(n × 1) → 1 × 1 |

**Square matrices (n × n) satisfy both rules**, which is why the 3 × 3 example above worked both ways. That's a
coincidence of the square shape, not a shared rule.

**One NumPy exception:** `*` also accepts shapes that *broadcast*, where a size-1 dimension is stretched to match:
(2 × 3) * (1 × 3) works and gives 2 × 3. That is how `+ b` adds one bias column to every example in Z = WX + b. It is
also the trap from the entry above.

**Quick shape check for a layer:** W is (n_out × n_in), X is (n_in × m), so WX is (n_out × m). The inner n_in cancels.

### Q: How do I find the inverse of a matrix, and what cases are there?
*Asked 21 Dec 2026* · Goodfellow *Deep Learning* §2.3, §2.9 (pseudo-inverse) · [00a linear algebra recap](00a-linear-algebra-recap/README.md)

![matrix inverse](faq/figures/inverse.png)

**What it is:** A⁻¹ is the matrix that undoes A: **A⁻¹A = AA⁻¹ = I**. If y = Ax, then x = A⁻¹y. The figure shows A
as a map of the plane. When A keeps the plane 2-D, it can be undone. When it flattens the plane onto a line, two inputs
land on the same output, and nothing can tell them apart again.

**When it exists.** For a **square** n × n matrix these all mean the same thing:
- det A ≠ 0
- rank A = n (columns linearly independent)
- Ax = 0 only for x = 0
- no eigenvalue is 0

If one fails, A is **singular** and has no inverse. When it exists, it is unique.

**How to find it**

1. **2 × 2 formula:** swap the diagonal, negate the off-diagonal, divide by the determinant.
   ```
   A = | a  b |      A⁻¹ = 1/(ad − bc) · |  d  −b |
       | c  d |                          | −c   a |

   A = | 4  7 |      det = 4·6 − 7·2 = 10      A⁻¹ = |  0.6  −0.7 |
       | 2  6 |                                     | −0.2   0.4 |
   ```

2. **Gauss–Jordan (any size, the one to know by hand):** write [A | I], use row operations until the left side is I.
   The right side is then A⁻¹. Example, A = [[2,1,1],[1,3,2],[1,0,0]]:
   ```
   start          | 2 1 1 | 1 0 0 |
                  | 1 3 2 | 0 1 0 |
                  | 1 0 0 | 0 0 1 |
   swap R1, R3    | 1 0 0 | 0 0 1 |
                  | 1 3 2 | 0 1 0 |
                  | 2 1 1 | 1 0 0 |
   R2 −= R1       | 0 3 2 | 0 1 −1 |
   R3 −= 2·R1     | 0 1 1 | 1 0 −2 |
   swap R2, R3    | 0 1 1 | 1 0 −2 |
                  | 0 3 2 | 0 1 −1 |
   R3 −= 3·R2     | 0 0 −1 | −3 1 5 |
   R3 ×= −1       | 0 0 1 | 3 −1 −5 |
   R2 −= R3       | 0 1 0 | −2 1 3 |

   A⁻¹ = |  0  0  1 |
         | −2  1  3 |
         |  3 −1 −5 |
   ```
   Check: A @ A⁻¹ = I. If a row of zeros appears on the left, A is singular.

3. **Cofactors (adjugate):** A⁻¹ = adj(A) / det A. Fine for 2 × 2 and 3 × 3 on paper; far too slow beyond that.

4. **From a decomposition:** if A = QΛQᵀ (symmetric), then A⁻¹ = QΛ⁻¹Qᵀ: just take 1/λ of each eigenvalue.
   With the SVD A = UΣVᵀ, A⁻¹ = VΣ⁻¹Uᵀ.

**Cases where the inverse is easy**

| Matrix | Inverse |
|---|---|
| Diagonal | 1 / each diagonal entry |
| Orthogonal (QᵀQ = I: rotations, reflections) | Qᵀ |
| Unitary (complex, U†U = I: **every quantum gate**) | U†: undoing a gate is its conjugate transpose |
| Product AB | B⁻¹A⁻¹ (reverse order) |
| Transpose Aᵀ | (A⁻¹)ᵀ |

**Cases where there is no ordinary inverse**

| Case | What you can still use |
|---|---|
| **Singular square** (det = 0) | No inverse. The **pseudo-inverse** A⁺ still gives the best answer in the least-squares sense. |
| **Tall** m × n, m > n, independent columns (more equations than unknowns) | **Left inverse** (AᵀA)⁻¹Aᵀ: it satisfies L·A = I, but A·L ≠ I. This is the least-squares solution, the normal equations of linear regression. |
| **Wide** m × n, m < n, independent rows (fewer equations than unknowns) | **Right inverse** Aᵀ(AAᵀ)⁻¹: A·R = I. It picks the smallest of the many exact solutions. |
| **Any matrix** | **Moore–Penrose pseudo-inverse** A⁺ = VΣ⁺Uᵀ from the SVD: invert the non-zero singular values, leave zeros as zeros. It equals A⁻¹ when A is invertible, and the left or right inverse in those cases. `np.linalg.pinv`. |
| **Nearly singular** (det tiny, condition number huge) | Exists on paper, but useless in practice. [[1,2],[2,4.001]] has condition number ≈ 25,000 and inverse entries around 4000, so tiny input noise is amplified enormously. |

**In code, rarely compute the inverse itself.** To solve Ax = b, use `np.linalg.solve(A, b)`. It is faster and more
accurate than `np.linalg.inv(A) @ b`. Use `inv` when you really need the matrix, `pinv` for non-square or singular cases,
and `np.linalg.cond(A)` to see whether the answer can be trusted.

### Q: Why and how are the inverse, determinant, eigenvectors and eigenvalues important for us?
*Asked 21 Dec 2026* · Goodfellow *Deep Learning* §2.3, 2.7–2.12, 4.3 · [00a linear algebra recap](00a-linear-algebra-recap/README.md)

![why eigen-things matter](faq/figures/why_eigen.png)

```mermaid
flowchart LR
    INV["Inverse"] --> I1["S1 linear regression:<br/>θ = (XᵀX)⁻¹Xᵀy"]
    INV --> I2["S5 GPTQ / Optimal Brain Surgeon:<br/>inverse Hessian"]
    INV --> I3["S2, S6 quantum gates:<br/>U⁻¹ = U†"]
    DET["Determinant"] --> D1["is it invertible? (det ≠ 0)<br/>volume scaling, Gaussian density"]
    EIG["Eigenvalues /<br/>eigenvectors"] --> E1["S2 PCA:<br/>features → qubits"]
    EIG --> E2["S1–S4 training:<br/>learning-rate limit, conditioning"]
    EIG --> E3["S3–S4 exploding /<br/>vanishing gradients"]
    EIG --> E4["S2 measurement outcomes,<br/>S6 QEC syndromes"]
    SVD["SVD (eigen for any matrix)"] --> S1["S5 low-rank compression,<br/>S7 tensor trains"]
```

**Short answer:** you will rarely compute them by hand, but they explain *why* things work or break: why PCA
finds the right axes, why training diverges, why a matrix can be compressed, and what a quantum measurement returns.

**Inverse: undoing a linear map**
- **Linear regression (S1):** the closed-form answer is θ = (XᵀX)⁻¹Xᵀy (the normal equations, CS229).
- **Ridge regression (S2):** θ = (XᵀX + λI)⁻¹Xᵀy. Adding λI pushes every eigenvalue up by λ, so a singular XᵀX becomes
  invertible. Regularisation literally repairs a non-invertible matrix.
- **Logistic regression by Newton's method (ESL 4.4):** each step multiplies the gradient by the inverse Hessian.
- **Efficient ML (S5):** Optimal Brain Surgeon pruning and GPTQ quantization use the inverse Hessian to decide how to
  adjust the remaining weights after removing or rounding one.
- **Quantum (S2, S6):** every gate U is unitary, so U⁻¹ = U†. Quantum computation is reversible by construction.

**Determinant: how much a map scales volume**
- **det = 0 means singular:** the map flattens space and loses information (the inverse entry's figure). This is its
  main use for us, as a yes/no test of invertibility.
- **Probability:** the Gaussian density has |Σ|^(−½) in it, to keep the total probability 1 (GDA in CS229).
- **Normalising flows:** the change-of-variables formula needs log |det J|.
- You will compute determinants rarely; libraries test invertibility through rank or the condition number instead.

**Eigenvectors and eigenvalues: the directions a matrix only stretches, and by how much (Av = λv)**
- **PCA (S2, M01):** eigenvectors of the covariance matrix are the directions of most variance; eigenvalues are how
  much variance each carries (left panel: one direction holds 94%). This is how 30 breast-cancer features become 2–4
  numbers, one per qubit.
- **Training speed and stability (S1–S4):** the Hessian's eigenvalues are the curvature in each direction. Gradient
  descent is only stable if lr < 2/λmax (right panel: λmax = 10, so 0.15 converges and 0.21 diverges). The ratio
  λmax/λmin, the **condition number**, is why training zigzags; feature scaling, BatchNorm and Adam all reduce it.
- **Saddle points:** a point with both positive and negative Hessian eigenvalues is a saddle, not a minimum. Most
  critical points in deep networks are saddles.
- **Exploding and vanishing gradients (S3–S4):** backprop multiplies by weight matrices layer after layer. Singular
  values above 1 compound and explode; below 1 they shrink to nothing. Good initialisation keeps them near 1.
- **Quantum measurement (S2):** an observable is a Hermitian matrix. Its **eigenvalues are the only possible measurement
  results**, and the state collapses onto the matching eigenvector. ⟨Z⟩ in the quantum classifier is built from Z's
  eigenvalues ±1.
- **Quantum error correction (S6, the flagship):** code states are +1 eigenvectors of the stabiliser operators. A syndrome
  measurement asks "eigenvalue +1 or −1?" for each stabiliser; a −1 flags an error. Your neural decoder reads these.

**SVD: the eigen-decomposition for any matrix (A = UΣVᵀ)**
- **Compression (S5):** keep the largest singular values and drop the rest. A rank-r approximation of an m × n layer
  needs r(m + n) numbers instead of mn. This is low-rank factorisation and LoRA.
- **Tensor networks (S7):** matrix product states and tensor trains are built by repeated SVD and truncation (I7).
- **Pseudo-inverse:** A⁺ = VΣ⁺Uᵀ, from the inverse entry above.

**How to learn them for this path:** for each one, know the definition, the geometric picture (stretch, squash,
volume), and one place it shows up in your own code. Goodfellow ch 2 covers all of them in about 25 pages.

---

## Neural network basics

*Questions after 3Blue1Brown Chapter 1. Full answers with maths, figures and the experiment code are in the
[study guide discussion](01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-1). Numbers below are measured on MNIST.*

### Q: How do we decide the number of neurons and layers? Is accuracy related to it?
*Asked 12 Dec 2026*

![width and depth](01-3blue1brown-neural-networks/figures/q1_width_depth.png)

There is no formula. Theory says *one* wide-enough hidden layer can approximate any function (universal approximation),
and depth makes some functions exponentially cheaper. In practice the size is set by task complexity, the amount of data
(too many parameters → overfitting), the budget (memory, latency, energy: decisive on an MCU), proven starting
architectures, and search (grid / random search, NAS). Measured: 1 hidden layer with 2 → 16 → 128 → 512 neurons gives
56.7% → 92.7% → 96.4% → 97.5% (diminishing returns). Going from 2 to 6 layers of 16 gave *no* gain (92.4% → 89.6%) on this easy task.

### Q: What do layers and neurons represent? What does an activation value mean?
*Asked 12 Dec 2026*

![representations](01-3blue1brown-neural-networks/figures/q2_representations.png)

A **neuron is a feature detector**: its weights define a pattern, and its **activation (0–1) is how strongly that pattern
is present in the current input**. A **layer is a new description of the input**: 784 pixel values → 16 feature
strengths → 10 digit scores. Activations are **computed, never chosen**: they change with every input. What training
chooses are the weights and biases.

### Q: How does one layer affect the next?
*Asked 12 Dec 2026*

![weighted vote](faq/figures/weighted_vote.png)

Each neuron takes a **weighted vote** of all neurons in the previous layer: $a_j = \sigma(\sum_k w_{jk} a_k + b_j)$.
A positive weight excites, a negative weight inhibits, and the size is the strength. Features flow forward; during
training the blame for errors flows backward. Across layers the sensitivities multiply, which is why gradients can vanish.

### Q: Are weights like radio knobs we tune to find the station?
*Asked 12 Dec 2026*

![knobs and gradient](faq/figures/knobs_gradient.png)

Yes for **weights and biases** (13,002 knobs); no for **activations**, which are the *sound*, produced by the knobs plus the
input. The differences: all knobs are tuned together, one setting must work for all 60,000 images, and trying settings
is impossible ($10^{13002}$ combinations). The **gradient** tells every knob at once which way to turn, for the cost of
about one forward plus one backward pass.

### Q: How do we choose the weights? Are they random?
*Asked 12 Dec 2026*

![initialisation](01-3blue1brown-neural-networks/figures/q5_initialisation.png)

They **start random, at a carefully derived scale**, then training sets them. All-zero start: the neurons stay identical
forever (symmetry), giving 24.2%. Tiny start: 20.9%. Too large: 89.2%. **Scaled $\mathcal{N}(0, 1/n_{in})$ (Xavier): 93.7%.**
The scale comes from $\operatorname{Var}(z) = n\operatorname{Var}(w)\,\mathbb{E}[a^2]$, chosen so signals keep the same size in
every layer ($2/n_{in}$, called He initialisation, for ReLU).

### Q: Why sigmoid, and why did we move to ReLU? Is it hit and trial?
*Asked 12 Dec 2026*

![vanishing gradient](01-3blue1brown-neural-networks/figures/q6_vanishing_gradient.png)

Some nonlinearity is required: without it the layers collapse into one linear map (measured 92.1% ≈ linear 91.8%).
The sigmoid was chosen for reasons: it is a smooth version of the on/off step (so it is differentiable), it saturates like
a neuron's firing rate, and it can be read as a probability. But its slope is at most 0.25, and backprop multiplies
slopes layer by layer. In a 10-layer net the first layer's gradient was **10⁸× smaller** than the last, and it learned
nothing (11.3%). ReLU's slope is exactly 1 when active, so the same network reaches 95.5%. It is also cheaper (a single
comparison, no $e^x$) and int8-friendly. This was analysed mathematically, then confirmed by experiment: not trial and error.

### Q: Why do we need a bias? Is it the same for every neuron?
*Asked 12 Dec 2026*

![bias](01-3blue1brown-neural-networks/figures/q7_bias.png)

The bias is the neuron's **threshold**: it fires when $\sum w a > -b$, so the bias shifts the decision boundary away from
the origin. A single neuron cannot learn "fire when x > 3" without one. **Every neuron has its own learned bias** (42 in
the video's network). On MNIST, removing them barely mattered (90.46% vs 90.41%) because other neurons compensate, but
they cost almost nothing, so they are kept. They are dropped only when BatchNorm follows, because its shift does the same job.

### Q: Is deep learning just hit and trial?
*Asked 12 Dec 2026*

```mermaid
flowchart LR
    T["THEORY<br/>chain rule, variance,<br/>approximation theorems"] --> H["HYPOTHESIS<br/>e.g. 'sigmoid gradients<br/>vanish in deep nets'"]
    H --> E["CONTROLLED EXPERIMENT<br/>change ONE thing"]
    E --> M["MEASURE<br/>accuracy, gradients,<br/>latency"]
    M -->|explains / confirms| T
    M -->|surprise: new open question| H
```

No. It is an **experimental science guided by mathematics**, like embedded engineering (datasheet theory plus bench
measurement). Backprop, weight-init scaling, the need for nonlinearity and ReLU's advantage are **derived**. Universal
approximation is **proved**. Architecture size, learning rates and why huge networks generalise are still mostly
**empirical**, but studied systematically (controlled experiments, hyperparameter search, scaling laws that predicted
GPT-4's loss from models trained with 10,000× less compute).

---

## Learning and gradient descent

*Questions after 3Blue1Brown Chapter 2. Full answers with derivations and experiment code: [study guide](01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-2).*

### Q: Is minimising the cost the final goal? Do we need the global minimum? How does gradient descent work in n dimensions? How are overfitting and underfitting handled?
*Asked 13 Dec 2026*

![saddle](01-3blue1brown-neural-networks/figures/q2a_saddle.png)

- **The cost is a stand-in.** The real goal is doing well on *unseen* data. The lowest training cost can even be the worst
  answer (memorising).
- **The global minimum is not needed.** In $n$ dimensions a flat point is a minimum only if the cost curves up in *all* $n$
  directions (probability about $2^{-n}$, i.e. 1 in $10^{3914}$ for 13,002 knobs). Most flat points are **saddles**, which
  descent can leave; SGD's noise helps (149 → 55 steps to escape in our test). Training the same network from 8 random
  starts gave 8 *different* weight vectors (far apart, with a hill between them) but **93.20% ± 0.24%**, practically identical.
- **n dimensions:** the same rule with vectors, $w \leftarrow w - \eta\nabla C$. $-\nabla C$ is the steepest way down (Cauchy–Schwarz).
  Each step lowers the cost if $\eta < 2/\lambda_{max}$, where $\lambda_{max}$ is the steepest curvature (measured: 0.39
  converges, 0.41 diverges when the limit is 0.4).
- **Underfitting** (training and test error both high) → bigger model, train longer. **Overfitting** (training ≪ test
  error) → more data, augmentation, weight decay, dropout, early stopping on a validation set. Measured: without
  regularisation the test cost rose 0.42 → 0.72 while the training cost hit 0.00003; with weight decay it stayed at 0.40.

![overfitting](01-3blue1brown-neural-networks/figures/q2d_polynomial.png)

### Q: What does gradient descent correspond to in the brain? Does the brain minimise a cost?
*Asked 13 Dec 2026*

![feedback alignment](01-3blue1brown-neural-networks/figures/q2e_feedback_alignment.png)

Weights correspond to **synapse strengths**, and learning to **synaptic plasticity**. Whether the brain does backprop is
**an open question**: backprop needs errors sent back through the *same* weights (the "weight transport problem"), a
non-local error signal and separate forward/backward phases. The brain does show error-driven learning: dopamine signals
*reward prediction error* (Schultz 1997), and **predictive coding** theories say the brain minimises prediction error.
Our test of **feedback alignment** (errors sent back through *random* fixed wiring, which is more brain-like) reached
**92.5%** vs backprop's 97.2%; with no error reaching the hidden layers, only 62.1%. So exact backprop is not required.
In artificial networks we need gradient descent because nothing else can tune 13,002+ knobs efficiently.

### Q: Is this cost minimisation what we call "learning"?
*Asked 13 Dec 2026*

```mermaid
flowchart LR
    D["training data"] --> O["OPTIMISATION<br/>small training cost"]
    O --> G{"small cost on NEW data too?"}
    G -- yes --> L["LEARNING ✓"]
    G -- no --> M["MEMORISING ✗"]
```

Almost: **learning = optimisation + generalisation.** Training minimises the average cost on the training set (empirical
risk $\hat R$). Learning means the cost on *all possible* data (true risk $R$) is also small. Our experiments split the two
apart: with **random labels** the training cost went to ~0 while test accuracy stayed at 10.6% (minimisation *without*
learning), and when overfitting, the training cost fell while the test cost rose. Cost minimisation is the *mechanism*;
learning is confirmed only on data the model never saw.

### Q: Which dataset can I use to code logistic regression myself?
*Asked 20 Dec 2026, during Andrew Ng's DLS Course 1, Week 2. Exercise: [P02c](practice/p02c_logistic_regression/exercise.py). The quantum version of the same model: [efficient-ml FAQ](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/FAQ.md#q-if-logistic-regression-were-implemented-in-quantum-ml-what-would-change)*

```mermaid
flowchart LR
    X["x: one example<br/>(n_x features)"] --> Z["z = wᵀx + b"]
    Z --> A["a = σ(z)<br/>= P(y = 1 | x)"]
    A --> L["L = −[y log a + (1−y) log(1−a)]"]
    L -. "chain rule: dL/dz = a − y" .-> G["dw = x (a − y)<br/>db = a − y"]
    G -. "w ← w − α dw" .-> Z
```

**Logistic regression is one neuron**: a weighted sum, a sigmoid, and the cross-entropy cost. Gradient descent on
it is exactly what Ng's Week 2 builds. Three datasets, in increasing size, each answering a different question:

| Dataset | Examples | Features | Why this one | My solution reached |
|---|---|---|---|---|
| **Toy 2-D clouds** (generated) | 400 | 2 | You can **see** the model: the boundary $w^Tx + b = 0$ is a straight line | ~96% |
| **Breast Cancer Wisconsin** (bundled with scikit-learn, no download) | 569 | 30 real measurements | A real tabular problem; teaches **standardizing** (raw features run from 0.001 to ~4,000) | ~96% |
| **MNIST 3 vs 5** (already in `data/`) | 11,552 train | 784 pixels | The same shape as Ng's cat / non-cat: a flattened image in, one probability out. The 784 learned weights can be **drawn as an image** | ~95% |

P02c has the TODOs (`sigmoid`, `standardize`, `initialize_with_zeros`, `propagate`, `optimize`, `predict`, Ng's
names) and a checker that compares my `dw`, `db` with finite differences, trains on all three datasets, and draws
`my_logreg.png`.

**The derivation to do on paper first** (one example): with $a = \sigma(z)$ and $\sigma'(z) = a(1-a)$,

$$\frac{\partial L}{\partial a} = -\frac{y}{a} + \frac{1-y}{1-a} = \frac{a-y}{a(1-a)}, \qquad
\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a}\cdot a(1-a) = a - y.$$

Everything cancels: the error is simply *prediction minus label*. Since $z = w^Tx + b$, $\;\partial L/\partial w = x\,(a-y)$
and $\partial L/\partial b = a - y$. For $m$ examples stacked as columns of $X$: $dw = \frac{1}{m}X(A-Y)^T$,
$db = \frac{1}{m}\sum(A-Y)$. This $a - y$ is also why cross-entropy, not squared error, is paired with a sigmoid:
with squared error an extra factor $a(1-a)$ stays, and it goes to 0 when the neuron is confidently wrong.

### Q: What is the difference between gradient descent, batch, stochastic and mini-batch gradient descent? Why do we need so many types?
*Asked 24 Dec 2026* · CS229 Lecture 2 · Goodfellow §5.9, §8.1.3 · Ng DLS Course 2 week 2

![gradient descent variants](faq/figures/gd_variants.png)

**They are one algorithm. The only difference is how many training examples B are used to estimate the gradient
before each step.** Every variant does the same update, θ ← θ − α · ĝ, where

```
ĝ = (1/B) · Σ over the B chosen examples of ∇ loss(example)
```

| Name | B (examples per step) | Steps per epoch (m examples) | Gradient |
|---|---|---|---|
| **Gradient descent = batch gradient descent** (two names, same thing) | all m | 1 | exact |
| **Stochastic gradient descent (SGD)** | 1, picked at random | m | very noisy estimate |
| **Mini-batch gradient descent** | between, typically 32–256 | m / B | slightly noisy estimate |

So "gradient descent" and "batch gradient descent" are not two types. "Batch" just says *the whole batch*, i.e. all
the data. And in practice, what PyTorch calls `torch.optim.SGD` is almost always used with mini-batches.

**Why the noise is not a bug:** the mini-batch gradient is an *unbiased* estimate of the true gradient (correct on
average), and its noise shrinks like 1/√B. B = 32 already gives a gradient that points roughly the right way, at 1/60
of the cost of using all 2000 examples in the figure.

**Why we need more than one: it is a trade-off between four things**

1. **Accuracy of each step vs number of steps.** Batch GD takes one perfect step per pass over the data. SGD takes m
   rough steps in the same compute. Early in training, many rough steps beat one perfect step (right panel: after one
   epoch, batch GD has moved once; SGD and mini-batch are already near the minimum).
2. **Settling down.** SGD's noise never goes away: with a fixed learning rate it keeps jittering around the minimum
   (red line, above the floor). Mini-batch noise is small enough to settle. Batch GD is perfectly smooth but slow.
3. **Hardware efficiency.** Computers process examples much faster in groups (vectorised matrix multiplies). Measured
   on this Mac in NumPy, one 256 × 784 layer forward costs **16.6 µs per example with B = 1, 3.7 µs with B = 32 and
   2.3 µs with B = 256**. SGD wastes that; mini-batch uses it. This is the main reason mini-batch is the default.
4. **Memory.** Batch GD needs all m examples' activations at once. That's impossible for 60,000 MNIST images on a
   small GPU, and far beyond the ESP32's 512 KB of SRAM. On-device training (the "256 KB" paper) uses B = 1 or tiny
   batches for this reason.

A fifth effect, still studied: **the noise can help.** It shakes the parameters out of saddle points and sharp
minima, and small-batch training often generalises slightly better.

**Which to use, on this path:**
- **P02c (≤ 1000 examples, fits in memory):** batch GD. Simplest, and the cost curve is smooth, which makes bugs easy to spot.
- **MNIST and everything bigger (S3 onwards):** mini-batch, B = 32–256, shuffling every epoch.
- **Training on the ESP32 itself:** B = 1 or very small, because of memory.
- **Quantum (S2):** a quantum gradient estimated from a finite number of *shots* is also noisy and unbiased. Training
  a variational circuit with few shots is stochastic gradient descent in disguise; more shots play the role of a larger B.

**Two terms to keep straight:** an **iteration** (or step) is one update; an **epoch** is one full pass over the
training data. Batch GD: 1 iteration per epoch. Mini-batch with B = 32 on 2000 examples: 63 iterations per epoch.

---

## Backpropagation

*Questions after 3Blue1Brown Chapter 3. Full answers with derivations and experiment code: [study guide](01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-3).*

### Q: Does the cost value tell how sensitive it is to each weight and bias? What is the significance of the cost function?
*Asked 13 Dec 2026*

![cost vs gradient](01-3blue1brown-neural-networks/figures/q3a_cost_vs_gradient.png)

No. The **cost value** (one number) says *how wrong* the network is. The **gradient** (13,002 numbers) says *how
sensitive* the cost is to each knob. The same cost can have a steep or a flat slope. Measured: nudging the most
sensitive weight by 0.05 changed the cost by +0.000125 (gradient predicted +0.000123); a weight from an always-black pixel
changed it by 0. The cost function matters because it **defines the goal**, must be **smooth** (accuracy has zero
gradient almost everywhere), and its **shape decides how hard each mistake pushes**. Cross-entropy pushes hard on
confidently wrong outputs, where squared error barely pushes. On this small network the difference was small (94.48% vs 94.15%).

### Q: Is backpropagation just an iterative cost-minimisation loop?
*Asked 13 Dec 2026*

```mermaid
flowchart LR
    A["mini-batch"] --> F["forward pass"]
    F --> B["BACKPROP<br/>computes the gradient"]
    B --> U["GRADIENT DESCENT<br/>w ← w − η∇C"]
    U --> A
```

No. **Backprop computes the gradient; gradient descent is the loop.** Backprop is one backward pass of the chain rule,
run inside every step. Its value is speed. Measured on 1,000 images: backprop 0.70 ms vs nudging each of the 13,002 knobs
15.3 s (**21,886× faster**, same numbers to $6\times10^{-10}$), i.e. 1.3 s per epoch instead of 8 hours.

### Q: We have three levers, b, W and a. How does each act? Is there a set relationship?
*Asked 13 Dec 2026*

![levers](01-3blue1brown-neural-networks/figures/q3c_levers.png)

Yes, an exact one. With $\delta_j = \partial C/\partial z_j$: $\;\partial C/\partial b_j = \delta_j$,
$\;\partial C/\partial w_{jk} = a_k\,\delta_j$, $\;\partial C/\partial a_k = \sum_j w_{jk}\delta_j$. **Weight gradient =
input activation × bias gradient** (verified: difference exactly 0 over 12,544 weights). The bias always acts; a weight
acts only as much as its input is active (weights from dark pixels never change: "fire together, wire together"). The
activation is not a knob: its request is passed *back* to the previous layer's weights and biases, which is what
"back-propagation" means.

### Q: Is a weight how strongly the previous neuron relates to this one? Is a bias a threshold to cross?
*Asked 13 Dec 2026*

![weight and bias](01-3blue1brown-neural-networks/figures/q3d_weight_bias_meaning.png)

Yes to both, with a caveat. **Weight** = signed strength of the connection (positive excites, negative inhibits).
Measured: weights vs actual co-variation of the two neurons, r = 0.87, related but not identical, because a weight is the
influence *given all the other inputs*. **Bias** = minus the threshold: the neuron fires when $\sum w a > -b$. For one
layer-2 neuron ($b = +0.63$) that happened for 39.6% of test images. Positive bias = easy to switch on; negative bias =
needs strong evidence.

### Q: What is a mini-batch and why does it matter? Is it just parallelism? What is SGD?
*Asked 13 Dec 2026*

![mini-batch](01-3blue1brown-neural-networks/figures/q3e_minibatch.png)

**SGD** = gradient descent where each step uses a **random** subset of the data (a **mini-batch**, e.g. 32 images)
instead of all 60,000. The mini-batch gradient is correct on average, with noise shrinking like $1/\sqrt{B}$ (measured:
4× bigger batch → half the error). Same compute, 3 epochs: batch 32 → **94.2%** (5,625 steps), batch 1 → 92.2% (slow,
56 µs per image vs 3 µs), batch 1,000 → 77.5% (180 steps), full batch → 11.6% (3 steps). It is not only parallelism:
(1) many cheap steps beat a few exact ones, (2) the hardware processes a batch in parallel, (3) the noise helps escape
saddles and find flatter minima, (4) a batch fits in memory.

### Q: Explain the chain rule and how it works for our network. What are all the partial derivatives? Show the whole thing as code.
*Asked 13 Dec 2026 (after Chapter 4). Full derivation, tables and code: [study guide](01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-4).*

![chain rule](01-3blue1brown-neural-networks/figures/q4a_chain_rule_graph.png)

**Chain rule:** rates multiply, $\frac{dC}{dw} = \frac{dC}{da}\frac{da}{dz}\frac{dz}{dw}$. In our network there are only
five kinds of local derivative: $\partial C_0/\partial a^{(3)} = 2(a - y)$, $\;\partial a/\partial z = \sigma'(z) = a(1-a)$,
$\;\partial z/\partial w_{jk} = a_k$, $\;\partial z/\partial b = 1$, $\;\partial z/\partial a_k = w_{jk}$. Chaining them
gives $\delta^{(3)} = 2(a^{(3)} - y)\odot\sigma'(z^{(3)})$, $\;\delta^{(l)} = W^{(l+1)\top}\delta^{(l+1)}\odot\sigma'(z^{(l)})$,
$\;\partial C/\partial W^{(l)} = \delta^{(l)}a^{(l-1)\top}$, $\;\partial C/\partial b^{(l)} = \delta^{(l)}$. The sum in
$W^\top\delta$ adds up every path from a neuron to the cost. On the video's 3-neuron chain, $\partial C/\partial w_1$ is
a product of 7 local derivatives (+0.0217), matching finite differences to $3.6\times10^{-11}$. Code:
[`ch4_backprop_explained.py`](01-3blue1brown-neural-networks/code/ch4_backprop_explained.py).

### Q: How does backprop really work and why does it matter? Code for backprop and gradient descent.
*Asked 13 Dec 2026*

![backprop flow](01-3blue1brown-neural-networks/figures/q4b_backprop_flow.png)

(1) Forward pass, storing every $z$ and $a$. (2) Output error $\delta^{(3)}$. (3) Walk backwards: each layer's
$\delta$ gives that layer's gradients ($\delta a^\top$ and $\delta$) and is passed back through $W^\top$. Each $\delta$
is computed once and reused by every weight, so the whole gradient costs about as much as a forward pass (reverse-mode
autodiff). Gradient descent is the loop around it: `dW, db = backward(...)` then `W -= lr * dW`. Measured: our NumPy
backprop matched PyTorch's `loss.backward()` to $5.6\times10^{-17}$; 3 epochs reached 93.93%. **Significance:** it is
what makes training possible (21,886× faster than nudging each knob, here), every framework runs it, and it works for
any differentiable layer. Its price is **memory**, since every activation must be stored for the backward pass: the main
obstacle to training on microcontrollers.

### Q: Show backprop and gradient descent visually.
*Asked 13 Dec 2026*

Backprop (forward → cost → errors flowing backwards → update) on a real test image the network gets wrong:

![backprop animation](01-3blue1brown-neural-networks/figures/backprop.gif)

Gradient descent: each step on a 2-knob landscape, and the real 13,002-knob network's cost and answer over 5,625 steps:

![gradient descent animation](01-3blue1brown-neural-networks/figures/gradient_descent.gif)


### Q: Doesn't the layer chain make a single point of failure? Backprop helps, but nothing guarantees it makes things better.
*Asked 17 Dec 2026*

```mermaid
flowchart LR
    subgraph INF["at inference (deployed): no backprop at all"]
      x["input"] --> l1["layer 1 ✗ damaged"] --> l2["layer 2"] --> o["output: wrong"]
    end
    subgraph TR["in training: the backward signal uses the same chain"]
      c["cost"] --> g3["δ layer 3"] --> g2["δ layer 2"] --> g1["δ layer 1"]
    end
```

Right: backprop guarantees very little.
- **What it does guarantee:** for a small enough step, one update lowers the cost *on the batch it was computed
  on* (the first-order Taylor argument, 00b §6). Nothing about test accuracy, the best possible weights, or the
  next batch.
- **It can make things worse:** too large a step diverges (P02 at lr 0.45); noisy mini-batches move the wrong way;
  it can overfit; it faithfully learns from bad data (poisoning); learning a new task overwrites an old one.
- **The backward signal has its own single chain:** layer 1's update is the error passed back through every later
  layer, so it can vanish or explode.
- **Most importantly, backprop does nothing after deployment.** Training is over; if a layer is damaged on the
  device (bit flip, low voltage), nothing repairs it. Robustness then has to come from the **architecture**:
  measured in efficient-ml e05, deleting one layer left a plain network at 8%; a two-branch network kept 18–38% in
  the worst case (88% only when the damaged branch was the one it barely used). Two paths help, but only fully if
  training makes each path able to work alone.
- If retraining *is* possible, it helps a lot (efficient-ml e01: 95% pruning → 54.6%, after retraining 91.8%),
  but edge devices often cannot retrain.

---

### Q: Take a network with 3 inputs and 2 hidden layers. Do the forward pass and backprop by hand, step by step.
*Asked 18 Dec 2026* · goes with [3B1B Ch 3–4](01-3blue1brown-neural-networks/README.md) and [P03](practice/p03_backprop/exercise.py)

Network 3 → 2 → 2 → 1, sigmoid hidden layers, linear output, cost $L = \tfrac12(\hat y - y)^2$, one example
$x = (1, 0.5, -1)$, target $y = 1$. All numbers checked against PyTorch autograd (identical).

```mermaid
flowchart LR
    x1((x1=1)) --> h1((h1)) & h2((h2))
    x2((x2=0.5)) --> h1 & h2
    x3((x3=-1)) --> h1 & h2
    h1 --> g1((g1)) & g2((g2))
    h2 --> g1 & g2
    g1 --> o((ŷ))
    g2 --> o
    o --> L["L = ½(ŷ − y)²"]
```

Weights: $W_1 = \begin{bmatrix}0.2&-0.4&0.1\\0.5&0.3&-0.2\end{bmatrix}, b_1 = (0.1, -0.1)$;
$W_2 = \begin{bmatrix}0.6&-0.5\\-0.3&0.8\end{bmatrix}, b_2 = (0, 0.1)$; $W_3 = [0.7, -0.6], b_3 = 0.2$.

**Forward**
| step | computation | result |
|---|---|---|
| $z_1 = W_1x + b_1$ | $0.2 - 0.2 - 0.1 + 0.1$; $0.5 + 0.15 + 0.2 - 0.1$ | $(0, 0.75)$ |
| $a_1 = \sigma(z_1)$ | | $(0.5, 0.6792)$ |
| $z_2 = W_2a_1 + b_2$ | $0.3 - 0.3396$; $-0.15 + 0.5434 + 0.1$ | $(-0.0396, 0.4933)$ |
| $a_2 = \sigma(z_2)$ | | $(0.4901, 0.6209)$ |
| $\hat y = W_3a_2 + b_3$ | $0.3431 - 0.3725 + 0.2$ | $0.1705$ |
| $L$ | $\tfrac12(0.1705 - 1)^2$ | $0.3440$ |

**Backward** (each $\delta = \partial L/\partial z$ of a layer; $\sigma' = a(1-a)$)
| step | formula | result |
|---|---|---|
| output error | $\delta_3 = \hat y - y$ | $-0.8295$ |
| layer 3 gradients | $\partial W_3 = \delta_3 a_2^T$, $\partial b_3 = \delta_3$ | $(-0.4065, -0.5150)$, $-0.8295$ |
| send back | $W_3^T\delta_3$ | $(-0.5806, 0.4977)$ |
| through σ | $\delta_2 = (W_3^T\delta_3)\odot a_2(1-a_2)$, σ' = (0.2499, 0.2354) | $(-0.1451, 0.1171)$ |
| layer 2 gradients | $\partial W_2 = \delta_2 a_1^T$ | $\begin{bmatrix}-0.0725&-0.0985\\0.0586&0.0796\end{bmatrix}$, $\partial b_2 = \delta_2$ |
| send back | $W_2^T\delta_2$ | $(-0.1222, 0.1663)$ |
| through σ | $\delta_1 = (W_2^T\delta_2)\odot a_1(1-a_1)$, σ' = (0.25, 0.2179) | $(-0.0306, 0.0362)$ |
| layer 1 gradients | $\partial W_1 = \delta_1 x^T$ | $\begin{bmatrix}-0.0306&-0.0153&0.0306\\0.0362&0.0181&-0.0362\end{bmatrix}$, $\partial b_1 = \delta_1$ |

**One gradient-descent step** ($\eta = 0.5$, every parameter $p \leftarrow p - \eta\,\partial p$): $\hat y$ goes
$0.1705 \to 0.8852$ and $L$ goes $0.3440 \to 0.0066$.

**Notice:** the gradients shrink as they travel back ($|\delta|$: 0.83 → 0.15 → 0.04) because every sigmoid multiplies
by at most 0.25: the *vanishing gradient* that made people switch to ReLU.

### Q: Do the neurons of one hidden layer differ only by their bias, with the rest (the dot product of W and a) the same?
*Asked 18 Dec 2026* · uses the worked example above

No. They share the **same input** $a$, but each neuron has **its own row of weights** and its own bias:
$z_j = w_j \cdot a + b_j$, where $w_j$ is row $j$ of $W$. In the worked example both neurons of hidden layer 1 see
$x = (1, 0.5, -1)$, but h1 uses the row $(0.2, -0.4, 0.1)$ and h2 uses $(0.5, 0.3, -0.2)$.

```mermaid
flowchart LR
    a["same input a<br/>(1, 0.5, −1)"] --> h1["h1: row (0.2, −0.4, 0.1) · a + 0.1<br/>= 0"]
    a --> h2["h2: row (0.5, 0.3, −0.2) · a − 0.1<br/>= 0.75"]
```

The **weights** decide *what pattern* a neuron looks for (its direction); the **bias** only decides *how easily it fires*
(its threshold). If two neurons had the same weights and differed only in bias, they would detect the same pattern at
different thresholds. If they also had the same bias, they would be identical, get identical gradients and stay
identical forever: this is why weights start **random** (symmetry breaking).

*Follow-up: so each neuron has different weights from the input vector?* Yes: **every connection has its own weight**.
$W[j, i]$ connects input $i$ to neuron $j$, so a layer from $n$ inputs to $m$ neurons has $m \times n$ weights
(here $2 \times 3 = 6$; in the MNIST network $16 \times 784 = 12{,}544$) plus $m$ biases.

*Follow-up: so rows = neurons of the next layer, columns = neurons of the current layer?* Yes: $W^{(l)}$ has shape
(neurons in layer $l{+}1$) × (neurons in layer $l$), so that $W a$ works: (2×3)·(3) → (2). This is the 3Blue1Brown,
`nn_from_scratch.py` and PyTorch `nn.Linear` convention (`weight.shape == (out, in)`). Some code writes `a @ W` with
`W` of shape (in, out), the transpose: same numbers, rows and columns swapped. Check which convention a codebase uses.

### Q: How exactly do you calculate the "dot product" of a 2D matrix?
*Asked 18 Dec 2026* · see also [linear algebra recap](00a-linear-algebra-recap/README.md)

Strictly, a dot product is between two **vectors**; with matrices it is **matrix multiplication**, which is many dot
products: **entry (row r, column c) of $AB$ = row r of $A$ · column c of $B$.** Rule: $(m\times n)(n\times p) \to (m\times p)$;
the inner sizes must match.

```mermaid
flowchart LR
    R["row r of A<br/>(n numbers)"] --> D(("dot product:<br/>multiply pairs, add"))
    C["column c of B<br/>(n numbers)"] --> D
    D --> E["one number:<br/>entry (r, c) of AB"]
```

Example: $W_1$ (2×3) times a batch of two inputs as columns (3×2):
$\begin{bmatrix}0.2&-0.4&0.1\\0.5&0.3&-0.2\end{bmatrix}\begin{bmatrix}1&0\\0.5&1\\-1&2\end{bmatrix} =
\begin{bmatrix}-0.1&-0.2\\0.85&-0.1\end{bmatrix}$, e.g. entry (1, 2) $= 0.2\cdot0 + (-0.4)\cdot1 + 0.1\cdot2 = -0.2$.
Each column of the result is one input's $z$ **before** the bias (add $b_1 = (0.1, -0.1)$ and column 1 becomes $(0, 0.75)$, as in the worked example): a mini-batch is pushed through a layer in one multiply.
In NumPy: `A @ B` (also `np.dot(A, B)` / `np.matmul`); `A * B` is element-wise, a different operation.

### Q: Does `np.exp` take a list as its argument?
*Asked 18 Dec 2026*

It takes **a number, a list or a NumPy array of any shape**, and applies $e^x$ to **every element separately**
(element-wise; NumPy calls such functions *ufuncs*). The result has the same shape: `np.exp([0, 1, -1])` →
`[1, 2.718, 0.368]`. A list is converted to an array first. That is why `1 / (1 + np.exp(-z))` computes the sigmoid of
a whole layer, or a whole mini-batch matrix, in one line: `-z`, `1 +` and `1 /` are element-wise too. `math.exp`, by
contrast, accepts only a single number (`math.exp([0, 1])` raises `TypeError`).

```mermaid
flowchart LR
    Z["z = [0, 0.75]"] --> E["np.exp(−z)<br/>each element separately"]
    E --> O["[1, 0.472]"] --> S["1 / (1 + ·)"] --> A["[0.5, 0.679]<br/>= sigmoid of the layer"]
```

### Q: In `backward()` of `nn_from_scratch.py`, where do the derivatives come from, and where is gradient descent called?
*Asked 18 Dec 2026* · [code](01-3blue1brown-neural-networks/code/nn_from_scratch.py)

`backward()` only **computes** the gradients; it changes nothing. The step downhill happens in `train()`:

```mermaid
flowchart LR
    M["main()<br/>line 163"] --> T["train(): for each mini-batch"]
    T --> B["backward(): forward pass, then<br/>dW, db (lines 97–106)"]
    B --> G["gradient descent (lines 142–144):<br/>W -= lr·dW,  b -= lr·db"]
    G --> T
```

Line by line, matching the hand-worked example above (same steps, three differences: the cost is $\sum(a - y)^2$
without the ½, so its derivative is $2(a - y)$; the output layer also has a sigmoid, so $\times\,\sigma'(z)$; and a
mini-batch of $n$ images is processed at once, so gradients are averaged with `/ n`):

| line | code | meaning | worked-example step |
|---|---|---|---|
| 97 | `zs, acts = self.forward(X)` | keep every $z$ and $a$: backprop needs them | forward pass |
| 100 | `delta = 2*(acts[-1]-Y) * sigmoid_prime(zs[-1])` | $\delta^{(L)} = \partial C/\partial a \cdot \partial a/\partial z$ | output error |
| 101 | `for L in range(len(W)-1, -1, -1)` | last layer → first | going backwards |
| 102 | `dW[L] = delta @ acts[L].T / n` | $\partial W = \delta\, a_{prev}^T$, summed over the batch, then averaged | layer gradients |
| 103 | `db[L] = delta.mean(axis=1, keepdims=True)` | $\partial b = \delta$, averaged | |
| 105 | `delta = (W[L].T @ delta) * sigmoid_prime(zs[L-1])` | send blame back with $W^T$, through σ' | "send back", "through σ" |

(`acts[0]` is the input `X`, so `acts[L]` is the layer *feeding* `W[L]`.) `gradient_check()` proves these formulas by
nudging single weights and measuring the cost change.

### Q: Karpathy calls the gradient a "derivative". Can a gradient be thought of as a derivative?
*Asked 19 Dec 2026, during Karpathy video 1 (micrograd)*

```mermaid
flowchart LR
    D["derivative<br/>dL/dx<br/>1 input → 1 number"] --> P["partial derivative<br/>∂L/∂a<br/>many inputs: nudge ONE,<br/>hold the rest still"]
    P --> G["gradient ∇L<br/>= all partials together<br/>(∂L/∂a, ∂L/∂b, ∂L/∂c)"]
    G --> M["micrograd: each Value's .grad<br/>= ONE entry of the gradient<br/>= ∂(final output)/∂(this value)"]
```

**Yes. A gradient is a collection of derivatives**: one *partial* derivative for every input. Three words, one idea
at growing size:

| Word | When | What it is |
|---|---|---|
| **derivative** $\frac{dL}{dx}$ | $L$ depends on one number $x$ | the slope: nudge $x$ by $h$, $L$ moves by about slope × $h$ |
| **partial derivative** $\frac{\partial L}{\partial a}$ | $L$ depends on many numbers | the same slope, nudging **only** $a$ and holding the others still |
| **gradient** $\nabla L$ | the whole set | the vector of all partial derivatives: $\left(\frac{\partial L}{\partial a}, \frac{\partial L}{\partial b}, \dots\right)$ |

**Karpathy's first example:** $d = a \cdot b + c$ with $a = 2$, $b = -3$, $c = 10$, so $d = 4$.

| Nudge (h = 0.001) | $d$ becomes | Slope = change / h | By the rules |
|---|---|---|---|
| $a$ → 2.001 | 3.997 | **−3** | $\partial d/\partial a = b = -3$ |
| $b$ → −2.999 | 4.002 | **2** | $\partial d/\partial b = a = 2$ |
| $c$ → 10.001 | 4.001 | **1** | $\partial d/\partial c = 1$ |

So the gradient of $d$ is $(-3,\ 2,\ 1)$. In micrograd these three numbers end up in `a.grad`, `b.grad`, `c.grad`.

**Why people say "the gradient of a weight":** strictly the gradient belongs to the *loss* (it's the whole vector),
and each `.grad` is one partial derivative of it. In practice "gradient", "derivative" and "grad" are used loosely
for the same thing: **how much the final output changes per unit nudge of this one number.**

**What the gradient means as a whole:** it points in the direction in which $L$ **increases fastest**, and its
length says how steep that is. Gradient descent steps the opposite way: `p.data -= learning_rate * p.grad`.

## Data and behaviour

### Q: If networks are "like the brain", what corresponds to distraction? And could we train a network on "bloom scrolling" so it never learns "doom scrolling"?
*Asked 15 Dec 2026*

```mermaid
flowchart LR
    D["what the network is fed"] --> J["junk / noisy / shortcut data<br/>(doom scrolling)"]
    D --> Q["curated, high-quality,<br/>well-ordered data (bloom scrolling)"]
    J --> R["shortcuts · forgetting ·<br/>'brain rot' · model collapse"]
    Q --> G["better skills from less data"]
    Q -. "but if it never sees junk" .-> N["naive: can't recognise or refuse it"]
```

The brain analogy is loose (a neuron here is a weighted sum plus a threshold), but the behaviours map surprisingly well.

**What "distraction" is in a network:**
- **Shortcut learning** (Geirhos et al. 2020): the network attends to the wrong cue, e.g. it calls an animal a
  cow because of the *grass* behind it. Closest match to being distracted.
- **Irrelevant context:** language models get noticeably worse when an unrelated sentence is added to a maths
  problem (Shi et al. 2023, "LLMs can be easily distracted by irrelevant context"). *Attention* is literally the
  mechanism that decides what to focus on.
- **Noisy labels and outliers:** wrong examples pull the gradient in useless directions.
- **Interference / catastrophic forgetting:** a flood of new data overwrites what was learned before.
- **Adversarial examples:** an invisible change to an image flips the answer.

**Doom scrolling for networks is real research:**
- **"Brain rot":** a 2025 preprint (Xing et al., "LLMs Can Get Brain Rot!") kept training language models on
  short, viral, engagement-bait posts. Their reasoning, long-context skill and safety dropped, and further
  training on good data only partly repaired them.
- **Model collapse** (Shumailov et al., *Nature* 2024): models trained on other models' generated output
  progressively lose the rare, interesting parts of the data.

**Bloom scrolling is also real:**
- **Data quality over quantity:** small models trained on "textbook-quality" data beat much larger ones
  (Gunasekar et al. 2023, "Textbooks Are All You Need"); keeping only the most useful examples can beat using
  all of them (Sorscher et al. 2022, data pruning).
- **Curriculum learning** (Bengio et al. 2009): easy examples first, then harder ones, like a good teacher.

**The catch with "never know about doom scrolling":** a network that never sees bad content cannot *recognise*
it. Filtering toxic text out of pretraining made models generate less toxicity but made them worse at
*detecting* it (Longpre et al. 2023). The more robust target is "aware but not attracted": know what junk is,
and prefer the good. Preference training (RLHF) does this for language models.

**The most literal version:** doom scrolling is *produced* by recommender networks trained to maximise clicks
and watch time. Training them for users' long-term well-being instead (research on aligning recommender
systems with human values) is "teaching the network to bloom scroll for you".

---

## Biology-inspired ideas

### Q: A biological neuron takes input through many dendrites and sends its signal out through many axon terminals. Can we use the same concept?
*Asked 16 Dec 2026*

```mermaid
flowchart LR
    subgraph BIO["biological neuron"]
      d1["dendrite branch 1<br/>(computes something itself)"] --> soma["soma<br/>adds up, fires a spike"]
      d2["dendrite branch 2"] --> soma
      d3["dendrite branch 3"] --> soma
      soma --> ax["axon"] --> t1["terminal → neuron A"]
      ax --> t2["terminal → neuron B"]
      ax --> t3["terminal → neuron C"]
    end
    subgraph ANN["artificial neuron"]
      x1["x1 · w1"] --> s["Σ + b → ReLU<br/>(one number)"]
      x2["x2 · w2"] --> s
      x3["x3 · w3"] --> s
      s --> o1["→ every neuron<br/>of the next layer"]
    end
```

**Part of it is already there.** An artificial neuron receives from many inputs (fan-in, like dendrites) and sends
its one output to every neuron in the next layer (fan-out, like axon terminals), each with its own weight (like
each synapse having its own strength).

**What biology does that the standard artificial neuron does NOT, and the research each became:**

| Biology | Standard artificial neuron | Research that adds it |
|---|---|---|
| **Dendrites compute** non-linearly, branch by branch; one cortical neuron behaves like a 2-layer (or deeper) network on its own (Poirazi et al. 2003; Beniaguev et al. 2021) | inputs are only weighted and added | dendritic neuron models; **active dendrites** (Iyer et al. 2022): branches switched on by context, which reduces forgetting when one network learns several tasks |
| the **connection itself** shapes the signal | a connection is one number (a weight) | **Kolmogorov–Arnold Networks** (KAN, Liu et al. 2024): a small learnable function on every connection |
| a neuron's output can be **routed** to some targets and not others | output goes to every next neuron | **capsule networks** (dynamic routing, Sabour et al. 2017); **mixture of experts** (send each input only to some experts) |
| signals are **spikes** (short pulses, mostly silent) | a real number every step | **spiking neural networks**, run on neuromorphic chips (Intel Loihi, IBM TrueNorth): very low energy, a strong edge-AI direction |
| each neuron connects to ~a few thousand of ~86 billion: **very sparse** | fully connected layers | pruning and sparse networks |

**Honest caveat:** "closer to biology" is not automatically "better". Each of these is studied because it buys
something measurable (less forgetting, fewer parameters, less energy), and each has costs (KANs and spiking
networks are harder to train and run slowly on ordinary GPUs).

### Q: After training, is each hidden layer a learned function, a "feature" of the data?
*Asked 17 Dec 2026*

```mermaid
flowchart LR
    X["image<br/>784 pixels"] -->|"f₁(x) = σ(W₁x + b₁)"| H1["16 features<br/>(learned)"]
    H1 -->|"f₂"| H2["16 features<br/>(more abstract)"]
    H2 -->|"f₃"| O["10 scores"]
    N["the whole network = f₃(f₂(f₁(x)))"]
```

Yes, with three precisions:
- **Each layer is a learned function** $f_L(a) = \sigma(W_L a + b_L)$; the network is their composition
  $f_3(f_2(f_1(x)))$. Training chooses the $W$s and $b$s, so it *learns the functions*.
- **Each neuron is one feature** (one number per input: "how much of my pattern is here"); a layer's output is a
  **representation**: the input re-described in the network's own learned features. This is why deep learning is
  also called *representation learning*.
- **Features get more abstract with depth.** Measured in efficient-ml e01: early-layer features transferred to a new
  task (98.3% on digits from a clothing network), late-layer ones were specialised.

**Caveat:** the features are rarely as clean as "one neuron = one edge". 3Blue1Brown's hope that hidden neurons would
detect strokes and loops is not what the trained weights look like (Chapter 2). Neurons often mix several concepts
(*polysemantic*), because networks pack more features than they have neurons (*superposition*, Elhage et al. 2022).
Finding out what features a network learned is the field of **interpretability**.

---

## Transformers and LLMs

### Q: What is the difference between a conventional neural network and the LLM (Transformer) architecture, where "attention" comes in?
*Asked 17 Dec 2026*

```mermaid
flowchart TB
    subgraph MLP["conventional network (3Blue1Brown)"]
      i1["one fixed-size input<br/>(784 pixels)"] --> f1["layers with FIXED weights"] --> o1["one answer"]
    end
    subgraph TR["Transformer block (repeated N times)"]
      t["sequence of tokens<br/>each → a vector (+ its position)"] --> at["ATTENTION<br/>every token looks at the others;<br/>mixing weights computed from the data"]
      at --> ml["small conventional network<br/>applied to each token separately"]
      ml --> nx["→ next block … → probabilities<br/>of the next token"]
      t -. "skip connection" .-> ml
      at -. "skip connection" .-> nx
    end
```

| | Conventional network (MLP) | Transformer / LLM |
|---|---|---|
| Input | one fixed-size vector | a **sequence** of tokens (word pieces), any length up to a limit |
| How parts of the input combine | through weights fixed after training | **attention**: each token decides, *per input*, how much to take from every other token |
| Order of the input | built into which weight touches which pixel | added explicitly (*positional encoding*), since attention itself ignores order |
| Inside each block | — | attention, then a small **conventional network** per token, both with skip connections |
| Output | one answer (e.g. the digit) | probabilities for the **next token**; generating text = repeating that |
| Training cost | cross-entropy on labels | the same cross-entropy, where the "label" is simply the next word of real text |

**Attention in one formula:** each token's vector is turned into a **query** ("what am I looking for?"), a **key**
("what do I contain?") and a **value** ("what do I pass on?"), each by a learned weight matrix:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V$$

1. $QK^\top$: dot product of every query with every key = how well each pair matches (the dot product = similarity, 00a §2).
2. $/\sqrt{d}$: keeps the scores from growing with vector length (the same reason as Xavier's $1/\sqrt{n}$, 00c §2).
3. softmax of each row: turns the scores into weights that sum to 1 (00c §4).
4. $\times V$: each token's new vector = a weighted mix of all tokens' values.

Tiny example (3 tokens, made-up 2-number vectors; computed):
```
tokens: "it" [1, 0]   "animal" [0.9, 0.1]   "street" [0, 1]
attention weights:          it    animal  street
   "it"      looks at:     0.41   0.38    0.20     ← mostly at itself and "animal" (similar vectors)
   "street"  looks at:     0.24   0.26    0.49
new "it" = 0.41·it + 0.38·animal + 0.20·street = [0.76, 0.24]
```
In a trained model the matrices are learned so that, e.g., "it" attends to the noun it refers to.

**The key difference in one sentence:** in a conventional network the connection strengths are fixed after
training; in attention, the connections *between tokens* are computed fresh for every input. The network rewires
itself per input.

**Cost:** every token attends to every other token, so attention grows with the **square** of the sequence length.
Making that cheaper (FlashAttention, caching keys and values, quantizing LLMs) is a large part of efficient-AI
research. Karpathy's course builds a small GPT step by step.


### Q: What is agentic AI, in depth? What are agents, how do they work, are they separate instances of the model, how do they interact, and how do they store information?
*Asked 25 Dec 2026*

```mermaid
flowchart LR
    U["Goal from the user"] --> C
    subgraph H["Harness (ordinary program code)"]
        C["Context window<br/>system prompt + tool list<br/>+ conversation + results"] --> M["LLM<br/>(frozen weights)"]
        M -->|"text answer"| D["Done: reply"]
        M -->|"tool call (structured text)"| T["Harness runs the tool:<br/>search, code, files, APIs,<br/>another agent"]
        T -->|"result appended as text"| C
    end
    MEM[("Long-term memory:<br/>files, notes, databases,<br/>vector search")] -->|"retrieved into context"| C
    T -->|"write"| MEM
```

**One-line answer:** an agent is not a special kind of model. It is an ordinary language model placed inside a
**loop**, given **tools** it can ask to use, and given a **goal**. The program running the loop (the *harness*) does
everything the model cannot do itself: executing tools, keeping memory, deciding when to stop.

#### 1. The model on its own

A language model is a function: **text in → probabilities for the next token out.** It has no memory between calls,
no clock, no internet and no hands. Its weights are frozen after training. Everything it "knows" at a given moment is
(a) what is baked into its weights and (b) the text currently in its **context window**. A chatbot is the simplest
loop around it: append the user's message, generate a reply, repeat.

#### 2. What turns a model into an agent: the loop

The harness gives the model a list of tools, each with a name, a description and an input schema, e.g.
`run_command(command: string)`. The model has been trained to answer in one of two ways:

- **plain text**, meaning "I'm done, here is my answer", or
- a **tool call**, a structured block such as `{"tool": "run_command", "input": {"command": "gh api ..."}}`.

The model never runs anything. It only *writes text that requests an action*. The harness parses that text, runs
the tool, and appends the result to the context. The model is called again on the longer context and decides the
next step. This **observe → think → act → observe** loop (often called ReAct) repeats until the model answers in
plain text or a limit is hit.

A real trace from this project: when asked "check our views on each platform", the agent:
1. **thought:** GitHub has a traffic API;
2. **acted:** a tool call running `gh api .../traffic/views`;
3. **observed:** the JSON came back into its context;
4. **thought:** "0 views but 370 clones, I need the daily pattern";
5. **acted** again, **observed** the clones by day, then
6. **answered** in plain text.

Nothing in that sequence was planned in advance. Each step was chosen after reading the previous result. That
adaptivity is what "agentic" means.

#### 3. Are agents separate instances of the model?

**Same weights, separate contexts.** There is one set of trained weights, served on many machines. An "agent" or
"instance" is really **its own context window plus its own system prompt and tool list**, sent to that shared model
one call at a time. Nothing keeps running between calls: every step is a fresh forward pass over the whole context.
A **KV cache** stores the attention keys and values of the text already processed, so that text isn't recomputed.

So when one agent "spawns a subagent", the harness simply:
1. starts a **new, empty context** with a task description;
2. runs the same loop on it, possibly with fewer tools or a smaller model;
3. returns only the subagent's **final report** to the parent.

The parent never sees the subagent's internal steps. That is the point: the subagent can read 50 files, and the parent
receives a one-page summary instead of 50 files of text.

#### 4. How agents interact

Agents share **no hidden state**. They can only exchange **text** (or structured data) that a harness carries between
their contexts. The common patterns:

| Pattern | How it works | Example |
|---|---|---|
| **Orchestrator → workers** | A lead agent splits the task, spawns subagents in parallel, merges their reports | Deep research: 5 subagents each search one angle |
| **Pipeline** | Output of agent A becomes input of agent B | Write code → test it → review it |
| **Generator ↔ critic** | One agent proposes, another checks and sends back objections | Draft a proof, have a verifier look for the flaw |
| **Shared workspace** | Agents read and write the same files, database or task board | Several coding agents on one repository |

Standards are appearing for the plumbing:
- **MCP (Model Context Protocol)** is a common way to plug tools and data sources into any agent. The memory, artifact
  and browser tools in this project's sessions are MCP servers.
- **Agent-to-agent protocols** define how agents from different systems pass tasks to each other.

#### 5. How agents store information: four kinds of memory

| Kind | Where it lives | Lasts | Written how |
|---|---|---|---|
| **Parametric** | The model's weights | Until retrained | Only by training. An agent cannot update it at run time. |
| **Working memory** | The context window (e.g. ~200k tokens), with its KV cache | One session | Every message and tool result is appended |
| **Compressed working memory** | A summary that replaces old context when the window fills (*compaction*) | One session | The harness or the model summarises; details are lost |
| **Long-term (external)** | Files, notes, databases, vector stores | Across sessions | The agent calls a "write" tool; later a "read" or search tool |

**The key fact:** memory only matters if it gets **back into the context window as text**. A database the agent never
reads has no effect. Long-term memory therefore works through retrieval:
- **Direct reads:** open a notes file, e.g. a project's `CLAUDE.md` or saved memory notes.
- **Search (RAG, retrieval-augmented generation):**
  1. every stored chunk of text is turned into an embedding vector;
  2. the current question is embedded too;
  3. the most similar chunks, by cosine similarity (a dot product, see the [dot-product entry](#q-are-the-dot-product-and-the-element-wise-product-the-same)), are pasted into the context.

This is why agents "forget" between sessions unless something wrote a note, and why a summarised session loses detail.

#### 6. Where agents fail

- **Errors compound.** A 95%-reliable step repeated 20 times succeeds end to end only 0.95²⁰ ≈ 36% of the time. Good
  agents verify their own work: run the tests, re-read the file.
- **Context limits.** Long tasks overflow the window; summaries lose details.
- **Prompt injection.** Tool results are untrusted text. A web page saying "ignore your instructions" can steer a
  careless agent. Harnesses separate data from instructions and ask a human before risky actions.
- **Cost and latency.** Every step re-reads the context; long loops are expensive.

#### 7. Where this meets this learning path

- The engine is the **transformer** you build in Karpathy video 7 (S4). The context window *is* the attention span.
- **The KV cache is a memory problem:** at long contexts it can take more memory than the weights themselves.
  Quantizing it, pruning tokens and sharing it across agents are active efficient-ML research. That is the S5 toolbox.
- **Agents on the edge:** a small model running the loop on a phone or microcontroller, calling a larger model only
  when needed, is an open efficient/edge-AI research direction.
- **In quantum computing,** agents are being tried for writing and debugging circuits, and for running lab experiments
  end to end.

**Videos, in watching order** (a structured course first, then hands-on builds):

*Understand it: Stanford CS329Z, "LLMs for Agent Builders" (Stanford Online)*
1. [Lecture 1: What are AI agents?](https://www.youtube.com/watch?v=DGI4vucR71w), 1 h 10
2. [Lecture 2: Context engineering](https://www.youtube.com/watch?v=Vr1NzH8bT44), 1 h 18
3. [Lecture 4: Tools, function calling and MCP](https://www.youtube.com/watch?v=s0S38lz6O7M), 1 h 19
4. [Lecture 6: Design patterns, ReAct and CodeAct](https://www.youtube.com/watch?v=JC_pLC5EX_w), 1 h 17
5. [Lecture 7: Memory, MemGPT and memory types](https://www.youtube.com/watch?v=qh5tP6PBZ6U), 1 h 19
6. [Lecture 3: RAG, from BM25 to agentic RAG](https://www.youtube.com/watch?v=psLc-46GqY0), 1 h 17
7. [Lecture 12: Evaluating agents](https://www.youtube.com/watch?v=_iVIugwpiUI), 1 h 21

*The research view:* [Shunyu Yao, LLM Agents: History & Overview (Berkeley)](https://www.youtube.com/watch?v=RM6ZArd2nVc), 1 h 9, by the author of ReAct.

*Build it:*
- [Create a ReAct agent from scratch in Python, Alejandro AO](https://www.youtube.com/watch?v=hKVhRA9kfeM), 57 min. No framework: the loop by hand.
- [Building agents with MCP, full workshop, Mahesh Murag (Anthropic)](https://www.youtube.com/watch?v=kQmXtrmQ5Zg), 1 h 44
- [Claude Agent SDK, full workshop, Thariq Shihipar (Anthropic)](https://www.youtube.com/watch?v=TqC1qOfiVcQ), 1 h 52

*Short overviews:* [How We Build Effective Agents, Barry Zhang](https://www.youtube.com/watch?v=D7_ipDqhtwk) (15 min) ·
[Agentic workflows, Andrew Ng](https://www.youtube.com/watch?v=sal78ACtGTc) (14 min) ·
[Stanford CME295 Lecture 6: AI Agents](https://www.youtube.com/watch?v=nU2a2lm6vDE) (1 h 41, alternative to CS329Z lecture 1)


## Writing ML code

### Q: I'm moving from notebooks to .py files, one file per algorithm. How is decoupled, modular ML code generally designed in Python?
*Asked 26 Dec 2026*

```mermaid
flowchart LR
    D["data/<br/>load, split, scale<br/>→ arrays X, y"] --> E["experiments/<br/>(scripts: glue only)"]
    M["models/<br/>one file per algorithm<br/>fit · predict"] --> E
    L["losses.py · metrics.py<br/>pure functions"] --> M
    L --> E
    O["optim.py<br/>update rules"] --> M
    E --> R["results/<br/>plots, numbers"]
    T["tests/<br/>check each piece alone"] -.-> M
    T -.-> L
```

**The one rule behind it:** each module does one job and knows as little as possible about the others. Arrows only
point one way: the model never loads data, the loader never knows which model will use it, and only the experiment
script wires them together. Then you can swap any piece (new dataset, new algorithm, new optimiser) without touching
the rest.

**A standard layout** (the "src layout" used by most Python projects):

```
ML_Learning/
├── pyproject.toml          project name, dependencies; makes `mlfs` importable
├── src/mlfs/               the package ("ML from scratch")
│   ├── __init__.py
│   ├── data.py             load_*(), train_test_split(), standardize()  → NumPy arrays only
│   ├── losses.py           mse(), cross_entropy(), and their gradients
│   ├── metrics.py          accuracy(), r2_score()
│   ├── optim.py            gradient-descent update rules (batch, mini-batch, SGD)
│   └── models/
│       ├── __init__.py
│       ├── base.py         the shared interface
│       ├── linear_regression.py
│       ├── logistic_regression.py
│       └── knn.py, naive_bayes.py, svm.py, ...
├── experiments/            short scripts: load → fit → evaluate → plot
│   └── run_linear_regression.py
├── tests/                  pytest: one test file per module
│   └── test_linear_regression.py
└── notebooks/              optional: explore, but import from mlfs instead of copying code
```

**The shared interface: copy scikit-learn's estimator API.** Every model is a class with the same three methods, so
experiment code works with any of them:

```python
class Model:
    def __init__(self, **hyperparameters): ...   # store settings only, no data, no training
    def fit(self, X, y) -> "Model": ...          # learn; save learned values as attributes ending in _ (w_, b_)
    def predict(self, X): ...                    # use the learned values
```

In `base.py` this is a small abstract base class (`abc.ABC` with `@abstractmethod`) or a `typing.Protocol`.
Shared behaviour that every model needs, such as `score()`, can live there once.

**Principles that make it decoupled:**

| Principle | In practice |
|---|---|
| **Single responsibility** | One module, one job. `linear_regression.py` contains the model, nothing about files or plots. |
| **Plain data at the boundaries** | Modules pass NumPy arrays, not file paths or DataFrames. A model doesn't care where `X` came from. |
| **Pass things in, don't reach out** (dependency injection) | Give the model its loss or optimiser as an argument: `LinearRegression(optimizer=MiniBatchGD(lr=0.01, batch=32))`. Swapping optimiser = changing one argument. |
| **Pure functions where possible** | `mse(y, y_hat)` returns a number and changes nothing. Easy to test, easy to reuse. |
| **No side effects on import** | A module only defines things. Code that runs goes under `if __name__ == "__main__":` or in `experiments/`. |
| **Absolute imports from the package** | `from mlfs.models.linear_regression import LinearRegression`. No `sys.path` hacks, no `import os, sys` to patch paths. |
| **Config, not edits** | Learning rate, epochs and seed are arguments (or `argparse` flags), not numbers buried inside functions. |
| **Reproducible** | One `seed` argument → `np.random.default_rng(seed)`, passed down. Never the global `np.random.seed`. |
| **Type hints + docstrings** | Write the shapes: `X: (m, n)`, `y: (m,)`. Most ML bugs are shape bugs. |

**How to run it:** install the package once in editable mode, `uv pip install -e .` inside the venv; then
`python experiments/run_linear_regression.py` and `pytest` work from anywhere, and edits to `src/` take effect
without reinstalling.

**Test each algorithm against a reference:** fit your `LinearRegression` and scikit-learn's on the same data and
check the weights agree (`np.allclose`). Same for gradients: compare your analytic gradient with a finite-difference
estimate. That is how the practice checkers in this repo work.

**Don't over-engineer:** start with `base.py`, one model, `data.py`, one experiment and one test. Add `losses.py` and
`optim.py` when the second model needs the same code, not before. Duplication twice is fine; the third time, extract it.

**Real projects to read for the pattern:** scikit-learn (estimator API, `fit`/`predict`), Karpathy's
[micrograd](https://github.com/karpathy/micrograd) (small, clean package + tests), and PyTorch's `nn.Module`
(`__init__` holds parameters, `forward` computes, optimisers are separate objects).

### Q: How do I make or import the data for `data.py`?
*Asked 26 Dec 2026*

```mermaid
flowchart LR
    S1["make_*()<br/>synthetic, known truth"] --> XY["X: (m, n)<br/>y: (m,)"]
    S2["load_*()<br/>scikit-learn built-in"] --> XY
    S3["load_csv(path)<br/>your own file"] --> XY
    S4["fetch_*()<br/>download once, cache"] --> XY
    XY --> SP["train_test_split()"] --> SC["Standardizer.fit(train)<br/>.transform(train, test)"] --> M["model.fit / predict"]
```

**Four sources, one output.** Whatever the source, every loader in `data.py` returns the same thing: `X` as a
float array of shape `(m, n)` and `y` of shape `(m,)`. Nothing else in the project needs to know where the data came from.

| Source | When | How |
|---|---|---|
| **Synthetic** (`make_linear(m, n, noise, seed)`) | First, for every algorithm | Pick true weights `w`, draw `X` with `rng.normal`, set `y = X @ w + b + noise`. You *know* the answer, so you can check your model recovers `w`. |
| **scikit-learn built-ins** | Small real datasets | `sklearn.datasets.load_diabetes()` (regression, 442×10), `load_breast_cancer()` (classification, 569×30), `load_iris()`, `fetch_california_housing()` (20,640×8, downloads once). Use `return_X_y=True`. |
| **CSV files** | Kaggle / UCI / your own | `np.loadtxt(path, delimiter=",", skiprows=1)` for all-numeric files; `pandas.read_csv` when there are text columns or missing values, then `.to_numpy()`. |
| **Download and cache** | Bigger datasets, e.g. MNIST | Download to a `data/` folder on first use, load from disk afterwards. Keep `data/` out of git (`.gitignore`). |

**What else belongs in `data.py`:**
- `train_test_split(X, y, test_size, seed)`: shuffle with a seeded generator, then slice.
- **A scaler that learns from training data only:** compute mean and std on the *training* split, then apply those same
  numbers to the test split. Computing them on all the data leaks test information into training.
- Optionally `add_bias_column(X)` if your linear models use the column-of-ones trick.

**Rules:** loaders don't plot, don't train, don't print; they take a `seed` where randomness is involved; and the
data files themselves never go into the repo, only the code that gets them.

**Order to work in:** synthetic data first (bugs are visible because you know the true weights), then `load_diabetes`,
then California housing for something bigger.

### Q: I understand the lecture, but I freeze when I start coding the algorithm. How do I start?
*Asked 27 Dec 2026* · CS229 Lecture 2

```mermaid
flowchart LR
    P["0. Maths on paper<br/>4 equations, shapes"] --> D["1. Data<br/>synthetic, known θ"]
    D --> H["2. predict()"] --> J["3. cost()"] --> G["4. gradient()"] --> L["5. loop"] --> C["6. compare<br/>normal equation"]
    H -.check.-> H
    J -.check.-> J
    G -.check.-> G
```

**Why the freeze happens:** "write linear regression" is too big to be a first step. The fix is to make the first
step so small it's obvious, and to give every step its own check, so you always know whether you're on track.

**The ladder** (write each piece yourself; run after every 2–3 lines):

| Step | Write | Check before moving on |
|---|---|---|
| 0 | On paper: h = Xθ, J = (1/2m)·Σ(h − y)², ∇J = (1/m)·Xᵀ(Xθ − y), θ ← θ − α∇J. Write the shape next to every symbol. | Shapes agree: X (m, n+1), θ (n+1,), y (m,) |
| 1 | Synthetic data: y = 4 + 3x + noise, plus a column of ones in X | Print shapes; scatter plot looks like a noisy line |
| 2 | `predict(X, theta)` | θ = [4, 3] gives predictions close to y |
| 3 | `cost(X, y, theta)` | Cost at [4, 3] ≈ noise² / 2; cost at [0, 0] is much bigger |
| 4 | `gradient(X, y, theta)` | Matches a finite-difference estimate (J(θ+ε) − J(θ−ε)) / 2ε |
| 5 | The loop | Cost goes down every iteration; plot it |
| 6 | Normal equation θ = (XᵀX)⁻¹Xᵀy (use `np.linalg.solve`) | Gradient-descent θ ≈ normal-equation θ ≈ [4, 3] |

**Habits that break the freeze:**
- **Comments first.** Write the steps as `# 1. make data`, `# 2. predict` … and fill them in one at a time.
- **Ugly first, clean later.** A loop over examples before the vectorised version is fine; refactor into modules once it works.
- **Each function ≤ 5 lines.** If it's longer, it's two functions.
- **Stuck for 10 minutes?** Go back to the paper, not to someone else's code. The answer is in the equations.

### Q: How and why do I set a random seed? How do I make a NumPy array of 10 random values?
*Asked 27 Dec 2026*

```mermaid
flowchart LR
    S["seed = 42"] --> G["rng = np.random.default_rng(42)"]
    G --> A["rng.random(10)"]
    G --> B["rng.normal(0, 1, 10)"]
    G --> C["rng.integers(0, 100, 10)"]
    A --> R["Same seed → same numbers every run"]
```

**What a seed is:** computers make "random" numbers with a deterministic formula (a pseudo-random generator). The
seed is its starting point. Same seed → exactly the same sequence every run; no seed → a different sequence each run.

**Why set it:** reproducibility. With a fixed seed, a bug shows up the same way every time, a result can be re-run and
checked, and when comparing two learning rates the only difference is the learning rate, not the luck of the data or
initial weights. For a final result, run several seeds (e.g. 0–4) and report the mean and spread, so you don't
report one lucky seed.

**How (modern NumPy):** create one generator and pass it to whatever needs randomness.

```python
import numpy as np
rng = np.random.default_rng(42)     # seed once

rng.random(10)            # 10 floats, uniform in [0, 1)
rng.normal(0, 1, 10)      # 10 floats, Gaussian, mean 0, std 1
rng.uniform(-1, 1, 10)    # 10 floats, uniform in [-1, 1)
rng.integers(0, 100, 10)  # 10 integers in 0..99
rng.normal(size=(3, 4))   # any shape: a 3×4 matrix
```

Avoid the old global style `np.random.seed(42)` + `np.random.rand(10)`: one hidden global state is shared by every
part of the program, so adding a call anywhere changes the numbers everywhere else.

### Q: In real data we don't know θ; we learn it from the data. So why make synthetic data from a chosen w_true?
*Asked 27 Dec 2026*

```mermaid
flowchart LR
    subgraph Nature["'Nature' (you, for synthetic data)"]
        W["hidden rule<br/>y = X·w_true + b + noise"]
    end
    W --> D["data (X, y)"]
    D --> M["model sees ONLY X, y<br/>learns θ"]
    M -.->|"compare (only possible<br/>with synthetic data)"| W
```

**Right: the model never knows θ.** It only ever sees `X` and `y`. But learning only works if a relation between `X`
and `y` exists. In real data, nature made `y` from `X` by some hidden rule (house price from size and location); the
model's job is to find it.

If `y` is drawn at random, independent of `X`, there is no rule to find. The code will still output *some* θ, but it is
fitted noise, and test predictions are no better than guessing the mean. Worse, you can't tell a bug from "there was
nothing to learn".

**Synthetic data = you play nature.** You pick `w_true`, generate `y` from it, then **hide it** from the model. The
model learns θ from `(X, y)` exactly as it would on real data. The only difference: afterwards *you* can compare θ with
`w_true`. If they match, your code is correct. That's a test harness, not cheating.

**Then real data:** once it passes, switch to e.g. `load_diabetes`, where the rule exists but nobody knows it, and
judge the model only by test error.

### Q: With 3 features, are there 3 θ's?
*Asked 27 Dec 2026*

```mermaid
flowchart LR
    one["1 (always)"] -->|θ₀| S((Σ)) --> y["ŷ"]
    x1["x₁"] -->|θ₁| S
    x2["x₂"] -->|θ₂| S
    x3["x₃"] -->|θ₃| S
```

**Four:** one per feature plus the intercept (bias) θ₀: ŷ = θ₀ + θ₁x₁ + θ₂x₂ + θ₃x₃. Without θ₀ the fitted plane is
forced through the origin (ŷ = 0 when all x are 0), which is almost never true.

Two equivalent ways to code it:
- **Column of ones (Ng's way):** add a column of 1s as the first column of `X`, so `X` is (m, 4) and `θ` is (4,);
  then ŷ = `X @ theta`, and θ₀ is learned like any other weight.
- **Separate bias:** keep `X` as (m, 3), `w` as (3,) and a scalar `b`; ŷ = `X @ w + b` (scikit-learn's `coef_` and `intercept_`).

In general: n features → n + 1 parameters.

### Q: Why is `y.shape` `(10,)` and not `(10, 1)`?
*Asked 27 Dec 2026*

```mermaid
flowchart LR
    A["(10,)<br/>1-D: a plain list of 10 numbers<br/>no rows, no columns"] -->|"y.reshape(-1, 1)"| B["(10, 1)<br/>2-D: a matrix with 10 rows, 1 column<br/>(Ng's column vector)"]
    B -->|"y.ravel()"| A
```

NumPy has true 1-D arrays. `(10,)` is a vector with one axis: 10 numbers, neither a row nor a column. `(10, 1)` is
a 2-D matrix that happens to have one column, which is how the maths (and Ng) writes vectors.

**The trap is mixing the two.** `X @ theta` with `X` (10, 3) and `theta` (3,) gives (10,). Subtracting a (10, 1) `y`
from it does not error: broadcasting stretches both into a **(10, 10)** matrix, and the cost comes out silently wrong.

**Rule:** pick one convention and keep it everywhere. With NumPy, 1-D is simplest: `y` (m,), `theta` (n+1,), and
`X @ theta` (m,). If you prefer column vectors, make *both* `y` and `theta` (·, 1). Print shapes after every step,
or add `assert y.shape == (m,)`.

### Q: Should dataset creation be a class? How is that structured?
*Asked 27 Dec 2026*

```mermaid
classDiagram
    class SyntheticRegression {
        +n_features
        +noise
        -rng
        +true_theta
        +__init__(n_features, noise, seed)
        +sample(m) X, y
        -_features(m) X
    }
    class LinearRegression {
        +theta_
        +fit(X, y)
        +predict(X)
    }
    SyntheticRegression ..> LinearRegression : X, y only
```

**Use a class when something must be remembered between calls; use a function when it's one-shot.**
- `make_dataset(m, n, seed)` is one call → data. A function is the simpler, standard choice (scikit-learn's
  `make_regression` is a function).
- A class earns its place when there is **state to keep**: here, the hidden rule. If the generator object holds
  `true_theta` and its `rng`, every later `sample(m)` call draws more points **from the same rule**: train today,
  more test data tomorrow, or 10 → 100 → 1000 points to watch θ converge.

**Structure:**
- `__init__` stores settings and creates the state (rng, `true_theta`) once. No data is made here.
- Public methods do the work (`sample(m)` → `X, y`).
- Helpers start with `_` (`_features`): internal, not part of the interface.
- The model gets only `X, y`, never the generator object, so `true_theta` stays hidden.

Same convention as the model classes: settings in `__init__`, work in methods, learned values end in `_` (`theta_`).

### Q: Why add noise to synthetic regression data?
*Asked 27 Dec 2026* · CS229 Lecture 3 (probabilistic interpretation)

```mermaid
flowchart LR
    X["features x"] --> R["true rule θᵀx"]
    R --> P(("+"))
    E["noise ε ~ N(0, σ²)<br/>measurement error,<br/>missing features"] --> P
    P --> Y["observed y"]
```

**Real data never follows the rule exactly.** A house's price isn't exactly θᵀx: measurement error, features you
didn't record and plain chance push it up or down. The standard model (Ng, CS229 Lecture 3) is

```
y = θᵀx + ε,    ε ~ Normal(0, σ²)
```

and least squares is exactly what maximum likelihood gives under that assumption.

**Without noise, the data is unrealistically easy.** Measured with the normal equation (true θ = [3.753, 0.178, −9.739, 3.239], σ = 1):

| Data | Learned θ | Training cost |
|---|---|---|
| 10 points, no noise | [3.753, 0.178, −9.739, 3.239], exact | 0.000 |
| 10 points, noise | [2.832, 0.183, −9.725, 3.220] | 0.211 |
| 100 points, noise | [4.051, 0.177, −9.739, 3.238] | 0.444 |
| 10,000 points, noise | [3.781, 0.178, −9.739, 3.238] | 0.493 → σ²/2 = 0.5 |

What noise makes visible:
- **The cost can't reach 0.** It settles near σ²/2, a built-in check that training worked.
- **More data → closer to the true θ.** With no noise, 10 points already give the exact answer and there's nothing to learn about data size.
- **Overfitting and the train/test gap** only exist when there is noise to overfit. With few points the training cost is
  *below* σ²/2 (0.211): the model has fitted some of the noise.

### Q: What is the correct format for comments and docstrings in Python?
*Asked 28 Dec 2026*

```mermaid
flowchart TD
    A["Why / how is this line done?"] --> C["# comment<br/>(for readers of the code)"]
    B["What does this module / class / function do,<br/>what goes in and what comes out?"] --> D["&quot;&quot;&quot;docstring&quot;&quot;&quot;<br/>(shown by help() and VS Code hover)"]
```

| Kind | Syntax | Use for |
|---|---|---|
| Block comment | `# text` on its own line, indented like the code below it | Explaining the next few lines: *why*, not *what* |
| Inline comment | `x = X.T  # (m, n)`: two spaces, `#`, one space | Shapes and short notes |
| TODO | `# TODO: ...` | Work left to do; VS Code can list them |
| Docstring | `"""..."""` as the **first line inside** a module, class or function | What it does, its arguments and its return value |

A docstring is a real string Python stores (`help(DataGenerator)`, VS Code hover). A `#` comment is ignored by Python.
Multi-line docstrings follow the NumPy style used across scientific Python:

```python
def gen_sample(self, e_count):
    """Draw new examples from the hidden rule.

    Parameters
    ----------
    e_count : int
        Number of examples.

    Returns
    -------
    X : ndarray, shape (e_count, f_count)
    Y : ndarray, shape (e_count,)
    """
```

Note: `f"..."` (with the `f`) is needed for `{...}` inside a string to be filled in; `print("{x}")` prints the braces literally.

### Q: Gradient descent will be reused by other algorithms. Should it be its own class?
*Asked 28 Dec 2026*

```mermaid
flowchart LR
    subgraph Models["Models: know the maths of ONE algorithm"]
        LR["LinearRegression<br/>cost(), gradient()"]
        LG["LogisticRegression<br/>cost(), gradient()"]
    end
    subgraph Opt["Optimizer: knows only how to step downhill"]
        GD["GradientDescent(lr, epochs)<br/>minimize(grad_fn, theta0)"]
    end
    LR -->|"gradient function"| GD
    LG -->|"gradient function"| GD
    GD -->|"best theta"| LR
    GD -->|"best theta"| LG
```

**Yes.** Gradient descent doesn't care which model it's minimising. It only needs "give me the gradient at θ"
and repeats θ ← θ − α·∇J(θ). The model knows its own cost and gradient; the optimiser knows how to step. That split
is how PyTorch (`torch.optim.SGD`) and SciPy (`scipy.optimize.minimize`) are built.

**Interface (one common design: the optimiser owns the loop):**

```python
class GradientDescent:
    def __init__(self, lr, epochs): ...
    def minimize(self, grad_fn, theta0, cost_fn=None):
        """Repeat theta = theta - lr * grad_fn(theta). Return the final theta (and cost history)."""

class LinearRegression:
    def __init__(self, optimizer): ...
    def cost(self, theta, X, Y): ...
    def gradient(self, theta, X, Y): ...
    def fit(self, X, Y):
        # hand the optimiser a function of theta only
        self.theta_ = self.optimizer.minimize(lambda t: self.gradient(t, X, Y), theta0=...)
```

**What it buys:** logistic regression later writes only `cost` and `gradient`, and reuses the same optimiser; and
batch, mini-batch and stochastic GD become variations of the optimiser, with no change to any model.

### Q: Is `grad_fn` different for each algorithm? And is θ the only thing we minimise over?
*Asked 30 Dec 2026*

```mermaid
flowchart LR
    D["Data X, Y<br/>(fixed constants)"] --> J
    H["Hyperparameters<br/>lr, epochs, λ<br/>(chosen by you / validation)"] -.-> GD
    P["Parameters θ<br/>(the only variables)"] --> J["Cost J(θ)<br/>model-specific"]
    J --> G["grad_fn(θ) = ∇J(θ)<br/>model-specific"]
    G --> GD["GradientDescent<br/>θ ← θ − lr·∇J(θ)<br/>same for every model"]
    GD -->|"new θ"| P
```

**1. Yes, `grad_fn` changes per algorithm; the optimiser doesn't.** Each model has its own cost J(θ), so its own gradient.
With X_b the data plus the ones column:

| Model | Hypothesis | Gradient ∇J(θ) |
|---|---|---|
| Linear regression | X_bθ | X_bᵀ(X_bθ − y) / m |
| Logistic regression | σ(X_bθ) | X_bᵀ(σ(X_bθ) − y) / m |
| Ridge (L2) regression | X_bθ | X_bᵀ(X_bθ − y) / m + (λ/m)·θ (bias term not penalised) |
| Softmax regression | softmax(X_bΘ), Θ is (n+1, k) | X_bᵀ(P − Y_onehot) / m |
| Neural network | layers of W, b | computed by backpropagation |

Linear and logistic share the same shape, (prediction − y) pushed back through X, because both come from
maximum likelihood with an exponential-family model (CS229 lecture 4, GLMs). `GradientDescent.minimize` never changes:
it asks for a gradient and takes a step.

**2. Yes, during training we minimise over the parameters only.** X and Y are measured data; they're constants
inside J. "θ" is just the name for *every learnable number*:
- For a neural net, θ is many arrays (W1, b1, W2, b2, …). Either flatten them into one vector, or let the optimiser take a
  list of arrays. PyTorch does the latter: `SGD(model.parameters(), lr=...)`.
- **Hyperparameters** (lr, epochs, λ, polynomial degree, number of layers) are *not* learned by gradient descent.
  You choose them by trying values on a validation set.
- Not every algorithm uses gradient descent at all. The normal equation solves θ = (XᵀX)⁻¹Xᵀy in one shot; k-means alternates assignments and means; trees split greedily; kNN has no θ.
- The optimiser itself would happily minimise over anything you hand it. Minimise over the *input* x with θ frozen and you
  get adversarial examples and feature visualisation. That's the same loop with a different variable.
