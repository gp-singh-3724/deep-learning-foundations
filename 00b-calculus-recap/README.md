# 00b · Calculus recap: only what deep learning needs

Training a neural network is calculus: the **derivative** says which way to turn each knob, the **chain rule** is
backpropagation, the **gradient** is the direction of gradient descent, and the **second derivative** sets the
learning-rate limit. This page builds those ideas from zero, in the order they depend on each other. It assumes the vectors and matrices of
[00a · Linear algebra recap](../00a-linear-algebra-recap/README.md) (read that first).

Every rule here is **checked numerically** by [`code/checks.py`](code/checks.py): it computes the formula, then nudges
the input and measures, and the two must agree. Figures: [`code/make_figures.py`](code/make_figures.py).
Practice: **[P00b](../practice/p00b_derivatives/exercise.py)**, where you write the derivatives yourself.
Next: [00c · Probability recap](../00c-probability-recap/README.md).

```bash
.venv/bin/python 00b-calculus-recap/code/checks.py            # every rule, formula vs nudging
.venv/bin/python practice/p00b_derivatives/check.py           # your own derivatives
```

```mermaid
flowchart LR
    D["§1 Derivative<br/>slope = sensitivity"] --> A["§2 Derivatives of<br/>σ, ReLU, costs"]
    D --> CH["§3 Chain rule<br/>rates multiply,<br/>paths add"]
    A --> CH
    CH --> G["§4 Partial derivatives<br/>and the gradient"]
    G --> M["§5 Vectors and matrices<br/>∂C/∂W = δ xᵀ"]
    G --> T["§6 Second derivative<br/>curvature, Taylor"]
    CH -.-> BP(["BACKPROP"])
    M -.-> BP
    G -.-> GD(["GRADIENT DESCENT"])
    T -.-> LR(["learning-rate limit,<br/>pruning (OBD)"])
```

**Watch alongside (optional):** 3Blue1Brown, *Essence of Calculus*, chapters 1–4 (derivatives, chain rule):
https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr

---

## §1 The derivative: slope = sensitivity

**Idea.** The derivative of $f$ at $x$ answers one question: *if I nudge $x$ a tiny bit, how much does $f$ change, per
unit of nudge?*

$$
f'(x) = \frac{df}{dx} = \lim_{h\to 0}\frac{f(x+h) - f(x)}{h}
$$

Geometrically, it is the slope of the tangent line: take the line through two points of the curve and slide the second
point towards the first.

![derivative](figures/c1_derivative.png)

**Worked example, from the definition.** $f(x) = x^2$:

$$
\frac{(x+h)^2 - x^2}{h} = \frac{x^2 + 2xh + h^2 - x^2}{h} = 2x + h \;\xrightarrow{\;h\to 0\;}\; 2x
$$

At $x = 3$: the ratio is 7 for $h = 1$, 6.1 for $h = 0.1$, 6.01 for $h = 0.01$, and approaches 6 (measured).

**The one formula to remember** (the derivative as a *prediction*):

$$
\boxed{f(x+h) \approx f(x) + f'(x)\,h} \quad\text{for small } h
$$

This *is* the cost-sensitivity idea from 3Blue1Brown Chapter 3. Its error shrinks like $h^2$. For $f = x^3$ at
$x = 1.7$, the error was $5\times10^{-2}$, $5\times10^{-4}$ and $5\times10^{-6}$ for $h = 0.1, 0.01, 0.001$ (measured).

**Notation.** $f'(x)$, $\frac{df}{dx}$ and $\frac{d}{dx}f$ mean the same thing. With several inputs we write $\partial$
instead of $d$ (§4).

**Computing a derivative by nudging** (what every gradient check does). The right panel above shows two ways:

| | Formula | Error |
|---|---|---|
| forward difference | $\frac{f(x+h) - f(x)}{h}$ | shrinks like $h$ |
| **central** difference | $\frac{f(x+h) - f(x-h)}{2h}$ | shrinks like $h^2$ (the $h^2$ terms cancel) |

Too large an $h$ and the curve bends between the points; too small and the computer's rounding (about 16 digits) takes
over. For central differences $h \approx 10^{-5}$ is the sweet spot (error $10^{-11}$ measured). That is why our
gradient checks use $\varepsilon = 10^{-5}$.

**The rules.** You never use the limit in practice; you use these (each derived from the limit once, and each checked by
`checks.py`):

| Rule | Formula | Why (sketch) |
|---|---|---|
| constant | $\frac{d}{dx}c = 0$ | it doesn't move |
| power | $\frac{d}{dx}x^n = n\,x^{n-1}$ | expand $(x+h)^n = x^n + n x^{n-1}h + \ldots$; only the $h^1$ term survives |
| constant multiple | $\frac{d}{dx}\,c\,f = c\,f'$ | scaling $f$ scales its slope |
| sum | $(f + g)' = f' + g'$ | slopes add |
| product | $(fg)' = f'g + fg'$ | the chain rule with two paths (§3) |
| quotient | $(f/g)' = (f'g - fg')/g^2$ | product rule on $f \cdot g^{-1}$ |
| exponential | $\frac{d}{dx}e^x = e^x$ | the one function that is its own slope |
| logarithm | $\frac{d}{dx}\ln x = 1/x$ | inverse of $e^x$ |

**In deep learning:** every "∂C/∂w" is this: how much the cost changes per unit nudge of one weight.

---

## §2 Derivatives of the functions networks use

![activations](figures/c2_activations.png)

**Sigmoid**, $\sigma(z) = \dfrac{1}{1 + e^{-z}}$. Derivation (write it as $(1 + e^{-z})^{-1}$, use the power rule
and the chain rule):

$$
\sigma'(z) = -1\cdot(1 + e^{-z})^{-2}\cdot(-e^{-z}) = \frac{e^{-z}}{(1+e^{-z})^2}
= \underbrace{\frac{1}{1+e^{-z}}}_{\sigma(z)}\cdot\underbrace{\frac{e^{-z}}{1+e^{-z}}}_{1 - \sigma(z)}
\;\Rightarrow\; \boxed{\sigma'(z) = \sigma(z)\,\big(1 - \sigma(z)\big)}
$$

Its largest value is **0.25**, at $z = 0$ (measured over $z \in [-10, 10]$). Each sigmoid layer multiplies the
gradient by at most 0.25: after 10 layers, at most $0.25^{10} \approx 10^{-6}$. That is the **vanishing gradient**.

**tanh**: $\tanh'(z) = 1 - \tanh^2(z)$, at most 1, still flat at both ends.

**ReLU**, $\max(0, z)$: derivative **1 if $z > 0$, 0 if $z < 0$** (at exactly 0 it is undefined; frameworks use 0).
A slope of exactly 1 means no shrinking, which is why deep networks use ReLU.

**Costs** (with output $a$ and target $y$):

| Cost | Value | Derivative with respect to $a$ |
|---|---|---|
| squared error (3Blue1Brown) | $(a - y)^2$ | $2(a - y)$ |
| cross-entropy | $-[y\ln a + (1-y)\ln(1-a)]$ | $\dfrac{a - y}{a(1-a)}$ |

**A small miracle:** put cross-entropy after a sigmoid and use the chain rule. The $a(1-a)$ cancels $\sigma'(z)$:

$$
\frac{\partial C}{\partial z} = \frac{a - y}{a(1-a)}\cdot a(1-a) = \boxed{a - y}
$$

No $\sigma'$ left, so no vanishing when the output is confidently wrong (right panel). The same happens for
**softmax + cross-entropy**: $\partial C/\partial z = p - y$ (§5). This is why classifiers use them.

---

## §3 The chain rule: rates multiply, paths add

**One path.** If $y$ depends on $u$ and $u$ depends on $x$:

$$
\boxed{\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}}
$$

*Why:* nudge $x$ by $h$. Then $u$ moves by about $\frac{du}{dx}h$, and that moves $y$ by about
$\frac{dy}{du}\cdot\frac{du}{dx}h$. Rates multiply, like gears: if gear B turns 3× as fast as A, and C turns 2× as
fast as B, then C turns 6× as fast as A.

**Several paths.** If $x$ affects $y$ through several intermediate values $u_1, u_2, \ldots$, multiply along each path,
then **add** the paths:

$$
\boxed{\frac{dy}{dx} = \sum_i \frac{\partial y}{\partial u_i}\cdot\frac{du_i}{dx}}
$$

![chain rule](figures/c3_chain_rule.png)

The product rule is just this with two paths: $y = u \cdot v$ with $u = x^2$, $v = \sin x$ gives
$v\cdot 2x + u\cdot\cos x$ (checked).

**Worked example: one neuron with a cost.** $C = (\sigma(wx + b) - y)^2$ with $w = 0.8$, $b = -0.3$, $x = 1.5$, $y = 1$.
Name the steps, $z = wx + b$, $a = \sigma(z)$, $C = (a - y)^2$, then multiply the local rates:

| Step | Value | Local derivative |
|---|---|---|
| $z = wx + b$ | 0.900 | $\partial z/\partial w = x = 1.5$, $\;\partial z/\partial b = 1$ |
| $a = \sigma(z)$ | 0.7109 | $\partial a/\partial z = \sigma'(z) = 0.2055$ |
| $C = (a - y)^2$ | 0.0836 | $\partial C/\partial a = 2(a - y) = -0.5781$ |

$$
\frac{\partial C}{\partial w} = \frac{\partial C}{\partial a}\cdot\frac{\partial a}{\partial z}\cdot\frac{\partial z}{\partial w}
= (-0.5781)(0.2055)(1.5) = -0.1782
\qquad
\frac{\partial C}{\partial b} = (-0.5781)(0.2055)(1) = -0.1188
$$

Both match nudging to $10^{-11}$. **This is backpropagation for one neuron.** A whole network is the same thing with
more steps (multiply) and more neurons (add over paths).

**Why compute it backwards?** Every weight's chain *ends* with the same factors ($\partial C/\partial a$, then
$\sigma'$, ...). Starting from the cost and walking backwards, you compute each shared factor once and reuse it. That
reuse is the whole trick of backprop (Chapter 4 discussion).

---

## §4 Partial derivatives and the gradient

**Partial derivative.** With several inputs, $\dfrac{\partial f}{\partial x}$ means: nudge $x$ only, **hold every
other input fixed**. Geometrically: slice the surface along one axis and take that curve's slope.

Example: $f(x, y) = x^2y + 3y$.
$\;\partial f/\partial x = 2xy$ (treat $y$ as a constant); $\;\partial f/\partial y = x^2 + 3$ (treat $x$ as a constant).

**Gradient** = all the partial derivatives in one vector:

$$
\nabla f = \left(\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \ldots, \frac{\partial f}{\partial x_n}\right)
$$

At $(2, 1)$: $\nabla f = (4, 7)$ (checked). For our network, $\nabla C$ has **13,002** entries, one per weight and bias.

![gradient](figures/c4_gradient.png)

**Three facts about the gradient** (right two panels):
1. **Rate in any direction.** Moving in a unit direction $u$, $f$ changes at the rate $\nabla f \cdot u$ (the
   *directional derivative*). Measured: along $u = (0.6, 0.8)$ the rate was 8.0, which equals $(4, 7)\cdot(0.6, 0.8)$.
2. **It points straight uphill.** $\nabla f \cdot u = |\nabla f|\,|u|\cos\theta$ is largest when $\theta = 0$, i.e.
   $u$ along $\nabla f$ (Cauchy–Schwarz). Checked by brute force: out of 20,000 random directions, the steepest was
   (0.496, 0.868), and $\nabla f/|\nabla f| = (0.496, 0.868)$.
3. **It is perpendicular to the contour lines** (the directions along which $f$ doesn't change, $\nabla f\cdot u = 0$).

So $-\nabla f$ is the **steepest way down**. Gradient descent is just: $w \leftarrow w - \eta\,\nabla C(w)$.

---

## §5 Vectors and matrices (the part most courses skip)

A layer computes $z = Wx + b$, with $W$ of shape $(n_\text{out}, n_\text{in})$. We need $\partial C/\partial W$ for a
scalar cost $C$.

**Rule 1: the gradient has the same shape as the thing you differentiate with respect to.** One number per entry:
$\partial C/\partial W$ is $(n_\text{out}, n_\text{in})$ like $W$, $\partial C/\partial b$ is like $b$.

**Rule 2: do it with indices, then recognise the matrix form.** Let $\delta = \partial C/\partial z$ (a vector, one
entry per output). Since $z_j = \sum_k W_{jk}x_k + b_j$:

- $\partial z_j/\partial W_{jk} = x_k$, and $W_{jk}$ affects only $z_j$ (one path), so
  $\dfrac{\partial C}{\partial W_{jk}} = \delta_j\,x_k$. In matrix form: $\boxed{\dfrac{\partial C}{\partial W} = \delta\,x^\top}$
  (an *outer product*: column times row).
- $\partial z_j/\partial b_j = 1$, so $\boxed{\dfrac{\partial C}{\partial b} = \delta}$.
- $\partial z_j/\partial x_k = W_{jk}$, but $x_k$ feeds *every* $z_j$ (many paths, so add):
  $\dfrac{\partial C}{\partial x_k} = \sum_j W_{jk}\,\delta_j$. In matrix form: $\boxed{\dfrac{\partial C}{\partial x} = W^\top\delta}$.

![matrix gradient](figures/c5_matrix_gradient.png)

**Rule 3: element-wise functions give element-wise products.** If $a = \sigma(z)$ is applied entry by entry, then
$\partial C/\partial z = \partial C/\partial a \odot \sigma'(z)$, where $\odot$ means "multiply entry by entry".

**Rule 4: a batch adds up.** With images as the columns of $X$ and the cost averaged over $B$ images,
$\partial C/\partial W = \Delta X^\top / B$: the outer products of all images, summed in one matrix multiply.

**The Jacobian.** For a vector function, the matrix of all partial derivatives $J_{jk} = \partial z_j/\partial x_k$. For
$z = Wx + b$ the Jacobian is $W$ itself (checked). The chain rule for vectors multiplies Jacobians; $W^\top\delta$ is
exactly "Jacobian-transposed times the incoming gradient", which is what every autograd engine computes.

All of these were checked entry by entry against nudging (largest difference $\sim10^{-10}$), including
**softmax + cross-entropy**, where $\partial C/\partial z = p - y$.

**Put rules 2 and 3 together and you have the four backprop equations:**

$$
\delta^{(L)} = \nabla_a C \odot \sigma'(z^{(L)}),\qquad
\delta^{(l)} = W^{(l+1)\top}\delta^{(l+1)} \odot \sigma'(z^{(l)}),\qquad
\frac{\partial C}{\partial W^{(l)}} = \delta^{(l)}a^{(l-1)\top},\qquad
\frac{\partial C}{\partial b^{(l)}} = \delta^{(l)}
$$

---

## §6 Second derivative, curvature, Taylor

**Second derivative** $f''(x)$: the derivative of the derivative, i.e. how fast the *slope* changes = **curvature**.
Large $f''$: a sharp valley. Small: a gentle one. Negative: curving down (a hill).

**Taylor expansion:** near $x$, every smooth function looks like a line, then a parabola:

$$
f(x + h) \approx f(x) + f'(x)\,h + \tfrac12 f''(x)\,h^2
$$

Measured for $\cos$ at $0.5$, $h = 0.3$: the first-order guess is off by $3.7\times10^{-2}$, the second-order guess by
$2.4\times10^{-3}$.

![taylor and curvature](figures/c6_taylor_curvature.png)

**With many inputs**, the second derivatives form the **Hessian** matrix $H_{ij} = \partial^2 C/\partial w_i\partial w_j$:

$$
C(w + \Delta) \approx C(w) + \nabla C^\top\Delta + \tfrac12\,\Delta^\top H\,\Delta
$$

Its eigenvalues are the curvatures along its principal directions. All positive: a bowl (minimum); mixed signs: a
saddle (Chapter 2 discussion). Example: $x^2 + 3xy + 5y^2$ has $H = \begin{pmatrix}2 & 3\\ 3 & 10\end{pmatrix}$, with
eigenvalues 1 and 11: a bowl, but 11× steeper in one direction than the other.

**Where it is used in deep learning:**
1. **The learning-rate limit.** On $C = \frac12\lambda w^2$, a gradient step gives $w \leftarrow (1 - \eta\lambda)w$,
   which shrinks only if $|1 - \eta\lambda| < 1$, i.e. $\eta < 2/\lambda$ (right panel). In many dimensions the
   steepest curvature sets the limit: $\eta < 2/\lambda_{max}$. Checked on the example above (limit 0.18):
   $\eta = 0.164$ converged to $10^{-8}$, $\eta = 0.200$ blew up to $10^{8}$.
2. **Newton's method** jumps straight to the bottom of the parabola: $\Delta = -f'/f''$, or $-H^{-1}\nabla C$. Too
   expensive for millions of weights ($H$ has $n^2$ entries), which is why we use gradient descent, with Adam as a
   cheap per-weight curvature estimate.
3. **Pruning (Optimal Brain Damage):** removing weight $w_q$ raises the cost by about $\frac12 H_{qq}w_q^2$. That is
   this Taylor expansion with $\nabla C \approx 0$ at a minimum
   ([pruning §5](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/01-pruning/README.md#5-criteria-which-weights-to-prune)).

---

## Cheat sheet

| Need | Formula |
|---|---|
| derivative as prediction | $f(x+h) \approx f(x) + f'(x)h$ |
| numerical check | $\dfrac{f(x+h) - f(x-h)}{2h}$, $h \approx 10^{-5}$ |
| power / exp / log | $nx^{n-1}$ / $e^x$ / $1/x$ |
| sigmoid | $\sigma' = \sigma(1-\sigma) \le 0.25$ |
| ReLU | $1$ if $z > 0$ else $0$ |
| squared error | $\partial/\partial a\,(a-y)^2 = 2(a-y)$ |
| sigmoid + cross-entropy, softmax + cross-entropy | $\partial C/\partial z = a - y$ (or $p - y$) |
| chain rule | multiply along a path, add over paths |
| gradient | vector of partials; steepest uphill; $-\nabla C$ = steepest down |
| layer $z = Wx + b$ | $\partial C/\partial W = \delta x^\top$, $\;\partial C/\partial b = \delta$, $\;\partial C/\partial x = W^\top\delta$ |
| element-wise $a = \sigma(z)$ | $\partial C/\partial z = \partial C/\partial a \odot \sigma'(z)$ |
| Taylor (2nd order) | $C(w + \Delta) \approx C + \nabla C^\top\Delta + \frac12\Delta^\top H\Delta$ |
| learning-rate limit | $\eta < 2/\lambda_{max}$ |

## Check questions

1. From the limit definition, show that $\frac{d}{dx}x^3 = 3x^2$.
2. Why is the central difference more accurate than the forward difference? (Hint: write the Taylor expansion of
   $f(x+h)$ and $f(x-h)$ and subtract.)
3. Derive $\tanh'(z) = 1 - \tanh^2(z)$ using $\tanh(z) = 2\sigma(2z) - 1$.
4. $C = (\mathrm{ReLU}(wx + b) - y)^2$. Write $\partial C/\partial w$. What happens to it when $wx + b < 0$? (This is
   the "dead ReLU" problem.)
5. Why does $\partial C/\partial x$ need a sum, while $\partial C/\partial W_{jk}$ does not?
6. What shape is $\partial C/\partial W^{(1)}$ in our 784-16-16-10 network? Why must it be that shape?
7. Along the gradient direction, how fast does $f$ change? Along a direction perpendicular to it?
8. On $C = \frac12(w_1^2 + 100\,w_2^2)$, what is the largest safe learning rate, and why will $w_1$ then converge
   slowly?

## Where each idea appears in this repo

| Idea | Used in |
|---|---|
| derivative as sensitivity | [3B1B Ch 3, Q1](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-3) |
| numerical gradient | P02, `gradient_check()` in `nn_from_scratch.py` |
| σ' ≤ 0.25 | [vanishing gradient, Ch 1 Q6](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-1) |
| chain rule, backprop | [3B1B Ch 4 discussion](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-4), P03 |
| gradient, steepest descent | [3B1B Ch 2 discussion](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-2) |
| Hessian, saddles, η < 2/λ | [3B1B Ch 2 discussion](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-2) |
