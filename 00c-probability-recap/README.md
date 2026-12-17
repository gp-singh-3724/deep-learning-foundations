# 00c · Probability recap: only what deep learning needs

Where probability shows up in a neural network:
- The output layer produces **probabilities** (softmax).
- The cost functions are **negative log-likelihoods** (that is where "cross-entropy" comes from).
- Mini-batch gradients are **random averages**.
- Initialisation, dropout and shuffling are **random sampling**.

This page builds the ideas from zero and shows where each one is used. Every claim is **checked numerically** by
[`code/checks.py`](code/checks.py) (exact formulas, or large simulations). Figures and the MNIST experiments:
[`code/make_figures.py`](code/make_figures.py). Practice: **[P00c](../practice/p00c_probability/exercise.py)**.

```bash
.venv/bin/python 00c-probability-recap/code/checks.py          # every claim, checked
.venv/bin/python practice/p00c_probability/check.py            # your own code
```

```mermaid
flowchart LR
    B["§1 Probability,<br/>conditional, Bayes"] --> E["§2 Expectation,<br/>variance"]
    E --> A["§3 Averages:<br/>LLN, CLT"]
    B --> S["§4 Softmax"]
    S --> L["§5 Likelihood<br/>→ cost functions"]
    L --> I["§6 Entropy,<br/>cross-entropy, KL"]
    I --> C["§7 Are the probabilities<br/>honest? (calibration)"]
    E -.-> INIT(["init: Var = 1/n"])
    A -.-> SGD(["SGD noise ∝ 1/√B"])
    L -.-> MSE(["MSE and<br/>cross-entropy costs"])
    I -.-> KD(["distillation,<br/>quantization calibration"])
```

**Optional reading:** *Mathematics for Machine Learning* (free), chapter 6: https://mml-book.com ·
3Blue1Brown, "Bayes theorem": https://www.youtube.com/watch?v=HZGCoVF3YvM

---

## §1 Probability, conditional probability, Bayes

A **probability** is a number in $[0, 1]$ for how likely an event is. Over all possible outcomes the probabilities sum to
1. A **random variable** is a quantity whose value is random: a die roll, a pixel's noise, a sampled mini-batch.

| Rule | Formula | Example (a fair die) |
|---|---|---|
| total is 1 | $\sum_x P(x) = 1$ | six outcomes of 1/6 each |
| AND, for independent events | $P(A, B) = P(A)\,P(B)$ | two sixes in a row: 1/36 |
| **conditional** ("given") | $P(A \mid B) = \dfrac{P(A, B)}{P(B)}$ | $P(>3 \mid \text{even}) = \frac{2/6}{3/6} = \frac23$ (simulated: 0.668) |

**Bayes' rule** turns a conditional around:

$$
P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}
$$

*Classic example (simulated on 2 million people):* a condition affects 1% of people, and a test is 95% accurate both
ways. If you test positive, the chance you have it is only **16%**: the 5% false alarms from the 99% healthy people
outnumber the true positives. The *prior* matters.

**In deep learning:** a classifier's output is $P(\text{class} \mid \text{image})$, a conditional probability. Bayes is
behind priors, class imbalance, and Bayesian views of regularisation (weight decay = a Gaussian prior on the weights).

---

## §2 Expectation and variance

![distributions](figures/p1_distributions.png)

**Expectation** (mean) $\mathbb E[X] = \sum_x x\,P(x)$ (an integral for continuous $X$): the long-run average.
**Variance** $\mathrm{Var}[X] = \mathbb E[(X - \mathbb E X)^2] = \mathbb E[X^2] - (\mathbb E X)^2$: the spread.
**Standard deviation** $= \sqrt{\mathrm{Var}}$, in the same units as $X$.

| Rule | Formula | Checked by simulation |
|---|---|---|
| linearity (*always*) | $\mathbb E[aX + bY + c] = a\,\mathbb E X + b\,\mathbb E Y + c$ | 17.007 vs 17 |
| scaling | $\mathrm{Var}[aX] = a^2\,\mathrm{Var}[X]$ | 36.19 vs 36 |
| **independent** variables add | $\mathrm{Var}[X + Y] = \mathrm{Var}X + \mathrm{Var}Y$ | 13.01 vs 13 |
| so a sum of $n$ independent terms | $\mathrm{Var} = n\,\sigma^2$, std $= \sqrt n\,\sigma$ | 27.89 vs 28 for $n = 784$ |

**This is the maths of initialisation.** A neuron at the start computes $z = \sum_{i=1}^{n} w_i a_i$. With independent
zero-mean terms, $\mathrm{Var}[z] = n\,\mathrm{Var}(w)\,\mathrm{Var}(a)$. Choosing $\mathrm{Var}(w) = 1/n$ keeps
$\mathrm{Var}[z] \approx 1$ in every layer, whatever its width (measured: 0.999). That is **Xavier** initialisation;
**He** uses $2/n$ to make up for ReLU zeroing half the inputs.

The four distributions you meet (figure above): **Bernoulli** (one yes/no: dropout), **categorical** (one of $K$
classes: the classifier's output), **Gaussian** $\mathcal N(\mu, \sigma^2)$ (initialisation, noise), **uniform**
(initialisation).

---

## §3 Averages: law of large numbers and central limit theorem

Average $B$ independent samples, $\bar X = \frac1B\sum X_i$:

$$
\mathbb E[\bar X] = \mu \;\;\text{(unbiased)},\qquad \mathrm{std}[\bar X] = \frac{\sigma}{\sqrt B}
$$

![averages](figures/p2_averages.png)

- **Law of large numbers:** the average settles on the expectation as $B$ grows (middle panel).
- **Central limit theorem:** whatever the shape of the original distribution (here a very skewed exponential), the
  average is close to **Gaussian**. Measured: the mean of 64 skewed samples falls within ±1.96 standard deviations
  95.2% of the time, as a Gaussian should (95%).
- Measured spreads for B = 1, 4, 32 and 256: 2.00, 0.99, 0.35, 0.125, exactly $2/\sqrt B$.

**This is the maths of SGD.** A mini-batch gradient is the average of $B$ per-image gradients. So it is
**unbiased** (right on average) with noise $\propto 1/\sqrt B$. To halve the noise you need 4× the batch (measured on
the real network in [Chapter 3, Q5](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-3)).

---

## §4 Softmax: scores → probabilities

The last layer produces arbitrary real numbers $z_1, \ldots, z_K$ ("**logits**"). Softmax turns them into a
categorical distribution:

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

![softmax](figures/p3_softmax.png)

| Property | Why | Checked |
|---|---|---|
| every $p_i > 0$, and $\sum p_i = 1$ | exponentials are positive; divide by the total | ✓ |
| only **differences** of scores matter | $p_i/p_j = e^{z_i - z_j}$; adding a constant to all $z$ changes nothing | ✓ |
| the "soft" version of argmax | the biggest score gets the biggest share, smoothly | ✓ |
| **temperature** $T$: $p_i \propto e^{z_i/T}$ | $T \to 0$: one-hot argmax; $T \to \infty$: uniform | ✓ |
| 2 classes: softmax = sigmoid | $\frac{e^{z}}{e^{z} + e^0} = \sigma(z)$ | ✓ |

**Numerical stability:** $e^{1000}$ overflows (measured: the naive formula returns NaN). Since only differences
matter, compute $e^{z_i - \max z}$ instead. Every framework does this.

**Temperature is used everywhere:** LLM sampling ("creativity"), knowledge distillation (a high $T$ reveals the
teacher's "dark knowledge" about which wrong classes are close), and calibration (§7).

---

## §5 Likelihood: where cost functions come from

The **likelihood** of a model is how probable it makes the data we actually observed:
$L(\theta) = \prod_i P(\text{data}_i \mid \theta)$. **Maximum likelihood** picks the parameters $\theta$ that make the
data most probable.

**Why logs.** A product of thousands of numbers below 1 underflows. Measured: 10,000 probabilities multiply to
$5\times10^{-324}$, the smallest number a float64 can hold, so the information is gone. The sum of their logs is a
perfectly ordinary −3128.7. Logs turn products into sums and do not change where the maximum is. We *minimise* the
**negative log-likelihood (NLL)**:

$$
\text{NLL}(\theta) = -\sum_i \log P(\text{data}_i \mid \theta)
$$

![likelihood](figures/p4_likelihood.png)

**Every standard cost function is an NLL:**

| If you assume the target is... | NLL becomes | Used for |
|---|---|---|
| Gaussian: $y \sim \mathcal N(f(x), \sigma^2)$ | $\frac{1}{2\sigma^2}\sum (y - f(x))^2 + \text{const}$ = **squared error** | regression |
| Bernoulli: $y \sim \text{Bernoulli}(p)$ | $-\sum [y\log p + (1-y)\log(1-p)]$ = **binary cross-entropy** | yes/no |
| Categorical: $y \sim \text{Cat}(p_1..p_K)$ | $-\sum \log p_{y}$ = **cross-entropy** | classification |

*Derivation of the first row:* $\log \mathcal N(y; \mu, \sigma^2) = -\frac{(y - \mu)^2}{2\sigma^2} - \log(\sigma\sqrt{2\pi})$.
The second term does not depend on $\mu$, so maximising the likelihood is exactly minimising $\sum(y - \mu)^2$.
Checked: the same $\mu$ (3.092, the sample mean) minimises both. For a coin, the maximum-likelihood $p$ is the
fraction of heads (0.307).

So the 3Blue1Brown network's squared-error cost secretly assumes Gaussian noise on its outputs. That is an odd
assumption for class labels, and the reason classifiers use cross-entropy instead.

---

## §6 Entropy, cross-entropy, KL divergence

![information](figures/p6_information.png)

**Surprise** of an outcome with probability $p$: $-\log_2 p$ bits (a 1-in-8 event = 3 bits).

| Quantity | Formula | Meaning |
|---|---|---|
| **entropy** | $H(p) = -\sum_x p(x)\log p(x)$ | average surprise; the uncertainty of $p$ itself |
| **cross-entropy** | $H(p, q) = -\sum_x p(x)\log q(x)$ | average surprise if the truth is $p$ but you *believe* $q$ |
| **KL divergence** | $\mathrm{KL}(p\Vert q) = \sum_x p(x)\log\dfrac{p(x)}{q(x)}$ | the *extra* surprise from believing $q$ |

$$
\boxed{H(p, q) = H(p) + \mathrm{KL}(p\,\Vert\,q)}
$$

Facts (all checked): a fair coin has 1 bit of entropy; uniform over 10 digits has $\log_2 10 = 3.32$ bits (the
maximum); a certain outcome has 0. $\mathrm{KL} \ge 0$ always (10,000 random pairs), and it is **not symmetric**
($\mathrm{KL}(p\Vert q) = 0.085$ vs $\mathrm{KL}(q\Vert p) = 0.092$), so it is not a true distance.

**Why training "minimises cross-entropy":** $H(p)$ is fixed by the data, so minimising cross-entropy = minimising KL =
making the model's distribution match the truth. With a one-hot label it collapses to $-\log p_{\text{correct}}$, the
NLL of §5. It is computed stably as $\mathrm{logsumexp}(z) - z_y$, and its gradient is
$\mathrm{softmax}(z) - \mathrm{onehot}(y)$ (checked; derived in
[calculus recap §2](../00b-calculus-recap/README.md#2-derivatives-of-the-functions-networks-use)).

**In efficient ML:** knowledge **distillation** trains a small student by minimising KL to a big teacher's softened
outputs. **Quantization** tools pick clipping ranges by minimising the KL between the original and quantized
activation distributions (TensorRT's calibration).

---

## §7 Are the network's probabilities honest? (measured on MNIST)

A 784-256-10 ReLU network trained with cross-entropy on 10,000 images for 60 epochs (long enough to memorise them).
Test accuracy 95.39%.

![uncertainty and calibration](figures/p5_mnist_uncertainty_calibration.png)

**Uncertainty (left).** The entropy of the predicted distribution, per test image:

| | Count | Mean entropy | Mean confidence |
|---|---|---|---|
| right answers | 9,539 | **0.08 bits** | 0.982 |
| wrong answers | 461 | **0.83 bits** | 0.764 |

The network *knows* when it is unsure: entropy is 10× higher on its mistakes. That makes entropy useful for flagging
inputs for a human, or for skipping the rest of the network early on easy inputs (early-exit networks, an edge-AI
technique).

**Calibration (middle and right).** A network is *calibrated* if, among the images it labels with 80% confidence, 80%
are right. The **expected calibration error (ECE)** is the average gap. As trained, the bars sit **below** the
diagonal: the network is **overconfident** (ECE 1.81%), the typical result of training until the training set is
memorised. **Temperature scaling** fixes it: divide the logits by one number $T$, fitted on held-out data. $T = 1.39$
reduced ECE to **0.16%** and the test NLL from 0.170 to 0.153, with accuracy unchanged (dividing by $T$ never changes
the argmax) (Guo et al. 2017).

---

## Cheat sheet

| Concept | Formula | In a network |
|---|---|---|
| conditional | $P(A\mid B) = P(A,B)/P(B)$ | output = $P(\text{class}\mid\text{image})$ |
| Bayes | $P(A\mid B) = P(B\mid A)P(A)/P(B)$ | priors, class imbalance |
| linearity | $\mathbb E[aX + bY] = a\mathbb EX + b\mathbb EY$ | the mini-batch gradient is unbiased |
| independent variances add | $\mathrm{Var}[\sum_1^n X_i] = n\sigma^2$ | init: $\mathrm{Var}(w) = 1/n$ (Xavier), $2/n$ (He) |
| average of $B$ | std $= \sigma/\sqrt B$, about Gaussian (CLT) | SGD noise |
| softmax | $p_i = e^{z_i}/\sum e^{z_j}$, subtract max | output layer; temperature |
| NLL | $-\sum\log P(\text{data}\mid\theta)$ | every cost function |
| Gaussian NLL | $\propto\sum(y - f)^2$ | MSE |
| cross-entropy | $-\log p_y = \mathrm{logsumexp}(z) - z_y$; gradient $p - y$ | classification |
| entropy / KL | $H(p,q) = H(p) + \mathrm{KL}(p\Vert q)$, KL ≥ 0 | uncertainty; distillation; quantization calibration |
| calibration | ECE; fix with temperature $T$ | trustworthy confidence |

## Check questions

1. You roll two dice. What is $P(\text{sum} = 7)$? What is $P(\text{sum} = 7 \mid \text{first die} = 3)$? Are the
   events independent?
2. In the Bayes example, what is $P(\text{sick}\mid\text{positive})$ if the condition affects 10% of people instead?
3. A layer has $n = 256$ inputs with variance 1. Which weight variance keeps the output variance at 1? With ReLU?
4. Batch size 64 gives gradient noise $s$. Which batch size gives $s/4$?
5. Compute softmax$(2, 0)$ by hand. Then softmax$(102, 100)$. Why are they equal?
6. Show that, with a Gaussian assumption and fixed $\sigma$, maximum likelihood equals least squares.
7. The model gives the correct class probability 0.5. What is the cross-entropy cost (in nats, using ln)? And for 0.05?
8. Why does dividing the logits by $T$ never change the accuracy but can change the calibration?

## Where each idea appears in this repo

| Idea | Used in |
|---|---|
| variance of sums, init | [3B1B Ch 1, Q5](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-1), [linear algebra §2](../00a-linear-algebra-recap/README.md#2-the-dot-product--one-neuron) |
| $1/\sqrt B$ noise, SGD | [3B1B Ch 3, Q5](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-3) |
| cross-entropy vs squared error | [3B1B Ch 3, Q1](../01-3blue1brown-neural-networks/README.md#discussion-my-questions-after-chapter-3) |
| softmax + cross-entropy gradient | [calculus recap §2, §5](../00b-calculus-recap/README.md) |
| distillation, quantization calibration | [efficient-ml-learning](https://github.com/gp-singh-3724/efficient-ml-learning) (chapters 02–03) |

Next: [00d · Number representation](../00d-number-representation/README.md).
