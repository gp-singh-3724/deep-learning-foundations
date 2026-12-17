# 00 · Foundations 1: 3Blue1Brown "Neural networks"

> **Goal:** understand what a neural network computes, how it learns (gradient descent) and the exact mathematics of
> backpropagation. Then prove it by running the same network, written from scratch in NumPy.

**Series:** [3Blue1Brown, "Neural networks" playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
(each lesson also has a written version on [3blue1brown.com](https://www.3blue1brown.com/lessons/gradient-descent/)).

**Companion code:** [`code/nn_from_scratch.py`](code/nn_from_scratch.py). It builds the exact network from the videos
(784 → 16 → 16 → 10, sigmoid, squared-error cost) in NumPy, with **no** deep-learning library. Run it from the repo root:

```bash
.venv/bin/python 01-3blue1brown-neural-networks/code/nn_from_scratch.py     # ~1 min
```

**From scratch vs PyTorch, side by side:** [`code/scratch_vs_pytorch.py`](code/scratch_vs_pytorch.py) writes the same
network twice: (A) NumPy only, even reading MNIST's raw bytes; (B) PyTorch. Both start from identical weights; it proves
they compute the same gradients (differences ~1e-17), then trains both. Its docstring lists changes to try in both
versions (layer sizes, learning rate, ReLU, cross-entropy) to feel what the library saves you.

```bash
.venv/bin/python 01-3blue1brown-neural-networks/code/scratch_vs_pytorch.py --epochs 3 --hidden 16,16 --lr 3.0   # ~10 s
```

> **Maths prerequisites, recapped from zero:** [00a · Linear algebra](../00a-linear-algebra-recap/README.md) (vectors,
> matrices, eigenvalues: useful from Chapter 1) and [00b · Calculus](../00b-calculus-recap/README.md) (derivatives,
> chain rule, gradient: needed for Chapters 2–4) and [00c · Probability](../00c-probability-recap/README.md) (softmax,
> cross-entropy, why mini-batch noise ∝ 1/√B).

## How to study each chapter
1. Watch the video once without stopping.
2. Re-watch with this page open; copy the key equations by hand on paper.
3. Read the matching function in the code and run it.
4. Answer the check questions in your own words. We discuss them, then I write up the notes and push.

---

## Chapter 1: But what is a neural network?
**Video:** https://www.youtube.com/watch?v=aircAruvnKk (~19 min)

**Focus on:**
- A neuron holds **a number between 0 and 1** (its *activation*). Input layer: 784 neurons = 28×28 pixel brightness values.
- Each neuron in the next layer computes a **weighted sum** of the previous layer, adds a **bias**, and squashes the result:

$$
a^{(1)} = \sigma\!\left(W^{(1)} a^{(0)} + b^{(1)}\right), \qquad \sigma(z) = \frac{1}{1+e^{-z}}
$$

- Row $j$ of $W$ = the weights *into* neuron $j$. One matrix-vector product computes a whole layer at once.
  (Each weight times input is one [MAC](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/FAQ.md#q-what-is-a-mac-is-it-a-good-metric-to-measure).)
- **The whole network is just a function** with 13,002 knobs (weights + biases): 784 numbers in, 10 numbers out.
- The *hope*: layer 1 detects edges, layer 2 detects loops and lines, and the output layer detects digits.

**Code:** `Network.__init__`, `Network.forward`. Check that the program prints **13,002** parameters.

**Check questions:**
1. Count the 13,002 parameters yourself: how many weights and biases between each pair of layers?
2. What is the bias *for*? What would a neuron with a large negative bias do?
3. Why squash with a sigmoid? What would the network be if there were **no** squashing function at all? (hint: compose linear functions)
4. Modern networks use ReLU, $\max(0, z)$, instead of the sigmoid. The video mentions why. What is the reason?

---

## Chapter 2: Gradient descent, how neural networks learn
**Video / lesson:** https://www.3blue1brown.com/lessons/gradient-descent/

**Focus on:**
- The **cost** of one image = how wrong the 10 outputs are: $C_0 = \sum_{j=0}^{9}\left(a^{(L)}_j - y_j\right)^2$.
  The total cost $C$ = the average over all training images.
- $C$ is a function of all 13,002 parameters. Learning means **finding parameters that make $C$ small**.
- The gradient $\nabla C$ points uphill; step the other way:

$$
w \leftarrow w - \eta\, \frac{\partial C}{\partial w} \qquad (\eta = \text{learning rate})
$$

- Each component of $-\nabla C$ tells you **how sensitive** the cost is to that knob: which changes give the most bang for the buck.
- **Look at the analysis part** (the hidden neurons do *not* actually learn neat edges). Compare with our figure below.

**Code:** `Network.cost`, the update line inside `train()`.

**Check questions:**
5. Why do we square the differences instead of just adding them?
6. What happens if the learning rate $\eta$ is too large? Too small?
7. Why is it important that the cost function is *smooth* (and the activations continuous rather than on/off)?

**Also watch for** (the second half of the video):
- The **gradient vector has 13,002 entries**, one per knob. The *size* of each entry says how much that knob matters right now.
- **Local minima:** a ball rolling downhill stops in the nearest valley, not necessarily the deepest one.
- The **analysis**: what the trained network "understands" (pure noise still gets a confident answer).
- The ending: a network can **memorise random labels** (Zhang et al. 2017).

### Chapter 2 companion experiments (measured)
Code: [`code/ch2_experiments.py`](code/ch2_experiments.py) (~30 s). Practice: **P02** in [`practice/`](../practice/README.md).

**A. Rolling downhill.** The start decides the valley; the learning rate decides the walk.

![descent](figures/ch2_a_descent_1d.png)

Starting at w = −3.8 finds the deep valley (C = −0.48). Starting at 3.6 gets stuck in the shallow one (C = 1.23). A start
on the hilltop (0.3) barely moves, because the slope there is ≈ 0. A learning rate of 1.3 jumps clean over the hill.

**B. The gradient says which knobs matter.** These are the real gradients of our 13,002-knob network at its random start:

![gradient importance](figures/ch2_b_gradient_importance.png)

- **The top 10% of knobs carry 92% of the gradient.** At any moment, a few knobs matter far more than the rest.
- **121 of 784 pixels get exactly zero gradient.** They are the always-black border, so their weights *never* change.
  Gradient descent only adjusts knobs that affect the cost. (The same idea shows up in pruning: unused weights are free to remove.)

**C. A slice through the real landscape.** Walking in a straight line from the random weights (α = 0) to the trained
weights (α = 1), the cost falls from 2.45 to 0.08 and accuracy rises from 10% to 94%:

![landscape slice](figures/ch2_c_landscape_slice.png)

Along this line the valley is smooth with no bumps. The real landscape has 13,002 dimensions; this is a single straight cut through it.

**D. The video's ending: memorising random labels.** Same 10,000 images, labels shuffled at random, a big network (784-512-512-10):

![random labels](figures/ch2_d_random_labels.png)

| Labels | Training accuracy | Epochs to reach 99% | Test accuracy |
|---|---|---|---|
| true | 100% | 6 | **96.2%** |
| random | 97% (peaked above 99%) | 50 | **10.6%** (= guessing) |

The network has enough knobs to **memorise** nonsense, but it takes ~8× longer. With real structure in the data,
the descent is fast *and* the result generalises. Learning real patterns and memorising noise look the same on training
accuracy; only **test data** tells them apart.

---

## Chapter 3: Backpropagation, intuitively
**Video / lesson:** https://www.3blue1brown.com/lessons/backpropagation/

**Focus on:**
- For one training image, ask: "how should *each* output neuron change?" Then push those wishes **backwards**:
  every output neuron requests changes to the weights and activations of the layer before it.
- There are three ways to raise a neuron's activation: increase its **bias**, increase its **weights** (most effective from the
  brightest inputs: *"neurons that fire together wire together"*), or change the **previous activations**.
- Average the requested changes over all images to get the gradient.
- **Stochastic gradient descent:** use a random **mini-batch** (e.g. 32 images) per step instead of all 60,000. It is a
  noisier but far cheaper estimate of the gradient, "a drunk man stumbling quickly downhill instead of a careful
  hiker".

**Code:** the mini-batch loop in `train()` (`batch=32`).

**Check questions:**
8. Why is the change to a weight proportional to the activation of the neuron it comes from?
9. Why use mini-batches instead of the full gradient? What do we lose?

---

## Chapter 4: Backpropagation calculus (the core maths)
**Video:** https://www.youtube.com/watch?v=tIeHLnjs5U8 (~10 min)

**Focus on:** the chain rule along one chain of single neurons, then generalised with indices.
For the last layer, with $z^{(L)} = w^{(L)}a^{(L-1)} + b^{(L)}$, $a^{(L)} = \sigma(z^{(L)})$ and $C_0 = (a^{(L)} - y)^2$:

$$
\frac{\partial C_0}{\partial w^{(L)}}
= \underbrace{\frac{\partial z^{(L)}}{\partial w^{(L)}}}_{a^{(L-1)}}
\;\underbrace{\frac{\partial a^{(L)}}{\partial z^{(L)}}}_{\sigma'(z^{(L)})}
\;\underbrace{\frac{\partial C_0}{\partial a^{(L)}}}_{2(a^{(L)} - y)}
$$

Bias: the same, but $\partial z / \partial b = 1$. **Previous activation:** the same, but $\partial z / \partial a^{(L-1)} = w^{(L)}$.
This is the term that lets the error flow *backwards* into the earlier layers. With many neurons, a neuron in layer
$L{-}1$ influences the cost through *every* neuron of layer $L$, so **sum over the paths**:

$$
\frac{\partial C_0}{\partial a^{(L-1)}_k} = \sum_{j} w^{(L)}_{jk}\,\sigma'\!\left(z^{(L)}_j\right) 2\left(a^{(L)}_j - y_j\right)
$$

In matrix form (exactly what `backward()` implements), define $\delta^{(L)} = \partial C_0 / \partial z^{(L)}$:

$$
\delta^{(L)} = 2(a^{(L)} - y)\odot\sigma'(z^{(L)}),\qquad
\delta^{(l)} = \left(W^{(l+1)}\right)^{\!\top}\delta^{(l+1)}\odot\sigma'(z^{(l)}),\qquad
\frac{\partial C_0}{\partial W^{(l)}} = \delta^{(l)}\left(a^{(l-1)}\right)^{\!\top}
$$

**Code:** `Network.backward`, then `gradient_check()`, which **proves** the formulas. It nudges a weight by
$\pm\varepsilon$, measures how the cost changes, and compares with backprop.

**Check questions:**
10. Derive $\partial C_0 / \partial b^{(L)}$ yourself.
11. Why does $\partial C_0/\partial a^{(L-1)}$ need a **sum**, while $\partial C_0/\partial w^{(L)}_{jk}$ does not?
12. $\sigma'(z) = \sigma(z)(1-\sigma(z)) \le 0.25$. What happens to $\delta$ after passing back through 20 sigmoid layers?
    (This is the *vanishing gradient* problem.)
13. Why is backprop *efficient*? Compare with computing all 13,002 derivatives by nudging each weight one at a time.

---

## Results from the companion code (measured)

| | Value |
|---|---|
| Parameters | **13,002** (matches the video) |
| Untrained network | cost 3.05, accuracy 9.7% (= random guessing) |
| Gradient check, backprop vs finite differences | worst relative error **2.1 × 10⁻⁸**: backprop is correct |
| After 10 epochs of SGD (batch 32, $\eta = 3$) | **94.4% test accuracy** (the video quotes ~96% after tweaks) |

![learning curve](figures/learning_curve.png)

**What the first-layer neurons actually look for.** The video *hoped* for edges and loops. The reality matches the
video's own analysis: mostly blurry blobs. The network found a solution that works, not one that is human-readable.

![first layer weights](figures/first_layer_weights.png)

**Outputs**, and the surprise from Chapter 2: pure random noise is classified as "8" with 95% confidence, because the
network was only ever trained to choose between 10 digits.

![predictions](figures/predictions.png)

## Discussion: my questions after Chapter 1

All experiments: [`code/ch1_questions.py`](code/ch1_questions.py) (MNIST, ~1 min). Numbers below are measured.

### Q1. How do we decide the number of neurons and layers? Is accuracy related to it?

**There is no formula.** Theory tells us what is *possible*, data and budget tell us what is *sensible*, and
experiments decide.

**What theory says**
- **Universal approximation theorem** (Cybenko 1989, Hornik 1991): *one* hidden layer with enough neurons can
  approximate any continuous function as closely as you like. But it does not say *how many* neurons (it can be
  astronomically many) or whether gradient descent will find the right weights.
- **Depth is efficient:** some functions need exponentially many neurons in one layer but only a few in several layers
  (Telgarsky 2016). Example: $k$ ReLU layers can draw a zig-zag with $2^k$ teeth, while one layer needs about $2^k$ neurons.
  Deep networks reuse features: edges → parts → objects.
- **Parameter count** is fixed by the shape: $\sum_l (n_{l-1}+1)\,n_l$. For 784-16-16-10 that is
  $785\cdot16 + 17\cdot16 + 17\cdot10 = 13{,}002$.

**What our experiment shows** (3 epochs each):

![width and depth](figures/q1_width_depth.png)

| Model | Parameters | Test accuracy |
|---|---|---|
| no hidden layer (linear) | 7,850 | 91.8% |
| 1 hidden layer × 2 neurons | 1,600 | 56.7% (too narrow: a bottleneck) |
| 1 hidden × 16 | 12,730 | 92.7% |
| 1 hidden × 128 | 101,770 | 96.4% |
| 1 hidden × 512 | 407,050 | 97.5% |
| 2 hidden × 16 (the video) | 13,002 | 92.4% |
| 6 hidden × 16 | 14,090 | 89.6% (deeper is *worse* here) |

- **Width:** accuracy rises with diminishing returns: 4× the parameters for the last +0.5%. The train–test gap grows (98.4% vs 97.5%), which is the start of **overfitting**.
- **Depth:** on an easy task with narrow layers, extra depth does not help; it makes training harder.

**The factors that decide in practice**
1. **Task complexity:** MNIST is nearly solvable by a straight-line classifier (91.8%). ImageNet is not.
2. **Amount of data:** many parameters with little data leads to overfitting (memorising instead of learning).
3. **Budget:** memory, latency, energy. On an MCU this usually decides *first* (the whole point of this repo).
4. **Proven starting points:** reuse architectures that worked on similar problems (ResNet, MobileNet, transformers), then tune.
5. **Search:** grid / random search, or automatically with **Neural Architecture Search** (chapter 04 of the roadmap).
6. **Scaling laws** (Kaplan et al. 2020): for big models, loss falls as a smooth power law in parameters $N$:
   $L(N) \approx (N_c / N)^{\alpha}$, so you can *predict* the benefit of a bigger model from smaller ones.

---

### Q2. What do layers and neurons represent? What does an activation value mean? How do we choose them?

- **A neuron is a feature detector.** Its weights define a *pattern*. Its **activation** (0 to 1) is **how strongly that
  pattern is present in the current input**: 0.95 means "I see my pattern clearly", 0.02 means "not here".
- **A layer is a new description of the input.** Layer 0 describes the image as 784 pixel brightnesses. Layer 1
  describes it with 16 numbers ("how much of pattern 1, pattern 2, …"). The last layer describes it as 10 numbers:
  "how much does this look like a 0, a 1, …".
- **Activations are never chosen.** They are *computed* from the input every time: $a = \sigma(Wa_{prev} + b)$. A
  different image gives different activations. What we choose, by training, are the **weights and biases**, and those stay
  fixed after training.

Each layer re-arranges the images so the digits separate (2-D view of 3,000 test images; colour = true digit):

![representations](figures/q2_representations.png)

Linear probe (the best straight-line classifier trained on each layer's numbers): pixels **92.4%** (784 numbers) →
layer 1 **93.3%** (16 numbers) → layer 2 **92.9%** (16 numbers). Honest reading: MNIST is almost linearly separable
already, so the gain is small. The striking part is that layer 1 keeps (and slightly improves) the information
needed using **49× fewer numbers**. A layer is a learned, *compressed*, task-focused description.

---

### Q3. How does one layer affect the next?

Each neuron $j$ of layer $l$ takes a **weighted vote** of every neuron of layer $l-1$:

$$
a^{(l)}_j = \sigma\Big(\sum_k w_{jk}\, a^{(l-1)}_k + b_j\Big)
$$

- $w_{jk} > 0$: neuron $k$ **excites** neuron $j$ ("if you see my feature, you should fire too").
- $w_{jk} < 0$: neuron $k$ **inhibits** $j$.
- $|w_{jk}|$ is how strongly.
- A layer *only* sees the layer directly before it. Information flows **forward** (features), and during training the
  blame for errors flows **backward** (Chapters 3–4).
- The sensitivity of layer $l$ to layer $l-1$ is the matrix $\frac{\partial a^{(l)}}{\partial a^{(l-1)}} = \operatorname{diag}\!\big(\sigma'(z^{(l)})\big)\,W^{(l)}$.
  Across many layers these matrices **multiply**. That product is why gradients can vanish (Q6).

---

### Q4. Are they like radio knobs that we tune to find the station?

**Yes, for the weights and biases. No, for the activations.**
- **Knobs = weights and biases** (13,002 of them). **The sound you hear = the activations**: they result from the knob
  settings *and* the incoming signal (the image). You turn knobs, not sounds.
- Where the analogy breaks, and why it matters:

| Radio | Neural network |
|---|---|
| 1 knob | 13,002 knobs, all tuned **together** |
| tune for one station | one setting must work for **all 60,000 training images** at once |
| turn the knob, listen, adjust | trying settings is hopeless: 10 positions per knob = $10^{13002}$ combinations |
| your ear says "better / worse" | the **gradient** says, for **every knob at once**, which direction to turn and how much |

  Backprop gets all 13,002 directions for the cost of roughly one forward plus one backward pass. Nudging each knob
  separately to see what happens would need 13,002 runs per step.

---

### Q5. How do we choose the weights? Are they random?

They **start** random, then **training** sets them. The starting point matters a lot:

![initialisation](figures/q5_initialisation.png)

| Starting weights | Test accuracy after 3 epochs | Why |
|---|---|---|
| all zeros | 24.2% | **symmetry**: every neuron computes the same thing and gets the same gradient, so they stay identical forever (measured: all 16 identical) |
| all 0.5 | 11.4% | same symmetry problem |
| random but tiny, N(0, 0.001) | 20.9% | signals and gradients shrink towards 0 |
| random but too big, N(0, 1) | 89.2% | sigmoids saturate (σ' ≈ 0), so learning is slow |
| **random, scaled: N(0, 1/n_in)** | **93.7%** | keeps signals at a healthy size in every layer |

**The maths of the right scale.** For $z = \sum_{k=1}^{n} w_k a_k$ with independent, zero-mean weights:

$$
\operatorname{Var}(z) = n\,\operatorname{Var}(w)\,\mathbb{E}[a^2]
\quad\Rightarrow\quad
\operatorname{Var}(w) = \frac{1}{n_{in}}\ \text{(Xavier/LeCun)}, \qquad \operatorname{Var}(w) = \frac{2}{n_{in}}\ \text{(He, for ReLU, which zeroes half its inputs)}
$$

This keeps $\operatorname{Var}(z)$ the same from layer to layer, so signals neither explode nor die. This is **derived**, not guessed.

---

### Q6. Why sigmoid? Why did we move to ReLU? Is it hit and trial?

**Why any squashing at all?** Without it, layers collapse: $W_3(W_2(W_1x)) = (W_3W_2W_1)\,x$ is just *one* linear layer.
Measured: 784-16-16-10 with no activation reaches **92.1%**, the same as the plain linear model (91.8%). The nonlinearity is what lets depth add anything.

**Why the sigmoid first (1980s)?** For reasons, not by chance:
1. It is a *smooth* version of the on/off step of the early perceptron, so derivatives exist and gradient descent works.
2. Biology: a neuron's firing rate saturates between "off" and "maximum".
3. Probability: $\sigma(z)$ can be read as a probability, with $z$ the log-odds. This is logistic regression.

The 0-to-1 range is **not** essential: tanh (−1 to 1) and ReLU (0 to ∞) work too.

**Why ReLU replaced it (around 2010–2012).** Backprop multiplies by $\sigma'(z)$ at every layer, and $\sigma'(z) \le 0.25$:

![activations](figures/q6_activations.png)

Through 10 layers the learning signal shrinks by up to $0.25^{10} \approx 10^{-6}$. Measured in a 10-layer network at the start of training:

![vanishing gradient](figures/q6_vanishing_gradient.png)

| 10 hidden layers × 64 | Gradient at layer 1 vs last layer | Test accuracy after 3 epochs |
|---|---|---|
| sigmoid | **100,000,000× smaller** (3.5e-9 vs 0.43) | **11.3%** (does not learn) |
| ReLU | about the same size | **95.5%** |

ReLU, $\max(0,z)$, has slope **exactly 1** when active, so the gradient passes through unchanged. Bonus for
edge devices: it is a single comparison (no $e^{x}$), cheap in int8, and about half the activations are exactly 0 (sparsity).
Its downside is "dead" neurons stuck at 0, which motivated GELU and SiLU (used in transformers).

So it was **not** hit and trial. The vanishing-gradient problem was *analysed* mathematically (Hochreiter 1991;
Glorot & Bengio 2010), ReLU was proposed as the fix (Nair & Hinton 2010), and experiments confirmed it (AlexNet 2012
trained ~6× faster with ReLU).

---

### Q7. Why the bias? Is it the same for every neuron?

The bias is the neuron's **threshold**: the neuron fires when $\sum_k w_k a_k > -b$. Geometrically, a neuron splits its
input space with the boundary $w\cdot a + b = 0$. **Without** $b$ that boundary must pass through the origin. A single
neuron learning "fire when $x > 3$" cannot do it without a bias:

![bias](figures/q7_bias.png)

- **Every neuron has its own bias**, learned like the weights: 16 + 16 + 10 = **42 biases** in the video's network, all different.
- Mathematically a bias is just a weight on an extra input that is always 1.
- **Honest result:** on MNIST, removing all 42 biases changed almost nothing (**90.46% vs 90.41%**). In a multi-layer
  network other neurons can partly compensate, and MNIST is easy. Biases are kept anyway because they cost almost
  nothing (42 of 13,002 parameters) and matter a lot in harder or smaller models.
- **Exception:** a layer followed by BatchNorm does not need its bias, because BN's own shift ($\beta$) does the same job.
  This is the same BatchNorm interaction we met in [pruning §8b](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/01-pruning/README.md#8b-is-pruning-just-trial-and-error).

---

### Q8. Is deep learning all just hit and trial?

**No. It is an experimental science guided by mathematics.** It is a lot like embedded engineering: datasheet theory
plus bench measurements. Three layers:

| Kind | Examples (from today) |
|---|---|
| **Derived from maths** | backprop (the chain rule), weight-init scale (variance argument, Q5), why nonlinearity is needed (Q6), ReLU fixing vanishing gradients (Q6), cross-entropy loss (maximum likelihood) |
| **Guaranteed by theory** | universal approximation (Q1); gradient descent converges on convex problems |
| **Found by experiment, explained later (or still open)** | how many layers and neurons (Q1); learning rates; why huge networks generalise instead of memorising (still an open research question) |

Even the experimental part is **systematic, not random**: controlled comparisons that change one thing at a time
(exactly what `ch1_questions.py` does), hyperparameter search, and **scaling laws**. OpenAI predicted GPT-4's final loss
in advance from small models trained with up to 10,000× less compute. That is prediction, not trial.

Honest summary: the *recipe* (architecture sizes, many training tricks) is still largely empirical. The *mechanisms*
(how and why learning works) are mathematical, and theory is catching up with practice. That gap is where much
research happens.

## Discussion: my questions after Chapter 2

All experiments: [`code/ch2_questions.py`](code/ch2_questions.py) (~1 min). Numbers are measured.

### Q1. Is minimising the cost the final goal? Local vs global minima, n dimensions, over- and underfitting

**1a. The cost is not the real goal; it is a stand-in.** The real goal is to do well on **images we have never seen**.
We can only measure the cost on the training images, so we minimise that and *hope* it carries over (more in Q3).
This is why reaching the lowest possible training cost can even be *bad* (overfitting, 1d).

**1b. Local vs global minimum: we do not need the global minimum, and in big networks it barely matters.**

Three facts, each measured or proved:

*(i) In high dimensions, bad local minima are rare; saddles are common.* At a flat point ($\nabla C = 0$) the curvature in
each of the $n$ directions is given by the eigenvalues of the Hessian $H = \nabla^2 C$:

$$
\text{minimum: all } \lambda_i > 0 \qquad \text{maximum: all } \lambda_i < 0 \qquad \text{saddle: mixed signs}
$$

If each sign were a coin flip, a flat point would be a minimum with probability $2^{-n}$. That is 1 in 4 for $n = 2$, but
about 1 in $10^{3914}$ for our 13,002 knobs. Most flat points in a big network are **saddles** (Dauphin et al. 2014), and
a saddle has a downhill direction, so descent can leave it. The noise in *stochastic* gradient descent helps:

![saddle](figures/q2a_saddle.png)

Starting next to the saddle, plain gradient descent needed **149 steps** to escape; with a little noise, **55**.

*(ii) There are many minima, and they are equally good.* We trained the video's network from 8 different random starts:

![many minima](figures/q2b_many_minima.png)

| | Result |
|---|---|
| test accuracy across the 8 runs | **93.20% ± 0.24%**: practically identical |
| final cost | 0.096 ± 0.003 |
| distance between the 8 weight vectors | **76** (the vectors themselves have length ~55): completely different solutions |
| cost halfway between solution 1 and 2 | 0.81 (vs 0.10 at each end): separate valleys with a hill between |

One reason: **symmetry**. Swap two hidden neurons (with their weights) and the network computes exactly the same
function, so every solution has $16! \times 16! \approx 4\times10^{26}$ identical copies. For large networks, theory and
experiment agree that the local minima SGD finds have cost close to the global one (Choromanska et al. 2015).

*(iii) The global minimum of the **training** cost is often the memorising solution* (see 1d), which is not what we want.

**1c. How gradient descent works in $n$ dimensions.** Exactly as in 2-D, with vectors:

$$
w \leftarrow w - \eta\,\nabla C(w), \qquad \nabla C = \left(\frac{\partial C}{\partial w_1}, \ldots, \frac{\partial C}{\partial w_n}\right)
$$

*Why the gradient is the steepest direction (proof).* Moving a tiny step in a unit direction $u$ changes the cost at the
rate $D_u C = \nabla C \cdot u$. By the Cauchy–Schwarz inequality, $\nabla C \cdot u \le \|\nabla C\|\,\|u\| = \|\nabla C\|$,
with equality only when $u = \nabla C / \|\nabla C\|$. So $\nabla C$ is the steepest way up, and $-\nabla C$ the steepest way down.

*Why each step lowers the cost.* By Taylor: $C(w - \eta\nabla C) \approx C(w) - \eta\,\|\nabla C\|^2 < C(w)$ for a small enough $\eta$.

*How small is "small enough"?* Near a minimum, the cost looks like a bowl $C \approx \tfrac12\lambda w^2$, where $\lambda$ is the
curvature. One step gives $w \leftarrow w - \eta\lambda w = (1 - \eta\lambda)\,w$. This shrinks only if $|1 - \eta\lambda| < 1$:

$$
\boxed{\;0 < \eta < \frac{2}{\lambda_{max}}\;}
$$

The **steepest** direction sets the speed limit. Measured on the two-knob bowl from P02 (curvatures 2 and 5, so the limit is 0.4):

![learning-rate limit](figures/q2c_lr_limit.png)

η = 0.39 converges and η = 0.41 diverges. When curvatures differ a lot (a long narrow valley), the flat directions crawl
while the steep ones zig-zag. That is exactly what **momentum** and **Adam** were invented to fix.

**1d. Overfitting and underfitting**

![polynomial](figures/q2d_polynomial.png)

| | Training error | Error on new data | Meaning |
|---|---|---|---|
| **Underfitting** (degree 1) | high (0.245) | high (0.242) | model too simple to capture the pattern |
| **Good fit** (degree 3) | low (0.038) | low (0.042) | learned the pattern |
| **Overfitting** (degree 9) | lowest (0.018) | **huge (3.56)** | memorised the noise in the training points |

Overfitting in a real network (784-512-512-10, only 1,000 training images):

![overfitting](figures/q2d_overfitting.png)

| | Training cost at end | Test cost: best → end | Best test accuracy |
|---|---|---|---|
| no regularisation | 0.00003 | 0.42 (epoch 6) → **0.72** | 89.1% |
| weight decay | 0.0008 | 0.38 → **0.40** | 90.1% |
| dropout 50% | 0.0002 | 0.38 (epoch 10) → 0.76 | 90.7% |

The training cost falls to almost zero while the **test cost turns back up**: the network becomes over-confident on what it
memorised. Accuracy hides this; the cost shows it.

**How each problem is handled:**

| Problem | Symptom | Remedies |
|---|---|---|
| **Underfitting** | training *and* test error both high | bigger model, train longer, better features, lower regularisation |
| **Overfitting** | training error ≪ test error | **more data** (best), data augmentation (shifted/rotated copies), **weight decay** ($C + \lambda\|w\|^2$ keeps weights small and smooth), **dropout** (randomly switch neurons off, so no single neuron can memorise), **early stopping** (stop when the *validation* cost is lowest), smaller model |

The key practice: hold out a **validation set** that is never trained on, and watch it. That is how you notice overfitting.

---

### Q2. What does gradient descent correspond to in the brain? Does the brain minimise a cost?

**The analogy:**
- *weight* ↔ **synapse strength**
- *learning* ↔ **synaptic plasticity**: synapses strengthen (LTP) or weaken (LTD) with experience

That part is solid neuroscience. **Whether the brain does gradient descent with backprop is an open question.**

**Why exact backprop is hard for a brain:**
1. **Weight transport:** backprop sends errors backwards through $W^\top$, the *same* weights used forwards. Real synapses
   are one-way, and no known pathway copies forward weights into a backward one (Grossberg 1987; Crick 1989).
2. **Non-local error:** a synapse deep inside would need precise information about the final output error.
3. **Separate phases:** backprop needs a clean forward pass, then a backward pass.

**What the brain might do instead** (all are forms of reducing an error):

| Idea | What it says |
|---|---|
| **Hebbian learning** (Hebb 1949) | "neurons that fire together wire together": a purely *local* rule, no error signal |
| **Reward prediction error** (Schultz, Dayan & Montague 1997) | dopamine neurons fire in proportion to *(reward received − reward expected)*: a measured error signal that drives learning |
| **Predictive coding** (Rao & Ballard 1999; Friston) | the brain constantly predicts its inputs and adjusts to **minimise prediction error**: cost minimisation in a broad sense; it can approximate backprop with only local signals (Whittington & Bogacz 2017) |
| **Feedback alignment** (Lillicrap et al. 2016) | send errors back through **fixed random** connections instead of $W^\top$, and learning still works |

We tested feedback alignment on MNIST (784-64-64-10, 8 epochs):

![feedback alignment](figures/q2e_feedback_alignment.png)

| Training method | Test accuracy |
|---|---|
| backprop (errors sent back through $W^\top$) | **97.2%** |
| **feedback alignment** (errors sent back through *random* fixed weights) | **92.5%** |
| only the last layer learns (no error reaches the hidden layers) | 62.1% |

Exact weights are **not** required: random feedback wiring gets most of the way, because the forward weights gradually
*align* themselves with the random feedback. This is one reason neuroscientists take error-driven learning in the brain
seriously (review: Lillicrap et al., "Backpropagation and the brain", 2020).

**Why we need gradient descent at all (in the artificial network):** something must set 13,002 knobs. Random search is
hopeless ($10^{13002}$ settings). The gradient tells every knob which way to move at once. It is simply the most efficient
known way to tune millions of parameters.

**Honest summary:** the brain clearly learns from errors and very likely minimises something like prediction error. It
almost certainly does *not* run textbook backprop. Artificial neurons are a cartoon of real ones (inspiration, not a
model). How the brain assigns credit to billions of synapses is one of the big open questions shared by neuroscience and AI.

---

### Q3. Is this cost minimisation what we call "learning"?

**Almost. Learning = minimising the cost (optimisation) *and* doing well on new data (generalisation).**

A classic definition (Tom Mitchell, 1997): *a program learns from experience E with respect to task T and performance
measure P if its performance on T, measured by P, improves with E.* The performance that counts is on **future** inputs.

Formally, what we *want* to minimise is the expected cost over all possible images (the **true risk**). What we *can*
minimise is the average over our $N$ training images (the **empirical risk**):

$$
R(w) = \mathbb{E}_{(x,y)\sim\text{world}}\big[\,\ell(f_w(x), y)\,\big]
\qquad\qquad
\hat R(w) = \frac{1}{N}\sum_{i=1}^{N} \ell(f_w(x_i), y_i)
$$

Training minimises $\hat R$ (**empirical risk minimisation**). Learning has succeeded when $R$ is small too. The difference
$R - \hat R$ is the **generalisation gap**.

```mermaid
flowchart LR
    D["training data<br/>(a sample of the world)"] --> O["OPTIMISATION<br/>gradient descent makes<br/>training cost small"]
    O --> G{"GENERALISATION<br/>small cost on NEW data too?"}
    G -- yes --> L["LEARNING ✓<br/>found the real pattern"]
    G -- no --> M["MEMORISING ✗<br/>overfitting"]
```

Our own experiments show the two can split apart:
- **Random labels** (Chapter 2 experiment D): the training cost was driven to almost zero (97% training accuracy), but test
  accuracy was 10.6%. **Minimisation without learning.**
- **Overfitting** (Q1d above): the training cost kept falling while the test cost *rose* (0.42 → 0.72).

So 3Blue1Brown's "learning = minimising a cost function" is the right **mechanism**. Learning in the full sense also
needs good data, a model with the right built-in assumptions (for example, convolutions for images), and regularisation,
checked on data the model never saw.

## Discussion: my questions after Chapter 3

All experiments: [`code/ch3_questions.py`](code/ch3_questions.py) (pure NumPy, ~30 s). Numbers are measured.

Notation for one layer: $z_j = \sum_k w_{jk}\,a_k + b_j$, $\;a_j = \sigma(z_j)$, and $\delta_j = \partial C / \partial z_j$
("how much the cost wants $z_j$ to change").

### Q1. Does the cost value tell how sensitive it is to each weight and bias? What is the significance of the cost function?

**No. The cost *value* says how wrong the network is. The *gradient* says how sensitive the cost is to each knob.** They are
different things:

| | What it is | Size |
|---|---|---|
| cost $C$ | how badly the network does, averaged over the images | **1 number** (0.1074 after one epoch) |
| gradient $\nabla C$ | for each knob, how much $C$ changes per unit nudge | **13,002 numbers**, one per weight and bias |

The same cost value can come with a steep or a flat slope (left panel). At a minimum, the cost can be anything while every
slope is 0:

![cost vs gradient](figures/q3a_cost_vs_gradient.png)

The gradient really is the sensitivity. Nudging a weight by 0.05 changes the cost by (gradient × 0.05):

| Weight nudged by +0.05 | Predicted $\Delta C = \frac{\partial C}{\partial w}\cdot 0.05$ | Measured $\Delta C$ |
|---|---|---|
| the most sensitive weight | +0.000123 | +0.000125 |
| a weight from a pixel that is black in all 1,000 images | 0 | 0 |

**Why the cost function matters:**
1. **It defines the goal.** The network becomes good at whatever the cost rewards, and at nothing else.
2. **It must be smooth (differentiable).** Accuracy is what we care about, but it is a step function: a tiny nudge almost
   never changes a prediction, so its gradient is 0 almost everywhere and tells the knobs nothing. The cost is a smooth
   stand-in for accuracy.
3. **Its shape decides how hard each mistake pushes** (middle panel). When the right output is 1 but the network says
   0.001 (confidently wrong), the video's squared error gives a push of only $2(a-y)\sigma'(z) \approx 0.002$, because
   $\sigma'$ is nearly 0 there. **Cross-entropy**, $C = -[y\ln a + (1-y)\ln(1-a)]$, cancels the $\sigma'$ and gives
   $\delta = a - y \approx -1$, a strong push. That is why classifiers today use cross-entropy (with softmax).
   *Honest result:* on this small network it made little difference (3 epochs: 94.15% squared error vs 94.48%
   cross-entropy). The advantage shows up mainly when many outputs are saturated and confidently wrong.
4. **On held-out data, the cost measures learning** (Chapter 2, Q3).

---

### Q2. Is backpropagation just an iterative cost-minimisation loop?

**No. Backpropagation is the *gradient calculator*. The *loop* is gradient descent.** Backprop runs once inside every step
of the loop:

```mermaid
flowchart LR
    A["take a mini-batch"] --> F["FORWARD pass<br/>compute activations, cost"]
    F --> B["BACKPROPAGATION<br/>one backward pass:<br/>all 13,002 partial derivatives"]
    B --> U["GRADIENT DESCENT step<br/>w ← w − η·∇C"]
    U --> A
```

Backprop is not iterative and does not minimise anything: it is a single pass from the last layer to the first, applying
the chain rule. Each layer's $\delta$ is computed from the next layer's $\delta$, reusing it instead of recomputing:

$$
\delta^{(l)} = \left(W^{(l+1)}\right)^{\!\top}\delta^{(l+1)}\odot\sigma'\!\left(z^{(l)}\right)
$$

**Why it matters: speed.** The obvious alternative is to nudge each knob separately and measure the cost (Chapter 2's
numerical gradient). Measured on 1,000 images:

| Method | Time for one gradient | Per epoch (1,875 steps) |
|---|---|---|
| forward pass only (for scale) | 0.48 ms | |
| **backprop** (forward + backward) | **0.70 ms** | 1.3 s |
| nudging each of the 13,002 knobs | 15.3 s | **8.0 hours** |

Backprop was **21,886× faster** and gave the same numbers (relative difference $6\times10^{-10}$). Backprop's cost is
about 1–3 forward passes *no matter how many parameters there are*. Nudging costs one forward pass *per parameter*. For
GPT-scale models (billions of parameters), backprop is the only reason training is possible at all.

---

### Q3. We have three levers: b, W and a (really only b and W). How does each act? Is there a set relationship?

Yes, an exact one. For neuron $j$, the chain rule gives all three levers from the same $\delta_j$:

$$
\boxed{\frac{\partial C}{\partial b_j} = \delta_j}
\qquad
\boxed{\frac{\partial C}{\partial w_{jk}} = a_k\,\delta_j}
\qquad
\boxed{\frac{\partial C}{\partial a_k} = \sum_j w_{jk}\,\delta_j}
$$

| Lever | Effect on $z_j$ | What it means |
|---|---|---|
| **bias** $b_j$ | $\partial z_j/\partial b_j = 1$ | always works, by the same amount, whatever the input |
| **weight** $w_{jk}$ | $\partial z_j/\partial w_{jk} = a_k$ | works **in proportion to how active the input neuron is**. A weight from a dark pixel ($a_k = 0$) gets *no* change: "neurons that fire together wire together" |
| **activation** $a_k$ | $\partial z_j/\partial a_k = w_{jk}$ | not a knob: the request is passed *backwards* and carried out by layer $k$'s own weights and bias. This is the "back" in backpropagation |

So the **set relationship** is: *weight gradient = input activation × bias gradient*, exactly. A bias is just a weight
from an imaginary neuron that is always on ($a = 1$). Verified on one image, over all 12,544 first-layer weights, the
largest difference was exactly 0:

![levers](figures/q3c_levers.png)

The gradient for a neuron's 784 weights is a picture of the digit itself: only the lit pixels (21% here) get any change.

There is **no fixed relationship between the *values*** of $b$ and $W$; both are learned. They do work as a pair, though:
the neuron switches at $w\cdot a = -b$, so the bias sets the threshold *on the scale set by the weights*. Multiply both by
10 and the threshold stays the same, but the switch becomes sharper.

---

### Q4. Is a weight how strongly the previous neuron relates to this one? Is a bias a threshold to cross?

**Both are good mental models, with a caveat on weights.**

**Weight = the signed strength of the connection.** Positive weights *excite* (k active → push j up). Negative weights
*inhibit*. A large $|w|$ is a strong influence. Measured on the trained network, the layer-1 → layer-2 weights against how
the two neurons actually co-vary on test images:

![weight and bias meaning](figures/q3d_weight_bias_meaning.png)

Correlation **r = 0.87**: strongly related, but **not identical**. A weight is a neuron's influence *given all the other
inputs*, not a standalone "relatedness" score. Two inputs that carry the same information can split the work in many
ways, and a weight can be large while the input is rarely active. (This is also why weight size alone is an imperfect
guide to what can be pruned; see [pruning §5](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/01-pruning/README.md#5-criteria-which-weights-to-prune).)

**Bias = (minus) the threshold.** The neuron is "on" ($a > 0.5$) when

$$
\sum_k w_{jk}\,a_k + b_j > 0 \iff \sum_k w_{jk}\,a_k > -b_j
$$

For layer-2 neuron 14, $b = +0.63$, so it switches on when the weighted sum exceeds $-0.63$. That happened for 39.6% of
test images. The histogram (right) is bimodal: this neuron has learned to sort images into two groups, with the
threshold between them. A **positive bias** means "easy to switch on"; a **negative bias** means "needs strong evidence".
This mirrors a real neuron, which fires only when its membrane potential crosses a threshold (about −55 mV), although a
real neuron's threshold is not learned the same way.

---

### Q5. What is a mini-batch, and why does it matter? Is it just for parallelism? What is stochastic gradient descent?

**Definitions:**
- **Full-batch gradient descent:** each step uses the gradient averaged over *all* 60,000 images. Exact, but one step
  costs a full pass over the data.
- **Stochastic gradient descent (SGD):** each step uses a **random** sample ("stochastic" = random). Originally one
  image per step; today "SGD" usually means mini-batch SGD.
- **Mini-batch:** the random sample used for one step, typically 32–512 images.
- **Iteration / step:** one update. **Epoch:** one pass over all training images (60,000 / 32 = 1,875 steps).

The mini-batch gradient is an **unbiased** estimate of the true gradient (correct on average). Its noise shrinks like
$1/\sqrt{B}$:

$$
\mathbb{E}[g_B] = \nabla C, \qquad \text{noise} \propto \frac{\sigma}{\sqrt{B}}
$$

![mini-batch](figures/q3e_minibatch.png)

| Batch size $B$ | 1 | 16 | 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|---|
| direction similarity to the true gradient (cosine) | 0.04 | 0.12 | 0.27 | 0.46 | 0.73 | 0.92 |
| relative error | 25.5 | 7.8 | 3.9 | 1.9 | 0.96 | 0.45 |

From 16 on, every 4× bigger batch halves the error, exactly $1/\sqrt{B}$. To halve the noise you pay 4× the compute.

**Same compute budget (3 epochs = 180,000 images processed):**

| Batch | Steps | Time (CPU) | Time per image | Test accuracy |
|---|---|---|---|---|
| 1 | 180,000 | 10.1 s | 56 µs | 92.2% |
| **32** | **5,625** | **0.5 s** | **3.0 µs** | **94.2%** |
| 1,000 | 180 | 0.3 s | 1.6 µs | 77.5% |
| 60,000 (full batch) | 3 | 0.5 s | 2.6 µs | 11.6% |

Raising the learning rate did not rescue the big batches: $B = 1{,}000$ with $\eta = 10$ reached 41.4%; with
$\eta = 30$ (and full batch with $\eta = 30$ or $100$) it diverged to ~10%.

**So it is not just parallelism. Mini-batches matter for four reasons:**
1. **More updates for the same compute.** Learning comes from *steps*. A noisy direction that is roughly right, taken
   1,875 times per epoch, beats an exact direction taken once.
2. **Parallel hardware.** Processing 32 images costs barely more than processing 1, because the matrix maths runs in
   parallel (on a GPU even more so). Measured: 56 µs per image at $B = 1$ vs 3 µs at $B = 32$. Very small batches waste
   the hardware.
3. **Noise helps.** It shakes the network out of saddles (Chapter 2: 149 → 55 steps) and tends to favour wide, flat
   minima, which generalise better.
4. **Memory.** The whole dataset (and its activations) rarely fits in memory. A mini-batch always does.

The sweet spot (32–512 for most problems) balances these. Very large batches *can* work with extra care: Goyal et al.
(2017) trained ImageNet with batch 8,192 in one hour by scaling the learning rate with the batch size and warming it up.
That is how big models are trained across many GPUs.

*This is the "drunk man stumbling quickly downhill instead of a careful hiker" from the video, measured.*

## Discussion: my questions after Chapter 4

All code: [`code/ch4_backprop_explained.py`](code/ch4_backprop_explained.py) (~10 s). It prints every number below and
checks itself against finite differences and against PyTorch.

> **Practice note:** P03 asks you to write `backward()` yourself. Try it before reading the code in Q2; this is the
> reference to check against afterwards.

### Q1. The chain rule, and every partial derivative in our network

**The chain rule in one line.** If $C$ depends on $a$, $a$ on $z$, and $z$ on $w$, a small nudge to $w$ ripples through:

$$
\frac{dC}{dw} = \frac{dC}{da}\cdot\frac{da}{dz}\cdot\frac{dz}{dw}
$$

*Intuition:* rates multiply, like gears. If $z$ moves 0.5 units per unit of $w$, $a$ moves 0.24 per unit of $z$, and $C$
moves −0.83 per unit of $a$, then $C$ moves $0.5 \times 0.24 \times (-0.83)$ per unit of $w$.

**Step 1: the video's chain of single neurons.** Three layers, one neuron each, input $a_0 = 1$, target $y = 1$:

![chain rule graph](figures/q4a_chain_rule_graph.png)

| Forward | Value | Backward | Local derivative | $\partial C/\partial(\cdot)$ |
|---|---|---|---|---|
| $z_1 = w_1 a_0 + b_1$ | 0.300 | $\partial C/\partial a_3 = 2(a_3 - y)$ | | −0.8305 |
| $a_1 = \sigma(z_1)$ | 0.574 | $\delta_3 = \partial C/\partial a_3 \cdot \sigma'(z_3)$ | $\sigma'(z_3) = 0.243$ | −0.2017 |
| $z_2 = w_2 a_1 + b_2$ | −0.289 | $\partial C/\partial w_3 = \delta_3 \cdot a_2$ | $\partial z_3/\partial w_3 = a_2$ | −0.0863 |
| $a_2 = \sigma(z_2)$ | 0.428 | $\partial C/\partial a_2 = \delta_3 \cdot w_3$ | $\partial z_3/\partial a_2 = w_3$ | −0.3025 |
| $z_3 = w_3 a_2 + b_3$ | 0.342 | $\delta_2 = \partial C/\partial a_2 \cdot \sigma'(z_2)$ | $\sigma'(z_2) = 0.245$ | −0.0741 |
| $a_3 = \sigma(z_3)$ | 0.585 | $\partial C/\partial a_1 = \delta_2 \cdot w_2$ | $w_2 = -1.2$ | +0.0889 |
| $C = (a_3 - y)^2$ | 0.1724 | $\partial C/\partial w_1 = \delta_1 \cdot a_0$ | | **+0.0217** |

Written out in full, the first weight's derivative is a product of **7 local derivatives**, one per edge of the chain:

$$
\frac{\partial C}{\partial w_1}
= \underbrace{a_0}_{\partial z_1/\partial w_1}\cdot
\underbrace{\sigma'(z_1)}_{\partial a_1/\partial z_1}\cdot
\underbrace{w_2}_{\partial z_2/\partial a_1}\cdot
\underbrace{\sigma'(z_2)}_{\partial a_2/\partial z_2}\cdot
\underbrace{w_3}_{\partial z_3/\partial a_2}\cdot
\underbrace{\sigma'(z_3)}_{\partial a_3/\partial z_3}\cdot
\underbrace{2(a_3 - y)}_{\partial C/\partial a_3} = +0.0217
$$

Nudging each knob by $\pm10^{-6}$ agreed with every chain-rule value to $3.6\times10^{-11}$. Notice also that each
$\sigma' \le 0.25$ shrinks the signal: $|\partial C/\partial w_3| = 0.086$, but $|\partial C/\partial w_1| = 0.022$. Over
many layers this becomes the *vanishing gradient*.

**Step 2: every partial derivative for our 784-16-16-10 network.** For layer $l$ (1, 2, 3), neuron $j$, input $k$:

$$
z^{(l)}_j = \sum_k w^{(l)}_{jk}\,a^{(l-1)}_k + b^{(l)}_j,\qquad a^{(l)}_j = \sigma\!\left(z^{(l)}_j\right),\qquad
C_0 = \sum_{j=0}^{9}\left(a^{(3)}_j - y_j\right)^2
$$

| Partial derivative | Value | Where it comes from |
|---|---|---|
| $\partial C_0/\partial a^{(3)}_j$ | $2(a^{(3)}_j - y_j)$ | derivative of a square |
| $\partial a^{(l)}_j/\partial z^{(l)}_j$ | $\sigma'(z^{(l)}_j) = a^{(l)}_j(1 - a^{(l)}_j)$ | derivative of the sigmoid |
| $\partial z^{(l)}_j/\partial w^{(l)}_{jk}$ | $a^{(l-1)}_k$ | the input on that connection |
| $\partial z^{(l)}_j/\partial b^{(l)}_j$ | $1$ | |
| $\partial z^{(l)}_j/\partial a^{(l-1)}_k$ | $w^{(l)}_{jk}$ | the connection's weight |

*Sigmoid derivative, derived:* $\sigma(z) = (1 + e^{-z})^{-1}$, so
$\sigma'(z) = e^{-z}/(1 + e^{-z})^2 = \sigma(z)\,\big(1 - \sigma(z)\big)$.

Chaining them, with $\delta^{(l)}_j = \partial C_0/\partial z^{(l)}_j$:

$$
\begin{aligned}
\delta^{(3)}_j &= 2\left(a^{(3)}_j - y_j\right)\sigma'\!\left(z^{(3)}_j\right) && \text{output error}\\
\delta^{(l)}_k &= \sigma'\!\left(z^{(l)}_k\right)\sum_j w^{(l+1)}_{jk}\,\delta^{(l+1)}_j && \text{error passed back (sum over every path)}\\
\frac{\partial C_0}{\partial w^{(l)}_{jk}} &= a^{(l-1)}_k\,\delta^{(l)}_j, \qquad \frac{\partial C_0}{\partial b^{(l)}_j} = \delta^{(l)}_j && \text{the knobs}\\
\frac{\partial C}{\partial w} &= \frac{1}{n}\sum_{\text{images}}\frac{\partial C_0}{\partial w} && \text{average over the mini-batch}
\end{aligned}
$$

Why a **sum** when passing back? Neuron $k$ in layer 2 feeds *all 10* output neurons, so it affects the cost along 10
paths. Its total effect is the sum over those paths. A layer-1 weight reaches the cost along $16 \times 10 = 160$ paths.

**In matrix form, with the shapes for one mini-batch of $B = 32$** (columns = images):

| Layer | $\delta^{(l)} = \partial C_0/\partial z^{(l)}$ | $\partial C/\partial W^{(l)} = \delta^{(l)} a^{(l-1)\top}/B$ | $\partial C/\partial b^{(l)}$ | passed back: $W^{(l)\top}\delta^{(l)}$ |
|---|---|---|---|---|
| 3 | $2(a^{(3)} - y)\odot\sigma'(z^{(3)})$: (10, 32) | (10, 16) | (10, 1) | (16, 32) |
| 2 | $W^{(3)\top}\delta^{(3)}\odot\sigma'(z^{(2)})$: (16, 32) | (16, 16) | (16, 1) | (16, 32) |
| 1 | $W^{(2)\top}\delta^{(2)}\odot\sigma'(z^{(1)})$: (16, 32) | (16, 784) | (16, 1) | not needed |

Every gradient has **exactly the shape of its parameter**, as it must: one number per knob.

---

### Q2. How does backprop really work, and why does it matter? Code for backprop and gradient descent

**The algorithm, for one mini-batch:**
1. **Forward:** compute and *store* every $z^{(l)}$ and $a^{(l)}$, layer by layer.
2. **Output error:** $\delta^{(3)} = 2(a^{(3)} - y)\odot\sigma'(z^{(3)})$.
3. **Backward:** for $l = 3, 2, 1$: record $\partial C/\partial W^{(l)} = \delta^{(l)}a^{(l-1)\top}$ and
   $\partial C/\partial b^{(l)} = \delta^{(l)}$, then pass the error back:
   $\delta^{(l-1)} = W^{(l)\top}\delta^{(l)}\odot\sigma'(z^{(l-1)})$.

**The trick: reuse.** Each layer's $\delta$ is computed *once* and shared by every weight that needs it. Without
reuse, each of the 12,544 layer-1 weights would sum 160 path products on its own. With it, the whole backward pass is a
few matrix multiplications, about the cost of a forward pass. This is **reverse-mode automatic differentiation**.

**Code: backprop** (from the script; one row of the table above per line):

```python
def backward(W, b, X, Y):
    B = X.shape[1]
    z, a = forward(W, b, X)                       # 1. forward pass, keep every z and a
    T = np.eye(10)[Y].T                           #    one-hot targets y, shape (10, B)
    dW, db = [None] * 4, [None] * 4
    dC_da = 2 * (a[3] - T)                        # 2. ∂C0/∂a(3)
    for l in (3, 2, 1):                           # 3. backward, last layer first
        delta = dC_da * sigma_prime(z[l])         #    δ(l) = ∂C0/∂a(l) ⊙ σ'(z(l))
        dW[l] = delta @ a[l - 1].T / B            #    ∂C/∂W(l) = δ(l) a(l-1)ᵀ, averaged over the batch
        db[l] = delta.mean(axis=1, keepdims=True) #    ∂C/∂b(l) = δ(l), averaged
        dC_da = W[l].T @ delta                    #    ∂C0/∂a(l-1) = W(l)ᵀ δ(l): hand the error back
    return dW, db
```

**Code: gradient descent** (mini-batch SGD; backprop is one line inside the loop):

```python
def gradient_descent(W, b, X, Y, lr=3.0, batch=32, epochs=3):
    for epoch in range(epochs):
        order = np.random.permutation(X.shape[1])          # shuffle every epoch
        for k in range(0, X.shape[1], batch):
            i = order[k:k + batch]                         # a random mini-batch
            dW, db = backward(W, b, X[:, i], Y[i])         # 1. backprop: the gradient
            for l in (1, 2, 3):                            # 2. step downhill
                W[l] -= lr * dW[l]                         #    w ← w − η ∂C/∂w
                b[l] -= lr * db[l]                         #    b ← b − η ∂C/∂b
    return W, b
```

**Measured:**

| Check | Result |
|---|---|
| backprop vs finite differences (60 random weights) | worst relative error $3\times10^{-6}$ |
| our NumPy backprop vs **PyTorch autograd** | largest difference $5.6\times10^{-17}$: identical (floating-point level) |
| 3 epochs of gradient descent (5,625 steps) | **93.93%** test accuracy |
| backprop vs nudging each knob (Chapter 3, Q2) | **21,886× faster** |

**Why it matters:**
1. **It makes training possible.** Backprop computes all $N$ derivatives for the cost of about 2–3 forward passes,
   whatever $N$ is. Nudging costs $N$ forward passes. For a model with a billion parameters, that is the difference
   between hours and the age of the universe.
2. **It is what every framework does.** `loss.backward()` in PyTorch runs exactly this algorithm on any network you
   write; it matched ours to $10^{-17}$. You never write it by hand again, but now you know what it does.
3. **It is general.** The same chain rule works for any differentiable building block: convolutions, attention, anything.
4. **History.** Reverse-mode differentiation: Linnainmaa (1970). Applied to neural networks: Werbos (1974). Made famous:
   Rumelhart, Hinton & Williams (1986). It is the engine of all modern deep learning.
5. **Its cost is memory** (important for my research area). Step 1 must *store every activation* until the backward pass
   uses it. For large networks, activations, not weights, dominate training memory. That is the main obstacle to
   **training on microcontrollers** (tackled in the efficient-ML repo's on-device training chapter).

---

### Q3. Visual representations of backprop and gradient descent

**Backprop, animated.** Forward (activations light up left to right), then the cost, then backward: neurons coloured by
$\delta$ and connections by $\partial C/\partial w$, from the output to the first layer, then the update step. The
network is the real one after 200 training steps, on a test image it gets wrong (a 9 it calls a 4):

![backprop animation](figures/backprop.gif)

**Backprop, as a static summary**: the actual numbers for the same image. Top row forward, bottom row backward:

![backprop flow](figures/q4b_backprop_flow.png)

Read the bottom row right to left. Output 4 is too high ($\delta > 0$, red: the cost wants it lower) and output 9 too low
(blue). Those two errors are sent back through $W^{(3)\top}$ to become layer 2's $\delta$, then layer 1's. The bottom-left
picture is the gradient for one neuron's 784 weights: it is shaped like the 9 itself, because
$\partial C/\partial w_{jk} = a_k\,\delta_j$ is non-zero only where the pixel is lit.

**Gradient descent, animated.** Left: what each step does, on a landscape with only 2 knobs so we can see it (note the
zig-zag across the steep direction). Middle and right: the real network with 13,002 knobs, its cost falling over 5,625
steps, and its answer for the same 9 changing from wrong to right:

![gradient descent animation](figures/gradient_descent.gif)

---

## My notes (written after we discuss each chapter)
- Chapter 1: discussed (8 questions, see the section above)
- Chapter 2: discussed (3 questions, see the section above)
- Chapter 3: discussed (5 questions, see the section above)
- Chapter 4: discussed (3 questions, see the section above). The 3Blue1Brown core series is complete

**Next in the series** (same playlist): Chapters 5–7 on transformers and attention, the maths behind LLMs.
