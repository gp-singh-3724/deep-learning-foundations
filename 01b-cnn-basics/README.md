# 01b · CNN basics: convolutional neural networks from scratch

The 3Blue1Brown network treats an image as a flat list of 784 numbers: it would learn just as well if the pixels were
shuffled. A **convolutional neural network (CNN)** builds in two facts about images instead:
1. **Nearby pixels belong together** (an edge is a local pattern).
2. **A pattern means the same thing wherever it appears** (a stroke at the top is still a stroke at the bottom).

The result: far fewer weights, robustness to shifts, and the architecture behind most vision models on edge devices.

Every claim is **checked against PyTorch** by [`code/checks.py`](code/checks.py) (30 checks, all from-scratch NumPy);
experiments and figures: [`code/experiments.py`](code/experiments.py). Practice: **[P03b](../practice/p03b_convolution/exercise.py)**
(convolution, pooling, im2col and the backward pass, written by you).

```bash
.venv/bin/python 01b-cnn-basics/code/checks.py        # every claim, checked (seconds)
.venv/bin/python 01b-cnn-basics/code/experiments.py   # MLP vs CNN experiments + figures (~5 min, CPU)
.venv/bin/python practice/p03b_convolution/check.py   # your own code
```

**Prerequisites:** the dot product ([00a §2](../00a-linear-algebra-recap/README.md)), backprop
([3B1B Ch 3–4](../01-3blue1brown-neural-networks/README.md), P03).

```mermaid
flowchart LR
    I["image<br/>1×28×28"] --> C1["conv 3×3<br/>8 filters<br/>8×28×28"]
    C1 --> R1["ReLU"] --> P1["max-pool 2×2<br/>8×14×14"]
    P1 --> C2["conv 3×3<br/>16 filters<br/>16×14×14"]
    C2 --> R2["ReLU"] --> P2["max-pool 2×2<br/>16×7×7"]
    P2 --> F["flatten 784<br/>→ fully connected → 10"]
    C1 -.- E1(["edges, strokes"])
    C2 -.- E2(["corners, curves,<br/>stroke combinations"])
    F -.- E3(["which digit"])
```

---

## §1 Why not just use an MLP?

A fully-connected layer connects every input pixel to every neuron. Two problems for images:
- **Too many weights.** Between two 28×28 feature maps with 16 and 32 channels, a fully-connected layer needs
  **314.7 M weights (1.26 GB)**. The convolution doing that job has **4,640**.
- **No notion of position.** Each weight belongs to one pixel. A "7" shifted two pixels right lands on weights that
  never saw a 7 stroke there. Measured below (E2): the MLP drops from 97.2% to **47%** at a 3-pixel shift.

## §2 The convolution operation

Take a small grid of weights, the **kernel** (or filter), e.g. 3×3. Slide it over the image; at every position,
multiply it element-wise with the patch underneath and add everything up: **a dot product with each patch** (00a §2:
a big dot product = "this patch looks like my pattern").

$$y[i, j] = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1} x[i+u,\, j+v]\; w[u, v] + b$$

![sliding](figures/c1_convolution_sliding.png)

- A 5×5 input with a 3×3 kernel (no padding) gives a 3×3 output (5 − 3 + 1).
- The kernel $[-1, 0, 1]$ in every row is a **vertical-edge detector**: on an image with a vertical edge, it outputs
  a large value **only at the edge** and 0 on flat regions (checked).
- (Strictly, this is *cross-correlation*: mathematical convolution flips the kernel first. Deep learning libraries
  don't flip, and since the kernel is learned, it makes no difference. PyTorch's `conv2d` computes exactly the formula
  above: checked.)

Classic image processing designed kernels by hand:

![hand kernels](figures/c2_hand_designed_kernels.png)

**A CNN learns its kernels by gradient descent**, exactly like the weights of an MLP.

## §3 Channels, padding, stride: shapes, parameters, cost

**Channels.** A colour image has 3 input channels (R, G, B); after a conv layer with 8 filters there are 8 channels
(8 feature maps). One filter has a $k \times k$ kernel **for every input channel**, and sums over all of them:

$$y[o, i, j] = \sum_{c=1}^{C_{in}} \sum_{u,v} x[c,\, i+u,\, j+v]\; w[o, c, u, v] + b[o]$$

Weights have shape $(C_{out}, C_{in}, k, k)$. ([Pruning §0](https://github.com/gp-singh-3724/efficient-ml-learning/tree/main/01-pruning)
shows real kernels and channels of a trained model.)

**Padding** $p$ adds zeros around the border (so a 3×3 conv with $p = 1$ keeps the size); **stride** $s$ moves the
kernel $s$ pixels at a time (downsampling). Output width:

$$n_{out} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1 \qquad (28, k{=}3, p{=}1 \to 28;\quad 28, k{=}3, s{=}2, p{=}1 \to 14)$$

**Cost of one conv layer** (the numbers that decide whether a model fits on a microcontroller):

| | formula | 3×3, 16 → 32 channels, 28×28 output |
|---|---|---|
| parameters | $k^2 C_{in} C_{out} + C_{out}$ | 4,640 |
| MACs (multiply-accumulates) | $H_{out} W_{out}\, k^2 C_{in} C_{out}$ | **3.61 M** |

Few parameters, many MACs: **the same weights are reused at every one of the 784 positions** (weight sharing).

## §4 Pooling and the receptive field

**Max pooling** (2×2) keeps the largest value in each 2×2 block: it halves the width and height, has **no
parameters**, and keeps "is the feature present in this neighbourhood?" while discarding exactly where.

**Receptive field:** the input region one neuron can see. It grows with depth: a 3×3 conv sees 3×3; after a 2×2
pool and another 3×3 conv it sees **8×8** (theory: 3, +1, +2·2; measured with gradients: 8×8); after the second pool,
10×10. Deep neurons see large parts of the image, built from small local pieces: edges → strokes → digit parts.

## §5 Weight sharing → translation equivariance

Because the same kernel is applied everywhere:

$$\mathrm{conv}(\mathrm{shift}(x)) = \mathrm{shift}(\mathrm{conv}(x))$$

Move the input 2 down and 3 right, and the feature map moves the same way (checked exactly). This is
**equivariance**: the CNN detects a pattern wherever it is. **Invariance** (the *answer* not changing) needs more: pooling
gives only partial invariance (a 1-pixel shift still changes the pooled map), while a **global** max or average over
all positions is fully invariant.

**E2: shift the test digits** (training saw no shifted digits; average over left/right/up/down shifts; 2 seeds):

| Model | parameters | clean | shift 2 px | shift 4 px | shift 6 px |
|---|---|---|---|---|---|
| MLP 784-128-10 | 101,770 | 97.25% | 75.8% | 25.8% | 12.3% |
| CNN (2 conv blocks + FC) | **9,098** | **98.36%** | **91.7%** | 52.8% | 21.9% |
| CNN-GAP (3 convs + global average) | **7,690** | 94.56% | 83.1% | **71.2%** | **66.3%** |

![shift](figures/e2_shift_robustness.png)

- **11× fewer weights and more accurate:** the CNN beats the MLP on clean digits with 9k vs 102k parameters.
- **Robust to small shifts**, but the CNN's final fully-connected layer still ties features to positions, so large
  shifts hurt it too.
- **Global average pooling** (no FC layer) removes that tie and degrades most gracefully (66% at 6 px vs 12%), but
  it learns more slowly: at 3 epochs it reached only 91%, so it got 8 epochs here, and it is still the least
  accurate on clean digits. A design trade-off, not a free lunch. (Real systems also train with shifted images,
  *data augmentation*.)

**E3: scramble the pixels** (one fixed random permutation, applied to training and test images alike; seed 0):

| | normal pixels | scrambled pixels |
|---|---|---|
| MLP | 97.47% | **97.25%** (doesn't care) |
| CNN | 98.36% | **93.72%** (loses its advantage) |

![scrambled](figures/e3_scrambled_pixels.png)

This is the cleanest demonstration of an **inductive bias**: the CNN *assumes* neighbouring pixels are related. On
real images that assumption helps; on scrambled ones it is wrong and costs accuracy. The MLP assumes nothing, so it
is unaffected, and it also gets no help.

## §6 Backpropagation through a convolution

The chain rule (00b, 3B1B Ch 4), applied to $y[o,i,j] = \sum_c\sum_{u,v} x[c, i{+}u, j{+}v]\, w[o,c,u,v] + b[o]$
with upstream gradient $\delta = \partial L/\partial y$:

| Gradient | Formula | Intuition |
|---|---|---|
| $\partial L/\partial b[o]$ | $\sum_{i,j} \delta[o,i,j]$ | the bias was used at every position |
| $\partial L/\partial w[o,c]$ | $x[c] \star \delta[o]$ | correlate the **input** with the upstream gradient: a weight's gradient sums over every position where it was used |
| $\partial L/\partial x[c]$ | $\sum_o \mathrm{pad}(\delta[o]) \star \mathrm{rot180}(w[o,c])$ | a "full" convolution: each input pixel collects gradient from every output it influenced |

All three are checked exactly against PyTorch's autograd. **The backward pass of a convolution is two more
convolutions**, which is why training costs roughly 3× inference.

## §7 How it is really computed: im2col

The loops above are slow. Libraries copy every $k \times k \times C_{in}$ patch into a column of a matrix
(**im2col**), then do **one matrix multiply**:

$$\underbrace{W}_{C_{out} \times (C_{in} k^2)} \;@\; \underbrace{\mathrm{cols}}_{(C_{in} k^2) \times (H_{out} W_{out})} = \text{output}$$

Checked: identical to the direct convolution. Matrix multiplies are what BLAS, GPUs and **CMSIS-NN on Cortex-M**
are optimised for. The price is memory: each pixel is copied up to $k^2$ times (5.4× the input in the check). On a
microcontroller this extra buffer matters, so CMSIS-NN does im2col **a few columns at a time**.

## §8 The edge-device view: three different costs

![costs](figures/e1_costs.png)

| Model | parameters (Flash) | MACs per image (time, energy) | largest activation (RAM) |
|---|---|---|---|
| MLP | 101,770 | 101,632 | 784 |
| CNN | **9,098** | 290,080 | 6,272 |
| CNN-GAP | 7,690 | **1,157,184** | **12,544** |

**CNNs trade weights for computation and working memory.** The CNN stores 11× fewer weights but does 2.9× more
MACs, and needs 8× more RAM for its largest feature map. On a microcontroller, peak activation memory (SRAM, often
256–512 KB) is frequently the binding limit, not the weights (Flash). This is what MCUNet-style research optimises.

**Depthwise-separable convolutions (MobileNet)** split a conv into a per-channel 3×3 ("depthwise") and a 1×1 mix
("pointwise"). Cost ratio $= 1/C_{out} + 1/k^2$: for 3×3, 32 → 64 channels, **18,432 → 2,336 weights (7.9× fewer)**,
and the same factor in MACs. That is the building block of most edge vision models.

**What the CNN learned** (first layer, 8 kernels):

![learned kernels](figures/e4_learned_kernels.png)

Without being told, it learned edge and stroke detectors much like the hand-designed ones in §2 (some respond to
the top bar of the 7, some to its diagonal, one to the background).

## §9 A short history of architectures

| Year | Network | Idea it added |
|---|---|---|
| 1998 | **LeNet-5** (LeCun) | conv → pool → conv → pool → FC; digits on cheques |
| 2012 | **AlexNet** | the same idea, big, on GPUs, with ReLU and dropout; won ImageNet by a wide margin |
| 2014 | **VGG** | only 3×3 convs, stacked deep (two 3×3 = one 5×5 receptive field, fewer weights) |
| 2015 | **ResNet** | skip connections $y = x + F(x)$ make 100+ layers trainable (and behave like an ensemble: e05 FAQ) |
| 2017 | **MobileNet** | depthwise-separable convs for phones |
| 2019 | **EfficientNet** | scale width, depth and resolution together |
| 2020 | **MCUNet** | network + inference engine co-designed to fit microcontroller SRAM |
| 2020 | **Vision Transformer** | no convolutions: attention over image patches; needs much more data |

## Cheat sheet

| Concept | Key fact |
|---|---|
| convolution | dot product of the kernel with every patch; weights $(C_{out}, C_{in}, k, k)$ |
| output size | $\lfloor (n + 2p - k)/s \rfloor + 1$ |
| params / MACs | $k^2 C_{in} C_{out} + C_{out}$ / $H_{out} W_{out} k^2 C_{in} C_{out}$ |
| pooling | no parameters; downsample; partial invariance |
| receptive field | grows with depth: 3 → 8 → 10 for conv-pool-conv-pool |
| equivariance | conv(shift x) = shift(conv x); global pooling → invariance |
| backward | $\partial w = x \star \delta$; $\partial x$ = full conv with the rotated kernel; $\partial b = \sum\delta$ |
| im2col | conv = one matrix multiply; costs up to $k^2\times$ memory |
| depthwise-separable | cost ratio $1/C_{out} + 1/k^2$ |
| edge view | CNN: few weights, many MACs, large activations (RAM) |

## Check questions

1. A 32×32×3 image, conv with 16 filters of 5×5, stride 1, padding 2. Output shape? Parameters? MACs?
2. Same input, stride 2, padding 0. Output shape?
3. Why does a CNN have far fewer parameters than an MLP but often *more* MACs?
4. What is the receptive field after three 3×3 convs (stride 1, no pooling)? Why did VGG prefer this to one 7×7 conv?
5. Why does the CNN lose accuracy on scrambled pixels while the MLP doesn't? What does "inductive bias" mean?
6. Why is the CNN with a final FC layer *not* fully shift-invariant? What makes the GAP version more invariant?
7. Write $\partial L/\partial w$ for a 1-channel conv. Why is it a sum over all positions?
8. Depthwise-separable, 3×3, 128 → 128 channels: how many times fewer weights?
9. A microcontroller has 256 KB of SRAM. Which number in §8 do you check first, and why?

## Where each idea appears

| Idea | Used in |
|---|---|
| dot product as similarity | [00a §2](../00a-linear-algebra-recap/README.md) |
| backprop, chain rule | [3B1B Ch 3–4](../01-3blue1brown-neural-networks/README.md), [P03](../practice/p03_backprop/exercise.py) |
| channels, kernels, structured pruning | [efficient-ml 01 Pruning](https://github.com/gp-singh-3724/efficient-ml-learning/tree/main/01-pruning) |
| per-channel quantization, integer conv | [efficient-ml 02 Quantization](https://github.com/gp-singh-3724/efficient-ml-learning/tree/main/02-quantization) |
| CNN experiments with compression | [efficient-ml experiments e01–e04](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/experiments/README.md) |
| skip connections | [FAQ](../FAQ.md) (single point of failure, e05) |

Next: Karpathy, "Neural Networks: Zero to Hero" (after building your own engine in [P05](../practice/p05_autograd_engine/exercise.py)).
