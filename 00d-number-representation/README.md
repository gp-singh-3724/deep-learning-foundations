# 00d · Number representation: how a network's numbers live in memory

Every weight, activation and pixel is stored as a pattern of **bits**. How those bits are interpreted decides:
- **memory:** a weight in float32 takes 4 bytes; in int8 it takes 1;
- **precision:** which numbers can be stored exactly, and how big the rounding error is;
- **energy and speed:** integer arithmetic is far cheaper than floating-point arithmetic;
- **robustness:** what one flipped bit does to the network.

This is the foundation for **quantization** (efficient-ml chapter 02) and for the bit-flip research question.
Every claim is **checked** by [`code/checks.py`](code/checks.py); figures and a small MNIST bit-flip experiment:
[`code/make_figures.py`](code/make_figures.py). Practice: **[P00d](../practice/p00d_number_representation/exercise.py)**.

```bash
.venv/bin/python 00d-number-representation/code/checks.py          # every claim, checked
.venv/bin/python practice/p00d_number_representation/check.py      # your own code
```

```mermaid
flowchart LR
    B["§1 Bits, binary, hex"] --> U["§2 Unsigned<br/>integers"]
    U --> T["§3 Two's complement<br/>(signed)"]
    T --> FX["§4 Fixed point"]
    B --> FL["§5 Floating point"]
    FX --> Q(["quantization:<br/>int8 + a scale"])
    T --> BF["§6 Bit flips"]
    FL --> BF
    BF --> R(["robustness on<br/>edge hardware"])
    FX --> E["§7 Memory, energy, speed"]
    FL --> E
```

---

## §1 Bits, binary and hexadecimal

A **bit** is 0 or 1. A pattern of $n$ bits can take $2^n$ different values: 8 bits (one **byte**) → 256.

**Binary** is base 2: each position is worth twice the one to its right.
$$1101_2 = 1\cdot 8 + 1\cdot 4 + 0\cdot 2 + 1\cdot 1 = 13 \qquad\qquad 200 = 11001000_2$$

**Hexadecimal** (base 16, digits 0–9 then A–F) is shorthand for binary: **one hex digit = exactly 4 bits**.
$$200 = \underbrace{1100}_{C}\,\underbrace{1000}_{8}{}_2 = \text{0xC8}$$
That is why memory addresses and register dumps are written in hex.

## §2 Unsigned integers

`uint8` reads the 8 bits as plain binary: **0 … 255**. This is exactly how an MNIST pixel is stored (00a, the
`load_mnist` discussion: dividing by 255 maps it to 0–1).

**Overflow wraps around silently:** in uint8, $250 + 10 = 4$ (260 − 256). No error, no warning: a classic
embedded bug, and the reason quantized arithmetic accumulates in wider integers (int32).

## §3 Signed integers: two's complement

To store negative numbers, **two's complement** makes the top bit worth **−128** instead of +128:
$$\text{int8 value} = -128\,b_7 + 64\,b_6 + 32\,b_5 + \dots + 1\,b_0 \qquad \text{range } -128 \dots 127$$

| Bits | as uint8 | as int8 |
|---|---|---|
| `01111111` | 127 | 127 |
| `10000000` | 128 | **−128** |
| `11111111` | 255 | **−1** |

![two's complement](figures/n1_unsigned_vs_twos_complement.png)

- **Negating:** flip every bit and add 1. $5 = 00000101 \to 11111010 + 1 = 11111011 = -5$.
- **Why this scheme:** addition works the same for positive and negative numbers (the hardware needs one adder),
  and there is only one zero.
- **A bit's importance depends on its position:** flipping bit 0 of 100 gives 101 (error 1); flipping bit 7 gives
  **−28** (error 128). Remember this for §6.

## §4 Fixed point

Microcontrollers without floating-point hardware store fractions as integers with an **implied scale**. In the Q2.5
format (8 bits: sign, 2 integer bits, 5 fraction bits), the integer $q$ means $q / 2^5$:
$$1.40625 = 45 / 32 \;\to\; \text{store } 45 \qquad\qquad 0.1 \to \text{round}(0.1 \times 32) = 3 \to 3/32 = 0.09375$$
The step is $1/32$, so the worst rounding error is half a step.

**Quantization is fixed point with any scale you like** (not only powers of 2):
$$w \approx s \cdot q, \qquad q = \text{round}(w / s) \in \{-128, \dots, 127\}$$
With $s = 0.02$: the weights $[0.31, -0.07, 1.2]$ become the integers $[16, -4, 60]$, i.e. $[0.32, -0.08, 1.20]$.
Every weight is one byte, plus one shared scale. The full story (choosing $s$, zero-points, per-channel scales,
training with quantization) is **[efficient-ml chapter 02](https://github.com/gp-singh-3724/efficient-ml-learning/tree/main/02-quantization)**.

## §5 Floating point (IEEE 754)

Floats cover huge ranges by storing a number in **scientific notation, in binary**:
$$x = (-1)^{\text{sign}} \times 1.\text{mantissa}_2 \times 2^{\,\text{exponent} - 127} \qquad \text{(float32)}$$

![float32 layout](figures/n2_float32_layout.png)

| Format | Bits: sign · exponent · mantissa | Smallest step at 1 (epsilon) | Largest | Used for |
|---|---|---|---|---|
| float32 | 1 · 8 · 23 | $2^{-23} \approx 1.2\times10^{-7}$ (~7 digits) | $3.4\times10^{38}$ | training (default) |
| float16 | 1 · 5 · 10 | $2^{-10} \approx 10^{-3}$ | **65,504** | GPU inference; can overflow |
| bfloat16 | 1 · 8 · 7 | $2^{-7} \approx 8\times10^{-3}$ | $3.4\times10^{38}$ | training on TPUs/GPUs: float32's range, less precision |

**Consequences you will meet:**
- **Most decimals are not exact.** 0.05 is stored as 0.05000000075; $0.1 + 0.2 \ne 0.3$. Compare floats with a
  tolerance, never with `==` (this file's own checks failed twice until they did).
- **The gap between neighbouring floats grows with the number** (relative precision). In float32,
  $2^{24} + 1 = 2^{24}$: the 1 is lost, because the spacing there is 2.
- **Overflow → `inf`, underflow → 0** (00c §5: why we add log-probabilities instead of multiplying probabilities).

![precision](figures/n3_precision_vs_magnitude.png)

int8 is the opposite: **one fixed step** across a **fixed range**. Fine near the weights it was scaled for; useless
far outside it. That is why quantization must choose the scale carefully.

## §6 Bit flips: what one wrong bit does

Memory is not perfect: running at low voltage to save energy, radiation, and worn-out flash all flip bits. The
damage depends entirely on **which** bit and **how the number is stored**:

![single flip](figures/n4_single_bit_flip.png)

- **float32, mantissa bits:** tiny changes (the lowest bit changes 0.05 by less than $10^{-8}$).
- **float32, top exponent bit (bit 30):** $0.05 \to 1.7\times10^{37}$. **One flip turns a weight into a giant**,
  and every neuron it feeds is wrecked.
- **int8:** the worst flip (the top bit) changes the weight by $128 \cdot s$ = 2.56 here: bad, but **bounded** by
  the scale.

**How many flips to expect:** with $n$ bits and a bit-error rate $p$ per bit (each bit independent), the expected
number of flips is $np$ and $P(\text{no flip}) = (1-p)^n \approx e^{-np}$ (00c's probability rules). Our 13,002-weight
network in float32 has 416,064 bits: at $p = 10^{-6}$ that is 0.42 expected flips, and $P(\text{no flip}) = 0.66$.

### A pilot experiment (MNIST)
One trained network (784 → 128 → 10, ReLU, 101,632 weights), stored as float32 or as int8 (per-neuron scale);
random bits flipped in random weights, 30 trials per level, no retraining:

![pilot](figures/n5_mnist_bitflip_pilot.png)

| Bit flips | float32: median (worst) | int8: median (worst) |
|---|---|---|
| 0 | 96.06% | 96.07% |
| 10 | 96.06% (**45.1%**) | 96.06% (95.8%) |
| 100 | **59.5%** (17.0%) | **96.06%** (96.0%) |
| 1,000 | **13.0%** (4.6%) | **95.9%** (94.7%) |

**The int8 network shrugs off 1,000 flips; the float32 network can be broken by 10.** Not because int8 is
"stronger", but because its worst error is bounded by the scale, while a float's exponent bits can multiply a
weight by $2^{128}$. This agrees with studies of hardware faults in DNNs (e.g. Li et al., SC 2017: exponent bits are
the most vulnerable, and narrower data types are more resilient).

*Caveats:* one small network, simulated independent flips, weights only (not activations). Real faults can cluster.
This is a pilot, which is the first data point of the research question, not a result.

## §7 Why this matters for deep learning on devices

**Memory.** The 3Blue1Brown network (13,002 parameters):

| Format | Bytes per weight | Whole network |
|---|---|---|
| float32 | 4 | 52 KB |
| float16 / bfloat16 | 2 | 26 KB |
| int8 | 1 | 13 KB |
| int4 | ½ | 6.5 KB |

**Energy.** Approximate energy per operation in a 45 nm chip (Horowitz, ISSCC 2014):

| Operation | Energy |
|---|---|
| 8-bit integer add | 0.03 pJ |
| 32-bit float add | 0.9 pJ (30×) |
| 8-bit integer multiply | 0.2 pJ |
| 32-bit float multiply | 3.7 pJ (18×) |
| reading 32 bits from DRAM | 640 pJ |

Two lessons: **integer maths is an order of magnitude cheaper than float maths**, and **moving data costs far more
than computing on it** (the brain-efficiency FAQ). Smaller numbers save on both.

**Hardware.** Many microcontrollers (e.g. Cortex-M0+, as in the Raspberry Pi Pico) have **no floating-point unit**:
float maths is emulated in software and is very slow. int8 runs natively.

---

## Cheat sheet

| Concept | Key fact | Where it matters |
|---|---|---|
| $n$ bits | $2^n$ patterns | how many levels a quantized weight can have |
| uint8 | 0…255, wraps on overflow | pixels; accumulate in int32 |
| int8 (two's complement) | −128…127; top bit worth −128 | quantized weights |
| fixed point / quantization | $w \approx s \cdot q$ | integer-only inference |
| float32 | 1·8·23 bits, ~7 digits, range $10^{\pm38}$ | training |
| float16 / bfloat16 | less precision; fp16 range only ±65,504 | mixed-precision training, GPU inference |
| epsilon | gap after 1.0; gaps grow with size | rounding errors, never use `==` |
| bit flip | float exponent bits catastrophic; int8 bounded by scale | robustness on edge hardware |
| expected flips | $np$; $P(\text{none}) \approx e^{-np}$ | reliability estimates |

## Check questions

1. Write 77 in binary and in hex. How many bits does a number up to 1,000 need?
2. What is `10110110` as uint8? As int8?
3. In uint8, what is 200 + 100? Why doesn't the hardware report an error?
4. Quantize $w = [0.5, -0.33, 0.01]$ with scale $s = 0.01$. Which weight loses the most *relative* precision?
5. Why can float16 training overflow where float32 and bfloat16 don't?
6. A float32 weight 0.5: what happens if bit 30 flips? If bit 0 flips? (Use the layout figure.)
7. A model has 1 million int8 weights; the bit-error rate is $10^{-7}$. Expected flips? Probability of none?
8. Why does int8 inference save energy twice: in the arithmetic, and in memory traffic?

## Where each idea appears

| Idea | Used in |
|---|---|
| uint8 pixels, dividing by 255 | [3B1B code: `load_mnist`](../01-3blue1brown-neural-networks/code/nn_from_scratch.py) |
| underflow, log-probabilities | [probability recap §5](../00c-probability-recap/README.md) |
| int8 + scale, k-means levels | [efficient-ml e01](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/experiments/README.md) |
| C inference with fixed buffers | [practice P04](../practice/p04_inference_in_c/README.md) |
| bit flips and robustness | the planned bit-flip research project (efficient-ml idea log I9) |
