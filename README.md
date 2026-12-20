# Deep Learning Foundations

My notes on how neural networks actually work: what they compute, how they learn (gradient descent), and the exact
mathematics of backpropagation. For every topic I watch, write the maths, **run experiments** to check the claims, and
**write the code myself** in the practice exercises.

**[FAQ](FAQ.md)**: every deep-learning question I asked while learning, with answers and a diagram for each.  
**[Roadmap](ROADMAP.md)**: the whole learning path in four phases, with checkboxes.  
**[Practice](practice/README.md)**: exercises where I write the code myself (NumPy network → backprop → inference in C), each with an automatic checker.

## Roadmap

| # | Topic | Status |
|---|-------|--------|
| 00a | [Linear algebra recap](00a-linear-algebra-recap/): vectors, dot product, matrices as functions, rank, eigenvalues, SVD (with MNIST experiments) | ready: start here |
| 00b | [Calculus recap](00b-calculus-recap/): derivatives, chain rule, gradient, matrix calculus, Taylor: every rule checked by code | ready: after 00a |
| 00c | [Probability recap](00c-probability-recap/): expectation and variance, averages (1/√B), softmax, likelihood → cost functions, entropy and KL, calibration (MNIST) | ready: after 00b |
| 00d | [Number representation](00d-number-representation/): binary, two's complement, fixed point, floats (fp32/fp16/bf16), bit flips; MNIST pilot: float32 vs int8 under bit flips | ready: before quantization |
| 01 | [3Blue1Brown, "Neural networks"](01-3blue1brown-neural-networks/): study guide, from-scratch NumPy network, experiments | Ch 1–4 discussed ✓ |
| 01b | [CNN basics](01b-cnn-basics/): convolution from scratch, channels, pooling, receptive field, equivariance, backprop through conv, im2col, depthwise-separable; MLP vs CNN experiments (shifts, scrambled pixels, edge costs) | ready: after 01 |
| 02 | [Karpathy, "Neural Networks: Zero to Hero"](02-karpathy-zero-to-hero/) (build an autograd engine, up to GPT): my typed-along code | started: video 1 (micrograd), with [P05](practice/p05_autograd_engine/exercise.py) |
| 03 | The maths: Prince *Understanding Deep Learning* · Strang 18.065 · *Mathematics for ML* | planned |
| 04 | Stanford CS231n: CNNs in depth | planned |

Sister repo: **[efficient-ml-learning](https://github.com/gp-singh-3724/efficient-ml-learning)**, which covers making these
networks small and fast for edge devices (pruning, quantization, TinyML).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

MNIST downloads into `data/` automatically the first time a script needs it.
