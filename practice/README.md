# Practice: write it yourself

Reading and watching is not enough; these exercises make me **write** every piece. Each one is a file with
`# TODO` gaps and a checker that tests my code and gives a hint when something is wrong.

**Rules**
1. Don't look at the reference code (`00a-linear-algebra-recap/code/`, `00b-calculus-recap/code/`, `00c-probability-recap/code/`, `00d-number-representation/code/`, `01-3blue1brown-neural-networks/code/`, `01b-cnn-basics/code/`) until the checker passes.
2. Run every checker from the repo root.
3. When stuck, re-watch the chapter or ask; then write the answers in my own words.

| # | Exercise | Goes with | I write | Checker proves |
|---|---|---|---|---|
| P00a | [Linear algebra](p00a_linear_algebra/exercise.py) | Linear algebra recap | dot product, cosine similarity, matrix × vector (row and column views), matrix × matrix, collapsing two linear layers, power iteration, best rank-k approximation | every result matches NumPy; Eckart–Young error |
| P00b | [Derivatives](p00b_derivatives/exercise.py) | Calculus recap | central difference, σ' and ReLU', one neuron's gradient by the chain rule, a gradient, a layer's backward pass, softmax + cross-entropy | every formula matches the checker's own nudging |
| P00c | [Probability](p00c_probability/exercise.py) | Probability recap | mean and variance, Bayes, stable softmax, stable cross-entropy, entropy, KL, calibration error | exact values, no overflow on extreme inputs, ECE ≈ 0 for a calibrated model |
| P00d | [Number representation](p00d_number_representation/exercise.py) | Number representation recap | binary by hand, two's complement, quantize/dequantize, float32 fields, flipping bits, expected flips | matches Python's own bit patterns for every int8 and many floats |
| P01 | [Neuron and layer](p01_neuron_and_layer/exercise.py) | 3B1B Ch 1 | sigmoid, one neuron, one layer as a matrix product, the full forward pass, parameter count, Xavier init | the FAQ's weighted-vote example gives 0.4378; 13,002 parameters; neurons start different |
| P02 | [Cost and gradient descent](p02_cost_and_gradient_descent/exercise.py) | 3B1B Ch 2 | one-hot targets, the cost function, a numerical gradient, gradient descent | descent reaches the minimum; draws **my** descent path for a good and a too-large learning rate |
| P02b | [Feel the slowness](p02_cost_and_gradient_descent/feel_the_slowness.py) | 3B1B Ch 2→3 | (given) uses my P02 code on the real network | one numerical gradient ≈ 28 s, so training would take ~38 h |
| P02c | [Logistic regression](p02c_logistic_regression/exercise.py) | Andrew Ng DLS C1 Week 2 | sigmoid (overflow-safe), standardize, `propagate` (cost, **dw, db derived on paper**), gradient descent, predict | dw, db match finite differences; ≥ 92% toy 2-D, ≥ 93% breast cancer, ≥ 94% MNIST 3 vs 5; draws my boundary and my 784 weights as an image |
| P03 | [Backpropagation](p03_backprop/exercise.py) | 3B1B Ch 3–4 | batch forward, **backprop**, mini-batch SGD | gradients match finite differences; **≥ 90% on MNIST**; saves my network |
| P03b | [Convolution from scratch](p03b_convolution/exercise.py) | CNN basics (01b) | output size, conv (channels, stride, padding), max-pool, params and MACs, im2col, **conv backward**, depthwise-separable ratio | every result matches PyTorch, including all three gradients |
| P04 | [Inference in C](p04_inference_in_c/README.md) | embedded | the network in C: no malloc, fixed buffers | C output = Python output (to 1e-4); reports µs per inference, Flash and RAM |
| P05 | [Your own autograd engine](p05_autograd_engine/exercise.py) | **before** Karpathy video 1 | a `Value` class that records +, *, **, tanh, relu and back-propagates automatically; Neuron, Layer, MLP on top; a training loop | every gradient matches PyTorch; handles reuse and two paths; learns XOR |

```bash
.venv/bin/python practice/p00a_linear_algebra/check.py
.venv/bin/python practice/p00b_derivatives/check.py
.venv/bin/python practice/p00c_probability/check.py
.venv/bin/python practice/p00d_number_representation/check.py
.venv/bin/python practice/p01_neuron_and_layer/check.py
.venv/bin/python practice/p02_cost_and_gradient_descent/check.py
.venv/bin/python practice/p02_cost_and_gradient_descent/feel_the_slowness.py
.venv/bin/python practice/p02c_logistic_regression/check.py
.venv/bin/python practice/p03_backprop/check.py
.venv/bin/python practice/p03b_convolution/check.py
.venv/bin/python practice/p04_inference_in_c/export_weights.py && make -C practice/p04_inference_in_c run
.venv/bin/python practice/p05_autograd_engine/check.py
```

**Coming next** (added as I reach those chapters): P06 my own controlled experiments (learning rate, width,
initialisation: one change at a time); P07 prune my own network and run the sparse version in C; P08 int8
quantization in C.

## My progress
- [ ] P00a
- [ ] P00b
- [ ] P00c
- [ ] P00d
- [ ] P01
- [ ] P02 (+ P02b)
- [ ] P02c
- [ ] P03
- [ ] P03b
- [ ] P04
- [ ] P05 (before Karpathy video 1)
