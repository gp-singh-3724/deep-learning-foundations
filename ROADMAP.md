# Learning roadmap

The path through this repo and its sister repo **[efficient-ml-learning](https://github.com/gp-singh-3724/efficient-ml-learning)**,
ordered so that **every concept comes after the ones it needs**. Generated from the same plan file that
feeds my progress tracker. Legend: [x] done · ⏳ in progress · ▶ up next.

**Method, for every topic:** intuition → derivation on paper → my own code → measured (on hardware where it fits).

**Deadline:** learning and the flagship project by 28 March 2027; April for a second study and the write-up; all done by 30 April. Weekly rhythm: about 40 h (16 learning · 18 building · 6 research), with one rest day.

Research papers are tracked separately, with their own notes; papers named below are the ones a stage relies on.

```mermaid
flowchart LR
    S0["S0 Maths"] --> S1["S1 Classical ML<br/>1 week"]
    S1 --> S2["S2 Quantum ML + the ML it needs<br/>2 weeks"]
    S1 --> S3["S3 Neural nets, backprop, C on ESP32<br/>2 weeks"]
    S3 --> S4["S4 Depth, CNNs, transformers<br/>3 weeks"]
    S4 --> S5["S5 Efficient ML on device<br/>3 weeks"]
    S0 --> S5
    S2 --> S6["S6 Flagship: neural QEC decoder<br/>on the ESP32, 3 weeks"]
    S4 --> S6
    S5 --> S6
    S6 --> S7["S7 April: tensor networks, real hardware,<br/>I9 study, write-up"]
```

---

## S0: Maths foundations

*alongside S1–S2; check off as revised*

**Needs:** nothing  
**Concepts, in order:** vectors, matrices, SVD · derivatives, chain rule, gradient · probability, softmax, cross-entropy · binary, fixed and floating point

Do these in order:

- [ ] ⏳ **1.** *Read* · [Goodfellow ch 2 Linear Algebra (2.1–2.8 eigen and SVD, 2.12 PCA derived)](https://www.deeplearningbook.org)
- [ ] **2.** *Learn + build* · 00a linear algebra recap + P00a
- [ ] **3.** *Learn + build* · 00b calculus recap + P00b
- [ ] **4.** *Read* · [Goodfellow ch 4 Numerical Computation (overflow, gradient, Jacobian, Hessian, KKT)](https://www.deeplearningbook.org)
- [ ] **5.** *Read* · [Goodfellow ch 3 Probability and Information Theory (3.13: entropy, KL, cross-entropy)](https://www.deeplearningbook.org)
- [ ] **6.** *Learn + build* · 00c probability recap + P00c
- [ ] **7.** *Learn + build* · 00d number representation + P00d

**Done when:** Every P00 checker passes.

---

## S1: Classical ML core

*21 → 27 Dec 2026 (1 week)*

**Needs:** S0  
**Concepts, in order:** model, cost, gradient descent · linear regression · feature scaling · logistic regression and cross-entropy

Do these in order:

- [ ] **1.** *Learn* · [CS229 notes: linear regression (LMS, gradient descent, normal equations, probabilistic view)](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **2.** *Learn* · [CS229 (Autumn 2018): the linear regression and logistic regression lectures](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU)
- [ ] **3.** *Read* · [ESL 3.1–3.2 least squares (deeper second pass)](https://hastie.su.domains/ElemStatLearn/)
- [ ] **4.** *Build* · P02 cost and gradient descent
- [ ] ⏳ **5.** *Learn* · [Ng DLS Course 1 week 2: logistic regression as a neural network](https://www.coursera.org/learn/neural-networks-deep-learning)
- [ ] **6.** *Learn* · [CS229 notes: classification and logistic regression](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **7.** *Read* · [ESL 4.4 logistic regression (Newton / IRLS) + Goodfellow 5.5 maximum likelihood](https://hastie.su.domains/ElemStatLearn/)
- [ ] ▶ **8.** *Build* · P02c logistic regression (toy 2-D, breast cancer, MNIST 3 vs 5)

**Done when:** I can derive dJ/dz = a − y on paper, and my P02c passes on all three datasets.

---

## S2: Quantum ML, with the ML it needs

*28 Dec 2026 → 10 Jan 2027 (2 weeks)*

**Needs:** S0 (linear algebra, probability), S1 (cost, gradient descent, logistic regression)  
**Concepts, in order:** complex linear algebra · PCA · qubits, gates, measurement, entanglement · regularisation, bias/variance · variational circuits, parameter shift · SVMs and kernels · quantum kernels · barren plateaus

Do these in order:

- [ ] **1.** *Week 1 · Maths first* · 00e complex linear algebra for quantum + P00e: complex numbers, conjugate transpose, inner products, Hermitian and unitary matrices, tensor products, trace (to be written before S2)
- [ ] **2.** *Week 1 · ML first* · [CS229 notes: principal components analysis (StatQuest PCA for intuition first)](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **3.** *Week 1 · ML first* · [ESL 14.5.1 principal components (second pass)](https://hastie.su.domains/ElemStatLearn/)
- [ ] **4.** *Week 1 · ML first* · M01 PCA via SVD in NumPy: breast cancer's 30 features into 2–4 (one per qubit)
- [ ] **5.** *Week 1 · Quantum* · [IBM Quantum Learning, Basics of Quantum Information (Watrous)](https://quantum.cloud.ibm.com/learning/en/courses/basics-of-quantum-information)
- [ ] **6.** *Week 1 · Quantum* · [Watrous textbook, Understanding Quantum Information and Computation, Unit I](https://arxiv.org/abs/2507.11536)
- [ ] **7.** *Week 1 · Quantum* · [Nielsen & Chuang 1.1–1.3, 2.1–2.2 and 4.1–4.3 (paid book)](https://www.cambridge.org/9781107002173)
- [ ] **8.** *Week 1 · Quantum* · [PennyLane Codebook: introduction modules](https://pennylane.ai/codebook)
- [ ] **9.** *Week 1 · Quantum* · Q01 my own state-vector simulator in NumPy (Bell state: only 00 or 11, 50/50)
- [ ] **10.** *Week 1 · ML first* · [CS229 notes: generalization (bias/variance) and regularization and model selection](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **11.** *Week 1 · ML first* · [ESL 7.1–7.3 bias-variance and 3.4.1 ridge, or Goodfellow ch 5.2–5.4 if short of time](https://hastie.su.domains/ElemStatLearn/)
- [ ] **12.** *Week 1 · ML first* · M02 L2 regularisation and a validation split for my P02c; learning curves
- [ ] **13.** *Week 2 · Quantum* · [PennyLane demo: Variational classifier](https://pennylane.ai/demos/tutorial_variational_classifier)
- [ ] **14.** *Week 2 · Quantum* · [PennyLane demo: Quantum gradients with backpropagation (parameter shift)](https://pennylane.ai/demos/tutorial_backprop)
- [ ] **15.** *Week 2 · Quantum* · [Schuld & Petruccione, Machine Learning with Quantum Computers: encoding, variational circuits, kernels (paid book)](https://doi.org/10.1007/978-3-030-83098-4)
- [ ] **16.** *Week 2 · Quantum* · Q02 parameter-shift rule, derived and checked against finite differences
- [ ] **17.** *Week 2 · Quantum* · Q03 quantum classifier on the P02c toy data: my simulator, then PennyLane, same numbers
- [ ] **18.** *Week 2 · ML first* · [CS229 notes: kernel methods and support vector machines](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **19.** *Week 2 · ML first* · [CS229 (Autumn 2018): the SVM and kernels lectures](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU)
- [ ] **20.** *Week 2 · ML first* · [ESL 12.1–12.3 support vector classifiers and kernels (second pass)](https://hastie.su.domains/ElemStatLearn/)
- [ ] **21.** *Week 2 · ML first* · M03 classical SVM (RBF kernel) on breast cancer: the fair baseline for a quantum kernel
- [ ] **22.** *Week 2 · Quantum* · [PennyLane demo: Kernel-based training of quantum models with scikit-learn](https://pennylane.ai/demos/tutorial_kernel_based_training)
- [ ] **23.** *Week 2 · Quantum* · [Read: Schuld 2021, Supervised quantum ML models are kernel methods](https://arxiv.org/abs/2101.11020)
- [ ] **24.** *Week 2 · Quantum* · [Read: Cerezo et al. 2021, Variational Quantum Algorithms](https://arxiv.org/abs/2012.09265)
- [ ] **25.** *Week 2 · Quantum* · [Read: McClean et al. 2018, Barren plateaus](https://arxiv.org/abs/1803.11173)
- [ ] **26.** *Week 2 · Quantum* · Q04 breast cancer: quantum classifier vs my P02c and M03 (accuracy, parameters, shots, cost) + barren plateaus as qubits grow
- [ ] **27.** *Deliverable* · One-page write-up: where quantum helps ML, where it doesn't, where it meets edge AI

**Done when:** My own simulator and quantum classifier are measured against my P02c and a classical SVM, and the one-page write-up is done.

---

## S3: Neural networks and backprop

*11 → 24 Jan 2027 (2 weeks)*

**Needs:** S1 (logistic regression is one neuron)  
**Concepts, in order:** layers, activations · forward pass · backprop by hand · autograd · inference in C on the ESP32

Do these in order:

- [ ] **1.** *Learn* · [Ng DLS Course 1 weeks 3–4: shallow and deep networks](https://www.coursera.org/learn/neural-networks-deep-learning)
- [ ] **2.** *Build* · P01 neuron and layer
- [ ] **3.** *Learn* · [CS229 notes (deep learning chapter) + lectures 11–12: derive backprop for one layer on paper](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **4.** *Read* · [Goodfellow ch 6 Deep Feedforward Networks (6.5 back-propagation, read slowly)](https://www.deeplearningbook.org)
- [ ] **5.** *Build* · P03 backprop by hand (≥ 90% on MNIST)
- [ ] **6.** *Build* · P05 my own autograd engine
- [ ] ⏳ **7.** *Learn* · [Karpathy video 1: micrograd (started; resume here)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **8.** *Learn* · [Karpathy videos 2–3: makemore (bigram, MLP)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [x] **9.** *Board* · ESP32 step 0: toolchain installed, hello_world flashed (2026-12-19)
- [ ] **10.** *Board* · ESP32 steps 1–4: my own hello, RGB LED, BOOT button, esp_timer
- [ ] **11.** *Board* · P04 my trained network, inference in C, on the ESP32

**Done when:** I can derive ∂L/∂W for one layer on paper, check it numerically, and run my own C network on the ESP32.

---

## S4: Training depth, CNNs and transformers

*25 Jan → 14 Feb 2027 (3 weeks)*

**Needs:** S3  
**Concepts, in order:** initialisation, optimisers, BatchNorm · backprop through every layer · controlled experiments · convolution, pooling · attention and transformers

Do these in order:

- [ ] **1.** *Learn* · [Karpathy video 4: activations, gradients, BatchNorm](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **2.** *Learn* · [Karpathy video 5: backprop ninja (the deepest maths in the course)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **3.** *Read* · [Goodfellow ch 8 Optimization (8.3–8.5 SGD, momentum, init, Adam; 8.7.1 BatchNorm) and ch 7 Regularization (7.1, 7.8, 7.12)](https://www.deeplearningbook.org)
- [ ] **4.** *Read* · [Goodfellow ch 11 Practical Methodology (how to run experiments)](https://www.deeplearningbook.org)
- [ ] **5.** *Build* · P06 controlled experiments: learning rate, width, initialisation, one change at a time
- [ ] **6.** *Learn* · 01b CNN basics: convolution, channels, pooling, receptive field
- [ ] **7.** *Read* · [Goodfellow ch 9 Convolutional Networks](https://www.deeplearningbook.org)
- [ ] **8.** *Build* · P03b convolution from scratch
- [ ] **9.** *Learn* · [Karpathy video 6: WaveNet (deeper nets, how layers stack)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **10.** *Learn* · [Karpathy video 7: build GPT (attention and transformers)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)

**Done when:** My own CNN and a small GPT train well, and I can back each training choice with an experiment.

---

## S5: Efficient ML on the device

*15 Feb → 7 Mar 2027 (3 weeks)*

**Needs:** S0 (number representation), S3 (C inference), S4 (CNNs)  
**Concepts, in order:** pruning · quantization (int8) · neural architecture search · TinyML memory and latency

Do these in order:

- [ ] **1.** *Learn* · [MIT 6.5940 EfficientML: pruning, quantization, NAS, distillation and TinyML lectures](https://efficientml.ai)
- [ ] **2.** *Learn* · efficient-ml-learning chapters 01 pruning and 02 quantization
- [ ] **3.** *Build* · P07 prune my own network + sparse version in C
- [ ] **4.** *Build* · P08 int8 quantization in C
- [ ] **5.** *Board* · ESP32 bring-up and MAC benchmarks (float32 SRAM/PSRAM vs int8)
- [ ] **6.** *Board* · An int8 CNN on the board, latency and memory explained

**Done when:** A quantized CNN runs on the ESP32 and I can explain every number in its latency and memory.

---

## S6: Flagship project: a neural QEC decoder on the ESP32

*8 → 28 Mar 2027 (3 weeks)*

**Needs:** S2 (quantum basics), S4 (transformers), S5 (pruning, int8, the ESP32)  
**Concepts, in order:** quantum errors · repetition code · syndromes and decoding · neural decoders under a latency budget · robustness to bit flips

Do these in order:

- [ ] **1.** *Learn* · [Nielsen & Chuang chapter 10: quantum error correction (paid book)](https://www.cambridge.org/9781107002173)
- [ ] **2.** *Learn* · [Read: Gottesman, An Introduction to Quantum Error Correction and Fault-Tolerant Quantum Computation](https://arxiv.org/abs/0904.2557)
- [ ] **3.** *Build* · Q05 repetition code in my simulator: errors, syndromes, a lookup-table decoder, logical vs physical error rate
- [ ] **4.** *Learn* · [Read: Bausch et al. 2024, AlphaQubit (Nature)](https://doi.org/10.1038/s41586-024-08148-8)
- [ ] **5.** *Learn* · [Read: A Scalable, Fast and Programmable Neural Decoder ... Using Surface Codes (FPGA, sub-µs)](https://arxiv.org/abs/2305.15767)
- [ ] **6.** *Research* · Write predictions before running anything
- [ ] **7.** *Build* · Q06 small neural decoder for the repetition code: train in PyTorch, match or beat the lookup table
- [ ] **8.** *Board* · Q07 the decoder pruned and int8 in C on the ESP32: accuracy and latency per decode
- [ ] **9.** *Research* · [Bit-flip robustness of the int8 decoder](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md)
- [ ] **10.** *Research* · Report with figures (preprint or workshop-paper shape)

**Done when:** My neural decoder runs pruned and int8 in C on the ESP32 with measured latency and accuracy, its bit-flip robustness is tested, and the report is written.

---

## S7: April: tensor networks, real hardware, second study, write-up

*29 Mar → 25 Apr 2027 (4 weeks)*

**Needs:** S2, S5, S6  
**Concepts, in order:** tensor networks (MPS / tensor trains) · running on real quantum hardware · I9 across models and formats · final write-up

Do these in order:

- [ ] **1.** *Tensor networks* · [Read: Bridgeman & Chubb, Hand-waving and Interpretive Dance: tensor networks](https://arxiv.org/abs/1603.03039)
- [ ] **2.** *Tensor networks* · [Read: Novikov et al. 2015, Tensorizing Neural Networks](https://arxiv.org/abs/1509.06569)
- [ ] **3.** *Tensor networks* · [Idea I7: tensor-train compression of fc1 vs pruning at the same parameter count](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md)
- [ ] **4.** *Hardware* · [Run my repetition-code circuit on real IBM quantum hardware and decode its real syndromes](https://quantum.cloud.ibm.com)
- [ ] **5.** *Research* · [I9 across several models, sizes and number formats, on the ESP32](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md)
- [ ] **6.** *Write-up* · Final write-up of everything: what I built, measured and learned

**Done when:** I7 and I9 are measured and written up, and everything is done by 30 April.

---

## Ongoing: Research ideas (alongside every stage)

*Always*

**Needs:** the stage an idea belongs to  
**Concepts, in order:** idea log with predictions written before testing · papers are tracked separately in the Research Papers folder

Do these in order:

- [x] **1.** *Research* · [Idea log I1–I11 with predictions written before testing](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md) (2026-12-18)
- [x] **2.** *Research* · I4 experiments e06 and e06b: a shared start is what makes children mergeable (2026-12-19)

**Done when:** Every idea logged with a prediction before testing.

---

## Deliberately skipped
- Andrew Ng DLS Courses 3–5 in full: dip in only where needed.
- Andrew Ng's beginner Machine Learning Specialization: CS229 covers the same topics with full derivations.
- Goodfellow Part III and ch 10, 12: off this path (the book predates transformers, so Karpathy 7 covers those).
- ESL chapters on trees, boosting, ensembles, graphical models: off this path.
- Ng DLS Course 2: Goodfellow ch 7–8 cover it with fuller derivations.
- CS231n end to end: a reference, not a course to finish.
- Chasing new frameworks: this path is for depth, not breadth.
