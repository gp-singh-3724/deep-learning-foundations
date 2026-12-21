# Learning roadmap

The path through this repo and its sister repo **[efficient-ml-learning](https://github.com/gp-singh-3724/efficient-ml-learning)**,
ordered so that **every concept comes after the ones it needs**. Generated from the same plan file that
feeds my progress tracker. Legend: [x] done · ⏳ in progress · ▶ up next.

**Method, for every topic:** intuition → derivation on paper → my own code → measured (on hardware where it fits).

**Weekly rhythm (about 10 h):** 4 h learning · 4 h building · 2 h research (idea log, one paper, the current project).

Research papers are tracked separately, with their own notes; papers named below are the ones a stage relies on.

```mermaid
flowchart LR
    S0["S0 Maths"] --> S1["S1 Classical ML core"]
    S1 --> S2["S2 Quantum ML<br/>+ PCA, regularisation, SVM"]
    S1 --> S3["S3 Neural nets, backprop<br/>+ C on the ESP32"]
    S3 --> S4["S4 Training depth, CNNs,<br/>transformers"]
    S4 --> S5["S5 Efficient ML on device"]
    S0 --> S5
    S5 --> S6["S6 Research project I9"]
    S2 --> S7["S7 QEC neural decoders on the ESP32,<br/>tensor networks"]
    S4 --> S7
    S5 --> S7
```

---

## S0: Maths foundations (check off as revised, before or alongside S1)

**Needs:** nothing  
**Concepts, in order:** vectors, matrices, SVD · derivatives, chain rule, gradient · probability, softmax, cross-entropy · binary, fixed and floating point

Do these in order:

- [ ] **1.** *Learn + build* · 00a linear algebra recap + P00a
- [ ] **2.** *Learn + build* · 00b calculus recap + P00b
- [ ] **3.** *Learn + build* · 00c probability recap + P00c
- [ ] **4.** *Learn + build* · 00d number representation + P00d

**Done when:** Every P00 checker passes.

---

## S1: Classical ML core (now → 23 Dec 2026)

**Needs:** S0  
**Concepts, in order:** model, cost, gradient descent · linear regression · feature scaling · logistic regression and cross-entropy

Do these in order:

- [ ] **1.** *Learn* · [CS229 notes: linear regression (LMS, gradient descent, normal equations, probabilistic view)](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **2.** *Learn* · [CS229 (Autumn 2018): the linear regression and logistic regression lectures](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU)
- [ ] **3.** *Build* · P02 cost and gradient descent
- [ ] ⏳ **4.** *Learn* · [Ng DLS Course 1 week 2: logistic regression as a neural network](https://www.coursera.org/learn/neural-networks-deep-learning)
- [ ] **5.** *Learn* · [CS229 notes: classification and logistic regression](https://cs229.stanford.edu/main_notes.pdf)
- [ ] ▶ **6.** *Build* · P02c logistic regression (toy 2-D, breast cancer, MNIST 3 vs 5)

**Done when:** I can derive dJ/dz = a − y on paper, and my P02c passes on all three datasets.

---

## S2: Quantum ML, with the ML it needs (24 Dec 2026 → 13 Jan 2027)

**Needs:** S0 (linear algebra, probability), S1 (cost, gradient descent, logistic regression)  
**Concepts, in order:** complex linear algebra · PCA · qubits, gates, measurement · regularisation, bias/variance · variational circuits, parameter shift · SVMs and kernels · quantum kernels · barren plateaus

Do these in order:

- [ ] **1.** *Week 1 · Maths first* · 00e complex linear algebra for quantum + P00e: complex numbers, conjugate transpose, inner products, Hermitian and unitary matrices, tensor products, trace (to be written before 24 Dec)
- [ ] **2.** *Week 1 · ML first* · [StatQuest: PCA step-by-step (intuition)](https://www.youtube.com/watch?v=FgakZw6K1QQ)
- [ ] **3.** *Week 1 · ML first* · [CS229 notes: principal components analysis (the derivation)](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **4.** *Week 1 · ML first* · M01 PCA via SVD in NumPy: breast cancer's 30 features into 2–4 (one per qubit)
- [ ] **5.** *Week 1 · Quantum* · [IBM Quantum Learning, Basics of Quantum Information (Watrous)](https://quantum.cloud.ibm.com/learning/en/courses/basics-of-quantum-information)
- [ ] **6.** *Week 1 · Quantum* · [Free companion textbook: Watrous, Understanding Quantum Information and Computation (Unit I)](https://arxiv.org/abs/2507.11536)
- [ ] **7.** *Week 1 · Quantum* · [PennyLane Codebook: introduction modules](https://pennylane.ai/codebook)
- [ ] **8.** *Week 1 · Quantum* · [Nielsen & Chuang 1.1–1.3 and 2.1–2.2 (reference; paid book)](https://www.cambridge.org/9781107002173)
- [ ] **9.** *Week 1 · Quantum* · Q01 my own state-vector simulator in NumPy (Bell state: only 00 or 11, 50/50)
- [ ] **10.** *Week 2 · ML first* · [CS229 notes: generalization (bias/variance) and regularization and model selection](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **11.** *Week 2 · ML first* · M02 L2 regularisation and a validation split for my P02c; learning curves
- [ ] **12.** *Week 2 · Quantum* · [PennyLane demo: Variational classifier](https://pennylane.ai/demos/tutorial_variational_classifier)
- [ ] **13.** *Week 2 · Quantum* · [PennyLane demo: Quantum gradients with backpropagation (parameter shift)](https://pennylane.ai/demos/tutorial_backprop)
- [ ] **14.** *Week 2 · Quantum* · [Schuld & Petruccione, Machine Learning with Quantum Computers: encoding and variational circuits (paid book)](https://doi.org/10.1007/978-3-030-83098-4)
- [ ] **15.** *Week 2 · Quantum* · Q02 parameter-shift rule, derived and checked against finite differences
- [ ] **16.** *Week 2 · Quantum* · Q03 quantum classifier on the P02c toy data: my simulator, then PennyLane, same numbers
- [ ] **17.** *Week 3 · ML first* · [CS229 notes: kernel methods and support vector machines](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **18.** *Week 3 · ML first* · [CS229 (Autumn 2018): the SVM and kernels lectures](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU)
- [ ] **19.** *Week 3 · ML first* · [scikit-learn user guide: Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
- [ ] **20.** *Week 3 · ML first* · M03 classical SVM (RBF kernel) on breast cancer: the fair baseline for a quantum kernel
- [ ] **21.** *Week 3 · Quantum* · [PennyLane demo: Kernel-based training of quantum models with scikit-learn](https://pennylane.ai/demos/tutorial_kernel_based_training)
- [ ] **22.** *Week 3 · Quantum* · [Read: Schuld 2021, Supervised quantum ML models are kernel methods](https://arxiv.org/abs/2101.11020)
- [ ] **23.** *Week 3 · Quantum* · [Read: Cerezo et al. 2021, Variational Quantum Algorithms](https://arxiv.org/abs/2012.09265)
- [ ] **24.** *Week 3 · Quantum* · [Read: McClean et al. 2018, Barren plateaus](https://arxiv.org/abs/1803.11173)
- [ ] **25.** *Week 3 · Quantum* · Q04 breast cancer: quantum classifier vs my P02c and M03 (accuracy, parameters, shots, cost) + barren plateaus as qubits grow
- [ ] **26.** *Deliverable* · One-page write-up: where quantum helps ML, where it doesn't, where it meets edge AI

**Done when:** My own simulator and quantum classifier are measured against my P02c and a classical SVM, and the one-page write-up is done.

---

## S3: Neural networks and backprop (14 Jan → 14 Feb 2027)

**Needs:** S1 (logistic regression is one neuron)  
**Concepts, in order:** layers, activations · forward pass · backprop by hand · autograd · inference in C on the ESP32

Do these in order:

- [ ] **1.** *Learn* · [Ng DLS Course 1 week 3: shallow network](https://www.coursera.org/learn/neural-networks-deep-learning)
- [ ] **2.** *Build* · P01 neuron and layer
- [ ] **3.** *Learn* · [Ng DLS Course 1 week 4: deep network](https://www.coursera.org/learn/neural-networks-deep-learning)
- [ ] **4.** *Learn* · [CS229 notes (deep learning chapter) + lectures 11–12: derive backprop for one layer on paper](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **5.** *Build* · P03 backprop by hand (≥ 90% on MNIST)
- [ ] **6.** *Build* · P05 my own autograd engine
- [ ] ⏳ **7.** *Learn* · [Karpathy video 1: micrograd (started; resume here)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **8.** *Learn* · [Karpathy video 2: makemore (bigram)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **9.** *Learn* · [Karpathy video 3: makemore (MLP)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [x] **10.** *Board* · ESP32 step 0: toolchain installed, hello_world flashed (2026-12-19)
- [ ] **11.** *Board* · ESP32 step 1: my own hello
- [ ] **12.** *Board* · ESP32 steps 2–4: RGB LED, BOOT button, esp_timer
- [ ] **13.** *Board* · P04 my trained network, inference in C

**Done when:** I can derive ∂L/∂W for one layer on paper, check it numerically, and run my own C network on the ESP32.

---

## S4: Training depth, CNNs and transformers (15 Feb → 31 Mar 2027)

**Needs:** S3  
**Concepts, in order:** initialisation, optimisers, BatchNorm · controlled experiments · convolution, pooling, receptive field · attention and transformers

Do these in order:

- [ ] **1.** *Learn* · [Karpathy video 4: activations, gradients, BatchNorm](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **2.** *Learn* · [Karpathy video 5: backprop ninja](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **3.** *Learn* · [Ng DLS Course 2 (selected): initialisation, optimisers, BatchNorm, regularisation](https://www.coursera.org/learn/deep-neural-network)
- [ ] **4.** *Build* · P06 controlled experiments (one change at a time)
- [ ] **5.** *Learn* · 01b CNN basics: convolution, channels, pooling, receptive field
- [ ] **6.** *Build* · P03b convolution from scratch
- [ ] **7.** *Learn* · [Karpathy video 6: WaveNet (deeper nets, how layers stack)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [ ] **8.** *Learn* · [Karpathy video 7: build GPT (attention and transformers)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)

**Done when:** My own CNN and a small GPT train well, and I can back each training choice with an experiment.

---

## S5: Efficient ML on the device (1 Apr → 30 Apr 2027)

**Needs:** S0 (number representation), S3 (C inference), S4 (CNNs)  
**Concepts, in order:** pruning · quantization (int8) · TinyML memory and latency

Do these in order:

- [ ] **1.** *Learn* · [MIT 6.5940 EfficientML: pruning, quantization, NAS, TinyML lectures](https://efficientml.ai)
- [ ] **2.** *Learn* · efficient-ml-learning chapters 01 pruning and 02 quantization
- [ ] **3.** *Build* · P07 prune my own network + sparse version in C
- [ ] **4.** *Build* · P08 int8 quantization in C
- [ ] **5.** *Board* · ESP32 step 5: bring-up and MAC benchmarks
- [ ] **6.** *Board* · ESP32 step 6: my P04 network on the board
- [ ] **7.** *Board* · An int8 CNN on the board, latency and memory explained

**Done when:** A quantized CNN runs on the ESP32 and I can explain every number in its latency and memory.

---

## S6: First research project (I9: bit flips in compressed models) (May → Jun 2027)

**Needs:** S0 (bit flips), S5 (compressed models on the board)  
**Concepts, in order:** research question · predictions before experiments · fair baselines · writing up

Do these in order:

- [ ] **1.** *Research* · [Pick and sharpen the question: bit flips in compressed models (I9)](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md)
- [ ] **2.** *Research* · Write predictions before running anything
- [ ] **3.** *Research* · Several models, sizes and number formats
- [ ] **4.** *Research* · Real-board angle: memory faults on the ESP32
- [ ] **5.** *Research* · Write-up with figures (preprint or workshop paper)

**Done when:** A written report with figures that someone else could check.

---

## S7: Quantum bridge: error-correction decoders and tensor networks (Jul → Aug 2027)

**Needs:** S2 (quantum basics), S4 (transformers), S5 (pruning, int8, the ESP32)  
**Concepts, in order:** quantum errors and noise · repetition and surface codes · syndromes and decoding · neural decoders under a latency budget · tensor networks (MPS / tensor trains) · real quantum hardware

Do these in order:

- [ ] **1.** *QEC · Learn* · [Nielsen & Chuang chapter 10: quantum error correction (paid book)](https://www.cambridge.org/9781107002173)
- [ ] **2.** *QEC · Learn* · [Read: Gottesman, An Introduction to Quantum Error Correction and Fault-Tolerant Quantum Computation](https://arxiv.org/abs/0904.2557)
- [ ] **3.** *QEC · Build* · Q05 repetition code in my simulator: errors, syndromes, a lookup-table decoder, logical error rate vs physical error rate
- [ ] **4.** *QEC · Learn* · [Read: Bausch et al. 2024, Learning high-accuracy error decoding for quantum processors (AlphaQubit, Nature)](https://doi.org/10.1038/s41586-024-08148-8)
- [ ] **5.** *QEC · Learn* · [Read: A Scalable, Fast and Programmable Neural Decoder for Fault-Tolerant Quantum Computation Using Surface Codes (FPGA, sub-µs)](https://arxiv.org/abs/2305.15767)
- [ ] **6.** *QEC · Build* · Q06 small neural decoder for the repetition code: train in PyTorch, beat or match the lookup table
- [ ] **7.** *QEC · Board* · Q07 the decoder pruned and int8 in C on the ESP32: latency per decode measured against a 1 µs-style budget
- [ ] **8.** *Tensor networks* · [Read: Bridgeman & Chubb, Hand-waving and Interpretive Dance: An Introductory Course on Tensor Networks](https://arxiv.org/abs/1603.03039)
- [ ] **9.** *Tensor networks* · [Read: Novikov et al. 2015, Tensorizing Neural Networks](https://arxiv.org/abs/1509.06569)
- [ ] **10.** *Tensor networks* · [Idea I7: tensor-train compression of fc1 vs pruning at the same parameter count](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md)
- [ ] **11.** *Hardware* · [Run my repetition-code circuit on real quantum hardware (IBM Quantum) and decode its real syndromes](https://quantum.cloud.ibm.com)

**Done when:** My own small neural decoder runs in int8 C on the ESP32 with measured latency, and a tensor-train layer is measured against pruning.

---

## Ongoing: Research ideas (alongside every stage) (Always)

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
- CS231n end to end: a reference, not a course to finish.
- Chasing new frameworks: this path is for depth, not breadth.
