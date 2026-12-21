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
    S2 -. "quantum thread:<br/>algorithms → noise → QEC" .-> S6["S6 Flagship: neural QEC decoder<br/>on the ESP32, 3 weeks"]
    S4 --> S6
    S5 --> S6
    S6 --> S7["S7 April: QML frontier, tensor networks,<br/>real hardware, write-up"]
```

---

## S0: Maths foundations

*alongside S1–S2; check off as revised*

**Needs:** nothing  
**Concepts, in order:** vectors, matrices, SVD · derivatives, chain rule, gradient · probability, softmax, cross-entropy · binary, fixed and floating point

Do these in order:

- [ ] ⏳ **1.** *Read* · [Goodfellow ch 2 Linear Algebra (2.1–2.8 eigen and SVD, 2.12 PCA derived)](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) · 📄 [notes / text](https://www.deeplearningbook.org)
- [ ] **2.** *Learn + build* · [00a linear algebra recap + P00a](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
- [ ] **3.** *Learn + build* · [00b calculus recap + P00b](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
- [ ] **4.** *Read* · [Goodfellow ch 4 Numerical Computation (overflow, gradient, Jacobian, Hessian, KKT)](https://www.youtube.com/watch?v=XlYD8jn1ayE) · 📄 [notes / text](https://www.deeplearningbook.org)
- [ ] **5.** *Read* · [Goodfellow ch 3 Probability and Information Theory (3.13: entropy, KL, cross-entropy)](https://www.youtube.com/playlist?list=PL2SOU6wwxB0uwwH80KTQ6ht66KWxbzTIo) · 📄 [notes / text](https://www.deeplearningbook.org)
- [ ] **6.** *Learn + build* · [00c probability recap + P00c](https://www.youtube.com/playlist?list=PL2SOU6wwxB0uwwH80KTQ6ht66KWxbzTIo)
- [ ] **7.** *Learn + build* · [00d number representation + P00d](https://www.youtube.com/watch?v=PZRI1IfStY0)

**Done when:** Every P00 checker passes.

---

## S1: Classical ML core

*21 → 27 Dec 2026 (1 week)*

**Needs:** S0  
**Concepts, in order:** model, cost, gradient descent · linear regression · feature scaling · logistic regression and cross-entropy

Do these in order:

- [ ] **1.** *Learn* · [CS229 Lecture 2 + notes: linear regression (LMS, gradient descent, normal equations, probabilistic view)](https://www.youtube.com/watch?v=4b4MUYve_U8) · 📄 [notes / text](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **2.** *Read* · [ESL 3.1–3.2 least squares (deeper second pass)](https://www.youtube.com/playlist?list=PLoROMvodv4rPP6braWoRt5UCXYZ71GZIQ) · 📄 [notes / text](https://hastie.su.domains/ElemStatLearn/)
- [ ] **3.** *Build* · P02 cost and gradient descent
- [ ] ⏳ **4.** *Learn* · [Ng DLS Course 1 week 2: logistic regression as a neural network](https://www.youtube.com/playlist?list=PLkDaE6sCZn6Ec-XTbcX1uRg2_u4xOEky0) · 📄 [notes / text](https://www.coursera.org/learn/neural-networks-deep-learning)
- [ ] **5.** *Learn* · [CS229 Lecture 3 + notes: classification and logistic regression](https://www.youtube.com/watch?v=het9HFqo1TQ) · 📄 [notes / text](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **6.** *Learn* · [CS229 Lecture 4 + notes: perceptron and generalized linear models (why sigmoid, softmax and cross-entropy come out of the maths)](https://www.youtube.com/watch?v=iZTeva0WSTQ) · 📄 [notes / text](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **7.** *Learn* · [CS229 Lecture 5 + notes: GDA and Naive Bayes (generative vs discriminative models)](https://www.youtube.com/watch?v=nt63k3bfXS0) · 📄 [notes / text](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **8.** *Read* · [ESL 4.4 logistic regression (Newton / IRLS) + Goodfellow 5.5 maximum likelihood](https://www.youtube.com/playlist?list=PLoROMvodv4rPP6braWoRt5UCXYZ71GZIQ) · 📄 [notes / text](https://hastie.su.domains/ElemStatLearn/)
- [ ] ▶ **9.** *Build* · P02c logistic regression (toy 2-D, breast cancer, MNIST 3 vs 5)

**Done when:** I can derive dJ/dz = a − y on paper, and my P02c passes on all three datasets.

---

## S2: Quantum foundations and first QML, with the ML it needs

*28 Dec 2026 → 10 Jan 2027 (2 weeks)*

**Needs:** S0 (linear algebra, probability), S1 (cost, gradient descent, logistic regression)  
**Concepts, in order:** complex linear algebra · PCA · qubits, gates, measurement · entanglement, teleportation · regularisation, bias/variance · data encoding · variational circuits, parameter shift · SVMs and kernels · quantum kernels · barren plateaus

Do these in order:

- [ ] **1.** *Week 1 · Maths first* · [00e complex linear algebra for quantum + P00e: complex numbers, conjugate transpose, inner products, Hermitian and unitary matrices, tensor products, trace (to be written before S2)](https://www.youtube.com/watch?v=F_Riqjdh2oM)
- [ ] **2.** *Week 1 · ML first* · [StatQuest PCA, then CS229 Lecture 15 + notes: principal components analysis](https://www.youtube.com/watch?v=FgakZw6K1QQ) · 📄 [notes / text](https://cs229.stanford.edu/main_notes.pdf) · ▶ [CS229 Lecture 15: PCA and ICA](https://www.youtube.com/watch?v=dyb_cFywuik)
- [ ] **3.** *Week 1 · ML first* · [ESL 14.5.1 principal components (second pass)](https://www.youtube.com/playlist?list=PLoROMvodv4rPP6braWoRt5UCXYZ71GZIQ) · 📄 [notes / text](https://hastie.su.domains/ElemStatLearn/)
- [ ] **4.** *Week 1 · ML first* · M01 PCA via SVD in NumPy: breast cancer's 30 features into 2–4 (one per qubit)
- [ ] **5.** *Week 1 · Quantum* · [IBM course 1, Basics of Quantum Information: single systems, multiple systems, circuits, entanglement in action (same text as Watrous Unit I)](https://www.youtube.com/watch?v=3-c4xJa7Flk) · 📄 [notes / text](https://quantum.cloud.ibm.com/learning/en/courses/basics-of-quantum-information) · ▶ [Watrous lesson 02 Multiple systems](https://www.youtube.com/watch?v=DfZZS8Spe7U), [Watrous lesson 03 Quantum circuits](https://www.youtube.com/watch?v=30U2DTfIrOU), [Watrous lesson 04 Entanglement in action](https://www.youtube.com/watch?v=GSsElSQgMbU), [Gentle first pass: Michael Nielsen, Quantum computing for the determined](https://www.youtube.com/playlist?list=PL1826E60FD05B44E4)
- [ ] **6.** *Week 1 · Quantum* · Q01 my own state-vector simulator in NumPy: Bell state (only 00 or 11, 50/50) and teleportation
- [ ] **7.** *Week 1 · Hardware* · [First real-hardware run: my Bell circuit on an IBM device; compare its counts with my simulator](https://quantum.cloud.ibm.com)
- [ ] **8.** *Week 1 · ML first* · [CS229 Lecture 8 + notes: generalization (bias/variance), regularization and model selection](https://www.youtube.com/watch?v=rjbkWSTjHzM) · 📄 [notes / text](https://cs229.stanford.edu/main_notes.pdf) · ▶ [CS229 discussion section: Learning theory](https://www.youtube.com/watch?v=iVOxMcumR4A)
- [ ] **9.** *Week 1 · ML first* · [ESL 7.1–7.3 bias-variance and 3.4.1 ridge, or Goodfellow ch 5.2–5.4 if short of time](https://www.youtube.com/playlist?list=PLoROMvodv4rPP6braWoRt5UCXYZ71GZIQ) · 📄 [notes / text](https://hastie.su.domains/ElemStatLearn/)
- [ ] **10.** *Week 1 · ML first* · M02 L2 regularisation and a validation split for my P02c; learning curves
- [ ] **11.** *Week 2 · Quantum* · [IBM Quantum machine learning course, part 1: data encoding and variational circuits (the QML spine)](https://www.youtube.com/watch?v=-sxlXNz7ZxU) · 📄 [notes / text](https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning) · ▶ [QGSS 2021 6.1: From variational to linear classifiers](https://www.youtube.com/watch?v=m6EzmYsEOiI), [Maria Schuld: Quantum machine learning (MLSS 2020)](https://www.youtube.com/watch?v=C_lBYKV_pJo), [QGSS 2021 Quantum machine learning (full playlist)](https://www.youtube.com/playlist?list=PLOFEBzvs-VvqJwybFxkTiDzhf5E11p8BI)
- [ ] **12.** *Week 2 · Quantum* · [PennyLane demo: Variational classifier](https://pennylane.ai/demos/tutorial_variational_classifier)
- [ ] **13.** *Week 2 · Quantum* · [PennyLane demo: Quantum gradients with backpropagation (parameter shift)](https://pennylane.ai/demos/tutorial_backprop)
- [ ] **14.** *Week 2 · Quantum* · [Schuld & Petruccione, Machine Learning with Quantum Computers: encoding, variational circuits, kernels (paid book)](https://www.youtube.com/playlist?list=PLmRxgFnCIhaMgvot-Xuym_hn69lmzIokg) · 📄 [notes / text](https://doi.org/10.1007/978-3-030-83098-4)
- [ ] **15.** *Week 2 · Quantum* · Q02 parameter-shift rule, derived and checked against finite differences
- [ ] **16.** *Week 2 · Quantum* · Q03 quantum classifier on the P02c toy data: my simulator, then PennyLane, same numbers
- [ ] **17.** *Week 2 · ML first* · [CS229 Lectures 6–7 + notes: support vector machines, then kernels](https://www.youtube.com/watch?v=lDwow4aOrtg) · 📄 [notes / text](https://cs229.stanford.edu/main_notes.pdf) · ▶ [CS229 Lecture 7: Kernels](https://www.youtube.com/watch?v=8NYoQiRANpg)
- [ ] **18.** *Week 2 · ML first* · [ESL 12.1–12.3 support vector classifiers and kernels (second pass)](https://www.youtube.com/playlist?list=PLoROMvodv4rPP6braWoRt5UCXYZ71GZIQ) · 📄 [notes / text](https://hastie.su.domains/ElemStatLearn/)
- [ ] **19.** *Week 2 · ML first* · M03 classical SVM (RBF kernel) on breast cancer: the fair baseline for a quantum kernel
- [ ] **20.** *Week 2 · Quantum* · [IBM Quantum machine learning course, part 2: quantum kernels](https://www.youtube.com/watch?v=zw3JYUrS-v8) · 📄 [notes / text](https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning) · ▶ [QGSS 2021 7.1: Quantum kernels in practice](https://www.youtube.com/watch?v=LmQcSxgINis), [QGSS 2021 Lab 3: Quantum kernels and SVMs](https://www.youtube.com/watch?v=GVhCOTzAkCM), [Maria Schuld: Quantum-enhanced kernel methods](https://www.youtube.com/watch?v=uDAAi5aQbMU)
- [ ] **21.** *Week 2 · Quantum* · [Read: Schuld 2021, Supervised quantum ML models are kernel methods](https://www.youtube.com/watch?v=uDAAi5aQbMU) · 📄 [notes / text](https://arxiv.org/abs/2101.11020)
- [ ] **22.** *Week 2 · Quantum* · [Read: McClean et al. 2018, Barren plateaus](https://www.youtube.com/watch?v=0ENQXz9tDww) · 📄 [notes / text](https://arxiv.org/abs/1803.11173) · ▶ [Marco Cerezo: Barren plateaus and overparametrization](https://www.youtube.com/watch?v=q-5mGVjNxQg)
- [ ] **23.** *Week 2 · Quantum* · Q04 breast cancer: quantum classifier and a quantum kernel vs my P02c and M03 (accuracy, parameters, shots, cost) + barren plateaus as qubits grow
- [ ] **24.** *Deliverable* · One-page write-up: where quantum helps ML, where it doesn't, where it meets edge AI

**Done when:** My own simulator runs teleportation, my quantum classifier and quantum kernel are measured against my P02c and a classical SVM, a Bell state has run on real hardware, and the one-page write-up is done.

---

## S3: Neural networks and backprop

*11 → 24 Jan 2027 (2 weeks)*

**Needs:** S1 (logistic regression is one neuron)  
**Concepts, in order:** layers, activations · forward pass · backprop by hand · autograd · inference in C on the ESP32 · quantum thread: query algorithms, QFT, phase estimation, Grover

Do these in order:

- [ ] **1.** *Learn* · [Ng DLS Course 1 weeks 3–4: shallow and deep networks](https://www.youtube.com/playlist?list=PLkDaE6sCZn6Ec-XTbcX1uRg2_u4xOEky0) · 📄 [notes / text](https://www.coursera.org/learn/neural-networks-deep-learning) · ▶ [3Blue1Brown: Neural networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [ ] **2.** *Build* · P01 neuron and layer
- [ ] **3.** *Learn* · [CS229 notes (deep learning chapter) + lectures 10–11: derive backprop for one layer on paper](https://www.youtube.com/watch?v=MfIjxPh6Pys) · 📄 [notes / text](https://cs229.stanford.edu/main_notes.pdf) · ▶ [CS229 Lecture 11: Backprop and improving neural networks](https://www.youtube.com/watch?v=zUazLXZZA2U)
- [ ] **4.** *Read* · [Goodfellow ch 6 Deep Feedforward Networks (6.5 back-propagation, read slowly)](https://www.youtube.com/watch?v=kWOPkec1RSQ) · 📄 [notes / text](https://www.deeplearningbook.org)
- [ ] **5.** *Build* · P03 backprop by hand (≥ 90% on MNIST)
- [ ] **6.** *Build* · P05 my own autograd engine
- [ ] ⏳ **7.** *Learn* · [Karpathy video 1: micrograd (started; resume here)](https://www.youtube.com/watch?v=VMj-3S1tku0)
- [ ] **8.** *Learn* · [Karpathy videos 2–3: makemore (bigram, MLP)](https://www.youtube.com/watch?v=PaCmpygFfXo) · ▶ [Karpathy 3: makemore MLP](https://www.youtube.com/watch?v=TCH_1BHY58I)
- [x] **9.** *Board* · ESP32 step 0: toolchain installed, hello_world flashed (2026-12-19)
- [ ] **10.** *Board* · ESP32 steps 1–4: my own hello, RGB LED, BOOT button, esp_timer
- [ ] **11.** *Board* · P04 my trained network, inference in C, on the ESP32
- [ ] **12.** *Quantum thread* · [IBM course 2, Fundamentals of Quantum Algorithms: query algorithms, QFT, phase estimation, Grover](https://www.youtube.com/watch?v=2wticzHE1vs) · 📄 [notes / text](https://quantum.cloud.ibm.com/learning/en/courses/fundamentals-of-quantum-algorithms) · ▶ [Watrous lesson 06 Algorithmic foundations](https://www.youtube.com/watch?v=2wxxvwRGANQ), [Watrous lesson 07 Phase estimation and factoring](https://www.youtube.com/watch?v=4nT0BTUxhJY), [Watrous lesson 08 Grover's algorithm](https://www.youtube.com/watch?v=hnpjC8WQVrQ), [Alternative view: Ryan O'Donnell, Quantum Computation at CMU](https://www.youtube.com/playlist?list=PLm3J0oaFux3YL5qLskC6xQ24JpMwOAeJz)
- [ ] **13.** *Quantum thread* · Q08 Deutsch–Jozsa, Grover and phase estimation in my simulator (phase estimation reads out an eigenvalue)

**Done when:** I can derive ∂L/∂W for one layer on paper, check it numerically, and run my own C network on the ESP32; Grover and phase estimation run in my simulator.

---

## S4: Training depth, CNNs and transformers

*25 Jan → 14 Feb 2027 (3 weeks)*

**Needs:** S3  
**Concepts, in order:** initialisation, optimisers, BatchNorm · backprop through every layer · controlled experiments · convolution, pooling · attention and transformers · quantum thread: density matrices, noise channels, general measurements

Do these in order:

- [ ] **1.** *Learn* · [Karpathy video 4: activations, gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc)
- [ ] **2.** *Learn* · [Karpathy video 5: backprop ninja (the deepest maths in the course)](https://www.youtube.com/watch?v=q8SA3rM6ckI)
- [ ] **3.** *Read* · [Goodfellow ch 8 Optimization (8.3–8.5 SGD, momentum, init, Adam; 8.7.1 BatchNorm) and ch 7 Regularization (7.1, 7.8, 7.12)](https://www.youtube.com/watch?v=hPlGXESi5f4) · 📄 [notes / text](https://www.deeplearningbook.org) · ▶ [Ng DLS Course 2 on YouTube (optional)](https://www.youtube.com/playlist?list=PLkDaE6sCZn6Hn0vK8co82zjQtt3T2Nkqc)
- [ ] **4.** *Read* · [Goodfellow ch 11 Practical Methodology (how to run experiments)](https://www.youtube.com/watch?v=ORrStCArmP4) · 📄 [notes / text](https://www.deeplearningbook.org) · ▶ [Deep Learning Book Club: chapter 11](https://www.youtube.com/watch?v=FgmP2MFBZnk)
- [ ] **5.** *Build* · P06 controlled experiments: learning rate, width, initialisation, one change at a time
- [ ] **6.** *Learn* · [01b CNN basics: convolution, channels, pooling, receptive field](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16)
- [ ] **7.** *Read* · [Goodfellow ch 9 Convolutional Networks](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) · 📄 [notes / text](https://www.deeplearningbook.org)
- [ ] **8.** *Build* · P03b convolution from scratch
- [ ] **9.** *Learn* · [Karpathy video 6: WaveNet (deeper nets, how layers stack)](https://www.youtube.com/watch?v=t3YJ5hKiMQ0)
- [ ] **10.** *Learn* · [Karpathy video 7: build GPT (attention and transformers)](https://www.youtube.com/watch?v=kCc8FmEb1nY) · ▶ [3Blue1Brown: transformers and attention (Neural networks ch. 5–6)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [ ] **11.** *Quantum thread* · [IBM course 3, General Formulation of Quantum Information: density matrices, channels, general measurements](https://www.youtube.com/watch?v=CeK9ry8G8HQ) · 📄 [notes / text](https://quantum.cloud.ibm.com/learning/en/courses/general-formulation-of-quantum-information) · ▶ [Watrous lesson 10 Quantum channels](https://www.youtube.com/watch?v=cMl-xIDSmXI), [Watrous lesson 11 General measurements](https://www.youtube.com/watch?v=Xi9YTYzQErY), [Watrous lesson 12 Purifications and fidelity](https://www.youtube.com/watch?v=jemWEdnJTnI), [QGSS 2021 3.1: Noise in quantum computers, part 1](https://www.youtube.com/watch?v=kV0RsKXSqRg), [QGSS 2021 3.2: Noise in quantum computers, part 2](https://www.youtube.com/watch?v=9igrPgbU1ro), [Deeper (graduate): John Preskill, Caltech Ph/CS 219A](https://www.youtube.com/playlist?list=PL0ojjrEqIyPy-1RRD8cTD_lF1hflo89Iu)
- [ ] **12.** *Quantum thread* · Q09 density matrices and noise channels (bit-flip, depolarising) in my simulator; rerun Q03 under noise and shots
- [ ] **13.** *Quantum thread* · [Read: Cerezo et al. 2021, Variational Quantum Algorithms](https://www.youtube.com/watch?v=Q0XEvj0GsaE) · 📄 [notes / text](https://arxiv.org/abs/2012.09265)

**Done when:** My own CNN and a small GPT train well, and I can back each training choice with an experiment; my simulator handles noise and I have measured what noise does to my quantum classifier.

---

## S5: Efficient ML on the device

*15 Feb → 7 Mar 2027 (3 weeks)*

**Needs:** S0 (number representation), S3 (C inference), S4 (CNNs)  
**Concepts, in order:** pruning · quantization (int8) · neural architecture search · TinyML memory and latency · quantum thread: error-correcting codes, stabilisers, surface codes

Do these in order:

- [ ] **1.** *Learn* · [MIT 6.5940 EfficientML: pruning, quantization, NAS, distillation and TinyML lectures](https://www.youtube.com/playlist?list=PL80kAHvQbh-qGtNc54A6KW4i4bkTPjiRF) · 📄 [notes / text](https://efficientml.ai)
- [ ] **2.** *Learn* · efficient-ml-learning chapters 01 pruning and 02 quantization
- [ ] **3.** *Build* · P07 prune my own network + sparse version in C
- [ ] **4.** *Build* · P08 int8 quantization in C
- [ ] **5.** *Board* · ESP32 bring-up and MAC benchmarks (float32 SRAM/PSRAM vs int8)
- [ ] **6.** *Board* · An int8 CNN on the board, latency and memory explained
- [ ] **7.** *Quantum thread* · [IBM course 4, Foundations of Quantum Error Correction: repetition and Shor codes, stabilisers, CSS, toric and surface codes](https://www.youtube.com/watch?v=OoQSdcKAIZc) · 📄 [notes / text](https://quantum.cloud.ibm.com/learning/en/courses/foundations-of-quantum-error-correction) · ▶ [Watrous lesson 14 The stabilizer formalism](https://www.youtube.com/watch?v=3ib2JP_LeIU), [Watrous lesson 15 Quantum error correction](https://www.youtube.com/watch?v=9TCIOm8gcVQ), [Watrous lesson 16 Fault-tolerant computation](https://www.youtube.com/watch?v=aeaqXh2XXMk), [Victor Albert: Overview of quantum error correction (KITP)](https://www.youtube.com/watch?v=-GpFYmgxzkg), [Google Quantum AI: Scaling a surface code logical qubit](https://www.youtube.com/watch?v=dVkLNwSTBU0)

**Done when:** A quantized CNN runs on the ESP32 and I can explain every number in its latency and memory; I can explain how the surface code detects errors.

---

## S6: Flagship project: a neural QEC decoder on the ESP32

*8 → 28 Mar 2027 (3 weeks)*

**Needs:** S2 (quantum basics), S4 (transformers, noise), S5 (pruning, int8, the ESP32, QEC theory)  
**Concepts, in order:** quantum errors · repetition code · syndromes and decoding · neural decoders under a latency budget · robustness to bit flips

Do these in order:

- [ ] **1.** *Learn* · [Read: Gottesman, An Introduction to Quantum Error Correction and Fault-Tolerant Quantum Computation](https://www.youtube.com/watch?v=ltJ1jXQeDl8) · 📄 [notes / text](https://arxiv.org/abs/0904.2557)
- [ ] **2.** *Build* · [Q05 repetition code in my simulator: errors, syndromes, a lookup-table decoder, logical vs physical error rate](https://www.youtube.com/watch?v=wFojNmYnhCU) · ▶ [Build a QEC decoder, part 2: decoders and MWPM](https://www.youtube.com/watch?v=VG1BTAqwlvg)
- [ ] **3.** *Learn* · [Read: Bausch et al. 2024, AlphaQubit (Nature)](https://www.youtube.com/watch?v=v6_q8Jg8uk8) · 📄 [notes / text](https://doi.org/10.1038/s41586-024-08148-8)
- [ ] **4.** *Learn* · [Read: A Scalable, Fast and Programmable Neural Decoder ... Using Surface Codes (FPGA, sub-µs)](https://www.youtube.com/watch?v=PN2xO_2vHS4) · 📄 [notes / text](https://arxiv.org/abs/2305.15767)
- [ ] **5.** *Research* · Write predictions before running anything
- [ ] **6.** *Build* · [Q06 small neural decoder for the repetition code: train in PyTorch, match or beat the lookup table](https://www.youtube.com/watch?v=gbitcVKRT10)
- [ ] **7.** *Board* · Q07 the decoder pruned and int8 in C on the ESP32: accuracy and latency per decode
- [ ] **8.** *Research* · [Bit-flip robustness of the int8 decoder](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md)
- [ ] **9.** *Research* · Report with figures (preprint or workshop-paper shape)

**Done when:** My neural decoder runs pruned and int8 in C on the ESP32 with measured latency and accuracy, its bit-flip robustness is tested, and the report is written.

---

## S7: April: QML research frontier, tensor networks, real hardware, write-up

*29 Mar → 25 Apr 2027 (4 weeks)*

**Needs:** S2, S5, S6  
**Concepts, in order:** expressivity and data encoding · generalisation · when quantum models are classically simulable · QCNNs · quantum kernels on hardware · tensor networks (MPS / tensor trains) · I9 across models and formats · final write-up

Do these in order:

- [ ] **1.** *QML frontier* · [Read: Schuld, Sweke, Meyer 2021, data encoding and the expressive power of quantum models](https://www.youtube.com/watch?v=1-IrbRR4rwM) · 📄 [notes / text](https://arxiv.org/abs/2008.08605) · ▶ [3Blue1Brown: But what is the Fourier transform?](https://www.youtube.com/watch?v=spUNpyF58BY)
- [ ] **2.** *QML frontier* · Q10 reproduce the Fourier-spectrum result: repeat the encoding gate and watch the model's frequencies grow
- [ ] **3.** *QML frontier* · [Read: Havlíček et al. 2019, quantum-enhanced feature spaces (quantum kernels on hardware)](https://www.youtube.com/watch?v=rzSYSsTllVE) · 📄 [notes / text](https://arxiv.org/abs/1804.11326)
- [ ] **4.** *QML frontier* · [Read: Caro et al. 2022, Generalization in QML from few training data](https://www.youtube.com/watch?v=CEEBy54cIzo) · 📄 [notes / text](https://arxiv.org/abs/2111.05292)
- [ ] **5.** *QML frontier* · [Read: Cerezo et al. 2025, Does provable absence of barren plateaus imply classical simulability?](https://www.youtube.com/watch?v=8bfUMdj0-x4) · 📄 [notes / text](https://arxiv.org/abs/2312.09121)
- [ ] **6.** *QML frontier* · [Read: Cong, Choi, Lukin 2019, Quantum Convolutional Neural Networks (built on QEC ideas)](https://www.youtube.com/watch?v=C7kK5m7d10Q) · 📄 [notes / text](https://arxiv.org/abs/1810.03787)
- [ ] **7.** *QML frontier* · [Optional: IBM Quantum machine learning exam for the digital badge](https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning)
- [ ] **8.** *Tensor networks* · [Read: Bridgeman & Chubb, Hand-waving and Interpretive Dance: tensor networks](https://www.youtube.com/watch?v=AmQNaYhhGss) · 📄 [notes / text](https://arxiv.org/abs/1603.03039) · ▶ [Andrew Darmawan: Tensor-network methods and QEC, part 1](https://www.youtube.com/watch?v=bp4Iy4dg5RI)
- [ ] **9.** *Tensor networks* · [Read: Novikov et al. 2015, Tensorizing Neural Networks](https://arxiv.org/abs/1509.06569)
- [ ] **10.** *Tensor networks* · [Idea I7: tensor-train compression of fc1 vs pruning at the same parameter count](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md)
- [ ] **11.** *Hardware* · [Run my repetition-code circuit on real IBM quantum hardware and decode its real syndromes](https://quantum.cloud.ibm.com)
- [ ] **12.** *Research* · [I9 across several models, sizes and number formats, on the ESP32](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md)
- [ ] **13.** *Write-up* · Final write-up of everything: what I built, measured and learned

**Done when:** I can argue, with my own experiments and the literature, where QML can and cannot beat classical ML; I7 and I9 are written up; all by 30 April.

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
- Nielsen & Chuang, Watrous textbook, PennyLane Codebook as courses: the IBM series is the same Watrous material with exercises; use N&C as a reference only.
- CS229 lectures 9 (trees), 13–14 (EM, factor analysis) and 16–20 (ICA, reinforcement learning): off this path.
- CS231n end to end: a reference, not a course to finish.
- Chasing new frameworks: this path is for depth, not breadth.
