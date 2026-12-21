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

- [ ] ⏳ **1.** *Read* · [Goodfellow ch 2 Linear Algebra (2.1–2.8 eigen and SVD, 2.12 PCA derived)](https://www.deeplearningbook.org) · ▶ [3Blue1Brown: Essence of linear algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
- [ ] **2.** *Learn + build* · 00a linear algebra recap + P00a · ▶ [3Blue1Brown: Essence of linear algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
- [ ] **3.** *Learn + build* · 00b calculus recap + P00b · ▶ [3Blue1Brown: Essence of calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
- [ ] **4.** *Read* · [Goodfellow ch 4 Numerical Computation (overflow, gradient, Jacobian, Hessian, KKT)](https://www.deeplearningbook.org)
- [ ] **5.** *Read* · [Goodfellow ch 3 Probability and Information Theory (3.13: entropy, KL, cross-entropy)](https://www.deeplearningbook.org)
- [ ] **6.** *Learn + build* · 00c probability recap + P00c · ▶ [Harvard Stat 110: Probability](https://www.youtube.com/playlist?list=PL2SOU6wwxB0uwwH80KTQ6ht66KWxbzTIo)
- [ ] **7.** *Learn + build* · 00d number representation + P00d · ▶ [Computerphile: Floating point numbers](https://www.youtube.com/watch?v=PZRI1IfStY0)

**Done when:** Every P00 checker passes.

---

## S1: Classical ML core

*21 → 27 Dec 2026 (1 week)*

**Needs:** S0  
**Concepts, in order:** model, cost, gradient descent · linear regression · feature scaling · logistic regression and cross-entropy

Do these in order:

- [ ] **1.** *Learn* · [CS229 notes: linear regression (LMS, gradient descent, normal equations, probabilistic view)](https://cs229.stanford.edu/main_notes.pdf) · ▶ [CS229 Lecture 2: Linear regression and gradient descent](https://www.youtube.com/watch?v=4b4MUYve_U8)
- [ ] **2.** *Learn* · [CS229 (Autumn 2018) lectures 2 and 3 on video: linear regression, then logistic regression](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) · ▶ [CS229 Lecture 2: Linear regression and gradient descent](https://www.youtube.com/watch?v=4b4MUYve_U8), [CS229 Lecture 3: Locally weighted and logistic regression](https://www.youtube.com/watch?v=het9HFqo1TQ)
- [ ] **3.** *Read* · [ESL 3.1–3.2 least squares (deeper second pass)](https://hastie.su.domains/ElemStatLearn/)
- [ ] **4.** *Build* · P02 cost and gradient descent
- [ ] ⏳ **5.** *Learn* · [Ng DLS Course 1 week 2: logistic regression as a neural network](https://www.coursera.org/learn/neural-networks-deep-learning) · ▶ [Ng DLS Course 1 on YouTube (free)](https://www.youtube.com/playlist?list=PLkDaE6sCZn6Ec-XTbcX1uRg2_u4xOEky0)
- [ ] **6.** *Learn* · [CS229 notes: classification and logistic regression](https://cs229.stanford.edu/main_notes.pdf) · ▶ [CS229 Lecture 3: Locally weighted and logistic regression](https://www.youtube.com/watch?v=het9HFqo1TQ)
- [ ] **7.** *Read* · [ESL 4.4 logistic regression (Newton / IRLS) + Goodfellow 5.5 maximum likelihood](https://hastie.su.domains/ElemStatLearn/)
- [ ] ▶ **8.** *Build* · P02c logistic regression (toy 2-D, breast cancer, MNIST 3 vs 5)

**Done when:** I can derive dJ/dz = a − y on paper, and my P02c passes on all three datasets.

---

## S2: Quantum foundations and first QML, with the ML it needs

*28 Dec 2026 → 10 Jan 2027 (2 weeks)*

**Needs:** S0 (linear algebra, probability), S1 (cost, gradient descent, logistic regression)  
**Concepts, in order:** complex linear algebra · PCA · qubits, gates, measurement · entanglement, teleportation · regularisation, bias/variance · data encoding · variational circuits, parameter shift · SVMs and kernels · quantum kernels · barren plateaus

Do these in order:

- [ ] **1.** *Week 1 · Maths first* · 00e complex linear algebra for quantum + P00e: complex numbers, conjugate transpose, inner products, Hermitian and unitary matrices, tensor products, trace (to be written before S2) · ▶ [Microsoft Research: Quantum computing for computer scientists](https://www.youtube.com/watch?v=F_Riqjdh2oM)
- [ ] **2.** *Week 1 · ML first* · [CS229 notes: principal components analysis (StatQuest PCA for intuition first)](https://cs229.stanford.edu/main_notes.pdf) · ▶ [StatQuest: PCA step by step](https://www.youtube.com/watch?v=FgakZw6K1QQ)
- [ ] **3.** *Week 1 · ML first* · [ESL 14.5.1 principal components (second pass)](https://hastie.su.domains/ElemStatLearn/)
- [ ] **4.** *Week 1 · ML first* · M01 PCA via SVD in NumPy: breast cancer's 30 features into 2–4 (one per qubit)
- [ ] **5.** *Week 1 · Quantum* · [IBM course 1, Basics of Quantum Information: single systems, multiple systems, circuits, entanglement in action (same text as Watrous Unit I)](https://quantum.cloud.ibm.com/learning/en/courses/basics-of-quantum-information) · ▶ [Watrous video lessons (Qiskit)](https://www.youtube.com/playlist?list=PLOFEBzvs-VvqKKMXX4vbi4EB1uaErFMSO)
- [ ] **6.** *Week 1 · Quantum* · Q01 my own state-vector simulator in NumPy: Bell state (only 00 or 11, 50/50) and teleportation
- [ ] **7.** *Week 1 · Hardware* · [First real-hardware run: my Bell circuit on an IBM device; compare its counts with my simulator](https://quantum.cloud.ibm.com)
- [ ] **8.** *Week 1 · ML first* · [CS229 notes: generalization (bias/variance) and regularization and model selection](https://cs229.stanford.edu/main_notes.pdf) · ▶ [CS229 Lecture 8: Data splits, models and cross-validation](https://www.youtube.com/watch?v=rjbkWSTjHzM)
- [ ] **9.** *Week 1 · ML first* · [ESL 7.1–7.3 bias-variance and 3.4.1 ridge, or Goodfellow ch 5.2–5.4 if short of time](https://hastie.su.domains/ElemStatLearn/)
- [ ] **10.** *Week 1 · ML first* · M02 L2 regularisation and a validation split for my P02c; learning curves
- [ ] **11.** *Week 2 · Quantum* · [IBM Quantum machine learning course, part 1: data encoding and variational circuits (the QML spine)](https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning)
- [ ] **12.** *Week 2 · Quantum* · [PennyLane demo: Variational classifier](https://pennylane.ai/demos/tutorial_variational_classifier)
- [ ] **13.** *Week 2 · Quantum* · [PennyLane demo: Quantum gradients with backpropagation (parameter shift)](https://pennylane.ai/demos/tutorial_backprop)
- [ ] **14.** *Week 2 · Quantum* · [Schuld & Petruccione, Machine Learning with Quantum Computers: encoding, variational circuits, kernels (paid book)](https://doi.org/10.1007/978-3-030-83098-4)
- [ ] **15.** *Week 2 · Quantum* · Q02 parameter-shift rule, derived and checked against finite differences
- [ ] **16.** *Week 2 · Quantum* · Q03 quantum classifier on the P02c toy data: my simulator, then PennyLane, same numbers
- [ ] **17.** *Week 2 · ML first* · [CS229 notes: kernel methods and support vector machines](https://cs229.stanford.edu/main_notes.pdf)
- [ ] **18.** *Week 2 · ML first* · [CS229 (Autumn 2018) lectures 6 and 7 on video: SVMs, then kernels](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) · ▶ [CS229 Lecture 6: Support vector machines](https://www.youtube.com/watch?v=lDwow4aOrtg), [CS229 Lecture 7: Kernels](https://www.youtube.com/watch?v=8NYoQiRANpg)
- [ ] **19.** *Week 2 · ML first* · [ESL 12.1–12.3 support vector classifiers and kernels (second pass)](https://hastie.su.domains/ElemStatLearn/)
- [ ] **20.** *Week 2 · ML first* · M03 classical SVM (RBF kernel) on breast cancer: the fair baseline for a quantum kernel
- [ ] **21.** *Week 2 · Quantum* · [IBM Quantum machine learning course, part 2: quantum kernels](https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning)
- [ ] **22.** *Week 2 · Quantum* · [Read: Schuld 2021, Supervised quantum ML models are kernel methods](https://arxiv.org/abs/2101.11020)
- [ ] **23.** *Week 2 · Quantum* · [Read: McClean et al. 2018, Barren plateaus](https://arxiv.org/abs/1803.11173)
- [ ] **24.** *Week 2 · Quantum* · Q04 breast cancer: quantum classifier and a quantum kernel vs my P02c and M03 (accuracy, parameters, shots, cost) + barren plateaus as qubits grow
- [ ] **25.** *Deliverable* · One-page write-up: where quantum helps ML, where it doesn't, where it meets edge AI

**Done when:** My own simulator runs teleportation, my quantum classifier and quantum kernel are measured against my P02c and a classical SVM, a Bell state has run on real hardware, and the one-page write-up is done.

---

## S3: Neural networks and backprop

*11 → 24 Jan 2027 (2 weeks)*

**Needs:** S1 (logistic regression is one neuron)  
**Concepts, in order:** layers, activations · forward pass · backprop by hand · autograd · inference in C on the ESP32 · quantum thread: query algorithms, QFT, phase estimation, Grover

Do these in order:

- [ ] **1.** *Learn* · [Ng DLS Course 1 weeks 3–4: shallow and deep networks](https://www.coursera.org/learn/neural-networks-deep-learning) · ▶ [Ng DLS Course 1 on YouTube (free)](https://www.youtube.com/playlist?list=PLkDaE6sCZn6Ec-XTbcX1uRg2_u4xOEky0), [3Blue1Brown: Neural networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [ ] **2.** *Build* · P01 neuron and layer
- [ ] **3.** *Learn* · [CS229 notes (deep learning chapter) + lectures 10–11: derive backprop for one layer on paper](https://cs229.stanford.edu/main_notes.pdf) · ▶ [CS229 Lecture 10: Introduction to neural networks](https://www.youtube.com/watch?v=MfIjxPh6Pys), [CS229 Lecture 11: Backprop and improving neural networks](https://www.youtube.com/watch?v=zUazLXZZA2U)
- [ ] **4.** *Read* · [Goodfellow ch 6 Deep Feedforward Networks (6.5 back-propagation, read slowly)](https://www.deeplearningbook.org)
- [ ] **5.** *Build* · P03 backprop by hand (≥ 90% on MNIST)
- [ ] **6.** *Build* · P05 my own autograd engine
- [ ] ⏳ **7.** *Learn* · [Karpathy video 1: micrograd (started; resume here)](https://www.youtube.com/watch?v=VMj-3S1tku0)
- [ ] **8.** *Learn* · [Karpathy videos 2–3: makemore (bigram, MLP)](https://www.youtube.com/watch?v=PaCmpygFfXo) · ▶ [Karpathy 2: makemore](https://www.youtube.com/watch?v=PaCmpygFfXo), [Karpathy 3: makemore MLP](https://www.youtube.com/watch?v=TCH_1BHY58I)
- [x] **9.** *Board* · ESP32 step 0: toolchain installed, hello_world flashed (2026-12-19)
- [ ] **10.** *Board* · ESP32 steps 1–4: my own hello, RGB LED, BOOT button, esp_timer
- [ ] **11.** *Board* · P04 my trained network, inference in C, on the ESP32
- [ ] **12.** *Quantum thread* · [IBM course 2, Fundamentals of Quantum Algorithms: query algorithms, QFT, phase estimation, Grover](https://quantum.cloud.ibm.com/learning/en/courses/fundamentals-of-quantum-algorithms) · ▶ [Watrous video lessons (Qiskit)](https://www.youtube.com/playlist?list=PLOFEBzvs-VvqKKMXX4vbi4EB1uaErFMSO)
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
- [ ] **3.** *Read* · [Goodfellow ch 8 Optimization (8.3–8.5 SGD, momentum, init, Adam; 8.7.1 BatchNorm) and ch 7 Regularization (7.1, 7.8, 7.12)](https://www.deeplearningbook.org) · ▶ [Ng DLS Course 2 on YouTube (optional)](https://www.youtube.com/playlist?list=PLkDaE6sCZn6Hn0vK8co82zjQtt3T2Nkqc)
- [ ] **4.** *Read* · [Goodfellow ch 11 Practical Methodology (how to run experiments)](https://www.deeplearningbook.org)
- [ ] **5.** *Build* · P06 controlled experiments: learning rate, width, initialisation, one change at a time
- [ ] **6.** *Learn* · 01b CNN basics: convolution, channels, pooling, receptive field · ▶ [Stanford CS231n (2025)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16)
- [ ] **7.** *Read* · [Goodfellow ch 9 Convolutional Networks](https://www.deeplearningbook.org)
- [ ] **8.** *Build* · P03b convolution from scratch
- [ ] **9.** *Learn* · [Karpathy video 6: WaveNet (deeper nets, how layers stack)](https://www.youtube.com/watch?v=t3YJ5hKiMQ0)
- [ ] **10.** *Learn* · [Karpathy video 7: build GPT (attention and transformers)](https://www.youtube.com/watch?v=kCc8FmEb1nY) · ▶ [3Blue1Brown: transformers and attention (Neural networks ch. 5–6)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [ ] **11.** *Quantum thread* · [IBM course 3, General Formulation of Quantum Information: density matrices, channels, general measurements](https://quantum.cloud.ibm.com/learning/en/courses/general-formulation-of-quantum-information) · ▶ [Watrous video lessons (Qiskit)](https://www.youtube.com/playlist?list=PLOFEBzvs-VvqKKMXX4vbi4EB1uaErFMSO)
- [ ] **12.** *Quantum thread* · Q09 density matrices and noise channels (bit-flip, depolarising) in my simulator; rerun Q03 under noise and shots
- [ ] **13.** *Quantum thread* · [Read: Cerezo et al. 2021, Variational Quantum Algorithms](https://arxiv.org/abs/2012.09265)

**Done when:** My own CNN and a small GPT train well, and I can back each training choice with an experiment; my simulator handles noise and I have measured what noise does to my quantum classifier.

---

## S5: Efficient ML on the device

*15 Feb → 7 Mar 2027 (3 weeks)*

**Needs:** S0 (number representation), S3 (C inference), S4 (CNNs)  
**Concepts, in order:** pruning · quantization (int8) · neural architecture search · TinyML memory and latency · quantum thread: error-correcting codes, stabilisers, surface codes

Do these in order:

- [ ] **1.** *Learn* · [MIT 6.5940 EfficientML: pruning, quantization, NAS, distillation and TinyML lectures](https://efficientml.ai) · ▶ [MIT 6.5940 EfficientML, Fall 2024 lectures](https://www.youtube.com/playlist?list=PL80kAHvQbh-qGtNc54A6KW4i4bkTPjiRF)
- [ ] **2.** *Learn* · efficient-ml-learning chapters 01 pruning and 02 quantization
- [ ] **3.** *Build* · P07 prune my own network + sparse version in C
- [ ] **4.** *Build* · P08 int8 quantization in C
- [ ] **5.** *Board* · ESP32 bring-up and MAC benchmarks (float32 SRAM/PSRAM vs int8)
- [ ] **6.** *Board* · An int8 CNN on the board, latency and memory explained
- [ ] **7.** *Quantum thread* · [IBM course 4, Foundations of Quantum Error Correction: repetition and Shor codes, stabilisers, CSS, toric and surface codes](https://quantum.cloud.ibm.com/learning/en/courses/foundations-of-quantum-error-correction) · ▶ [Watrous video lessons (Qiskit)](https://www.youtube.com/playlist?list=PLOFEBzvs-VvqKKMXX4vbi4EB1uaErFMSO)

**Done when:** A quantized CNN runs on the ESP32 and I can explain every number in its latency and memory; I can explain how the surface code detects errors.

---

## S6: Flagship project: a neural QEC decoder on the ESP32

*8 → 28 Mar 2027 (3 weeks)*

**Needs:** S2 (quantum basics), S4 (transformers, noise), S5 (pruning, int8, the ESP32, QEC theory)  
**Concepts, in order:** quantum errors · repetition code · syndromes and decoding · neural decoders under a latency budget · robustness to bit flips

Do these in order:

- [ ] **1.** *Learn* · [Read: Gottesman, An Introduction to Quantum Error Correction and Fault-Tolerant Quantum Computation](https://arxiv.org/abs/0904.2557)
- [ ] **2.** *Build* · Q05 repetition code in my simulator: errors, syndromes, a lookup-table decoder, logical vs physical error rate
- [ ] **3.** *Learn* · [Read: Bausch et al. 2024, AlphaQubit (Nature)](https://doi.org/10.1038/s41586-024-08148-8)
- [ ] **4.** *Learn* · [Read: A Scalable, Fast and Programmable Neural Decoder ... Using Surface Codes (FPGA, sub-µs)](https://arxiv.org/abs/2305.15767)
- [ ] **5.** *Research* · Write predictions before running anything
- [ ] **6.** *Build* · Q06 small neural decoder for the repetition code: train in PyTorch, match or beat the lookup table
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

- [ ] **1.** *QML frontier* · [Read: Schuld, Sweke, Meyer 2021, data encoding and the expressive power of quantum models](https://arxiv.org/abs/2008.08605)
- [ ] **2.** *QML frontier* · Q10 reproduce the Fourier-spectrum result: repeat the encoding gate and watch the model's frequencies grow
- [ ] **3.** *QML frontier* · [Read: Havlíček et al. 2019, quantum-enhanced feature spaces (quantum kernels on hardware)](https://arxiv.org/abs/1804.11326)
- [ ] **4.** *QML frontier* · [Read: Caro et al. 2022, Generalization in QML from few training data](https://arxiv.org/abs/2111.05292)
- [ ] **5.** *QML frontier* · [Read: Cerezo et al. 2025, Does provable absence of barren plateaus imply classical simulability?](https://arxiv.org/abs/2312.09121)
- [ ] **6.** *QML frontier* · [Read: Cong, Choi, Lukin 2019, Quantum Convolutional Neural Networks (built on QEC ideas)](https://arxiv.org/abs/1810.03787)
- [ ] **7.** *QML frontier* · [Optional: IBM Quantum machine learning exam for the digital badge](https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning)
- [ ] **8.** *Tensor networks* · [Read: Bridgeman & Chubb, Hand-waving and Interpretive Dance: tensor networks](https://arxiv.org/abs/1603.03039)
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
- CS231n end to end: a reference, not a course to finish.
- Chasing new frameworks: this path is for depth, not breadth.
