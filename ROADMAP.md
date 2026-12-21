# Learning roadmap

The path through this repo and its sister repo **[efficient-ml-learning](https://github.com/gp-singh-3724/efficient-ml-learning)**,
from the maths of one neuron to compressed networks on a microcontroller, with a 3-week quantum ML block early on.

**The principle:** every topic gets four passes: **intuition → derivation on paper → my own code → measured on
hardware**. From Phase 3 on, one small research question is always running.

**Weekly rhythm (about 10 h):** 4 h learning (videos and derivations) · 4 h building (practice and the board) · 2 h research (idea log, one paper, the current project).

---

## Phase 1: Foundations, with the maths done properly (Dec → mid-Feb; paused 24 Dec – 13 Jan for the QML block)

**Learn**
- [ ] Andrew Ng, DLS Course 1, Week 2: logistic regression as a neural network
- [ ] Andrew Ng, DLS Course 1, Week 3: shallow network (one hidden layer)
- [ ] Andrew Ng, DLS Course 1, Week 4: deep network
- [ ] Andrew Ng, CS229 lectures 11–12 and notes: derive backprop for one layer **on paper**
- [ ] Karpathy video 1: micrograd
- [ ] Karpathy video 2: makemore (bigram)
- [ ] Karpathy video 3: makemore (MLP)

**Build (I write the code)**
- [ ] P00a–P00d: maths recaps
- [ ] P01 neuron and layer · P02 cost and gradient descent
- [ ] **P02c logistic regression** (toy 2-D, breast cancer, MNIST 3 vs 5)
- [ ] P03 backprop (≥ 90% on MNIST)
- [ ] P05 my own autograd engine
- [ ] P04 my network in C
- [ ] ESP32 step 1: my own hello · step 2: blink the RGB LED · step 3: BOOT button · step 4: `esp_timer`

**Done when:** I can derive ∂L/∂W for one layer on paper, check it numerically, and run my own C network on the board.

---

## Quantum ML block + ML revision: 3 weeks (24 Dec → 13 Jan)

Starts once P02c is done, because the quantum classifier is compared with my own logistic regression. Classical ML
is revised alongside (about 4 h a week), each week picking the ML topic that the quantum week needs.
Same method: intuition → derivation → my own code → measured.

**Week 1: quantum computing as linear algebra**
- [ ] [IBM Quantum Learning, *Basics of Quantum Information*](https://quantum.cloud.ibm.com/learning/en/courses/basics-of-quantum-information) (Watrous): single systems, multiple systems, measurement
- [ ] Free companion textbook: [Watrous, *Understanding Quantum Information and Computation*](https://arxiv.org/abs/2507.11536), Unit I
- [ ] [PennyLane Codebook](https://pennylane.ai/codebook): introduction modules
- [ ] [Nielsen & Chuang](https://www.cambridge.org/9781107002173) 1.1–1.3 and 2.1–2.2 (reference; paid book)
- [ ] Q01 my own state-vector simulator in NumPy (Bell state: only 00 or 11, 50/50)
- [ ] *ML revision:* [Ng, Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction), Course 1 weeks 1–2: linear regression, cost, gradient descent, feature scaling
- [ ] *ML revision:* [StatQuest, PCA step-by-step](https://www.youtube.com/watch?v=FgakZw6K1QQ)
- [ ] M01 PCA via SVD in NumPy: squeeze breast cancer's 30 features into 2–4 (one per qubit, used in Q04)

**Week 2: variational circuits**
- [ ] PennyLane demo: [Variational classifier](https://pennylane.ai/demos/tutorial_variational_classifier)
- [ ] PennyLane demo: [Quantum gradients with backpropagation](https://pennylane.ai/demos/tutorial_backprop) (parameter shift)
- [ ] [Schuld & Petruccione, *Machine Learning with Quantum Computers*](https://doi.org/10.1007/978-3-030-83098-4): encoding and variational circuits (paid book)
- [ ] Q02 parameter-shift rule, derived and checked against finite differences
- [ ] Q03 quantum classifier on the P02c toy data: my simulator first, then PennyLane, same numbers
- [ ] *ML revision:* Ng MLS Course 1 week 3 (overfitting, regularisation) and Course 2 week 3 (bias/variance, train/validation/test)
- [ ] M02 add L2 regularisation and a validation split to my P02c; draw learning curves

**Week 3: the research view**
- [ ] [Cerezo et al. 2021, *Variational Quantum Algorithms*](https://arxiv.org/abs/2012.09265) (review)
- [ ] [Schuld 2021, *Supervised quantum ML models are kernel methods*](https://arxiv.org/abs/2101.11020)
- [ ] [McClean et al. 2018, *Barren plateaus*](https://arxiv.org/abs/1803.11173)
- [ ] [Novikov et al. 2015, *Tensorizing Neural Networks*](https://arxiv.org/abs/1509.06569) (the bridge to edge AI, idea I7)
- [ ] PennyLane demo: [Kernel-based training of quantum models with scikit-learn](https://pennylane.ai/demos/tutorial_kernel_based_training)
- [ ] *ML revision:* [CS229 (Autumn 2018)](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU), the SVM and kernels lectures, with their notes
- [ ] *ML revision:* [scikit-learn user guide: Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
- [ ] M03 classical SVM (RBF kernel) on breast cancer: the fair baseline for a quantum kernel
- [ ] Q04 breast cancer: quantum classifier vs my P02c and M03 (accuracy, parameters, shots, cost), and barren plateaus as qubits grow
- [ ] One-page write-up: where quantum helps ML, where it doesn't, and where it meets edge AI

**Done when:** my own simulator and classifier are measured against my P02c and a classical SVM, and the write-up is done.

---

## Phase 2: Training depth and efficiency (mid-Feb → mid-Apr)

**Learn**
- [ ] Karpathy video 4: activations, gradients, BatchNorm
- [ ] Karpathy video 5: backprop ninja (the deepest maths in the course; don't skip it)
- [ ] Andrew Ng, DLS Course 2 (selected): initialisation, optimisers, BatchNorm, regularisation
- [ ] MIT 6.5940 EfficientML (Song Han): pruning, quantization, NAS, TinyML lectures

**Build**
- [ ] P03b convolution from scratch
- [ ] P06 controlled experiments (one change at a time)
- [ ] P07 prune my own network and run the sparse version in C
- [ ] P08 int8 quantization in C
- [ ] ESP32 step 5: bring-up and MAC benchmarks (float32 SRAM / PSRAM, int8)
- [ ] ESP32 step 6: my P04 network on the board
- [ ] An int8 CNN on the board, with latency and memory explained number by number

**Done when:** a quantized CNN runs on the ESP32, and I can explain every number in its latency and memory.

---

## Phase 3: First research project (mid-Apr → Jun)

- [ ] Pick the question: bit flips in compressed models ([idea I9](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md); the pilot in 00d showed float32 breaking under 1,000 flips while int8 survived)
- [ ] Write the predictions before running anything
- [ ] Several models, sizes and number formats
- [ ] A real-board angle: memory faults on the ESP32
- [ ] Write-up with figures (preprint or workshop paper)
- [ ] One paper a week, read with a fixed template

**Done when:** there is a written report with figures that someone else could check.

---

## Phase 4: The quantum bridge, deeper (Jul → Aug)

**Learn**
- [ ] Nielsen & Chuang chapter 4 and beyond (the basics were done in the QML block)
- [ ] Karpathy video 7: build GPT (transformers)

**Build**
- [ ] Run a small circuit on real quantum hardware (IBM Quantum) and compare with my simulator
- [ ] [Idea I7](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md): tensor-train (quantum-inspired) compression of `fc1` vs pruning at the same parameter count

**Done when:** I can explain why "storing weights in qubits" doesn't help, and show one quantum-inspired method that does, measured.

---

## Deliberately skipped
- Andrew Ng DLS Courses 3–5 in full: dip in only where needed.
- CS231n end to end: a reference, not a course to finish.
- Chasing new frameworks: this path is for depth, not breadth.
