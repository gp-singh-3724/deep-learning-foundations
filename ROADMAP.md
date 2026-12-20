# Learning roadmap

The path through this repo and its sister repo **[efficient-ml-learning](https://github.com/gp-singh-3724/efficient-ml-learning)**,
from the maths of one neuron to compressed networks on a microcontroller and a first step into quantum ML.

**The principle:** every topic gets four passes: **intuition → derivation on paper → my own code → measured on
hardware**. From Phase 3 on, one small research question is always running.

**Weekly rhythm (about 10 h):** 4 h learning (videos and derivations) · 4 h building (practice and the board) · 2 h research (idea log, one paper, the current project).

---

## Phase 1: Foundations, with the maths done properly (Dec → Jan)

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

## Phase 2: Training depth and efficiency (Feb → Mar)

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

## Phase 3: First research project (Apr → Jun)

- [ ] Pick the question: bit flips in compressed models ([idea I9](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md); the pilot in 00d showed float32 breaking under 1,000 flips while int8 survived)
- [ ] Write the predictions before running anything
- [ ] Several models, sizes and number formats
- [ ] A real-board angle: memory faults on the ESP32
- [ ] Write-up with figures (preprint or workshop paper)
- [ ] One paper a week, read with a fixed template

**Done when:** there is a written report with figures that someone else could check.

---

## Phase 4: The quantum bridge (Jul → Aug)

**Learn**
- [ ] Linear algebra for quantum states (builds on 00a)
- [ ] Nielsen & Chuang chapters 1, 2 and 4 (or the Qiskit textbook)
- [ ] Qiskit or PennyLane: qubits, gates, measurement, small circuits
- [ ] Karpathy video 7: build GPT (transformers)

**Build**
- [ ] Logistic regression as a 2-qubit variational classifier on a simulator, compared with my P02c ([FAQ](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/FAQ.md#q-if-logistic-regression-were-implemented-in-quantum-ml-what-would-change))
- [ ] [Idea I7](https://github.com/gp-singh-3724/efficient-ml-learning/blob/main/IDEAS.md): tensor-train (quantum-inspired) compression of `fc1` vs pruning at the same parameter count

**Done when:** I can explain why "storing weights in qubits" doesn't help, and show one quantum-inspired method that does, measured.

---

## Deliberately skipped
- Andrew Ng DLS Courses 3–5 in full: dip in only where needed.
- CS231n end to end: a reference, not a course to finish.
- Chasing new frameworks: this path is for depth, not breadth.
