# 02 · Karpathy, "Neural Networks: Zero to Hero"

**My own code, typed along with the videos.** Nothing here is copied or generated: I pause, type every line
myself, and predict each result before running it. AI code completion is off.

- Playlist: https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ
- Karpathy's reference code (look only after my own version runs): https://github.com/karpathy/nn-zero-to-hero
- Questions go to the [FAQ](../FAQ.md), each with a diagram.

## How I work through each video
1. **Before:** for video 1, attempt [P05](../practice/p05_autograd_engine/exercise.py) (my own autograd engine) first.
2. **During:** type along in this video's folder. Before every `backward()` he runs, **predict the gradients** on paper.
3. **After:** rebuild the key piece from memory without the video, then write 3–5 lines below on what I learned.

## Videos

| # | Video | Folder | Status |
|---|---|---|---|
| 1 | [Building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0): derivatives, the `Value` class, backprop, a tiny MLP | [01-micrograd](01-micrograd/) | started |
| 2 | Building makemore: bigram language model | 02-makemore-bigram | |
| 3 | makemore part 2: MLP | 03-makemore-mlp | |
| 4 | makemore part 3: activations, gradients, BatchNorm | 04-makemore-batchnorm | |
| 5 | makemore part 4: becoming a backprop ninja | 05-backprop-ninja | |
| 6 | makemore part 5: building a WaveNet | 06-wavenet | |
| 7 | Let's build GPT: from scratch, in code, spelled out | 07-gpt | |
| 8 | Let's build the GPT tokenizer | 08-tokenizer | |

## What I learned
### 1 · micrograd
- 
