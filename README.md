<div align="center">

# 🧠 `bash-llm`

**Pure-Bash, zero-dependency neural networks & interactive truecolor TUI textbook — from a 25-parameter XOR classifier to Causal Self-Attention and a self-trained Terminal Mini-Chat.**

![Pure Bash](https://img.shields.io/badge/Bash-5.x_Pure-4EAA25?logo=gnubash&logoColor=white)
![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-00D4FF)
![Fixed Point](https://img.shields.io/badge/Math-64--bit_Q10_Fixed--Point-FF9E2C)
![Truecolor TUI](https://img.shields.io/badge/TUI-24--bit_ANSI_Truecolor-50FA7B)
![Stages](https://img.shields.io/badge/Curriculum-8_Progressive_Stages-C8A0FF)

<br>

![bash-llm live terminal showcase](assets/demo.gif)

*Captured directly from real 24-bit ANSI output of all 8 pure-Bash scripts — no Python, C, `awk`, `bc`, or external libraries.*

</div>

---

## Why Run Neural Networks in Pure Bash?

Modern ML frameworks (`PyTorch`, `JAX`, `llama.cpp`) are extraordinary, but they hide the arithmetic inside fast black-box kernels where a training run finishes before you can see a single number move.

**`bash-llm`** takes the opposite approach for explorative learning:
- **Zero external dependencies:** Every forward pass, backpropagation gradient, lookup-table Softmax, L2 vector norm, and 24-bit ANSI frame is computed using only `#!/usr/bin/env bash` integer arithmetic and indexed arrays.
- **Slow enough to watch the matrices think:** Built for modern desktop terminals (**recommended: 130+ columns × 42+ rows**), each script displays **live decimal weight matrices, dot products, directional computation trees, and a 5-line plain-English math narrator log**—with `--slow` lecture pace and `--step` epoch-by-epoch stepping so you can verify dot products by hand right off the screen.
- **Hands-on interactive I/O:** Probe 2D decision boundaries, paint 5×7 digits pixel-by-pixel, shock a live RNN oscillator, dial Transformer temperature `τ`, teach a warehouse robot with `WASD`, morph digits across 2D latent space, search vectors with cosine similarity, and chat with (and live-`/teach`) a self-trained terminal chat model.

---

## Quick Start

```bash
git clone https://github.com/chrismarentette/bash-llm.git
cd bash-llm

# Launch the interactive menu for all 8 stages:
./bash-llm.sh
```

Or launch any stage directly (use `--slow` for lecture pace, `--step` to advance one epoch per Spacebar press, or `--manual` for a plain-English guide):

```bash
./01_bashnn.sh --circle --step        # Watch 6 hidden hyperplanes bend into a circle
./02_bashocr.sh --slow                # Watch the 10×10 W2 matrix learn noisy digits, then press [e] to paint
./03_bashseq.sh --wave sine --slow    # Watch an Elman RNN dream 32 steps blind past │ NOW
./04_bashlm.sh --corpus names --slow  # Inspect live Q, K, Q·K/4, α%, V, and CTX attention tensors
./05_bashbot.sh --slow                # Watch 99 robot brain weights learn, then press [t] to teach with WASD
./06_bashvae.sh --slow                # Walk 2D latent space and watch digits morph continuously
./07_bashrag.sh                       # Query a 64D pure-Bash vector store & inspect Cosine dot products
./08_bashchat.sh                      # Chat with a self-trained pure-Bash model & live fine-tune via /teach
```

> **Tip:** Maximize your terminal window (**130×42+** recommended) in any 24-bit truecolor terminal (Kitty, WezTerm, Ghostty, iTerm2, Windows Terminal, Alacritty, GNOME Terminal). Press **`[?]`** inside any script for its built-in plain-English manual, and **`[q]`** to exit cleanly.

---

## The 8-Stage Learning Ladder

Each stage builds directly on the previous one, introducing one core deep-learning mechanism on the path from a tiny perceptron to a terminal conversational model:

| Stage | Script | Architecture | Params | Core Concept Introduced | Interactive Console Experience |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | [`01_bashnn.sh`](01_bashnn.sh) | `2→6→1` MLP | 25 | Non-linear decision boundaries & SGD backprop | 16×24 heatmap, live `W1`/`z`/`H`/`W2`/`Δw2` table, movable `┼` 2D probe, 4 datasets |
| **2** | [`02_bashocr.sh`](02_bashocr.sh) | `35→12→10` MLP | 562 | Spatial feature detectors & noise regularization | Side-by-side 5×7 input + receptive-field lens, full 10×10 `W2` matrix, live **Pixel Paint Canvas (`[e]`)** |
| **3** | [`03_bashseq.sh`](03_bashseq.sh) | `1→6→1` Elman RNN | 55 | Temporal hidden state $h_t$, BPTT, Scheduled Sampling | 12×48 oscilloscope (`16` forced `│` `32` blind dream), 6×6 `W_hh` matrix, **Impulse Shock (`+/-`)** |
| **4** | [`04_bashlm.sh`](04_bashlm.sh) | Char Self-Attention LM | ~396 | $Q/K/V$ Self-Attention, `EXP_LUT` Softmax, Temp $\tau$ | Directional Transformer DAG, live **`X`/`Q`/`K`/`Q·K/4`/`α%`/`V`/`CTX`** table, Top-10 Softmax |
| **5** | [`05_bashbot.sh`](05_bashbot.sh) | `8→8→3` Policy Brain | 99 | Closed-loop perception → action, DAgger + RL | 14×26 arena with sensor rays, full 99-weight brain matrix, **Human Teacher Mode (`[t]` WASD)** |
| **6** | [`06_bashvae.sh`](06_bashvae.sh) | `35→8→2→8→35` AE | 645 | Representation learning & continuous latent spaces | 14×22 2D latent map, live `2×8` decoder matrix, **walk & Auto-Morph (`[m]`)** glyphs live |
| **7** | [`07_bashrag.sh`](07_bashrag.sh) | 64D Vector Mini-RAG | — | Feature hashing, integer `isqrt` L2 norm, Cosine top-K | Live ranked retrieval bars, top-12 active-dim dot-product table, add custom facts live (`[a]`) |
| **8** | [`08_bashchat.sh`](08_bashchat.sh) | Word-Attention Chat | ~2,300 | Tokenization, prompt attention, autoregressive chat, SFT | Streaming terminal chat, Prompt Attention Spotlight, Next-Word Softmax, **live `/teach Q => A`** |

---

## Roadmap: Path to a Self-Trained Terminal LLM

```mermaid
flowchart LR
    S1["1 · MLP<br/>(2→6→1)<br/>Matrix & SGD"] --> S2["2 · OCR<br/>(35→12→10)<br/>Spatial Features"]
    S2 --> S3["3 · Elman RNN<br/>(1→6→1)<br/>Memory & Rollout"]
    S3 --> S4["4 · Char Mini-LLM<br/>(Q/K/V Attn)<br/>EXP_LUT Softmax"]
    S4 --> S6["6 · Latent AE<br/>(2D Bottleneck)<br/>Embeddings"]
    S2 --> S5["5 · Embodied Bot<br/>(8→8→3)<br/>Closed-Loop RL"]
    S6 --> S7["7 · Mini-RAG<br/>(64D Cosine)<br/>Vector Retrieval"]
    S4 --> S8["8 · Terminal Chat<br/>(Word Attn + SFT)<br/>Live /teach"]
    S7 -.-> S8
    S8 -.-> S9["Aspirational Horizon (Stage 9+)<br/>BPE Subwords · Multi-Head Attn<br/>RAG-Grounded Chat · Offline Checkpoints"]
```

### How Far Can Pure-Bash LLMs Go? (Honest Engineering Roadmap)
With Bash 5.2 executing roughly **300,000 fixed-point integer ops/sec** on a modern CPU:
- **Achieved here (Stages 1–8):** Real MLPs, OCR, BPTT RNNs, single-head causal self-attention character Transformers, 2D autoencoders, 64D vector RAG, and a ~2,300-parameter self-trained word-level conversational model with live `/teach` supervised fine-tuning.
- **Feasible next horizons in pure Bash (Stages 9+):**
  1. **RAG-Grounded Chat (`07 + 08` fusion):** Retrieve top-K facts from any local markdown folder via 64D cosine search and condition the Stage 8 neural chat decoder on the retrieved snippet.
  2. **2-Head Causal Attention & BPE Subword Tokenizer:** Replace single-head char attention in Stage 4 with a tiny pure-Bash Byte-Pair Encoding table (`V ≈ 128` subwords) + 2 attention heads so the model learns whole roots and phrases with longer effective context.
  3. **Pre-trained Quantized Weight Inference:** While *training* millions of weights in pure Bash is impractical (hours/days), **pure-Bash *inference*** on a small exported Q8/Q10 checkpoint (e.g., 20k–50k parameters trained offline and saved as `declare -p` Bash arrays) can stream ~1–3 tokens/sec right inside Bash!
- **What stays out of reach for pure Bash:** Frontier-scale world knowledge, multi-thousand-token context windows, and multi-million-parameter real-time training require compiled SIMD/GPU kernels (`C`/`CUDA`).

---

## Honest Notes & Technical Invariants

To keep expectations transparent:
- **Educational toy scale by design:** Models range from **25 to ~2,300 parameters**. Stage 4 learns local spelling & syllable blending on short corpora; Stage 8 learns its starter dialogue corpus plus anything you teach it via `/teach Q => A` — neither is a general-purpose ChatGPT replacement.
- **64-bit Q10 fixed-point arithmetic (`1.00 = 1024`):** Bash has no floating-point numbers, so every weight and activation is an integer scaled by $1024$ (~`0.001` quantization step).
- **Fast rational activations & LUT Softmax:** Stages 1–6 use Elliot sigmoid/tanh; Stages 4, 5, and 8 compute real temperature-scaled Softmax via a 65-entry linearly interpolated Q10 `EXP_LUT` accurate to **< 0.1%**.
- **Strict zero-subshell verification:** Every script is verified by [`test_all.sh`](test_all.sh) to contain **zero `$(...)` subshells** and **zero external math/loop tools** (`awk`, `bc`, `python`, `jq`, `sleep`) in executable code.

---

## Manuals, Testing & Repo Layout

- **[`bash-llm.md`](bash-llm.md)** — Complete Desktop Textbook Handbook covering all Q10 math primitives, verified flags/keybindings, and hands-on experiments for Stages 1–8.
- **`./<script> --manual`** — Prints any stage's standalone plain-English manual directly to the terminal.
- **`./test_all.sh`** — Runs syntax checks, zero-subshell/zero-external-tool invariant audits, and `--manual` checks across all 8 scripts (pass `--full` to also run headless `--demo` training across every stage).
- **`bash-llm.old1/` & `bash-llm.old2/`** — Preserved historical snapshots showing the project's evolution from the original 2 scripts to the v1 suite and today's Desktop Textbook Edition.
