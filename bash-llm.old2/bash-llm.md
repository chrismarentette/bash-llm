# `bash-llm` — Progressive Pure-Bash Neural Networks & Visualized Inference

> **An explorative learning progression:** From a 25-parameter XOR perceptron to a causal Self-Attention character Mini-LLM and an embodied closed-loop neural agent — all in **100% pure Bash**, **zero external dependencies**, **64-bit Q10 fixed-point arithmetic**, and **flicker-free 24-bit ANSI truecolor terminal visualizations**.

---

## 1. Philosophy & Hard Design Invariants

Every script in this suite adheres to five strict engineering invariants. Violating them breaks either the zero-dependency purity or the interactive frame rate:

1. **Zero external dependencies:** Pure `#!/usr/bin/env bash` (Bash 5.x). Never invoke `awk`, `bc`, `python3`, `jq`, `tr`, `sort`, or external `sleep` inside loops.
2. **Zero subshells in hot loops (including `render()`):** Never write `$(...)` inside forward, backward, or TUI render loops. Use Bash arithmetic `(( ... ))`, flat indexed arrays (`A[r*W + c]`), global return variables, `printf -v VAR ...` for formatting, and `read -rt 0.03 <> <(:) || true` for zero-fork pacing.
3. **Unrolled inner dot products:** Bash's main bottleneck is loop dispatch overhead, not 64-bit arithmetic. Replacing a 6-iteration `for` loop with a single comma-free expression like `(( z = (W[b]*x0 + W[b+1]*x1 + ... + W[b+5]*x5) / S ))` yields a **3×–5× speedup** in pure Bash.
4. **64-bit Q10 fixed-point math (`S = 1024 = 1.0`):** All weights, activations, gradients, and probabilities live in signed 64-bit integers scaled by $2^{10} = 1024$.
5. **Flicker-free 24-bit ANSI truecolor TUI:** Alternate screen buffer (`\e[?1049h`), hidden cursor (`\e[?25l`), `trap cleanup EXIT INT TERM`, single buffered `printf '%b' "$buf"` per frame, and a `--demo` flag for reproducible headless snapshots.

---

## 2. Pure-Bash Q10 Math Primitives

How do you run deep learning — sigmoid, tanh, softmax, cross-entropy, self-attention, and BPTT — when your only math engine is integer `+ - * /`?

### 2.1 Integer Elliot Activations (No `exp()` Required)

| Activation | Formula (Q10, $S=1024$) | Range | Derivative in Q10 | Used In |
| :--- | :--- | :--- | :--- | :--- |
| **Elliot Sigmoid** | `512 + (z * 512) / (S + \|z\|)` | `(0, 1024)` | `(y * (S - y)) / S + 16` | Stages 1, 2, 3 (output) |
| **Elliot Tanh** | `(z * S) / (S + \|z\|)` | `(-1024, +1024)` | `((S - \|h\|)^2) / S + 28` | Stages 3, 4, 5 (hidden) |

Adding a small floor (`+12..28` in Q10, ~0.02) to the derivative acts as a leaky gradient floor that prevents integer quantization from stalling saturated neurons at zero gradient.

### 2.2 Pure-Bash Q10 `exp()` & Temperature Softmax via Interpolated LUT

In Softmax:

$$p_i = \frac{\exp\big((z_i - z_{\max}) / \tau\big)}{\sum_j \exp\big((z_j - z_{\max}) / \tau\big)}$$

Because we subtract $z_{\max}$ first, every exponent argument satisfies $u_i \le 0$. We only ever need $\exp(-x)$ for $x \in [0, 8]$ (beyond $x=8$, $e^{-8} \approx 0.00033$, which rounds to `0` in Q10).

A **65-entry integer lookup table** `EXP_LUT[0..64]` stores $\text{round}(1024 \cdot e^{-k/8})$. Any Q10 negative argument `u` is evaluated in 4 integer operations with linear interpolation (`idx = (-u) >> 7`, `rem = (-u) & 127`):

```bash
exp_neg_q10() {
    local neg=$(( -$1 ))
    (( neg <= 0 )) && { EXP_VAL=1024; return; }
    (( neg >= 8192 )) && { EXP_VAL=0; return; }
    local idx=$(( neg >> 7 )) rem=$(( neg & 127 ))
    local e0=${EXP_LUT[idx]} e1=${EXP_LUT[idx + 1]}
    EXP_VAL=$(( e0 - ((e0 - e1) * rem) / 128 ))
}
```

Accuracy is within **±1 out of 1024 (< 0.1%)** with zero floating point and zero external tools. Temperature $\tau$ (`TEMP_Q10`) scales logits prior to the LUT: lower $\tau$ (`200–400`) sharpens the distribution toward greedy argmax; higher $\tau$ (`1200–2000`) flattens it toward uniform creative exploration.

### 2.3 Cross-Entropy Loss & Exact Softmax Gradient

For language modeling and policy networks, Softmax + Cross-Entropy has the cleanest gradient in deep learning:

$$\frac{\partial \log p_y}{\partial z_v} = \mathbf{1}[v = y] - p_v$$

In Q10: `dz=$(( (v == target ? S : 0) - PROB[v] ))`. For live NLL loss sparklines, a 33-entry `NLL_LUT[0..32]` maps $p_y \in [0, 1]$ to $-\ln(p_y)$ in Q10 nats.

### 2.4 Native Bash Weight Serialization

Bash has built-in serialization for indexed and associative arrays:

```bash
# Save trained parameters
declare -p W1 B1 W2 B2 > model.weights

# Reload instantly without retraining
source model.weights
```

---

## 3. Progressive Learning Ladder (Stages 1 → 5)

Each stage introduces a fundamental leap in neural architecture, inference paradigm, console visualization, and creative human-in-the-loop interaction:

| Stage | Script | Architecture & Params | New ML Concept | Console Visualization | Creative Interactive I/O |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | [`01_bashnn.sh`](01_bashnn.sh) | `2→6→1` MLP (25 params) | Non-linear decision boundaries, hidden-unit superposition | 12×16 24-bit Cyan/Slate/Amber boundary heatmap + hidden bars + full-history loss sparkline | **2D Probe Crosshair (`WASD`)** to inspect live hidden activations anywhere on the plane; switch 4 geometries (`1-4`: XOR, Circle, Diagonal, Stripes) |
| **2** | [`02_bashocr.sh`](02_bashocr.sh) | `35→12→10` MLP (562 params) | Spatial feature detection, noise-augmentation regularization | 5×7 pixel grid (cyan/slate/magenta noise) + 12 hidden bars + 10 class bars | **Live Pixel Paint Canvas (`[e]`)** with instant per-stroke inference + **Receptive-Field Weight Lens (`[v]`)** showing each hidden neuron's learned spatial filter |
| **3** | [`03_bashseq.sh`](03_bashseq.sh) | `1→6→1` Elman RNN (55 params) | Temporal memory ($h_t$), BPTT, scheduled sampling, closed-loop autoregressive rollout | Dual-trace oscilloscope (Teacher-Forced vs. 24-step Free-Running Dream past `│ NOW`) + 6×40 **Recurrent Memory Ribbon** + Piano Roll notes | **Impulse Shock Injector (`+/-`)** & phase shifter (`</>`) to perturb the autonomous dream and watch the attractor recover; switch 4 waves (`sine`, `heartbeat`, `arp`, `double`) |
| **4** | [`04_bashlm.sh`](04_bashlm.sh) | Causal Self-Attention Mini-LLM (`D=4, T=4, FFN=12`) | Embeddings + Positional Encoding + $Q/K/V$ Self-Attention + FFN + Temperature Sampling | **Attention Spotlight (`α₀..α₃`)** heat strip + live Top-8 Softmax bars + streaming typewriter output | **Step-by-step (`Space`)** or burst (`g`) generation, live **Temperature dial (`[` / `]`)**, custom **Seed Prompts (`p`)**, 4 corpora or any custom `--file`, save/load weights |
| **5** | [`05_bashbot.sh`](05_bashbot.sh) | `8→8→3` Embodied Policy Brain (99 params) | Closed-loop perception → inference → action, DAgger imitation + reward shaping | 12×22 live truecolor arena with bot heading & sensor ray + 8 sensor meters + 3-action softmax policy + foraging curve | **Human Teacher Mode (`[t]`)** where every `WASD` move runs online backprop so the bot learns your driving style; drop orbs (`f`), hazards (`x`), or wipe brain (`u`) |

---

## 4. Explorative Learning Exercises & Experiments

Try these hands-on experiments in a truecolor terminal (Kitty, WezTerm, Ghostty, iTerm2, Windows Terminal, GNOME Terminal):

### Experiment 1 — Watching Hidden Hyperplanes Carve Geometry (`01_bashnn.sh`)
```bash
./01_bashnn.sh --circle
```
1. After convergence, move the `┼` probe cursor with `WASD` from the center `(0, 0)` outward past the boundary ring.
2. Watch which hidden neurons (`H0..H5`) switch from off to on as you cross each side of the circle: each hidden neuron is a single linear half-plane, and the output neuron combines them with signed `w2` weights to form a closed polygon!
3. Press `4` for **3-Stripe Parity** and `1` for **XOR** to compare how the same 6 neurons reconfigure their hyperplanes.

### Experiment 2 — Breaking & Painting OCR Perceptions (`02_bashocr.sh`)
```bash
./02_bashocr.sh
```
1. Press `+` repeatedly to dial pixel corruption from `2px` up to `6px` and watch where confidence transfers between visually similar digits (e.g., `3 ↔ 8`, `5 ↔ 6`, `0 ↔ 8`).
2. Press `v` repeatedly to activate the **Receptive-Field Weight Lens**: cyan tiles are excitatory (`+wt`) pixels a hidden neuron looks for, red tiles are inhibitory (`-wt`). You are looking directly inside the learned weights `W1`.
3. Press `e` to enter **Paint Mode**, press `c` to clear the 5×7 canvas, and draw half a digit or an alien glyph (`Space` toggles pixels) — watch how the network extrapolates out-of-distribution inputs!
4. Press `s` to dump `bashocr.weights`, quit, and reload instantaneously with `./02_bashocr.sh --load bashocr.weights`.

### Experiment 3 — Perturbing a Neural Oscillator (`03_bashseq.sh`)
```bash
./03_bashseq.sh --wave sine
```
1. Notice how on the left of `│ NOW`, the RNN receives true inputs, while on the right (24 steps), it runs completely blind on its own predictions.
2. Look at the **Recurrent Memory Ribbon (`h0..h5`)** underneath: even though the input is only a 1D scalar, the 6 hidden neurons form out-of-phase cyan/amber waves (a learned internal clock encoding both amplitude and velocity!).
3. Press `+` several times to inject a sudden positive shock right at `│ NOW`. Does the autonomous dream return to the sine attractor, shift phase, or diverge?
4. Press `3` (`--wave arp`) to switch to the **Chiptune Arpeggio** piano roll (`C4..C5`).

### Experiment 4 — Steering Attention & Temperature in a Pure-Bash Mini-LLM (`04_bashlm.sh`)
```bash
./04_bashlm.sh --corpus zen
```
1. Press `Space` token-by-token and watch the **Self-Attention Spotlight (`α₀..α₃`)**: see how the query at `t=3` shifts its attention across earlier characters in the 4-char window depending on whether it's finishing a word or starting after a space `␣`.
2. Hit `[` three times (cool $\tau \approx 0.15$) and watch the Top-8 probability bars collapse onto a single deterministic `99%` bar. Now hit `]` ten times (hot $\tau \approx 1.2+$) and watch probability mass spread across creative alternatives.
3. Press `p` to type an unusual seed prompt, or train the Transformer on your own text snippet:
   ```bash
   ./04_bashlm.sh --file /path/to/short_poem.txt --epochs 40
   ```

### Experiment 5 — Teaching an Embodied Brain Live (`05_bashbot.sh`)
```bash
./05_bashbot.sh
```
1. Press `g` to watch the trained neural brain forage autonomously across the 12×22 arena, navigating around pillars and hazards while steering toward glowing orbs (`◆`).
2. Press `u` to **wipe the brain** back to random weights, then press `g` to see how a naive random policy spins or bonks walls.
3. Now press `t` (**Human Teacher Mode**) and drive the bot around for ~20–30 moves using `W` (Forward), `A` (Left), `D` (Right). Every keystroke runs live supervised backpropagation on the bot's sensors!
4. Press `t` again to hand control back to `AUTO` and press `g` — your live demonstrations have shaped its autonomous behavior!

---

## 5. Ideas for Future Progressive Stages (Stages 6+)

When you want to push pure-Bash ML even further:
- **Stage 6 (`06_bashca.sh`) — Neural Cellular Automata:** Every cell on a 2D ANSI grid runs an identical tiny Q10 MLP over its 3×3 neighborhood, growing self-healing truecolor patterns when the user punches holes in them.
- **Stage 7 (`07_bashvae.sh`) — Latent-Space Autoencoder / Morphing Studio:** Compress 5×7 glyphs into a 2D bottleneck `(z0, z1)` so moving a crosshair across 2D latent space morphs continuously from `0` → `8` → `3` → `5` live in the terminal!
- **Stage 8 (`08_bashrag.sh`) — Pure-Bash Vector Embeddings & Cosine-Similarity Mini-RAG:** Embed short documents into Q10 vectors, visualize cosine similarity bars live as you type a query character-by-character, and feed the retrieved snippet as context into `04_bashlm.sh`!

---

## 6. Headless Verification Quick-Run

Every script supports `--demo` to run end-to-end training + inference without entering the alternate screen buffer:

```bash
./01_bashnn.sh  --xor    --demo
./02_bashocr.sh          --demo
./03_bashseq.sh --sine   --demo
./04_bashlm.sh  --corpus zen --demo
./05_bashbot.sh          --demo
```
