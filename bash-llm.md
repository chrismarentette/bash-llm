# `bash-llm` — Desktop Textbook Guide to Pure-Bash Neural Networks

> **An interactive, plain-English, zero-dependency neural network laboratory in pure Bash.**
> Designed for modern desktop terminal windows (**recommended minimum: 130 columns × 42 rows**, 24-bit truecolor) so you can slow down training, watch real decimal matrices multiply and update live, trace textbook directional signal graphs, and read plain-English math commentary as each network learns.

---

## 1. Plain-English Overview: What This Is (and Honestly What It Isn't)

Most neural network tutorials hide the actual arithmetic behind Python libraries (`PyTorch`, `NumPy`, CUDA kernels) where training finishes in milliseconds as a black box. **`bash-llm`** flips that completely:

- **Every number is visible:** You see the actual weights (`W1`, `W2`, `W_hh`, `Q/K/V`, `α%`), dot products (`z = Σ w·x + b`), activations, and gradient deltas (`Δw`) change on screen in decimal format.
- **Intentionally paced for human eyes:** By default, each script pauses briefly between rendered frames (`--pace`, `--slow`, or `--step` to advance one epoch per Spacebar press) so you can *watch* matrix math unfold instead of blinking and missing it.
- **Zero external tools:** Only `#!/usr/bin/env bash` (Bash 5.x) integer arithmetic, indexed/associative arrays, and ANSI escape codes. No Python, C, `awk`, `bc`, `jq`, `sort`, `tr`, or `sleep` in loops.

### Honest Expectations & Limitations (Read First!)
To keep this learning exercise completely honest and grounded:

1. **Toy parameter counts on purpose:** These models have **25 to ~562 parameters**. They are built for **transparent mathematical intuition**, not production ML performance.
2. **Fixed-point Q10 integer math (`1.00 = 1024`):** Bash only supports 64-bit signed integers—no floating-point decimals. Every decimal value is stored multiplied by $S = 1024$ (e.g., `+0.50` is `512`, `-1.25` is `-1280`). Every multiply-then-divide introduces a tiny `~0.001` rounding step, which is completely fine for learning and surprisingly accurate!
3. **Rational Elliot activations instead of `exp()`:**
   - Stages 1–3 use **Elliot Sigmoid** $0.5 + \frac{0.5z}{1+|z|}$ and **Elliot Tanh** $\frac{z}{1+|z|}$. They share the exact S-shape and range of standard sigmoid/tanh, but have gentler tails—so confident predictions typically settle around `0.08` and `0.92` instead of `0.00` and `1.00`.
4. **Softmax uses an integer lookup table (`EXP_LUT`):** Stages 4 and 5 compute real temperature-scaled Softmax using a 65-entry linearly interpolated Q10 table of $\exp(-x)$ for $x \in [0, 8]$ (accurate to within **±0.1%**).
5. **Stage 4 (`04_bashlm.sh`) is a microscopic character Transformer, not ChatGPT:** With ~396 parameters, 1 layer, and a 4-character context window trained on ~90 characters, it genuinely runs real $Q, K, V$ Self-Attention and backprop—and learns spelling, word rhythm, and syllable blending (e.g., inventing plausible starship names like `lyrius` or `polora`)—but it has no world knowledge and can enter short repeating loops at low temperature.
6. **Stage 5 (`05_bashbot.sh`) bootstraps with DAgger imitation before RL:** Pure unguided reinforcement learning from random weights takes thousands of episodes to discover sparse rewards in a maze. Stage 5 transparently uses a 65% instinct-mentor curriculum (DAgger) followed by 35% autonomous reward-weighted updates—and lets you wipe the brain (`[u]`) and teach it yourself (`[t]`).

---

## 2. Before You Run: Terminal Setup & Pacing Modes

- **Recommended terminal size:** Maximize or widen your desktop terminal to at least **130 columns × 42 rows** so the directional graphs, numeric matrices, and 5-line narrator log align cleanly without wrapping.
- **Recommended terminals:** Kitty, WezTerm, Ghostty, iTerm2, Windows Terminal, Alacritty, or GNOME Terminal (24-bit truecolor supported).
- **Every script supports the same beginner-friendly CLI flags:**

| Flag | Plain-English Effect |
| :--- | :--- |
| `--manual` / `--help` | Prints the complete plain-language manual for that script and exits. |
| `--slow` | Lecture pace (~`0.16s–0.22s` per frame) so you can watch every weight shift slowly. |
| `--pace SEC` | Custom delay per rendered frame (e.g., `--pace 0.12`). |
| `--step` | **Step-by-step textbook mode:** pauses on every rendered epoch—press `Space` to advance one frame, `c` to resume continuous run, `q` to quit. |
| `--fast` | Zero animation delay (maximum Bash speed). |
| `--demo` | Headless verification mode: trains without entering alternate screen buffer and prints one clean final snapshot. |

Inside any script's interactive TUI, press **`[?]`** at any time to open the built-in **Plain-English Textbook Help Overlay**, and **`[q]`** to quit cleanly (restoring your terminal screen and cursor).

---

## 3. How to Read the Shared 4-Zone Desktop Layout

Every script in Stages 1–5 shares a consistent textbook screen layout:

1. **Top Header Banner:** Plain-English real-world use case, progress (epoch/step), human-readable error metric (`0.00 = perfect`), accuracy/score, and current pacing speed.
2. **Upper Visual + Directional Computation Tree:**
   - Left side: Large domain visual (16×24 boundary heatmap, side-by-side 5×7 LED glyph + receptive field, 12×48 oscilloscope, Transformer attention spotlight + stream, or 14×26 robot arena).
   - Right side: Box-and-arrow textbook diagram (`──▶` forward signal flow, `◀──` backward error/gradient propagation) with live values printed directly inside the nodes.
3. **Live Numeric Matrix Panel:** The actual signed decimal weights, vectors, and dot products updating live. **Green = positive number (`+`)**, **Coral/Red = negative number (`-`)**, **Muted Slate = zero**. You can grab a calculator and check the dot products right off the screen!
4. **Bottom Sparkline + 5-Line Live Math Narrator Log:**
   - A full-history auto-scaled error/progress curve (never scrolls off the left).
   - A rolling 5-line plain-English log narrating *what the math just did* (accuracy jumps, curriculum switches, strongest weight updates, and the live effect of every key you press).

---

## 4. Verified Stage-by-Stage Guide & Interactive Manuals

### Stage 1 · [`01_bashnn.sh`](01_bashnn.sh) — 2→6→1 Non-Linear Classifier (25 params)
- **Realistic analog:** A 2-sensor classifier (e.g., dual-switch parity check, 2D geofence ring, paired-sensor calibration band, or voltage bandpass window) where a single straight line cannot separate Class 0 (cyan) from Class 1 (amber).
- **What you see on screen:**
  - Enlarged **16×24 decision-boundary heatmap** with labeled `x0`/`x1` axes and a movable `┼` probe cursor.
  - **Directional forward/backward tree** (`Input Probe ──▶ Hidden 6×2 ──▶ Output 1×6` + `◀── BACKPROP`).
  - **Live Numeric Matrix Table** showing every hidden neuron `H0..H5`: `w0`, `w1`, `b1`, exact `dot z = w0·x0 + w1·x1 + b1`, activation `H = σ(z)`, output weight `w2`, and live last-step weight delta `Δw2`.
- **Verified CLI options:** `--xor | --circle | --diag | --stripes`, `--pace SEC`, `--slow`, `--fast`, `--step`, `--epochs N`, `--demo`, `--manual`.
- **Verified interactive keys:**
  - `[WASD / Arrows]` Move the `┼` probe cursor and watch `dot z`, `H`, and `ŷ` recalculate live.
  - `[Space]` Log the current probe's exact coordinates and prediction into the narrator log.
  - `[1]`–`[4]` Switch dataset (XOR / Safe-Zone Ring / Correlated Band / 3-Zone Bandpass).
  - `[f]` / `[g]` Faster (`0.02s`) / Slower lecture (`0.16s`) pace.
  - `[r]` Retrain from fresh random weights · `[?]` Manual overlay · `[q]` Quit.
- **Hands-on experiment:** Run `./01_bashnn.sh --circle --step` and press `Space` to watch the 6 straight hidden lines bend into a closed circle. Then move `┼` across the ring edge and verify `w0·x0 + w1·x1 + b1 = dot z` by hand!

---

### Stage 2 · [`02_bashocr.sh`](02_bashocr.sh) — 35→12→10 Optical Digit Reader (562 params)
- **Realistic analog:** A noisy 5×7 LED / postal zip-code scanner. During the first 72% of training epochs, 1–2 random pixels are flipped on every sample so the network learns general stroke shapes instead of memorizing clean templates.
- **What you see on screen:**
  - **Side-by-side 5×7 grids:** Input pixels (Cyan = lit, Magenta = noise corruption) right next to the **Receptive-Field Weight Lens** showing what a single hidden feature detector (`W1[h, 0..34]`) actually looks for (Cyan = positive weight, Red = negative weight, `·` = currently lit input pixels).
  - **Directional OCR Flow Tree** (`35px ──▶ W1(12×35) ──▶ 12 Features ──▶ W2(10×12) ──▶ Winning Digit`).
  - **Full Live 10×10 Numeric `W2` Matrix** (`Digits 0–9 × Features H00..H09 + b2 + Score`) showing which detectors vote FOR (`+`, green) or AGAINST (`-`, red) every digit!
- **Verified CLI options:** `--load FILE`, `--pace SEC`, `--slow`, `--fast`, `--step`, `--epochs N`, `--demo`, `--manual`.
- **Verified interactive keys:**
  - `[0]`–`[9]` Test digit 0–9 · `[r]` Random digit · `[+]`/`[-]` Change pixel noise (`0px..12px`).
  - `[e]` Enter/exit **Live 5×7 Pixel Paint Canvas** (`[WASD/Arrows]` move, `[Space]` toggle pixel, `[c]` clear, `[i]` invert, `[0-9]` load template).
  - `[v]` Pin/cycle Receptive-Field Weight Lens across `H00..H11` (or back to `AUTO-TOP`).
  - `[f]` / `[g]` Faster/Slower pace · `[s]` Save weights to `bashocr.weights` · `[?]` Manual · `[q]` Quit.
- **Hands-on experiment:** Run `./02_bashocr.sh`, press `[v]` to inspect how different hidden neurons specialize on top bars vs. center loops, then press `[e]` → `[c]` to paint half a digit and watch confidence redistribute live across `W2`.

---

### Stage 3 · [`03_bashseq.sh`](03_bashseq.sh) — 1→6→1 Elman RNN + BPTT Forecaster (55 params)
- **Realistic analog:** Live telemetry / cardiac ECG / musical melody forecaster. Because a single 1D reading (e.g., `0.50`) doesn't tell you whether a wave is rising or falling, this network maintains a 6-number internal memory vector $h_t$ fed back into itself via a `6×6` recurrent matrix `W_hh`.
- **What you see on screen:**
  - **Wide 12×48 Dual-Trace Oscilloscope:** Left of magenta `│ NOW` = 16 Teacher-Forced steps; Right of `│ NOW` = **32 completely blind Free-Running Autoregressive Dream steps** (two full cycles where the RNN feeds its own output back as input!).
  - **Directional Recurrent Loop Graph** showing `x_t` + `h_{t-1}` feedback and 16-step BPTT backward gradients.
  - **Live 6×6 Numeric Matrix `W_hh` + `W_xh` + `W_hy` + `h_now`** updating live alongside the **6×48 Recurrent Memory Ribbon** (`h0..h5` color waves over all 48 steps).
- **Verified CLI options:** `--wave sine|heartbeat|arp|double` (or `--sine`, `--heartbeat`, `--arp`, `--double`), `--pace SEC`, `--slow`, `--fast`, `--step`, `--epochs N`, `--demo`, `--manual`.
- **Verified interactive keys:**
  - `[<]` / `[>]` (or Left/Right) Shift starting phase · `[+]` / `[-]` (or Up/Down) Inject an impulse shock right at `│ NOW` · `[0]` Clear shock.
  - `[1]`–`[4]` Switch signal (Sine / Heartbeat ECG / Chiptune Arpeggio piano roll / Double Harmonic).
  - `[f]` / `[g]` Faster/Slower pace · `[r]` Retrain · `[?]` Manual · `[q]` Quit.
- **Hands-on experiment:** Watch the narrator log at Epoch 120 when **Scheduled Sampling** activates—32-step blind MAE plunges from ~`0.29` down to `0.03`! Afterward, tap `[+]` 4 times to shock the wave at `│ NOW` and watch whether the internal `h0..h5` clock pulls the dream back onto the sine attractor.

---

### Stage 4 · [`04_bashlm.sh`](04_bashlm.sh) — Causal Self-Attention Mini-LLM (~396 params)
- **Realistic analog:** A microscopic character-level Transformer (`D=4`, `T=4`, `FFN=8`) for Unix pipe autocomplete, proverb rhythm, neural haiku, or sci-fi starship name generation—or trained on any custom text file via `--file`.
- **What you see on screen:**
  - **Directional Transformer DAG:** `Tokens[0..3] ─▶ E+P ─▶ Q/K/V ─▶ (Q·Kᵀ)/4 ─▶ Softmax α ─▶ CTX=Σα·V ─▶ [X3‖CTX] ─▶ FFN(8→8) ─▶ LM Head ─▶ Temp Softmax(z/τ)`.
  - **4-Token Attention Spotlight** + **Live Generated Text Stream** + **Top-10 Next-Token Softmax Bars** (with raw logits `z` and `◀ PICKED` marker).
  - **Live Self-Attention Tensor Table:** Displays the exact live decimal numbers for `Active Query Q(t=3)`, `Embed X[0..3]`, `Key K[0..3]`, dot-product `Q·K/4`, attention weight `α%`, `Value V[0..3]`, and resulting `CTX = Σ α[t]·V[t]`. Every dot product is hand-verifiable directly off the screen!
- **Verified CLI options:** `--corpus zen|haiku|shell|names`, `--file PATH`, `--load FILE`, `--temp Q10` (default `560` ≈ `0.55`), `--pace SEC`, `--slow`, `--fast`, `--step`, `--epochs N`, `--demo`, `--manual`.
- **Verified interactive keys:**
  - `[Space]` Generate **1 character** at a time (log reports which slot got highest attention!).
  - `[g]` Stream 40 characters live with animated Q/K/V & spotlight updates.
  - `[[]` / `[]]` Cool / Heat **Temperature `τ`** and watch Top-10 probability bars sharpen or flatten immediately.
  - `[p]` Type your own custom seed prompt · `[1]`–`[4]` Switch corpus & retrain · `[,]`/`[.]` Faster/Slower pace · `[s]` Save weights to `bashlm.weights` · `[?]` Manual · `[q]` Quit.
- **Hands-on experiment:** Run `./04_bashlm.sh --corpus names`, press `[Space]` one letter at a time, check `Q · K[t] / 4` by hand against the printed `Q·K/4` column, then tap `]` several times (raise `τ` > `1.00`) to invent novel starship names!

---

### Stage 5 · [`05_bashbot.sh`](05_bashbot.sh) — 8→8→3 Embodied Neural Agent (99 params)
- **Realistic analog:** An autonomous warehouse/foraging robot brain operating in a closed `Perception → Neural Inference → Motor Action → World Feedback` loop inside a 14×26 obstacle arena.
- **What you see on screen:**
  - **Live 14×26 Warehouse Arena** showing bot heading (`▲ ▶ ▼ ◀`), glowing Energy Orbs (`◆`), Hazards (`▲`), Walls, and visible forward/side sensor rays (`·` / `◦`).
  - **Closed-Loop Feedback Graph** + **8 Egocentric Sensor Meters** (`Wall-F/L/R`, `Haz-F/L/R`, `Orb-F`, `Orb-LR`) + **3-Action Softmax Policy (`FWD` / `LEFT` / `RIGHT`)** with raw logits `z`.
  - **Full Live 99-Weight Brain Matrix (`W1: 8×8` + `H[0..7]` + `W2: 3×8`)**: Every single connection in the robot's brain is visible at once so you can literally read off which sensor drives which motor turn!
- **Verified CLI options:** `--steps N` (default `280`), `--pace SEC`, `--slow`, `--fast`, `--step`, `--demo`, `--manual`.
- **Verified interactive keys:**
  - `[Space]` 1 autonomous step · `[g]` Run 40 live animated steps.
  - `[t]` Toggle **Human Teacher Mode** (`[W]` Fwd, `[A]` Left, `[D]` Right — every move runs live supervised backprop on the robot's 99 weights!).
  - `[f]` Drop Energy Orb · `[x]` Drop Hazard · `[r]` Reset arena (keeps learned brain) · `[u]` Wipe brain to random weights · `[,]`/`[.]` Faster/Slower pace · `[?]` Manual · `[q]` Quit.
- **Hands-on experiment:** Press `[u]` to wipe the brain, press `[t]` to drive it around for ~25 moves dodging walls and eating orbs, then press `[t]` again and `[g]` to watch your freshly taught weights navigate autonomously!

---

### Stage 6 · [`06_bashvae.sh`](06_bashvae.sh) — 35→8→2→8→35 2D Latent-Space Autoencoder (645 params)
- **Realistic analog:** Representation learning & generative latent spaces — compressing 35-pixel digits down to just **two numbers `(z0, z1)`** and decoding them back into 5×7 images.
- **What you see on screen:**
  - **14×22 2D Latent Space Map** plotting all 10 learned digit coordinates (`0–9`) plus a movable `┼` cursor.
  - **Directional Autoencoder Tree** (`35px ─▶ ENC(35→8) ─▶ 2D LATENT ─▶ DEC(2→8→35)`), side-by-side Nearest Real Digit vs. **Live Continuous-Shaded Decoded Morph**, and the live **2×8 Numeric Decoder Matrix (`WD1`, `BD1`, `H_dec`)**.
- **Verified CLI options:** `--pace SEC`, `--slow`, `--fast`, `--step`, `--epochs N`, `--demo`, `--manual`.
- **Verified interactive keys:** `[WASD/Arrows]` walk `(z0, z1)` continuously · `[0-9]` jump to digit · `[m]` animated 14-step Auto-Morph Glide · `[f/g]` pace · `[r]` retrain · `[?]` manual · `[q]` quit.

---

### Stage 7 · [`07_bashrag.sh`](07_bashrag.sh) — 64D Pure-Bash Vector Embeddings & Mini-RAG Engine
- **Realistic analog:** Semantic document search & Retrieval-Augmented Generation (RAG). Converts queries and documents via signed character 3-gram + word feature hashing into **64D Q10 unit vectors** (normalized with pure-Bash Newton integer square root `isqrt`), then ranks documents by exact Cosine Similarity `cos(q, d) = Σ q_k · d_k`.
- **What you see on screen:**
  - **Directional RAG Pipeline Tree** (`QUERY ─▶ 64D HASH+L2 ─▶ COSINE q·d ─▶ TOP-1`) + **Grounded Answer Box**.
  - **Ranked Knowledge Base Retrieval Bars** (all 10 docs sorted live by Cosine score) and **Live 64D Cosine Dot-Product Matrix** showing the top-12 active dimensions (`q[k]`, `d[k]`, `q[k]·d[k]`) and the exact full 64D sum.
- **Verified CLI options:** `--kb FILE` (`Title | Fact` per line), `--query TEXT`, `--demo`, `--manual`.
- **Verified interactive keys:** `[/]` type custom query · `[1-5]` preset queries · `[j/k]` inspect any rank's dot product · `[a]` add a custom fact live · `[?]` manual · `[q]` quit.

---

### Stage 8 · [`08_bashchat.sh`](08_bashchat.sh) — Self-Trained Word-Attention Terminal Mini-Chat (~2,322 params)
- **Realistic analog:** A self-trained word-level neural conversational model running and learning entirely inside Bash — combining tokenization, learned prompt self-attention pooling (`α%`), autoregressive word-by-word decoding, temperature Softmax, and live online Supervised Fine-Tuning (`/teach`).
- **What you see on screen:**
  - **Live Terminal Chat Transcript** + **Prompt Word Attention Spotlight** showing which words in your prompt drove the reply.
  - **Directional Chat-LLM Pipeline DAG**, **Live Top-8 Next-Word Softmax Probabilities & Logits**, and **Live 8D `Prompt CTX` & `Hidden H` Numeric Tensors**.
- **Verified CLI options:** `--data FILE` (`question => answer` pairs), `--load FILE`, `--temp Q10`, `--pace SEC`, `--slow`, `--fast`, `--step`, `--epochs N`, `--demo`, `--manual`.
- **Verified interactive chat commands:** Type any message, `/teach Q => A` (live online SFT!), `/temp 0.35`, `/step`, `/save`, `/help`, `/quit`.
- **Honest scope:** Trained on 10 starter dialogue pairs (+ whatever you `/teach` it). It demonstrates the real mechanics of chat LLMs transparently, not general-purpose world knowledge.

---

## 5. Roadmap: From Stage 8 Toward a Deeper Terminal LLM (Stages 9+)

Because Bash 5.x executes ~300,000 Q10 integer ops/sec, pushing further means being strategic about *what runs at training time vs. inference time*:
1. **Stage 9 — RAG-Grounded Terminal Chat (`07 + 08` fusion):** Run 64D cosine search over a local folder of `.md` notes and inject the top retrieved vector directly into Stage 8's decoder context.
2. **Stage 10 — Pure-Bash BPE Subword Tokenizer + 2-Head Causal Attention:** Move beyond single-character (`04`) and whole-word (`08`) vocabularies to ~128 subword merges with two parallel attention heads.
3. **Stage 11 — Pre-Trained Q8/Q10 Checkpoint Inference:** Train a 20k–50k parameter tiny Transformer offline, export its quantized weights as native `declare -p` Bash arrays, and stream coherent multi-sentence generation at ~1–3 tokens/sec in 100% pure Bash.

---

## 6. Pure-Bash Engineering Invariants & Verification

All eight scripts strictly obey and are verified by [`test_all.sh`](test_all.sh) against these rules:

1. **Zero external tools in code:** No `awk`, `bc`, `python3`, `jq`, `sleep`, `sort`, or `tr`.
2. **Zero subshells (`$(...)`) in hot/render loops:** All formatting uses `printf -v`, pacing uses `read -rt "$PACE" <> <(:) || true`, and matrices use flat 1D indexing (`A[r*W + c]`).
3. **Unrolled inner dot products:** Replacing small inner loops (`D=4`, `HID=6`, `D=8`) with single Bash `(( ... ))` expressions gives a 3×–5× speedup.
4. **Interactive launcher & automated test suite:**
   ```bash
   ./bash-llm.sh          # Interactive menu for all 8 stages
   ./test_all.sh          # Syntax, manual, & zero-subshell/zero-external-tool audit
   ./test_all.sh --full   # Full audit + headless --demo run of every stage
   ```

