#!/usr/bin/env bash
# bash-llm.sh — Interactive Menu Launcher for All 8 Pure-Bash Neural Network Stages
# Zero external dependencies. Ideal terminal size: 130+ cols × 42+ rows (24-bit truecolor).

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STAGES=(
    "01_bashnn.sh|Stage 1 · 2→6→1 Classifier MLP|Non-linear boundaries, live W1/W2 matrix, 2D probe"
    "02_bashocr.sh|Stage 2 · 35→12→10 Neural OCR|Noisy 5×7 digits, live Paint Canvas, 10×10 W2 lens"
    "03_bashseq.sh|Stage 3 · 1→6→1 Elman RNN + BPTT|Temporal memory, 32-step blind dream, 6×6 W_hh"
    "04_bashlm.sh|Stage 4 · Causal Self-Attention Mini-LLM|Char Transformer, live Q/K/V/α tensors, Temp τ"
    "05_bashbot.sh|Stage 5 · 8→8→3 Embodied Neural Agent|14×26 arena, 99-weight brain, live Human Teaching"
    "06_bashvae.sh|Stage 6 · 2D Latent Autoencoder (VAE)|35→8→2→8→35 compression & live 2D glyph morphing"
    "07_bashrag.sh|Stage 7 · 64D Vector Embeddings & Mini-RAG|Feature hashing, integer isqrt L2 norm, Cosine top-K"
    "08_bashchat.sh|Stage 8 · Self-Trained Terminal Mini-Chat|Word-level prompt attention chat + live /teach SFT"
)

PACE_MODE="normal"
PACE_FLAG=""

draw_menu() {
    printf '\e[H\e[2J'
    printf '\e[1;38;2;0;212;255m ╔══════════════════════════════════════════════════════════════════════════════════════════════╗\e[0m\n'
    printf '\e[1;38;2;0;212;255m ║  BASH-LLM · Pure-Bash Visualized Neural Networks & Terminal Mini-Chat (Stages 1 → 8)        ║\e[0m\n'
    printf '\e[1;38;2;0;212;255m ╚══════════════════════════════════════════════════════════════════════════════════════════════╝\e[0m\n'
    printf '\e[38;2;140;150;170m  Zero external deps · 64-bit Q10 fixed-point math · Ideal terminal: 130+ cols × 42+ rows\e[0m\n\n'
    printf '  \e[1;37mCurrent Pacing Mode:\e[0m \e[1;38;2;255;158;44m%s\e[0m  \e[38;2;120;130;150m(press [p] to cycle: normal → slow lecture → step-by-step → fast)\e[0m\n\n' "$PACE_MODE"

    local i entry file title desc
    for ((i = 0; i < ${#STAGES[@]}; i++)); do
        entry="${STAGES[i]}"
        file="${entry%%|*}"
        local rest="${entry#*|}"
        title="${rest%%|*}"
        desc="${rest#*|}"
        printf '   \e[1;38;2;80;250;123m[%d]\e[0m \e[1;37m%-42s\e[0m \e[38;2;150;160;180m%s\e[0m\n' "$((i+1))" "$title" "$desc"
    done

    printf '\n  \e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────\e[0m\n'
    printf '   \e[1;38;2;0;212;255m[1-8]\e[0m Launch stage    \e[1;38;2;255;158;44m[p]\e[0m Cycle pacing    \e[1;38;2;200;160;255m[m]\e[0m Read a stage manual    \e[1;38;2;255;105;105m[q]\e[0m Quit\n\n'
    printf '  \e[1;37mChoose › \e[0m'
}

while true; do
    draw_menu
    IFS= read -rsn1 key || break
    case "$key" in
        [1-8])
            idx=$(( key - 1 ))
            entry="${STAGES[idx]}"
            file="${entry%%|*}"
            printf '\n'
            if [[ "$file" == "07_bashrag.sh" || -z "$PACE_FLAG" ]]; then
                "$SCRIPT_DIR/$file"
            else
                "$SCRIPT_DIR/$file" "$PACE_FLAG"
            fi
            ;;
        p|P)
            case "$PACE_MODE" in
                normal) PACE_MODE="slow (lecture)"; PACE_FLAG="--slow" ;;
                "slow (lecture)") PACE_MODE="step-by-step"; PACE_FLAG="--step" ;;
                step-by-step) PACE_MODE="fast (max speed)"; PACE_FLAG="--fast" ;;
                *) PACE_MODE="normal"; PACE_FLAG="" ;;
            esac
            ;;
        m|M)
            printf '\n  Enter stage number (1-8) to read its plain-English manual: '
            IFS= read -rsn1 mnum || mnum=""
            if [[ "$mnum" =~ ^[1-8]$ ]]; then
                idx=$(( mnum - 1 ))
                entry="${STAGES[idx]}"
                file="${entry%%|*}"
                printf '\e[H\e[2J'
                "$SCRIPT_DIR/$file" --manual
                printf '\n  Press any key to return to menu...'
                IFS= read -rsn1 _ || true
            fi
            ;;
        q|Q)
            printf '\n'
            break
            ;;
    esac
done
