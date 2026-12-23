#!/usr/bin/env bash
# bashocr.sh — Pure-Bash Neural OCR (35→12→10 MLP, 562 params, Q10 Fixed-Point)
# Trains on 5x7 digits (0-9) with pixel-noise augmentation, live ANSI truecolor TUI,
# interactive noisy inference, and native Bash weight save/load. Zero dependencies.

set -u

# --- Architecture & Fixed-Point Constants (Q10: 1.0 = 1024) ---
S=1024
IN=35
HID=12
OUT=10
LR=1536            # Learning rate = 1.5 in Q10
EPOCHS=90
RENDER_EVERY=2
WEIGHTS_FILE="bashocr.weights"

# --- 5x7 Digit Bitmaps (35 pixels each) ---
DIGITS=(
    "01110100011001110101110011000101110" # 0
    "00100011000010000100001000010001110" # 1
    "01110100010000100110010001000011111" # 2
    "11110000010000101110000010000111110" # 3
    "00010001100101010010111110001000010" # 4
    "11111100001111000001000011000101110" # 5
    "01110100001111010001100011000101110" # 6
    "11111000010001000100010000100001000" # 7
    "01110100011000101110100011000101110" # 8
    "01110100011000101111000010001001100" # 9
)

# Pre-decode clean bitmaps into flat centered Q10 array (-512 / +512)
CLEAN_X=()
for ((d = 0; d < 10; d++)); do
    s="${DIGITS[d]}"
    for ((i = 0; i < IN; i++)); do
        if [[ "${s:i:1}" == "1" ]]; then
            CLEAN_X[d*IN + i]=512
        else
            CLEAN_X[d*IN + i]=-512
        fi
    done
done

# --- Weights, Biases, and Activations ---
W1=() B1=() W2=() B2=()
H=() O=() DH=() DO=()
CUR_X=() NOISE_MASK=()

init_weights() {
    local i h c
    for ((h = 0; h < HID; h++)); do
        B1[h]=$(( (RANDOM % 401) - 200 ))
        for ((i = 0; i < IN; i++)); do
            W1[h*IN + i]=$(( (RANDOM % 601) - 300 ))
        done
    done
    for ((c = 0; c < OUT; c++)); do
        B2[c]=$(( (RANDOM % 401) - 200 ))
        for ((h = 0; h < HID; h++)); do
            W2[c*HID + h]=$(( (RANDOM % 601) - 300 ))
        done
    done
}

# --- Load Digit into CUR_X[] with Optional Pixel Corruption ---
load_digit() {
    local d=$1 flips=$2 i idx
    local base=$(( d * IN ))
    for ((i = 0; i < IN; i++)); do
        CUR_X[i]=${CLEAN_X[base + i]}
        NOISE_MASK[i]=0
    done
    for ((i = 0; i < flips; i++)); do
        idx=$(( RANDOM % IN ))
        CUR_X[idx]=$(( -CUR_X[idx] ))
        NOISE_MASK[idx]=$(( 1 - NOISE_MASK[idx] ))
    done
}

# --- Forward Pass (Elliot Sigmoid in Q10, Zero Subshells) ---
forward() {
    local h i c z az base
    for ((h = 0; h < HID; h++)); do
        z=0
        base=$(( h * IN ))
        for ((i = 0; i < IN; i++)); do
            (( z += W1[base + i] * CUR_X[i] ))
        done
        z=$(( z / S + B1[h] ))
        az=$(( z < 0 ? -z : z ))
        H[h]=$(( 512 + (z * 512) / (S + az) ))
    done
    PRED=0
    local best=-1
    for ((c = 0; c < OUT; c++)); do
        z=0
        base=$(( c * HID ))
        for ((h = 0; h < HID; h++)); do
            (( z += W2[base + h] * H[h] ))
        done
        z=$(( z / S + B2[c] ))
        az=$(( z < 0 ? -z : z ))
        O[c]=$(( 512 + (z * 512) / (S + az) ))
        if (( O[c] > best )); then
            best=${O[c]}
            PRED=$c
        fi
    done
}

# --- Backprop + SGD Update on CUR_X[] for Target Digit ---
train_sample() {
    local target=$1 c h i yt err deriv t base
    forward
    SAMPLE_LOSS=0
    for ((c = 0; c < OUT; c++)); do
        yt=$(( c == target ? S : 0 ))
        err=$(( yt - O[c] ))
        (( SAMPLE_LOSS += (err * err) / S ))
        deriv=$(( (O[c] * (S - O[c])) / S + 16 ))
        DO[c]=$(( (err * deriv) / S ))
    done
    for ((h = 0; h < HID; h++)); do
        t=0
        for ((c = 0; c < OUT; c++)); do
            (( t += DO[c] * W2[c*HID + h] ))
        done
        t=$(( t / S ))
        deriv=$(( (H[h] * (S - H[h])) / S + 16 ))
        DH[h]=$(( (t * deriv) / S ))
    done
    for ((c = 0; c < OUT; c++)); do
        (( B2[c] += (LR * DO[c]) / S ))
        base=$(( c * HID ))
        for ((h = 0; h < HID; h++)); do
            (( W2[base + h] += (LR * DO[c] * H[h]) / (S * S) ))
        done
    done
    for ((h = 0; h < HID; h++)); do
        (( B1[h] += (LR * DH[h]) / S ))
        base=$(( h * IN ))
        for ((i = 0; i < IN; i++)); do
            (( W1[base + i] += (LR * DH[h] * CUR_X[i]) / (S * S) ))
        done
    done
}

# --- Evaluate Clean Accuracy Across All 10 Digits ---
eval_accuracy() {
    local d
    ACC=0
    for ((d = 0; d < 10; d++)); do
        load_digit "$d" 0
        forward
        (( PRED == d )) && (( ACC++ ))
    done
}

# --- Format Q10 Integer as 0.XX ---
fmt_q10() {
    local v=$1
    local whole=$(( v / 1024 ))
    local frac=$(( ((v \% 1024) * 100) / 1024 )) (( frac < 0 )) && frac=$(( -frac ))
    printf -v FMT "%d.%02d" "$whole" "$frac"
}

# --- Render Live Truecolor TUI Frame ---
LOSS_HIST=()
MAX_LOSS=1
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

render() {
    local mode=$1 ep=$2 loss=$3 target=$4 noise=$5 status_msg=$6
    local buf="" row col idx h c k bar_len

    fmt_q10 "$loss"
    buf+="\e[H\e[1;38;2;0;212;255m BASH-OCR \e[0m\e[38;2;150;160;180m Pure-Bash 35→12→10 Neural Digit Recognizer (562 params, Zero Deps)\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m $(printf '%2d/%d' "$ep" "$EPOCHS") \e[0m"
    buf+="\e[38;2;120;130;150m Loss:\e[1;38;2;80;250;123m ${FMT} \e[0m"
    buf+="\e[38;2;120;130;150m Clean Acc:\e[1;38;2;0;212;255m ${ACC}/10 \e[0m"
    buf+="\e[38;2;120;130;150m Noise:\e[1;38;2;255;100;200m ${noise}px\e[0m\e[K\n\n"

    buf+=" \e[1;37mINPUT (5×7)\e[0m   \e[1;37mHIDDEN LAYER (12)\e[0m       \e[1;37mCLASS PROBABILITIES (0–9)\e[0m\e[K\n"

    for ((row = 0; row < 12; row++)); do
        buf+=" "
        # Column 1: 5x7 Pixel Grid (rows 0..6) + Prediction Badge (rows 8..10)
        if (( row < 7 )); then
            for ((col = 0; col < 5; col++)); do
                idx=$(( row * 5 + col ))
                if (( NOISE_MASK[idx] == 1 )); then
                    if (( CUR_X[idx] > 0 )); then
                        buf+="\e[48;2;230;60;180m  \e[0m"   # Corrupted ON (bright magenta)
                    else
                        buf+="\e[48;2;95;30;80m  \e[0m"    # Corrupted OFF (dark magenta)
                    fi
                elif (( CUR_X[idx] > 0 )); then
                    buf+="\e[48;2;0;212;255m  \e[0m"       # Clean ON (cyan)
                else
                    buf+="\e[48;2;30;36;48m  \e[0m"        # Clean OFF (slate)
                fi
            done
            buf+="    "
        elif (( row == 8 )); then
            buf+="\e[38;2;140;150;170mTarget:\e[1;37m  ${target}\e[0m    "
        elif (( row == 9 )); then
            if (( PRED == target )); then
                buf+="\e[38;2;140;150;170mPred:\e[1;38;2;80;250;123m    ${PRED} ✓\e[0m  "
            else
                buf+="\e[38;2;140;150;170mPred:\e[1;38;2;255;85;85m    ${PRED} ✗\e[0m  "
            fi
        elif (( row == 10 )); then
            buf+="\e[38;2;230;60;180m■\e[38;2;120;130;150m=noise     \e[0m"
        else
            buf+="              "
        fi

        # Column 2: 12 Hidden Neurons
        h=$row
        bar_len=$(( (H[h] * 10) / 1024 ))
        buf+="\e[38;2;150;160;180mH$(printf '\%02d' "$h")\e[0m ["
        for ((k = 0; k < 10; k++)); do
            if (( k < bar_len )); then
                buf+="\e[38;2;255;158;44m█\e[0m"
            else
                buf+="\e[38;2;50;56;70m░\e[0m"
            fi
        done
        buf+="]   "

        # Column 3: 10 Output Digit Probability Bars (rows 0..9)
        if (( row < OUT )); then
            c=$row
            bar_len=$(( (O[c] * 14) / 1024 ))
            fmt_q10 "${O[c]}"
            local col_rgb="0;212;255"
            local mark="      "
            if (( c == PRED )); then
                if (( PRED == target )); then
                    col_rgb="80;250;123"
                    mark="\e[1;38;2;80;250;123m ◀ OK \e[0m"
                else
                    col_rgb="255;85;85"
                    mark="\e[1;38;2;255;85;85m ◀ ERR\e[0m"
                fi
            fi
            buf+="\e[1;37m${c}\e[0m ["
            for ((k = 0; k < 14; k++)); do
                if (( k < bar_len )); then
                    buf+="\e[38;2;${col_rgb}m█\e[0m"
                else
                    buf+="\e[38;2;50;56;70m░\e[0m"
                fi
            done
            buf+="] ${FMT}${mark}"
        fi
        buf+="\e[K\n"
    done

    # Auto-Scaled Loss Curve Sparkline
    buf+="\n \e[1;37mLOSS CURVE\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local start=$(( n > 50 ? n - 50 : 0 ))
    for ((k = start; k < n; k++)); do
        local lv=${LOSS_HIST[k]}
        local idx=$(( (lv * 7) / MAX_LOSS ))
        (( idx > 7 )) && idx=7
        (( idx < 0 )) && idx=0
        buf+="${SPARK[idx]}"
    done
    buf+="\e[0m\e[K\n \e[38;2;140;150;170m${status_msg}\e[0m\e[K\n"

    printf '%b' "$buf"
}

# --- Terminal Setup & Clean Restore ---
cleanup() {
    printf '\e[0m\e[?25h\e[?1049l'
}
trap cleanup EXIT INT TERM
printf '\e[?1049h\e[?25l\e[2J'

# --- Either Load Saved Weights or Train from Scratch ---
ACC=0
last_loss=0
if [[ "${1:-}" == "--load" && -f "${2:-$WEIGHTS_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${2:-$WEIGHTS_FILE}"
    eval_accuracy
else
    init_weights
    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        total_loss=0
        # Add 1-2px noise during early/mid training for robustness, polish clean at end
        train_noise=$(( epoch <= 65 ? (RANDOM % 2) + 1 : 0 ))
