#!/usr/bin/env bash
# bashnn.sh — Pure-Bash Neural Network (2-6-1 MLP) with Live Truecolor TUI
# Zero external dependencies: only Bash integer arithmetic + ANSI escape codes.

set -u

# --- Fixed-Point & Architecture Constants (Q10: 1.0 = 1024) ---
S=1024
HID=6
LR=2048            # Learning rate = 2.0 in Q10
EPOCHS=320
RENDER_EVERY=4     # Redraw every N epochs for smooth animation

# XOR dataset in Q10 (-1.0 / +1.0 inputs -> 0.0 / 1.0 targets)
X0=(-1024 -1024  1024  1024)
X1=(-1024  1024 -1024  1024)
YT=(    0  1024  1024     0)

# --- Weights & Biases (seeded pseudo-randomly in [-900, +900]) ---
W1=() B1=() W2=() H=() DH=()
for ((h = 0; h < HID; h++)); do
    W1[h*2]=$(( (RANDOM % 1801) - 900 ))
    W1[h*2+1]=$(( (RANDOM % 1801) - 900 ))
    B1[h]=$(( (RANDOM % 601) - 300 ))
    W2[h]=$(( (RANDOM % 1801) - 900 ))
    H[h]=512
    DH[h]=0
done
B2=$(( (RANDOM % 601) - 300 ))

# Loss history for sparkline
LOSS_HIST=()
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

# --- Terminal Setup & Clean Restore ---
cleanup() {
    printf '\e[0m\e[?25h\e[?1049l'
}
trap cleanup EXIT INT TERM
printf '\e[?1049h\e[?25l\e[2J'

# --- Fast Integer Elliot Sigmoid: 0.5 + 0.5 * x / (1 + |x|) in Q10 ---
# Sets global variable `OUT` and array `H[]`
forward() {
    local x0=$1 x1=$2 h z az oz aoz
    for ((h = 0; h < HID; h++)); do
        z=$(( (W1[h*2] * x0 + W1[h*2+1] * x1) / S + B1[h] ))
        az=$(( z < 0 ? -z : z ))
        H[h]=$(( 512 + (z * 512) / (S + az) ))
    done
    oz=$B2
    for ((h = 0; h < HID; h++)); do
        (( oz += (W2[h] * H[h]) / S ))
    done
    aoz=$(( oz < 0 ? -oz : oz ))
    OUT=$(( 512 + (oz * 512) / (S + aoz) ))
}

# --- Map Q10 value (0..1024) to 24-bit RGB Cyan -> Slate -> Amber ---
color_cell() {
    local v=$1 r g b
    (( v < 0 )) && v=0
    (( v > 1024 )) && v=1024
    if (( v < 512 )); then
        # Deep Cyan (#00D4FF) -> Dark Slate (#1E2430)
        r=$(( 0   + (30  * v) / 512 ))
        g=$(( 212 - (176 * v) / 512 ))
        b=$(( 255 - (207 * v) / 512 ))
    else
        # Dark Slate (#1E2430) -> Bright Amber/Orange (#FF9E2C)
        local t=$(( v - 512 ))
        r=$(( 30  + (225 * t) / 512 ))
        g=$(( 36  + (122 * t) / 512 ))
        b=$(( 48  - (4   * t) / 512 ))
    fi
    CELL_RGB="\e[48;2;${r};${g};${b}m"
}

# --- Format Q10 integer as 0.XX ---
fmt_q10() {
    local v=$1
    local whole=$(( v / 1024 ))
    local frac=$(( ((v % 1024) * 100) / 1024 ))
    (( frac < 0 )) && frac=$(( -frac ))
    printf -v FMT "%d.%02d" "$whole" "$frac"
}

# --- Render Full TUI Frame (Single Buffered Write = Zero Flicker) ---
render() {
    local ep=$1 loss=$2
    local buf="" row col gx gy h bar_len k sym
    local -a preds=()

    # Collect current truth-table predictions + activations
    for ((k = 0; k < 4; k++)); do
        forward "${X0[k]}" "${X1[k]}"
        preds[k]=$OUT
    done

    # Header
    fmt_q10 "$loss"
    buf+="\e[H\e[1;38;2;0;212;255m BASH-NN \e[0m\e[38;2;150;160;180m Pure-Bash 2→6→1 MLP (Q10 Fixed-Point, Zero Deps)\e[K\n"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m $(printf '%3d/%d' "$ep" "$EPOCHS") \e[0m"
    buf+="\e[38;2;120;130;150m Loss:\e[1;38;2;80;250;123m ${FMT} \e[0m"
    buf+="\e[38;2;120;130;150m Scale:\e[37m 1.0=${S}\e[0m\e[K\n\n"

    buf+=" \e[1;37mDECISION BOUNDARY (XOR)\e[0m           \e[1;37mHIDDEN LAYER (W1 → H → W2)\e[0m\e[K\n"

    # 12x16 2D decision boundary heatmap alongside hidden-layer & truth-table panels
    for ((row = 0; row < 12; row++)); do
        gy=$(( 1024 - (row * 2048) / 11 ))
        buf+=" "
        for ((col = 0; col < 16; col++)); do
            gx=$(( -1024 + (col * 2048) / 15 ))
            forward "$gx" "$gy"
            color_cell "$OUT"
            # Mark the 4 XOR corners
            if   (( row == 1 && col == 1  )); then buf+="${CELL_RGB}\e[1;37m1 \e[0m"
            elif (( row == 1 && col == 14 )); then buf+="${CELL_RGB}\e[1;30m0 \e[0m"
            elif (( row == 10 && col == 1 )); then buf+="${CELL_RGB}\e[1;30m0 \e[0m"
            elif (( row == 10 && col == 14)); then buf+="${CELL_RGB}\e[1;37m1 \e[0m"
            else buf+="${CELL_RGB}  \e[0m"
            fi
        done

        # Right-hand panel
        buf+="  "
        if (( row < HID )); then
            h=$row
            # Re-evaluate on sample (+1, -1) for display consistency
            forward 1024 -1024
            bar_len=$(( (H[h] * 12) / 1024 ))
            local w_sign="\e[38;2;80;250;123m+\e[0m"
            (( W2[h] < 0 )) && w_sign="\e[38;2;255;85;85m-\e[0m"
            buf+="\e[38;2;160;170;190mH${h}\e[0m ["
            for ((k = 0; k < 12; k++)); do
                if (( k < bar_len )); then
                    buf+="\e[38;2;255;158;44m█\e[0m"
                else
                    buf+="\e[38;2;55;60;75m░\e[0m"
                fi
            done
            buf+="] w2:${w_sign}$(printf '%4d' "${W2[h]#-}")"
        elif (( row == 7 )); then
            buf+="\e[1;37mXOR PREDICTIONS\e[0m"
        elif (( row >= 8 && row <= 11 )); then
            k=$(( row - 8 ))
            fmt_q10 "${preds[k]}"
            local in_a=$(( X0[k] > 0 ? 1 : 0 ))
            local in_b=$(( X1[k] > 0 ? 1 : 0 ))
            local tgt=$(( YT[k] > 0 ? 1 : 0 ))
            local ok="\e[38;2;255;85;85m✗\e[0m"
            if (( (tgt == 1 && preds[k] > 600) || (tgt == 0 && preds[k] < 424) )); then
                ok="\e[38;2;80;250;123m✓\e[0m"
            fi
            buf+="[${in_a},${in_b}] → \e[1;37m${FMT}\e[0m (tgt ${tgt}) ${ok}"
        fi
        buf+="\e[K\n"
    done

    # Loss Sparkline
    buf+="\n \e[1;37mLOSS CURVE\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local start=$(( n > 48 ? n - 48 : 0 ))
    for ((k = start; k < n; k++)); do
        local lv=${LOSS_HIST[k]}
        local idx=$(( (lv * 7) / 400 ))
        (( idx > 7 )) && idx=7
        (( idx < 0 )) && idx=0
        buf+="${SPARK[idx]}"
    done
    buf+="\e[0m\e[K\n \e[38;2;100;110;130mPress Ctrl+C to exit.\e[0m\e[K\n"

    printf '%b' "$buf"
}

# --- Main Training Loop (Online SGD) ---
for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
    total_loss=0
    for ((s = 0; s < 4; s++)); do
        x0=${X0[s]}
        x1=${X1[s]}
        yt=${YT[s]}

        forward "$x0" "$x1"
        err=$(( yt - OUT ))
        (( total_loss += (err * err) / S ))

        # Backprop output -> hidden
        d_out=$(( (err * OUT * (S - OUT)) / (S * S) ))
        for ((h = 0; h < HID; h++)); do
            t=$(( (d_out * W2[h]) / S ))
            DH[h]=$(( (t * H[h] * (S - H[h])) / (S * S) ))
        done

        # SGD weight updates
        (( B2 += (LR * d_out) / S ))
        for ((h = 0; h < HID; h++)); do
            (( W2[h]      += (LR * d_out * H[h]) / (S * S) ))
            (( B1[h]      += (LR * DH[h]) / S ))
            (( W1[h*2]    += (LR * DH[h] * x0) / (S * S) ))
            (( W1[h*2+1]  += (LR * DH[h] * x1) / (S * S) ))
        done
    done

    avg_loss=$(( total_loss / 4 ))
    if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
        LOSS_HIST+=("$avg_loss")
        render "$epoch" "$avg_loss"
    fi
done

# Hold final converged state until keypress
read -rsn1 -p ""
