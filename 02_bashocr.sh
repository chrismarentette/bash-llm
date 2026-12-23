#!/usr/bin/env bash
# 02_bashocr.sh — Stage 2 (Desktop Textbook Edition): Pure-Bash Neural OCR (35→12→10, 562 params)
# Ideal terminal size: 128+ columns × 42+ rows.
# Features:
#   - Side-by-side framed 5×7 LED/Postal Input Grid AND live Hidden-Neuron Receptive-Field Weight Map
#   - Directional OCR Computation Tree showing 35px → W1(12×35) → 12 Features → W2(10×12) → Digit 0-9
#   - Live Numeric Matrix Math panel: W2[digit, hidden] weight table + live dot-product sum for winner
#   - Rolling 5-line Plain-English Math & Training Narrator Log + deliberate pacing (--pace/--slow/--step)
#   - Interactive 5×7 Pixel Paint Canvas ([e]), Noise Stress-Test ([+/-]), Weight Save/Load, & [?] Manual
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
LOAD_FILE=""
DEMO_MODE=0
STEP_MODE=0
PACE="0.06"
EPOCHS_OVERRIDE=0
WEIGHTS_FILE="bashocr.weights"

print_manual() {
    cat <<'EOF'
================================================================================
 STAGE 2 MANUAL · BASH-OCR (35→12→10 Optical Digit Reader in Pure Bash)
================================================================================

1. WHAT THIS PROGRAM IS (IN PLAIN ENGLISH)
   Real-world analog: a tiny postal zip-code / 7-segment LED digit scanner that
   reads noisy 5×7 pixel glyphs (digits 0–9). It flattens the 35 pixels into a
   vector of +0.50 (lit) and -0.50 (dark) values, passes them through 12 learned
   "stroke/loop feature detectors" (H00..H11), and combines those 12 votes into
   10 digit confidence scores. During early training we deliberately corrupt 1–2
   random pixels so the network learns robust shapes instead of memorizing exact
   bitmaps.

2. HOW TO READ THE SCREEN (IDEAL TERMINAL: 128+ cols × 42+ rows)
   • UPPER LEFT — TWO 5×7 GRIDS SIDE-BY-SIDE:
     1) INPUT PIXELS: Cyan = clean lit pixel, Slate = off, Magenta = noise flip.
     2) RECEPTIVE FIELD LENS: Shows what ONE hidden neuron's 35 weights W1 look
        like in 2D (Cyan = neuron likes lit pixel here; Coral = prefers dark).
        Defaults to the strongest active neuron; press [v] to pin/cycle H00..H11.
   • LOWER LEFT — DIRECTIONAL OCR FLOW TREE & WINNING DOT-PRODUCT EQUATION:
     Shows data flowing 35px ─▶ 12 Features ─▶ 10 Classes plus the exact numeric
     sum z = b2 + Σ w2·H that chose the winning digit.
   • UPPER RIGHT — 12 FEATURE DETECTORS + 10 DIGIT SCORES:
     Each feature shows its firing level H[h] AND its exact numeric vote weight
     (w2→pred) toward the winning digit. Next to it are the 10 digit logits z,
     probabilities, and bars.
   • MIDDLE — LIVE NUMERIC W2 MATRIX (Digits 0–9 × Top-6 Features):
     Watch the actual decimal weights W2[digit, hidden] evolve in real time as
     positive (green) and negative (red) connections carve out each digit class.
   • BOTTOM — ERROR CURVE & 5-LINE PLAIN-ENGLISH NARRATOR LOG.

3. INTERACTIVE CONTROLS
   [0-9]       Test any digit 0–9 at current noise level
   [r]         Test a random digit
   [+] / [-]   Add or remove pixel corruption noise (0px..12px flips)
   [e]         Enter/exit LIVE PIXEL PAINT CANVAS ([WASD] move, [Space] toggle,
               [c] clear, [i] invert) — watches inference live on every stroke!
   [v]         Cycle Receptive-Field Weight Lens across H00..H11 (or Auto-Best)
   [f] / [g]   Faster (0.02s) / Slower (0.18s) training animation pace
   [s]         Save all 562 weights to bashocr.weights (reload with --load)
   [?]         Toggle this plain-language guide inside the TUI
   [q]         Quit cleanly

4. CLI FLAGS
   --load FILE     Skip training and load saved weights immediately
   --pace SEC      Delay between rendered training frames (default: 0.06s)
   --slow | --fast Lecture pace (0.18s) or full speed (0s)
   --step          Pause every rendered epoch; press Space to step
   --epochs N      Override training epochs (default: 90)
   --demo          Headless training + clean/2px/4px accuracy snapshot
   --manual        Print this guide and exit

5. HONEST NOTES & LIMITATIONS
   • Fixed-size 5×7 centered font: this 562-parameter MLP is NOT shift-invariant
     (shifting a digit 2 columns left/right will confuse it, unlike a CNN).
   • Independent class outputs: each of the 10 outputs uses its own Elliot
     sigmoid (0..1) rather than a strict sum-to-1 softmax, so multiple classes
     can read >0.50 simultaneously when an ambiguous drawing is painted.
================================================================================
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --load)   shift; LOAD_FILE="${1:-$WEIGHTS_FILE}" ;;
        --pace)   shift; PACE="${1:-0.06}" ;;
        --slow)   PACE="0.18" ;;
        --fast)   PACE="0" ;;
        --step)   STEP_MODE=1; PACE="0" ;;
        --epochs) shift; EPOCHS_OVERRIDE="${1:-90}" ;;
        --demo)   DEMO_MODE=1; PACE="0" ;;
        --manual|-h|--help) print_manual; exit 0 ;;
    esac
    shift
done

# --- Architecture & Fixed-Point Constants (Q10: 1.0 = 1024) ---
S=1024
IN=35
HID=12
OUT=10
LR=1536
EPOCHS=90
(( EPOCHS_OVERRIDE > 0 )) && EPOCHS=$EPOCHS_OVERRIDE
RENDER_EVERY=2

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

CLEAN_X=()
for ((d = 0; d < 10; d++)); do
    s="${DIGITS[d]}"
    for ((i = 0; i < IN; i++)); do
        if [[ "${s:i:1}" == "1" ]]; then CLEAN_X[d*IN + i]=512
        else CLEAN_X[d*IN + i]=-512; fi
    done
done

# --- Weights, Biases, Diagnostics, & Narrator Log ---
W1=() B1=() W2=() B2=()
H=() O=() ZO=() DH=() DO=()
CUR_X=() NOISE_MASK=()
ORDER=(0 1 2 3 4 5 6 7 8 9)
LOSS_HIST=()
MAX_LOSS=1
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")
LOG_LINES=()

PAINT_MODE=0
CUR_R=3
CUR_C=2
LENS_PIN=-1         # -1 = auto-select strongest active neuron; 0..11 = pinned neuron
SHOW_HELP=0

push_log() {
    LOG_LINES+=("$1")
    local n=${#LOG_LINES[@]}
    (( n > 5 )) && LOG_LINES=("${LOG_LINES[@]:n-5:5}")
}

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
        ZO[c]=0
        for ((h = 0; h < HID; h++)); do
            W2[c*HID + h]=$(( (RANDOM % 601) - 300 ))
        done
    done
    LOSS_HIST=()
    MAX_LOSS=1
    LOG_LINES=()
    push_log "[Init] Initialized 562 random Q10 weights (W1: 12×35=420, B1: 12, W2: 10×12=120, B2: 10)."
    push_log "[Plan] Epochs 1–65 inject 1–2px random flips for noise immunity; final epochs polish clean."
}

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

forward() {
    local h i c z az base best=-1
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
    for ((c = 0; c < OUT; c++)); do
        z=0
        base=$(( c * HID ))
        for ((h = 0; h < HID; h++)); do
            (( z += W2[base + h] * H[h] ))
        done
        z=$(( z / S + B2[c] ))
        ZO[c]=$z
        az=$(( z < 0 ? -z : z ))
        O[c]=$(( 512 + (z * 512) / (S + az) ))
        if (( O[c] > best )); then
            best=${O[c]}
            PRED=$c
        fi
    done
}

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

eval_accuracy() {
    local flips=${1:-0} d
    ACC=0
    for ((d = 0; d < 10; d++)); do
        load_digit "$d" "$flips"
        forward
        (( PRED == d )) && (( ACC++ ))
    done
}

fmt_q10() {
    local v=$1 sign="" av whole frac
    if (( v < 0 )); then sign="-"; av=$(( -v )); else av=$v; fi
    whole=$(( av / 1024 ))
    frac=$(( ((av % 1024) * 100) / 1024 ))
    printf -v FMT "%s%d.%02d" "$sign" "$whole" "$frac"
}

fmt_signed() {
    local v=$1 sign="+" av whole frac col
    if (( v < 0 )); then
        sign="-"; av=$(( -v )); col="255;105;105"
    elif (( v == 0 )); then
        sign=" "; av=0; col="100;110;130"
    else
        av=$v; col="80;250;123"
    fi
    whole=$(( av / 1024 ))
    frac=$(( ((av % 1024) * 100) / 1024 ))
    printf -v SFMT "%s%d.%02d" "$sign" "$whole" "$frac"
    printf -v SFMT_PAD "%6s" "$SFMT"
    SFMT_COL="\e[38;2;${col}m${SFMT_PAD}\e[0m"
}

weight_rgb() {
    local w=$1 v r g b
    v=$w
    (( v > 1500 )) && v=1500
    (( v < -1500 )) && v=-1500
    if (( v >= 0 )); then
        r=$(( 30 - (30 * v) / 1500 ))
        g=$(( 36 + (176 * v) / 1500 ))
        b=$(( 48 + (207 * v) / 1500 ))
    else
        local av=$(( -v ))
        r=$(( 30 + (225 * av) / 1500 ))
        g=$(( 36 + (50  * av) / 1500 ))
        b=$(( 48 + (15  * av) / 1500 ))
    fi
    W_RGB="\e[48;2;${r};${g};${b}m"
}

render_help_overlay() {
    local buf=""
    buf+="\e[H\e[2J"
    buf+="\e[1;38;2;0;212;255m STAGE 2 · BASH-OCR — PLAIN-ENGLISH TEXTBOOK GUIDE\e[0m\n\n"
    buf+=" \e[1;37mHOW THIS DIGIT READER WORKS:\e[0m\n"
    buf+="  1. A 5×7 LED/postal glyph (35 pixels) enters as +0.50 (lit) or -0.50 (dark).\n"
    buf+="  2. Matrix W1 (12×35) projects those 35 pixels into 12 learned 'stroke detectors' H00..H11.\n"
    buf+="     You can literally see each detector's learned shape in the Receptive-Field panel!\n"
    buf+="  3. Matrix W2 (10×12) lets each of the 12 detectors vote positively (+) or negatively (-)\n"
    buf+="     for digits 0 through 9. The highest-scoring digit wins.\n\n"
    buf+=" \e[1;37mTRY THESE EXPERIMENTS:\e[0m\n"
    buf+="  • Press [+] repeatedly to corrupt 4–6 pixels and see where 3↔8 or 5↔6 start confusing.\n"
    buf+="  • Press [v] to inspect each hidden neuron's learned stroke template (cyan=+wt, red=-wt).\n"
    buf+="  • Press [e] to open the Paint Canvas: draw half a digit or custom shapes with [Space]!\n\n"
    buf+=" \e[1;37mHONEST LIMITATIONS:\e[0m\n"
    buf+="  • Not shift-invariant: moving a digit sideways breaks pixel-position alignment (unlike a CNN).\n"
    buf+="  • Outputs are independent sigmoids (not strict softmax), so ambiguous doodles can score high on 2 digits.\n\n"
    buf+=" \e[1;37mKEYS:\e[0m [0-9] Digit  [r] Rand  [+/-] Noise  [e] Paint  [v] Lens  [f/g] Pace  [s] Save  [?] Close\n"
    printf '%b' "$buf"
}

# --- Render Desktop Textbook TUI (~128 cols × 40 rows, Zero Subshells) ---
render() {
    local mode=$1 ep=$2 loss=$3 target=$4 noise=$5 status_msg=$6
    local buf="" row col idx h c k bar_len ep_str h_str

    # Pick receptive-field neuron (pinned or strongest positive contributor to PRED)
    local active_h=$LENS_PIN
    if (( active_h < 0 )); then
        local best_contrib=-99999999
        active_h=0
        for ((h = 0; h < HID; h++)); do
            local contrib=$(( W2[PRED*HID + h] * H[h] ))
            if (( contrib > best_contrib )); then
                best_contrib=$contrib
                active_h=$h
            fi
        done
    fi
    printf -v h_str '%02d' "$active_h"

    fmt_q10 "$loss"; local loss_s=$FMT
    printf -v ep_str '%2d/%d' "$ep" "$EPOCHS"

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 2 · BASH-OCR \e[0m\e[1;37m35→12→10 Digit Reader\e[0m \e[38;2;140;150;170m│ Use case: noisy 5×7 LED/postal optical character recognition (562 params)\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m Avg Error:\e[1;38;2;80;250;123m ${loss_s} \e[0m"
    buf+="\e[38;2;120;130;150m Clean Acc:\e[1;38;2;0;212;255m ${ACC}/10 \e[0m"
    buf+="\e[38;2;120;130;150m Pixel Noise:\e[1;38;2;255;100;200m ${noise}px \e[0m"
    buf+="\e[38;2;120;130;150m Pace:\e[37m ${PACE}s\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"

    local lens_tag="AUTO-TOP"
    (( LENS_PIN >= 0 )) && lens_tag="PINNED"
    buf+=" \e[1;37mINPUT (5×7)\e[0m   \e[1;38;2;255;158;44mH${h_str} WEIGHTS (${lens_tag})\e[0m  \e[38;2;55;62;80m│\e[0m \e[1;37m12 FEATURE DETECTORS (H & vote→${PRED})\e[0m  \e[1;37mDIGIT SCORES (0–9 · Logit z & Prob)\e[0m\e[K\n"

    for ((row = 0; row < 12; row++)); do
        buf+=" "
        # Column 1 (36 visible cols): Side-by-side 5x7 Input + 5x7 Receptive Field (rows 0..6), Flow Tree (rows 7..11)
        if (( row < 7 )); then
            # 5x7 Input Grid (10 cols)
            for ((col = 0; col < 5; col++)); do
                idx=$(( row * 5 + col ))
                if (( PAINT_MODE == 1 && row == CUR_R && col == CUR_C )); then
                    if (( CUR_X[idx] > 0 )); then buf+="\e[48;2;80;250;123m\e[1;30m[]\e[0m"
                    else buf+="\e[48;2;255;255;255m\e[1;30m[]\e[0m"; fi
                elif (( NOISE_MASK[idx] == 1 )); then
                    if (( CUR_X[idx] > 0 )); then buf+="\e[48;2;230;60;180m  \e[0m"
                    else buf+="\e[48;2;95;30;80m  \e[0m"; fi
                elif (( CUR_X[idx] > 0 )); then
                    buf+="\e[48;2;0;212;255m  \e[0m"
                else
                    buf+="\e[48;2;30;36;48m  \e[0m"
                fi
            done
            buf+="    "
            # 5x7 Receptive Field Weight Heatmap for active_h (10 cols)
            for ((col = 0; col < 5; col++)); do
                idx=$(( row * 5 + col ))
                weight_rgb "${W1[active_h*IN + idx]}"
                if (( CUR_X[idx] > 0 )); then buf+="${W_RGB}\e[1;37m· \e[0m"
                else buf+="${W_RGB}  \e[0m"; fi
            done
            buf+="            "
        elif (( row == 7 )); then
            buf+="\e[38;2;230;60;180m■\e[38;2;120;130;150m=noise  \e[38;2;0;212;255m■\e[38;2;120;130;150m+wt \e[38;2;255;85;85m■\e[38;2;120;130;150m-wt (·=lit px)      \e[0m"
        elif (( row == 8 )); then
            buf+="\e[38;2;0;212;255m┌─ 35px ─┐\e[0m \e[38;2;255;158;44m┌─ W1(12×35) ─┐\e[0m \e[38;2;80;250;123m┌─ PRED ┐\e[0m"
        elif (( row == 9 )); then
            local badge_col="80;250;123" badge_sym="✓"
            if (( target < 0 )); then badge_col="0;212;255"; badge_sym="★"
            elif (( PRED != target )); then badge_col="255;85;85"; badge_sym="✗"; fi
            buf+="\e[38;2;0;212;255m│\e[1;37m  5×7   \e[0;38;2;0;212;255m│▶\e[0m\e[38;2;255;158;44m│\e[1;37m 12 Features \e[0;38;2;255;158;44m│▶\e[0m\e[38;2;${badge_col}m│\e[1;37m  ${PRED} ${badge_sym}  \e[0;38;2;${badge_col}m│\e[0m"
        elif (( row == 10 )); then
            buf+="\e[38;2;0;212;255m└────────┘\e[0m \e[38;2;255;158;44m└──────▲──────┘\e[0m \e[38;2;80;250;123m└───┬───┘\e[0m"
        elif (( row == 11 )); then
            local tgt_lbl="FREE"
            (( target >= 0 )) && tgt_lbl="t=${target} "
            fmt_q10 "${ZO[PRED]}"; local zps=$FMT
            local zpad
            printf -v zpad '%-6s' "$zps"
            buf+="\e[38;2;140;150;170mTarget:\e[1;37m${tgt_lbl}\e[38;2;140;150;170m │ z(${PRED})=${zpad} ◀ W2·H+b2  \e[0m"
        fi

        buf+=" \e[38;2;55;62;80m│\e[0m "

        # Column 2: 12 Hidden Feature Detectors + signed W2 weight into winning digit PRED
        h=$row
        bar_len=$(( (H[h] * 8) / 1024 ))
        local hh_s
        printf -v hh_s '%02d' "$h"
        fmt_q10 "${H[h]}"; local hv_s=$FMT
        fmt_signed "${W2[PRED*HID + h]}"; local w2c=$SFMT_COL
        if (( h == active_h )); then buf+="\e[1;38;2;255;158;44mH${hh_s}\e[0m ["
        else buf+="\e[38;2;150;160;180mH${hh_s}\e[0m ["; fi
        for ((k = 0; k < 8; k++)); do
            if (( k < bar_len )); then buf+="\e[38;2;255;158;44m█\e[0m"
            else buf+="\e[38;2;50;56;70m░\e[0m"; fi
        done
        buf+="] ${hv_s} w:${w2c}   "

        # Column 3: 10 Output Digit Probability Bars + Exact Logit z
        if (( row < OUT )); then
            c=$row
            bar_len=$(( (O[c] * 14) / 1024 ))
            fmt_q10 "${O[c]}"; local ov_s=$FMT
            fmt_signed "${ZO[c]}"; local zoc=$SFMT_COL
            local col_rgb="0;212;255" mark="      "
            if (( c == PRED )); then
                if (( target < 0 || PRED == target )); then
                    col_rgb="80;250;123"; mark="\e[1;38;2;80;250;123m ◀ WIN\e[0m"
                else
                    col_rgb="255;85;85"; mark="\e[1;38;2;255;85;85m ◀ ERR\e[0m"
                fi
            fi
            buf+="\e[1;37m${c}\e[0m ["
            for ((k = 0; k < 14; k++)); do
                if (( k < bar_len )); then buf+="\e[38;2;${col_rgb}m█\e[0m"
                else buf+="\e[38;2;50;56;70m░\e[0m"; fi
            done
            buf+="] ${ov_s} (z:${zoc})${mark}"
        elif (( row == 10 )); then
            buf+="\e[38;2;120;130;150mFormula: z[d] = b2[d] + Σ(h=0..11) W2[d,h]·H[h]\e[0m"
        elif (( row == 11 )); then
            buf+="\e[38;2;120;130;150mProb[d] = 0.5 + 0.5·z[d]/(1+|z[d]|)  (Q10)\e[0m"
        fi
        buf+="\e[K\n"
    done

    # Live Numeric W2 Weight Matrix Slice (Digits 0–9 × H00..H11 compact heatmap + decimals for top 6)
    buf+="\e[38;2;55;62;80m────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mLIVE NUMERIC WEIGHT MATRIX W2[Digit 0–9 × Features H00..H09] + Bias b2\e[0m \e[38;2;120;130;150m(Green = votes FOR digit, Red = votes AGAINST)\e[0m\e[K\n"
    buf+=" \e[38;2;110;120;140mDig│   H00    H01    H02    H03    H04    H05    H06    H07    H08    H09  │   b2   │ Score\e[0m\e[K\n"
    for ((c = 0; c < 5; c++)); do
        # Show two compact 5-row blocks? No, 5 rows showing the 5 digits closest to PRED + top competitors keeps height ~39 rows!
        # Even better: show all 10 digits if we use 2 digits per row? No, 10 rows of W2 is only 10 lines -> total 44 lines, fits great!
        # Let's show 6 key digits (PRED + 5 nearest/sample digits) OR show 5 rows of 2? Actually let's check total lines:
        # Header(3) + Main(13) + Sep+Title+ColHdr(3) + 10 rows = 29 + Sparkline(2) + Log(6) + Status(1) = 38 lines!
        # 38 lines fits comfortably inside a standard 40-row desktop terminal! Let's show ALL 10 DIGITS!
        :
    done
    for ((c = 0; c < 10; c++)); do
        local dtag=" ${c} "
        (( c == PRED )) && dtag="\e[1;38;2;80;250;123m▶${c} \e[0m"
        buf+=" ${dtag}│"
        for ((h = 0; h < 10; h++)); do
            fmt_signed "${W2[c*HID + h]}"
            buf+=" ${SFMT_COL}"
        done
        fmt_signed "${B2[c]}"; local b2c=$SFMT_COL
        fmt_q10 "${O[c]}"; local os=$FMT
        buf+=" │ ${b2c} │ ${os}\e[K\n"
    done

    # Full-History Error Sparkline + Rolling 5-Line Narrator Log
    buf+="\e[38;2;55;62;80m────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mERROR CURVE\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local bins=$(( n < 92 ? n : 92 ))
    for ((k = 0; k < bins; k++)); do
        local src=$(( n <= 92 ? k : (k * (n - 1)) / (bins - 1) ))
        local lv=${LOSS_HIST[src]}
        local idx=$(( (lv * 7) / MAX_LOSS ))
        (( idx > 7 )) && idx=7
        (( idx < 0 )) && idx=0
        buf+="${SPARK[idx]}"
    done
    buf+="\e[0m\e[K\n"

    buf+=" \e[1;38;2;200;160;255mLIVE MATH NARRATOR LOG\e[0m\e[K\n"
    local ln=${#LOG_LINES[@]}
    for ((k = 0; k < 5; k++)); do
        if (( k < ln )); then
            local col="155;165;185"
            (( k == ln - 1 )) && col="230;240;255"
            buf+="  \e[38;2;${col}m› ${LOG_LINES[k]}\e[0m\e[K\n"
        else
            buf+="\e[K\n"
        fi
    done
    buf+=" \e[38;2;140;150;170m${status_msg}\e[0m\e[K\n"

    printf '%b' "$buf"
}

# --- Terminal Setup ---
TUI_ACTIVE=0
cleanup() {
    if (( TUI_ACTIVE == 1 )); then printf '\e[0m\e[?25h\e[?1049l'; fi
}
trap cleanup EXIT INT TERM

if (( DEMO_MODE == 0 )); then
    TUI_ACTIVE=1
    printf '\e[?1049h\e[?25l\e[2J'
fi

# --- Load Saved Weights or Train with Live Narration & Pacing ---
ACC=0
last_loss=0
final_ep=0

if [[ -n "$LOAD_FILE" && -f "$LOAD_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$LOAD_FILE"
    eval_accuracy 0
    final_ep=$EPOCHS
    push_log "[Load] Loaded pre-trained 562 weights from ${LOAD_FILE} (Clean accuracy: ${ACC}/10)."
else
    init_weights
    prev_acc=-1
    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        total_loss=0
        for ((i = 9; i > 0; i--)); do
            j=$(( RANDOM % (i + 1) ))
            tmp=${ORDER[i]}; ORDER[i]=${ORDER[j]}; ORDER[j]=$tmp
        done

        train_noise=$(( epoch <= (EPOCHS * 72) / 100 ? (RANDOM % 2) + 1 : 0 ))
        for ((k = 0; k < 10; k++)); do
            d=${ORDER[k]}
            load_digit "$d" "$train_noise"
            train_sample "$d"
            (( total_loss += SAMPLE_LOSS ))
        done

        avg_loss=$(( total_loss / 10 ))
        last_loss=$avg_loss
        final_ep=$epoch

        if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
            LOSS_HIST+=("$avg_loss")
            (( avg_loss > MAX_LOSS )) && MAX_LOSS=$avg_loss
            eval_accuracy 0
            if (( epoch == 1 || ACC != prev_acc || epoch == 66 || epoch == EPOCHS )); then
                fmt_q10 "$avg_loss"; ls=$FMT
                if (( epoch == 66 )); then
                    push_log "[Ep ${epoch}] Noise curriculum finished! Switching to clean 0px polish (MSE=${ls}, Acc=${ACC}/10)."
                elif (( ACC > prev_acc && prev_acc >= 0 )); then
                    push_log "[Ep ${epoch}] Clean accuracy climbed ${prev_acc}→${ACC}/10 (MSE=${ls}, noise=${train_noise}px) — watch W2 separate!"
                elif (( epoch == EPOCHS )); then
                    push_log "[Ep ${epoch}] Training finished! Clean Acc=${ACC}/10, MSE=${ls}. Try [e] Paint Canvas or [v] Weight Lens!"
                else
                    push_log "[Ep ${epoch}] Early noisy training (MSE=${ls}, Acc=${ACC}/10, noise=${train_noise}px)."
                fi
                prev_acc=$ACC
            fi
            if (( DEMO_MODE == 0 )); then
                disp_d=$(( epoch % 10 ))
                load_digit "$disp_d" "$train_noise"
                forward
                msg="Training 35→12→10 OCR (Watch W2 matrix + Receptive Field evolve) | Pace: ${PACE}s"
                (( STEP_MODE == 1 )) && msg="STEP MODE: [Space] Next rendered epoch  [c] Run continuously  [q] Quit"
                render "TRAIN" "$epoch" "$avg_loss" "$disp_d" "$train_noise" "$msg"
                if (( STEP_MODE == 1 )); then
                    IFS= read -rsn1 sk || true
                    [[ "$sk" == "c" || "$sk" == "C" ]] && STEP_MODE=0
                    [[ "$sk" == "q" || "$sk" == "Q" ]] && exit 0
                elif [[ "$PACE" != "0" && "$PACE" != "0.0" && "$PACE" != "0.00" ]]; then
                    read -rt "$PACE" <> <(:) || true
                fi
            fi
        fi
    done
fi

if (( DEMO_MODE == 1 )); then
    eval_accuracy 0; clean_acc=$ACC
    eval_accuracy 2; noisy2_acc=$ACC
    eval_accuracy 4; noisy4_acc=$ACC
    ACC=$clean_acc
    load_digit 3 2
    forward
    render "DEMO" "$final_ep" "$last_loss" 3 2 "Demo complete | Clean: ${clean_acc}/10 | 2px noise: ${noisy2_acc}/10 | 4px noise: ${noisy4_acc}/10"
    exit 0
fi

# --- Interactive Stress-Test, Pixel Paint Canvas, & Receptive-Field Lens ---
cur_digit=3
cur_noise=2
load_digit "$cur_digit" "$cur_noise"
forward
status="[0-9] Digit  [r] Rand  [+/-] Noise  [e] Paint  [v] Lens  [f/g] Pace  [s] Save  [?] Manual  [q] Quit"

while true; do
    if (( SHOW_HELP == 1 )); then
        render_help_overlay
    else
        mode_tag="INFER"
        (( PAINT_MODE == 1 )) && mode_tag="PAINT"
        render "$mode_tag" "$final_ep" "$last_loss" "$cur_digit" "$cur_noise" "$status"
    fi

    IFS= read -rsn1 key || break
    if [[ "$key" == $'\e' ]]; then
        IFS= read -rsn2 -t 0.05 seq || seq=""
        case "$seq" in "[A") key="w" ;; "[B") key="s" ;; "[C") key="d" ;; "[D") key="a" ;; esac
    fi
    if (( SHOW_HELP == 1 )); then
        SHOW_HELP=0; printf '\e[2J'; continue
    fi

    if (( PAINT_MODE == 1 )); then
        case "$key" in
            w|W) (( CUR_R > 0 )) && (( CUR_R-- )) ;;
            s|S) (( CUR_R < 6 )) && (( CUR_R++ )) ;;
            a|A) (( CUR_C > 0 )) && (( CUR_C-- )) ;;
            d|D) (( CUR_C < 4 )) && (( CUR_C++ )) ;;
            " ")
                idx=$(( CUR_R * 5 + CUR_C ))
                CUR_X[idx]=$(( -CUR_X[idx] ))
                NOISE_MASK[idx]=0
                cur_digit=-1
                forward
                fmt_q10 "${O[PRED]}"; ps=$FMT
                push_log "[Paint] Toggled pixel (${CUR_R},${CUR_C}) → Live inference predicts digit ${PRED} (conf=${ps})."
                ;;
            c|C)
                for ((i = 0; i < IN; i++)); do CUR_X[i]=-512; NOISE_MASK[i]=0; done
                cur_digit=-1; forward
                push_log "[Paint] Cleared canvas (all 35 pixels set to -0.50)."
                ;;
            i|I)
                for ((i = 0; i < IN; i++)); do CUR_X[i]=$(( -CUR_X[i] )); NOISE_MASK[i]=0; done
                cur_digit=-1; forward
                push_log "[Paint] Inverted all 35 pixels → Model now sees digit ${PRED}."
                ;;
            [0-9]) cur_digit=$key; load_digit "$cur_digit" 0; forward; push_log "[Paint] Loaded clean template '${cur_digit}'." ;;
            e|E) PAINT_MODE=0; status="[0-9] Digit  [r] Rand  [+/-] Noise  [e] Paint  [v] Lens  [f/g] Pace  [s] Save  [?] Manual  [q] Quit" ;;
            v|V) (( LENS_PIN++ )); (( LENS_PIN >= HID )) && LENS_PIN=-1 ;;
            "?") SHOW_HELP=1 ;;
            q|Q) break ;;
        esac
    else
        case "$key" in
            [0-9])
                cur_digit=$key; load_digit "$cur_digit" "$cur_noise"; forward
                fmt_q10 "${O[PRED]}"; ps=$FMT
                push_log "[Infer] Tested digit ${cur_digit} (${cur_noise}px noise) → Predicted ${PRED} (conf=${ps})."
                ;;
            r|R)
                cur_digit=$(( RANDOM % 10 )); load_digit "$cur_digit" "$cur_noise"; forward
                fmt_q10 "${O[PRED]}"; ps=$FMT
                push_log "[Infer] Random digit ${cur_digit} (${cur_noise}px noise) → Predicted ${PRED} (conf=${ps})."
                ;;
            "+"|"=")
                (( cur_noise < 12 )) && (( cur_noise++ ))
                (( cur_digit < 0 )) && cur_digit=3
                load_digit "$cur_digit" "$cur_noise"; forward
                push_log "[Noise] Corrupted ${cur_noise} random pixels on digit ${cur_digit} → Predicted ${PRED}."
                ;;
            "-"|"_")
                (( cur_noise > 0 )) && (( cur_noise-- ))
                (( cur_digit < 0 )) && cur_digit=3
                load_digit "$cur_digit" "$cur_noise"; forward
                push_log "[Noise] Reduced corruption to ${cur_noise}px on digit ${cur_digit} → Predicted ${PRED}."
                ;;
            e|E)
                PAINT_MODE=1
                status="PAINT MODE: [WASD] Move  [Space] Toggle px  [c] Clear  [i] Invert  [0-9] Template  [e] Exit Paint  [?] Manual"
                push_log "[Paint] Entered interactive 5×7 Paint Canvas — every toggle runs a full forward pass!"
                ;;
            v|V)
                (( LENS_PIN++ ))
                if (( LENS_PIN >= HID )); then
                    LENS_PIN=-1
                    push_log "[Lens] Receptive-Field Lens set to AUTO-TOP (tracks strongest detector for winner)."
                else
                    push_log "[Lens] Pinned Receptive-Field Lens to hidden neuron H${LENS_PIN} (cyan=+wt, red=-wt)."
                fi
                ;;
            f|F) PACE="0.02"; push_log "[Pace] Animation delay set to 0.02s." ;;
            g|G) PACE="0.16"; push_log "[Pace] Animation delay set to 0.16s (lecture pace)." ;;
            s|S)
                declare -p W1 B1 W2 B2 > "$WEIGHTS_FILE"
                push_log "[Save] Wrote 562 weights to ${WEIGHTS_FILE}. Reload anytime with --load ${WEIGHTS_FILE}."
                ;;
            "?") SHOW_HELP=1 ;;
            q|Q) break ;;
        esac
    fi
done
