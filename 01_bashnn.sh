#!/usr/bin/env bash
# 01_bashnn.sh — Stage 1 (Desktop Textbook Edition): Pure-Bash Visualized MLP (2→6→1)
# Ideal terminal size: 126+ columns × 42+ rows.
# Features:
#   - Enlarged 16×24 truecolor decision-boundary heatmap with labeled axes
#   - Live numeric matrix math table: W1 (6×2), b1, dot-product z, Elliot σ(z)=H, W2, ΔW2
#   - Directional textbook computation graph (Forward ▶ and Backprop ◀ error flow)
#   - Rolling 5-line plain-English Math & Training Narrator Log
#   - Deliberate pacing (--pace/--slow/--fast/--step) so you can watch the matrix learn
#   - Plain-language --manual and interactive [?] textbook help overlay
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
DATASET="xor"
DEMO_MODE=0
STEP_MODE=0
PACE="0.06"
EPOCHS_OVERRIDE=0

print_manual() {
    cat <<'EOF'
================================================================================
 STAGE 1 MANUAL · BASH-NN (2→6→1 Multi-Layer Perceptron in Pure Bash)
================================================================================

1. WHAT THIS PROGRAM IS (IN PLAIN ENGLISH)
   Imagine a tiny 2-sensor classifier (e.g., two voltage readings x0 and x1
   ranging from -1.00 to +1.00) that must decide whether an input belongs to
   Class 0 (cyan) or Class 1 (amber). A single straight line cannot separate
   patterns like XOR or a Circle. This network uses 6 hidden "mini-detectors"
   (H0..H5); each draws its own straight line, and the output neuron combines
   their votes into a curved or multi-region decision boundary.

2. HOW TO READ THE SCREEN (IDEAL TERMINAL: 126+ cols × 42+ rows)
   • TOP BANNER: Progress, Average Error (MSE — 0.00 is perfect), Accuracy,
     and frame pacing delay.
   • DECISION BOUNDARY (Left, 16×24): Every cell is a real forward pass at
     (x0, x1). Cyan = model predicts 0; Dark Slate = unsure (0.50); Amber = 1.
     Numbered '0'/'1' cells are the training data points. '┼' is your live probe.
   • DIRECTIONAL FLOW TREE (Upper Right): Textbook signal diagram showing the
     current probe's values moving left-to-right (▶) and error/gradient moving
     backward (◀) during learning.
   • LIVE NUMERIC MATRIX TABLE (Middle Right): The actual learned weights W1
     (6×2), biases b1, pre-activation dot product z = w0·x0 + w1·x1 + b1,
     activation H = σ(z), output weights W2, and live last-step weight delta ΔW2.
     Green/Cyan = positive number; Coral/Red = negative number.
   • LOSS CURVE & LIVE NARRATOR LOG (Bottom): Full-history error sparkline and
     a rolling plain-English explanation of what just happened in the math.

3. CONTROLS (INTERACTIVE MODE)
   [WASD / Arrows] Move the ┼ probe cursor across the 2D plane to inspect live
                   dot products and hidden activations at any coordinate.
   [1] [2] [3] [4] Switch dataset (1:XOR, 2:Circle, 3:Diagonal, 4:3-Stripes)
   [f] / [g]       Faster / Slower animation pacing (adjust delay live)
   [Space]         Step 1 epoch when in --step mode (or pulse probe log)
   [r]             Re-initialize random weights and retrain from scratch
   [?]             Toggle this plain-language manual overlay
   [q]             Quit cleanly (restores terminal buffer & cursor)

4. CLI FLAGS
   --xor | --circle | --diag | --stripes   Choose initial 2D geometry
   --pace SEC      Delay between rendered frames (default: 0.06s)
   --slow          Lecture pace (0.20s per frame)
   --fast          Full speed (0.00s delay)
   --step          Pause every rendered epoch; press Space to watch step-by-step
   --epochs N      Override training epoch count
   --demo          Run headless training and print one final frame (no TUI)
   --manual        Print this guide and exit

5. HONEST NOTES & LIMITATIONS
   • Fixed-Point Q10 Math: Bash has no floating-point numbers. Every decimal is
     stored as a 64-bit integer scaled by S = 1024 (so 1.00 = 1024, 0.50 = 512).
     Small quantization rounding (~0.001) occurs on every multiply/divide.
   • Elliot Sigmoid Approximation: Instead of 1/(1+e^-z), we use
     0.5 + 0.5*z/(1+|z|). It has the same S-shape and range (0,1), but gentler
     tails, so predictions often settle near 0.08 / 0.92 rather than 0.00 / 1.00.
   • Toy Scale: 25 trainable weights total — built for transparent math intuition,
     not large-scale classification.
================================================================================
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --xor)     DATASET="xor" ;;
        --circle)  DATASET="circle" ;;
        --diag)    DATASET="diag" ;;
        --stripes) DATASET="stripes" ;;
        --pace)    shift; PACE="${1:-0.06}" ;;
        --slow)    PACE="0.20" ;;
        --fast)    PACE="0" ;;
        --step)    STEP_MODE=1; PACE="0" ;;
        --epochs)  shift; EPOCHS_OVERRIDE="${1:-240}" ;;
        --demo)    DEMO_MODE=1; PACE="0" ;;
        --manual|-h|--help) print_manual; exit 0 ;;
    esac
    shift
done

# --- Fixed-Point & Architecture Constants (Q10: 1.0 = 1024) ---
S=1024
HID=6
LR=2048
EPOCHS=240
RENDER_EVERY=4

X0=() X1=() YT=()
N_SAMPLES=0
DS_LABEL=""
DS_STORY=""

load_dataset() {
    local name=$1
    X0=() X1=() YT=()
    case "$name" in
        xor)
            DS_LABEL="XOR Logic Gate"
            DS_STORY="Real-world analog: dual-switch parity check (output 1 only when inputs differ)"
            X0=(-1024 -1024  1024  1024)
            X1=(-1024  1024 -1024  1024)
            YT=(    0  1024  1024     0)
            LR=2048; EPOCHS=240; RENDER_EVERY=4
            ;;
        circle)
            DS_LABEL="Safe-Zone Ring"
            DS_STORY="Real-world analog: 2D sensor geofence (1 = inside safe radius, 0 = out of bounds)"
            X0=(   0  320 -320    0  240 -240  -960  960    0    0 -780  780)
            X1=(   0    0    0  320 -240  240     0    0 -960  960 -780  780)
            YT=(1024 1024 1024 1024 1024 1024     0    0    0    0    0    0)
            LR=1536; EPOCHS=220; RENDER_EVERY=4
            ;;
        diag)
            DS_LABEL="Correlated Band"
            DS_STORY="Real-world analog: paired sensor calibration check (1 = sensors agree along x0≈x1)"
            X0=(-900 -300  300  900 -900 -500  500  900)
            X1=(-900 -300  300  900  900  850 -850 -900)
            YT=(1024 1024 1024 1024    0    0    0    0)
            LR=1792; EPOCHS=220; RENDER_EVERY=4
            ;;
        stripes)
            DS_LABEL="3-Zone Bandpass"
            DS_STORY="Real-world analog: voltage window detector (1 = middle band, 0 = too low or too high)"
            X0=(-920 -920 -920    0    0    0  920  920  920)
            X1=(-700    0  700 -700    0  700 -700    0  700)
            YT=(   0    0    0 1024 1024 1024    0    0    0)
            LR=1792; EPOCHS=220; RENDER_EVERY=4
            ;;
    esac
    (( EPOCHS_OVERRIDE > 0 )) && EPOCHS=$EPOCHS_OVERRIDE
    N_SAMPLES=${#X0[@]}
}

# --- Weights, Activations, Diagnostics & Narrator Log ---
W1=() B1=() W2=() H=() Z1=() DH=() LAST_DW2=()
B2=0
LAST_ERR=0 LAST_DOUT=0 LAST_OUT_Z=0
LOSS_HIST=()
MAX_LOSS=1
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")
LOG_LINES=()

push_log() {
    local msg=$1
    LOG_LINES+=("$msg")
    local n=${#LOG_LINES[@]}
    if (( n > 5 )); then
        LOG_LINES=("${LOG_LINES[@]:n-5:5}")
    fi
}

init_weights() {
    local h
    W1=() B1=() W2=() H=() Z1=() DH=() LAST_DW2=()
    for ((h = 0; h < HID; h++)); do
        W1[h*2]=$(( (RANDOM % 1801) - 900 ))
        W1[h*2+1]=$(( (RANDOM % 1801) - 900 ))
        B1[h]=$(( (RANDOM % 601) - 300 ))
        W2[h]=$(( (RANDOM % 1801) - 900 ))
        H[h]=512
        Z1[h]=0
        DH[h]=0
        LAST_DW2[h]=0
    done
    B2=$(( (RANDOM % 601) - 300 ))
    LOSS_HIST=()
    MAX_LOSS=1
    LOG_LINES=()
    push_log "[Init] Seeded 25 random Q10 weights in [-0.88, +0.88] for ${DS_LABEL}."
    push_log "[Math] Forward: z = (w0·x0 + w1·x1)/1024 + b | Activation: 0.5 + 0.5·z/(1+|z|)."
}

# --- Terminal Setup & Clean Restore ---
TUI_ACTIVE=0
cleanup() {
    if (( TUI_ACTIVE == 1 )); then
        printf '\e[0m\e[?25h\e[?1049l'
    fi
}
trap cleanup EXIT INT TERM

if (( DEMO_MODE == 0 )); then
    TUI_ACTIVE=1
    printf '\e[?1049h\e[?25l\e[2J'
fi

# --- Forward Pass (Records Z1[] and LAST_OUT_Z for Live Matrix Display) ---
forward() {
    local x0=$1 x1=$2 h z az oz aoz
    for ((h = 0; h < HID; h++)); do
        z=$(( (W1[h*2] * x0 + W1[h*2+1] * x1) / S + B1[h] ))
        Z1[h]=$z
        az=$(( z < 0 ? -z : z ))
        H[h]=$(( 512 + (z * 512) / (S + az) ))
    done
    oz=$B2
    for ((h = 0; h < HID; h++)); do
        (( oz += (W2[h] * H[h]) / S ))
    done
    LAST_OUT_Z=$oz
    aoz=$(( oz < 0 ? -oz : oz ))
    OUT=$(( 512 + (oz * 512) / (S + aoz) ))
}

# --- Color Helpers (Zero Subshells) ---
color_cell() {
    local v=$1 r g b t
    (( v < 0 )) && v=0
    (( v > 1024 )) && v=1024
    if (( v < 512 )); then
        r=$(( (30  * v) / 512 ))
        g=$(( 212 - (176 * v) / 512 ))
        b=$(( 255 - (207 * v) / 512 ))
    else
        t=$(( v - 512 ))
        r=$(( 30  + (225 * t) / 512 ))
        g=$(( 36  + (122 * t) / 512 ))
        b=$(( 48  - (4   * t) / 512 ))
    fi
    CELL_RGB="\e[48;2;${r};${g};${b}m"
}

# Format signed Q10 as fixed-width "+X.XX" or "-X.XX" (6 chars wide) with color
fmt_signed() {
    local v=$1 sign="+" av whole frac col
    if (( v < 0 )); then
        sign="-"; av=$(( -v ))
        col="255;105;105"
    elif (( v == 0 )); then
        sign=" "; av=0
        col="110;120;140"
    else
        col="80;250;123"
        av=$v
    fi
    whole=$(( av / 1024 ))
    frac=$(( ((av % 1024) * 100) / 1024 ))
    printf -v SFMT "%s%d.%02d" "$sign" "$whole" "$frac"
    printf -v SFMT_PAD "%6s" "$SFMT"
    SFMT_COL="\e[38;2;${col}m${SFMT_PAD}\e[0m"
}

fmt_q10() {
    local v=$1 sign="" av whole frac
    if (( v < 0 )); then sign="-"; av=$(( -v )); else av=$v; fi
    whole=$(( av / 1024 ))
    frac=$(( ((av % 1024) * 100) / 1024 ))
    printf -v FMT "%s%d.%02d" "$sign" "$whole" "$frac"
}

eval_acc() {
    local k ok=0
    for ((k = 0; k < N_SAMPLES; k++)); do
        forward "${X0[k]}" "${X1[k]}"
        if (( (YT[k] > 512 && OUT > 600) || (YT[k] <= 512 && OUT < 424) )); then
            (( ok++ ))
        fi
    done
    ACC=$ok
}

# --- Render Desktop Textbook TUI (~128 cols × 38 rows, Zero Subshells) ---
PROBE_ROW=-1
PROBE_COL=-1
SHOW_HELP=0

render_help_overlay() {
    local buf=""
    buf+="\e[H\e[2J"
    buf+="\e[1;38;2;0;212;255m STAGE 1 · BASH-NN — PLAIN-ENGLISH TEXTBOOK GUIDE\e[0m\n\n"
    buf+=" \e[1;37mWHAT YOU ARE WATCHING:\e[0m\n"
    buf+="  A 2-input neural network learning to draw a curved/multi-region decision boundary.\n"
    buf+="  Each of the 6 hidden neurons (H0..H5) computes a straight dividing line:\n"
    buf+="     \e[38;2;255;190;70mz = w0·x0 + w1·x1 + b1   ──▶   H = 0.5 + 0.5·z/(1+|z|)\e[0m\n"
    buf+="  Then the output neuron takes a weighted vote of H0..H5 to output a confidence (0.00..1.00).\n\n"
    buf+=" \e[1;37mREADING THE PANELS:\e[0m\n"
    buf+="  • \e[38;2;0;212;255mLeft (16×24 Heatmap)\e[0m : Cyan = Class 0, Slate = Unsure (0.50), Amber = Class 1.\n"
    buf+="  • \e[38;2;255;158;44mUpper Right (Flow Tree)\e[0m: Live forward signal (▶) & backward error signal (◀).\n"
    buf+="  • \e[38;2;80;250;123mMiddle Right (Matrix)\e[0m : Actual decimal weights W1, bias b1, dot product z, H, W2, ΔW2.\n"
    buf+="  • \e[38;2;200;160;255mBottom (Narrator Log)\e[0m : Plain-English commentary on each learning milestone.\n\n"
    buf+=" \e[1;37mHONEST LIMITATIONS:\e[0m\n"
    buf+="  • Q10 integer math (1.00 = 1024) has ~0.001 rounding step per operation.\n"
    buf+="  • Elliot sigmoid has softer tails than exp(), so confident answers sit near 0.08 / 0.92.\n\n"
    buf+=" \e[1;37mKEYS:\e[0m [WASD/Arrows] Move Probe  [1-4] Switch Dataset  [f/g] Speed  [r] Retrain  [?] Close\n"
    printf '%b' "$buf"
}

render() {
    local mode=$1 ep=$2 loss=$3 status_msg=$4
    local buf="" row col gx gy h k ep_str
    local probe_x probe_y probe_out probe_oz px_s py_s po_s poz_s err_s b2_s
    local -a preds=() pt_row=() pt_col=()

    for ((k = 0; k < N_SAMPLES; k++)); do
        forward "${X0[k]}" "${X1[k]}"
        preds[k]=$OUT
        pt_col[k]=$(( ((X0[k] + 1024) * 23 + 1024) / 2048 ))
        pt_row[k]=$(( ((1024 - X1[k]) * 15 + 1024) / 2048 ))
    done

    if (( PROBE_ROW >= 0 && PROBE_COL >= 0 )); then
        probe_x=$(( -1024 + (PROBE_COL * 2048) / 23 ))
        probe_y=$(( 1024 - (PROBE_ROW * 2048) / 15 ))
    else
        probe_x=${X0[1]:-1024}
        probe_y=${X1[1]:--1024}
    fi
    forward "$probe_x" "$probe_y"
    probe_out=$OUT
    probe_oz=$LAST_OUT_Z
    local -a probe_h=("${H[@]}") probe_z=("${Z1[@]}")

    fmt_q10 "$loss"; local loss_s=$FMT
    fmt_q10 "$probe_x"; px_s=$FMT
    fmt_q10 "$probe_y"; py_s=$FMT
    fmt_q10 "$probe_out"; po_s=$FMT
    fmt_q10 "$probe_oz"; poz_s=$FMT
    fmt_q10 "$LAST_ERR"; err_s=$FMT
    fmt_q10 "$B2"; b2_s=$FMT
    printf -v ep_str '%3d/%d' "$ep" "$EPOCHS"

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 1 · BASH-NN \e[0m\e[1;37m2→6→1 Classifier\e[0m \e[38;2;140;150;170m│ ${DS_LABEL}: ${DS_STORY}\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m Avg Error (MSE):\e[1;38;2;80;250;123m ${loss_s}\e[38;2;100;110;130m (0=best) \e[0m"
    buf+="\e[38;2;120;130;150m Correct:\e[1;38;2;0;212;255m ${ACC}/${N_SAMPLES} \e[0m"
    buf+="\e[38;2;120;130;150m Pace:\e[37m ${PACE}s/frame \e[0m"
    buf+="\e[38;2;120;130;150m Math:\e[37m Q10 (1.00=1024)\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"

    buf+=" \e[1;37mDECISION BOUNDARY (16×24 · Cyan=0, Amber=1)\e[0m       \e[1;37mDIRECTIONAL COMPUTATION TREE & LIVE NUMERIC MATRIX (W1 · X + b1 → H → W2)\e[0m\e[K\n"

    # Build 16 rows: Left = 16x24 Heatmap (48 visible cols + 3 margin), Right = Flow Tree (rows 0..4) + Live Matrix (rows 5..12) + Truth Table (rows 13..15)
    for ((row = 0; row < 16; row++)); do
        gy=$(( 1024 - (row * 2048) / 15 ))
        # Left axis label
        if (( row == 0 )); then buf+="\e[38;2;120;130;150m+1 \e[0m"
        elif (( row == 8 )); then buf+="\e[38;2;120;130;150m 0 \e[0m"
        elif (( row == 15 )); then buf+="\e[38;2;120;130;150m-1 \e[0m"
        else buf+="   "; fi

        for ((col = 0; col < 24; col++)); do
            gx=$(( -1024 + (col * 2048) / 23 ))
            forward "$gx" "$gy"
            color_cell "$OUT"
            if (( row == PROBE_ROW && col == PROBE_COL )); then
                buf+="\e[48;2;255;255;255m\e[1;30m┼ \e[0m"
            else
                local marker=""
                for ((k = 0; k < N_SAMPLES; k++)); do
                    if (( pt_row[k] == row && pt_col[k] == col )); then
                        if (( YT[k] > 512 )); then marker="\e[1;37m1 "
                        else marker="\e[1;30m0 "; fi
                        break
                    fi
                done
                if [[ -n "$marker" ]]; then buf+="${CELL_RGB}${marker}\e[0m"
                else buf+="${CELL_RGB}  \e[0m"; fi
            fi
        done

        # Right-hand Textbook Panel (starts at col ~54)
        buf+="  \e[38;2;55;62;80m│\e[0m "
        if (( row == 0 )); then
            buf+="\e[38;2;0;212;255m┌─ INPUT PROBE ─┐\e[0m     \e[38;2;255;158;44m┌─ HIDDEN (6×2) ─┐\e[0m     \e[38;2;80;250;123m┌─ OUTPUT (1×6) ────────┐\e[0m"
        elif (( row == 1 )); then
            local pxy_s out_box
            printf -v pxy_s '%6s,%6s' "$px_s" "$py_s"
            printf -v out_box ' oz=%6s → ŷ=%4s ' "$poz_s" "$po_s"
            buf+="\e[38;2;0;212;255m│\e[1;37m ${pxy_s} \e[0;38;2;0;212;255m│──▶\e[0m  \e[38;2;255;158;44m│\e[1;37m z=W1·x+b1 → σ  \e[0;38;2;255;158;44m│──▶\e[0m  \e[38;2;80;250;123m│\e[1;37m   ${out_box}  \e[0;38;2;80;250;123m│\e[0m"
        elif (( row == 2 )); then
            buf+="\e[38;2;0;212;255m└───────────────┘\e[0m     \e[38;2;255;158;44m└────────▲───────┘\e[0m     \e[38;2;80;250;123m└───────────┬───────────┘\e[0m"
        elif (( row == 3 )); then
            buf+="                               \e[38;2;255;105;105m└─── ◀── BACKPROP (last err=${err_s}, b2=${b2_s}) ──┘\e[0m"
        elif (( row == 4 )); then
            buf+="\e[38;2;75;85;105mNeuron │   w0     w1     b1  │  dot z  │ H=σ(z) Bar │   w2   │  Δw2\e[0m"
        elif (( row >= 5 && row <= 10 )); then
            h=$(( row - 5 ))
            fmt_signed "${W1[h*2]}";   local w0c=$SFMT_COL
            fmt_signed "${W1[h*2+1]}"; local w1c=$SFMT_COL
            fmt_signed "${B1[h]}";     local b1c=$SFMT_COL
            fmt_signed "${probe_z[h]}"; local zc=$SFMT_COL
            fmt_signed "${W2[h]}";     local w2c=$SFMT_COL
            fmt_signed "${LAST_DW2[h]}"; local dwc=$SFMT_COL
            fmt_q10 "${probe_h[h]}";   local hs=$FMT
            local bl=$(( (probe_h[h] * 6) / 1024 ))
            local bar=""
            for ((k = 0; k < 6; k++)); do
                if (( k < bl )); then bar+="\e[38;2;255;158;44m█\e[0m"
                else bar+="\e[38;2;50;56;70m░\e[0m"; fi
            done
            buf+=" \e[1;37mH${h}\e[0m    │ ${w0c} ${w1c} ${b1c} │ ${zc} │ ${hs} ${bar} │ ${w2c} │ ${dwc}"
        elif (( row == 11 )); then
            buf+="\e[38;2;75;85;105m───────┴─────────────────────┴─────────┴────────────┴────────┴──────\e[0m"
        elif (( row == 12 )); then
            buf+="\e[1;37mTRAINING DATA CHECK\e[0m \e[38;2;120;130;150m(Input x0,x1 → Model Confidence vs Target):\e[0m"
        elif (( row >= 13 && row <= 15 )); then
            # Show 2 samples per row (up to 6 visible)
            local idx1=$(( (row - 13) * 2 ))
            local idx2=$(( idx1 + 1 ))
            local line=""
            for k in $idx1 $idx2; do
                if (( k < N_SAMPLES )); then
                    fmt_q10 "${X0[k]}"; local sx0=$FMT
                    fmt_q10 "${X1[k]}"; local sx1=$FMT
                    fmt_q10 "${preds[k]}"; local sp=$FMT
                    local tgt=$(( YT[k] > 512 ? 1 : 0 ))
                    local ok="\e[38;2;255;85;85m✗\e[0m"
                    if (( (tgt == 1 && preds[k] > 600) || (tgt == 0 && preds[k] < 424) )); then
                        ok="\e[38;2;80;250;123m✓\e[0m"
                    fi
                    local cell_s
                    printf -v cell_s '(%5s,%5s)→%4s[t:%d]' "$sx0" "$sx1" "$sp" "$tgt"
                    line+="${cell_s} ${ok}   "
                fi
            done
            buf+="${line}"
        fi
        buf+="\e[K\n"
    done

    # X-axis labels under heatmap
    buf+="   \e[38;2;120;130;150m-1.0                  x0 = 0.0                +1.0\e[0m\e[K\n"

    # Full-History Auto-Scaled Loss Sparkline
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mERROR CURVE (MSE)\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local bins=$(( n < 90 ? n : 90 ))
    for ((k = 0; k < bins; k++)); do
        local src=$(( n <= 90 ? k : (k * (n - 1)) / (bins - 1) ))
        local lv=${LOSS_HIST[src]}
        local idx=$(( (lv * 7) / MAX_LOSS ))
        (( idx > 7 )) && idx=7
        (( idx < 0 )) && idx=0
        buf+="${SPARK[idx]}"
    done
    buf+="\e[0m\e[K\n"

    # Rolling 5-Line Plain-English Math & Training Narrator Log
    buf+=" \e[1;38;2;200;160;255mLIVE MATH NARRATOR LOG\e[0m \e[38;2;110;120;140m(Plain-English trace of what the matrix math just did)\e[0m\e[K\n"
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

# --- Train Full Run with Narrative Logging & Pacing ---
train_model() {
    local epoch total_loss s x0 x1 yt err d_out h t avg_loss prev_acc=-1
    init_weights
    ACC=0
    LAST_LOSS=0

    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        total_loss=0
        local max_dw=0 best_h=0
        for ((h = 0; h < HID; h++)); do LAST_DW2[h]=0; done

        for ((s = 0; s < N_SAMPLES; s++)); do
            x0=${X0[s]}; x1=${X1[s]}; yt=${YT[s]}
            forward "$x0" "$x1"
            err=$(( yt - OUT ))
            LAST_ERR=$err
            (( total_loss += (err * err) / S ))

            d_out=$(( (err * ( (OUT * (S - OUT)) / S + 12 )) / S ))
            LAST_DOUT=$d_out
            for ((h = 0; h < HID; h++)); do
                t=$(( (d_out * W2[h]) / S ))
                DH[h]=$(( (t * ( (H[h] * (S - H[h])) / S + 12 )) / S ))
            done

            (( B2 += (LR * d_out) / S ))
            for ((h = 0; h < HID; h++)); do
                local dw2=$(( (LR * d_out * H[h]) / (S * S) ))
                (( LAST_DW2[h] += dw2 ))
                (( W2[h]     += dw2 ))
                (( B1[h]     += (LR * DH[h]) / S ))
                (( W1[h*2]   += (LR * DH[h] * x0) / (S * S) ))
                (( W1[h*2+1] += (LR * DH[h] * x1) / (S * S) ))
            done
        done

        for ((h = 0; h < HID; h++)); do
            local adw=${LAST_DW2[h]}; (( adw < 0 )) && adw=$(( -adw ))
            if (( adw > max_dw )); then max_dw=$adw; best_h=$h; fi
        done

        avg_loss=$(( total_loss / N_SAMPLES ))
        LAST_LOSS=$avg_loss
        if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
            LOSS_HIST+=("$avg_loss")
            (( avg_loss > MAX_LOSS )) && MAX_LOSS=$avg_loss
            eval_acc
            if (( epoch == 1 || ACC != prev_acc || epoch % 40 == 0 || epoch == EPOCHS )); then
                fmt_q10 "$avg_loss"; local ls=$FMT
                fmt_q10 "${LAST_DW2[best_h]}"; local dws=$FMT
                if (( ACC > prev_acc && prev_acc >= 0 )); then
                    push_log "[Ep ${epoch}] Milestone! Accuracy jumped ${prev_acc}→${ACC}/${N_SAMPLES} | MSE=${ls} | Biggest nudge on H${best_h} (Δw2=${dws})."
                elif (( epoch == EPOCHS )); then
                    push_log "[Ep ${epoch}] Training complete: ${ACC}/${N_SAMPLES} correct, final MSE=${ls}. Move ┼ probe to inspect dot products!"
                else
                    push_log "[Ep ${epoch}] MSE=${ls}, Acc=${ACC}/${N_SAMPLES} | Backprop adjusted H${best_h} most strongly (Δw2=${dws})."
                fi
                prev_acc=$ACC
            fi
            if (( DEMO_MODE == 0 )); then
                local msg="Training ${DS_LABEL}... (Watch W1/W2 numbers shift as error drops) | [Ctrl+C] Stop"
                (( STEP_MODE == 1 )) && msg="STEP MODE: Press [Space] for next epoch, [c] to run continuously, [q] to quit."
                render "TRAIN" "$epoch" "$avg_loss" "$msg"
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
}

# --- Main ---
load_dataset "$DATASET"
train_model

if (( DEMO_MODE == 1 )); then
    PROBE_ROW=7
    PROBE_COL=11
    render "DEMO" "$EPOCHS" "$LAST_LOSS" "Demo snapshot (${DS_LABEL}: ${ACC}/${N_SAMPLES} correct). Run without --demo to explore interactively."
    exit 0
fi

PROBE_ROW=7
PROBE_COL=11
STATUS="[WASD/Arrows] Move Probe ┼  [1-4] Dataset  [f/g] Pace (${PACE}s)  [r] Retrain  [?] Plain-English Manual  [q] Quit"

while true; do
    if (( SHOW_HELP == 1 )); then
        render_help_overlay
    else
        render "PROBE" "$EPOCHS" "$LAST_LOSS" "$STATUS"
    fi
    IFS= read -rsn1 key || break
    if [[ "$key" == $'\e' ]]; then
        IFS= read -rsn2 -t 0.05 seq || seq=""
        case "$seq" in
            "[A") key="w" ;; "[B") key="s" ;; "[C") key="d" ;; "[D") key="a" ;;
        esac
    fi
    if (( SHOW_HELP == 1 )); then
        SHOW_HELP=0
        printf '\e[2J'
        continue
    fi
    case "$key" in
        w|W) (( PROBE_ROW > 0  )) && (( PROBE_ROW-- )) ;;
        s|S) (( PROBE_ROW < 15 )) && (( PROBE_ROW++ )) ;;
        a|A) (( PROBE_COL > 0  )) && (( PROBE_COL-- )) ;;
        d|D) (( PROBE_COL < 23 )) && (( PROBE_COL++ )) ;;
        f|F) PACE="0.02"; STATUS="Pacing set to FAST (0.02s/frame). Press [r] to retrain and watch!" ;;
        g|G) PACE="0.16"; STATUS="Pacing set to SLOW LECTURE MODE (0.16s/frame). Press [r] to retrain and watch!" ;;
        " ")
            px=$(( -1024 + (PROBE_COL * 2048) / 23 ))
            py=$(( 1024 - (PROBE_ROW * 2048) / 15 ))
            forward "$px" "$py"
            fmt_q10 "$px"; s1=$FMT; fmt_q10 "$py"; s2=$FMT; fmt_q10 "$OUT"; so=$FMT
            push_log "[Probe] At (${s1}, ${s2}): output confidence = ${so} (Class $(( OUT > 512 ? 1 : 0 )))."
            ;;
        1) DATASET="xor";     load_dataset "$DATASET"; PROBE_ROW=-1; train_model; PROBE_ROW=7; PROBE_COL=11 ;;
        2) DATASET="circle";  load_dataset "$DATASET"; PROBE_ROW=-1; train_model; PROBE_ROW=7; PROBE_COL=11 ;;
        3) DATASET="diag";    load_dataset "$DATASET"; PROBE_ROW=-1; train_model; PROBE_ROW=7; PROBE_COL=11 ;;
        4) DATASET="stripes"; load_dataset "$DATASET"; PROBE_ROW=-1; train_model; PROBE_ROW=7; PROBE_COL=11 ;;
        r|R) PROBE_ROW=-1; train_model; PROBE_ROW=7; PROBE_COL=11 ;;
        "?") SHOW_HELP=1 ;;
        q|Q) break ;;
    esac
done
