#!/usr/bin/env bash
# 02_bashocr.sh — Stage 2: Pure-Bash Neural OCR (35→12→10 MLP, 562 params, Q10)
# Fixed & expanded from bashocr.sh:
#   - Fixed Q10 modulo/formatting glitches & eliminated all subshells in render()
#   - Completed shuffled noise-augmented training loop + native declare -p save/load
#   - Creative I/O: Live 5x7 Pixel Paint Canvas ([e]) with instant per-stroke inference
#   - Interpretability: Hidden Neuron Receptive-Field Weight Lens ([v] cycles H00..H11)
#   - Headless verification mode (--demo)

set -u

# --- CLI Options ---
LOAD_FILE=""
DEMO_MODE=0
EPOCHS_OVERRIDE=0
WEIGHTS_FILE="bashocr.weights"

while (( $# > 0 )); do
    case "$1" in
        --load)   shift; LOAD_FILE="${1:-$WEIGHTS_FILE}" ;;
        --epochs) shift; EPOCHS_OVERRIDE="${1:-90}" ;;
        --demo)   DEMO_MODE=1 ;;
        -h|--help)
            printf 'Usage: %s [--load FILE] [--epochs N] [--demo]\n' "$0"
            exit 0
            ;;
    esac
    shift
done

# --- Architecture & Fixed-Point Constants (Q10: 1.0 = 1024) ---
S=1024
IN=35
HID=12
OUT=10
LR=1536            # Learning rate = 1.5 in Q10
EPOCHS=90
(( EPOCHS_OVERRIDE > 0 )) && EPOCHS=$EPOCHS_OVERRIDE
RENDER_EVERY=2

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

# --- Weights, Biases, Activations, and UI State ---
W1=() B1=() W2=() B2=()
H=() O=() DH=() DO=()
CUR_X=() NOISE_MASK=()
ORDER=(0 1 2 3 4 5 6 7 8 9)

PAINT_MODE=0
CUR_R=3
CUR_C=2
LENS_H=-1          # -1 = input pixel view, 0..11 = hidden neuron receptive field heatmap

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

# --- Evaluate Accuracy Across All 10 Digits at a Given Noise Level ---
eval_accuracy() {
    local flips=${1:-0} d
    ACC=0
    for ((d = 0; d < 10; d++)); do
        load_digit "$d" "$flips"
        forward
        (( PRED == d )) && (( ACC++ ))
    done
}

# --- Format Q10 Integer as 0.XX (Fixed, Zero Subshells) ---
fmt_q10() {
    local v=$1 whole frac
    whole=$(( v / 1024 ))
    frac=$(( ((v % 1024) * 100) / 1024 ))
    (( frac < 0 )) && frac=$(( -frac ))
    printf -v FMT "%d.%02d" "$whole" "$frac"
}

# --- Map Weight Value (-1500..+1500) to Cyan (Excitatory) / Slate / Red-Amber (Inhibitory) ---
weight_rgb() {
    local w=$1 v r g b
    v=$(( w ))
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

# --- Render Live Truecolor TUI Frame (Zero Subshells) ---
LOSS_HIST=()
MAX_LOSS=1
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

render() {
    local mode=$1 ep=$2 loss=$3 target=$4 noise=$5 status_msg=$6
    local buf="" row col idx h c k bar_len ep_str h_str

    fmt_q10 "$loss"
    printf -v ep_str '%2d/%d' "$ep" "$EPOCHS"
    if (( DEMO_MODE == 0 )); then
        buf+="\e[H"
    fi
    buf+="\e[1;38;2;0;212;255m STAGE 2 · BASH-OCR \e[0m\e[38;2;150;160;180m Pure-Bash 35→12→10 Neural Digit Recognizer (562 params)\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m Loss:\e[1;38;2;80;250;123m ${FMT} \e[0m"
    buf+="\e[38;2;120;130;150m Clean Acc:\e[1;38;2;0;212;255m ${ACC}/10 \e[0m"
    buf+="\e[38;2;120;130;150m Noise:\e[1;38;2;255;100;200m ${noise}px\e[0m\e[K\n\n"

    if (( LENS_H >= 0 )); then
        printf -v h_str '%02d' "$LENS_H"
        buf+=" \e[1;38;2;255;158;44mH${h_str} WEIGHTS\e[0m   \e[1;37mHIDDEN LAYER (12)\e[0m       \e[1;37mCLASS PROBABILITIES (0–9)\e[0m\e[K\n"
    elif (( PAINT_MODE == 1 )); then
        buf+=" \e[1;38;2;80;250;123mPAINT (5×7)\e[0m   \e[1;37mHIDDEN LAYER (12)\e[0m       \e[1;37mCLASS PROBABILITIES (0–9)\e[0m\e[K\n"
    else
        buf+=" \e[1;37mINPUT (5×7)\e[0m   \e[1;37mHIDDEN LAYER (12)\e[0m       \e[1;37mCLASS PROBABILITIES (0–9)\e[0m\e[K\n"
    fi

    for ((row = 0; row < 12; row++)); do
        buf+=" "
        # Column 1: 5x7 Pixel Grid or Receptive Field Lens (rows 0..6) + Badge (rows 8..10)
        if (( row < 7 )); then
            for ((col = 0; col < 5; col++)); do
                idx=$(( row * 5 + col ))
                if (( LENS_H >= 0 )); then
                    weight_rgb "${W1[LENS_H*IN + idx]}"
                    if (( CUR_X[idx] > 0 )); then
                        buf+="${W_RGB}\e[1;37m· \e[0m"
                    else
                        buf+="${W_RGB}  \e[0m"
                    fi
                elif (( PAINT_MODE == 1 && row == CUR_R && col == CUR_C )); then
                    if (( CUR_X[idx] > 0 )); then
                        buf+="\e[48;2;80;250;123m\e[1;30m[]\e[0m"
                    else
                        buf+="\e[48;2;255;255;255m\e[1;30m[]\e[0m"
                    fi
                elif (( NOISE_MASK[idx] == 1 )); then
                    if (( CUR_X[idx] > 0 )); then
                        buf+="\e[48;2;230;60;180m  \e[0m"
                    else
                        buf+="\e[48;2;95;30;80m  \e[0m"
                    fi
                elif (( CUR_X[idx] > 0 )); then
                    buf+="\e[48;2;0;212;255m  \e[0m"
                else
                    buf+="\e[48;2;30;36;48m  \e[0m"
                fi
            done
            buf+="    "
        elif (( row == 8 )); then
            if (( target >= 0 )); then
                buf+="\e[38;2;140;150;170mTarget:\e[1;37m  ${target}\e[0m    "
            else
                buf+="\e[38;2;140;150;170mCanvas:\e[1;38;2;80;250;123mFREE\e[0m   "
            fi
        elif (( row == 9 )); then
            if (( target < 0 )); then
                buf+="\e[38;2;140;150;170mPred:\e[1;38;2;0;212;255m    ${PRED} ★\e[0m  "
            elif (( PRED == target )); then
                buf+="\e[38;2;140;150;170mPred:\e[1;38;2;80;250;123m    ${PRED} ✓\e[0m  "
            else
                buf+="\e[38;2;140;150;170mPred:\e[1;38;2;255;85;85m    ${PRED} ✗\e[0m  "
            fi
        elif (( row == 10 )); then
            if (( LENS_H >= 0 )); then
                buf+="\e[38;2;0;212;255m■\e[38;2;120;130;150m+ \e[38;2;255;85;85m■\e[38;2;120;130;150m- wt     \e[0m"
            else
                buf+="\e[38;2;230;60;180m■\e[38;2;120;130;150m=noise       \e[0m"
            fi
        else
            buf+="              "
        fi

        # Column 2: 12 Hidden Neurons
        h=$row
        bar_len=$(( (H[h] * 10) / 1024 ))
        printf -v h_str '%02d' "$h"
        if (( LENS_H == h )); then
            buf+="\e[1;38;2;255;158;44mH${h_str}\e[0m ["
        else
            buf+="\e[38;2;150;160;180mH${h_str}\e[0m ["
        fi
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
                if (( target < 0 || PRED == target )); then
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

    # Auto-Scaled Full-History Loss Curve Sparkline
    buf+="\n \e[1;37mLOSS CURVE\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local bins=$(( n < 50 ? n : 50 ))
    for ((k = 0; k < bins; k++)); do
        local src=$(( n <= 50 ? k : (k * (n - 1)) / (bins - 1) ))
        local lv=${LOSS_HIST[src]}
        local idx=$(( (lv * 7) / MAX_LOSS ))
        (( idx > 7 )) && idx=7
        (( idx < 0 )) && idx=0
        buf+="${SPARK[idx]}"
    done
    buf+="\e[0m\e[K\n \e[38;2;140;150;170m${status_msg}\e[0m\e[K\n"

    printf '%b' "$buf"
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

# --- Either Load Saved Weights or Train from Scratch ---
ACC=0
last_loss=0
final_ep=0

if [[ -n "$LOAD_FILE" && -f "$LOAD_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$LOAD_FILE"
    eval_accuracy 0
    final_ep=$EPOCHS
else
    init_weights
    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        total_loss=0
        # Fisher-Yates shuffle digit order each epoch
        for ((i = 9; i > 0; i--)); do
            j=$(( RANDOM % (i + 1) ))
            tmp=${ORDER[i]}
            ORDER[i]=${ORDER[j]}
            ORDER[j]=$tmp
        done

        # Add 1-2px noise during early/mid training for robustness, polish clean at end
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
            if (( DEMO_MODE == 0 )); then
                disp_d=$(( epoch % 10 ))
                load_digit "$disp_d" "$train_noise"
                forward
                render "TRAIN" "$epoch" "$avg_loss" "$disp_d" "$train_noise" "Training 35→12→10 OCR with live pixel-noise augmentation..."
            fi
        fi
    done
fi

# --- Headless Demo Verification Mode ---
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
status="[0-9] Digit  [r] Rand  [+/-] Noise  [e] Paint Canvas  [v] Weight Lens  [s] Save  [q] Quit"

while true; do
    mode_tag="INFER"
    (( PAINT_MODE == 1 )) && mode_tag="PAINT"
    (( LENS_H >= 0 )) && mode_tag="LENS"
    render "$mode_tag" "$final_ep" "$last_loss" "$cur_digit" "$cur_noise" "$status"

    IFS= read -rsn1 key || break
    if [[ "$key" == $'\e' ]]; then
        IFS= read -rsn2 -t 0.05 seq || seq=""
        case "$seq" in
            "[A") key="w" ;;
            "[B") key="s" ;;
            "[C") key="d" ;;
            "[D") key="a" ;;
        esac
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
                ;;
            c|C)
                for ((i = 0; i < IN; i++)); do CUR_X[i]=-512; NOISE_MASK[i]=0; done
                cur_digit=-1
                forward
                ;;
            i|I)
                for ((i = 0; i < IN; i++)); do CUR_X[i]=$(( -CUR_X[i] )); NOISE_MASK[i]=0; done
                cur_digit=-1
                forward
                ;;
            [0-9])
                cur_digit=$key
                load_digit "$cur_digit" 0
                forward
                ;;
            e|E)
                PAINT_MODE=0
                status="[0-9] Digit  [r] Rand  [+/-] Noise  [e] Paint Canvas  [v] Weight Lens  [s] Save  [q] Quit"
                ;;
            v|V)
                LENS_H=$(( LENS_H + 1 ))
                (( LENS_H >= HID )) && LENS_H=-1
                ;;
            q|Q) break ;;
        esac
    else
        case "$key" in
            [0-9])
                cur_digit=$key
                load_digit "$cur_digit" "$cur_noise"
                forward
                status="Loaded digit ${cur_digit} with ${cur_noise}px noise. [e] Paint  [v] Weight Lens  [s] Save"
                ;;
            r|R)
                cur_digit=$(( RANDOM % 10 ))
                load_digit "$cur_digit" "$cur_noise"
                forward
                status="Random digit ${cur_digit} (${cur_noise}px noise). [0-9] Digit  [+/-] Noise  [e] Paint"
                ;;
            "+"|"=")
                (( cur_noise < 12 )) && (( cur_noise++ ))
                (( cur_digit < 0 )) && cur_digit=3
                load_digit "$cur_digit" "$cur_noise"
                forward
                status="Increased noise to ${cur_noise}px flips."
                ;;
            "-"|"_")
                (( cur_noise > 0 )) && (( cur_noise-- ))
                (( cur_digit < 0 )) && cur_digit=3
                load_digit "$cur_digit" "$cur_noise"
                forward
                status="Decreased noise to ${cur_noise}px flips."
                ;;
            e|E)
                PAINT_MODE=1
                LENS_H=-1
                status="PAINT MODE: [WASD/Arrows] Move  [Space] Toggle px  [c] Clear  [i] Invert  [0-9] Template  [e] Exit Paint"
                ;;
            v|V)
                LENS_H=$(( LENS_H + 1 ))
                if (( LENS_H >= HID )); then
                    LENS_H=-1
                    status="Receptive-Field Lens OFF. Showing input pixels."
                else
                    status="Weight Lens: inspecting hidden neuron H${LENS_H} (cyan=+wt, red=-wt). Press [v] for next."
                fi
                ;;
            s|S)
                declare -p W1 B1 W2 B2 > "$WEIGHTS_FILE"
                status="Saved 562 weights to ${WEIGHTS_FILE}! Reload with: $0 --load ${WEIGHTS_FILE}"
                ;;
            q|Q) break ;;
        esac
    fi
done
