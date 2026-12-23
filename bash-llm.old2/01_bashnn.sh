#!/usr/bin/env bash
# 01_bashnn.sh — Stage 1: Pure-Bash Visualized MLP (2→6→1, Q10 Fixed-Point)
# Progressive upgrade of bashnn.sh:
#   - Zero external deps, zero subshells in hot/render loops (uses printf -v)
#   - Auto-scaled MAX_LOSS sparkline so full descent stays visible
#   - 4 switchable 2D datasets: XOR, Circle, Diagonal, Stripes (--xor|--circle|--diag|--stripes)
#   - Interactive post-training 2D probe cursor (WASD/arrows) to inspect live hidden neurons
#   - Headless verification mode (--demo)

set -u

# --- CLI Options ---
DATASET="xor"
DEMO_MODE=0
EPOCHS_OVERRIDE=0
while (( $# > 0 )); do
    case "$1" in
        --xor)     DATASET="xor" ;;
        --circle)  DATASET="circle" ;;
        --diag)    DATASET="diag" ;;
        --stripes) DATASET="stripes" ;;
        --epochs)  shift; EPOCHS_OVERRIDE="${1:-320}" ;;
        --demo)    DEMO_MODE=1 ;;
        -h|--help)
            printf 'Usage: %s [--xor|--circle|--diag|--stripes] [--epochs N] [--demo]\n' "$0"
            exit 0
            ;;
    esac
    shift
done

# --- Fixed-Point & Architecture Constants (Q10: 1.0 = 1024) ---
S=1024
HID=6
LR=2048            # Learning rate = 2.0 in Q10
EPOCHS=320
RENDER_EVERY=4

# Global dataset arrays
X0=() X1=() YT=()
N_SAMPLES=0
DS_LABEL=""

load_dataset() {
    local name=$1
    X0=() X1=() YT=()
    case "$name" in
        xor)
            DS_LABEL="XOR"
            X0=(-1024 -1024  1024  1024)
            X1=(-1024  1024 -1024  1024)
            YT=(    0  1024  1024     0)
            LR=2048
            EPOCHS=320
            RENDER_EVERY=4
            ;;
        circle)
            DS_LABEL="CIRCLE"
            # Inner ring = 1, outer ring = 0 (12 points)
            X0=(   0  320 -320    0  240 -240  -960  960    0    0 -780  780)
            X1=(   0    0    0  320 -240  240     0    0 -960  960 -780  780)
            YT=(1024 1024 1024 1024 1024 1024     0    0    0    0    0    0)
            LR=1536
            EPOCHS=260
            RENDER_EVERY=4
            ;;
        diag)
            DS_LABEL="DIAGONAL BAND"
            # Band along y = x is 1, far corners are 0
            X0=(-900 -300  300  900 -900 -500  500  900)
            X1=(-900 -300  300  900  900  850 -850 -900)
            YT=(1024 1024 1024 1024    0    0    0    0)
            LR=1792
            EPOCHS=280
            RENDER_EVERY=4
            ;;
        stripes)
            DS_LABEL="3-STRIPE PARITY"
            # Vertical stripes: left=0, middle=1, right=0
            X0=(-920 -920 -920    0    0    0  920  920  920)
            X1=(-700    0  700 -700    0  700 -700    0  700)
            YT=(   0    0    0 1024 1024 1024    0    0    0)
            LR=1792
            EPOCHS=260
            RENDER_EVERY=4
            ;;
    esac
    if (( EPOCHS_OVERRIDE > 0 )); then
        EPOCHS=$EPOCHS_OVERRIDE
    fi
    N_SAMPLES=${#X0[@]}
}

# --- Weights & Biases ---
W1=() B1=() W2=() H=() DH=()
B2=0
LOSS_HIST=()
MAX_LOSS=1
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

init_weights() {
    local h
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
    LOSS_HIST=()
    MAX_LOSS=1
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

# --- Fast Integer Elliot Sigmoid: 0.5 + 0.5 * z / (1 + |z|) in Q10 ---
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

# --- Map Q10 (0..1024) to 24-bit RGB Cyan -> Slate -> Amber ---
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

# --- Format Q10 integer as [-]X.XX (zero subshells) ---
fmt_q10() {
    local v=$1 sign="" av whole frac
    if (( v < 0 )); then
        sign="-"
        av=$(( -v ))
    else
        av=$v
    fi
    whole=$(( av / 1024 ))
    frac=$(( ((av % 1024) * 100) / 1024 ))
    printf -v FMT "%s%d.%02d" "$sign" "$whole" "$frac"
}

# --- Evaluate Accuracy on Current Dataset ---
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

# --- Render Full TUI Frame (Zero Subshells, Single Buffered Write) ---
PROBE_ROW=-1
PROBE_COL=-1

render() {
    local mode=$1 ep=$2 loss=$3 status_msg=$4
    local buf="" row col gx gy h bar_len k
    local ep_str w2_str probe_x probe_y probe_out probe_str px_str py_str
    local -a preds=() pt_row=() pt_col=()

    # Pre-evaluate samples and map them to grid cells (12x16)
    for ((k = 0; k < N_SAMPLES; k++)); do
        forward "${X0[k]}" "${X1[k]}"
        preds[k]=$OUT
        pt_col[k]=$(( ((X0[k] + 1024) * 15 + 1024) / 2048 ))
        pt_row[k]=$(( ((1024 - X1[k]) * 11 + 1024) / 2048 ))
    done

    # Evaluate probe point (either interactive cursor or sample 0)
    if (( PROBE_ROW >= 0 && PROBE_COL >= 0 )); then
        probe_x=$(( -1024 + (PROBE_COL * 2048) / 15 ))
        probe_y=$(( 1024 - (PROBE_ROW * 2048) / 11 ))
    else
        probe_x=${X0[1]:-1024}
        probe_y=${X1[1]:--1024}
    fi
    forward "$probe_x" "$probe_y"
    probe_out=$OUT
    local -a probe_h=("${H[@]}")

    fmt_q10 "$loss"
    printf -v ep_str '%3d/%d' "$ep" "$EPOCHS"
    if (( DEMO_MODE == 0 )); then
        buf+="\e[H"
    fi
    buf+="\e[1;38;2;0;212;255m STAGE 1 · BASH-NN \e[0m\e[38;2;150;160;180m Pure-Bash 2→6→1 MLP · Dataset: \e[1;38;2;255;158;44m${DS_LABEL}\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m Loss:\e[1;38;2;80;250;123m ${FMT} \e[0m"
    buf+="\e[38;2;120;130;150m Acc:\e[1;38;2;0;212;255m ${ACC}/${N_SAMPLES} \e[0m"
    buf+="\e[38;2;120;130;150m Params:\e[37m 25 (Q10)\e[0m\e[K\n\n"

    buf+=" \e[1;37mDECISION BOUNDARY (12×16)\e[0m         \e[1;37mHIDDEN NEURONS AT PROBE\e[0m\e[K\n"

    for ((row = 0; row < 12; row++)); do
        gy=$(( 1024 - (row * 2048) / 11 ))
        buf+=" "
        for ((col = 0; col < 16; col++)); do
            gx=$(( -1024 + (col * 2048) / 15 ))
            forward "$gx" "$gy"
            color_cell "$OUT"
            # Check probe cursor or dataset marker
            if (( row == PROBE_ROW && col == PROBE_COL )); then
                buf+="\e[48;2;255;255;255m\e[1;30m┼ \e[0m"
            else
                local marker=""
                for ((k = 0; k < N_SAMPLES; k++)); do
                    if (( pt_row[k] == row && pt_col[k] == col )); then
                        if (( YT[k] > 512 )); then
                            marker="\e[1;37m1 "
                        else
                            marker="\e[1;30m0 "
                        fi
                        break
                    fi
                done
                if [[ -n "$marker" ]]; then
                    buf+="${CELL_RGB}${marker}\e[0m"
                else
                    buf+="${CELL_RGB}  \e[0m"
                fi
            fi
        done

        # Right-hand panel
        buf+="  "
        if (( row < HID )); then
            h=$row
            bar_len=$(( (probe_h[h] * 12) / 1024 ))
            local w_sign="\e[38;2;80;250;123m+\e[0m"
            (( W2[h] < 0 )) && w_sign="\e[38;2;255;85;85m-\e[0m"
            printf -v w2_str '%4d' "${W2[h]#-}"
            buf+="\e[38;2;160;170;190mH${h}\e[0m ["
            for ((k = 0; k < 12; k++)); do
                if (( k < bar_len )); then
                    buf+="\e[38;2;255;158;44m█\e[0m"
                else
                    buf+="\e[38;2;55;60;75m░\e[0m"
                fi
            done
            buf+="] w2:${w_sign}${w2_str}"
        elif (( row == 6 )); then
            fmt_q10 "$probe_x"; px_str=$FMT
            fmt_q10 "$probe_y"; py_str=$FMT
            fmt_q10 "$probe_out"; probe_str=$FMT
            buf+="\e[1;37mPROBE\e[0m (${px_str}, ${py_str}) → \e[1;38;2;255;158;44m${probe_str}\e[0m"
        elif (( row == 7 )); then
            buf+="\e[1;37mSAMPLE PREDICTIONS\e[0m"
        elif (( row >= 8 && row <= 11 )); then
            k=$(( row - 8 ))
            if (( k < N_SAMPLES )); then
                fmt_q10 "${preds[k]}"
                local p_str=$FMT
                fmt_q10 "${X0[k]}"; px_str=$FMT
                fmt_q10 "${X1[k]}"; py_str=$FMT
                local tgt=$(( YT[k] > 512 ? 1 : 0 ))
                local ok="\e[38;2;255;85;85m✗\e[0m"
                if (( (tgt == 1 && preds[k] > 600) || (tgt == 0 && preds[k] < 424) )); then
                    ok="\e[38;2;80;250;123m✓\e[0m"
                fi
                buf+="(${px_str},${py_str})→\e[1;37m${p_str}\e[0m (t:${tgt}) ${ok}"
            fi
        fi
        buf+="\e[K\n"
    done

    # Auto-Scaled Full-History Loss Sparkline (50 cols across entire run)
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

# --- Train Full Run ---
train_model() {
    local epoch total_loss s x0 x1 yt err d_out h t avg_loss
    init_weights
    ACC=0
    LAST_LOSS=0
    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        total_loss=0
        for ((s = 0; s < N_SAMPLES; s++)); do
            x0=${X0[s]}
            x1=${X1[s]}
            yt=${YT[s]}

            forward "$x0" "$x1"
            err=$(( yt - OUT ))
            (( total_loss += (err * err) / S ))

            d_out=$(( (err * ( (OUT * (S - OUT)) / S + 12 )) / S ))
            for ((h = 0; h < HID; h++)); do
                t=$(( (d_out * W2[h]) / S ))
                DH[h]=$(( (t * ( (H[h] * (S - H[h])) / S + 12 )) / S ))
            done

            (( B2 += (LR * d_out) / S ))
            for ((h = 0; h < HID; h++)); do
                (( W2[h]     += (LR * d_out * H[h]) / (S * S) ))
                (( B1[h]     += (LR * DH[h]) / S ))
                (( W1[h*2]   += (LR * DH[h] * x0) / (S * S) ))
                (( W1[h*2+1] += (LR * DH[h] * x1) / (S * S) ))
            done
        done

        avg_loss=$(( total_loss / N_SAMPLES ))
        LAST_LOSS=$avg_loss
        if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
            LOSS_HIST+=("$avg_loss")
            (( avg_loss > MAX_LOSS )) && MAX_LOSS=$avg_loss
            eval_acc
            if (( DEMO_MODE == 0 )); then
                render "TRAIN" "$epoch" "$avg_loss" "Training ${DS_LABEL} with Q10 Elliot sigmoid + SGD..."
            fi
        fi
    done
}

# --- Main Execution ---
load_dataset "$DATASET"
train_model

if (( DEMO_MODE == 1 )); then
    PROBE_ROW=5
    PROBE_COL=7
    render "DEMO" "$EPOCHS" "$LAST_LOSS" "Demo snapshot complete (${DS_LABEL}: Acc ${ACC}/${N_SAMPLES})."
    exit 0
fi

# --- Interactive 2D Boundary Explorer ---
PROBE_ROW=5
PROBE_COL=7
STATUS="[WASD/Arrows] Move Probe  [1-4] Dataset (XOR/Circle/Diag/Stripes)  [r] Retrain  [q] Quit"

while true; do
    render "PROBE" "$EPOCHS" "$LAST_LOSS" "$STATUS"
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
    case "$key" in
        w|W) (( PROBE_ROW > 0  )) && (( PROBE_ROW-- )) ;;
        s|S) (( PROBE_ROW < 11 )) && (( PROBE_ROW++ )) ;;
        a|A) (( PROBE_COL > 0  )) && (( PROBE_COL-- )) ;;
        d|D) (( PROBE_COL < 15 )) && (( PROBE_COL++ )) ;;
        1) DATASET="xor";     load_dataset "$DATASET"; PROBE_ROW=-1; train_model; PROBE_ROW=5; PROBE_COL=7 ;;
        2) DATASET="circle";  load_dataset "$DATASET"; PROBE_ROW=-1; train_model; PROBE_ROW=5; PROBE_COL=7 ;;
        3) DATASET="diag";    load_dataset "$DATASET"; PROBE_ROW=-1; train_model; PROBE_ROW=5; PROBE_COL=7 ;;
        4) DATASET="stripes"; load_dataset "$DATASET"; PROBE_ROW=-1; train_model; PROBE_ROW=5; PROBE_COL=7 ;;
        r|R) PROBE_ROW=-1; train_model; PROBE_ROW=5; PROBE_COL=7 ;;
        q|Q) break ;;
    esac
done
