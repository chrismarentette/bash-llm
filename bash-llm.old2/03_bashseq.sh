#!/usr/bin/env bash
# 03_bashseq.sh — Stage 3: Pure-Bash Elman RNN + BPTT Oscilloscope & Autoregressive Forecaster
# Introduces temporal memory (h_t = tanh(W_xh*x_t + W_hh*h_{t-1} + b_h)), scheduled sampling,
# and closed-loop autoregressive inference (feeding predictions back past the "NOW" horizon).
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
WAVE="sine"
DEMO_MODE=0
EPOCHS_OVERRIDE=0

while (( $# > 0 )); do
    case "$1" in
        --wave)   shift; WAVE="${1:-sine}" ;;
        --sine)   WAVE="sine" ;;
        --ecg|--heartbeat) WAVE="heartbeat" ;;
        --arp)    WAVE="arp" ;;
        --double) WAVE="double" ;;
        --epochs) shift; EPOCHS_OVERRIDE="${1:-240}" ;;
        --demo)   DEMO_MODE=1 ;;
        -h|--help)
            printf 'Usage: %s [--wave sine|heartbeat|arp|double] [--epochs N] [--demo]\n' "$0"
            exit 0
            ;;
    esac
    shift
done

# --- Fixed-Point & Architecture Constants (Q10: 1.0 = 1024) ---
S=1024
HID=6               # 6 recurrent neurons (unrolled dot products for 3x Bash speed!)
SEQ=16              # Sequence period (16 steps)
ROLLOUT=24          # Autoregressive future forecast steps
LR=920              # Learning rate in Q10 (~0.90)
EPOCHS=240
(( EPOCHS_OVERRIDE > 0 )) && EPOCHS=$EPOCHS_OVERRIDE
RENDER_EVERY=6

# --- Wave / Melody Datasets (16 steps in Q10: 100..924) ---
SIGNAL=()
WAVE_LABEL=""
IS_MELODY=0
NOTES=("C4" "D4" "E4" "F4" "G4" "A4" "B4" "C5")

load_wave() {
    local name=$1
    IS_MELODY=0
    case "$name" in
        sine)
            WAVE_LABEL="SINE WAVE (Phase Memory)"
            SIGNAL=(512 670 802 892 924 892 802 670 512 354 222 132 100 132 222 354)
            ;;
        heartbeat)
            WAVE_LABEL="HEARTBEAT ECG (Pulse Timing)"
            SIGNAL=(340 340 380 340 220 920 140 340 340 430 480 410 340 340 340 340)
            ;;
        arp)
            WAVE_LABEL="CHIPTUNE ARPEGGIO (Melody)"
            IS_MELODY=1
            # 16-step melodic arpeggio mapped to C4..C5 (120..904)
            SIGNAL=(120 344 568 792 904 792 568 344 120 456 680 904 680 456 232 568)
            ;;
        double)
            WAVE_LABEL="DOUBLE HARMONIC (Asymmetric)"
            SIGNAL=(512 780 860 720 512 410 470 540 512 340 160 120 260 440 480 460)
            ;;
        *)
            WAVE_LABEL="SINE WAVE (Phase Memory)"
            SIGNAL=(512 670 802 892 924 892 802 670 512 354 222 132 100 132 222 354)
            ;;
    esac
}

# --- Weights, Gradients, States ---
W_XH=() W_HH=() B_H=() W_HY=() B_Y=0
G_WXH=() G_WHH=() G_BH=() G_WHY=() G_BY=0
H_CUR=() H_HIST=() Y_HIST=()
DH_NEXT=() DH_CUR=()
LOSS_HIST=()
MAX_LOSS=1
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

init_weights() {
    local h p
    W_XH=() W_HH=() B_H=() W_HY=()
    for ((h = 0; h < HID; h++)); do
        W_XH[h]=$(( (RANDOM % 901) - 450 ))
        B_H[h]=$(( (RANDOM % 201) - 100 ))
        W_HY[h]=$(( (RANDOM % 901) - 450 ))
        for ((p = 0; p < HID; p++)); do
            W_HH[h*HID + p]=$(( (RANDOM % 561) - 280 ))
        done
    done
    B_Y=0
    LOSS_HIST=()
    MAX_LOSS=1
}

# --- Single RNN Step (Unrolled HID=6 for speed): updates H_CUR[] and sets Y_OUT ---
rnn_step() {
    local x_in=$(( $1 - 512 ))
    local h z az b
    local h0=${H_CUR[0]} h1=${H_CUR[1]} h2=${H_CUR[2]} h3=${H_CUR[3]} h4=${H_CUR[4]} h5=${H_CUR[5]}
    local -a hn=()

    for ((h = 0; h < 6; h++)); do
        b=$(( h * 6 ))
        z=$(( (W_XH[h]*x_in + W_HH[b]*h0 + W_HH[b+1]*h1 + W_HH[b+2]*h2 + W_HH[b+3]*h3 + W_HH[b+4]*h4 + W_HH[b+5]*h5) / S + B_H[h] ))
        az=$(( z < 0 ? -z : z ))
        hn[h]=$(( (z * S) / (S + az) ))
    done
    H_CUR=("${hn[@]}")
    z=$(( (W_HY[0]*hn[0] + W_HY[1]*hn[1] + W_HY[2]*hn[2] + W_HY[3]*hn[3] + W_HY[4]*hn[4] + W_HY[5]*hn[5]) / S + B_Y ))
    az=$(( z < 0 ? -z : z ))
    Y_OUT=$(( 512 + (z * 512) / (S + az) ))
}

# --- Train One BPTT Epoch with Optional Scheduled Sampling ---
# ss_pct: probability (0..100) of feeding own prediction Y_OUT instead of ground truth
train_epoch() {
    local ss_pct=$1 cur_lr=$2
    local t h p b x_in y_tgt err dy deriv_y deriv_h ah om dh_raw acc
    local total_loss=0

    for ((h = 0; h < 6; h++)); do
        H_CUR[h]=0
        G_WXH[h]=0
        G_BH[h]=0
        G_WHY[h]=0
        DH_NEXT[h]=0
        b=$(( h * 6 ))
        for ((p = 0; p < 6; p++)); do
            G_WHH[b + p]=0
        done
    done
    G_BY=0

    # Warmup hidden state for one full cycle so recurrent state starts on the attractor
    for ((t = 0; t < SEQ; t++)); do
        rnn_step "${SIGNAL[t]}"
    done

    local -a h_init=("${H_CUR[@]}")
    local -a x_seq=()
    local prev_pred=${SIGNAL[0]}

    # Forward unroll across T = SEQ steps
    for ((t = 0; t < SEQ; t++)); do
        if (( t > 0 && ss_pct > 0 && (RANDOM % 100) < ss_pct )); then
            x_in=$prev_pred
        else
            x_in=${SIGNAL[t]}
        fi
        x_seq[t]=$(( x_in - 512 ))
        rnn_step "$x_in"
        Y_HIST[t]=$Y_OUT
        prev_pred=$Y_OUT
        b=$(( t * 6 ))
        H_HIST[b]=${H_CUR[0]}; H_HIST[b+1]=${H_CUR[1]}; H_HIST[b+2]=${H_CUR[2]}
        H_HIST[b+3]=${H_CUR[3]}; H_HIST[b+4]=${H_CUR[4]}; H_HIST[b+5]=${H_CUR[5]}
        y_tgt=${SIGNAL[(t + 1) % SEQ]}
        err=$(( y_tgt - Y_OUT ))
        (( total_loss += (err * err) / S ))
    done

    # Backward Pass Through Time (t = SEQ-1 down to 0)
    for ((t = SEQ - 1; t >= 0; t--)); do
        y_tgt=${SIGNAL[(t + 1) % SEQ]}
        err=$(( y_tgt - Y_HIST[t] ))
        deriv_y=$(( (Y_HIST[t] * (S - Y_HIST[t])) / S + 24 ))
        dy=$(( (err * deriv_y) / S ))

        (( G_BY += dy ))
        b=$(( t * 6 ))
        for ((h = 0; h < 6; h++)); do
            local hv=${H_HIST[b + h]}
            (( G_WHY[h] += (dy * hv) / S ))
            dh_raw=$(( (dy * W_HY[h]) / S + DH_NEXT[h] ))
            ah=$(( hv < 0 ? -hv : hv ))
            om=$(( S - ah ))
            deriv_h=$(( (om * om) / S + 28 ))
            dh_raw=$(( (dh_raw * deriv_h) / S ))
            (( dh_raw > 1400 )) && dh_raw=1400
            (( dh_raw < -1400 )) && dh_raw=-1400
            DH_CUR[h]=$dh_raw
            (( G_BH[h] += dh_raw ))
            (( G_WXH[h] += (dh_raw * x_seq[t]) / S ))
        done

        local hp0 hp1 hp2 hp3 hp4 hp5
        if (( t > 0 )); then
            local pb=$(( (t - 1) * 6 ))
            hp0=${H_HIST[pb]}; hp1=${H_HIST[pb+1]}; hp2=${H_HIST[pb+2]}
            hp3=${H_HIST[pb+3]}; hp4=${H_HIST[pb+4]}; hp5=${H_HIST[pb+5]}
        else
            hp0=${h_init[0]}; hp1=${h_init[1]}; hp2=${h_init[2]}
            hp3=${h_init[3]}; hp4=${h_init[4]}; hp5=${h_init[5]}
        fi

        local d0=${DH_CUR[0]} d1=${DH_CUR[1]} d2=${DH_CUR[2]} d3=${DH_CUR[3]} d4=${DH_CUR[4]} d5=${DH_CUR[5]}
        for ((h = 0; h < 6; h++)); do
            local wb=$(( h * 6 )) dhv=${DH_CUR[h]}
            (( G_WHH[wb]   += (dhv * hp0) / S ))
            (( G_WHH[wb+1] += (dhv * hp1) / S ))
            (( G_WHH[wb+2] += (dhv * hp2) / S ))
            (( G_WHH[wb+3] += (dhv * hp3) / S ))
            (( G_WHH[wb+4] += (dhv * hp4) / S ))
            (( G_WHH[wb+5] += (dhv * hp5) / S ))
        done

        # Backprop DH_NEXT[p] = sum_h DH_CUR[h] * W_HH[h*6 + p] / S (unrolled)
        for ((p = 0; p < 6; p++)); do
            acc=$(( (d0*W_HH[p] + d1*W_HH[6+p] + d2*W_HH[12+p] + d3*W_HH[18+p] + d4*W_HH[24+p] + d5*W_HH[30+p]) / S ))
            (( acc > 1400 )) && acc=1400
            (( acc < -1400 )) && acc=-1400
            DH_NEXT[p]=$acc
        done
    done

    # SGD Parameter Update (normalized by 2 steps for crisp convergence)
    (( B_Y += (cur_lr * G_BY) / (S * 2) ))
    for ((h = 0; h < 6; h++)); do
        (( W_HY[h] += (cur_lr * G_WHY[h]) / (S * 2) ))
        (( B_H[h]  += (cur_lr * G_BH[h])  / (S * 2) ))
        (( W_XH[h] += (cur_lr * G_WXH[h]) / (S * 2) ))
        b=$(( h * 6 ))
        for ((p = 0; p < 6; p++)); do
            (( W_HH[b + p] += (cur_lr * G_WHH[b + p]) / (S * 2) ))
            (( W_HH[b + p] > 4096 )) && W_HH[b + p]=4096
            (( W_HH[b + p] < -4096 )) && W_HH[b + p]=-4096
        done
    done

    EPOCH_LOSS=$(( total_loss / SEQ ))
}

# --- Generate Aligned Context + Free-Running Autoregressive Rollout ---
CTX_TRUE=() CTX_PRED=() ROLL_TRUE=() ROLL_PRED=()
RIBBON_H=()
PHASE_SHIFT=0
SHOCK_VAL=0

run_rollout() {
    local t h idx val pred_in
    CTX_TRUE=() CTX_PRED=() ROLL_TRUE=() ROLL_PRED=() RIBBON_H=()
    for ((h = 0; h < 6; h++)); do H_CUR[h]=0; done

    # Warmup one cycle before PHASE_SHIFT; Y_OUT at end predicts SIGNAL[PHASE_SHIFT]
    for ((t = 0; t < SEQ; t++)); do
        idx=$(( (PHASE_SHIFT + t) % SEQ ))
        rnn_step "${SIGNAL[idx]}"
    done

    # 16 steps of Teacher-Forced Context (CTX_PRED[t] = prediction MADE FOR step t)
    for ((t = 0; t < SEQ; t++)); do
        idx=$(( (PHASE_SHIFT + t) % SEQ ))
        val=${SIGNAL[idx]}
        CTX_TRUE[t]=$val
        CTX_PRED[t]=$Y_OUT
        rnn_step "$val"
        for ((h = 0; h < 6; h++)); do
            RIBBON_H[t*6 + h]=${H_CUR[h]}
        done
    done

    # 24 steps of Free-Running Autoregressive Inference (feeds own output back!)
    pred_in=$Y_OUT
    if (( SHOCK_VAL != 0 )); then
        (( pred_in += SHOCK_VAL ))
        (( pred_in < 0 )) && pred_in=0
        (( pred_in > 1024 )) && pred_in=1024
    fi

    ROLLOUT_ERR=0
    for ((t = 0; t < ROLLOUT; t++)); do
        idx=$(( (PHASE_SHIFT + SEQ + t) % SEQ ))
        ROLL_TRUE[t]=${SIGNAL[idx]}
        ROLL_PRED[t]=$pred_in
        local diff=$(( ROLL_TRUE[t] - pred_in ))
        (( diff < 0 )) && diff=$(( -diff ))
        (( ROLLOUT_ERR += diff ))

        rnn_step "$pred_in"
        for ((h = 0; h < 6; h++)); do
            RIBBON_H[(SEQ + t)*6 + h]=${H_CUR[h]}
        done
        pred_in=$Y_OUT
    done
    ROLLOUT_MAE=$(( ROLLOUT_ERR / ROLLOUT ))
}

# --- Format Q10 Integer as 0.XX (Zero Subshells) ---
fmt_q10() {
    local v=$1 sign="" av whole frac
    if (( v < 0 )); then sign="-"; av=$(( -v )); else av=$v; fi
    whole=$(( av / 1024 ))
    frac=$(( ((av % 1024) * 100) / 1024 ))
    printf -v FMT "%s%d.%02d" "$sign" "$whole" "$frac"
}

# --- Map Hidden State (-1024..+1024) to 24-bit Cyan -> Slate -> Amber ---
state_rgb() {
    local v=$1 r g b
    (( v > 1024 )) && v=1024
    (( v < -1024 )) && v=-1024
    if (( v < 0 )); then
        local t=$(( -v ))
        r=$(( 28 - (28 * t) / 1024 ))
        g=$(( 34 + (178 * t) / 1024 ))
        b=$(( 46 + (209 * t) / 1024 ))
    else
        r=$(( 28 + (227 * v) / 1024 ))
        g=$(( 34 + (124 * v) / 1024 ))
        b=$(( 46 - (10 * v) / 1024 ))
    fi
    ST_RGB="\e[48;2;${r};${g};${b}m"
}

# --- Render Live Dual-Trace Oscilloscope & Hidden-State Memory Ribbon ---
render() {
    local mode=$1 ep=$2 loss=$3 status_msg=$4
    local buf="" row col t h ep_str mae_str shock_str total_cols=$(( SEQ + ROLLOUT ))
    local -a tr_row=() pr_row=()

    for ((col = 0; col < total_cols; col++)); do
        local tv pv
        if (( col < SEQ )); then
            tv=${CTX_TRUE[col]}
            pv=${CTX_PRED[col]}
        else
            tv=${ROLL_TRUE[col - SEQ]}
            pv=${ROLL_PRED[col - SEQ]}
        fi
        tr_row[col]=$(( 9 - (tv * 9 + 512) / 1024 ))
        pr_row[col]=$(( 9 - (pv * 9 + 512) / 1024 ))
        (( tr_row[col] < 0 )) && tr_row[col]=0
        (( tr_row[col] > 9 )) && tr_row[col]=9
        (( pr_row[col] < 0 )) && pr_row[col]=0
        (( pr_row[col] > 9 )) && pr_row[col]=9
    done

    fmt_q10 "$loss"; local loss_str=$FMT
    fmt_q10 "$ROLLOUT_MAE"; mae_str=$FMT
    fmt_q10 "$SHOCK_VAL"; shock_str=$FMT
    printf -v ep_str '%3d/%d' "$ep" "$EPOCHS"

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 3 · BASH-SEQ \e[0m\e[38;2;150;160;180m Elman RNN + BPTT (1→6→1, 55 params) · \e[1;38;2;255;158;44m${WAVE_LABEL}\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m Loss:\e[1;38;2;80;250;123m ${loss_str} \e[0m"
    buf+="\e[38;2;120;130;150m Rollout MAE:\e[1;38;2;0;212;255m ${mae_str} \e[0m"
    buf+="\e[38;2;120;130;150m Shock:\e[1;38;2;255;100;200m ${shock_str}\e[0m\e[K\n\n"

    buf+="    \e[1;38;2;0;212;255mTEACHER-FORCED (16)\e[0m \e[1;37m│\e[0m \e[1;38;2;255;158;44mAUTOREGRESSIVE DREAM (24 STEPS FREE-RUN)\e[0m\e[K\n"

    for ((row = 0; row < 10; row++)); do
        if (( IS_MELODY == 1 && row >= 1 && row <= 8 )); then
            buf+=" \e[38;2;140;150;170m${NOTES[8 - row]}\e[0m "
        else
            local lbl=$(( (9 - row) * 11 ))
            local lbl_s
            printf -v lbl_s '%2d' "$lbl"
            buf+=" \e[38;2;90;100;120m${lbl_s}\e[0m "
        fi

        for ((col = 0; col < total_cols; col++)); do
            if (( col == SEQ )); then
                buf+="\e[1;38;2;255;100;200m│\e[0m"
            fi
            local is_t=$(( tr_row[col] == row ? 1 : 0 ))
            local is_p=$(( pr_row[col] == row ? 1 : 0 ))
            if (( col < SEQ )); then
                if (( is_t && is_p )); then
                    buf+="\e[1;38;2;80;250;123m◆\e[0m"
                elif (( is_t )); then
                    buf+="\e[1;38;2;0;212;255m●\e[0m"
                elif (( is_p )); then
                    buf+="\e[38;2;80;250;123m◦\e[0m"
                else
                    buf+="\e[38;2;40;46;60m·\e[0m"
                fi
            else
                if (( is_t && is_p )); then
                    buf+="\e[1;38;2;255;210;60m★\e[0m"
                elif (( is_p )); then
                    buf+="\e[1;38;2;255;158;44m●\e[0m"
                elif (( is_t )); then
                    buf+="\e[38;2;0;130;170m∘\e[0m"
                else
                    buf+="\e[38;2;35;40;54m·\e[0m"
                fi
            fi
        done
        buf+="\e[K\n"
    done

    buf+="    \e[38;2;0;212;255m●\e[38;2;120;130;150m True  \e[38;2;80;250;123m◆\e[38;2;120;130;150m Fit  \e[38;2;255;158;44m●\e[38;2;120;130;150m Self-Fed Rollout  \e[38;2;255;210;60m★\e[38;2;120;130;150m Exact Forecast  \e[38;2;255;100;200m│\e[38;2;120;130;150m NOW\e[0m\e[K\n\n"

    buf+=" \e[1;37mRECURRENT MEMORY RIBBON (h0..h5 over 40 steps: \e[38;2;0;212;255m-1\e[37m → \e[38;2;255;158;44m+1\e[37m)\e[0m\e[K\n"
    for ((h = 0; h < 6; h++)); do
        buf+=" \e[38;2;140;150;170mh${h}\e[0m "
        for ((col = 0; col < total_cols; col++)); do
            if (( col == SEQ )); then buf+="\e[38;2;255;100;200m│\e[0m"; fi
            state_rgb "${RIBBON_H[col*6 + h]}"
            buf+="${ST_RGB} \e[0m"
        done
        buf+="\e[K\n"
    done

    buf+="\n \e[1;37mLOSS CURVE\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local bins=$(( n < 44 ? n : 44 ))
    for ((t = 0; t < bins; t++)); do
        local src=$(( n <= 44 ? t : (t * (n - 1)) / (bins - 1) ))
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

# --- Full Training Routine (Teacher-Forcing -> Scheduled Sampling Curriculum) ---
train_model() {
    local epoch ss_pct cur_lr
    init_weights
    LAST_LOSS=0
    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        # Curriculum: pure teacher forcing first 50%, then ramp scheduled sampling up to 50%
        if (( epoch <= EPOCHS / 2 )); then
            ss_pct=0
            cur_lr=$LR
        else
            ss_pct=$(( ((epoch - EPOCHS / 2) * 55) / (EPOCHS / 2) ))
            cur_lr=$(( (LR * 75) / 100 ))
        fi
        train_epoch "$ss_pct" "$cur_lr"
        LAST_LOSS=$EPOCH_LOSS
        if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
            LOSS_HIST+=("$EPOCH_LOSS")
            (( EPOCH_LOSS > MAX_LOSS )) && MAX_LOSS=$EPOCH_LOSS
            if (( DEMO_MODE == 0 )); then
                run_rollout
                render "TRAIN" "$epoch" "$EPOCH_LOSS" "BPTT + Scheduled Sampling (${ss_pct}% self-fed) on ${WAVE_LABEL}..."
            fi
        fi
    done
    run_rollout
}

# --- Main ---
load_wave "$WAVE"
train_model

if (( DEMO_MODE == 1 )); then
    render "DEMO" "$EPOCHS" "$LAST_LOSS" "Demo complete (${WAVE}: 24-step free-run MAE=${ROLLOUT_MAE}/1024)."
    exit 0
fi

STATUS="[</>] Shift Phase  [+/-] Impulse Shock  [0] Clear Shock  [1-4] Wave  [r] Retrain  [q] Quit"
while true; do
    run_rollout
    render "DREAM" "$EPOCHS" "$LAST_LOSS" "$STATUS"
    IFS= read -rsn1 key || break
    if [[ "$key" == $'\e' ]]; then
        IFS= read -rsn2 -t 0.05 seq || seq=""
        case "$seq" in
            "[C") key=">" ;;
            "[D") key="<" ;;
            "[A") key="+" ;;
            "[B") key="-" ;;
        esac
    fi
    case "$key" in
        ">"|".") PHASE_SHIFT=$(( (PHASE_SHIFT + 1) % SEQ )) ;;
        "<"|",") PHASE_SHIFT=$(( (PHASE_SHIFT + SEQ - 1) % SEQ )) ;;
        "+"|"=") (( SHOCK_VAL < 512 )) && (( SHOCK_VAL += 64 )) ;;
        "-"|"_") (( SHOCK_VAL > -512 )) && (( SHOCK_VAL -= 64 )) ;;
        0)       SHOCK_VAL=0 ;;
        1) WAVE="sine";      SHOCK_VAL=0; PHASE_SHIFT=0; load_wave "$WAVE"; train_model ;;
        2) WAVE="heartbeat"; SHOCK_VAL=0; PHASE_SHIFT=0; load_wave "$WAVE"; train_model ;;
        3) WAVE="arp";       SHOCK_VAL=0; PHASE_SHIFT=0; load_wave "$WAVE"; train_model ;;
        4) WAVE="double";    SHOCK_VAL=0; PHASE_SHIFT=0; load_wave "$WAVE"; train_model ;;
        r|R) SHOCK_VAL=0; train_model ;;
        q|Q) break ;;
    esac
done
