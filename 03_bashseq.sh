#!/usr/bin/env bash
# 03_bashseq.sh — Stage 3 (Desktop Textbook Edition): Pure-Bash Elman RNN + BPTT Forecaster
# Ideal terminal size: 128+ columns × 42+ rows.
# Features:
#   - Wide 12×48 dual-trace oscilloscope (16 Teacher-Forced │ 32 Free-Running Autoregressive Dream)
#   - Textbook directional recurrent loop diagram (x_t + h_{t-1} → W_hh → tanh → h_t → ŷ_{t+1} & BPTT)
#   - Side-by-side 6×48 Recurrent Memory Ribbon AND live 6×6 Numeric Weight Matrix W_hh + W_xh + W_hy
#   - Rolling 5-line Plain-English Narrator Log + deliberate pacing (--pace/--slow/--fast/--step)
#   - Interactive Phase Shift (</>), Impulse Shock (+/-), 4 waves (sine/heartbeat/arp/double), & [?] Manual
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
WAVE="sine"
DEMO_MODE=0
STEP_MODE=0
PACE="0.06"
EPOCHS_OVERRIDE=0

print_manual() {
    cat <<'EOF'
================================================================================
 STAGE 3 MANUAL · BASH-SEQ (1→6→1 Elman RNN + BPTT in Pure Bash)
================================================================================

1. WHAT THIS PROGRAM IS (IN PLAIN ENGLISH)
   Real-world analog: a live telemetry / ECG heartbeat / musical sequence
   predictor. Unlike Stages 1–2 (which have zero memory), a 1D signal is
   ambiguous from a single reading alone — e.g., a sine wave at 0.50 could be
   rising OR falling. This Elman Recurrent Neural Network keeps a 6-number
   internal "memory vector" h_t that feeds back into itself on every step:
       h_t = tanh( W_xh · x_t  +  W_hh · h_{t-1}  +  b_h )
       ŷ_{t+1} = σ( W_hy · h_t  +  b_y )
   After seeing 16 true readings (left of │ NOW), we cut off the real input and
   feed the network's OWN prediction back into itself for 32 steps ("free-running
   autoregressive dream"). To keep that self-fed loop stable, the second half of
   training uses Scheduled Sampling (mixing its own predictions into training).

2. HOW TO READ THE SCREEN (IDEAL TERMINAL: 128+ cols × 42+ rows)
   • UPPER LEFT — WIDE DUAL-TRACE OSCILLOSCOPE (12 rows × 48 steps):
     Left of magenta │ NOW (16 steps): Teacher-Forced context.
       Cyan ● = True value | Green ◆ = RNN matched true value | ◦ = RNN guess
     Right of │ NOW (32 steps): Autonomous Free-Running Dream (no ground truth!).
       Amber ● = RNN self-fed forecast | Gold ★ = exact match | Faint ∘ = true ref
   • UPPER RIGHT — DIRECTIONAL RECURRENT LOOP TREE:
     Shows the forward recurrence loop, BPTT backward gradient path, and the
     live numeric calculation at the │ NOW transition boundary.
   • MIDDLE LEFT — 6×48 RECURRENT MEMORY RIBBON (h0..h5):
     Color strip of all 6 memory neurons over time (Cyan = -1.0, Amber = +1.0).
     Watch them form out-of-phase waves — an internal clock encoding velocity!
   • MIDDLE RIGHT — LIVE 6×6 NUMERIC MATRIX W_hh + W_xh + W_hy:
     Every recurrent weight updating live in decimal (Green = +, Coral = -).
   • BOTTOM — ERROR CURVE & 5-LINE PLAIN-ENGLISH NARRATOR LOG.

3. INTERACTIVE CONTROLS
   [<] / [>] or Left/Right   Shift starting phase along the waveform
   [+] / [-] or Up/Down      Inject a positive or negative impulse shock right
                             at │ NOW and watch the autonomous dream respond!
   [0]                       Clear impulse shock back to 0.00
   [1] [2] [3] [4]           Switch wave (1:Sine, 2:Heartbeat ECG, 3:Arpeggio, 4:Double)
   [f] / [g]                 Faster (0.02s) / Slower (0.18s) training pace
   [r]                       Retrain from fresh random weights
   [?]                       Toggle this plain-language guide inside the TUI
   [q]                       Quit cleanly

4. CLI FLAGS
   --wave sine|heartbeat|arp|double   Choose waveform/melody
   --pace SEC | --slow | --fast       Control animation frame delay
   --step                             Pause every rendered epoch (Space to step)
   --epochs N                         Override training epochs (default: 240)
   --demo                             Headless training + snapshot (no TUI)
   --manual                           Print this guide and exit

5. HONEST NOTES & LIMITATIONS
   • Sharp single-step spikes (like the ECG QRS spike) are much harder for a
     55-parameter vanilla Elman RNN to sustain autonomously than smooth waves;
     without LSTM/GRU gates, sharp pulses tend to soften over long free-runs.
   • Elliot tanh (z/(1+|z|)) is a fast rational approximation of true tanh(z).
================================================================================
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --wave)   shift; WAVE="${1:-sine}" ;;
        --sine)   WAVE="sine" ;;
        --ecg|--heartbeat) WAVE="heartbeat" ;;
        --arp)    WAVE="arp" ;;
        --double) WAVE="double" ;;
        --pace)   shift; PACE="${1:-0.06}" ;;
        --slow)   PACE="0.18" ;;
        --fast)   PACE="0" ;;
        --step)   STEP_MODE=1; PACE="0" ;;
        --epochs) shift; EPOCHS_OVERRIDE="${1:-240}" ;;
        --demo)   DEMO_MODE=1; PACE="0" ;;
        --manual|-h|--help) print_manual; exit 0 ;;
    esac
    shift
done

# --- Fixed-Point & Architecture Constants (Q10: 1.0 = 1024) ---
S=1024
HID=6
SEQ=16
ROLLOUT=32          # 2 full cycles of autonomous free-run!
LR=920
EPOCHS=240
(( EPOCHS_OVERRIDE > 0 )) && EPOCHS=$EPOCHS_OVERRIDE
RENDER_EVERY=6

SIGNAL=()
WAVE_LABEL=""
WAVE_STORY=""
IS_MELODY=0
NOTES=("C4" "D4" "E4" "F4" "G4" "A4" "B4" "C5")

load_wave() {
    local name=$1
    IS_MELODY=0
    case "$name" in
        sine)
            WAVE_LABEL="Harmonic Sine"
            WAVE_STORY="AC voltage / pendulum oscillation (requires phase & velocity memory)"
            SIGNAL=(512 670 802 892 924 892 802 670 512 354 222 132 100 132 222 354)
            ;;
        heartbeat)
            WAVE_LABEL="Heartbeat ECG"
            WAVE_STORY="Cardiac QRS pulse + quiet recovery tail (tests nonlinear interval timing)"
            SIGNAL=(340 340 380 340 220 920 140 340 340 430 480 410 340 340 340 340)
            ;;
        arp)
            WAVE_LABEL="Chiptune Arpeggio"
            WAVE_STORY="16-step musical melody C4..C5 (tests discrete pitch memory)"
            IS_MELODY=1
            SIGNAL=(120 344 568 792 904 792 568 344 120 456 680 904 680 456 232 568)
            ;;
        double)
            WAVE_LABEL="Double Harmonic"
            WAVE_STORY="Asymmetric sensor vibration sin(t)+0.5·sin(2t)"
            SIGNAL=(512 780 860 720 512 410 470 540 512 340 160 120 260 440 480 460)
            ;;
        *)
            WAVE_LABEL="Harmonic Sine"
            WAVE_STORY="AC voltage / pendulum oscillation (requires phase & velocity memory)"
            SIGNAL=(512 670 802 892 924 892 802 670 512 354 222 132 100 132 222 354)
            ;;
    esac
}

# --- Weights, Gradients, States, & Narrator Log ---
W_XH=() W_HH=() B_H=() W_HY=() B_Y=0
G_WXH=() G_WHH=() G_BH=() G_WHY=() G_BY=0
H_CUR=() H_HIST=() Y_HIST=()
DH_NEXT=() DH_CUR=()
LOSS_HIST=()
MAX_LOSS=1
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")
LOG_LINES=()
SHOW_HELP=0
CUR_SS_PCT=0

push_log() {
    LOG_LINES+=("$1")
    local n=${#LOG_LINES[@]}
    (( n > 5 )) && LOG_LINES=("${LOG_LINES[@]:n-5:5}")
}

init_weights() {
    local h p
    W_XH=() W_HH=() B_H=() W_HY=()
    for ((h = 0; h < 6; h++)); do
        W_XH[h]=$(( (RANDOM % 901) - 450 ))
        B_H[h]=$(( (RANDOM % 201) - 100 ))
        W_HY[h]=$(( (RANDOM % 901) - 450 ))
        for ((p = 0; p < 6; p++)); do
            W_HH[h*6 + p]=$(( (RANDOM % 561) - 280 ))
        done
    done
    B_Y=0
    LOSS_HIST=()
    MAX_LOSS=1
    LOG_LINES=()
    push_log "[Init] Seeded 55 recurrent Q10 weights (W_xh:6, W_hh:6×6=36, b_h:6, W_hy:6, b_y:1) for ${WAVE_LABEL}."
    push_log "[Plan] Epochs 1–120 use pure teacher forcing; epochs 121–240 ramp Scheduled Sampling for stable free-runs."
}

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

train_epoch() {
    local ss_pct=$1 cur_lr=$2
    local t h p b x_in y_tgt err dy deriv_y deriv_h ah om dh_raw acc
    local total_loss=0

    for ((h = 0; h < 6; h++)); do
        H_CUR[h]=0; G_WXH[h]=0; G_BH[h]=0; G_WHY[h]=0; DH_NEXT[h]=0
        b=$(( h * 6 ))
        for ((p = 0; p < 6; p++)); do G_WHH[b + p]=0; done
    done
    G_BY=0

    for ((t = 0; t < SEQ; t++)); do rnn_step "${SIGNAL[t]}"; done

    local -a h_init=("${H_CUR[@]}")
    local -a x_seq=()
    local prev_pred=${SIGNAL[0]}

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
            (( G_WHH[wb]   += (dhv * hp0) / S, G_WHH[wb+1] += (dhv * hp1) / S,
               G_WHH[wb+2] += (dhv * hp2) / S, G_WHH[wb+3] += (dhv * hp3) / S,
               G_WHH[wb+4] += (dhv * hp4) / S, G_WHH[wb+5] += (dhv * hp5) / S ))
        done

        for ((p = 0; p < 6; p++)); do
            acc=$(( (d0*W_HH[p] + d1*W_HH[6+p] + d2*W_HH[12+p] + d3*W_HH[18+p] + d4*W_HH[24+p] + d5*W_HH[30+p]) / S ))
            (( acc > 1400 )) && acc=1400
            (( acc < -1400 )) && acc=-1400
            DH_NEXT[p]=$acc
        done
    done

    (( B_Y += (cur_lr * G_BY) / (S * 2) ))
    for ((h = 0; h < 6; h++)); do
        (( W_HY[h] += (cur_lr * G_WHY[h]) / (S * 2),
           B_H[h]  += (cur_lr * G_BH[h])  / (S * 2),
           W_XH[h] += (cur_lr * G_WXH[h]) / (S * 2) ))
        b=$(( h * 6 ))
        for ((p = 0; p < 6; p++)); do
            (( W_HH[b + p] += (cur_lr * G_WHH[b + p]) / (S * 2) ))
            (( W_HH[b + p] > 4096 )) && W_HH[b + p]=4096
            (( W_HH[b + p] < -4096 )) && W_HH[b + p]=-4096
        done
    done

    EPOCH_LOSS=$(( total_loss / SEQ ))
}

# --- Generate 16 Teacher-Forced + 32 Autoregressive Rollout ---
CTX_TRUE=() CTX_PRED=() ROLL_TRUE=() ROLL_PRED=()
RIBBON_H=()
NOW_X=512 NOW_Y=512
NOW_H=(0 0 0 0 0 0)
PHASE_SHIFT=0
SHOCK_VAL=0

run_rollout() {
    local t h idx val pred_in
    CTX_TRUE=() CTX_PRED=() ROLL_TRUE=() ROLL_PRED=() RIBBON_H=()
    for ((h = 0; h < 6; h++)); do H_CUR[h]=0; done

    for ((t = 0; t < SEQ; t++)); do
        idx=$(( (PHASE_SHIFT + t) % SEQ ))
        rnn_step "${SIGNAL[idx]}"
    done

    for ((t = 0; t < SEQ; t++)); do
        idx=$(( (PHASE_SHIFT + t) % SEQ ))
        val=${SIGNAL[idx]}
        CTX_TRUE[t]=$val
        CTX_PRED[t]=$Y_OUT
        rnn_step "$val"
        for ((h = 0; h < 6; h++)); do RIBBON_H[t*6 + h]=${H_CUR[h]}; done
    done

    NOW_X=${CTX_TRUE[SEQ - 1]}
    NOW_H=("${H_CUR[@]}")
    pred_in=$Y_OUT
    if (( SHOCK_VAL != 0 )); then
        (( pred_in += SHOCK_VAL ))
        (( pred_in < 0 )) && pred_in=0
        (( pred_in > 1024 )) && pred_in=1024
    fi
    NOW_Y=$pred_in

    ROLLOUT_ERR=0
    for ((t = 0; t < ROLLOUT; t++)); do
        idx=$(( (PHASE_SHIFT + SEQ + t) % SEQ ))
        ROLL_TRUE[t]=${SIGNAL[idx]}
        ROLL_PRED[t]=$pred_in
        local diff=$(( ROLL_TRUE[t] - pred_in ))
        (( diff < 0 )) && diff=$(( -diff ))
        (( ROLLOUT_ERR += diff ))

        rnn_step "$pred_in"
        for ((h = 0; h < 6; h++)); do RIBBON_H[(SEQ + t)*6 + h]=${H_CUR[h]}; done
        pred_in=$Y_OUT
    done
    ROLLOUT_MAE=$(( ROLLOUT_ERR / ROLLOUT ))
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
    if (( v < 0 )); then sign="-"; av=$(( -v )); col="255;105;105"
    elif (( v == 0 )); then sign=" "; av=0; col="100;110;130"
    else av=$v; col="80;250;123"; fi
    whole=$(( av / 1024 ))
    frac=$(( ((av % 1024) * 100) / 1024 ))
    printf -v SFMT "%s%d.%02d" "$sign" "$whole" "$frac"
    printf -v SFMT_PAD "%6s" "$SFMT"
    SFMT_COL="\e[38;2;${col}m${SFMT_PAD}\e[0m"
}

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

render_help_overlay() {
    local buf=""
    buf+="\e[H\e[2J"
    buf+="\e[1;38;2;0;212;255m STAGE 3 · BASH-SEQ — PLAIN-ENGLISH TEXTBOOK GUIDE\e[0m\n\n"
    buf+=" \e[1;37mWHY RECURRENCE MATTERS:\e[0m\n"
    buf+="  A sine wave at 0.50 could be going UP or DOWN — a single reading isn't enough.\n"
    buf+="  This Elman RNN maintains a 6-number internal memory vector h_t that loops back:\n"
    buf+="     \e[38;2;255;190;70mh_t = tanh( W_xh·x_t + W_hh·h_{t-1} + b_h )  ──▶  ŷ_{t+1} = σ( W_hy·h_t + b_y )\e[0m\n\n"
    buf+=" \e[1;37mREADING THE PANELS:\e[0m\n"
    buf+="  • \e[38;2;0;212;255mOscilloscope (Left)\e[0m   : Left of │ NOW = real inputs; Right of │ NOW = 32 blind self-fed steps!\n"
    buf+="  • \e[38;2;255;158;44mLoop Diagram (Right)\e[0m  : Shows forward recurrence loop, BPTT backprop path, and live │ NOW values.\n"
    buf+="  • \e[38;2;80;250;123m6×6 Matrix W_hh\e[0m       : The actual recurrent coupling weights turning h_{t-1} into h_t.\n"
    buf+="  • \e[38;2;200;160;255mMemory Ribbon\e[0m         : Watch h0..h5 oscillate out of phase like an internal analog clock!\n\n"
    buf+=" \e[1;37mTRY THIS:\e[0m Press [+] to inject a sudden shock at │ NOW and see if the oscillator recovers!\n\n"
    buf+=" \e[1;37mKEYS:\e[0m [</>] Shift Phase  [+/-] Shock  [0] Clear  [1-4] Wave  [f/g] Pace  [r] Retrain  [?] Close\n"
    printf '%b' "$buf"
}

# --- Render Desktop Textbook TUI (~128 cols × 38 rows, Zero Subshells) ---
render() {
    local mode=$1 ep=$2 loss=$3 status_msg=$4
    local buf="" row col t h p ep_str mae_s shock_s loss_s nx_s ny_s by_s
    local total_cols=$(( SEQ + ROLLOUT ))
    local -a tr_row=() pr_row=()

    for ((col = 0; col < total_cols; col++)); do
        local tv pv
        if (( col < SEQ )); then tv=${CTX_TRUE[col]}; pv=${CTX_PRED[col]}
        else tv=${ROLL_TRUE[col - SEQ]}; pv=${ROLL_PRED[col - SEQ]}; fi
        tr_row[col]=$(( 11 - (tv * 11 + 512) / 1024 ))
        pr_row[col]=$(( 11 - (pv * 11 + 512) / 1024 ))
        (( tr_row[col] < 0 )) && tr_row[col]=0; (( tr_row[col] > 11 )) && tr_row[col]=11
        (( pr_row[col] < 0 )) && pr_row[col]=0; (( pr_row[col] > 11 )) && pr_row[col]=11
    done

    fmt_q10 "$loss"; loss_s=$FMT
    fmt_q10 "$ROLLOUT_MAE"; mae_s=$FMT
    fmt_q10 "$SHOCK_VAL"; shock_s=$FMT
    fmt_q10 "$NOW_X"; nx_s=$FMT
    fmt_q10 "$NOW_Y"; ny_s=$FMT
    fmt_q10 "$B_Y"; by_s=$FMT
    printf -v ep_str '%3d/%d' "$ep" "$EPOCHS"

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 3 · BASH-SEQ \e[0m\e[1;37m1→6→1 Elman RNN + BPTT\e[0m \e[38;2;140;150;170m│ ${WAVE_LABEL}: ${WAVE_STORY}\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m Fit MSE:\e[1;38;2;80;250;123m ${loss_s} \e[0m"
    buf+="\e[38;2;120;130;150m 32-Step Dream MAE:\e[1;38;2;0;212;255m ${mae_s} \e[0m"
    buf+="\e[38;2;120;130;150m Shock:\e[1;38;2;255;100;200m ${shock_s} \e[0m"
    buf+="\e[38;2;120;130;150m Sched-Samp:\e[37m ${CUR_SS_PCT}% \e[0m"
    buf+="\e[38;2;120;130;150m Pace:\e[37m ${PACE}s\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"

    buf+="    \e[1;38;2;0;212;255mTEACHER-FORCED (16)\e[0m\e[1;38;2;255;100;200m│\e[1;38;2;255;158;44m AUTOREGRESSIVE DREAM (32 FREE STEPS)\e[0m \e[38;2;55;62;80m│\e[0m \e[1;37mRECURRENT LOOP GRAPH & LIVE 6×6 MATRIX W_hh\e[0m\e[K\n"

    # 12 Rows: Left = 12x48 Oscilloscope, Right = Directional Recurrent Loop Tree (rows 0..6) + Live NOW State (rows 7..11)
    for ((row = 0; row < 12; row++)); do
        if (( IS_MELODY == 1 && row >= 2 && row <= 9 )); then
            buf+=" \e[38;2;140;150;170m${NOTES[9 - row]}\e[0m "
        else
            local lbl=$(( (11 - row) * 9 ))
            local lbl_s
            printf -v lbl_s '%2d' "$lbl"
            buf+=" \e[38;2;90;100;120m${lbl_s}\e[0m "
        fi

        for ((col = 0; col < total_cols; col++)); do
            (( col == SEQ )) && buf+="\e[1;38;2;255;100;200m│\e[0m"
            local is_t=$(( tr_row[col] == row ? 1 : 0 ))
            local is_p=$(( pr_row[col] == row ? 1 : 0 ))
            if (( col < SEQ )); then
                if (( is_t && is_p )); then buf+="\e[1;38;2;80;250;123m◆\e[0m"
                elif (( is_t )); then buf+="\e[1;38;2;0;212;255m●\e[0m"
                elif (( is_p )); then buf+="\e[38;2;80;250;123m◦\e[0m"
                else buf+="\e[38;2;40;46;60m·\e[0m"; fi
            else
                if (( is_t && is_p )); then buf+="\e[1;38;2;255;210;60m★\e[0m"
                elif (( is_p )); then buf+="\e[1;38;2;255;158;44m●\e[0m"
                elif (( is_t )); then buf+="\e[38;2;0;130;170m∘\e[0m"
                else buf+="\e[38;2;35;40;54m·\e[0m"; fi
            fi
        done

        buf+="  \e[38;2;55;62;80m│\e[0m "
        if (( row == 0 )); then
            buf+="            \e[38;2;255;158;44m┌────────── h_{t-1} MEMORY FEEDBACK ──────────┐\e[0m"
        elif (( row == 1 )); then
            buf+="            \e[38;2;255;158;44m▼                                             │\e[0m"
        elif (( row == 2 )); then
            buf+="\e[38;2;0;212;255m┌─ x_t ─┐\e[0m  \e[38;2;255;158;44m┌─ W_xh·x + W_hh·h + b ─┐\e[0m  \e[38;2;255;158;44m┌─ h_t=tanh ─┐\e[0m  \e[38;2;80;250;123m┌─ ŷ_next ─┐\e[0m"
        elif (( row == 3 )); then
            buf+="\e[38;2;0;212;255m│\e[1;37m ${nx_s}  \e[0;38;2;0;212;255m│─▶\e[0m\e[38;2;255;158;44m│\e[1;37m 6×6 Recurrent Matrix  \e[0;38;2;255;158;44m│─▶\e[0m\e[38;2;255;158;44m│\e[1;37m 6 neurons  \e[0;38;2;255;158;44m│─▶\e[0m\e[38;2;80;250;123m│\e[1;37m   ${ny_s}   \e[0;38;2;80;250;123m│\e[0m"
        elif (( row == 4 )); then
            buf+="\e[38;2;0;212;255m└───────┘\e[0m  \e[38;2;255;158;44m└───────────▲───────────┘\e[0m  \e[38;2;255;158;44m└────────────┘\e[0m  \e[38;2;80;250;123m└────┬─────┘\e[0m"
        elif (( row == 5 )); then
            buf+="                       \e[38;2;255;105;105m└─── ◀── BPTT (16-step time gradient, b_y=${by_s}) ───┘\e[0m"
        elif (( row == 6 )); then
            buf+="\e[38;2;110;120;140mLIVE RECURRENT WEIGHT MATRIX W_hh[h, prev] + W_xh + W_hy (Q10→dec):\e[0m"
        elif (( row == 7 )); then
            buf+="\e[38;2;100;110;130m h │  W_xh │  ←h0    ←h1    ←h2    ←h3    ←h4    ←h5  │  W_hy │ h_now\e[0m"
        elif (( row >= 8 && row <= 11 )); then
            h=$(( row - 8 ))
            fmt_signed "${W_XH[h]}"; local wxh=$SFMT_COL
            fmt_signed "${W_HY[h]}"; local why=$SFMT_COL
            fmt_signed "${NOW_H[h]}"; local hnc=$SFMT_COL
            buf+=" \e[1;37mh${h}\e[0m│${wxh} │"
            for ((p = 0; p < 6; p++)); do
                fmt_signed "${W_HH[h*6 + p]}"
                buf+=" ${SFMT_COL}"
            done
            buf+=" │${why} │${hnc}"
        fi
        buf+="\e[K\n"
    done

    # Rows 12..13 finish h4 & h5 of the 6x6 matrix alongside oscilloscope legend!
    buf+="    \e[38;2;0;212;255m●\e[38;2;120;130;150mTrue \e[38;2;80;250;123m◆\e[38;2;120;130;150mFit \e[38;2;255;158;44m●\e[38;2;120;130;150mSelf-Fed \e[38;2;255;210;60m★\e[38;2;120;130;150mExact \e[38;2;255;100;200m│\e[38;2;120;130;150mNOW              \e[0m  \e[38;2;55;62;80m│\e[0m "
    h=4
    fmt_signed "${W_XH[h]}"; local wxh=$SFMT_COL; fmt_signed "${W_HY[h]}"; local why=$SFMT_COL; fmt_signed "${NOW_H[h]}"; local hnc=$SFMT_COL
    buf+=" \e[1;37mh4\e[0m│${wxh} │"
    for ((p = 0; p < 6; p++)); do fmt_signed "${W_HH[h*6 + p]}"; buf+=" ${SFMT_COL}"; done
    buf+=" │${why} │${hnc}\e[K\n"

    buf+=" \e[1;37mRECURRENT MEMORY RIBBON (h0..h5 · \e[38;2;0;212;255m-1\e[37m → \e[38;2;255;158;44m+1\e[37m)\e[0m             \e[38;2;55;62;80m│\e[0m "
    h=5
    fmt_signed "${W_XH[h]}"; wxh=$SFMT_COL; fmt_signed "${W_HY[h]}"; why=$SFMT_COL; fmt_signed "${NOW_H[h]}"; hnc=$SFMT_COL
    buf+=" \e[1;37mh5\e[0m│${wxh} │"
    for ((p = 0; p < 6; p++)); do fmt_signed "${W_HH[h*6 + p]}"; buf+=" ${SFMT_COL}"; done
    buf+=" │${why} │${hnc}\e[K\n"

    # 6-row Memory Ribbon on Left + Live Math Explanation Notes on Right
    for ((h = 0; h < 6; h++)); do
        buf+=" \e[38;2;140;150;170mh${h}\e[0m "
        for ((col = 0; col < total_cols; col++)); do
            (( col == SEQ )) && buf+="\e[38;2;255;100;200m│\e[0m"
            state_rgb "${RIBBON_H[col*6 + h]}"
            buf+="${ST_RGB} \e[0m"
        done
        buf+="  \e[38;2;55;62;80m│\e[0m "
        if (( h == 0 )); then buf+="\e[38;2;120;130;150mHOW TO READ THE RIBBON & W_hh MATRIX:\e[0m"
        elif (( h == 1 )); then buf+="\e[38;2;150;160;180m• Each ribbon row h0..h5 shows that neuron's memory over all 48 steps.\e[0m"
        elif (( h == 2 )); then buf+="\e[38;2;150;160;180m• Off-diagonal +/- pairs in W_hh create rotation (an internal clock!).\e[0m"
        elif (( h == 3 )); then buf+="\e[38;2;150;160;180m• Past │ NOW, the network receives ZERO ground truth — pure self-echo.\e[0m"
        elif (( h == 4 )); then buf+="\e[38;2;150;160;180m• Press [+/-] to inject a shock at │ NOW and test attractor stability.\e[0m"
        elif (( h == 5 )); then buf+="\e[38;2;150;160;180m• Press [1-4] to switch signals: Sine / Heartbeat ECG / Arpeggio / Double.\e[0m"
        fi
        buf+="\e[K\n"
    done

    # Error Sparkline + Rolling 5-Line Plain-English Narrator Log
    buf+="\e[38;2;55;62;80m────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mERROR CURVE (MSE)\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local bins=$(( n < 90 ? n : 90 ))
    for ((t = 0; t < bins; t++)); do
        local src=$(( n <= 90 ? t : (t * (n - 1)) / (bins - 1) ))
        local lv=${LOSS_HIST[src]}
        local idx=$(( (lv * 7) / MAX_LOSS ))
        (( idx > 7 )) && idx=7; (( idx < 0 )) && idx=0
        buf+="${SPARK[idx]}"
    done
    buf+="\e[0m\e[K\n"

    buf+=" \e[1;38;2;200;160;255mLIVE MATH NARRATOR LOG\e[0m\e[K\n"
    local ln=${#LOG_LINES[@]}
    for ((t = 0; t < 5; t++)); do
        if (( t < ln )); then
            local col="155;165;185"
            (( t == ln - 1 )) && col="230;240;255"
            buf+="  \e[38;2;${col}m› ${LOG_LINES[t]}\e[0m\e[K\n"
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

train_model() {
    local epoch ss_pct cur_lr
    init_weights
    LAST_LOSS=0
    CUR_SS_PCT=0
    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        if (( epoch <= EPOCHS / 2 )); then
            ss_pct=0; cur_lr=$LR
        else
            ss_pct=$(( ((epoch - EPOCHS / 2) * 55) / (EPOCHS / 2) ))
            cur_lr=$(( (LR * 75) / 100 ))
        fi
        CUR_SS_PCT=$ss_pct
        train_epoch "$ss_pct" "$cur_lr"
        LAST_LOSS=$EPOCH_LOSS
        if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
            LOSS_HIST+=("$EPOCH_LOSS")
            (( EPOCH_LOSS > MAX_LOSS )) && MAX_LOSS=$EPOCH_LOSS
            if (( epoch == 1 || epoch == EPOCHS / 2 || epoch % 60 == 0 || epoch == EPOCHS )); then
                run_rollout
                fmt_q10 "$EPOCH_LOSS"; local ls=$FMT
                fmt_q10 "$ROLLOUT_MAE"; local ms=$FMT
                if (( epoch == EPOCHS / 2 )); then
                    push_log "[Ep ${epoch}] Starting Scheduled Sampling! Mixing self-fed predictions so free-run stays locked (MAE=${ms})."
                elif (( epoch == EPOCHS )); then
                    push_log "[Ep ${epoch}] Training finished! Fit MSE=${ls}, 32-step blind forecast MAE=${ms}. Try [+/-] shock!"
                else
                    push_log "[Ep ${epoch}] Fit MSE=${ls} | 32-step autonomous dream MAE=${ms} (sched-samp=${ss_pct}%)."
                fi
            fi
            if (( DEMO_MODE == 0 )); then
                run_rollout
                local msg="Training Elman RNN via BPTT (Watch W_hh 6×6 matrix & memory ribbon organize) | Pace: ${PACE}s"
                (( STEP_MODE == 1 )) && msg="STEP MODE: [Space] Next rendered epoch  [c] Run continuously  [q] Quit"
                render "TRAIN" "$epoch" "$EPOCH_LOSS" "$msg"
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
    run_rollout
}

load_wave "$WAVE"
train_model

if (( DEMO_MODE == 1 )); then
    render "DEMO" "$EPOCHS" "$LAST_LOSS" "Demo complete (${WAVE_LABEL}: 32-step free-run MAE=${ROLLOUT_MAE}/1024). Run without --demo to explore."
    exit 0
fi

STATUS="[</>] Phase  [+/-] Impulse Shock  [0] Clear  [1-4] Wave  [f/g] Pace  [r] Retrain  [?] Plain-English Manual  [q] Quit"
while true; do
    run_rollout
    if (( SHOW_HELP == 1 )); then render_help_overlay
    else render "DREAM" "$EPOCHS" "$LAST_LOSS" "$STATUS"; fi

    IFS= read -rsn1 key || break
    if [[ "$key" == $'\e' ]]; then
        IFS= read -rsn2 -t 0.05 seq || seq=""
        case "$seq" in "[C") key=">" ;; "[D") key="<" ;; "[A") key="+" ;; "[B") key="-" ;; esac
    fi
    if (( SHOW_HELP == 1 )); then SHOW_HELP=0; printf '\e[2J'; continue; fi
    case "$key" in
        ">"|".") PHASE_SHIFT=$(( (PHASE_SHIFT + 1) % SEQ )); push_log "[Phase] Shifted start to step ${PHASE_SHIFT}/16." ;;
        "<"|",") PHASE_SHIFT=$(( (PHASE_SHIFT + SEQ - 1) % SEQ )); push_log "[Phase] Shifted start to step ${PHASE_SHIFT}/16." ;;
        "+"|"=")
            (( SHOCK_VAL < 512 )) && (( SHOCK_VAL += 64 ))
            run_rollout; fmt_q10 "$SHOCK_VAL"; sv=$FMT; fmt_q10 "$ROLLOUT_MAE"; mv=$FMT
            push_log "[Shock] Injected +${sv} impulse at │ NOW → 32-step dream MAE became ${mv}."
            ;;
        "-"|"_")
            (( SHOCK_VAL > -512 )) && (( SHOCK_VAL -= 64 ))
            run_rollout; fmt_q10 "$SHOCK_VAL"; sv=$FMT; fmt_q10 "$ROLLOUT_MAE"; mv=$FMT
            push_log "[Shock] Injected ${sv} impulse at │ NOW → 32-step dream MAE became ${mv}."
            ;;
        0) SHOCK_VAL=0; push_log "[Shock] Cleared impulse shock back to 0.00." ;;
        1) WAVE="sine";      SHOCK_VAL=0; PHASE_SHIFT=0; load_wave "$WAVE"; train_model ;;
        2) WAVE="heartbeat"; SHOCK_VAL=0; PHASE_SHIFT=0; load_wave "$WAVE"; train_model ;;
        3) WAVE="arp";       SHOCK_VAL=0; PHASE_SHIFT=0; load_wave "$WAVE"; train_model ;;
        4) WAVE="double";    SHOCK_VAL=0; PHASE_SHIFT=0; load_wave "$WAVE"; train_model ;;
        f|F) PACE="0.02"; push_log "[Pace] Animation delay set to 0.02s." ;;
        g|G) PACE="0.16"; push_log "[Pace] Animation delay set to 0.16s (lecture pace)." ;;
        r|R) SHOCK_VAL=0; train_model ;;
        "?") SHOW_HELP=1 ;;
        q|Q) break ;;
    esac
done
