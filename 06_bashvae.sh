#!/usr/bin/env bash
# 06_bashvae.sh — Stage 6 (Desktop Textbook Edition): Pure-Bash 2D Latent-Space Autoencoder
# Architecture: 35 (5×7 glyph) → 8 (Enc tanh) → 2 (Latent z0,z1) → 8 (Dec tanh) → 35 (Decoded glyph)
# Ideal terminal size: 128+ columns × 42+ rows.
# Features:
#   - Compresses 35-pixel digits (0–9) through a 2-number bottleneck (z0, z1) & reconstructs them
#   - Interactive 14×22 2D Latent Space Map: walk [WASD] across space and watch glyphs morph smoothly!
#   - Auto-Morph Glide ([m]): watch a digit smoothly transform into another across latent space
#   - Directional Encoder → Bottleneck → Decoder Tree + Live 2×8 Numeric Decoder Matrix
#   - Rolling 5-line Plain-English Narrator Log + pacing (--slow/--step/--demo) + --manual / [?]
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
DEMO_MODE=0
STEP_MODE=0
PACE="0.06"
EPOCHS_OVERRIDE=0

print_manual() {
    cat <<'EOF'
================================================================================
 STAGE 6 MANUAL · BASH-VAE (2D Latent-Space Autoencoder & Morphing Studio)
================================================================================

1. WHAT THIS PROGRAM IS (IN PLAIN ENGLISH)
   Real-world analog: representation learning — the foundation of image
   generators, audio codecs, and LLM embedding spaces. Instead of classifying
   digits into labels 0–9, this network is forced to squeeze a 35-pixel digit
   down to JUST TWO NUMBERS (z0, z1) and then rebuild the entire 35-pixel image
   from only those two coordinates:
       35 pixels ─▶ Encoder (35→8→2) ─▶ (z0, z1) ─▶ Decoder (2→8→35) ─▶ 35 pixels
   Because all 10 digits must share a tiny 2D map without colliding, the network
   automatically organizes visually similar shapes near each other. Once trained,
   you can throw away the encoder, pick ANY coordinate (z0, z1) on the 2D map,
   and let the decoder hallucinate smooth hybrid glyphs between digits!

2. HOW TO READ THE SCREEN (IDEAL TERMINAL: 128+ cols × 42+ rows)
   • UPPER LEFT — 2D LATENT SPACE MAP (14×22):
     Every digit 0–9 is plotted at its learned bottleneck coordinate (z0, z1).
     The white '┼' is your live Latent Decoder cursor.
   • UPPER RIGHT — DIRECTIONAL AUTOENCODER TREE & LIVE MORPHING GLYPHS:
     Shows the Encoder → 2D Bottleneck → Decoder signal flow, plus the nearest
     real training digit right beside the Decoder's live 5×7 output at '┼'
     (shaded smoothly in 24-bit cyan brightness from 0.00 dark to 1.00 bright).
   • MIDDLE — LIVE NUMERIC BOTTLENECK TABLE:
     Left: Exact learned (z0, z1) coordinates and pixel reconstruction accuracy
     for all 10 digits. Right: Actual live Decoder weights (W_d1: 8×2 + b_d1)
     and hidden activations H_dec driven by your cursor (z0, z1).
   • BOTTOM — RECONSTRUCTION ERROR CURVE & 5-LINE PLAIN-ENGLISH NARRATOR LOG.

3. INTERACTIVE CONTROLS
   [WASD / Arrows] Walk the '┼' cursor continuously through 2D latent space and
                   watch the decoded 5×7 glyph morph in real time!
   [0]–[9]         Jump cursor directly onto that digit's learned (z0, z1) spot
   [m]             Auto-Morph Glide: smoothly animate from current spot to a
                   random target digit across 14 interpolated latent steps!
   [f] / [g]       Faster (0.02s) / Slower (0.16s) animation pacing
   [r]             Re-seed random weights and watch a brand-new 2D map form!
   [?]             Toggle this plain-language guide inside the TUI
   [q]             Quit cleanly

4. CLI FLAGS
   --pace SEC | --slow | --fast   Delay per rendered frame (default: 0.06s)
   --step                         Pause every rendered epoch (Space to step)
   --epochs N                     Override training epochs (default: 70)
   --demo                         Headless train + morph snapshot (no TUI)
   --manual                       Print this guide and exit

5. HONEST NOTES & LIMITATIONS
   • Deterministic Autoencoder (AE), not a full stochastic KL-regularized VAE:
     we add mild latent regularization (pulling extreme z slightly toward 0) to
     keep coordinates neatly inside [-1, +1] without needing Gaussian sampling.
   • Squeezing 10 distinct 35-pixel bitmaps into only 2 numbers (645 total
     weights) is tight; fine single-pixel details can soften slightly in smooth
     transition zones between digits.
================================================================================
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --pace)   shift; PACE="${1:-0.06}" ;;
        --slow)   PACE="0.16" ;;
        --fast)   PACE="0" ;;
        --step)   STEP_MODE=1; PACE="0" ;;
        --epochs) shift; EPOCHS_OVERRIDE="${1:-70}" ;;
        --demo)   DEMO_MODE=1; PACE="0" ;;
        --manual|-h|--help) print_manual; exit 0 ;;
    esac
    shift
done

# --- Constants (Q10: 1.0 = 1024) ---
S=1024
IN=35
EH=8
LAT=2
DH=8
LR=1200
EPOCHS=70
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

# Clean centered inputs (-512/+512) and binary targets (0/1024)
CLEAN_X=()
CLEAN_T=()
for ((d = 0; d < 10; d++)); do
    s="${DIGITS[d]}"
    for ((i = 0; i < IN; i++)); do
        if [[ "${s:i:1}" == "1" ]]; then
            CLEAN_X[d*IN + i]=512; CLEAN_T[d*IN + i]=1024
        else
            CLEAN_X[d*IN + i]=-512; CLEAN_T[d*IN + i]=0
        fi
    done
done

# --- Weights, Activations, & Latent Cache ---
WE1=() BE1=() WE2=() BE2=()
WD1=() BD1=() WD2=() BD2=()
HE=() Z=() HD=() OUT_PX=()
LAT_Z0=() LAT_Z1=() DIG_MATCH=()
ORDER=(0 1 2 3 4 5 6 7 8 9)
LOSS_HIST=()
MAX_LOSS=1
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")
LOG_LINES=()
SHOW_HELP=0
CUR_Z0=0 CUR_Z1=0

push_log() {
    LOG_LINES+=("$1")
    local n=${#LOG_LINES[@]}
    (( n > 5 )) && LOG_LINES=("${LOG_LINES[@]:n-5:5}")
}

init_weights() {
    local i
    WE1=() BE1=() WE2=() BE2=() WD1=() BD1=() WD2=() BD2=()
    for ((i = 0; i < EH * IN; i++)); do WE1[i]=$(( (RANDOM % 501) - 250 )); done
    for ((i = 0; i < EH; i++)); do BE1[i]=$(( (RANDOM % 201) - 100 )); done
    for ((i = 0; i < LAT * EH; i++)); do WE2[i]=$(( (RANDOM % 701) - 350 )); done
    BE2=(0 0)
    for ((i = 0; i < DH * LAT; i++)); do WD1[i]=$(( (RANDOM % 801) - 400 )); done
    for ((i = 0; i < DH; i++)); do BD1[i]=$(( (RANDOM % 201) - 100 )); done
    for ((i = 0; i < IN * DH; i++)); do WD2[i]=$(( (RANDOM % 501) - 250 )); done
    for ((i = 0; i < IN; i++)); do BD2[i]=0; done
    LOSS_HIST=(); MAX_LOSS=1; LOG_LINES=()
    push_log "[Init] Seeded 645 Q10 Autoencoder weights (35→8→2→8→35) to compress digits into 2D (z0, z1)."
    push_log "[Goal] Watch digits 0–9 spread out across the 2D latent map as reconstruction accuracy climbs!"
}

# --- Encode digit d -> sets HE[0..7] and Z[0..1] ---
encode_digit() {
    local d=$1 h i b z az
    local xbase=$(( d * IN ))
    for ((h = 0; h < 8; h++)); do
        z=0; b=$(( h * IN ))
        for ((i = 0; i < IN; i++)); do (( z += WE1[b + i] * CLEAN_X[xbase + i] )); done
        z=$(( z / S + BE1[h] ))
        az=$(( z < 0 ? -z : z ))
        HE[h]=$(( (z * S) / (S + az) ))
    done
    local h0=${HE[0]} h1=${HE[1]} h2=${HE[2]} h3=${HE[3]}
    local h4=${HE[4]} h5=${HE[5]} h6=${HE[6]} h7=${HE[7]}
    for ((i = 0; i < 2; i++)); do
        b=$(( i * 8 ))
        z=$(( (WE2[b]*h0 + WE2[b+1]*h1 + WE2[b+2]*h2 + WE2[b+3]*h3 + WE2[b+4]*h4 + WE2[b+5]*h5 + WE2[b+6]*h6 + WE2[b+7]*h7) / S + BE2[i] ))
        az=$(( z < 0 ? -z : z ))
        Z[i]=$(( (z * S) / (S + az) ))
    done
}

# --- Decode arbitrary latent (z0, z1) -> sets HD[0..7] and OUT_PX[0..34] ---
decode_latent() {
    local z0=$1 z1=$2 h i b z az
    for ((h = 0; h < 8; h++)); do
        b=$(( h * 2 ))
        z=$(( (WD1[b]*z0 + WD1[b+1]*z1) / S + BD1[h] ))
        az=$(( z < 0 ? -z : z ))
        HD[h]=$(( (z * S) / (S + az) ))
    done
    local d0=${HD[0]} d1=${HD[1]} d2=${HD[2]} d3=${HD[3]}
    local d4=${HD[4]} d5=${HD[5]} d6=${HD[6]} d7=${HD[7]}
    for ((i = 0; i < IN; i++)); do
        b=$(( i * 8 ))
        z=$(( (WD2[b]*d0 + WD2[b+1]*d1 + WD2[b+2]*d2 + WD2[b+3]*d3 + WD2[b+4]*d4 + WD2[b+5]*d5 + WD2[b+6]*d6 + WD2[b+7]*d7) / S + BD2[i] ))
        az=$(( z < 0 ? -z : z ))
        OUT_PX[i]=$(( 512 + (z * 512) / (S + az) ))
    done
}

# --- Train One Sample (Full Encoder + Bottleneck + Decoder Backprop) ---
train_sample() {
    local d=$1 cur_lr=$2
    local i h b xbase=$(( d * IN )) err deriv ah om
    encode_digit "$d"
    decode_latent "${Z[0]}" "${Z[1]}"

    SAMPLE_LOSS=0
    local -a dOut=() dHD=(0 0 0 0 0 0 0 0) dZ=(0 0) dHE=(0 0 0 0 0 0 0 0)

    # 1. Output pixel reconstruction error & gradient
    for ((i = 0; i < IN; i++)); do
        err=$(( CLEAN_T[xbase + i] - OUT_PX[i] ))
        (( SAMPLE_LOSS += (err * err) / S ))
        deriv=$(( (OUT_PX[i] * (S - OUT_PX[i])) / S + 20 ))
        local dov=$(( (err * deriv) / S ))
        dOut[i]=$dov
        b=$(( i * 8 ))
        (( dHD[0]+=dov*WD2[b],   dHD[1]+=dov*WD2[b+1], dHD[2]+=dov*WD2[b+2], dHD[3]+=dov*WD2[b+3],
           dHD[4]+=dov*WD2[b+4], dHD[5]+=dov*WD2[b+5], dHD[6]+=dov*WD2[b+6], dHD[7]+=dov*WD2[b+7] ))
    done
    SAMPLE_LOSS=$(( SAMPLE_LOSS / IN ))

    # 2. Through Decoder Hidden (HD) -> dZ[0..1]
    for ((h = 0; h < 8; h++)); do
        ah=${HD[h]}; (( ah < 0 )) && ah=$(( -ah ))
        om=$(( S - ah ))
        deriv=$(( (om * om) / S + 28 ))
        local dhv=$(( ((dHD[h] / S) * deriv) / S ))
        (( dhv > 1400 )) && dhv=1400; (( dhv < -1400 )) && dhv=-1400
        dHD[h]=$dhv
        b=$(( h * 2 ))
        (( dZ[0] += (dhv * WD1[b]) / S, dZ[1] += (dhv * WD1[b+1]) / S ))
    done

    # 3. Through 2D Latent Bottleneck Z[0..1] (with tiny gentle pull toward center) -> dHE[0..7]
    for ((i = 0; i < 2; i++)); do
        ah=${Z[i]}; (( ah < 0 )) && ah=$(( -ah ))
        om=$(( S - ah ))
        deriv=$(( (om * om) / S + 32 ))
        local dzv=$(( ( (dZ[i] - Z[i]/24) * deriv ) / S ))
        (( dzv > 1400 )) && dzv=1400; (( dzv < -1400 )) && dzv=-1400
        dZ[i]=$dzv
        b=$(( i * 8 ))
        (( dHE[0]+=dzv*WE2[b],   dHE[1]+=dzv*WE2[b+1], dHE[2]+=dzv*WE2[b+2], dHE[3]+=dzv*WE2[b+3],
           dHE[4]+=dzv*WE2[b+4], dHE[5]+=dzv*WE2[b+5], dHE[6]+=dzv*WE2[b+6], dHE[7]+=dzv*WE2[b+7] ))
    done

    # 4. Through Encoder Hidden (HE)
    for ((h = 0; h < 8; h++)); do
        ah=${HE[h]}; (( ah < 0 )) && ah=$(( -ah ))
        om=$(( S - ah ))
        deriv=$(( (om * om) / S + 28 ))
        local ehv=$(( ((dHE[h] / S) * deriv) / S ))
        (( ehv > 1400 )) && ehv=1400; (( ehv < -1400 )) && ehv=-1400
        dHE[h]=$ehv
    done

    # 5. Apply SGD Updates (Decoder + Bottleneck + Encoder)
    local d0=${HD[0]} d1=${HD[1]} d2=${HD[2]} d3=${HD[3]}
    local d4=${HD[4]} d5=${HD[5]} d6=${HD[6]} d7=${HD[7]}
    for ((i = 0; i < IN; i++)); do
        local dov=${dOut[i]}
        b=$(( i * 8 ))
        (( BD2[i]    += (cur_lr * dov) / S,
           WD2[b]    += (cur_lr * dov * d0) / (S * S), WD2[b+1] += (cur_lr * dov * d1) / (S * S),
           WD2[b+2]  += (cur_lr * dov * d2) / (S * S), WD2[b+3] += (cur_lr * dov * d3) / (S * S),
           WD2[b+4]  += (cur_lr * dov * d4) / (S * S), WD2[b+5] += (cur_lr * dov * d5) / (S * S),
           WD2[b+6]  += (cur_lr * dov * d6) / (S * S), WD2[b+7] += (cur_lr * dov * d7) / (S * S) ))
    done

    local z0=${Z[0]} z1=${Z[1]}
    for ((h = 0; h < 8; h++)); do
        b=$(( h * 2 ))
        (( BD1[h]    += (cur_lr * dHD[h]) / S,
           WD1[b]    += (cur_lr * dHD[h] * z0) / (S * S),
           WD1[b+1]  += (cur_lr * dHD[h] * z1) / (S * S) ))
    done

    local e0=${HE[0]} e1=${HE[1]} e2=${HE[2]} e3=${HE[3]}
    local e4=${HE[4]} e5=${HE[5]} e6=${HE[6]} e7=${HE[7]}
    for ((i = 0; i < 2; i++)); do
        local dzv=${dZ[i]}
        b=$(( i * 8 ))
        (( BE2[i]    += (cur_lr * dzv) / S,
           WE2[b]    += (cur_lr * dzv * e0) / (S * S), WE2[b+1] += (cur_lr * dzv * e1) / (S * S),
           WE2[b+2]  += (cur_lr * dzv * e2) / (S * S), WE2[b+3] += (cur_lr * dzv * e3) / (S * S),
           WE2[b+4]  += (cur_lr * dzv * e4) / (S * S), WE2[b+5] += (cur_lr * dzv * e5) / (S * S),
           WE2[b+6]  += (cur_lr * dzv * e6) / (S * S), WE2[b+7] += (cur_lr * dzv * e7) / (S * S) ))
    done

    for ((h = 0; h < 8; h++)); do
        local ehv=${dHE[h]}
        b=$(( h * IN ))
        (( BE1[h] += (cur_lr * ehv) / S ))
        for ((i = 0; i < IN; i++)); do
            (( WE1[b + i] += (cur_lr * ehv * CLEAN_X[xbase + i]) / (S * S) ))
        done
    done
}

# --- Evaluate All 10 Digits' Latent Coords & Pixel Reconstruction Accuracy ---
eval_latent_map() {
    local d i ok tot_ok=0
    for ((d = 0; d < 10; d++)); do
        encode_digit "$d"
        LAT_Z0[d]=${Z[0]}
        LAT_Z1[d]=${Z[1]}
        decode_latent "${Z[0]}" "${Z[1]}"
        ok=0
        for ((i = 0; i < IN; i++)); do
            local want=${CLEAN_T[d*IN + i]}
            if (( (want > 512 && OUT_PX[i] > 512) || (want <= 512 && OUT_PX[i] <= 512) )); then
                (( ok++ ))
            fi
        done
        DIG_MATCH[d]=$ok
        (( tot_ok += ok ))
    done
    AVG_PX_PCT=$(( (tot_ok * 100) / 350 ))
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

px_rgb() {
    local v=$1 r g b
    (( v < 0 )) && v=0; (( v > 1024 )) && v=1024
    r=$(( 24 + (0   * v) / 1024 ))
    g=$(( 30 + (195 * v) / 1024 ))
    b=$(( 44 + (211 * v) / 1024 ))
    PX_BG="\e[48;2;${r};${g};${b}m"
}

render_help_overlay() {
    local buf=""
    buf+="\e[H\e[2J"
    buf+="\e[1;38;2;0;212;255m STAGE 6 · BASH-VAE — PLAIN-ENGLISH AUTOENCODER TEXTBOOK GUIDE\e[0m\n\n"
    buf+=" \e[1;37mWHAT IS A LATENT SPACE?\e[0m\n"
    buf+="  This network squeezes every 35-pixel digit down to JUST 2 numbers (z0, z1) and then\n"
    buf+="  rebuilds all 35 pixels from only those 2 numbers:  35 ─▶ 8 ─▶ (z0,z1) ─▶ 8 ─▶ 35.\n"
    buf+="  That 2D plane is a 'latent space' — a continuous geometry of learned concepts!\n\n"
    buf+=" \e[1;37mTRY WALKING & MORPHING:\e[0m\n"
    buf+="  • Move '┼' with [WASD/Arrows] between two digits (e.g. from 0 toward 8 or 3 toward 5)\n"
    buf+="    and watch the Decoded 5×7 glyph morph continuously in real time!\n"
    buf+="  • Press [m] for an animated Auto-Morph Glide between digits!\n\n"
    buf+=" \e[1;37mKEYS:\e[0m [WASD/Arrows] Walk (z0,z1)  [0-9] Jump to Digit  [m] Auto-Morph  [f/g] Pace  [r] Retrain  [?] Close\n"
    printf '%b' "$buf"
}

# --- Render Desktop Textbook TUI (~128 cols × 40 rows, Zero Subshells) ---
render() {
    local mode=$1 ep=$2 loss=$3 status_msg=$4
    local buf="" row col d h k idx ep_str

    # Decode current cursor (CUR_Z0, CUR_Z1) and find nearest digit in latent space
    decode_latent "$CUR_Z0" "$CUR_Z1"
    local near_d=0 best_dist=999999999
    local -a pt_r=() pt_c=()
    for ((d = 0; d < 10; d++)); do
        local dz0=$(( LAT_Z0[d] - CUR_Z0 )) dz1=$(( LAT_Z1[d] - CUR_Z1 ))
        local dist=$(( dz0*dz0 + dz1*dz1 ))
        if (( dist < best_dist )); then best_dist=$dist; near_d=$d; fi
        pt_c[d]=$(( ((LAT_Z0[d] + 1024) * 21 + 1024) / 2048 ))
        pt_r[d]=$(( ((1024 - LAT_Z1[d]) * 13 + 1024) / 2048 ))
        (( pt_c[d] < 0 )) && pt_c[d]=0; (( pt_c[d] > 21 )) && pt_c[d]=21
        (( pt_r[d] < 0 )) && pt_r[d]=0; (( pt_r[d] > 13 )) && pt_r[d]=13
    done
    local cur_c=$(( ((CUR_Z0 + 1024) * 21 + 1024) / 2048 ))
    local cur_r=$(( ((1024 - CUR_Z1) * 13 + 1024) / 2048 ))
    (( cur_c < 0 )) && cur_c=0; (( cur_c > 21 )) && cur_c=21
    (( cur_r < 0 )) && cur_r=0; (( cur_r > 13 )) && cur_r=13

    fmt_q10 "$loss"; local loss_s=$FMT
    fmt_q10 "$CUR_Z0"; local cz0_s=$FMT
    fmt_q10 "$CUR_Z1"; local cz1_s=$FMT
    printf -v ep_str '%2d/%d' "$ep" "$EPOCHS"

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 6 · BASH-VAE \e[0m\e[1;37m35→8→2→8→35 Latent Autoencoder\e[0m \e[38;2;140;150;170m│ Use case: 2D representation learning & live glyph morphing (645 params)\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m Recon MSE:\e[1;38;2;80;250;123m ${loss_s} \e[0m"
    buf+="\e[38;2;120;130;150m Pixel Match:\e[1;38;2;0;212;255m ${AVG_PX_PCT}% \e[0m"
    buf+="\e[38;2;120;130;150m Cursor (z0,z1):\e[1;38;2;255;190;70m (${cz0_s}, ${cz1_s}) \e[0m"
    buf+="\e[38;2;120;130;150m Nearest:\e[1;37m ${near_d} \e[0m"
    buf+="\e[38;2;120;130;150m Pace:\e[37m ${PACE}s\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"

    buf+=" \e[1;37m2D LATENT SPACE MAP (14×22 · z0 vs z1)\e[0m        \e[38;2;55;62;80m│\e[0m \e[1;37mAUTOENCODER FLOW TREE, LIVE MORPHING GLYPHS & DECODER MATRIX\e[0m\e[K\n"

    # 14 Rows: Left = 14x22 Latent Map (44 cols + 3 axis), Right = Tree (0..2) + Side-by-Side 5x7 Glyphs (4..10) + Decoder Matrix (rows 4..11)
    for ((row = 0; row < 14; row++)); do
        if (( row == 0 )); then buf+="\e[38;2;120;130;150m+1 \e[0m"
        elif (( row == 7 )); then buf+="\e[38;2;120;130;150m 0 \e[0m"
        elif (( row == 13 )); then buf+="\e[38;2;120;130;150m-1 \e[0m"
        else buf+="   "; fi

        for ((col = 0; col < 22; col++)); do
            if (( row == cur_r && col == cur_c )); then
                buf+="\e[48;2;255;255;255m\e[1;30m┼ \e[0m"
            else
                local found=-1
                for ((d = 0; d < 10; d++)); do
                    if (( pt_r[d] == row && pt_c[d] == col )); then found=$d; break; fi
                done
                if (( found >= 0 )); then
                    if (( found == near_d )); then buf+="\e[48;2;80;250;123m\e[1;30m${found} \e[0m"
                    else buf+="\e[48;2;0;165;215m\e[1;37m${found} \e[0m"; fi
                elif (( row == 7 || col == 11 )); then
                    buf+="\e[48;2;26;32;44m\e[38;2;55;64;82m· \e[0m"
                else
                    buf+="\e[48;2;18;22;32m  \e[0m"
                fi
            fi
        done

        buf+="  \e[38;2;55;62;80m│\e[0m "
        if (( row == 0 )); then
            buf+="\e[38;2;0;212;255m┌─ 35px ─┐\e[0m   \e[38;2;255;158;44m┌─ ENC(35→8) ─┐\e[0m   \e[38;2;255;190;70m┌─ 2D LATENT ─┐\e[0m   \e[38;2;80;250;123m┌─ DEC(2→8→35) ─┐\e[0m"
        elif (( row == 1 )); then
            local zbox
            printf -v zbox '%5s,%5s' "$cz0_s" "$cz1_s"
            buf+="\e[38;2;0;212;255m│\e[1;37m Digit${near_d} \e[0;38;2;0;212;255m│─▶ \e[0m\e[38;2;255;158;44m│\e[1;37m 8 tanh      \e[0;38;2;255;158;44m│─▶ \e[0m\e[38;2;255;190;70m│\e[1;37m ${zbox} \e[0;38;2;255;190;70m│─▶ \e[0m\e[38;2;80;250;123m│\e[1;37m Live 5×7 Out  \e[0;38;2;80;250;123m│\e[0m"
        elif (( row == 2 )); then
            buf+="\e[38;2;0;212;255m└────────┘\e[0m   \e[38;2;255;158;44m└─────────────┘\e[0m   \e[38;2;255;190;70m└─────────────┘\e[0m   \e[38;2;80;250;123m└───────────────┘\e[0m"
        elif (( row == 3 )); then
            buf+="\e[1;37mNEAREST (${near_d})\e[0m   \e[1;38;2;0;212;255mDECODED @ ┼\e[0m    \e[38;2;110;120;140mDecH│  w_z0   w_z1   b_d1 │ H_dec (tanh)\e[0m"
        elif (( row >= 4 && row <= 10 )); then
            local gr=$(( row - 4 ))
            # Nearest real digit 5x7
            for ((col = 0; col < 5; col++)); do
                idx=$(( gr * 5 + col ))
                if (( CLEAN_T[near_d*IN + idx] > 512 )); then buf+="\e[48;2;80;250;123m  \e[0m"
                else buf+="\e[48;2;28;34;46m  \e[0m"; fi
            done
            buf+="   "
            # Live Decoded 5x7 at (CUR_Z0, CUR_Z1) with continuous cyan intensity!
            for ((col = 0; col < 5; col++)); do
                idx=$(( gr * 5 + col ))
                px_rgb "${OUT_PX[idx]}"
                buf+="${PX_BG}  \e[0m"
            done
            buf+="    "
            # Live Decoder Hidden Matrix row h = gr (0..6)
            h=$gr
            fmt_signed "${WD1[h*2]}";   local wz0=$SFMT_COL
            fmt_signed "${WD1[h*2+1]}"; local wz1=$SFMT_COL
            fmt_signed "${BD1[h]}";     local bd1=$SFMT_COL
            fmt_signed "${HD[h]}";      local hdc=$SFMT_COL
            buf+="\e[1;37mD${h}\e[0m  │${wz0} ${wz1} ${bd1} │ ${hdc}"
        elif (( row == 11 )); then
            h=7
            fmt_signed "${WD1[h*2]}";   local wz0=$SFMT_COL
            fmt_signed "${WD1[h*2+1]}"; local wz1=$SFMT_COL
            fmt_signed "${BD1[h]}";     local bd1=$SFMT_COL
            fmt_signed "${HD[h]}";      local hdc=$SFMT_COL
            buf+="\e[38;2;120;130;150m(Real ref)   (Live morph)   \e[0m\e[1;37mD7\e[0m  │${wz0} ${wz1} ${bd1} │ ${hdc}"
        elif (( row == 12 )); then
            buf+="\e[38;2;110;120;140mLEARNED 2D COORDINATES (0–4):\e[0m "
            for ((d = 0; d < 5; d++)); do
                fmt_q10 "${LAT_Z0[d]}"; local a=$FMT; fmt_q10 "${LAT_Z1[d]}"; local b=$FMT
                buf+="\e[1;37m${d}\e[38;2;130;140;160m(${a},${b}) "
            done
        elif (( row == 13 )); then
            buf+="\e[38;2;110;120;140mLEARNED 2D COORDINATES (5–9):\e[0m "
            for ((d = 5; d < 10; d++)); do
                fmt_q10 "${LAT_Z0[d]}"; local a=$FMT; fmt_q10 "${LAT_Z1[d]}"; local b=$FMT
                buf+="\e[1;37m${d}\e[38;2;130;140;160m(${a},${b}) "
            done
        fi
        buf+="\e[K\n"
    done

    buf+="   \e[38;2;120;130;150m-1.0               z0 = 0.0             +1.0\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mRECON ERROR (MSE)\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local bins=$(( n < 90 ? n : 90 ))
    for ((k = 0; k < bins; k++)); do
        local src=$(( n <= 90 ? k : (k * (n - 1)) / (bins - 1) ))
        local lv=${LOSS_HIST[src]}
        local idx=$(( (lv * 7) / MAX_LOSS ))
        (( idx > 7 )) && idx=7; (( idx < 0 )) && idx=0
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

train_model() {
    local epoch i j tmp k d total_loss avg_loss cur_lr
    init_weights
    LAST_LOSS=0; AVG_PX_PCT=0
    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        total_loss=0
        cur_lr=$(( (LR * (100 - (35 * epoch) / EPOCHS)) / 100 ))
        for ((i = 9; i > 0; i--)); do
            j=$(( RANDOM % (i + 1) ))
            tmp=${ORDER[i]}; ORDER[i]=${ORDER[j]}; ORDER[j]=$tmp
        done
        for ((k = 0; k < 10; k++)); do
            d=${ORDER[k]}
            train_sample "$d" "$cur_lr"
            (( total_loss += SAMPLE_LOSS ))
        done
        avg_loss=$(( total_loss / 10 ))
        LAST_LOSS=$avg_loss
        if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
            LOSS_HIST+=("$avg_loss")
            (( avg_loss > MAX_LOSS )) && MAX_LOSS=$avg_loss
            eval_latent_map
            CUR_Z0=${LAT_Z0[epoch % 10]}
            CUR_Z1=${LAT_Z1[epoch % 10]}
            if (( epoch == 1 || epoch % 18 == 0 || epoch == EPOCHS )); then
                fmt_q10 "$avg_loss"; local ls=$FMT
                if (( epoch == EPOCHS )); then
                    push_log "[Ep ${epoch}] Finished! 2D bottleneck reconstructs ${AVG_PX_PCT}% of all 350 pixels (MSE=${ls}). Try [WASD] or [m]!"
                else
                    push_log "[Ep ${epoch}] Reconstruction MSE=${ls} | Pixel Match=${AVG_PX_PCT}% — digits separating across 2D latent map!"
                fi
            fi
            if (( DEMO_MODE == 0 )); then
                local msg="Training 35→8→2→8→35 Autoencoder (Watch 0–9 spread out on 2D map) | Pace: ${PACE}s"
                (( STEP_MODE == 1 )) && msg="STEP MODE: [Space] Next epoch  [c] Continue  [q] Quit"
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

train_model
CUR_Z0=$(( (LAT_Z0[0] + LAT_Z0[8]) / 2 ))
CUR_Z1=$(( (LAT_Z1[0] + LAT_Z1[8]) / 2 ))

if (( DEMO_MODE == 1 )); then
    push_log "[Morph] Positioned cursor midway between Digit 0 and Digit 8 to decode a live latent hybrid!"
    render "DEMO" "$EPOCHS" "$LAST_LOSS" "Demo complete (2D bottleneck pixel match: ${AVG_PX_PCT}%). Run without --demo to morph live!"
    exit 0
fi

STATUS="[WASD/Arrows] Walk 2D Space  [0-9] Jump to Digit  [m] Auto-Morph Glide  [f/g] Pace  [r] Retrain  [?] Manual  [q] Quit"
while true; do
    if (( SHOW_HELP == 1 )); then render_help_overlay
    else render "MORPH" "$EPOCHS" "$LAST_LOSS" "$STATUS"; fi
    IFS= read -rsn1 key || break
    if [[ "$key" == $'\e' ]]; then
        IFS= read -rsn2 -t 0.05 seq || seq=""
        case "$seq" in "[A") key="w" ;; "[B") key="s" ;; "[C") key="d" ;; "[D") key="a" ;; esac
    fi
    if (( SHOW_HELP == 1 )); then SHOW_HELP=0; printf '\e[2J'; continue; fi
    case "$key" in
        w|W) (( CUR_Z1 < 980 )) && (( CUR_Z1 += 96 )) ;;
        s|S) (( CUR_Z1 > -980 )) && (( CUR_Z1 -= 96 )) ;;
        a|A) (( CUR_Z0 > -980 )) && (( CUR_Z0 -= 96 )) ;;
        d|D) (( CUR_Z0 < 980 )) && (( CUR_Z0 += 96 )) ;;
        [0-9])
            CUR_Z0=${LAT_Z0[key]}; CUR_Z1=${LAT_Z1[key]}
            push_log "[Jump] Snapped cursor to Digit ${key} (${DIG_MATCH[key]}/35 pixels matched)."
            ;;
        m|M)
            tgt=$(( RANDOM % 10 ))
            sz0=$CUR_Z0; sz1=$CUR_Z1; tz0=${LAT_Z0[tgt]}; tz1=${LAT_Z1[tgt]}
            push_log "[Morph] Gliding smoothly through 2D latent space toward Digit ${tgt}..."
            for ((step = 1; step <= 14; step++)); do
                CUR_Z0=$(( sz0 + ((tz0 - sz0) * step) / 14 ))
                CUR_Z1=$(( sz1 + ((tz1 - sz1) * step) / 14 ))
                render "GLIDE" "$EPOCHS" "$LAST_LOSS" "Auto-morphing through latent space toward Digit ${tgt} (${step}/14)..."
                read -rt 0.08 <> <(:) || true
            done
            ;;
        f|F) PACE="0.02"; push_log "[Pace] Animation delay set to 0.02s." ;;
        g|G) PACE="0.16"; push_log "[Pace] Animation delay set to 0.16s (lecture pace)." ;;
        r|R) train_model ;;
        "?") SHOW_HELP=1 ;;
        q|Q) break ;;
    esac
done
