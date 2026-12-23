#!/usr/bin/env bash
# 04_bashlm.sh — Stage 4 (Desktop Textbook Edition): Pure-Bash Self-Attention Mini-LLM
# Ideal terminal size: 130+ columns × 42+ rows.
# Architecture (Real Mini-Transformer Block in Q10 Fixed-Point):
#   Token+Pos Embeddings (D=4, T=4) → Single-Head Causal Self-Attention (Q/K/V + EXP_LUT Softmax)
#   → Residual Concat [X_last, CTX] (8-dim) → FFN (8→8, Elliot tanh) → LM Head (8→V) + Temp Sampling
# Features:
#   - Directional textbook Transformer computation DAG (E+P → Q/K/V → Q·Kᵀ/4 → α → CTX → FFN → Softmax)
#   - Live Numeric Self-Attention Tensor Matrix: X[4×4], Q[4], K[4×4], Q·K/4, α%, V[4×4], CTX[4]
#   - Top-10 Next-Token Softmax Probability Bars with exact raw logits z & live Temperature τ dial
#   - Rolling 5-line Plain-English Math Narrator Log + deliberate pacing (--pace/--slow/--step)
#   - Plain-language --manual and interactive [?] textbook help overlay
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
CORPUS_NAME="zen"
CORPUS_FILE=""
LOAD_FILE=""
WEIGHTS_FILE="bashlm.weights"
DEMO_MODE=0
STEP_MODE=0
PACE="0.08"
EPOCHS_OVERRIDE=0
TEMP_Q10=560        # Default temperature = 0.55 in Q10 (1024 = 1.00)

print_manual() {
    cat <<'EOF'
================================================================================
 STAGE 4 MANUAL · BASH-LM (Character-Level Self-Attention Mini-LLM in Pure Bash)
================================================================================

1. WHAT THIS PROGRAM IS (IN PLAIN ENGLISH)
   Real-world analog: a microscopic autocomplete & creative text generator
   (like a tiny character-level GPT) trained from scratch on a short corpus of
   Unix proverbs, shell pipe idioms, neural haikus, or starship names — or any
   short text file you pass via --file.

   Every time it predicts the next character from the last 4 characters, it runs
   a real single-head Transformer block in pure Bash integer math:
     1) EMBED: Look up a 4-number vector for each character + its slot position.
     2) SELF-ATTENTION: Turn the newest character (t=3) into a Query (Q), and
        all 4 characters into Keys (K) and Values (V). Compute dot-product
        similarity (Q · K[t]) / 4, pass through pure-Bash EXP_LUT Softmax to get
        attention weights α0..α3, and blend CTX = Σ α[t] · V[t].
     3) FFN + LM HEAD: Combine the newest character with CTX ([X3 ‖ CTX], 8-dim),
        pass through an 8-neuron hidden layer, score all V characters, divide by
        Temperature τ, and sample the next character!

2. HOW TO READ THE SCREEN (IDEAL TERMINAL: 130+ cols × 42+ rows)
   • UPPER LEFT — TRANSFORMER FLOW DAG, ATTENTION SPOTLIGHT & STREAM BOX:
     Directional diagram of the exact forward pipeline, heat-colored 4-char
     context window (brighter gold = higher attention weight α), and live
     generated text stream.
   • UPPER RIGHT — TOP-10 NEXT-TOKEN SOFTMAX BARS:
     Shows the 10 most likely next characters, their raw score logit (z), their
     probability bar after Temperature τ, and ◀ PICKED on the sampled character.
   • MIDDLE — LIVE NUMERIC SELF-ATTENTION TENSOR MATRIX:
     The actual decimal numbers inside X (4×4), active Query Q, Keys K (4×4),
     dot-product score Q·K/4, attention %, Values V (4×4), and the resulting
     blended Context vector CTX = Σ α·V! You can check the dot products by hand!
   • BOTTOM — SURPRISE (NLL LOSS) CURVE & 5-LINE PLAIN-ENGLISH NARRATOR LOG:
     NLL = -ln(p_correct): ~3.00 = blind random guess; < 0.80 = strong structure.

3. INTERACTIVE CONTROLS
   [Space]     Generate 1 character at a time (inspect live Q/K/V & probs!)
   [g]         Stream 40 characters live with attention spotlight animation
   [[] / []]   Cool / Heat Temperature τ (lower = deterministic, higher = wild)
   [p]         Type your own custom seed prompt (e.g., "pure", "cat ", "nova")
   [1]..[4]    Switch corpus & retrain (1:Unix Zen, 2:Haiku, 3:Shell, 4:Names)
   [,] / [.]   Faster (0.02s) / Slower (0.18s) training animation pace
   [s]         Save trained Transformer weights to bashlm.weights (--load)
   [?]         Toggle this plain-language guide inside the TUI
   [q]         Quit cleanly

4. CLI FLAGS
   --corpus zen|haiku|shell|names   Select built-in training text
   --file PATH                      Train on your own text file (first 140 chars)
   --load FILE                      Skip training and load saved weights
   --temp Q10                       Initial temperature (1024=1.00, 380=0.37)
   --pace SEC | --slow | --fast     Delay per rendered frame (default: 0.08s)
   --step                           Pause each rendered epoch (Space to step)
   --epochs N                       Override training epochs (default: 26)
   --demo                           Headless train + 60-char sample snapshot
   --manual                         Print this guide and exit

5. HONEST NOTES & LIMITATIONS (READ THIS!)
   • This is a ~390-parameter, 1-layer, 4-character-context character model
     trained on ~90 characters — NOT a frontier LLM! It learns local spelling,
     word patterns, and creative recombination (e.g., inventing plausible new
     starship names like "lyrius" or "polora"), not world knowledge or logic.
   • Because the context window is only 4 characters (T=4), it cannot remember
     words from earlier in a sentence and may occasionally loop (e.g., "uniq; |").
   • EXP_LUT uses a 65-entry interpolated Q10 lookup table (accurate to <0.1%).
================================================================================
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --corpus) shift; CORPUS_NAME="${1:-zen}" ;;
        --file)   shift; CORPUS_FILE="${1:-}" ;;
        --load)   shift; LOAD_FILE="${1:-$WEIGHTS_FILE}" ;;
        --pace)   shift; PACE="${1:-0.08}" ;;
        --slow)   PACE="0.22" ;;
        --fast)   PACE="0" ;;
        --step)   STEP_MODE=1; PACE="0" ;;
        --epochs) shift; EPOCHS_OVERRIDE="${1:-26}" ;;
        --temp)   shift; TEMP_Q10="${1:-380}" ;;
        --demo)   DEMO_MODE=1; PACE="0" ;;
        --manual|-h|--help) print_manual; exit 0 ;;
    esac
    shift
done

# --- Fixed-Point & Transformer Constants (Q10: 1.0 = 1024) ---
S=1024
D=4
T=4
FFN=8
EPOCHS=26
(( EPOCHS_OVERRIDE > 0 )) && EPOCHS=$EPOCHS_OVERRIDE
RENDER_EVERY=2

EXP_LUT=(1024 904 797 704 621 548 484 427 377 332 293 259 228 202 178 157 139 122 108 95 84 74 65 58 51 45 40 35 31 27 24 21 19 17 15 13 11 10 9 8 7 6 5 5 4 4 3 3 3 2 2 2 2 1 1 1 1 1 1 1 1 0 0 0 0)
NLL_LUT=(4096 3549 2839 2424 2129 1901 1714 1556 1420 1299 1191 1093 1004 922 847 776 710 648 589 534 481 431 384 338 295 253 213 174 137 101 66 33 0)
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

CORPUS_TEXT=""
CORPUS_LABEL=""
CORPUS_STORY=""
SEED_DEFAULT=""
LOG_LINES=()
SHOW_HELP=0

push_log() {
    LOG_LINES+=("$1")
    local n=${#LOG_LINES[@]}
    (( n > 5 )) && LOG_LINES=("${LOG_LINES[@]:n-5:5}")
}

load_corpus() {
    local name=$1
    if [[ -n "$CORPUS_FILE" && -f "$CORPUS_FILE" ]]; then
        CORPUS_LABEL="FILE: ${CORPUS_FILE}"
        CORPUS_STORY="Custom user text corpus"
        IFS= read -r -d '' CORPUS_TEXT < "$CORPUS_FILE" || true
        CORPUS_TEXT="${CORPUS_TEXT:0:140}"
        SEED_DEFAULT="${CORPUS_TEXT:0:4}"
        return
    fi
    case "$name" in
        zen)
            CORPUS_LABEL="Unix Zen"
            CORPUS_STORY="Short software proverbs (learns word endings & rhythm)"
            CORPUS_TEXT="pure bash runs fast. small code pipes clean. pure code thinks deep. small bash runs clean. "
            SEED_DEFAULT="pure"
            ;;
        haiku)
            CORPUS_LABEL="Neural Haiku"
            CORPUS_STORY="Poetic terminal lines separated by /"
            CORPUS_TEXT="bright sparks in shell / quiet waves learn to speak / bright waves in shell / quiet sparks think / "
            SEED_DEFAULT="brig"
            ;;
        shell)
            CORPUS_LABEL="Shell Pipes"
            CORPUS_STORY="Unix CLI pipeline autocomplete (cat | grep | sort | uniq)"
            CORPUS_TEXT="cat log | grep err | sort | uniq; cat log | grep ok | sort; ls src | grep sh | uniq; "
            SEED_DEFAULT="cat "
            ;;
        names)
            CORPUS_LABEL="Starship Names"
            CORPUS_STORY="Sci-fi name generator (creative syllable recombination)"
            CORPUS_TEXT="nova, vega, lyra, astra, orion, solis, velor, kairo, lumina, polaris, altair, nova, lyra, "
            SEED_DEFAULT="nova"
            ;;
        *)
            CORPUS_LABEL="Unix Zen"
            CORPUS_STORY="Short software proverbs (learns word endings & rhythm)"
            CORPUS_TEXT="pure bash runs fast. small code pipes clean. pure code thinks deep. small bash runs clean. "
            SEED_DEFAULT="pure"
            ;;
    esac
}

VOCAB_CHARS=()
declare -A CHAR_TO_ID=()
DATA_IDS=()
V=0
N_DATA=0

build_vocab() {
    local text=$1 len=${#1} i ch
    VOCAB_CHARS=()
    CHAR_TO_ID=()
    DATA_IDS=()
    V=0
    for ((i = 0; i < len; i++)); do
        ch="${text:i:1}"
        if [[ -z "${CHAR_TO_ID[$ch]+x}" ]]; then
            CHAR_TO_ID[$ch]=$V
            VOCAB_CHARS[V]="$ch"
            (( V++ ))
        fi
        DATA_IDS[i]=${CHAR_TO_ID[$ch]}
    done
    N_DATA=$len
}

glyph_of() {
    local ch=$1
    if [[ "$ch" == " " ]]; then GLYPH="␣"
    elif [[ "$ch" == $'\n' ]]; then GLYPH="↵"
    else GLYPH="$ch"; fi
}

exp_neg_q10() {
    local neg=$(( -$1 ))
    if (( neg <= 0 )); then EXP_VAL=1024; return; fi
    if (( neg >= 8192 )); then EXP_VAL=0; return; fi
    local idx=$(( neg >> 7 ))
    local rem=$(( neg & 127 ))
    local e0=${EXP_LUT[idx]}
    local e1=${EXP_LUT[idx + 1]}
    EXP_VAL=$(( e0 - ((e0 - e1) * rem) / 128 ))
}

SM_IN=()
SM_OUT=()
softmax_q10() {
    local n=$1 temp=$2 i maxv sum=0 diff
    maxv=${SM_IN[0]}
    for ((i = 1; i < n; i++)); do
        (( SM_IN[i] > maxv )) && maxv=${SM_IN[i]}
    done
    for ((i = 0; i < n; i++)); do
        diff=$(( ((SM_IN[i] - maxv) * S) / temp ))
        exp_neg_q10 "$diff"
        SM_OUT[i]=$EXP_VAL
        (( sum += EXP_VAL ))
    done
    (( sum <= 0 )) && sum=1
    for ((i = 0; i < n; i++)); do
        SM_OUT[i]=$(( (SM_OUT[i] * S) / sum ))
    done
}

# --- Model Parameters & Forward Cache ---
E=() P=() WQ=() WK=() WV=() WF=() BF=() WO=() BO=()
X=() Q=() K=() VAL=() SC=() ALPHA=() F_IN=() H=() Z=() PROB=()
CTX_IDS=()
LOSS_HIST=()
MAX_LOSS=1
N_PARAMS=0

init_weights() {
    local i
    E=() P=() WQ=() WK=() WV=() WF=() BF=() WO=() BO=()
    for ((i = 0; i < V * 4; i++)); do E[i]=$(( (RANDOM % 561) - 280 )); done
    for ((i = 0; i < 16; i++)); do
        P[i]=$(( (RANDOM % 361) - 180 ))
        WQ[i]=$(( (RANDOM % 401) - 200 ))
        WK[i]=$(( (RANDOM % 401) - 200 ))
        WV[i]=$(( (RANDOM % 401) - 200 ))
    done
    for ((i = 0; i < 4; i++)); do (( WV[i*4 + i] += 380 )); done
    for ((i = 0; i < 64; i++)); do WF[i]=$(( (RANDOM % 561) - 280 )); done
    for ((i = 0; i < 8; i++)); do BF[i]=$(( (RANDOM % 161) - 80 )); done
    for ((i = 0; i < V * 8; i++)); do WO[i]=$(( (RANDOM % 401) - 200 )); done
    for ((i = 0; i < V; i++)); do BO[i]=0; done
    N_PARAMS=$(( V*4 + 16 + 48 + 64 + 8 + V*8 + V ))
    LOSS_HIST=()
    MAX_LOSS=1
    LOG_LINES=()
    push_log "[Init] Built vocab of V=${V} chars from ${N_DATA}-char '${CORPUS_LABEL}' corpus (${N_PARAMS} trainable params)."
    push_log "[Math] Self-Attention: Score[t] = (Q · K[t])/4 → Softmax α → CTX = Σ α·V → FFN(8) → Next-Char Softmax."
}

forward() {
    local temp=${1:-$S}
    local t eb pb xb wb x0 x1 x2 x3 z az h v

    for ((t = 0; t < 4; t++)); do
        eb=$(( CTX_IDS[t] * 4 ))
        pb=$(( t * 4 ))
        X[pb]=$(( E[eb] + P[pb] ))
        X[pb+1]=$(( E[eb+1] + P[pb+1] ))
        X[pb+2]=$(( E[eb+2] + P[pb+2] ))
        X[pb+3]=$(( E[eb+3] + P[pb+3] ))
    done

    x0=${X[12]}; x1=${X[13]}; x2=${X[14]}; x3=${X[15]}
    Q[0]=$(( (WQ[0]*x0  + WQ[1]*x1  + WQ[2]*x2  + WQ[3]*x3)  / S ))
    Q[1]=$(( (WQ[4]*x0  + WQ[5]*x1  + WQ[6]*x2  + WQ[7]*x3)  / S ))
    Q[2]=$(( (WQ[8]*x0  + WQ[9]*x1  + WQ[10]*x2 + WQ[11]*x3) / S ))
    Q[3]=$(( (WQ[12]*x0 + WQ[13]*x1 + WQ[14]*x2 + WQ[15]*x3) / S ))
    local q0=${Q[0]} q1=${Q[1]} q2=${Q[2]} q3=${Q[3]}

    for ((t = 0; t < 4; t++)); do
        xb=$(( t * 4 ))
        x0=${X[xb]}; x1=${X[xb+1]}; x2=${X[xb+2]}; x3=${X[xb+3]}
        K[xb]=$((   (WK[0]*x0  + WK[1]*x1  + WK[2]*x2  + WK[3]*x3)  / S ))
        K[xb+1]=$(( (WK[4]*x0  + WK[5]*x1  + WK[6]*x2  + WK[7]*x3)  / S ))
        K[xb+2]=$(( (WK[8]*x0  + WK[9]*x1  + WK[10]*x2 + WK[11]*x3) / S ))
        K[xb+3]=$(( (WK[12]*x0 + WK[13]*x1 + WK[14]*x2 + WK[15]*x3) / S ))
        VAL[xb]=$((   (WV[0]*x0  + WV[1]*x1  + WV[2]*x2  + WV[3]*x3)  / S ))
        VAL[xb+1]=$(( (WV[4]*x0  + WV[5]*x1  + WV[6]*x2  + WV[7]*x3)  / S ))
        VAL[xb+2]=$(( (WV[8]*x0  + WV[9]*x1  + WV[10]*x2 + WV[11]*x3) / S ))
        VAL[xb+3]=$(( (WV[12]*x0 + WV[13]*x1 + WV[14]*x2 + WV[15]*x3) / S ))
        SC[t]=$(( (q0*K[xb] + q1*K[xb+1] + q2*K[xb+2] + q3*K[xb+3]) / (S * 4) ))
        SM_IN[t]=${SC[t]}
    done

    softmax_q10 4 "$S"
    local a0=${SM_OUT[0]} a1=${SM_OUT[1]} a2=${SM_OUT[2]} a3=${SM_OUT[3]}
    ALPHA=("$a0" "$a1" "$a2" "$a3")

    F_IN[0]=${X[12]}; F_IN[1]=${X[13]}; F_IN[2]=${X[14]}; F_IN[3]=${X[15]}
    F_IN[4]=$(( (a0*VAL[0] + a1*VAL[4] + a2*VAL[8]  + a3*VAL[12]) / S ))
    F_IN[5]=$(( (a0*VAL[1] + a1*VAL[5] + a2*VAL[9]  + a3*VAL[13]) / S ))
    F_IN[6]=$(( (a0*VAL[2] + a1*VAL[6] + a2*VAL[10] + a3*VAL[14]) / S ))
    F_IN[7]=$(( (a0*VAL[3] + a1*VAL[7] + a2*VAL[11] + a3*VAL[15]) / S ))

    local f0=${F_IN[0]} f1=${F_IN[1]} f2=${F_IN[2]} f3=${F_IN[3]}
    local f4=${F_IN[4]} f5=${F_IN[5]} f6=${F_IN[6]} f7=${F_IN[7]}
    for ((h = 0; h < 8; h++)); do
        wb=$(( h * 8 ))
        z=$(( (WF[wb]*f0 + WF[wb+1]*f1 + WF[wb+2]*f2 + WF[wb+3]*f3 + WF[wb+4]*f4 + WF[wb+5]*f5 + WF[wb+6]*f6 + WF[wb+7]*f7) / S + BF[h] ))
        az=$(( z < 0 ? -z : z ))
        H[h]=$(( (z * S) / (S + az) ))
    done

    local h0=${H[0]} h1=${H[1]} h2=${H[2]} h3=${H[3]}
    local h4=${H[4]} h5=${H[5]} h6=${H[6]} h7=${H[7]}
    for ((v = 0; v < V; v++)); do
        wb=$(( v * 8 ))
        Z[v]=$(( BO[v] + (WO[wb]*h0 + WO[wb+1]*h1 + WO[wb+2]*h2 + WO[wb+3]*h3 + WO[wb+4]*h4 + WO[wb+5]*h5 + WO[wb+6]*h6 + WO[wb+7]*h7) / S ))
        SM_IN[v]=${Z[v]}
    done
    softmax_q10 "$V" "$temp"
    for ((v = 0; v < V; v++)); do PROB[v]=${SM_OUT[v]}; done
}

train_step() {
    local target=$1 lr_o=$2 lr_f=$3 lr_a=$4 lr_e=$5
    local v h d t wb xb eb pb dz ah om deriv dot_a scg

    forward "$S"

    local p_idx=$(( (PROB[target] * 32 + 512) / S ))
    (( p_idx > 32 )) && p_idx=32; (( p_idx < 0 )) && p_idx=0
    STEP_LOSS=${NLL_LUT[p_idx]}

    local -a dH=(0 0 0 0 0 0 0 0)
    local h0=${H[0]} h1=${H[1]} h2=${H[2]} h3=${H[3]}
    local h4=${H[4]} h5=${H[5]} h6=${H[6]} h7=${H[7]}
    for ((v = 0; v < V; v++)); do
        dz=$(( (v == target ? S : 0) - PROB[v] ))
        wb=$(( v * 8 ))
        (( dH[0]+=dz*WO[wb],   dH[1]+=dz*WO[wb+1], dH[2]+=dz*WO[wb+2], dH[3]+=dz*WO[wb+3],
           dH[4]+=dz*WO[wb+4], dH[5]+=dz*WO[wb+5], dH[6]+=dz*WO[wb+6], dH[7]+=dz*WO[wb+7],
           BO[v]    += (lr_o * dz) / S,
           WO[wb]   += (lr_o * dz * h0) / (S * S), WO[wb+1] += (lr_o * dz * h1) / (S * S),
           WO[wb+2] += (lr_o * dz * h2) / (S * S), WO[wb+3] += (lr_o * dz * h3) / (S * S),
           WO[wb+4] += (lr_o * dz * h4) / (S * S), WO[wb+5] += (lr_o * dz * h5) / (S * S),
           WO[wb+6] += (lr_o * dz * h6) / (S * S), WO[wb+7] += (lr_o * dz * h7) / (S * S) ))
    done

    local -a dF=(0 0 0 0 0 0 0 0)
    local f0=${F_IN[0]} f1=${F_IN[1]} f2=${F_IN[2]} f3=${F_IN[3]}
    local f4=${F_IN[4]} f5=${F_IN[5]} f6=${F_IN[6]} f7=${F_IN[7]}
    for ((h = 0; h < 8; h++)); do
        ah=${H[h]}; (( ah < 0 )) && ah=$(( -ah ))
        om=$(( S - ah ))
        deriv=$(( (om * om) / S + 28 ))
        local dhv=$(( ( (dH[h] / S) * deriv ) / S ))
        (( dhv > 1400 )) && dhv=1400; (( dhv < -1400 )) && dhv=-1400
        wb=$(( h * 8 ))
        (( dF[0]+=dhv*WF[wb],   dF[1]+=dhv*WF[wb+1], dF[2]+=dhv*WF[wb+2], dF[3]+=dhv*WF[wb+3],
           dF[4]+=dhv*WF[wb+4], dF[5]+=dhv*WF[wb+5], dF[6]+=dhv*WF[wb+6], dF[7]+=dhv*WF[wb+7],
           BF[h]    += (lr_f * dhv) / S,
           WF[wb]   += (lr_f * dhv * f0) / (S * S), WF[wb+1] += (lr_f * dhv * f1) / (S * S),
           WF[wb+2] += (lr_f * dhv * f2) / (S * S), WF[wb+3] += (lr_f * dhv * f3) / (S * S),
           WF[wb+4] += (lr_f * dhv * f4) / (S * S), WF[wb+5] += (lr_f * dhv * f5) / (S * S),
           WF[wb+6] += (lr_f * dhv * f6) / (S * S), WF[wb+7] += (lr_f * dhv * f7) / (S * S) ))
    done
    local df0=$((dF[0]/S)) df1=$((dF[1]/S)) df2=$((dF[2]/S)) df3=$((dF[3]/S))
    local dc0=$((dF[4]/S)) dc1=$((dF[5]/S)) dc2=$((dF[6]/S)) dc3=$((dF[7]/S))

    local -a dX=(0 0 0 0  0 0 0 0  0 0 0 0  "$df0" "$df1" "$df2" "$df3")

    local -a dA=()
    dot_a=0
    for ((t = 0; t < 4; t++)); do
        xb=$(( t * 4 ))
        dA[t]=$(( (dc0*VAL[xb] + dc1*VAL[xb+1] + dc2*VAL[xb+2] + dc3*VAL[xb+3]) / S ))
        (( dot_a += (ALPHA[t] * dA[t]) / S ))
    done

    local dq0=0 dq1=0 dq2=0 dq3=0
    local -a dSC=()
    for ((t = 0; t < 4; t++)); do
        scg=$(( (ALPHA[t] * (dA[t] - dot_a)) / S ))
        dSC[t]=$scg
        xb=$(( t * 4 ))
        (( dq0+=scg*K[xb], dq1+=scg*K[xb+1], dq2+=scg*K[xb+2], dq3+=scg*K[xb+3] ))
    done
    local -a dQ=( $((dq0/(S*4))) $((dq1/(S*4))) $((dq2/(S*4))) $((dq3/(S*4))) )

    local x0=${X[12]} x1=${X[13]} x2=${X[14]} x3=${X[15]}
    for ((d = 0; d < 4; d++)); do
        local dqv=${dQ[d]}
        wb=$(( d * 4 ))
        (( dX[12]+=(dqv*WQ[wb])/S, dX[13]+=(dqv*WQ[wb+1])/S, dX[14]+=(dqv*WQ[wb+2])/S, dX[15]+=(dqv*WQ[wb+3])/S,
           WQ[wb]  +=(lr_a*dqv*x0)/(S*S), WQ[wb+1]+=(lr_a*dqv*x1)/(S*S),
           WQ[wb+2]+=(lr_a*dqv*x2)/(S*S), WQ[wb+3]+=(lr_a*dqv*x3)/(S*S) ))
    done

    local -a dC=( "$dc0" "$dc1" "$dc2" "$dc3" )
    for ((t = 0; t < 4; t++)); do
        xb=$(( t * 4 ))
        x0=${X[xb]}; x1=${X[xb+1]}; x2=${X[xb+2]}; x3=${X[xb+3]}
        scg=${dSC[t]}
        local al=${ALPHA[t]}
        for ((d = 0; d < 4; d++)); do
            local dkv=$(( (scg * Q[d]) / (S * 4) ))
            local dvv=$(( (dC[d] * al) / S ))
            wb=$(( d * 4 ))
            (( dX[xb]  +=(dkv*WK[wb]   + dvv*WV[wb])/S,
               dX[xb+1]+=(dkv*WK[wb+1] + dvv*WV[wb+1])/S,
               dX[xb+2]+=(dkv*WK[wb+2] + dvv*WV[wb+2])/S,
               dX[xb+3]+=(dkv*WK[wb+3] + dvv*WV[wb+3])/S,
               WK[wb]  +=(lr_a*dkv*x0)/(S*S), WK[wb+1]+=(lr_a*dkv*x1)/(S*S),
               WK[wb+2]+=(lr_a*dkv*x2)/(S*S), WK[wb+3]+=(lr_a*dkv*x3)/(S*S),
               WV[wb]  +=(lr_a*dvv*x0)/(S*S), WV[wb+1]+=(lr_a*dvv*x1)/(S*S),
               WV[wb+2]+=(lr_a*dvv*x2)/(S*S), WV[wb+3]+=(lr_a*dvv*x3)/(S*S) ))
        done
    done

    for ((t = 0; t < 4; t++)); do
        eb=$(( CTX_IDS[t] * 4 ))
        pb=$(( t * 4 ))
        for ((d = 0; d < 4; d++)); do
            local gx=${dX[pb + d]}
            (( gx > 1200 )) && gx=1200; (( gx < -1200 )) && gx=-1200
            (( E[eb + d] += (lr_e * gx) / S, P[pb + d] += (lr_e * gx) / S ))
            (( E[eb + d] > 1600 )) && E[eb + d]=1600; (( E[eb + d] < -1600 )) && E[eb + d]=-1600
            (( P[pb + d] > 1200 )) && P[pb + d]=1200; (( P[pb + d] < -1200 )) && P[pb + d]=-1200
        done
    done
    for ((d = 0; d < 16; d++)); do
        (( WQ[d] > 1600 )) && WQ[d]=1600; (( WQ[d] < -1600 )) && WQ[d]=-1600
        (( WK[d] > 1600 )) && WK[d]=1600; (( WK[d] < -1600 )) && WK[d]=-1600
    done
}

sample_token() {
    local r=$(( RANDOM % S )) acc=0 v
    SAMPLED_ID=$(( V - 1 ))
    for ((v = 0; v < V; v++)); do
        (( acc += PROB[v] ))
        if (( r < acc )); then SAMPLED_ID=$v; return; fi
    done
    local best=-1
    for ((v = 0; v < V; v++)); do
        if (( PROB[v] > best )); then best=${PROB[v]}; SAMPLED_ID=$v; fi
    done
}

set_seed() {
    local seed=$1 len=${#1} i ch pad_id=${DATA_IDS[0]}
    CTX_IDS=()
    if (( len < T )); then
        for ((i = 0; i < T - len; i++)); do CTX_IDS[i]=$pad_id; done
        for ((i = 0; i < len; i++)); do
            ch="${seed:i:1}"
            CTX_IDS[T - len + i]=${CHAR_TO_ID[$ch]:-$pad_id}
        done
    else
        local start=$(( len - T ))
        for ((i = 0; i < T; i++)); do
            ch="${seed:start+i:1}"
            CTX_IDS[i]=${CHAR_TO_ID[$ch]:-$pad_id}
        done
    fi
    GEN_TEXT="$seed"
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

attn_rgb() {
    local a=$1 r g b
    (( a > 1024 )) && a=1024; (( a < 0 )) && a=0
    r=$(( 30  + (225 * a) / 1024 ))
    g=$(( 36  + (155 * a) / 1024 ))
    b=$(( 48  - (30  * a) / 1024 ))
    ATTN_BG="\e[48;2;${r};${g};${b}m"
}

render_help_overlay() {
    local buf=""
    buf+="\e[H\e[2J"
    buf+="\e[1;38;2;0;212;255m STAGE 4 · BASH-LM — PLAIN-ENGLISH TRANSFORMER TEXTBOOK GUIDE\e[0m\n\n"
    buf+=" \e[1;37mHOW SELF-ATTENTION WORKS (IN 4 STEPS):\e[0m\n"
    buf+="  1. Look up a 4-number vector for each of the last 4 characters + its slot position (X = E + P).\n"
    buf+="  2. Multiply the newest character X[3] by WQ to ask a 'Query' Q: 'what prior clue do I need?'\n"
    buf+="  3. Multiply every character X[0..3] by WK to get Keys K and by WV to get Values V.\n"
    buf+="     Dot product (Q·K[t])/4 → Softmax gives attention weights α0..α3 → blend CTX = Σ α[t]·V[t].\n"
    buf+="  4. Feed [X[3] ‖ CTX] through an 8-neuron FFN and score all V characters → divide by Temp τ → sample!\n\n"
    buf+=" \e[1;37mREADING THE LIVE TENSOR TABLE:\e[0m\n"
    buf+="  • Check the Q vector printed above the table, multiply it element-wise by any row's Key K,\n"
    buf+="    add the 4 products and divide by 4 — you get that exact row's 'Q·K/4' attention score!\n\n"
    buf+=" \e[1;37mHONEST LIMITATIONS:\e[0m\n"
    buf+="  • ~390 parameters & 4-char window trained on ~90 chars: learns local spelling & syllable blending,\n"
    buf+="    NOT general knowledge. Short window means it can occasionally repeat loops like 'uniq; |'.\n\n"
    buf+=" \e[1;37mKEYS:\e[0m [Space] 1 Char  [g] Burst 40  [[/]] Temp τ  [p] Seed Prompt  [1-4] Corpus  [s] Save  [?] Close\n"
    printf '%b' "$buf"
}

# --- Render Desktop Textbook TUI (~130 cols × 40 rows, Zero Subshells) ---
GEN_TEXT=""
LAST_SAMPLED=-1

render() {
    local mode=$1 ep=$2 loss=$3 status_msg=$4
    local buf="" i k t ep_str temp_str loss_str pct_str bar_len

    local top_k=$(( V < 10 ? V : 10 ))
    local -a top_idx=() used=()
    for ((i = 0; i < V; i++)); do used[i]=0; done
    for ((k = 0; k < top_k; k++)); do
        local best=-1 bi=0
        for ((i = 0; i < V; i++)); do
            if (( used[i] == 0 && PROB[i] > best )); then best=${PROB[i]}; bi=$i; fi
        done
        top_idx[k]=$bi
        used[bi]=1
    done

    fmt_q10 "$loss"; loss_str=$FMT
    fmt_q10 "$TEMP_Q10"; temp_str=$FMT
    printf -v ep_str '%2d/%d' "$ep" "$EPOCHS"

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 4 · BASH-LM \e[0m\e[1;37mCausal Self-Attention Mini-LLM\e[0m \e[38;2;140;150;170m│ ${CORPUS_LABEL}: ${CORPUS_STORY} (${N_PARAMS} params)\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m Surprise (NLL):\e[1;38;2;80;250;123m ${loss_str}\e[38;2;100;110;130m (0=sure) \e[0m"
    buf+="\e[38;2;120;130;150m Temp τ:\e[1;38;2;255;100;200m ${temp_str} \e[0m"
    buf+="\e[38;2;120;130;150m Vocab:\e[37m V=${V} \e[0m"
    buf+="\e[38;2;120;130;150m Pace:\e[37m ${PACE}s\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"

    buf+=" \e[1;37mTRANSFORMER FLOW TREE, ATTENTION SPOTLIGHT & LIVE STREAM\e[0m          \e[38;2;55;62;80m│\e[0m \e[1;37mNEXT-TOKEN SOFTMAX (TOP ${top_k} · logit z & prob after τ)\e[0m\e[K\n"

    # 10 Rows: Left (65 visible cols) = Transformer DAG (0..3) + Spotlight (4..6) + Generated Stream (7..9); Right = Top-10 Softmax Bars
    for ((i = 0; i < 10; i++)); do
        buf+=" "
        if (( i == 0 )); then
            buf+="\e[38;2;0;212;255mTokens[0..3]\e[0m─▶\e[38;2;255;158;44mE+P(4×4)\e[0m─┬─▶\e[38;2;255;190;70mWQ─▶Q(t=3)\e[0m──┐                          "
        elif (( i == 1 )); then
            buf+="                       ├─▶\e[38;2;0;212;255mWK─▶K(4×4)\e[0m──┴─▶\e[38;2;255;158;44m(Q·Kᵀ)/4─▶α\e[0m─┐            "
        elif (( i == 2 )); then
            buf+="                       └─▶\e[38;2;80;250;123mWV─▶V(4×4)\e[0m───────────────┴─▶\e[38;2;80;250;123mCTX=Σα·V\e[0m    "
        elif (( i == 3 )); then
            buf+="\e[38;2;200;160;255m[X3‖CTX](8)\e[0m─▶\e[38;2;200;160;255mFFN(8→8)\e[0m─▶\e[38;2;80;250;123mLM Head(V)\e[0m─▶\e[38;2;255;100;200mSoftmax(z/τ)\e[0m─▶\e[1;37mNext Char\e[0m      "
        elif (( i == 4 )); then
            buf+="\e[38;2;130;140;160mSPOTLIGHT:\e[0m "
            for ((t = 0; t < T; t++)); do
                glyph_of "${VOCAB_CHARS[CTX_IDS[t]]}"
                attn_rgb "${ALPHA[t]}"
                if (( ALPHA[t] > 380 )); then buf+="${ATTN_BG}\e[1;30m   ${GLYPH}   \e[0m  "
                else buf+="${ATTN_BG}\e[1;37m   ${GLYPH}   \e[0m  "; fi
            done
            buf+="                  "
        elif (( i == 5 )); then
            buf+="           "
            for ((t = 0; t < T; t++)); do
                local ap=$(( (ALPHA[t] * 100 + 512) / S ))
                printf -v pct_str '  %3d%% ' "$ap"
                buf+="\e[38;2;255;190;70m${pct_str}\e[0m  "
            done
            buf+="                  "
        elif (( i == 6 )); then
            buf+="\e[38;2;110;120;140m           t=0      t=1      t=2      t=3(Q)                     \e[0m"
        elif (( i == 7 )); then
            buf+="\e[1;37mGENERATED TEXT STREAM:\e[0m                                           "
        elif (( i == 8 )); then
            local gl=${#GEN_TEXT}
            local slice_s=$(( gl > 120 ? gl - 120 : 0 ))
            local line1="${GEN_TEXT:slice_s:60}"
            line1="${line1//$'\n'/↵}"
            local pad1=""
            printf -v pad1 '%-60s' "$line1"
            buf+="\e[38;2;0;212;255m${pad1}\e[0m     "
        elif (( i == 9 )); then
            local gl=${#GEN_TEXT}
            local slice_s=$(( gl > 120 ? gl - 120 : 0 ))
            local line2=""
            (( gl - slice_s > 60 )) && line2="${GEN_TEXT:slice_s+60:60}"
            line2="${line2//$'\n'/↵}"
            local pad2=""
            printf -v pad2 '%-60s' "$line2"
            buf+="\e[1;38;2;80;250;123m${pad2}\e[0m     "
        fi

        buf+="\e[38;2;55;62;80m│\e[0m "

        # Right panel: Top-10 Next-Token Softmax Bars + Raw Logit z
        if (( i < top_k )); then
            local tid=${top_idx[i]}
            glyph_of "${VOCAB_CHARS[tid]}"
            local pv=${PROB[tid]}
            local pct=$(( (pv * 100 + 512) / S ))
            printf -v pct_str '%3d%%' "$pct"
            fmt_signed "${Z[tid]}"; local zc=$SFMT_COL
            bar_len=$(( (pv * 16) / S ))
            local rgb="0;212;255" mark="         "
            if (( tid == LAST_SAMPLED )); then
                rgb="80;250;123"; mark="\e[1;38;2;80;250;123m ◀ PICKED\e[0m"
            elif (( i == 0 )); then
                rgb="255;158;44"
            fi
            buf+="\e[1;37m'${GLYPH}'\e[0m ["
            for ((k = 0; k < 16; k++)); do
                if (( k < bar_len )); then buf+="\e[38;2;${rgb}m█\e[0m"
                else buf+="\e[38;2;50;56;70m░\e[0m"; fi
            done
            buf+="] ${pct_str} z:${zc}${mark}"
        fi
        buf+="\e[K\n"
    done

    # Zone 3: LIVE NUMERIC SELF-ATTENTION TENSOR MATRIX (X, Q, K, Q·K/4, α, V, CTX)
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    fmt_signed "${Q[0]}"; local q0c=$SFMT_COL; fmt_signed "${Q[1]}"; local q1c=$SFMT_COL
    fmt_signed "${Q[2]}"; local q2c=$SFMT_COL; fmt_signed "${Q[3]}"; local q3c=$SFMT_COL
    buf+=" \e[1;37mLIVE SELF-ATTENTION TENSORS (Check the math!)\e[0m  \e[38;2;255;190;70mActive Query Q(t=3) = [ ${q0c} ${q1c} ${q2c} ${q3c} ]\e[0m\e[K\n"
    buf+=" \e[38;2;110;120;140mSlot│Ch │     Embed X = E+P (d0..d3)    │       Key K = X·WK (d0..d3)    │ Q·K/4  │  α%  │     Value V = X·WV (d0..d3)\e[0m\e[K\n"
    for ((t = 0; t < 4; t++)); do
        local xb=$(( t * 4 ))
        glyph_of "${VOCAB_CHARS[CTX_IDS[t]]}"
        local ap=$(( (ALPHA[t] * 100 + 512) / S ))
        printf -v pct_str '%3d%%' "$ap"
        buf+="  t=${t}│ \e[1;37m${GLYPH}\e[0m │"
        for ((k = 0; k < 4; k++)); do fmt_signed "${X[xb+k]}"; buf+=" ${SFMT_COL}"; done
        buf+="   │"
        for ((k = 0; k < 4; k++)); do fmt_signed "${K[xb+k]}"; buf+=" ${SFMT_COL}"; done
        fmt_signed "${SC[t]}"; local scc=$SFMT_COL
        buf+="    │ ${scc} │ \e[1;38;2;255;190;70m${pct_str}\e[0m │"
        for ((k = 0; k < 4; k++)); do fmt_signed "${VAL[xb+k]}"; buf+=" ${SFMT_COL}"; done
        buf+="\e[K\n"
    done
    fmt_signed "${F_IN[4]}"; local c0c=$SFMT_COL; fmt_signed "${F_IN[5]}"; local c1c=$SFMT_COL
    fmt_signed "${F_IN[6]}"; local c2c=$SFMT_COL; fmt_signed "${F_IN[7]}"; local c3c=$SFMT_COL
    buf+=" \e[38;2;80;250;123mBlended Attention Context CTX = Σ α[t]·V[t] = [ ${c0c} ${c1c} ${c2c} ${c3c} ]\e[0m \e[38;2;120;130;150m→ concatenated with X[3] → FFN(8) → LM Head\e[0m\e[K\n"

    # Zone 4: NLL Loss Sparkline + Rolling 5-Line Plain-English Narrator Log
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mSURPRISE (NLL)\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local bins=$(( n < 92 ? n : 92 ))
    for ((k = 0; k < bins; k++)); do
        local src=$(( n <= 92 ? k : (k * (n - 1)) / (bins - 1) ))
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
    local epoch pos t total_loss steps avg_loss lr_o lr_f lr_a lr_e
    init_weights
    LAST_LOSS=0
    local n_windows=$(( N_DATA - T ))
    for ((epoch = 1; epoch <= EPOCHS; epoch++)); do
        local scale=$(( 100 - (50 * epoch) / EPOCHS ))
        lr_o=$(( (520 * scale) / 100 ))
        lr_f=$(( (440 * scale) / 100 ))
        lr_a=$(( (200 * scale) / 100 ))
        lr_e=$(( (380 * scale) / 100 ))

        total_loss=0; steps=0
        for ((pos = 0; pos < n_windows; pos++)); do
            CTX_IDS[0]=${DATA_IDS[pos]}; CTX_IDS[1]=${DATA_IDS[pos+1]}
            CTX_IDS[2]=${DATA_IDS[pos+2]}; CTX_IDS[3]=${DATA_IDS[pos+3]}
            train_step "${DATA_IDS[pos+T]}" "$lr_o" "$lr_f" "$lr_a" "$lr_e"
            (( total_loss += STEP_LOSS ))
            (( steps++ ))
        done
        avg_loss=$(( total_loss / (steps > 0 ? steps : 1) ))
        LAST_LOSS=$avg_loss
        if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
            LOSS_HIST+=("$avg_loss")
            (( avg_loss > MAX_LOSS )) && MAX_LOSS=$avg_loss
            if (( epoch == 1 || epoch % 6 == 0 || epoch == EPOCHS )); then
                fmt_q10 "$avg_loss"; local ls=$FMT
                if (( epoch == EPOCHS )); then
                    push_log "[Ep ${epoch}] Done! Surprise NLL dropped to ${ls}. Press [Space] to step char-by-char or [[/]] for Temp τ!"
                else
                    push_log "[Ep ${epoch}] Avg Surprise NLL=${ls} across ${steps} 4-char windows (LR scale=${scale}%)."
                fi
            fi
            if (( DEMO_MODE == 0 )); then
                set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1
                for ((t = 0; t < 32; t++)); do advance_ctx; generate_one; done
                local msg="Training Causal Self-Attention Mini-LLM (Watch Q/K/V tensors & sample quality improve) | Pace: ${PACE}s"
                (( STEP_MODE == 1 )) && msg="STEP MODE: [Space] Next rendered epoch  [c] Run continuously  [q] Quit"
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

generate_one() {
    forward "$TEMP_Q10"
    sample_token
    LAST_SAMPLED=$SAMPLED_ID
    GEN_TEXT+="${VOCAB_CHARS[SAMPLED_ID]}"
}

advance_ctx() {
    if (( LAST_SAMPLED >= 0 )); then
        CTX_IDS=( "${CTX_IDS[1]}" "${CTX_IDS[2]}" "${CTX_IDS[3]}" "$LAST_SAMPLED" )
    fi
}

load_corpus "$CORPUS_NAME"
build_vocab "$CORPUS_TEXT"

LAST_LOSS=0
if [[ -n "$LOAD_FILE" && -f "$LOAD_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$LOAD_FILE"
    N_PARAMS=$(( V*4 + 16 + 48 + 64 + 8 + V*8 + V ))
    push_log "[Load] Loaded ${N_PARAMS} Transformer weights from ${LOAD_FILE}."
else
    train_model
fi

if (( DEMO_MODE == 1 )); then
    set_seed "$SEED_DEFAULT"
    LAST_SAMPLED=-1
    for ((i = 0; i < 60; i++)); do advance_ctx; generate_one; done
    render "DEMO" "$EPOCHS" "$LAST_LOSS" "Demo complete | Sampled 60 chars at τ=${TEMP_Q10}/1024. Run without --demo to explore."
    printf '\n Full 60-char sample: "%s"\n' "${GEN_TEXT//$'\n'/↵}"
    exit 0
fi

set_seed "$SEED_DEFAULT"
LAST_SAMPLED=-1
forward "$TEMP_Q10"
STATUS="[Space] 1 Char  [g] Stream 40  [[/]] Temp τ  [p] Seed Prompt  [1-4] Corpus  [,/.] Pace  [s] Save  [?] Manual  [q] Quit"

while true; do
    if (( SHOW_HELP == 1 )); then render_help_overlay
    else render "INFER" "$EPOCHS" "$LAST_LOSS" "$STATUS"; fi
    IFS= read -rsn1 key || break
    if (( SHOW_HELP == 1 )); then SHOW_HELP=0; printf '\e[2J'; continue; fi
    case "$key" in
        " ")
            advance_ctx
            generate_one
            # Find which context slot got highest attention for narrator log!
            best_t=0; best_a=-1
            for ((t = 0; t < 4; t++)); do (( ALPHA[t] > best_a )) && { best_a=${ALPHA[t]}; best_t=$t; }; done
            glyph_of "${VOCAB_CHARS[LAST_SAMPLED]}"; g_out=$GLYPH
            glyph_of "${VOCAB_CHARS[CTX_IDS[best_t]]}"; g_att=$GLYPH
            p_pct=$(( (PROB[LAST_SAMPLED] * 100 + 512) / S ))
            a_pct=$(( (best_a * 100 + 512) / S ))
            push_log "[Step] Attended most to slot t=${best_t} '${g_att}' (${a_pct}%) → sampled '${g_out}' (${p_pct}% prob at τ=${TEMP_Q10}/1024)."
            ;;
        g|G)
            for ((i = 0; i < 40; i++)); do
                advance_ctx
                generate_one
                render "STREAM" "$EPOCHS" "$LAST_LOSS" "Streaming autoregressive self-attention (${i}/40) — watch Q, K, α%, V update per char!"
                read -rt 0.08 <> <(:) || true
            done
            push_log "[Burst] Generated 40 characters continuously at Temp τ=${TEMP_Q10}/1024."
            ;;
        "[")
            (( TEMP_Q10 > 150 )) && (( TEMP_Q10 -= 100 ))
            advance_ctx; LAST_SAMPLED=-1; forward "$TEMP_Q10"
            fmt_q10 "$TEMP_Q10"; ts=$FMT
            push_log "[Temp] Cooled τ → ${ts}: sharper probabilities (model plays it safer / more deterministic)."
            ;;
        "]")
            (( TEMP_Q10 < 2000 )) && (( TEMP_Q10 += 100 ))
            advance_ctx; LAST_SAMPLED=-1; forward "$TEMP_Q10"
            fmt_q10 "$TEMP_Q10"; ts=$FMT
            push_log "[Temp] Heated τ → ${ts}: flatter probabilities (model explores creative/surprising letters)."
            ;;
        p|P)
            printf '\e[?25h\n Enter seed prompt (then Enter): '
            IFS= read -r user_seed || user_seed="$SEED_DEFAULT"
            printf '\e[?25l\e[2J'
            [[ -z "$user_seed" ]] && user_seed="$SEED_DEFAULT"
            set_seed "$user_seed"; LAST_SAMPLED=-1; forward "$TEMP_Q10"
            push_log "[Seed] Prompt set to '${user_seed}'. Press [Space] or [g] to continue generating!"
            ;;
        ",") PACE="0.02"; push_log "[Pace] Training delay set to 0.02s (fast)." ;;
        ".") PACE="0.18"; push_log "[Pace] Training delay set to 0.18s (slow lecture pace)." ;;
        1) CORPUS_FILE=""; CORPUS_NAME="zen";   load_corpus "$CORPUS_NAME"; build_vocab "$CORPUS_TEXT"; train_model; set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1; forward "$TEMP_Q10" ;;
        2) CORPUS_FILE=""; CORPUS_NAME="haiku"; load_corpus "$CORPUS_NAME"; build_vocab "$CORPUS_TEXT"; train_model; set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1; forward "$TEMP_Q10" ;;
        3) CORPUS_FILE=""; CORPUS_NAME="shell"; load_corpus "$CORPUS_NAME"; build_vocab "$CORPUS_TEXT"; train_model; set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1; forward "$TEMP_Q10" ;;
        4) CORPUS_FILE=""; CORPUS_NAME="names"; load_corpus "$CORPUS_NAME"; build_vocab "$CORPUS_TEXT"; train_model; set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1; forward "$TEMP_Q10" ;;
        s|S)
            declare -p V D T FFN CORPUS_LABEL CORPUS_STORY SEED_DEFAULT VOCAB_CHARS CHAR_TO_ID DATA_IDS E P WQ WK WV WF BF WO BO > "$WEIGHTS_FILE"
            push_log "[Save] Saved ${N_PARAMS} Transformer weights to ${WEIGHTS_FILE}. Reload with --load ${WEIGHTS_FILE}."
            ;;
        "?") SHOW_HELP=1 ;;
        q|Q) break ;;
    esac
done
