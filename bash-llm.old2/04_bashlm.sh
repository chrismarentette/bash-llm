#!/usr/bin/env bash
# 04_bashlm.sh — Stage 4: Pure-Bash Character-Level Self-Attention Mini-LLM
# Architecture (Real Mini-Transformer Block in Q10 Fixed-Point):
#   Token+Pos Embeddings (D=4, T=4) → Single-Head Causal Self-Attention (Q/K/V + EXP_LUT Softmax)
#   → Residual Concat [X_last, CTX] (8-dim) → FFN (8→8, Elliot tanh) → LM Head (8→V) + Temp Sampling
# Full analytical backprop through LM head, FFN, self-attention, and embeddings. Zero external deps.

set -u

# --- CLI Options ---
CORPUS_NAME="zen"
CORPUS_FILE=""
LOAD_FILE=""
WEIGHTS_FILE="bashlm.weights"
DEMO_MODE=0
EPOCHS_OVERRIDE=0
TEMP_Q10=380        # Default temperature = 0.37 in Q10 (1024 = 1.00)

while (( $# > 0 )); do
    case "$1" in
        --corpus) shift; CORPUS_NAME="${1:-zen}" ;;
        --file)   shift; CORPUS_FILE="${1:-}" ;;
        --load)   shift; LOAD_FILE="${1:-$WEIGHTS_FILE}" ;;
        --epochs) shift; EPOCHS_OVERRIDE="${1:-26}" ;;
        --temp)   shift; TEMP_Q10="${1:-380}" ;;
        --demo)   DEMO_MODE=1 ;;
        -h|--help)
            printf 'Usage: %s [--corpus zen|haiku|shell|names] [--file PATH] [--load FILE] [--epochs N] [--temp Q10] [--demo]\n' "$0"
            exit 0
            ;;
    esac
    shift
done

# --- Fixed-Point & Transformer Constants (Q10: 1.0 = 1024) ---
S=1024
D=4                 # Embedding / attention head dim (unrolled 4-way dot products!)
T=4                 # Context window length (last 4 chars predict next char)
FFN=8               # Feed-Forward hidden layer width (8 -> 8 -> V, unrolled!)
EPOCHS=26
(( EPOCHS_OVERRIDE > 0 )) && EPOCHS=$EPOCHS_OVERRIDE
RENDER_EVERY=2

# Precomputed Q10 LUTs:
# EXP_LUT[k] = round(1024 * exp(-k / 8)) for k = 0..64 (covers u in [-8.0, 0.0])
EXP_LUT=(1024 904 797 704 621 548 484 427 377 332 293 259 228 202 178 157 139 122 108 95 84 74 65 58 51 45 40 35 31 27 24 21 19 17 15 13 11 10 9 8 7 6 5 5 4 4 3 3 3 2 2 2 2 1 1 1 1 1 1 1 1 0 0 0 0)
# NLL_LUT[k] = round(-1024 * ln(k / 32)) for k = 0..32 (cross-entropy loss in Q10 nats)
NLL_LUT=(4096 3549 2839 2424 2129 1901 1714 1556 1420 1299 1191 1093 1004 922 847 776 710 648 589 534 481 431 384 338 295 253 213 174 137 101 66 33 0)
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

# --- Curated Training Corpora (compact & rhythmic for ~8s pure-Bash training) ---
CORPUS_TEXT=""
CORPUS_LABEL=""
SEED_DEFAULT=""

load_corpus() {
    local name=$1
    if [[ -n "$CORPUS_FILE" && -f "$CORPUS_FILE" ]]; then
        CORPUS_LABEL="FILE: ${CORPUS_FILE}"
        IFS= read -r -d '' CORPUS_TEXT < "$CORPUS_FILE" || true
        CORPUS_TEXT="${CORPUS_TEXT:0:140}"
        SEED_DEFAULT="${CORPUS_TEXT:0:4}"
        return
    fi
    case "$name" in
        zen)
            CORPUS_LABEL="UNIX ZEN"
            CORPUS_TEXT="pure bash runs fast. small code pipes clean. pure code thinks deep. small bash runs clean. "
            SEED_DEFAULT="pure"
            ;;
        haiku)
            CORPUS_LABEL="NEURAL HAIKU"
            CORPUS_TEXT="bright sparks in shell / quiet waves learn to speak / bright waves in shell / quiet sparks think / "
            SEED_DEFAULT="brig"
            ;;
        shell)
            CORPUS_LABEL="PIPE IDIOMS"
            CORPUS_TEXT="cat log | grep err | sort | uniq; cat log | grep ok | sort; ls src | grep sh | uniq; "
            SEED_DEFAULT="cat "
            ;;
        names)
            CORPUS_LABEL="STARSHIP NAMES"
            CORPUS_TEXT="nova, vega, lyra, astra, orion, solis, velor, kairo, lumina, polaris, altair, nova, lyra, "
            SEED_DEFAULT="nova"
            ;;
        *)
            CORPUS_LABEL="UNIX ZEN"
            CORPUS_TEXT="pure bash runs fast. small code pipes clean. pure code thinks deep. small bash runs clean. "
            SEED_DEFAULT="pure"
            ;;
    esac
}

# --- Pure-Bash Dynamic Vocabulary Builder (Zero External Commands) ---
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
    else GLYPH="$ch"
    fi
}

# --- Pure-Bash Q10 Exp(-x) via Linearly Interpolated LUT ---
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

# --- Pure-Bash Q10 Softmax ---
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
# E[V*4], P[16], WQ[16], WK[16], WV[16], WF[64], BF[8], WO[V*8], BO[V]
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
}

# --- Forward Pass on CTX_IDS[0..3] (Fully Unrolled D=4, T=4, FFN=8) ---
forward() {
    local temp=${1:-$S}
    local t eb pb xb wb x0 x1 x2 x3 z az h v

    # 1. Token + Positional Embeddings X[t, 0..3]
    for ((t = 0; t < 4; t++)); do
        eb=$(( CTX_IDS[t] * 4 ))
        pb=$(( t * 4 ))
        X[pb]=$(( E[eb] + P[pb] ))
        X[pb+1]=$(( E[eb+1] + P[pb+1] ))
        X[pb+2]=$(( E[eb+2] + P[pb+2] ))
        X[pb+3]=$(( E[eb+3] + P[pb+3] ))
    done

    # 2. Query at last pos (t=3)
    x0=${X[12]}; x1=${X[13]}; x2=${X[14]}; x3=${X[15]}
    Q[0]=$(( (WQ[0]*x0  + WQ[1]*x1  + WQ[2]*x2  + WQ[3]*x3)  / S ))
    Q[1]=$(( (WQ[4]*x0  + WQ[5]*x1  + WQ[6]*x2  + WQ[7]*x3)  / S ))
    Q[2]=$(( (WQ[8]*x0  + WQ[9]*x1  + WQ[10]*x2 + WQ[11]*x3) / S ))
    Q[3]=$(( (WQ[12]*x0 + WQ[13]*x1 + WQ[14]*x2 + WQ[15]*x3) / S ))
    local q0=${Q[0]} q1=${Q[1]} q2=${Q[2]} q3=${Q[3]}

    # 3. Keys K[t], Values VAL[t], and Soft-Scaled Dot-Product SC[t] = (Q·K[t]) / (4*S)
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

    # 4. Causal Attention Softmax ALPHA[0..3]
    softmax_q10 4 "$S"
    local a0=${SM_OUT[0]} a1=${SM_OUT[1]} a2=${SM_OUT[2]} a3=${SM_OUT[3]}
    ALPHA=("$a0" "$a1" "$a2" "$a3")

    # 5. Residual Concat F_IN[0..7] = [X[3, 0..3], CTX[0..3]]
    F_IN[0]=${X[12]}; F_IN[1]=${X[13]}; F_IN[2]=${X[14]}; F_IN[3]=${X[15]}
    F_IN[4]=$(( (a0*VAL[0] + a1*VAL[4] + a2*VAL[8]  + a3*VAL[12]) / S ))
    F_IN[5]=$(( (a0*VAL[1] + a1*VAL[5] + a2*VAL[9]  + a3*VAL[13]) / S ))
    F_IN[6]=$(( (a0*VAL[2] + a1*VAL[6] + a2*VAL[10] + a3*VAL[14]) / S ))
    F_IN[7]=$(( (a0*VAL[3] + a1*VAL[7] + a2*VAL[11] + a3*VAL[15]) / S ))

    # 6. FFN Hidden Layer (8 -> 8, Elliot tanh)
    local f0=${F_IN[0]} f1=${F_IN[1]} f2=${F_IN[2]} f3=${F_IN[3]}
    local f4=${F_IN[4]} f5=${F_IN[5]} f6=${F_IN[6]} f7=${F_IN[7]}
    for ((h = 0; h < 8; h++)); do
        wb=$(( h * 8 ))
        z=$(( (WF[wb]*f0 + WF[wb+1]*f1 + WF[wb+2]*f2 + WF[wb+3]*f3 + WF[wb+4]*f4 + WF[wb+5]*f5 + WF[wb+6]*f6 + WF[wb+7]*f7) / S + BF[h] ))
        az=$(( z < 0 ? -z : z ))
        H[h]=$(( (z * S) / (S + az) ))
    done

    # 7. LM Head (8 -> V) + Temperature Softmax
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

# --- Analytical Backprop + Clamped SGD Update (Unrolled D=4, FFN=8) ---
train_step() {
    local target=$1 lr_o=$2 lr_f=$3 lr_a=$4 lr_e=$5
    local v h d t wb xb eb pb dz ah om deriv dot_a scg

    forward "$S"

    local p_idx=$(( (PROB[target] * 32 + 512) / S ))
    (( p_idx > 32 )) && p_idx=32
    (( p_idx < 0 )) && p_idx=0
    STEP_LOSS=${NLL_LUT[p_idx]}

    # 1. Backprop LM Head (8 -> V)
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

    # 2. Backprop FFN (8 -> 8) -> dF[0..7]
    local -a dF=(0 0 0 0 0 0 0 0)
    local f0=${F_IN[0]} f1=${F_IN[1]} f2=${F_IN[2]} f3=${F_IN[3]}
    local f4=${F_IN[4]} f5=${F_IN[5]} f6=${F_IN[6]} f7=${F_IN[7]}
    for ((h = 0; h < 8; h++)); do
        ah=${H[h]}; (( ah < 0 )) && ah=$(( -ah ))
        om=$(( S - ah ))
        deriv=$(( (om * om) / S + 28 ))
        local dhv=$(( ( (dH[h] / S) * deriv ) / S ))
        (( dhv > 1400 )) && dhv=1400
        (( dhv < -1400 )) && dhv=-1400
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

    # 3. Residual dX[12..15] = df0..df3; Attention dCTX[0..3] = dc0..dc3
    local -a dX=(0 0 0 0  0 0 0 0  0 0 0 0  "$df0" "$df1" "$df2" "$df3")

    # 4. Through Attention Weighted Sum -> dALPHA[0..3]
    local -a dA=()
    dot_a=0
    for ((t = 0; t < 4; t++)); do
        xb=$(( t * 4 ))
        dA[t]=$(( (dc0*VAL[xb] + dc1*VAL[xb+1] + dc2*VAL[xb+2] + dc3*VAL[xb+3]) / S ))
        (( dot_a += (ALPHA[t] * dA[t]) / S ))
    done

    # 5. Through Attention Softmax -> dSC[0..3] & dQ[0..3]
    local dq0=0 dq1=0 dq2=0 dq3=0
    local -a dSC=()
    for ((t = 0; t < 4; t++)); do
        scg=$(( (ALPHA[t] * (dA[t] - dot_a)) / S ))
        dSC[t]=$scg
        xb=$(( t * 4 ))
        (( dq0+=scg*K[xb], dq1+=scg*K[xb+1], dq2+=scg*K[xb+2], dq3+=scg*K[xb+3] ))
    done
    local -a dQ=( $((dq0/(S*4))) $((dq1/(S*4))) $((dq2/(S*4))) $((dq3/(S*4))) )

    # 6. Backprop WQ (pos 3)
    local x0=${X[12]} x1=${X[13]} x2=${X[14]} x3=${X[15]}
    for ((d = 0; d < 4; d++)); do
        local dqv=${dQ[d]}
        wb=$(( d * 4 ))
        (( dX[12]+=(dqv*WQ[wb])/S, dX[13]+=(dqv*WQ[wb+1])/S, dX[14]+=(dqv*WQ[wb+2])/S, dX[15]+=(dqv*WQ[wb+3])/S,
           WQ[wb]  +=(lr_a*dqv*x0)/(S*S), WQ[wb+1]+=(lr_a*dqv*x1)/(S*S),
           WQ[wb+2]+=(lr_a*dqv*x2)/(S*S), WQ[wb+3]+=(lr_a*dqv*x3)/(S*S) ))
    done

    # 7. Backprop WK & WV (pos 0..3)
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

    # 8. Update & Gently Clamp Token + Positional Embeddings (keeps attention soft & legible)
    for ((t = 0; t < 4; t++)); do
        eb=$(( CTX_IDS[t] * 4 ))
        pb=$(( t * 4 ))
        for ((d = 0; d < 4; d++)); do
            local gx=${dX[pb + d]}
            (( gx > 1200 )) && gx=1200
            (( gx < -1200 )) && gx=-1200
            (( E[eb + d] += (lr_e * gx) / S, P[pb + d] += (lr_e * gx) / S ))
            (( E[eb + d] > 1600 )) && E[eb + d]=1600
            (( E[eb + d] < -1600 )) && E[eb + d]=-1600
            (( P[pb + d] > 1200 )) && P[pb + d]=1200
            (( P[pb + d] < -1200 )) && P[pb + d]=-1200
        done
    done
    for ((d = 0; d < 16; d++)); do
        (( WQ[d] > 1600 )) && WQ[d]=1600; (( WQ[d] < -1600 )) && WQ[d]=-1600
        (( WK[d] > 1600 )) && WK[d]=1600; (( WK[d] < -1600 )) && WK[d]=-1600
    done
}

# --- Categorical Sampling from PROB[0..V-1] ---
sample_token() {
    local r=$(( RANDOM % S )) acc=0 v
    SAMPLED_ID=$(( V - 1 ))
    for ((v = 0; v < V; v++)); do
        (( acc += PROB[v] ))
        if (( r < acc )); then
            SAMPLED_ID=$v
            return
        fi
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
    local v=$1 whole frac
    (( v < 0 )) && v=0
    whole=$(( v / 1024 ))
    frac=$(( ((v % 1024) * 100) / 1024 ))
    printf -v FMT "%d.%02d" "$whole" "$frac"
}

attn_rgb() {
    local a=$1 r g b
    (( a > 1024 )) && a=1024
    (( a < 0 )) && a=0
    r=$(( 30  + (225 * a) / 1024 ))
    g=$(( 36  + (155 * a) / 1024 ))
    b=$(( 48  - (30  * a) / 1024 ))
    ATTN_BG="\e[48;2;${r};${g};${b}m"
}

# --- Render Live Transformer Attention Spotlight & Token Probabilities ---
GEN_TEXT=""
LAST_SAMPLED=-1

render() {
    local mode=$1 ep=$2 loss=$3 status_msg=$4
    local buf="" i k t ep_str temp_str loss_str pct_str bar_len

    local top_k=$(( V < 8 ? V : 8 ))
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
    buf+="\e[1;38;2;0;212;255m STAGE 4 · BASH-LM \e[0m\e[38;2;150;160;180m Pure-Bash Causal Self-Attention Mini-LLM (${N_PARAMS} params, V=${V}, D=${D}, FFN=${FFN})\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Corpus:\e[1;37m ${CORPUS_LABEL} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${ep_str} \e[0m"
    buf+="\e[38;2;120;130;150m NLL:\e[1;38;2;80;250;123m ${loss_str} \e[0m"
    buf+="\e[38;2;120;130;150m Temp τ:\e[1;38;2;255;100;200m ${temp_str}\e[0m\e[K\n\n"

    buf+=" \e[1;37mSELF-ATTENTION SPOTLIGHT (α₀..α₃)\e[0m    \e[1;37mNEXT-TOKEN SOFTMAX (TOP ${top_k})\e[0m\e[K\n"

    for ((i = 0; i < 8; i++)); do
        buf+=" "
        if (( i == 0 )); then
            buf+="\e[38;2;130;140;160m4-char context → query at t=3:\e[0m      "
        elif (( i == 1 )); then
            for ((t = 0; t < T; t++)); do
                glyph_of "${VOCAB_CHARS[CTX_IDS[t]]}"
                attn_rgb "${ALPHA[t]}"
                if (( ALPHA[t] > 380 )); then
                    buf+="${ATTN_BG}\e[1;30m   ${GLYPH}   \e[0m "
                else
                    buf+="${ATTN_BG}\e[1;37m   ${GLYPH}   \e[0m "
                fi
            done
            buf+="    "
        elif (( i == 2 )); then
            for ((t = 0; t < T; t++)); do
                local ap=$(( (ALPHA[t] * 100 + 512) / S ))
                printf -v pct_str '  %3d%% ' "$ap"
                buf+="\e[38;2;255;190;70m${pct_str}\e[0m "
            done
            buf+="    "
        elif (( i == 3 )); then
            for ((t = 0; t < T; t++)); do
                local b7=$(( (ALPHA[t] * 7 + 256) / S ))
                (( b7 > 7 )) && b7=7
                buf+="\e[38;2;255;158;44m"
                for ((k = 0; k < 7; k++)); do
                    if (( k < b7 )); then buf+="▀"; else buf+="\e[38;2;50;56;70m▀\e[38;2;255;158;44m"; fi
                done
                buf+="\e[0m "
            done
            buf+="    "
        elif (( i == 4 )); then
            buf+="                                    "
        elif (( i == 5 )); then
            buf+="\e[1;37mGENERATED STREAM:\e[0m                   "
        elif (( i == 6 )); then
            local gl=${#GEN_TEXT}
            local slice_s=$(( gl > 68 ? gl - 68 : 0 ))
            local line1="${GEN_TEXT:slice_s:34}"
            line1="${line1//$'\n'/↵}"
            local pad1=""
            printf -v pad1 '%-34s' "$line1"
            buf+="\e[38;2;0;212;255m${pad1}\e[0m  "
        elif (( i == 7 )); then
            local gl=${#GEN_TEXT}
            local slice_s=$(( gl > 68 ? gl - 68 : 0 ))
            local line2=""
            (( gl - slice_s > 34 )) && line2="${GEN_TEXT:slice_s+34:34}"
            line2="${line2//$'\n'/↵}"
            local pad2=""
            printf -v pad2 '%-34s' "$line2"
            buf+="\e[1;38;2;80;250;123m${pad2}\e[0m  "
        fi

        if (( i < top_k )); then
            local tid=${top_idx[i]}
            glyph_of "${VOCAB_CHARS[tid]}"
            local pv=${PROB[tid]}
            local pct=$(( (pv * 100 + 512) / S ))
            printf -v pct_str '%3d%%' "$pct"
            bar_len=$(( (pv * 16) / S ))
            local rgb="0;212;255" mark="         "
            if (( tid == LAST_SAMPLED )); then
                rgb="80;250;123"
                mark="\e[1;38;2;80;250;123m ◀ PICKED\e[0m"
            elif (( i == 0 )); then
                rgb="255;158;44"
            fi
            buf+="\e[1;37m'${GLYPH}'\e[0m ["
            for ((k = 0; k < 16; k++)); do
                if (( k < bar_len )); then buf+="\e[38;2;${rgb}m█\e[0m"
                else buf+="\e[38;2;50;56;70m░\e[0m"; fi
            done
            buf+="] ${pct_str}${mark}"
        fi
        buf+="\e[K\n"
    done

    buf+="\n \e[1;37mNLL LOSS\e[0m \e[38;2;80;250;123m"
    local n=${#LOSS_HIST[@]}
    local bins=$(( n < 52 ? n : 52 ))
    for ((k = 0; k < bins; k++)); do
        local src=$(( n <= 52 ? k : (k * (n - 1)) / (bins - 1) ))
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

# --- Train Mini-Transformer with LR Annealing ---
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

        total_loss=0
        steps=0
        for ((pos = 0; pos < n_windows; pos++)); do
            CTX_IDS[0]=${DATA_IDS[pos]}
            CTX_IDS[1]=${DATA_IDS[pos+1]}
            CTX_IDS[2]=${DATA_IDS[pos+2]}
            CTX_IDS[3]=${DATA_IDS[pos+3]}
            train_step "${DATA_IDS[pos+T]}" "$lr_o" "$lr_f" "$lr_a" "$lr_e"
            (( total_loss += STEP_LOSS ))
            (( steps++ ))
        done
        avg_loss=$(( total_loss / (steps > 0 ? steps : 1) ))
        LAST_LOSS=$avg_loss
        if (( epoch == 1 || epoch % RENDER_EVERY == 0 || epoch == EPOCHS )); then
            LOSS_HIST+=("$avg_loss")
            (( avg_loss > MAX_LOSS )) && MAX_LOSS=$avg_loss
            if (( DEMO_MODE == 0 )); then
                set_seed "$SEED_DEFAULT"
                LAST_SAMPLED=-1
                for ((t = 0; t < 28; t++)); do
                    advance_ctx
                    generate_one
                done
                render "TRAIN" "$epoch" "$avg_loss" "Training Self-Attention + FFN Mini-LLM on ${CORPUS_LABEL}..."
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

# --- Main ---
load_corpus "$CORPUS_NAME"
build_vocab "$CORPUS_TEXT"

LAST_LOSS=0
if [[ -n "$LOAD_FILE" && -f "$LOAD_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$LOAD_FILE"
    N_PARAMS=$(( V*4 + 16 + 48 + 64 + 8 + V*8 + V ))
else
    train_model
fi

if (( DEMO_MODE == 1 )); then
    set_seed "$SEED_DEFAULT"
    LAST_SAMPLED=-1
    for ((i = 0; i < 60; i++)); do
        advance_ctx
        generate_one
    done
    render "DEMO" "$EPOCHS" "$LAST_LOSS" "Demo complete | Sampled 60 chars at τ=${TEMP_Q10}/1024."
    printf '\n Full 60-char sample: "%s"\n' "${GEN_TEXT//$'\n'/↵}"
    exit 0
fi

# --- Interactive Creative Generation Studio ---
set_seed "$SEED_DEFAULT"
LAST_SAMPLED=-1
forward "$TEMP_Q10"
STATUS="[Space] Next Tok  [g] Burst 40  [[/]] Temp τ  [p] Seed Prompt  [1-4] Corpus  [s] Save  [q] Quit"

while true; do
    render "INFER" "$EPOCHS" "$LAST_LOSS" "$STATUS"
    IFS= read -rsn1 key || break
    case "$key" in
        " ")
            advance_ctx
            generate_one
            STATUS="Sampled '${VOCAB_CHARS[LAST_SAMPLED]}' from shown distribution (τ=${TEMP_Q10}/1024). [Space] Next  [g] Burst"
            ;;
        g|G)
            for ((i = 0; i < 40; i++)); do
                advance_ctx
                generate_one
                render "STREAM" "$EPOCHS" "$LAST_LOSS" "Streaming autoregressive self-attention inference (τ=${TEMP_Q10}/1024)..."
                read -rt 0.03 <> <(:) || true
            done
            STATUS="Burst complete! [Space] Next Tok  [g] Burst 40  [[/]] Temp τ  [p] Seed Prompt  [q] Quit"
            ;;
        "[")
            (( TEMP_Q10 > 150 )) && (( TEMP_Q10 -= 100 ))
            advance_ctx
            LAST_SAMPLED=-1
            forward "$TEMP_Q10"
            STATUS="Cooled temperature τ (sharper, more deterministic probabilities)."
            ;;
        "]")
            (( TEMP_Q10 < 2000 )) && (( TEMP_Q10 += 100 ))
            advance_ctx
            LAST_SAMPLED=-1
            forward "$TEMP_Q10"
            STATUS="Heated temperature τ (flatter, more creative/surprising probabilities)."
            ;;
        p|P)
            printf '\e[?25h\n Enter seed prompt (then Enter): '
            IFS= read -r user_seed || user_seed="$SEED_DEFAULT"
            printf '\e[?25l\e[2J'
            [[ -z "$user_seed" ]] && user_seed="$SEED_DEFAULT"
            set_seed "$user_seed"
            LAST_SAMPLED=-1
            forward "$TEMP_Q10"
            STATUS="Seeded with '${user_seed}'. Press [Space] or [g] to generate!"
            ;;
        1) CORPUS_FILE=""; CORPUS_NAME="zen";   load_corpus "$CORPUS_NAME"; build_vocab "$CORPUS_TEXT"; train_model; set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1; forward "$TEMP_Q10" ;;
        2) CORPUS_FILE=""; CORPUS_NAME="haiku"; load_corpus "$CORPUS_NAME"; build_vocab "$CORPUS_TEXT"; train_model; set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1; forward "$TEMP_Q10" ;;
        3) CORPUS_FILE=""; CORPUS_NAME="shell"; load_corpus "$CORPUS_NAME"; build_vocab "$CORPUS_TEXT"; train_model; set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1; forward "$TEMP_Q10" ;;
        4) CORPUS_FILE=""; CORPUS_NAME="names"; load_corpus "$CORPUS_NAME"; build_vocab "$CORPUS_TEXT"; train_model; set_seed "$SEED_DEFAULT"; LAST_SAMPLED=-1; forward "$TEMP_Q10" ;;
        s|S)
            declare -p V D T FFN CORPUS_LABEL SEED_DEFAULT VOCAB_CHARS CHAR_TO_ID DATA_IDS E P WQ WK WV WF BF WO BO > "$WEIGHTS_FILE"
            STATUS="Saved ${N_PARAMS} Mini-LLM weights to ${WEIGHTS_FILE}! Reload with --load ${WEIGHTS_FILE}"
            ;;
        q|Q) break ;;
    esac
done
