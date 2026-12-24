#!/usr/bin/env bash
# 08_bashchat.sh — Stage 8 (Desktop Textbook Edition): Pure-Bash Self-Trained Terminal Mini-Chat
# Architecture: Word-Level Encoder + Prompt Self-Attention Pooling (D=8) → Autoregressive Decoder
#               (H=8, Elliot tanh) → Output Word Head (8→V) + EXP_LUT Temp Softmax + Live /teach SFT!
# Ideal terminal size: 130+ columns × 42+ rows.
# Features:
#   - Self-trains from scratch in pure Bash on a starter dialogue corpus (or --data FILE)
#   - Live word-by-word streaming chat in the terminal with Prompt Attention Spotlight (α%)
#   - Live Top-8 Next-Word Softmax probability bars, logits z, and numeric CTX[8] / H[8] vectors
#   - Live online Supervised Fine-Tuning right inside chat: type `/teach question => answer`!
#   - Save/load trained chat weights (`/save` & `--load`), pacing (`--slow`/`--step`), & `--manual`
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
DATA_FILE=""
LOAD_FILE=""
WEIGHTS_FILE="bashchat.weights"
DEMO_MODE=0
STEP_MODE=0
PACE="0.06"
EPOCHS_OVERRIDE=0
TEMP_Q10=280        # Default chat temperature = 0.27 (crisp coherent replies; raise with /temp!)

print_manual() {
    cat <<'EOF'
================================================================================
 STAGE 8 MANUAL · BASH-CHAT (Self-Trained Word-Attention Terminal Mini-Chat)
================================================================================

1. WHAT THIS PROGRAM IS (IN PLAIN ENGLISH)
   The aspirational milestone of this pure-Bash curriculum: a real, self-trained
   neural conversational model that runs and learns entirely inside Bash!

   Unlike Stage 4 (which operates on raw characters and spends most of its tiny
   capacity just learning spelling), Stage 8 operates on WORD TOKENS:
     1) TOKENIZE: Splits your message into lowercase word IDs (unknown words map
        to <UNK>, while known keywords carry learned 8-number embeddings).
     2) PROMPT ATTENTION POOLING: Assigns each word in your prompt an attention
        weight α% via pure-Bash EXP_LUT Softmax, blending them into an 8-number
        Prompt Meaning Vector CTX = Σ α[i] · E_enc[word_i].
     3) AUTOREGRESSIVE DECODER: Starting from <BOS>, predicts one reply word at
        a time using [CTX + previous word embedding + step position] → 8 hidden
        neurons (Elliot tanh) → Softmax over all V vocabulary words → stops at
        <EOS>.
     4) LIVE /teach FINE-TUNING: Type `/teach your question => your answer`
        inside the chat to add new vocabulary words and run live online
        backpropagation so the model learns your new response immediately!

2. HOW TO READ THE SCREEN (IDEAL TERMINAL: 130+ cols × 42+ rows)
   • UPPER LEFT — LIVE CHAT TRANSCRIPT & PROMPT ATTENTION SPOTLIGHT:
     Shows your conversation (You › / BashLM ›) plus which words in your latest
     prompt received the highest attention α% while generating the reply.
   • UPPER RIGHT — DIRECTIONAL CHAT-LLM PIPELINE & TOP-8 NEXT-WORD SOFTMAX:
     Watch the exact probability distribution over candidate reply words update
     live on every single word generated!
   • MIDDLE — LIVE NUMERIC DECODER VECTORS (CTX[0..7] & Hidden H[0..7]):
     Real Q10→decimal numbers flowing inside the prompt context & decoder state.
   • BOTTOM — TRAINING NLL CURVE & 5-LINE PLAIN-ENGLISH NARRATOR LOG.

3. INTERACTIVE CHAT COMMANDS (TYPE AT THE `You ›` PROMPT)
   <any message>           Chat! Try: "hello", "what is q10", "explain attention",
                           "how does softmax work", "tell me a joke", "who are you"
   /teach Q => A           Teach the model a brand-new Q&A turn via live online SFT!
   /temp 0.25 .. 1.80      Change sampling temperature τ (higher = more creative/wild)
   /step                   Toggle word-by-word step inspection (Space per word!)
   /save                   Save trained vocab & weights to bashchat.weights (--load)
   /help                   Show quick help overlay
   /quit                   Exit cleanly

4. CLI FLAGS
   --data FILE             Load custom `question => answer` pairs (one per line)
   --load FILE             Skip training and load saved chat weights immediately
   --temp Q10              Initial temperature in Q10 (1024=1.00, default: 280)
   --pace SEC | --slow | --fast   Training & streaming frame delay
   --epochs N              Override training epochs (default: 26)
   --demo                  Headless train + multi-turn sample chat snapshot
   --manual                Print this guide and exit

5. HONEST NOTES & LIMITATIONS (READ THIS!)
   • This is an educational ~1,600-parameter self-trained word-level neural chat
     model trained on ~14 starter dialogue pairs (+ whatever you /teach it).
   • It demonstrates the EXACT real pipeline of modern chat LLMs (tokenization,
     prompt attention, autoregressive decoding, temperature, and online SFT),
     but it only knows the vocabulary & concepts in its training pairs — it is
     NOT a general-purpose frontier assistant!
   • Out-of-vocabulary words map to <UNK>; if you ask something completely
     unrelated, it will blend its closest learned patterns or respond based on
     known keywords. Use `/teach` to expand its knowledge live!
================================================================================
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --data)   shift; DATA_FILE="${1:-}" ;;
        --load)   shift; LOAD_FILE="${1:-$WEIGHTS_FILE}" ;;
        --temp)   shift; TEMP_Q10="${1:-280}" ;;
        --pace)   shift; PACE="${1:-0.06}" ;;
        --slow)   PACE="0.16" ;;
        --fast)   PACE="0" ;;
        --step)   STEP_MODE=1; PACE="0" ;;
        --epochs) shift; EPOCHS_OVERRIDE="${1:-26}" ;;
        --demo)   DEMO_MODE=1; PACE="0" ;;
        --manual|-h|--help) print_manual; exit 0 ;;
    esac
    shift
done

# --- Fixed-Point & Architecture Constants (Q10: 1.0 = 1024) ---
S=1024
D=8                 # Embedding & hidden dimension (unrolled 8-way dot products!)
MAX_LEN=8           # Max reply length (words)
EPOCHS=22
(( EPOCHS_OVERRIDE > 0 )) && EPOCHS=$EPOCHS_OVERRIDE
RENDER_EVERY=2

EXP_LUT=(1024 904 797 704 621 548 484 427 377 332 293 259 228 202 178 157 139 122 108 95 84 74 65 58 51 45 40 35 31 27 24 21 19 17 15 13 11 10 9 8 7 6 5 5 4 4 3 3 3 2 2 2 2 1 1 1 1 1 1 1 1 0 0 0 0)
NLL_LUT=(4096 3549 2839 2424 2129 1901 1714 1556 1420 1299 1191 1093 1004 922 847 776 710 648 589 534 481 431 384 338 295 253 213 174 137 101 66 33 0)
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

# --- Starter Dialogue Corpus (10 crisp pairs, V~72 words for ~12s pure-Bash self-training) ---
PAIR_Q=()
PAIR_A=()
N_PAIRS=0

load_pairs() {
    PAIR_Q=() PAIR_A=() N_PAIRS=0
    if [[ -n "$DATA_FILE" && -f "$DATA_FILE" ]]; then
        local line q a
        while IFS= read -r line || [[ -n "$line" ]]; do
            [[ "$line" != *"=>"* ]] && continue
            q="${line%%=>*}"; a="${line#*=>}"
            PAIR_Q[N_PAIRS]="$q"; PAIR_A[N_PAIRS]="$a"
            (( N_PAIRS++ ))
        done < "$DATA_FILE"
    fi
    if (( N_PAIRS == 0 )); then
        PAIR_Q=(
            "hello"
            "who are you"
            "what is q10 math"
            "how does attention work"
            "what is softmax temperature"
            "how does backprop learn"
            "what is rnn memory"
            "how does bash run fast"
            "tell me a joke"
            "bye goodbye exit"
        )
        PAIR_A=(
            "hello i am pure bash neural chat"
            "i am a tiny bash neural model"
            "q10 scales decimals by 1024 integer math"
            "attention scores prompt words into context vectors"
            "softmax builds probabilities scaled by temperature"
            "backprop sends error backward to update weights"
            "rnn loops memory across steps forecasting waves"
            "pure bash avoids subshells using flat arrays"
            "neural net smiled because it converged cleanly"
            "goodbye keep exploring matrices in your terminal"
        )
        N_PAIRS=${#PAIR_Q[@]}
    fi
}

# --- Pure-Bash Dynamic Word Tokenizer ---
VOCAB=("<BOS>" "<EOS>" "<UNK>")
declare -A WORD_TO_ID=( ["<BOS>"]=0 ["<EOS>"]=1 ["<UNK>"]=2 )
V=3

# Tokenize string into global TOK_OUT[]; if add_new=1, register unseen words in VOCAB
TOK_OUT=()
tokenize_str() {
    local raw="${1,,}" add_new=${2:-0}
    local len=${#raw} i ch w=""
    TOK_OUT=()
    raw+=" "
    len=${#raw}
    for ((i = 0; i < len; i++)); do
        ch="${raw:i:1}"
        if [[ "$ch" =~ [a-z0-9] ]]; then
            w+="$ch"
        elif [[ -n "$w" ]]; then
            if [[ -n "${WORD_TO_ID[$w]+x}" ]]; then
                TOK_OUT+=("${WORD_TO_ID[$w]}")
            elif (( add_new == 1 )); then
                WORD_TO_ID[$w]=$V
                VOCAB[V]="$w"
                TOK_OUT+=("$V")
                (( V++ ))
            else
                TOK_OUT+=(2)  # <UNK>
            fi
            w=""
        fi
    done
    (( ${#TOK_OUT[@]} == 0 )) && TOK_OUT=(2)
}

# --- Model Parameters (D=8) ---
# E_ENC[V*8], W_IMP[8], E_DEC[V*8], POS[MAX_LEN*8], W_CTX[64], W_PRV[64], W_POS[64], B_H[8], W_OUT[V*8], B_OUT[V]
E_ENC=() W_IMP=() E_DEC=() POS=()
W_CTX=() W_PRV=() W_POS=() B_H=() W_OUT=() B_OUT=()
N_PARAMS=0
LOSS_HIST=() MAX_LOSS=1
LOG_LINES=() CHAT_LOG=()

push_log() {
    LOG_LINES+=("$1")
    local n=${#LOG_LINES[@]}
    (( n > 5 )) && LOG_LINES=("${LOG_LINES[@]:n-5:5}")
}

push_chat() {
    CHAT_LOG+=("$1")
    local n=${#CHAT_LOG[@]}
    (( n > 8 )) && CHAT_LOG=("${CHAT_LOG[@]:n-8:8}")
}

init_word_weights() {
    local wid=$1 d b=$(( $1 * 8 ))
    for ((d = 0; d < 8; d++)); do
        E_ENC[b + d]=$(( (RANDOM % 1101) - 550 ))
        E_DEC[b + d]=$(( (RANDOM % 701) - 350 ))
        W_OUT[b + d]=$(( (RANDOM % 361) - 180 ))
    done
    B_OUT[wid]=0
}

init_model() {
    local p i
    VOCAB=("<BOS>" "<EOS>" "<UNK>")
    WORD_TO_ID=( ["<BOS>"]=0 ["<EOS>"]=1 ["<UNK>"]=2 )
    V=3
    for ((p = 0; p < N_PAIRS; p++)); do
        tokenize_str "${PAIR_Q[p]}" 1
        tokenize_str "${PAIR_A[p]}" 1
    done

    E_ENC=() W_IMP=() E_DEC=() POS=() W_CTX=() W_PRV=() W_POS=() B_H=() W_OUT=() B_OUT=()
    for ((i = 0; i < V; i++)); do init_word_weights "$i"; done
    for ((i = 0; i < 8; i++)); do
        W_IMP[i]=$(( (RANDOM % 361) - 180 ))
        B_H[i]=$(( (RANDOM % 161) - 80 ))
    done
    for ((i = 0; i < MAX_LEN * 8; i++)); do POS[i]=$(( (RANDOM % 401) - 200 )); done
    for ((i = 0; i < 64; i++)); do
        W_CTX[i]=$(( (RANDOM % 481) - 240 ))
        W_PRV[i]=$(( (RANDOM % 481) - 240 ))
        W_POS[i]=$(( (RANDOM % 481) - 240 ))
    done
    # Mild identity bias on W_CTX so prompt meaning flows immediately
    for ((i = 0; i < 8; i++)); do (( W_CTX[i*8 + i] += 360 )); done

    N_PARAMS=$(( V*8*3 + V + 8 + MAX_LEN*8 + 64*3 + 8 ))
    LOSS_HIST=(); MAX_LOSS=1; LOG_LINES=()
    push_log "[Init] Built vocab V=${V} words from ${N_PAIRS} starter dialogues (${N_PARAMS} trainable Q10 params)."
    push_log "[Arch] Word Prompt Attention α → 8D Context CTX → Autoregressive Decoder → Softmax(V=${V})."
}

# --- Pure-Bash Q10 Exp(-x) & Softmax ---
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

SM_IN=() SM_OUT=()
softmax_q10() {
    local n=$1 temp=$2 i maxv sum=0 diff
    maxv=${SM_IN[0]}
    for ((i = 1; i < n; i++)); do (( SM_IN[i] > maxv )) && maxv=${SM_IN[i]}; done
    for ((i = 0; i < n; i++)); do
        diff=$(( ((SM_IN[i] - maxv) * S) / temp ))
        exp_neg_q10 "$diff"
        SM_OUT[i]=$EXP_VAL
        (( sum += EXP_VAL ))
    done
    (( sum <= 0 )) && sum=1
    for ((i = 0; i < n; i++)); do SM_OUT[i]=$(( (SM_OUT[i] * S) / sum )); done
}

# --- Forward Pass Part 1: Encode Prompt Tokens P_IDS[] -> ALPHA_P[], CTX[0..7] ---
P_IDS=() ALPHA_P=() CTX=(0 0 0 0 0 0 0 0)
encode_prompt() {
    local np=${#P_IDS[@]} i d b
    local w0=${W_IMP[0]} w1=${W_IMP[1]} w2=${W_IMP[2]} w3=${W_IMP[3]}
    local w4=${W_IMP[4]} w5=${W_IMP[5]} w6=${W_IMP[6]} w7=${W_IMP[7]}
    for ((i = 0; i < np; i++)); do
        b=$(( P_IDS[i] * 8 ))
        SM_IN[i]=$(( (w0*E_ENC[b] + w1*E_ENC[b+1] + w2*E_ENC[b+2] + w3*E_ENC[b+3] + w4*E_ENC[b+4] + w5*E_ENC[b+5] + w6*E_ENC[b+6] + w7*E_ENC[b+7]) / (S * 4) ))
    done
    softmax_q10 "$np" "$S"
    ALPHA_P=()
    for ((i = 0; i < np; i++)); do ALPHA_P[i]=${SM_OUT[i]}; done

    CTX=(0 0 0 0 0 0 0 0)
    for ((i = 0; i < np; i++)); do
        local al=${ALPHA_P[i]}
        b=$(( P_IDS[i] * 8 ))
        (( CTX[0]+=(al*E_ENC[b])/S,   CTX[1]+=(al*E_ENC[b+1])/S, CTX[2]+=(al*E_ENC[b+2])/S, CTX[3]+=(al*E_ENC[b+3])/S,
           CTX[4]+=(al*E_ENC[b+4])/S, CTX[5]+=(al*E_ENC[b+5])/S, CTX[6]+=(al*E_ENC[b+6])/S, CTX[7]+=(al*E_ENC[b+7])/S ))
    done
}

# --- Forward Pass Part 2: Decode One Word Step (prev_id, pos_t, temp) -> H[0..7], Z[0..V-1], PROB[0..V-1] ---
H=(0 0 0 0 0 0 0 0) Z=() PROB=()
decode_step() {
    local prev_id=$1 pos_t=$2 temp=${3:-$S}
    local h v wb pb=$(( prev_id * 8 )) tb=$(( pos_t * 8 )) z az
    local c0=${CTX[0]} c1=${CTX[1]} c2=${CTX[2]} c3=${CTX[3]} c4=${CTX[4]} c5=${CTX[5]} c6=${CTX[6]} c7=${CTX[7]}
    local p0=${E_DEC[pb]} p1=${E_DEC[pb+1]} p2=${E_DEC[pb+2]} p3=${E_DEC[pb+3]}
    local p4=${E_DEC[pb+4]} p5=${E_DEC[pb+5]} p6=${E_DEC[pb+6]} p7=${E_DEC[pb+7]}
    local t0=${POS[tb]} t1=${POS[tb+1]} t2=${POS[tb+2]} t3=${POS[tb+3]}
    local t4=${POS[tb+4]} t5=${POS[tb+5]} t6=${POS[tb+6]} t7=${POS[tb+7]}

    for ((h = 0; h < 8; h++)); do
        wb=$(( h * 8 ))
        z=$(( B_H[h] + (W_CTX[wb]*c0 + W_CTX[wb+1]*c1 + W_CTX[wb+2]*c2 + W_CTX[wb+3]*c3 + W_CTX[wb+4]*c4 + W_CTX[wb+5]*c5 + W_CTX[wb+6]*c6 + W_CTX[wb+7]*c7 \
                      + W_PRV[wb]*p0 + W_PRV[wb+1]*p1 + W_PRV[wb+2]*p2 + W_PRV[wb+3]*p3 + W_PRV[wb+4]*p4 + W_PRV[wb+5]*p5 + W_PRV[wb+6]*p6 + W_PRV[wb+7]*p7 \
                      + W_POS[wb]*t0 + W_POS[wb+1]*t1 + W_POS[wb+2]*t2 + W_POS[wb+3]*t3 + W_POS[wb+4]*t4 + W_POS[wb+5]*t5 + W_POS[wb+6]*t6 + W_POS[wb+7]*t7) / (S * 2) ))
        az=$(( z < 0 ? -z : z ))
        H[h]=$(( (z * S) / (S + az) ))
    done

    local h0=${H[0]} h1=${H[1]} h2=${H[2]} h3=${H[3]} h4=${H[4]} h5=${H[5]} h6=${H[6]} h7=${H[7]}
    for ((v = 0; v < V; v++)); do
        wb=$(( v * 8 ))
        Z[v]=$(( B_OUT[v] + (W_OUT[wb]*h0 + W_OUT[wb+1]*h1 + W_OUT[wb+2]*h2 + W_OUT[wb+3]*h3 + W_OUT[wb+4]*h4 + W_OUT[wb+5]*h5 + W_OUT[wb+6]*h6 + W_OUT[wb+7]*h7) / S ))
        SM_IN[v]=${Z[v]}
    done
    softmax_q10 "$V" "$temp"
    for ((v = 0; v < V; v++)); do PROB[v]=${SM_OUT[v]}; done
}

# --- Train One Dialogue Pair (Encode Prompt Once, Backprop Decoder + Prompt Attention!) ---
train_pair() {
    local q_str=$1 a_str=$2 lr=$3
    local step v h i wb pb tb eb dz ah om deriv dot_a scg
    tokenize_str "$q_str" 0; P_IDS=("${TOK_OUT[@]}")
    tokenize_str "$a_str" 0; local -a a_ids=("${TOK_OUT[@]}" 1) # append <EOS>=1
    local na=${#a_ids[@]}
    (( na > MAX_LEN )) && na=$MAX_LEN
    local np=${#P_IDS[@]}

    encode_prompt
    local -a dCTX_tot=(0 0 0 0 0 0 0 0)

    PAIR_LOSS=0
    local prev_id=0  # <BOS>
    for ((step = 0; step < na; step++)); do
        local target=${a_ids[step]}
        decode_step "$prev_id" "$step" "$S"

        local p_idx=$(( (PROB[target] * 32 + 512) / S ))
        (( p_idx > 32 )) && p_idx=32; (( p_idx < 0 )) && p_idx=0
        (( PAIR_LOSS += NLL_LUT[p_idx] ))

        # 1. Backprop LM Output Head (8 -> V)
        local -a dH=(0 0 0 0 0 0 0 0)
        local h0=${H[0]} h1=${H[1]} h2=${H[2]} h3=${H[3]} h4=${H[4]} h5=${H[5]} h6=${H[6]} h7=${H[7]}
        for ((v = 0; v < V; v++)); do
            dz=$(( (v == target ? S : 0) - PROB[v] ))
            (( dz > -16 && dz < 16 )) && continue
            wb=$(( v * 8 ))
            (( dH[0]+=dz*W_OUT[wb],   dH[1]+=dz*W_OUT[wb+1], dH[2]+=dz*W_OUT[wb+2], dH[3]+=dz*W_OUT[wb+3],
               dH[4]+=dz*W_OUT[wb+4], dH[5]+=dz*W_OUT[wb+5], dH[6]+=dz*W_OUT[wb+6], dH[7]+=dz*W_OUT[wb+7],
               B_OUT[v]    += (lr * dz) / S,
               W_OUT[wb]   += (lr * dz * h0) / (S * S), W_OUT[wb+1] += (lr * dz * h1) / (S * S),
               W_OUT[wb+2] += (lr * dz * h2) / (S * S), W_OUT[wb+3] += (lr * dz * h3) / (S * S),
               W_OUT[wb+4] += (lr * dz * h4) / (S * S), W_OUT[wb+5] += (lr * dz * h5) / (S * S),
               W_OUT[wb+6] += (lr * dz * h6) / (S * S), W_OUT[wb+7] += (lr * dz * h7) / (S * S) ))
        done

        # 2. Backprop Decoder Hidden (H) -> accumulate dCTX_tot, update W_CTX/W_PRV/W_POS/E_DEC/POS
        local -a dPRV=(0 0 0 0 0 0 0 0) dPOS=(0 0 0 0 0 0 0 0)
        local c0=${CTX[0]} c1=${CTX[1]} c2=${CTX[2]} c3=${CTX[3]} c4=${CTX[4]} c5=${CTX[5]} c6=${CTX[6]} c7=${CTX[7]}
        pb=$(( prev_id * 8 )); tb=$(( step * 8 ))
        local p0=${E_DEC[pb]} p1=${E_DEC[pb+1]} p2=${E_DEC[pb+2]} p3=${E_DEC[pb+3]}
        local p4=${E_DEC[pb+4]} p5=${E_DEC[pb+5]} p6=${E_DEC[pb+6]} p7=${E_DEC[pb+7]}
        local t0=${POS[tb]} t1=${POS[tb+1]} t2=${POS[tb+2]} t3=${POS[tb+3]}
        local t4=${POS[tb+4]} t5=${POS[tb+5]} t6=${POS[tb+6]} t7=${POS[tb+7]}

        for ((h = 0; h < 8; h++)); do
            ah=${H[h]}; (( ah < 0 )) && ah=$(( -ah ))
            om=$(( S - ah ))
            deriv=$(( (om * om) / S + 28 ))
            local dhv=$(( ((dH[h] / S) * deriv) / S ))
            (( dhv > 1400 )) && dhv=1400; (( dhv < -1400 )) && dhv=-1400
            wb=$(( h * 8 ))
            (( dCTX_tot[0]+=(dhv*W_CTX[wb])/S,   dCTX_tot[1]+=(dhv*W_CTX[wb+1])/S,
               dCTX_tot[2]+=(dhv*W_CTX[wb+2])/S, dCTX_tot[3]+=(dhv*W_CTX[wb+3])/S,
               dCTX_tot[4]+=(dhv*W_CTX[wb+4])/S, dCTX_tot[5]+=(dhv*W_CTX[wb+5])/S,
               dCTX_tot[6]+=(dhv*W_CTX[wb+6])/S, dCTX_tot[7]+=(dhv*W_CTX[wb+7])/S,
               dPRV[0]+=dhv*W_PRV[wb],   dPRV[1]+=dhv*W_PRV[wb+1], dPRV[2]+=dhv*W_PRV[wb+2], dPRV[3]+=dhv*W_PRV[wb+3],
               dPRV[4]+=dhv*W_PRV[wb+4], dPRV[5]+=dhv*W_PRV[wb+5], dPRV[6]+=dhv*W_PRV[wb+6], dPRV[7]+=dhv*W_PRV[wb+7],
               dPOS[0]+=dhv*W_POS[wb],   dPOS[1]+=dhv*W_POS[wb+1], dPOS[2]+=dhv*W_POS[wb+2], dPOS[3]+=dhv*W_POS[wb+3],
               dPOS[4]+=dhv*W_POS[wb+4], dPOS[5]+=dhv*W_POS[wb+5], dPOS[6]+=dhv*W_POS[wb+6], dPOS[7]+=dhv*W_POS[wb+7],
               B_H[h]      += (lr * dhv) / S,
               W_CTX[wb]   += (lr*dhv*c0)/(S*S), W_CTX[wb+1]+=(lr*dhv*c1)/(S*S), W_CTX[wb+2]+=(lr*dhv*c2)/(S*S), W_CTX[wb+3]+=(lr*dhv*c3)/(S*S),
               W_CTX[wb+4] += (lr*dhv*c4)/(S*S), W_CTX[wb+5]+=(lr*dhv*c5)/(S*S), W_CTX[wb+6]+=(lr*dhv*c6)/(S*S), W_CTX[wb+7]+=(lr*dhv*c7)/(S*S),
               W_PRV[wb]   += (lr*dhv*p0)/(S*S), W_PRV[wb+1]+=(lr*dhv*p1)/(S*S), W_PRV[wb+2]+=(lr*dhv*p2)/(S*S), W_PRV[wb+3]+=(lr*dhv*p3)/(S*S),
               W_PRV[wb+4] += (lr*dhv*p4)/(S*S), W_PRV[wb+5]+=(lr*dhv*p5)/(S*S), W_PRV[wb+6]+=(lr*dhv*p6)/(S*S), W_PRV[wb+7]+=(lr*dhv*p7)/(S*S),
               W_POS[wb]   += (lr*dhv*t0)/(S*S), W_POS[wb+1]+=(lr*dhv*t1)/(S*S), W_POS[wb+2]+=(lr*dhv*t2)/(S*S), W_POS[wb+3]+=(lr*dhv*t3)/(S*S),
               W_POS[wb+4] += (lr*dhv*t4)/(S*S), W_POS[wb+5]+=(lr*dhv*t5)/(S*S), W_POS[wb+6]+=(lr*dhv*t6)/(S*S), W_POS[wb+7]+=(lr*dhv*t7)/(S*S) ))
        done

        for ((i = 0; i < 8; i++)); do
            (( E_DEC[pb+i] += (lr * (dPRV[i] / S)) / S, POS[tb+i] += (lr * (dPOS[i] / S)) / S ))
            (( E_DEC[pb+i] > 1800 )) && E_DEC[pb+i]=1800; (( E_DEC[pb+i] < -1800 )) && E_DEC[pb+i]=-1800
            (( POS[tb+i] > 1600 )) && POS[tb+i]=1600;     (( POS[tb+i] < -1600 )) && POS[tb+i]=-1600
        done
        prev_id=$target
    done

    # 3. Backprop accumulated dCTX_tot through Prompt Attention Pooling ONCE per dialogue pair!
    local div=$(( na > 0 ? na : 1 ))
    local dc0=${dCTX_tot[0]} dc1=${dCTX_tot[1]} dc2=${dCTX_tot[2]} dc3=${dCTX_tot[3]}
    local dc4=${dCTX_tot[4]} dc5=${dCTX_tot[5]} dc6=${dCTX_tot[6]} dc7=${dCTX_tot[7]}
    (( dc0 > 1800 )) && dc0=1800; (( dc0 < -1800 )) && dc0=-1800
    (( dc1 > 1800 )) && dc1=1800; (( dc1 < -1800 )) && dc1=-1800
    (( dc2 > 1800 )) && dc2=1800; (( dc2 < -1800 )) && dc2=-1800
    (( dc3 > 1800 )) && dc3=1800; (( dc3 < -1800 )) && dc3=-1800
    (( dc4 > 1800 )) && dc4=1800; (( dc4 < -1800 )) && dc4=-1800
    (( dc5 > 1800 )) && dc5=1800; (( dc5 < -1800 )) && dc5=-1800
    (( dc6 > 1800 )) && dc6=1800; (( dc6 < -1800 )) && dc6=-1800
    (( dc7 > 1800 )) && dc7=1800; (( dc7 < -1800 )) && dc7=-1800
    local -a dA=()
    dot_a=0
    for ((i = 0; i < np; i++)); do
        eb=$(( P_IDS[i] * 8 ))
        dA[i]=$(( (dc0*E_ENC[eb] + dc1*E_ENC[eb+1] + dc2*E_ENC[eb+2] + dc3*E_ENC[eb+3] + dc4*E_ENC[eb+4] + dc5*E_ENC[eb+5] + dc6*E_ENC[eb+6] + dc7*E_ENC[eb+7]) / S ))
        (( dot_a += (ALPHA_P[i] * dA[i]) / S ))
    done
    local lr_e=$(( (lr * 140) / 100 ))
    for ((i = 0; i < np; i++)); do
        eb=$(( P_IDS[i] * 8 ))
        local al=${ALPHA_P[i]}
        local ef=$(( al + 256 ))
        scg=$(( (al * (dA[i] - dot_a)) / S ))
        (( W_IMP[0]+=(lr_e*scg*E_ENC[eb])/(S*S),   W_IMP[1]+=(lr_e*scg*E_ENC[eb+1])/(S*S),
           W_IMP[2]+=(lr_e*scg*E_ENC[eb+2])/(S*S), W_IMP[3]+=(lr_e*scg*E_ENC[eb+3])/(S*S),
           W_IMP[4]+=(lr_e*scg*E_ENC[eb+4])/(S*S), W_IMP[5]+=(lr_e*scg*E_ENC[eb+5])/(S*S),
           W_IMP[6]+=(lr_e*scg*E_ENC[eb+6])/(S*S), W_IMP[7]+=(lr_e*scg*E_ENC[eb+7])/(S*S),
           E_ENC[eb]  +=(lr_e*((dc0*ef)/S))/S, E_ENC[eb+1]+=(lr_e*((dc1*ef)/S))/S,
           E_ENC[eb+2]+=(lr_e*((dc2*ef)/S))/S, E_ENC[eb+3]+=(lr_e*((dc3*ef)/S))/S,
           E_ENC[eb+4]+=(lr_e*((dc4*ef)/S))/S, E_ENC[eb+5]+=(lr_e*((dc5*ef)/S))/S,
           E_ENC[eb+6]+=(lr_e*((dc6*ef)/S))/S, E_ENC[eb+7]+=(lr_e*((dc7*ef)/S))/S ))
        for ((h = 0; h < 8; h++)); do
            (( E_ENC[eb+h] > 2048 )) && E_ENC[eb+h]=2048; (( E_ENC[eb+h] < -2048 )) && E_ENC[eb+h]=-2048
            (( W_IMP[h] > 640 )) && W_IMP[h]=640; (( W_IMP[h] < -640 )) && W_IMP[h]=-640
        done
    done
    PAIR_LOSS=$(( PAIR_LOSS / div ))
}

sample_word() {
    local r=$(( RANDOM % S )) acc=0 v
    SAMPLED_W=1
    for ((v = 0; v < V; v++)); do
        (( acc += PROB[v] ))
        if (( r < acc )); then SAMPLED_W=$v; return; fi
    done
    local best=-1
    for ((v = 0; v < V; v++)); do
        if (( PROB[v] > best )); then best=${PROB[v]}; SAMPLED_W=$v; fi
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
    r=$(( 30 + (225 * a) / 1024 ))
    g=$(( 36 + (155 * a) / 1024 ))
    b=$(( 48 - (30  * a) / 1024 ))
    ATTN_BG="\e[48;2;${r};${g};${b}m"
}

# --- Render Desktop Textbook Chat TUI (~130 cols × 40 rows, Zero Subshells) ---
LAST_SAMPLED=-1
LAST_EP=0 LAST_LOSS=0

render() {
    local mode=$1 status_msg=$2
    local buf="" i k bar_len pct_str

    local top_k=$(( V < 8 ? V : 8 ))
    local -a top_idx=() used=()
    for ((i = 0; i < V; i++)); do used[i]=0; done
    for ((k = 0; k < top_k; k++)); do
        local best=-1 bi=0
        for ((i = 0; i < V; i++)); do
            if (( used[i] == 0 && PROB[i] > best )); then best=${PROB[i]}; bi=$i; fi
        done
        top_idx[k]=$bi; used[bi]=1
    done

    fmt_q10 "$LAST_LOSS"; local loss_s=$FMT
    fmt_q10 "$TEMP_Q10"; local temp_s=$FMT

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 8 · BASH-CHAT \e[0m\e[1;37mSelf-Trained Word-Attention Mini-Chat\e[0m \e[38;2;140;150;170m│ ${N_PAIRS} dialogues · V=${V} words · ${N_PARAMS} params · Live /teach SFT!\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Epoch:\e[1;37m ${LAST_EP}/${EPOCHS} \e[0m"
    buf+="\e[38;2;120;130;150m NLL Loss:\e[1;38;2;80;250;123m ${loss_s} \e[0m"
    buf+="\e[38;2;120;130;150m Temp τ:\e[1;38;2;255;100;200m ${temp_s} \e[0m"
    buf+="\e[38;2;120;130;150m Pace:\e[37m ${PACE}s\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"

    buf+=" \e[1;37mTERMINAL CHAT TRANSCRIPT & PROMPT ATTENTION SPOTLIGHT\e[0m         \e[38;2;55;62;80m│\e[0m \e[1;37mCHAT-LLM PIPELINE & NEXT-WORD SOFTMAX (TOP ${top_k})\e[0m\e[K\n"

    # 11 Rows: Left (62 cols) = 8-line Chat Log + 3-line Prompt Attention Spotlight; Right = 3-line DAG + 8-row Top-8 Next-Word Softmax
    local cn=${#CHAT_LOG[@]}
    for ((i = 0; i < 11; i++)); do
        buf+=" "
        if (( i < 8 )); then
            if (( i < cn )); then
                local line="${CHAT_LOG[i]}"
                local lpad
                printf -v lpad '%-61s' "${line:0:61}"
                if [[ "$line" == "You ›"* ]]; then buf+="\e[1;38;2;0;212;255m${lpad}\e[0m"
                else buf+="\e[1;38;2;80;250;123m${lpad}\e[0m"; fi
            else
                buf+="                                                             "
            fi
        elif (( i == 8 )); then
            buf+="\e[38;2;110;120;140m── PROMPT WORD ATTENTION SPOTLIGHT (α% over your words) ──── \e[0m"
        elif (( i == 9 )); then
            local np=${#P_IDS[@]} shown=0 pline=""
            for ((k = 0; k < np && k < 6; k++)); do
                local w="${VOCAB[P_IDS[k]]}"
                local ap=$(( (ALPHA_P[k] * 100 + 512) / S ))
                attn_rgb "${ALPHA_P[k]}"
                local wshort="${w:0:7}"
                local tag="${wshort}(${ap}%)"
                (( shown += ${#tag} + 2 ))
                if (( shown <= 60 )); then
                    if (( ALPHA_P[k] > 380 )); then pline+="${ATTN_BG}\e[1;30m ${tag}\e[0m "
                    else pline+="${ATTN_BG}\e[1;37m ${tag}\e[0m "; fi
                else
                    (( shown -= ${#tag} + 2 ))
                    break
                fi
            done
            local padn=$(( 61 - shown ))
            local sp=""
            (( padn > 0 )) && printf -v sp '%*s' "$padn" ""
            buf+="${pline}${sp}"
        elif (( i == 10 )); then
            buf+="\e[38;2;110;120;140mCommands: /teach Q => A  /temp 0.5  /step  /save  /quit      \e[0m"
        fi

        buf+=" \e[38;2;55;62;80m│\e[0m "

        # Right panel: rows 0..2 = Pipeline DAG, rows 3..10 = Top-8 Next-Word Softmax
        if (( i == 0 )); then
            buf+="\e[38;2;0;212;255mPrompt\e[0m─▶\e[38;2;255;158;44mWords\e[0m─▶\e[38;2;255;190;70mAttn α\e[0m─▶\e[38;2;80;250;123mCTX(8)\e[0m─▶\e[38;2;200;160;255mDec H(8)\e[0m─▶\e[1;37mWord Softmax(τ)\e[0m"
        elif (( i == 1 )); then
            buf+="                                 \e[38;2;200;160;255m▲── prev word y_{t-1} + pos ──┘\e[0m"
        elif (( i == 2 )); then
            buf+="\e[38;2;110;120;140mCandidate Word │ Probability Bar (τ)  │  Pct │ Logit z\e[0m"
        else
            local rk=$(( i - 3 ))
            if (( rk < top_k )); then
                local wid=${top_idx[rk]}
                local wname="${VOCAB[wid]}"
                local wpad
                printf -v wpad '%-14s' "${wname:0:14}"
                local pv=${PROB[wid]}
                local pct=$(( (pv * 100 + 512) / S ))
                printf -v pct_str '%3d%%' "$pct"
                fmt_signed "${Z[wid]}"; local zc=$SFMT_COL
                bar_len=$(( (pv * 18) / S ))
                local rgb="0;212;255" mark=""
                if (( wid == LAST_SAMPLED )); then rgb="80;250;123"; mark=" \e[1;38;2;80;250;123m◀\e[0m"
                elif (( rk == 0 )); then rgb="255;158;44"; fi
                buf+="\e[1;37m${wpad}\e[0m │ ["
                for ((k = 0; k < 18; k++)); do
                    if (( k < bar_len )); then buf+="\e[38;2;${rgb}m█\e[0m"
                    else buf+="\e[38;2;45;52;66m░\e[0m"; fi
                done
                buf+="] │ ${pct_str} │ ${zc}${mark}"
            fi
        fi
        buf+="\e[K\n"
    done

    # Zone 3: LIVE NUMERIC CONTEXT & DECODER VECTORS (CTX[0..7] & H[0..7])
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mLIVE DECODER TENSORS (8D Prompt Context CTX & Decoder Hidden H)\e[0m  \e[38;2;120;130;150m(d0..d7 in Q10→decimal)\e[0m\e[K\n"
    buf+=" \e[1;38;2;255;190;70mPrompt CTX[0..7]\e[0m = ["
    for ((k = 0; k < 8; k++)); do fmt_signed "${CTX[k]}"; buf+=" ${SFMT_COL}"; done
    buf+=" ]  \e[38;2;120;130;150m← Σ α[i]·E_enc[word_i]\e[0m\e[K\n"
    buf+=" \e[1;38;2;200;160;255mHidden  H[0..7]\e[0m  = ["
    for ((k = 0; k < 8; k++)); do fmt_signed "${H[k]}"; buf+=" ${SFMT_COL}"; done
    buf+=" ]  \e[38;2;120;130;150m← tanh(W_ctx·CTX + W_prv·y + W_pos·t)\e[0m\e[K\n"

    # Zone 4: NLL Loss Curve + 5-Line Plain-English Narrator Log
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mNLL LOSS CURVE\e[0m \e[38;2;80;250;123m"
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

# --- Train Full Dialogue Corpus ---
train_corpus() {
    local n_ep=$1 start_lr=${2:-880}
    local ep p idx j tmp tot avg lr
    local -a order=()
    for ((p = 0; p < N_PAIRS; p++)); do order[p]=$p; done
    for ((ep = 1; ep <= n_ep; ep++)); do
        tot=0
        lr=$(( (start_lr * (100 - (35 * ep) / n_ep)) / 100 ))
        for ((p = N_PAIRS - 1; p > 0; p--)); do
            j=$(( RANDOM % (p + 1) ))
            tmp=${order[p]}; order[p]=${order[j]}; order[j]=$tmp
        done
        for ((p = 0; p < N_PAIRS; p++)); do
            idx=${order[p]}
            train_pair "${PAIR_Q[idx]}" "${PAIR_A[idx]}" "$lr"
            (( tot += PAIR_LOSS ))
        done
        avg=$(( tot / (N_PAIRS > 0 ? N_PAIRS : 1) ))
        LAST_EP=$ep; LAST_LOSS=$avg
        if (( ep == 1 || ep % RENDER_EVERY == 0 || ep == n_ep )); then
            LOSS_HIST+=("$avg")
            (( avg > MAX_LOSS )) && MAX_LOSS=$avg
            if (( ep == 1 || ep % 8 == 0 || ep == n_ep )); then
                fmt_q10 "$avg"; local ls=$FMT
                push_log "[Ep ${ep}/${n_ep}] Word-level Cross-Entropy NLL=${ls} across ${N_PAIRS} dialogues (V=${V} words)."
            fi
            if (( DEMO_MODE == 0 )); then
                render "TRAIN" "Self-training pure-Bash chat model (Epoch ${ep}/${n_ep}) — watch NLL drop!"
                if [[ "$PACE" != "0" && "$PACE" != "0.0" && "$PACE" != "0.00" ]]; then
                    read -rt "$PACE" <> <(:) || true
                fi
            fi
        fi
    done
}

# --- Generate Autoregressive Word-by-Word Reply for User Prompt ---
reply_to() {
    local prompt=$1 stream_ui=${2:-1}
    local step prev_id=0 reply="" best_i=0 best_a=-1 i
    tokenize_str "$prompt" 0
    P_IDS=("${TOK_OUT[@]}")
    encode_prompt

    for ((i = 0; i < ${#P_IDS[@]}; i++)); do
        if (( ALPHA_P[i] > best_a )); then best_a=${ALPHA_P[i]}; best_i=$i; fi
    done
    local top_pw="${VOCAB[P_IDS[best_i]]}"
    local top_pa=$(( (best_a * 100 + 512) / S ))
    push_chat "You › ${prompt}"
    push_chat "BashLM › ..."

    for ((step = 0; step < MAX_LEN; step++)); do
        decode_step "$prev_id" "$step" "$TEMP_Q10"
        sample_word
        LAST_SAMPLED=$SAMPLED_W
        if (( SAMPLED_W == 1 )); then
            # <EOS>
            break
        fi
        local w="${VOCAB[SAMPLED_W]}"
        if [[ -z "$reply" ]]; then reply="$w"; else reply+=" $w"; fi
        CHAT_LOG[${#CHAT_LOG[@]} - 1]="BashLM › ${reply}"
        if (( stream_ui == 1 && DEMO_MODE == 0 )); then
            render "REPLY" "Streaming reply word $((step+1)) — attended most to '${top_pw}' (${top_pa}%)..."
            if (( STEP_MODE == 1 )); then
                IFS= read -rsn1 sk || true
                [[ "$sk" == "c" || "$sk" == "C" ]] && STEP_MODE=0
            else
                read -rt 0.10 <> <(:) || true
            fi
        fi
        prev_id=$SAMPLED_W
    done
    [[ -z "$reply" ]] && reply="..."
    CHAT_LOG[${#CHAT_LOG[@]} - 1]="BashLM › ${reply}"
    LAST_REPLY="$reply"
    push_log "[Reply] Attended most to '${top_pw}' (${top_pa}%) → generated $((step)) words at Temp τ=${TEMP_Q10}/1024."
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

load_pairs
if [[ -n "$LOAD_FILE" && -f "$LOAD_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$LOAD_FILE"
    N_PARAMS=$(( V*8*3 + V + 8 + MAX_LEN*8 + 64*3 + 8 ))
    LAST_EP=$EPOCHS
    push_log "[Load] Loaded ${N_PARAMS} pre-trained chat weights (V=${V} words) from ${LOAD_FILE}."
else
    init_model
    train_corpus "$EPOCHS" 680
fi

# --- Headless Demo Verification Mode ---
if (( DEMO_MODE == 1 )); then
    reply_to "hello" 0
    reply_to "how does attention work" 0
    reply_to "what is q10 math" 0
    render "DEMO" "Demo complete | Self-trained ${N_PARAMS}-param pure-Bash chat on ${N_PAIRS} pairs. Run without --demo to chat & /teach!"
    exit 0
fi

# --- Interactive Terminal Chat + Live /teach SFT Studio ---
reply_to "hello" 0
while true; do
    render "CHAT" "Type a message below (or /teach Q => A, /temp 0.5, /step, /save, /help, /quit)"
    printf '\e[?25h\e[1;38;2;0;212;255m You › \e[0m'
    IFS= read -r user_msg || break
    printf '\e[?25l'
    [[ -z "$user_msg" ]] && continue

    case "$user_msg" in
        /quit|/exit|quit|exit) break ;;
        /help)
            printf '\e[H\e[2J'
            print_manual
            printf '\nPress any key to return to chat...'
            IFS= read -rsn1 _ || true
            printf '\e[2J'
            ;;
        /step)
            STEP_MODE=$(( 1 - STEP_MODE ))
            push_log "[Mode] Word-by-word step inspection set to $(( STEP_MODE == 1 ? 1 : 0 ))."
            ;;
        /save)
            declare -p V D MAX_LEN N_PAIRS PAIR_Q PAIR_A VOCAB WORD_TO_ID E_ENC W_IMP E_DEC POS W_CTX W_PRV W_POS B_H W_OUT B_OUT > "$WEIGHTS_FILE"
            push_log "[Save] Saved ${N_PARAMS} chat weights (V=${V}) to ${WEIGHTS_FILE}! Reload with --load ${WEIGHTS_FILE}."
            ;;
        /temp*)
            arg="${user_msg#/temp}"
            arg="${arg// /}"
            if [[ "$arg" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
                # Parse decimal X.YY into Q10 purely in Bash!
                whole="${arg%%.*}"
                frac="00"
                if [[ "$arg" == *"."* ]]; then
                    frac="${arg#*.}00"; frac="${frac:0:2}"
                fi
                new_t=$(( 10#$whole * 1024 + (10#$frac * 1024) / 100 ))
                (( new_t < 100 )) && new_t=100; (( new_t > 2400 )) && new_t=2400
                TEMP_Q10=$new_t
                fmt_q10 "$TEMP_Q10"; ts=$FMT
                push_log "[Temp] Set sampling temperature τ = ${ts} (${TEMP_Q10}/1024)."
            else
                push_log "[Temp] Usage: /temp 0.35 (lower=deterministic, higher=creative)."
            fi
            ;;
        /teach*)
            rest="${user_msg#/teach }"
            if [[ "$rest" == *"=>"* ]]; then
                tq="${rest%%=>*}"; ta="${rest#*=>}"
                old_v=$V
                tokenize_str "$tq" 1
                tokenize_str "$ta" 1
                for ((nw = old_v; nw < V; nw++)); do init_word_weights "$nw"; done
                PAIR_Q[N_PAIRS]="$tq"; PAIR_A[N_PAIRS]="$ta"; (( N_PAIRS++ ))
                N_PARAMS=$(( V*8*3 + V + 8 + MAX_LEN*8 + 64*3 + 8 ))
                push_log "[SFT] Added new dialogue pair (#${N_PAIRS}, vocab now V=${V}). Running 10 online fine-tuning epochs..."
                render "TEACH" "Live online SFT fine-tuning on '${tq}' => '${ta}'..."
                # Quick focused fine-tune (new pair + replay existing pairs to prevent forgetting!)
                for ((ft = 1; ft <= 10; ft++)); do
                    train_pair "$tq" "$ta" 760
                    train_pair "$tq" "$ta" 640
                    rp=$(( (ft * 3) % (N_PAIRS - 1) ))
                    train_pair "${PAIR_Q[rp]}" "${PAIR_A[rp]}" 420
                    LAST_LOSS=$PAIR_LOSS
                    LOSS_HIST+=("$PAIR_LOSS"); (( PAIR_LOSS > MAX_LOSS )) && MAX_LOSS=$PAIR_LOSS
                done
                push_log "[SFT] Fine-tuning complete! Testing your new prompt right now..."
                reply_to "$tq" 1
            else
                push_log "[SFT] Usage: /teach your question => your desired reply"
            fi
            ;;
        *)
            reply_to "$user_msg" 1
            ;;
    esac
done
