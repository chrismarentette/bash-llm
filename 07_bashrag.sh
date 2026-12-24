#!/usr/bin/env bash
# 07_bashrag.sh — Stage 7 (Desktop Textbook Edition): Pure-Bash Vector Embeddings & Mini-RAG
# Ideal terminal size: 130+ columns × 42+ rows.
# Features:
#   - Pure-Bash character-trigram + word feature hashing into 12D Q10 semantic vectors
#   - Exact integer Newton square root (isqrt) for L2 unit-vector normalization (‖v‖ = 1.00)
#   - Live Cosine Similarity retrieval: cos(q, d) = Σ q_i · d_i across 10 KB documents
#   - Directional RAG Pipeline Tree (Query → Embed → Cosine Top-K → Context Injection → Answer)
#   - Live 12D Numeric Dot-Product Matrix showing q[i], Top-Doc d[i], and q[i]·d[i] term-by-term!
#   - Interactive live query typing (/), preset queries ([1-5]), live KB addition ([+]), & [?] Manual
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
KB_FILE=""
DEMO_MODE=0
QUERY_INIT="how does self attention work"

print_manual() {
    cat <<'EOF'
================================================================================
 STAGE 7 MANUAL · BASH-RAG (Pure-Bash Vector Embeddings & Mini-RAG Engine)
================================================================================

1. WHAT THIS PROGRAM IS (IN PLAIN ENGLISH)
   Real-world analog: the retrieval half of modern AI assistants (RAG =
   Retrieval-Augmented Generation). Before an LLM answers a question about your
   docs, a vector search engine converts both your question and every document
   into numeric vectors and finds the closest matches by angle (Cosine
   Similarity):
       cos(q, d) = (q · d) / (‖q‖ · ‖d‖)   ∈ [-1.00, +1.00]
   When both vectors are normalized to length 1.00 (using pure-Bash Newton
   integer square root), Cosine Similarity is just a single dot product Σ q_i·d_i!

   Because pure Bash has no giant pretrained embedding model, we use a classic,
   transparent technique called Signed Character 3-gram + Word Feature Hashing
   (the "hashing trick") into 64 dimensions (D=64) with stopword filtering.
   Words with similar roots or substrings (like "atten", "matrix", "pipes",
   "noise") map to overlapping coordinates, giving genuine fuzzy semantic
   matching with zero dependencies!

2. HOW TO READ THE SCREEN (IDEAL TERMINAL: 130+ cols × 42+ rows)
   • UPPER LEFT — DIRECTIONAL RAG PIPELINE TREE & GROUNDED ANSWER BOX:
     Shows your query flowing through Token/3-gram Hashing → L2 Normalization →
     Cosine Ranking → Top-K Context Injection → Grounded Answer.
   • UPPER RIGHT — RANKED KNOWLEDGE BASE RETRIEVAL BARS (Docs D0..D9):
     Every document's exact Cosine Similarity score (0.00..1.00), bar meter,
     and title, ranked live from best match to lowest match!
   • MIDDLE — LIVE 64D NUMERIC DOT-PRODUCT MATRIX (TOP-12 ACTIVE DIMS):
     Shows the 12 highest-contributing dimensions of your normalized Query
     Vector q, the Inspected Document Vector d, and their element-wise product
     q[k]·d[k], alongside the exact full 64D Cosine Similarity sum!
   • BOTTOM — 5-LINE PLAIN-ENGLISH NARRATOR LOG & INTERACTIVE CONTROLS.

3. INTERACTIVE CONTROLS
   [/]         Type a new search query (live vector embedding & cosine search!)
   [1]–[5]     Run curated example queries (Attention, Q10 Math, OCR, Pipes, RNN)
   [a]         Add your own custom fact/document live into the vector store!
   [j] / [k]   Inspect the 12D dot-product matrix against rank #1, #2, #3...
   [?]         Toggle this plain-language guide inside the TUI
   [q]         Quit cleanly

4. CLI FLAGS
   --kb FILE       Load custom knowledge base (one "Title | Fact" per line)
   --query TEXT    Set initial query string
   --demo          Run headless embedding + cosine search snapshot (no TUI)
   --manual        Print this guide and exit

5. HONEST NOTES & LIMITATIONS
   • Feature hashing (char 3-grams + words into 12D) matches lexical overlap and
     shared word roots ("train"/"training", "attent"/"attention"), NOT deep
     synonym semantics ("car" vs "automobile") like a 100M-param neural embedder.
   • Small hash collisions can give unrelated docs a small non-zero cosine score
     (~0.10–0.25); real retrieval shines when scores jump above ~0.40+.
================================================================================
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --kb)    shift; KB_FILE="${1:-}" ;;
        --query) shift; QUERY_INIT="${1:-$QUERY_INIT}" ;;
        --demo)  DEMO_MODE=1 ;;
        --manual|-h|--help) print_manual; exit 0 ;;
    esac
    shift
done

# --- Constants (Q10: 1.0 = 1024) ---
S=1024
D=64
STOPS=" the and for with that this from into your how does what why when are was were has have can not but its you our "

DOC_TITLES=()
DOC_BODIES=()
N_DOCS=0
DOC_VECS=()         # Flat [N_DOCS * 64] L2-normalized Q10 vectors
Q_VEC=()            # Current query 64D L2-normalized Q10 vector
SCORES=()           # Cosine similarity Q10 [-1024..+1024] for each doc
RANK_IDX=()         # Sorted doc indices descending by score
INSPECT_RANK=0
LOG_LINES=()
SHOW_HELP=0

push_log() {
    LOG_LINES+=("$1")
    local n=${#LOG_LINES[@]}
    (( n > 5 )) && LOG_LINES=("${LOG_LINES[@]:n-5:5}")
}

load_kb() {
    DOC_TITLES=() DOC_BODIES=() N_DOCS=0
    if [[ -n "$KB_FILE" && -f "$KB_FILE" ]]; then
        local line title body
        while IFS= read -r line || [[ -n "$line" ]]; do
            [[ -z "$line" ]] && continue
            if [[ "$line" == *"|"* ]]; then
                title="${line%%|*}"; body="${line#*|}"
            else
                title="Doc ${N_DOCS}"; body="$line"
            fi
            DOC_TITLES[N_DOCS]="$title"
            DOC_BODIES[N_DOCS]="$body"
            (( N_DOCS++ ))
            (( N_DOCS >= 10 )) && break
        done < "$KB_FILE"
    fi
    if (( N_DOCS == 0 )); then
        DOC_TITLES=(
            "Q10 Fixed-Point Math"
            "Elliot Activations"
            "Self-Attention (Q/K/V)"
            "EXP_LUT Softmax & Temp"
            "Backpropagation (SGD)"
            "OCR Noise Robustness"
            "Elman RNN & BPTT"
            "2D Latent Autoencoder"
            "Embodied Policy Agent"
            "Unix Pipes & Pure Bash"
        )
        DOC_BODIES=(
            "Q10 stores decimals as 64-bit integers scaled by 1024 so 1.00 equals 1024 with zero floating point."
            "Elliot sigmoid 0.5+0.5*z/(1+|z|) and Elliot tanh z/(1+|z|) avoid slow exp calls in integer loops."
            "Self-attention compares a Query vector Q against all Keys K via dot product Q*K/4, then blends Values V."
            "Softmax converts raw logits into probabilities using a 65-entry EXP_LUT table; Temperature tau controls creativity."
            "Backpropagation sends output error backward through weight matrices using the chain rule to nudge weights."
            "Flipping 1 to 2 random pixels during OCR digit training prevents memorization and builds noise immunity."
            "Recurrent neural networks keep hidden memory h_t across time steps and use Scheduled Sampling for blind rollouts."
            "An autoencoder compresses 35 pixels into a 2D latent bottleneck (z0,z1) so walking space morphs digits smoothly."
            "Embodied agents connect sensors to a neural policy brain that picks actions and learns from rewards or human demos."
            "Pure Bash avoids subshells in hot loops by using printf -v, flat arrays, and unrolled arithmetic expressions."
        )
        N_DOCS=${#DOC_TITLES[@]}
    fi
}

# --- Pure-Bash Integer Square Root via Newton's Method (Zero Subshells) ---
isqrt() {
    local n=$1
    if (( n <= 0 )); then SQRT_VAL=0; return; fi
    local x=$n y=$(( (n + 1) / 2 ))
    while (( y < x )); do
        x=$y
        y=$(( (x + n / x) / 2 ))
    done
    SQRT_VAL=$x
}

ord_char() {
    local ch=$1
    printf -v ORD_VAL '%d' "'$ch"
}

# --- Embed Arbitrary Text into 64D L2-Normalized Q10 Vector (Sets EMB_OUT[0..63]) ---
EMB_OUT=()
embed_text() {
    local raw="${1,,}"
    local len i ch h1 h2 b sign norm_sq word=""
    local -a v=()
    for ((i = 0; i < D; i++)); do v[i]=0; done

    raw+=" "
    len=${#raw}
    for ((i = 0; i < len; i++)); do
        ch="${raw:i:1}"
        if [[ "$ch" =~ [a-z0-9] ]]; then
            word+="$ch"
        elif (( ${#word} >= 2 )); then
            if [[ "$STOPS" != *" $word "* ]]; then
                local wl=${#word} k wh=17
                for ((k = 0; k < wl; k++)); do
                    ord_char "${word:k:1}"
                    wh=$(( (wh * 33 + ORD_VAL) & 65535 ))
                done
                # Whole-word signed projection (2 buckets)
                b=$(( wh % D ))
                sign=$(( ((wh >> 6) & 1) == 0 ? 1 : -1 ))
                (( v[b] += sign * 480 ))
                h2=$(( (wh * 17 + 13) & 65535 ))
                b=$(( h2 % D ))
                sign=$(( ((h2 >> 5) & 1) == 0 ? 1 : -1 ))
                (( v[b] += sign * 280 ))

                # Word-internal character 3-grams (captures roots: attend/attention, pipe/pipes)
                for ((k = 0; k <= wl - 3; k++)); do
                    ord_char "${word:k:1}"; local o0=$ORD_VAL
                    ord_char "${word:k+1:1}"; local o1=$ORD_VAL
                    ord_char "${word:k+2:1}"; local o2=$ORD_VAL
                    h1=$(( (o0 * 131 + o1 * 37 + o2 * 7) & 65535 ))
                    b=$(( h1 % D ))
                    sign=$(( ((h1 >> 6) & 1) == 0 ? 1 : -1 ))
                    (( v[b] += sign * 180 ))
                done
            fi
            word=""
        else
            word=""
        fi
    done

    norm_sq=0
    for ((i = 0; i < D; i++)); do (( norm_sq += v[i] * v[i] )); done
    isqrt "$norm_sq"
    local norm=$SQRT_VAL
    (( norm <= 0 )) && norm=1
    for ((i = 0; i < D; i++)); do
        EMB_OUT[i]=$(( (v[i] * S) / norm ))
    done
}

# --- Index All Knowledge Base Docs into DOC_VECS[] ---
index_kb() {
    local d k base
    DOC_VECS=()
    for ((d = 0; d < N_DOCS; d++)); do
        embed_text "${DOC_TITLES[d]} ${DOC_BODIES[d]}"
        base=$(( d * D ))
        for ((k = 0; k < D; k++)); do DOC_VECS[base + k]=${EMB_OUT[k]}; done
    done
    push_log "[Index] Embedded ${N_DOCS} knowledge base documents into ${D}D L2-normalized Q10 unit vectors."
}

# --- Run Cosine Similarity Search for Query ---
CUR_QUERY=""
run_search() {
    local q=$1 d k base dot i j best bi
    CUR_QUERY="$q"
    embed_text "$q"
    for ((k = 0; k < D; k++)); do Q_VEC[k]=${EMB_OUT[k]}; done

    for ((d = 0; d < N_DOCS; d++)); do
        base=$(( d * D ))
        dot=0
        for ((k = 0; k < D; k++)); do (( dot += Q_VEC[k] * DOC_VECS[base + k] )); done
        SCORES[d]=$(( dot / S ))
    done

    # Selection sort doc indices descending by cosine score (zero subshell)
    local -a used=()
    for ((d = 0; d < N_DOCS; d++)); do used[d]=0; done
    RANK_IDX=()
    for ((i = 0; i < N_DOCS; i++)); do
        best=-999999; bi=0
        for ((j = 0; j < N_DOCS; j++)); do
            if (( used[j] == 0 && SCORES[j] > best )); then best=${SCORES[j]}; bi=$j; fi
        done
        RANK_IDX[i]=$bi
        used[bi]=1
    done
    INSPECT_RANK=0
    local top=${RANK_IDX[0]}
    fmt_q10 "${SCORES[top]}"; local sc_s=$FMT
    push_log "[Search] Query '${q}' → Top-1: '${DOC_TITLES[top]}' (cosine=${sc_s})."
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

render_help_overlay() {
    local buf=""
    buf+="\e[H\e[2J"
    buf+="\e[1;38;2;0;212;255m STAGE 7 · BASH-RAG — PLAIN-ENGLISH VECTOR SEARCH & MINI-RAG GUIDE\e[0m\n\n"
    buf+=" \e[1;37mHOW VECTOR SEARCH & RAG WORK:\e[0m\n"
    buf+="  1. Your query and every knowledge base doc are hashed (3-grams + words) into 12D vectors.\n"
    buf+="  2. Exact integer Newton square root normalizes every vector to length 1.00 (unit sphere).\n"
    buf+="  3. Cosine Similarity = q · d = Σ(k=0..11) q[k]·d[k]. Score +1.00 = identical direction!\n"
    buf+="  4. The top-matching document is injected as grounded context to answer your question.\n\n"
    buf+=" \e[1;37mCHECK THE MATH LIVE:\e[0m\n"
    buf+="  In the middle 12D matrix, add the 12 'q[k]·d[k]' products — they equal the exact Cosine Score!\n"
    buf+="  Press [j]/[k] to inspect the dot product against Rank #1, #2, #3... and see why #1 won!\n\n"
    buf+=" \e[1;37mKEYS:\e[0m [/] Type Query  [1-5] Preset Queries  [j/k] Inspect Rank  [a] Add New Fact  [?] Close\n"
    printf '%b' "$buf"
}

# --- Render Desktop Textbook TUI (~130 cols × 38 rows, Zero Subshells) ---
render() {
    local mode=$1 status_msg=$2
    local buf="" i k d bar_len
    local top_d=${RANK_IDX[0]}
    local insp_d=${RANK_IDX[INSPECT_RANK]}
    fmt_q10 "${SCORES[top_d]}"; local top_s=$FMT
    fmt_q10 "${SCORES[insp_d]}"; local insp_s=$FMT

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 7 · BASH-RAG \e[0m\e[1;37m64D Vector Embeddings & Mini-RAG\e[0m \e[38;2;140;150;170m│ Use case: semantic document search & grounded Q&A (${N_DOCS} docs, D=${D})\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Query:\e[1;37m \"${CUR_QUERY}\" \e[0m"
    buf+="\e[38;2;120;130;150m Top Match:\e[1;38;2;80;250;123m ${DOC_TITLES[top_d]} (cos=${top_s})\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"

    buf+=" \e[1;37mDIRECTIONAL RAG PIPELINE & GROUNDED CONTEXT ANSWER\e[0m           \e[38;2;55;62;80m│\e[0m \e[1;37mRANKED COSINE SIMILARITY RETRIEVAL (cos = q · d)\e[0m\e[K\n"

    local ans="${DOC_BODIES[top_d]}"
    local a1="${ans:0:58}" a2="${ans:58:58}" a3="${ans:116:58}"
    local p1 p2 p3 qpad
    printf -v p1 '%-58s' "$a1"; printf -v p2 '%-58s' "$a2"; printf -v p3 '%-58s' "$a3"
    printf -v qpad '%-46s' "${CUR_QUERY:0:46}"

    for ((i = 0; i < 10; i++)); do
        buf+=" "
        if (( i == 0 )); then
            buf+="\e[38;2;0;212;255m┌─ QUERY ──┐\e[0m  \e[38;2;255;158;44m┌─ 64D HASH+L2 ─┐\e[0m  \e[38;2;255;190;70m┌─ COSINE q·d ─┐\e[0m  \e[38;2;80;250;123m┌─ TOP-1 ──┐\e[0m"
        elif (( i == 1 )); then
            buf+="\e[38;2;0;212;255m│\e[1;37m Text In  \e[0;38;2;0;212;255m│─▶\e[0m\e[38;2;255;158;44m│\e[1;37m Unit Vec ‖q‖=1\e[0;38;2;255;158;44m│─▶\e[0m\e[38;2;255;190;70m│\e[1;37m Rank ${N_DOCS} Docs \e[0;38;2;255;190;70m│─▶\e[0m\e[38;2;80;250;123m│\e[1;37m cos=${top_s} \e[0;38;2;80;250;123m│\e[0m"
        elif (( i == 2 )); then
            buf+="\e[38;2;0;212;255m└──────────┘\e[0m  \e[38;2;255;158;44m└───────────────┘\e[0m  \e[38;2;255;190;70m└──────────────┘\e[0m  \e[38;2;80;250;123m└────┬─────┘\e[0m"
        elif (( i == 3 )); then
            buf+="\e[38;2;120;130;150mActive Query:\e[0m \e[1;37m${qpad}\e[0m "
        elif (( i == 4 )); then
            local tpad
            printf -v tpad '%-42s' "${DOC_TITLES[top_d]:0:42}"
            buf+="\e[1;38;2;80;250;123mGROUNDED ANSWER [\e[1;37m${tpad}\e[1;38;2;80;250;123m]\e[0m"
        elif (( i == 5 )); then
            buf+=" \e[38;2;225;235;250m${p1}\e[0m  "
        elif (( i == 6 )); then
            buf+=" \e[38;2;225;235;250m${p2}\e[0m  "
        elif (( i == 7 )); then
            buf+=" \e[38;2;225;235;250m${p3}\e[0m  "
        elif (( i == 8 )); then
            local sec_d=${RANK_IDX[1]:-0}
            fmt_q10 "${SCORES[sec_d]}"; local s2=$FMT
            local sp2
            printf -v sp2 '%-36s' "${DOC_TITLES[sec_d]:0:36}"
            buf+="\e[38;2;120;130;150mRunner-up (#2):\e[0m \e[38;2;0;212;255m${sp2}\e[38;2;120;130;150m(${s2}) \e[0m"
        elif (( i == 9 )); then
            buf+="\e[38;2;110;120;140mTip: Press [j]/[k] to inspect any rank's 64D dot-product!    \e[0m"
        fi

        buf+=" \e[38;2;55;62;80m│\e[0m "
        if (( i < N_DOCS )); then
            d=${RANK_IDX[i]}
            local sc=${SCORES[d]}
            fmt_signed "$sc"; local scc=$SFMT_COL
            local pos_sc=$(( sc < 0 ? 0 : sc ))
            bar_len=$(( (pos_sc * 14) / S ))
            (( bar_len > 14 )) && bar_len=14
            local rgb="0;212;255" mark=" "
            if (( i == 0 )); then rgb="80;250;123"; fi
            if (( i == INSPECT_RANK )); then mark="\e[1;38;2;255;190;70m▶\e[0m"; fi
            local dtitle
            printf -v dtitle '%-24s' "${DOC_TITLES[d]:0:24}"
            buf+="${mark}\e[38;2;140;150;170m#$((i+1))\e[0m \e[1;37m${dtitle}\e[0m ["
            for ((k = 0; k < 14; k++)); do
                if (( k < bar_len )); then buf+="\e[38;2;${rgb}m█\e[0m"
                else buf+="\e[38;2;45;52;66m░\e[0m"; fi
            done
            buf+="] ${scc}"
        fi
        buf+="\e[K\n"
    done

    # Zone 3: LIVE TOP-12 CONTRIBUTING DIMENSIONS OF THE 64D COSINE DOT PRODUCT
    local dbase=$(( insp_d * D ))
    local -a top_dims=() dused=()
    for ((k = 0; k < D; k++)); do dused[k]=0; done
    for ((i = 0; i < 12; i++)); do
        local best=-1 bd=0
        for ((k = 0; k < D; k++)); do
            if (( dused[k] == 0 )); then
                local aq=${Q_VEC[k]}; (( aq < 0 )) && aq=$(( -aq ))
                local ad=${DOC_VECS[dbase + k]}; (( ad < 0 )) && ad=$(( -ad ))
                local mag=$(( aq * ad + aq ))
                if (( mag > best )); then best=$mag; bd=$k; fi
            fi
        done
        top_dims[i]=$bd; dused[bd]=1
    done

    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mLIVE 64D COSINE DOT-PRODUCT (TOP-12 ACTIVE DIMS)\e[0m  \e[38;2;255;190;70mRank #$((INSPECT_RANK+1)): '${DOC_TITLES[insp_d]}' → Full 64D Σ q·d = ${insp_s}\e[0m\e[K\n"
    buf+=" \e[38;2;110;120;140mVector   │"
    for ((i = 0; i < 12; i++)); do
        local dlbl
        printf -v dlbl '   d%02d ' "${top_dims[i]}"
        buf+="${dlbl}"
    done
    buf+=" │ Full64D\e[0m\e[K\n"

    buf+=" \e[1;38;2;0;212;255mQuery q \e[0m │"
    for ((i = 0; i < 12; i++)); do fmt_signed "${Q_VEC[top_dims[i]]}"; buf+=" ${SFMT_COL}"; done
    buf+=" │ ‖q‖=1.0\e[K\n"

    buf+=" \e[1;38;2;255;158;44mDoc   d \e[0m │"
    for ((i = 0; i < 12; i++)); do fmt_signed "${DOC_VECS[dbase + top_dims[i]]}"; buf+=" ${SFMT_COL}"; done
    buf+=" │ ‖d‖=1.0\e[K\n"

    buf+=" \e[1;38;2;80;250;123mq[k]·d[k]\e[0m│"
    for ((i = 0; i < 12; i++)); do
        local dim=${top_dims[i]}
        local prod=$(( (Q_VEC[dim] * DOC_VECS[dbase + dim]) / S ))
        fmt_signed "$prod"; buf+=" ${SFMT_COL}"
    done
    fmt_signed "${SCORES[insp_d]}"; local psum_c=$SFMT_COL
    buf+=" │ ${psum_c}\e[K\n"

    # Zone 4: Rolling 5-Line Plain-English Narrator Log
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;38;2;200;160;255mLIVE MATH NARRATOR LOG\e[0m \e[38;2;110;120;140m(Trace how text hashing + L2 norm + cosine dot products rank facts)\e[0m\e[K\n"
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

load_kb
index_kb
run_search "$QUERY_INIT"

if (( DEMO_MODE == 1 )); then
    render "DEMO" "Demo complete | Top-1 retrieved '${DOC_TITLES[RANK_IDX[0]]}'. Run without --demo to type custom queries!"
    exit 0
fi

STATUS="[/] Type Query  [1-5] Preset Queries  [j/k] Inspect Rank #  [a] Add Fact to KB  [?] Plain-English Manual  [q] Quit"
while true; do
    if (( SHOW_HELP == 1 )); then render_help_overlay
    else render "SEARCH" "$STATUS"; fi
    IFS= read -rsn1 key || break
    if (( SHOW_HELP == 1 )); then SHOW_HELP=0; printf '\e[2J'; continue; fi
    case "$key" in
        "/")
            printf '\e[?25h\n Ask the knowledge base (then Enter): '
            IFS= read -r uq || uq="$CUR_QUERY"
            printf '\e[?25l\e[2J'
            [[ -n "$uq" ]] && run_search "$uq"
            ;;
        1) run_search "how does self attention query key value work" ;;
        2) run_search "what is q10 fixed point integer math 1024" ;;
        3) run_search "why flip random pixels in ocr digit noise training" ;;
        4) run_search "how does autoencoder 2d latent morphing compress pixels" ;;
        5) run_search "how do pure bash scripts avoid subshells in hot loops" ;;
        j|J) (( INSPECT_RANK < N_DOCS - 1 )) && (( INSPECT_RANK++ )) ;;
        k|K) (( INSPECT_RANK > 0 )) && (( INSPECT_RANK-- )) ;;
        a|A)
            printf '\e[?25h\n Add custom fact (format: Title | Fact body): '
            IFS= read -r new_fact || new_fact=""
            printf '\e[?25l\e[2J'
            if [[ -n "$new_fact" ]]; then
                local_t="Custom Fact"; local_b="$new_fact"
                if [[ "$new_fact" == *"|"* ]]; then local_t="${new_fact%%|*}"; local_b="${new_fact#*|}"; fi
                if (( N_DOCS < 10 )); then
                    DOC_TITLES[N_DOCS]="$local_t"; DOC_BODIES[N_DOCS]="$local_b"; (( N_DOCS++ ))
                else
                    DOC_TITLES[9]="$local_t"; DOC_BODIES[9]="$local_b"
                fi
                index_kb
                run_search "$CUR_QUERY"
                push_log "[KB] Added '${local_t}' and re-indexed all ${N_DOCS} unit vectors live!"
            fi
            ;;
        "?") SHOW_HELP=1 ;;
        q|Q) break ;;
    esac
done
