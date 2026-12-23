#!/usr/bin/env bash
# 05_bashbot.sh — Stage 5 (Desktop Textbook Edition): Pure-Bash Embodied Neural Agent (8→8→3)
# Ideal terminal size: 130+ columns × 42+ rows.
# Features:
#   - Enlarged 14×26 truecolor warehouse/foraging arena with visible forward & side sensor rays
#   - Directional Embodied Feedback Loop Diagram (Sensors → W1 → H → W2 → Softmax → World → Reward)
#   - Live Numeric Brain Matrix: W1[H0..H7 × 8 sensors], H[h] activation, and W2[→FWD, →LEFT, →RGT]
#   - Rolling 5-line Plain-English Narrator Log + deliberate pacing (--pace/--slow/--fast/--step)
#   - Interactive Human Teacher Mode ([t] WASD trains brain live!), world editing ([f]/[x]), & [?] Manual
# Zero external dependencies, zero subshells in hot/render loops, Q10 fixed-point math.

set -u

# --- CLI Options ---
DEMO_MODE=0
STEP_MODE=0
PACE="0.06"
TRAIN_STEPS=280

print_manual() {
    cat <<'EOF'
================================================================================
 STAGE 5 MANUAL · BASH-BOT (8→8→3 Embodied Neural Navigator in Pure Bash)
================================================================================

1. WHAT THIS PROGRAM IS (IN PLAIN ENGLISH)
   Real-world analog: a tiny autonomous warehouse / foraging robot brain running
   a closed perception → inference → action → learning loop inside a 2D arena.
   At every timestep:
     1) SENSE: The robot computes 8 egocentric (robot-relative) sensor readings:
        wall proximity (Front/Left/Right), hazard proximity (Front/Left/Right),
        and the bearing to the nearest glowing Energy Orb (Forward & Left/Right).
     2) THINK: An 8→8→3 neural network (99 weights) transforms those 8 numbers
        into 8 hidden neurons (Elliot tanh) and then 3 action scores (logits):
        FWD (move forward), LEFT (turn 90° left), RIGHT (turn 90° right).
     3) ACT: Pure-Bash EXP_LUT Softmax converts the 3 logits into probabilities
        and samples an action.
     4) LEARN: During startup, the first 65% of steps use DAgger (a built-in
        instinct mentor labels the robot's visited states so it learns basic
        survival quickly); the final 35% switch to autonomous reward-weighted
        policy updates (+energy for orbs, -penalty for walls/hazards). Afterward,
        YOU can become the teacher with [t]!

2. HOW TO READ THE SCREEN (IDEAL TERMINAL: 130+ cols × 42+ rows)
   • UPPER LEFT — LIVE 14×26 ARENA:
     Amber ▲/▶/▼/◀ = Bot & heading | Green ◆ = Energy Orb | Red ▲ = Hazard
     Slate blocks = Walls | Faint cyan · / ◦ = Live forward & side sensor beams
   • UPPER RIGHT — FEEDBACK LOOP GRAPH, 8 SENSOR METERS & 3-ACTION POLICY:
     Shows the directional closed loop, exact numeric sensor readings, and the
     live Softmax probabilities for FWD / LEFT / RIGHT.
   • MIDDLE — LIVE NUMERIC BRAIN MATRIX (W1: 8×8 Sensors → H → W2: 3 Actions):
     See every single one of the 99 brain weights live in decimal! You can
     literally trace how a positive sensor reading (like Orb-F) excites a hidden
     neuron H[h] whose W2 weight pushes FWD probability toward 100%!
   • BOTTOM — FORAGING CURVE & 5-LINE PLAIN-ENGLISH NARRATOR LOG.

3. INTERACTIVE CONTROLS
   [Space]     Advance 1 autonomous neural-inference step
   [g]         Run 40 live animated autonomous steps
   [t]         Toggle HUMAN TEACHER MODE: drive with [W] Fwd, [A] Left, [D] Right
               — EVERY keystroke runs online backpropagation so the robot brain
               learns your driving style live!
   [f]         Drop a new glowing Energy Orb (◆) into the arena
   [x]         Drop a new Hazard (▲) into the arena
   [r]         Reset arena layout (keeps the robot's learned brain weights)
   [u]         Wipe brain back to random weights (then teach it yourself with [t]!)
   [,] / [.]   Faster (0.02s) / Slower (0.16s) animation pacing
   [?]         Toggle this plain-language guide inside the TUI
   [q]         Quit cleanly

4. CLI FLAGS
   --steps N                       Startup training steps (default: 280)
   --pace SEC | --slow | --fast    Animation delay (default: 0.06s)
   --step                          Pause every rendered training update
   --demo                          Headless train + 80-step autonomous eval
   --manual                        Print this guide and exit

5. HONEST NOTES & LIMITATIONS
   • Startup uses DAgger imitation (65%) + immediate reward-weighted REINFORCE
     (35%) rather than pure tabula-rasa RL from zero, because pure unguided RL
     in a maze takes thousands of episodes to discover sparse orb rewards.
   • The robot is reactive (memoryless 1-step MLP), so it navigates via its 8
     local sensors and nearest-orb compass rather than planning global paths.
================================================================================
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --steps) shift; TRAIN_STEPS="${1:-280}" ;;
        --pace)  shift; PACE="${1:-0.06}" ;;
        --slow)  PACE="0.16" ;;
        --fast)  PACE="0" ;;
        --step)  STEP_MODE=1; PACE="0" ;;
        --demo)  DEMO_MODE=1; PACE="0" ;;
        --manual|-h|--help) print_manual; exit 0 ;;
    esac
    shift
done

# --- Constants (Q10: 1.0 = 1024) ---
S=1024
ROWS=14
COLS=26
IN=8
HID=8
ACT=3
LR=420

EXP_LUT=(1024 904 797 704 621 548 484 427 377 332 293 259 228 202 178 157 139 122 108 95 84 74 65 58 51 45 40 35 31 27 24 21 19 17 15 13 11 10 9 8 7 6 5 5 4 4 3 3 3 2 2 2 2 1 1 1 1 1 1 1 1 0 0 0 0)
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

DR=(-1 0 1 0)
DC=(0 1 0 -1)
BOT_GLYPH=("▲" "▶" "▼" "◀")
ACT_NAME=("FWD  " "LEFT " "RIGHT")
SENS_NAME=("Wall-F" "Wall-L" "Wall-R" "Haz-F " "Orb-F " "Orb-LR" "Haz-L " "Haz-R ")

GRID=()
BOT_R=7 BOT_C=13 BOT_DIR=1
ORBS_EATEN=0 HITS=0 STEP_COUNT=0
LAST_REWARD=0
REWARD_HIST=()
MAX_REW=10
LOG_LINES=()
SHOW_HELP=0

push_log() {
    LOG_LINES+=("$1")
    local n=${#LOG_LINES[@]}
    (( n > 5 )) && LOG_LINES=("${LOG_LINES[@]:n-5:5}")
}

init_arena() {
    local r c idx
    GRID=()
    for ((r = 0; r < ROWS; r++)); do
        for ((c = 0; c < COLS; c++)); do
            idx=$(( r * COLS + c ))
            if (( r == 0 || r == ROWS - 1 || c == 0 || c == COLS - 1 )); then GRID[idx]=1
            else GRID[idx]=0; fi
        done
    done
    # Symmetrical warehouse pillars
    GRID[3*COLS + 7]=1;  GRID[4*COLS + 7]=1
    GRID[9*COLS + 18]=1; GRID[10*COLS + 18]=1
    GRID[3*COLS + 18]=1; GRID[10*COLS + 7]=1
    GRID[6*COLS + 12]=1; GRID[7*COLS + 19]=1

    BOT_R=7; BOT_C=13; BOT_DIR=1
    for ((r = 0; r < 6; r++)); do spawn_item 2; done
    for ((r = 0; r < 5; r++)); do spawn_item 3; done
}

spawn_item() {
    local kind=$1 tries r c idx
    for ((tries = 0; tries < 80; tries++)); do
        r=$(( 1 + RANDOM % (ROWS - 2) ))
        c=$(( 1 + RANDOM % (COLS - 2) ))
        idx=$(( r * COLS + c ))
        if (( GRID[idx] == 0 && !(r == BOT_R && c == BOT_C) )); then
            GRID[idx]=$kind; return
        fi
    done
}

# --- Neural Brain Parameters (8→8→3 = 99 params) ---
W1=() B1=() W2=() B2=()
SENS=() H=() LOGIT=() PROB=()
CHOSEN_ACT=0
RAY_F1_R=-1 RAY_F1_C=-1 RAY_F2_R=-1 RAY_F2_C=-1
RAY_L_R=-1 RAY_L_C=-1 RAY_R_R=-1 RAY_R_C=-1

init_brain() {
    local i
    W1=() B1=() W2=() B2=()
    for ((i = 0; i < HID * IN; i++)); do W1[i]=$(( (RANDOM % 601) - 300 )); done
    for ((i = 0; i < HID; i++)); do B1[i]=$(( (RANDOM % 201) - 100 )); done
    for ((i = 0; i < ACT * HID; i++)); do W2[i]=$(( (RANDOM % 601) - 300 )); done
    for ((i = 0; i < ACT; i++)); do B2[i]=0; done
    ORBS_EATEN=0; HITS=0; STEP_COUNT=0; LAST_REWARD=0
    REWARD_HIST=(); MAX_REW=10; LOG_LINES=()
    push_log "[Init] Initialized 99 random brain weights (W1: 8×8=64, B1: 8, W2: 3×8=24, B2: 3)."
    push_log "[Plan] Steps 1–182: DAgger instinct curriculum; Steps 183–280: autonomous reward-weighted RL."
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

sense_world() {
    local fdir=$BOT_DIR
    local ldir=$(( (BOT_DIR + 3) % 4 ))
    local rdir=$(( (BOT_DIR + 1) % 4 ))
    local fr=$(( BOT_R + DR[fdir] )) fc=$(( BOT_C + DC[fdir] ))
    local f2r=$(( BOT_R + 2*DR[fdir] )) f2c=$(( BOT_C + 2*DC[fdir] ))
    local lr=$(( BOT_R + DR[ldir] )) lc=$(( BOT_C + DC[ldir] ))
    local rr=$(( BOT_R + DR[rdir] )) rc=$(( BOT_C + DC[rdir] ))

    RAY_F1_R=$fr; RAY_F1_C=$fc
    RAY_F2_R=$f2r; RAY_F2_C=$f2c
    RAY_L_R=$lr; RAY_L_C=$lc
    RAY_R_R=$rr; RAY_R_C=$rc

    local fcell=${GRID[fr*COLS + fc]}
    local f2cell=1
    if (( f2r >= 0 && f2r < ROWS && f2c >= 0 && f2c < COLS )); then
        f2cell=${GRID[f2r*COLS + f2c]}
    fi
    local lcell=${GRID[lr*COLS + lc]}
    local rcell=${GRID[rr*COLS + rc]}

    if (( fcell == 1 )); then SENS[0]=1024
    elif (( f2cell == 1 )); then SENS[0]=420
    else SENS[0]=-300; fi
    SENS[1]=$(( lcell == 1 ? 1024 : -300 ))
    SENS[2]=$(( rcell == 1 ? 1024 : -300 ))

    if (( fcell == 3 )); then SENS[3]=1024
    elif (( f2cell == 3 )); then SENS[3]=450
    else SENS[3]=-300; fi
    SENS[6]=$(( lcell == 3 ? 1024 : -300 ))
    SENS[7]=$(( rcell == 3 ? 1024 : -300 ))

    local r c idx dist best_d=9999 best_dr=0 best_dc=0
    for ((r = 1; r < ROWS - 1; r++)); do
        for ((c = 1; c < COLS - 1; c++)); do
            idx=$(( r * COLS + c ))
            if (( GRID[idx] == 2 )); then
                local dr=$(( r - BOT_R )) dc=$(( c - BOT_C ))
                local adr=$(( dr < 0 ? -dr : dr )) adc=$(( dc < 0 ? -dc : dc ))
                dist=$(( adr + adc ))
                if (( dist < best_d )); then best_d=$dist; best_dr=$dr; best_dc=$dc; fi
            fi
        done
    done
    local fwd_proj=$(( best_dr * DR[fdir] + best_dc * DC[fdir] ))
    local rgt_proj=$(( best_dr * DR[rdir] + best_dc * DC[rdir] ))
    (( best_d == 0 )) && best_d=1
    SENS[4]=$(( (fwd_proj * S) / best_d ))
    SENS[5]=$(( (rgt_proj * S) / best_d ))
}

forward_brain() {
    local temp=${1:-640}
    local h a b z az maxv sum=0 diff
    local s0=${SENS[0]} s1=${SENS[1]} s2=${SENS[2]} s3=${SENS[3]}
    local s4=${SENS[4]} s5=${SENS[5]} s6=${SENS[6]} s7=${SENS[7]}

    for ((h = 0; h < 8; h++)); do
        b=$(( h * 8 ))
        z=$(( (W1[b]*s0 + W1[b+1]*s1 + W1[b+2]*s2 + W1[b+3]*s3 + W1[b+4]*s4 + W1[b+5]*s5 + W1[b+6]*s6 + W1[b+7]*s7) / S + B1[h] ))
        az=$(( z < 0 ? -z : z ))
        H[h]=$(( (z * S) / (S + az) ))
    done

    local h0=${H[0]} h1=${H[1]} h2=${H[2]} h3=${H[3]} h4=${H[4]} h5=${H[5]} h6=${H[6]} h7=${H[7]}
    maxv=-999999
    for ((a = 0; a < 3; a++)); do
        b=$(( a * 8 ))
        z=$(( (W2[b]*h0 + W2[b+1]*h1 + W2[b+2]*h2 + W2[b+3]*h3 + W2[b+4]*h4 + W2[b+5]*h5 + W2[b+6]*h6 + W2[b+7]*h7) / S + B2[a] ))
        LOGIT[a]=$z
        (( z > maxv )) && maxv=$z
    done

    for ((a = 0; a < 3; a++)); do
        diff=$(( ((LOGIT[a] - maxv) * S) / temp ))
        exp_neg_q10 "$diff"
        PROB[a]=$EXP_VAL
        (( sum += EXP_VAL ))
    done
    (( sum <= 0 )) && sum=1
    for ((a = 0; a < 3; a++)); do PROB[a]=$(( (PROB[a] * S) / sum )); done

    local r=$(( RANDOM % S ))
    if (( r < PROB[0] )); then CHOSEN_ACT=0
    elif (( r < PROB[0] + PROB[1] )); then CHOSEN_ACT=1
    else CHOSEN_ACT=2; fi
}

update_brain() {
    local target_act=$1 weight_q10=$2
    local a h i b dz dh ah om deriv
    local -a dL=() dH=()

    for ((a = 0; a < 3; a++)); do
        dz=$(( (a == target_act ? S : 0) - PROB[a] ))
        dL[a]=$(( (dz * weight_q10) / S ))
    done

    for ((h = 0; h < 8; h++)); do
        dh=$(( (dL[0]*W2[h] + dL[1]*W2[8+h] + dL[2]*W2[16+h]) / S ))
        ah=${H[h]}; (( ah < 0 )) && ah=$(( -ah ))
        om=$(( S - ah ))
        deriv=$(( (om * om) / S + 28 ))
        dH[h]=$(( (dh * deriv) / S ))
    done

    for ((a = 0; a < 3; a++)); do
        (( B2[a] += (LR * dL[a]) / S ))
        b=$(( a * 8 ))
        for ((h = 0; h < 8; h++)); do (( W2[b + h] += (LR * dL[a] * H[h]) / (S * S) )); done
    done
    for ((h = 0; h < 8; h++)); do
        (( B1[h] += (LR * dH[h]) / S ))
        b=$(( h * 8 ))
        for ((i = 0; i < 8; i++)); do (( W1[b + i] += (LR * dH[h] * SENS[i]) / (S * S) )); done
    done
}

LAST_EVENT="Exploring..."
step_world() {
    local act=$1
    (( STEP_COUNT++ ))
    STEP_REWARD=0
    if (( act == 1 )); then
        BOT_DIR=$(( (BOT_DIR + 3) % 4 )); LAST_EVENT="Turned LEFT"
        if (( SENS[0] > 500 || SENS[3] > 500 || SENS[5] < -120 )); then STEP_REWARD=240
        else STEP_REWARD=-180; fi
    elif (( act == 2 )); then
        BOT_DIR=$(( (BOT_DIR + 1) % 4 )); LAST_EVENT="Turned RIGHT"
        if (( SENS[0] > 500 || SENS[3] > 500 || SENS[5] > 120 )); then STEP_REWARD=240
        else STEP_REWARD=-180; fi
    else
        local nr=$(( BOT_R + DR[BOT_DIR] )) nc=$(( BOT_C + DC[BOT_DIR] ))
        local cell=${GRID[nr*COLS + nc]}
        if (( cell == 1 )); then
            (( HITS++ )); STEP_REWARD=-700; LAST_EVENT="Bonked WALL (-0.68)"
        elif (( cell == 3 )); then
            BOT_R=$nr; BOT_C=$nc; (( HITS++ )); STEP_REWARD=-900; LAST_EVENT="Hit HAZARD! (-0.88)"
        elif (( cell == 2 )); then
            BOT_R=$nr; BOT_C=$nc; GRID[nr*COLS + nc]=0; (( ORBS_EATEN++ ))
            STEP_REWARD=1024; spawn_item 2; LAST_EVENT="Collected ORB! (+1.00 ★)"
        else
            BOT_R=$nr; BOT_C=$nc
            STEP_REWARD=$(( SENS[4] > 0 ? 220 : -140 ))
            LAST_EVENT="Moved FORWARD"
        fi
    fi
    LAST_REWARD=$STEP_REWARD
}

instinct_action() {
    if (( SENS[0] > 600 || SENS[3] > 600 )); then
        if (( SENS[1] < 0 && SENS[6] < 0 && SENS[5] <= 0 )); then MENTOR_ACT=1
        elif (( SENS[2] < 0 && SENS[7] < 0 )); then MENTOR_ACT=2
        else MENTOR_ACT=1; fi
    elif (( SENS[4] > 280 )); then MENTOR_ACT=0
    elif (( SENS[5] < -180 )); then MENTOR_ACT=1
    elif (( SENS[5] > 180 )); then MENTOR_ACT=2
    else MENTOR_ACT=0; fi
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
    buf+="\e[1;38;2;0;212;255m STAGE 5 · BASH-BOT — PLAIN-ENGLISH EMBODIED AGENT GUIDE\e[0m\n\n"
    buf+=" \e[1;37mHOW THIS AUTONOMOUS ROBOT BRAIN WORKS:\e[0m\n"
    buf+="  Unlike Stages 1–4, this network lives inside a changing 2D world.\n"
    buf+="  Every step: 8 egocentric sensors ─▶ W1(8×8) ─▶ 8 Hidden tanh ─▶ W2(3×8) ─▶ Softmax(FWD/LEFT/RIGHT).\n"
    buf+="  • Startup uses DAgger imitation (65%) + autonomous reward-weighted RL (35%).\n"
    buf+="  • In the Brain Matrix table, you can literally read WHICH sensor weight pushes WHICH action!\n\n"
    buf+=" \e[1;37mTRY TEACHING IT YOURSELF:\e[0m\n"
    buf+="  1. Press [u] to wipe its brain back to dumb random weights.\n"
    buf+="  2. Press [t] to enter HUMAN TEACHER MODE and steer with [W] Fwd, [A] Left, [D] Right.\n"
    buf+="     Every move you make runs live backprop on the bot's 99 weights!\n"
    buf+="  3. Press [t] again to switch back to AUTO and press [g] to watch it mimic your style!\n\n"
    buf+=" \e[1;37mKEYS:\e[0m [Space] 1 Step  [g] Run 40  [t] Teach (WASD)  [f] Orb  [x] Hazard  [r] Reset Arena  [u] Wipe Brain  [?] Close\n"
    printf '%b' "$buf"
}

# --- Render Desktop Textbook TUI (~130 cols × 40 rows, Zero Subshells) ---
render() {
    local mode=$1 status_msg=$2
    local buf="" r c idx h a k bar_len pct_str

    fmt_q10 "$LAST_REWARD"; local rew_s=$FMT
    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 5 · BASH-BOT \e[0m\e[1;37m8→8→3 Embodied Policy Agent\e[0m \e[38;2;140;150;170m│ Use case: closed-loop autonomous warehouse/foraging robot (99 params)\e[0m\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Steps:\e[1;37m ${STEP_COUNT} \e[0m"
    buf+="\e[38;2;120;130;150m Orbs:\e[1;38;2;80;250;123m ${ORBS_EATEN} \e[0m"
    buf+="\e[38;2;120;130;150m Hits:\e[1;38;2;255;85;85m ${HITS} \e[0m"
    buf+="\e[38;2;120;130;150m Last Reward:\e[1;38;2;0;212;255m ${rew_s} \e[0m"
    buf+="\e[38;2;120;130;150m Event:\e[38;2;255;190;70m ${LAST_EVENT} \e[0m"
    buf+="\e[38;2;120;130;150m Pace:\e[37m ${PACE}s\e[0m\e[K\n"
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"

    buf+=" \e[1;37mLIVE WAREHOUSE ARENA (14×26 · ◆=Orb ▲=Hazard ·=Ray)\e[0m    \e[38;2;55;62;80m│\e[0m \e[1;37mCLOSED-LOOP FEEDBACK GRAPH, 8 SENSORS & ACTION POLICY\e[0m\e[K\n"

    # 14 Rows: Left = 14x26 Arena (52 visible cols), Right = Feedback Loop Graph (0..2) + 8 Sensors (3..10) + Policy (11..13)
    for ((r = 0; r < ROWS; r++)); do
        buf+=" "
        for ((c = 0; c < COLS; c++)); do
            idx=$(( r * COLS + c ))
            if (( r == BOT_R && c == BOT_C )); then
                buf+="\e[48;2;255;158;44m\e[1;30m${BOT_GLYPH[BOT_DIR]} \e[0m"
            elif (( GRID[idx] == 1 )); then
                buf+="\e[48;2;52;60;78m  \e[0m"
            elif (( GRID[idx] == 2 )); then
                buf+="\e[48;2;18;38;48m\e[1;38;2;80;250;123m◆ \e[0m"
            elif (( GRID[idx] == 3 )); then
                buf+="\e[48;2;55;20;35m\e[1;38;2;255;85;85m▲ \e[0m"
            elif (( (r == RAY_F1_R && c == RAY_F1_C) || (r == RAY_F2_R && c == RAY_F2_C) )); then
                buf+="\e[48;2;28;42;58m\e[38;2;0;212;255m· \e[0m"
            elif (( (r == RAY_L_R && c == RAY_L_C) || (r == RAY_R_R && c == RAY_R_C) )); then
                buf+="\e[48;2;24;34;48m\e[38;2;120;150;190m◦ \e[0m"
            else
                buf+="\e[48;2;20;24;34m  \e[0m"
            fi
        done

        buf+="   \e[38;2;55;62;80m│\e[0m "
        if (( r == 0 )); then
            buf+="\e[38;2;0;212;255m┌────────────────── WORLD FEEDBACK LOOP ──────────────────────┐\e[0m"
        elif (( r == 1 )); then
            buf+="\e[38;2;0;212;255m▼\e[0m \e[38;2;0;212;255m[8 Sensors]\e[0m─▶\e[38;2;255;158;44mW1(8×8)─▶H(8)\e[0m─▶\e[38;2;80;250;123mW2(3×8)─▶Softmax\e[0m─▶\e[1;37m${ACT_NAME[CHOSEN_ACT]}\e[0m     \e[38;2;0;212;255m│\e[0m"
        elif (( r == 2 )); then
            buf+="                 \e[38;2;255;105;105m▲──────── ◀── Reward / Human Teach ────────┘\e[0m"
        elif (( r >= 3 && r <= 10 )); then
            local si=$(( r - 3 ))
            local sv=${SENS[si]}
            local norm=$(( (sv + 1024) * 10 / 2048 ))
            (( norm < 0 )) && norm=0; (( norm > 10 )) && norm=10
            local srgb="0;212;255"
            (( sv > 400 && (si == 0 || si == 1 || si == 2 || si == 3 || si == 6 || si == 7) )) && srgb="255;85;85"
            (( sv > 300 && si == 4 )) && srgb="80;250;123"
            fmt_signed "$sv"; local svc=$SFMT_COL
            fmt_signed "${H[si]}"; local hvc=$SFMT_COL
            buf+="\e[38;2;150;160;180mS${si} ${SENS_NAME[si]}\e[0m ${svc} ["
            for ((k = 0; k < 10; k++)); do
                if (( k < norm )); then buf+="\e[38;2;${srgb}m█\e[0m"
                else buf+="\e[38;2;45;52;66m░\e[0m"; fi
            done
            buf+="]  \e[38;2;255;158;44mH${si}\e[0m=${hvc}"
        elif (( r >= 11 && r <= 13 )); then
            a=$(( r - 11 ))
            local pv=${PROB[a]}
            local pct=$(( (pv * 100 + 512) / S ))
            printf -v pct_str '%3d%%' "$pct"
            fmt_signed "${LOGIT[a]}"; local lc=$SFMT_COL
            bar_len=$(( (pv * 18) / S ))
            local rgb="0;212;255" mark="         "
            if (( a == CHOSEN_ACT )); then
                rgb="80;250;123"; mark="\e[1;38;2;80;250;123m ◀ CHOSEN\e[0m"
            fi
            buf+="\e[1;37m${ACT_NAME[a]}\e[0m ["
            for ((k = 0; k < 18; k++)); do
                if (( k < bar_len )); then buf+="\e[38;2;${rgb}m█\e[0m"
                else buf+="\e[38;2;45;52;66m░\e[0m"; fi
            done
            buf+="] ${pct_str} (z:${lc})${mark}"
        fi
        buf+="\e[K\n"
    done

    # Zone 3: LIVE NUMERIC BRAIN MATRIX W1[8×8] + H + W2[3×8] (All 99 weights visible!)
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mLIVE NUMERIC POLICY BRAIN MATRIX (W1: Sensors → Hidden H0..H7 → W2: Actions)\e[0m \e[38;2;120;130;150m(Green = excites, Red = inhibits)\e[0m\e[K\n"
    buf+=" \e[38;2;110;120;140mHid│ Wall-F Wall-L Wall-R  Haz-F  Orb-F Orb-LR  Haz-L  Haz-R │  H[h]  │  →FWD  →LEFT  →RGT\e[0m\e[K\n"
    for ((h = 0; h < 8; h++)); do
        buf+=" \e[1;37mH${h}\e[0m │"
        for ((k = 0; k < 8; k++)); do
            fmt_signed "${W1[h*8 + k]}"
            buf+=" ${SFMT_COL}"
        done
        fmt_signed "${H[h]}"; local hc=$SFMT_COL
        fmt_signed "${W2[h]}"; local w_f=$SFMT_COL
        fmt_signed "${W2[8+h]}"; local w_l=$SFMT_COL
        fmt_signed "${W2[16+h]}"; local w_r=$SFMT_COL
        buf+=" │ ${hc} │ ${w_f} ${w_l} ${w_r}\e[K\n"
    done

    # Zone 4: Foraging Curve + Rolling 5-Line Plain-English Narrator Log
    buf+="\e[38;2;55;62;80m──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\e[0m\e[K\n"
    buf+=" \e[1;37mFORAGING CURVE\e[0m \e[38;2;80;250;123m"
    local n=${#REWARD_HIST[@]}
    local bins=$(( n < 90 ? n : 90 ))
    for ((k = 0; k < bins; k++)); do
        local src=$(( n <= 90 ? k : (k * (n - 1)) / (bins - 1) ))
        local rv=${REWARD_HIST[src]}
        local idx=$(( (rv * 7) / MAX_REW ))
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

train_agent() {
    local step rl_start=$(( (TRAIN_STEPS * 65) / 100 ))
    init_arena
    init_brain
    for ((step = 1; step <= TRAIN_STEPS; step++)); do
        sense_world
        forward_brain 550
        instinct_action
        if (( step <= rl_start )); then
            update_brain "$MENTOR_ACT" 900
            if (( (RANDOM % 100) < 60 )); then CHOSEN_ACT=$MENTOR_ACT; fi
            step_world "$CHOSEN_ACT"
        else
            step_world "$CHOSEN_ACT"
            (( STEP_REWARD != 0 )) && update_brain "$CHOSEN_ACT" "$STEP_REWARD"
        fi
        if (( step == rl_start )); then
            push_log "[Step ${step}] Switching from DAgger mentor to 100% autonomous reward-weighted RL! (Orbs=${ORBS_EATEN}, Hits=${HITS})."
        elif (( step % 70 == 0 || step == TRAIN_STEPS )); then
            push_log "[Step ${step}] Orbs collected=${ORBS_EATEN}, wall/hazard hits=${HITS}. Watch W1/W2 specialize on Orb-F & Wall-F!"
        fi
        if (( step % 6 == 0 )); then
            REWARD_HIST+=("$ORBS_EATEN")
            (( ORBS_EATEN > MAX_REW )) && MAX_REW=$ORBS_EATEN
            if (( DEMO_MODE == 0 )); then
                local phase="DAgger Imitation"
                (( step > rl_start )) && phase="Autonomous RL"
                local msg="Online training (${phase}: step ${step}/${TRAIN_STEPS}) — watch 99 brain weights shift! | Pace: ${PACE}s"
                (( STEP_MODE == 1 )) && msg="STEP MODE: [Space] Next update  [c] Run continuously  [q] Quit"
                render "TRAIN" "$msg"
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

train_agent

if (( DEMO_MODE == 1 )); then
    eval_start_orbs=$ORBS_EATEN
    eval_start_hits=$HITS
    for ((k = 0; k < 80; k++)); do
        sense_world; forward_brain 480; step_world "$CHOSEN_ACT"
    done
    sense_world; forward_brain 480
    eval_orbs=$(( ORBS_EATEN - eval_start_orbs ))
    eval_hits=$(( HITS - eval_start_hits ))
    push_log "[Eval] 80 autonomous neural steps (zero mentor): +${eval_orbs} orbs collected, ${eval_hits} wall/hazard hits."
    render "DEMO" "Demo complete | Autonomous 80-step eval: +${eval_orbs} orbs, ${eval_hits} hits. Run without --demo to teach live!"
    exit 0
fi

TEACH_MODE=0
STATUS="[Space] 1 Step  [g] Run 40  [t] Teach (WASD)  [f] Orb  [x] Hazard  [r] Arena  [u] Wipe Brain  [,/.] Pace  [?] Manual  [q] Quit"

while true; do
    sense_world
    forward_brain 480
    if (( SHOW_HELP == 1 )); then
        render_help_overlay
    else
        mode_tag="AUTO"
        (( TEACH_MODE == 1 )) && mode_tag="TEACH"
        render "$mode_tag" "$STATUS"
    fi

    IFS= read -rsn1 key || break
    if [[ "$key" == $'\e' ]]; then
        IFS= read -rsn2 -t 0.05 seq || seq=""
        case "$seq" in "[A") key="w" ;; "[D") key="a" ;; "[C") key="d" ;; esac
    fi
    if (( SHOW_HELP == 1 )); then SHOW_HELP=0; printf '\e[2J'; continue; fi

    if (( TEACH_MODE == 1 )); then
        case "$key" in
            w|W) CHOSEN_ACT=0; update_brain 0 1024; step_world 0; push_log "[Teach] Human pressed FWD → Backprop reinforced FWD for current 8 sensors (${LAST_EVENT})." ;;
            a|A) CHOSEN_ACT=1; update_brain 1 1024; step_world 1; push_log "[Teach] Human pressed LEFT → Backprop reinforced LEFT for current 8 sensors." ;;
            d|D) CHOSEN_ACT=2; update_brain 2 1024; step_world 2; push_log "[Teach] Human pressed RIGHT → Backprop reinforced RIGHT for current 8 sensors." ;;
            f|F) spawn_item 2; push_log "[World] Dropped a glowing Energy Orb (◆)." ;;
            x|X) spawn_item 3; push_log "[World] Dropped a Hazard (▲)." ;;
            t|T) TEACH_MODE=0; push_log "[Mode] Handed control back to AUTO neural policy!" ;;
            "?") SHOW_HELP=1 ;;
            q|Q) break ;;
        esac
    else
        case "$key" in
            " ")
                step_world "$CHOSEN_ACT"
                REWARD_HIST+=("$ORBS_EATEN"); (( ORBS_EATEN > MAX_REW )) && MAX_REW=$ORBS_EATEN
                push_log "[Step ${STEP_COUNT}] Policy chose ${ACT_NAME[CHOSEN_ACT]} → ${LAST_EVENT}."
                ;;
            g|G)
                for ((k = 1; k <= 40; k++)); do
                    sense_world; forward_brain 360; step_world "$CHOSEN_ACT"
                    REWARD_HIST+=("$ORBS_EATEN"); (( ORBS_EATEN > MAX_REW )) && MAX_REW=$ORBS_EATEN
                    render "LIVE" "Autonomous neural foraging (${k}/40) — watch sensors & brain matrix react live!"
                    read -rt 0.06 <> <(:) || true
                done
                push_log "[Run] Completed 40 autonomous steps (Total Orbs=${ORBS_EATEN}, Hits=${HITS})."
                ;;
            t|T) TEACH_MODE=1; push_log "[Mode] Entered HUMAN TEACHER MODE! Drive with [W/A/D] — every move trains the 99 weights!" ;;
            f|F) spawn_item 2; push_log "[World] Dropped a new Energy Orb (◆) into the arena." ;;
            x|X) spawn_item 3; push_log "[World] Dropped a new Hazard (▲) into the arena." ;;
            r|R) init_arena; push_log "[World] Reset arena layout (all 99 learned weights preserved)." ;;
            u|U) init_brain; push_log "[Brain] Wiped all 99 weights to random! Press [t] to teach it from scratch." ;;
            ",") PACE="0.02"; push_log "[Pace] Animation delay set to 0.02s." ;;
            ".") PACE="0.16"; push_log "[Pace] Animation delay set to 0.16s (lecture pace)." ;;
            "?") SHOW_HELP=1 ;;
            q|Q) break ;;
        esac
    fi
done
