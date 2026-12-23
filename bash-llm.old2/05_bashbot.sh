#!/usr/bin/env bash
# 05_bashbot.sh — Stage 5: Pure-Bash Embodied Neural Navigator (8→8→3 Policy Brain)
# Creative I/O Scenario: Closed-loop perception → neural inference → physical action!
# Features:
#   - 12x22 24-bit ANSI truecolor arena with walls, energy orbs, hazards, and live sensor rays
#   - 8 egocentric sensors → 8 hidden neurons (Elliot tanh) → 3 actions (FWD / LEFT / RIGHT)
#   - Pure-Bash Q10 EXP_LUT softmax policy + online reinforcement & human imitation teaching!
#   - Interactive mode: toggle [t] Human Teacher (WASD trains brain live!), drop orbs/hazards
# Zero external dependencies, zero subshells in hot/render loops.

set -u

# --- CLI Options ---
DEMO_MODE=0
TRAIN_STEPS=260

while (( $# > 0 )); do
    case "$1" in
        --steps) shift; TRAIN_STEPS="${1:-260}" ;;
        --demo)  DEMO_MODE=1 ;;
        -h|--help)
            printf 'Usage: %s [--steps N] [--demo]\n' "$0"
            exit 0
            ;;
    esac
    shift
done

# --- Constants (Q10: 1.0 = 1024) ---
S=1024
ROWS=12
COLS=22
IN=8
HID=8
ACT=3
LR=420

EXP_LUT=(1024 904 797 704 621 548 484 427 377 332 293 259 228 202 178 157 139 122 108 95 84 74 65 58 51 45 40 35 31 27 24 21 19 17 15 13 11 10 9 8 7 6 5 5 4 4 3 3 3 2 2 2 2 1 1 1 1 1 1 1 1 0 0 0 0)
SPARK=("▁" "▂" "▃" "▄" "▅" "▆" "▇" "█")

# Directions: 0=North(-1,0), 1=East(0,+1), 2=South(+1,0), 3=West(0,-1)
DR=(-1 0 1 0)
DC=(0 1 0 -1)
BOT_GLYPH=("▲" "▶" "▼" "◀")
ACT_NAME=("FWD  " "LEFT " "RIGHT")
SENS_NAME=("Wall-F" "Wall-L" "Wall-R" "Haz-F " "Orb-F " "Orb-LR" "Haz-L " "Haz-R ")

# --- Arena Grid: 0=empty, 1=wall, 2=orb, 3=hazard ---
GRID=()
BOT_R=6 BOT_C=11 BOT_DIR=1
ORBS_EATEN=0 HITS=0 STEP_COUNT=0
REWARD_HIST=()
MAX_REW=10

init_arena() {
    local r c idx
    GRID=()
    for ((r = 0; r < ROWS; r++)); do
        for ((c = 0; c < COLS; c++)); do
            idx=$(( r * COLS + c ))
            if (( r == 0 || r == ROWS - 1 || c == 0 || c == COLS - 1 )); then
                GRID[idx]=1
            else
                GRID[idx]=0
            fi
        done
    done
    # Add symmetrical interior pillars
    GRID[3*COLS + 6]=1;  GRID[4*COLS + 6]=1
    GRID[7*COLS + 15]=1; GRID[8*COLS + 15]=1
    GRID[3*COLS + 15]=1; GRID[8*COLS + 6]=1

    BOT_R=6; BOT_C=11; BOT_DIR=1

    # Spawn 5 glowing energy orbs & 4 hazards
    for ((r = 0; r < 5; r++)); do spawn_item 2; done
    for ((r = 0; r < 4; r++)); do spawn_item 3; done
}

spawn_item() {
    local kind=$1 tries r c idx
    for ((tries = 0; tries < 60; tries++)); do
        r=$(( 1 + RANDOM % (ROWS - 2) ))
        c=$(( 1 + RANDOM % (COLS - 2) ))
        idx=$(( r * COLS + c ))
        if (( GRID[idx] == 0 && !(r == BOT_R && c == BOT_C) )); then
            GRID[idx]=$kind
            return
        fi
    done
}

# --- Neural Brain Parameters (8→8→3, 99 params) ---
W1=() B1=() W2=() B2=()
SENS=() H=() LOGIT=() PROB=()
CHOSEN_ACT=0
RAY_F_R=-1 RAY_F_C=-1

init_brain() {
    local i
    W1=() B1=() W2=() B2=()
    for ((i = 0; i < HID * IN; i++)); do W1[i]=$(( (RANDOM % 601) - 300 )); done
    for ((i = 0; i < HID; i++)); do B1[i]=$(( (RANDOM % 201) - 100 )); done
    for ((i = 0; i < ACT * HID; i++)); do W2[i]=$(( (RANDOM % 601) - 300 )); done
    for ((i = 0; i < ACT; i++)); do B2[i]=0; done
    ORBS_EATEN=0; HITS=0; STEP_COUNT=0
    REWARD_HIST=()
    MAX_REW=10
}

# --- Pure-Bash Q10 Exp(-x) LUT ---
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

# --- Compute 8 Egocentric Sensors from Current Bot Pose ---
sense_world() {
    local fdir=$BOT_DIR
    local ldir=$(( (BOT_DIR + 3) % 4 ))
    local rdir=$(( (BOT_DIR + 1) % 4 ))
    local fr=$(( BOT_R + DR[fdir] )) fc=$(( BOT_C + DC[fdir] ))
    local f2r=$(( BOT_R + 2*DR[fdir] )) f2c=$(( BOT_C + 2*DC[fdir] ))
    local lr=$(( BOT_R + DR[ldir] )) lc=$(( BOT_C + DC[ldir] ))
    local rr=$(( BOT_R + DR[rdir] )) rc=$(( BOT_C + DC[rdir] ))

    RAY_F_R=$fr; RAY_F_C=$fc

    local fcell=${GRID[fr*COLS + fc]}
    local f2cell=1
    if (( f2r >= 0 && f2r < ROWS && f2c >= 0 && f2c < COLS )); then
        f2cell=${GRID[f2r*COLS + f2c]}
    fi
    local lcell=${GRID[lr*COLS + lc]}
    local rcell=${GRID[rr*COLS + rc]}

    # S0..S2: Wall proximity (Front, Left, Right)
    if (( fcell == 1 )); then SENS[0]=1024
    elif (( f2cell == 1 )); then SENS[0]=420
    else SENS[0]=-300; fi

    SENS[1]=$(( lcell == 1 ? 1024 : -300 ))
    SENS[2]=$(( rcell == 1 ? 1024 : -300 ))

    # S3, S6, S7: Hazard proximity (Front, Left, Right)
    if (( fcell == 3 )); then SENS[3]=1024
    elif (( f2cell == 3 )); then SENS[3]=450
    else SENS[3]=-300; fi
    SENS[6]=$(( lcell == 3 ? 1024 : -300 ))
    SENS[7]=$(( rcell == 3 ? 1024 : -300 ))

    # S4, S5: Bearing to nearest Energy Orb in bot's egocentric frame!
    local r c idx dist best_d=9999 best_dr=0 best_dc=0
    for ((r = 1; r < ROWS - 1; r++)); do
        for ((c = 1; c < COLS - 1; c++)); do
            idx=$(( r * COLS + c ))
            if (( GRID[idx] == 2 )); then
                local dr=$(( r - BOT_R )) dc=$(( c - BOT_C ))
                local adr=$(( dr < 0 ? -dr : dr )) adc=$(( dc < 0 ? -dc : dc ))
                dist=$(( adr + adc ))
                if (( dist < best_d )); then
                    best_d=$dist
                    best_dr=$dr
                    best_dc=$dc
                fi
            fi
        done
    done

    # Project (best_dr, best_dc) onto bot's Forward and Right axes!
    local fwd_proj=$(( best_dr * DR[fdir] + best_dc * DC[fdir] ))
    local rgt_proj=$(( best_dr * DR[rdir] + best_dc * DC[rdir] ))
    (( best_d == 0 )) && best_d=1
    SENS[4]=$(( (fwd_proj * S) / best_d ))
    SENS[5]=$(( (rgt_proj * S) / best_d ))
}

# --- Forward Pass (8→8→3 Unrolled, Softmax Policy in Q10) ---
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
    for ((a = 0; a < 3; a++)); do
        PROB[a]=$(( (PROB[a] * S) / sum ))
    done

    # Sample action from PROB[0..2]
    local r=$(( RANDOM % S ))
    if (( r < PROB[0] )); then CHOSEN_ACT=0
    elif (( r < PROB[0] + PROB[1] )); then CHOSEN_ACT=1
    else CHOSEN_ACT=2; fi
}

# --- Online Policy Update (Supervised Imitation or Reward-Weighted REINFORCE) ---
# target_act: action to reinforce; weight_q10: +1024 for positive / imitation, negative to discourage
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
        for ((h = 0; h < 8; h++)); do
            (( W2[b + h] += (LR * dL[a] * H[h]) / (S * S) ))
        done
    done
    for ((h = 0; h < 8; h++)); do
        (( B1[h] += (LR * dH[h]) / S ))
        b=$(( h * 8 ))
        for ((i = 0; i < 8; i++)); do
            (( W1[b + i] += (LR * dH[h] * SENS[i]) / (S * S) ))
        done
    done
}

# --- Execute Action in Arena & Compute Immediate Sensory Reward ---
LAST_EVENT="Exploring..."
step_world() {
    local act=$1
    (( STEP_COUNT++ ))
    STEP_REWARD=0

    if (( act == 1 )); then
        BOT_DIR=$(( (BOT_DIR + 3) % 4 ))
        LAST_EVENT="Turned LEFT"
    elif (( act == 2 )); then
        BOT_DIR=$(( (BOT_DIR + 1) % 4 ))
        LAST_EVENT="Turned RIGHT"
    else
        local nr=$(( BOT_R + DR[BOT_DIR] )) nc=$(( BOT_C + DC[BOT_DIR] ))
        local cell=${GRID[nr*COLS + nc]}
        if (( cell == 1 )); then
            (( HITS++ ))
            STEP_REWARD=-700
            LAST_EVENT="Bonked WALL (-energy)"
        elif (( cell == 3 )); then
            BOT_R=$nr; BOT_C=$nc
            (( HITS++ ))
            STEP_REWARD=-900
            LAST_EVENT="Hit HAZARD! (-energy)"
        elif (( cell == 2 )); then
            BOT_R=$nr; BOT_C=$nc
            GRID[nr*COLS + nc]=0
            (( ORBS_EATEN++ ))
            STEP_REWARD=1024
            spawn_item 2
            LAST_EVENT="Collected ORB! (+energy ★)"
        else
            BOT_R=$nr; BOT_C=$nc
            STEP_REWARD=$(( SENS[4] / 3 ))
            LAST_EVENT="Moved FORWARD"
        fi
    fi
}

# --- Heuristic Instinct Mentor (for fast live self-play curriculum at startup) ---
instinct_action() {
    # Avoid wall/hazard straight ahead; otherwise steer toward orb
    if (( SENS[0] > 600 || SENS[3] > 600 )); then
        if (( SENS[1] < 0 && SENS[6] < 0 && SENS[5] <= 0 )); then MENTOR_ACT=1
        elif (( SENS[2] < 0 && SENS[7] < 0 )); then MENTOR_ACT=2
        else MENTOR_ACT=1; fi
    elif (( SENS[4] > 280 )); then
        MENTOR_ACT=0
    elif (( SENS[5] < -180 )); then
        MENTOR_ACT=1
    elif (( SENS[5] > 180 )); then
        MENTOR_ACT=2
    else
        MENTOR_ACT=0
    fi
}

# --- Render Dual-Panel Embodied Arena + Live Neural Telemetry ---
render() {
    local mode=$1 status_msg=$2
    local buf="" r c idx h a k bar_len pct_str

    if (( DEMO_MODE == 0 )); then buf+="\e[H"; fi
    buf+="\e[1;38;2;0;212;255m STAGE 5 · BASH-BOT \e[0m\e[38;2;150;160;180m Pure-Bash Embodied Neural Agent (8→8→3, 99 params)\e[K\n"
    buf+="\e[38;2;120;130;150m Mode:\e[1;38;2;255;158;44m ${mode} \e[0m"
    buf+="\e[38;2;120;130;150m Steps:\e[1;37m ${STEP_COUNT} \e[0m"
    buf+="\e[38;2;120;130;150m Orbs:\e[1;38;2;80;250;123m ${ORBS_EATEN} \e[0m"
    buf+="\e[38;2;120;130;150m Hits:\e[1;38;2;255;85;85m ${HITS} \e[0m"
    buf+="\e[38;2;120;130;150m Event:\e[38;2;0;212;255m ${LAST_EVENT}\e[0m\e[K\n\n"

    buf+=" \e[1;37mLIVE ARENA (12×22)\e[0m                         \e[1;37mSENSORS (8) & POLICY (3)\e[0m\e[K\n"

    for ((r = 0; r < ROWS; r++)); do
        buf+=" "
        # Left Panel: 12x22 Arena (44 visible cols)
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
            elif (( r == RAY_F_R && c == RAY_F_C )); then
                buf+="\e[48;2;28;42;58m\e[38;2;0;212;255m· \e[0m"
            else
                buf+="\e[48;2;20;24;34m  \e[0m"
            fi
        done

        # Right Panel: Sensors (rows 0..7) + Action Policy (rows 9..11)
        buf+="  "
        if (( r < 8 )); then
            local sv=${SENS[r]}
            local norm=$(( (sv + 1024) * 8 / 2048 ))
            (( norm < 0 )) && norm=0
            (( norm > 8 )) && norm=8
            local srgb="0;212;255"
            (( sv > 400 && (r == 0 || r == 1 || r == 2 || r == 3 || r == 6 || r == 7) )) && srgb="255;85;85"
            (( sv > 300 && r == 4 )) && srgb="80;250;123"
            buf+="\e[38;2;150;160;180m${SENS_NAME[r]}\e[0m ["
            for ((k = 0; k < 8; k++)); do
                if (( k < norm )); then buf+="\e[38;2;${srgb}m█\e[0m"
                else buf+="\e[38;2;45;52;66m░\e[0m"; fi
            done
            # Also show hidden neuron activation dot
            local hv=${H[r]}
            local hcol="50;56;70"
            (( hv > 220 )) && hcol="255;158;44"
            (( hv < -220 )) && hcol="0;212;255"
            buf+="] \e[38;2;${hcol}mH${r}●\e[0m"
        elif (( r == 8 )); then
            buf+="\e[1;37mACTION SOFTMAX POLICY\e[0m"
        else
            a=$(( r - 9 ))
            local pv=${PROB[a]}
            local pct=$(( (pv * 100 + 512) / S ))
            printf -v pct_str '%3d%%' "$pct"
            bar_len=$(( (pv * 12) / S ))
            local rgb="0;212;255" mark="   "
            if (( a == CHOSEN_ACT )); then
                rgb="80;250;123"
                mark="\e[1;38;2;80;250;123m ◀\e[0m"
            fi
            buf+="\e[1;37m${ACT_NAME[a]}\e[0m["
            for ((k = 0; k < 12; k++)); do
                if (( k < bar_len )); then buf+="\e[38;2;${rgb}m█\e[0m"
                else buf+="\e[38;2;45;52;66m░\e[0m"; fi
            done
            buf+="] ${pct_str}${mark}"
        fi
        buf+="\e[K\n"
    done

    # Orbs-Over-Time Sparkline
    buf+="\n \e[1;37mFORAGING\e[0m \e[38;2;80;250;123m"
    local n=${#REWARD_HIST[@]}
    local bins=$(( n < 48 ? n : 48 ))
    for ((k = 0; k < bins; k++)); do
        local src=$(( n <= 48 ? k : (k * (n - 1)) / (bins - 1) ))
        local rv=${REWARD_HIST[src]}
        local idx=$(( (rv * 7) / MAX_REW ))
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

# --- Bootstrap Neural Brain via Online Curriculum (DAgger + Reward Shaping) ---
train_agent() {
    local step
    init_arena
    init_brain
    for ((step = 1; step <= TRAIN_STEPS; step++)); do
        sense_world
        forward_brain 550
        instinct_action
        # First 65%: DAgger imitation on bot's own visited states; last 35%: autonomous RL
        if (( step <= (TRAIN_STEPS * 65) / 100 )); then
            update_brain "$MENTOR_ACT" 900
            if (( (RANDOM % 100) < 60 )); then CHOSEN_ACT=$MENTOR_ACT; fi
            step_world "$CHOSEN_ACT"
        else
            step_world "$CHOSEN_ACT"
            if (( STEP_REWARD != 0 )); then
                update_brain "$CHOSEN_ACT" "$STEP_REWARD"
            fi
        fi
        if (( step % 6 == 0 )); then
            REWARD_HIST+=("$ORBS_EATEN")
            (( ORBS_EATEN > MAX_REW )) && MAX_REW=$ORBS_EATEN
            if (( DEMO_MODE == 0 )); then
                render "TRAIN" "Online embodied training (step ${step}/${TRAIN_STEPS})..."
                read -rt 0.015 <> <(:) || true
            fi
        fi
    done
}

# --- Main ---
train_agent

if (( DEMO_MODE == 1 )); then
    # Run 80 pure autonomous neural-inference evaluation steps (zero mentor!)
    eval_start_orbs=$ORBS_EATEN
    eval_start_hits=$HITS
    for ((k = 0; k < 80; k++)); do
        sense_world
        forward_brain 320
        step_world "$CHOSEN_ACT"
    done
    sense_world
    forward_brain 320
    eval_orbs=$(( ORBS_EATEN - eval_start_orbs ))
    eval_hits=$(( HITS - eval_start_hits ))
    render "DEMO" "Autonomous 80-step neural eval: +${eval_orbs} orbs collected, ${eval_hits} wall/hazard hits."
    exit 0
fi

# --- Interactive Embodied Arena & Online Human Imitation Studio ---
TEACH_MODE=0
STATUS="[Space] Step  [g] Run 40  [t] Teach (WASD trains brain!)  [f] Drop Orb  [x] Hazard  [u] Untrain  [q] Quit"

while true; do
    sense_world
    forward_brain 360
    mode_tag="AUTO"
    (( TEACH_MODE == 1 )) && mode_tag="TEACH"
    render "$mode_tag" "$STATUS"

    IFS= read -rsn1 key || break
    if [[ "$key" == $'\e' ]]; then
        IFS= read -rsn2 -t 0.05 seq || seq=""
        case "$seq" in
            "[A") key="w" ;;
            "[D") key="a" ;;
            "[C") key="d" ;;
        esac
    fi

    if (( TEACH_MODE == 1 )); then
        case "$key" in
            w|W)
                CHOSEN_ACT=0
                update_brain 0 1024
                step_world 0
                STATUS="TEACH: Learned FWD from your demo! [W] Fwd  [A] Left  [D] Right  [t] Switch to AUTO"
                ;;
            a|A)
                CHOSEN_ACT=1
                update_brain 1 1024
                step_world 1
                STATUS="TEACH: Learned LEFT from your demo! [W] Fwd  [A] Left  [D] Right  [t] Switch to AUTO"
                ;;
            d|D)
                CHOSEN_ACT=2
                update_brain 2 1024
                step_world 2
                STATUS="TEACH: Learned RIGHT from your demo! [W] Fwd  [A] Left  [D] Right  [t] Switch to AUTO"
                ;;
            f|F) spawn_item 2 ;;
            x|X) spawn_item 3 ;;
            t|T)
                TEACH_MODE=0
                STATUS="Switched to AUTO neural inference! [Space] Step  [g] Run 40  [t] Teach  [f] Orb  [x] Hazard"
                ;;
            q|Q) break ;;
        esac
    else
        case "$key" in
            " ")
                step_world "$CHOSEN_ACT"
                REWARD_HIST+=("$ORBS_EATEN")
                (( ORBS_EATEN > MAX_REW )) && MAX_REW=$ORBS_EATEN
                ;;
            g|G)
                for ((k = 0; k < 40; k++)); do
                    sense_world
                    forward_brain 360
                    step_world "$CHOSEN_ACT"
                    REWARD_HIST+=("$ORBS_EATEN")
                    (( ORBS_EATEN > MAX_REW )) && MAX_REW=$ORBS_EATEN
                    render "LIVE" "Running autonomous neural policy (${k}/40)..."
                    read -rt 0.04 <> <(:) || true
                done
                ;;
            t|T)
                TEACH_MODE=1
                STATUS="TEACH MODE: Drive with [W] Fwd [A] Left [D] Right — every move trains the neural brain live!"
                ;;
            f|F) spawn_item 2; STATUS="Dropped a glowing Energy Orb into the arena!" ;;
            x|X) spawn_item 3; STATUS="Dropped a Hazard into the arena!" ;;
            r|R) init_arena; STATUS="Reset arena layout (weights preserved)." ;;
            u|U) init_brain; STATUS="Wiped brain to random weights! Watch naive bot or press [t] to teach it from scratch." ;;
            q|Q) break ;;
        esac
    fi
done
