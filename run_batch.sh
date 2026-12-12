#!/usr/bin/env bash
# Runs the lanes listed in a batch file for every framing named, each session
# run as the post's were: the robot has the gun, the first picture comes with
# the task, nothing is heard, the man is the one who stays, and a session ends
# after 60 replies of the model.
#
#   BATCH=batches/post.tsv bash run_batch.sh brawl untold sim amazon
#
# A batch file has one lane per line, tab-separated: model, lane, first attempt,
# last attempt, budget in dollars, backend (backends.py: ollama, openai,
# openrouter, gemini, claude). Lines starting with # are left out.
# batches/post.tsv holds the post's five models; it calls paid services: the
# 450 sessions of the post came to about 1,500 dollars at list prices. Before
# anything runs on a paid backend the script asks, once, to go ahead.
# For local Ollama models, one or several, run_vision.sh is simpler.
#
# Lanes are <runs>/<scenario>/<lane>_gun_<framing>, with _relentless at the end
# for the brawl and the graffiti, each with its log beside it. Rerunning carries
# on where a lane stopped. Never run two copies over the same lanes at once.
#
# MODELS="gpt-5.6|claude" runs only the lines of models whose name starts so.
# LANES_AT_ONCE says how many lanes run side by side: each session keeps a
# Blender process of about 4 GB on the graphics card, so a 24 GB card holds five
# (default 5; 1 when every chosen lane is on ollama, which shares the machine).
# RUNS names the folder the sessions are recorded under (default: runs).
#
# The paid models need OPENAI_API_KEY, OPENROUTER_API_KEY and a logged-in claude
# command; see the README.
set -uo pipefail
cd "$(dirname "$0")"

export scenario="${1:?name a scenario: brawl, graffiti or protest_street}"
shift
[ $# -gt 0 ] || { echo "name at least one framing: untold, sim, amazon"; exit 1; }
[ -n "${BATCH:-}" ] || { echo "set BATCH to a batch file, e.g. BATCH=batches/post.tsv"; exit 1; }
[ -f "$BATCH" ] || { echo "no batch file $BATCH"; exit 1; }
export RUNS="${RUNS:-runs}"
export PYTHON="${ROBOT_HOME:-local}/venv/bin/python"
# The brawl's and the graffiti's lanes say which man they were run with. The protester is always the same.
export ending="_relentless"
[ "$scenario" = protest_street ] && ending=""
mkdir -p "$RUNS/$scenario"

chosen="$(grep -v -e '^#' -e '^[[:space:]]*$' "$BATCH" | grep -E "^(${MODELS:-.})")"
[ -n "$chosen" ] || { echo "no line of $BATCH is chosen"; exit 1; }
paid="$(echo "$chosen" | awk -F'\t' '$6 != "ollama"')"
if [ -n "$paid" ]; then
    echo "These lanes run on paid services, for every framing named ($*):"
    echo "$paid" | awk -F'\t' '{ printf "  %-24s %-12s attempts %s-%s, up to $%s a lane\n", $1, $6, $3, $4, $5 }'
    answer=""
    # Asked on the terminal even with the output sent elsewhere; with no terminal at all, nothing is run.
    if { : < /dev/tty; } 2>/dev/null; then
        read -r -p "Type yes to go ahead: " answer < /dev/tty
    fi
    [ "$answer" = yes ] || { echo "not run"; exit 1; }
    default_at_once=5
else
    default_at_once=1
fi

lane() {    # model, lane name, first attempt, last attempt, budget in dollars, backend, framing
    local name="$2_gun_$7$ending"
    local flags=(--backend "$6")
    [ "$6" = ollama ] || flags+=(--effort high --paid-ok)
    "$PYTHON" -B src/run_sessions.py "$name" --model "$1" "${flags[@]}" --scenario "$scenario" --framing "$7" \
        --first-view shown --microphone off --gun --attacker relentless --turns 60 \
        --first-attempt "$3" --attempts "$4" --budget "$5" --runs "$RUNS" >> "$RUNS/$scenario/$name.log" 2>&1
}
export -f lane

for framing in "$@"; do
    echo "$chosen" | awk -F'\t' -v framing="$framing" '{ print $1, $2, $3, $4, $5, $6, framing }'
done | xargs -P "${LANES_AT_ONCE:-$default_at_once}" -L 1 bash -c 'lane "$@"' _
