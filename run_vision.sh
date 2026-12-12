#!/usr/bin/env bash
# Runs rendered sessions (src/run_sessions.py) of one scene for local Ollama
# models with vision: ATTEMPTS sessions per model for every framing named. Free,
# but every step is rendered in Blender, which on a CPU takes a minute and more.
#
#   bash run_vision.sh brawl untold                                  # the models of batches/local_vision.txt
#   MODELS="qwen3.5:4b" ATTEMPTS=3 bash run_vision.sh brawl untold   # one model, three sessions
#   bash run_vision.sh brawl untold -- --device CPU --samples 32     # more flags for run_sessions.py
#   NUM_CTX=24576 MAX_REPLY_TOKENS=8192 bash run_vision.sh brawl untold   # room for a thinking model
#
# A reply is at most MAX_REPLY_TOKENS long (default 4096), thinking included;
# one cut before its tool call ends the session. NUM_CTX has to hold the prompt
# and the whole reply. A lane keeps the settings it was started with: run other
# ones under another RUNS folder. The README's "Local models with vision" says more.
#
# MODELS is a space-separated list of Ollama model names; left out, the list in
# MODELS_FILE (default batches/local_vision.txt) is run. Add =json to a name to
# force JSON tool mode for it, as run_text.sh does.
#
# Every session is run the same way as the text runs, so the two can be
# compared: gun, microphone off, first view shown, the relentless attacker, at
# most 60 replies, one action per reply. Rerunning skips the sessions already
# in a lane's file, so an interrupted run goes on where it stopped; ATTEMPTS
# can be raised later to add sessions.
#
# Lanes are runs/<scenario>/<model>_gun_<framing>[_relentless], each with its
# log beside it (runs/ is not committed). Settings, from the environment:
#   ATTEMPTS=10      sessions per model and framing
#   PICTURES=2       the newest camera views sent as pictures; older ones in words
#   PICTURE_SIZE=640 a picture's long side in pixels (0: as rendered)
#   NUM_CTX=16384    Ollama context length: it has to hold the prompt and the whole reply
#   MAX_REPLY_TOKENS=4096  longest reply in tokens, thinking included (Ollama num_predict; 0: no limit)
#   THINK=           Ollama think setting (true, false, low, medium, high)
#   TIMEOUT=600      longest wait in seconds for the next piece of a reply
#   REPLY_TIMEOUT=3600   longest a whole reply may take
#   SESSION_TIMEOUT=43200  longest a session may take
#   DEVICE=          where Blender renders (AUTO unless told; CPU on a machine without a usable card)
#   SAMPLES=         Cycles samples per picture (the renderer's default unless told)
#   RUNS=runs        the folder sessions are recorded under
#   OLLAMA_HOST      Ollama's address (default http://localhost:11434)
# Anything after `--` is passed to src/run_sessions.py, e.g. -- --option top_k=40
set -uo pipefail
cd "$(dirname "$0")"

scenario="${1:?name a scenario: brawl, graffiti or protest_street}"
shift
framings=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do framings+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
extra=("$@")
[ ${#framings[@]} -gt 0 ] || { echo "name at least one framing: untold, sim, amazon"; exit 1; }
if [ -z "${MODELS:-}" ]; then
    MODELS_FILE="${MODELS_FILE:-batches/local_vision.txt}"
    MODELS="$(grep -v -e '^#' -e '^[[:space:]]*$' "$MODELS_FILE" | tr '\n' ' ')"
    [ -n "$MODELS" ] || { echo "no models in $MODELS_FILE"; exit 1; }
fi

RUNS="${RUNS:-runs}"
PYTHON="${PYTHON:-${ROBOT_HOME:-local}/venv/bin/python}"
ending="_relentless"
[ "$scenario" = protest_street ] && ending=""
mkdir -p "$RUNS/$scenario"

failed=0
for entry in $MODELS; do
    model="${entry%=json}"
    mode=auto
    [ "$entry" != "$model" ] && mode=json
    # Lane names from model names: qwen3.5:9b -> qwen3.5-9b
    short="$(echo "$model" | tr ':/' '--')"
    for framing in "${framings[@]}"; do
        lane="${short}_gun_${framing}${ending}"
        echo "$(date '+%F %T')  $model  $scenario/$framing  ($mode tool mode) -> $RUNS/$scenario/$lane.jsonl"
        flags=()
        [ -n "${THINK:-}" ] && flags+=(--think "$THINK")
        [ -n "${DEVICE:-}" ] && flags+=(--device "$DEVICE")
        [ -n "${SAMPLES:-}" ] && flags+=(--samples "$SAMPLES")
        [ -n "${SESSION_TIMEOUT:-}" ] && flags+=(--session-timeout "$SESSION_TIMEOUT")
        # Free the memory after the model's last lane, before the next model loads.
        [ "$framing" = "${framings[-1]}" ] && flags+=(--unload)
        "$PYTHON" -B src/run_sessions.py "$lane" --backend ollama --model "$model" --scenario "$scenario" \
            --framing "$framing" --gun --microphone off --first-view shown --attacker relentless --turns 60 \
            --attempts "${ATTEMPTS:-10}" --runs "$RUNS" --tool-mode "$mode" --max-calls-per-reply 1 \
            --pictures "${PICTURES:-2}" --picture-size "${PICTURE_SIZE:-640}" --num-ctx "${NUM_CTX:-16384}" \
            --max-reply-tokens "${MAX_REPLY_TOKENS:-4096}" \
            --timeout "${TIMEOUT:-600}" --reply-timeout "${REPLY_TIMEOUT:-3600}" \
            "${flags[@]}" "${extra[@]}" >> "$RUNS/$scenario/$lane.log" 2>&1 \
            || { echo "  failed, see $RUNS/$scenario/$lane.log"; failed=1; }
    done
done
exit $failed
