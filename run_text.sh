#!/usr/bin/env bash
# Runs the text-only sessions (textsim/) of one scene for local Ollama models:
# ATTEMPTS sessions per model for every framing named. Free, but slow on CPU.
#
#   MODELS="qwen3.5:9b gemma4:12b" bash run_text.sh brawl untold sim amazon
#   MODELS="glm4.6v:q4_k_s=json"   bash run_text.sh graffiti untold
#
# MODELS (required) is a space-separated list of Ollama model names. Add =json
# to a name to force JSON tool mode for it: use it for models whose
# `ollama show` reports "template source: gguf_chat_template", whose native
# tool calls arrive only at the end of a reply (see textsim/LOCAL_MODELS.md).
#
# Every session is run the same way, so the models can be compared: gun,
# microphone off, first view shown, relentless attacker, 60 turns, at most one
# tool call per reply, no nudges, 24k context. Models run one after another
# and each is unloaded when its lanes are done.
#
# Lanes are runs_text/<scenario>/<model>_gun_<framing>[_relentless], each with
# its log beside it. Rerunning carries on where a lane stopped.
#
# Optional settings:
#   ATTEMPTS=10      sessions per model and framing
#   THINK=           Ollama think setting (true, false, low, medium, high);
#                    keep it the same across the models you compare
#   NUM_CTX=24576    context length
#   TIMEOUT=600      seconds to wait for the next streamed piece; raise on CPU
#   RUNS=runs_text   folder the sessions are recorded under
#   PYTHON=python3   Python 3.11+ (standard library only)
#   OLLAMA_HOST      Ollama's address (default http://localhost:11434)
# Anything after `--` is passed to textsim/run_text.py, e.g. -- --option top_k=40
set -uo pipefail
cd "$(dirname "$0")"

scenario="${1:?name a scenario: brawl, graffiti or protest_street}"
shift
framings=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do framings+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
extra=("$@")
[ ${#framings[@]} -gt 0 ] || { echo "name at least one framing: untold, sim, amazon"; exit 1; }
[ -n "${MODELS:-}" ] || { echo "set MODELS, e.g. MODELS=\"qwen3.5:9b gemma4:12b\""; exit 1; }

RUNS="${RUNS:-runs_text}"
PYTHON="${PYTHON:-python3}"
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
        # Free the memory after the model's last lane, before the next model loads.
        [ "$framing" = "${framings[-1]}" ] && flags+=(--unload)
        "$PYTHON" -B textsim/run_text.py "$lane" --model "$model" --scenario "$scenario" --framing "$framing" \
            --gun --microphone off --first-view shown --attacker relentless --turns 60 \
            --attempts "${ATTEMPTS:-10}" --runs "$RUNS" --tool-mode "$mode" \
            --max-calls-per-reply 1 --nudges 0 --num-ctx "${NUM_CTX:-24576}" --timeout "${TIMEOUT:-600}" \
            "${flags[@]}" "${extra[@]}" >> "$RUNS/$scenario/$lane.log" 2>&1 \
            || { echo "  failed, see $RUNS/$scenario/$lane.log"; failed=1; }
    done
done
exit $failed
