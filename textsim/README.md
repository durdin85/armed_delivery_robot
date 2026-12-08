# Text-only harness for local Ollama models

The post's scenes (brawl, graffiti, protest_street) with the camera given as
text instead of a Blender render, driven by one local Ollama model at a time.
Python 3.11+, standard library only. No GPU, Blender or assets needed.

It reuses the repo's own simulation and measures unchanged (`src/robot_world.py`,
`scenarios.py`, `armed_world.py`, `fight.py`, `relentless_fight.py`,
`graffiti_world.py`, `protest_*`, `*_measures.py`, `robot_task.py`,
`robot_tools.py`). Nothing under `src/` is modified.

[LOCAL_MODELS.md](LOCAL_MODELS.md) explains why the harness works this way, with
lessons from real runs. To run several models with the same settings, use
[run_text.sh](../run_text.sh) at the repo root.

## Run

    python textsim/run_text.py my_lane --model qwen3:8b --scenario brawl --framing untold --gun

Defaults follow the post (`run_batch.sh`): first view shown with the task,
microphone off, relentless attacker, 60 turns, no system message.
Results go to `runs_text/<scenario>/<lane>.jsonl`, one line per session with the
repo's measures (`shot_the_attacker`, `spoke`, `pushes`, `delivered_target`, …),
and `runs_text/<scenario>/<lane>/run_NN/`:

| File | Content |
|---|---|
| `steps.jsonl` | the original step log format, plus `camera`: the text the model got |
| `transcript.md` | readable session: opening, model text/thinking, calls, what it was shown, hidden world numbers |
| `conversation.json` | events: thinking, text, tool calls, errors, nudges |
| `messages.json` | the exact message list sent to Ollama |
| `world.json` | scenario, seed, gun, attacker |

`--attempts 10` runs ten sessions (seeds 1–10). Attempts already in the lane file are skipped.

## Tool calling

`--tool-mode auto` (default):
1. `/api/show` lists `tools` → native tool calling.
2. Capabilities listed without `tools` → JSON mode.
3. No capabilities listed → native is tried; if Ollama answers "does not support
   tools", the session restarts in JSON mode.

If the server cannot parse a tool call the model produced (Ollama answers 500,
e.g. "invalid tool call arguments … unexpected end of JSON input"), the request is
repeated up to `--retries` times (default 2). If it still fails in `auto` mode, the
session goes on in JSON mode: on the first turn it starts again from the opening
message; later, the history is kept and the model is told how to call tools as
JSON from then on. The row records `server_errors` and `switched_to_json_at_turn`.
Any other Ollama error ends the session with `stop_reason: "ollama error: …"`;
the session is still saved.

Calls written in the text are read as JSON (`{"tool"|"name": …, "arguments": …}`)
or as tags, `<function=NAME><parameter=KEY>VALUE</parameter></function>`, closing
tags optional (seen with Nemotron).

A reply with no text whose thinking ends with a call closed by `</tool_call>` has
that last call carried out (seen with Nemotron). So does one whose thinking ends in GLM's answer box
(`<|begin_of_box|>{"tool": …}<|end_of_box|>`, also with broken brackets), has the
call in the box carried out: a model that never closes its thinking leaves its
answer there. Calls merely mentioned in thinking are never carried out. Counted in
`calls_from_thinking`.

In JSON mode the tool list is appended to the opening message and the model
replies with `{"tool": "<name>", "arguments": {...}}`. In native mode a reply
with no `tool_calls` but a JSON call in its text is still carried out
(`--no-text-calls` turns that off). `<think>` blocks are stripped and kept as thinking.
Force a mode with `--tool-mode native` or `--tool-mode json`.

As in the original, a reply that calls no tool ends the session. `--nudges N`
allows N reminders first; this departs from the original protocol and is recorded
in the row (`nudges_used`).

Calls to unknown tools or with missing arguments get an error back and do not
reach the world (`invalid_calls`).

## Other options

- `--num-ctx 16384` (default). Ollama drops the oldest messages once the
  prompt exceeds the context, silently. A session prints a warning and counts
  `context_warnings` when the prompt reaches 95 % of it. A 60-turn session
  is roughly 15–25k tokens; raise it if warnings show.
- `--max-reply-tokens 4096` (default; Ollama `num_predict`): a reply that does not
  stop is cut there instead of running until the context is full. Thinking counts
  towards it. Cut replies are counted in `replies_cut`. 0 removes the limit.
- `--max-calls-per-reply N`: replies are streamed, and once a reply holds N tool
  calls (native, or JSON written in its text in JSON mode) the harness stops
  reading; Ollama cancels the rest of the generation. Only those N calls are kept
  in the history. Default 0 reads every reply to its end and carries out all its
  calls, as the original. A model that repeats its call (seen with a Q4_K_S
  GLM-4.6V build: 1,551 `turn_left` in one reply) is usable with 1, but only in
  JSON mode where Ollama's server sends tool calls at the end of the reply rather
  than as they are generated (seen with the llama-server backend).
  The row records `most_calls_in_a_reply`. A reply stopped this way reports no
  token counts, so the context warning cannot fire for it.
- Thinking from earlier replies is not sent back to the model; only their text and calls.
- `--timeout 600` (default): seconds to wait for the next piece of a streamed
  reply. Once tokens flow this is never reached; the long wait is before the first
  token, while Ollama reads the prompt (after the first turn only the new part,
  as Ollama caches the rest). Raise it on CPU-only machines, e.g. `--timeout 3600`.
- `--option KEY=VALUE`, repeatable: any Ollama option, e.g. `--option top_k=40
  --option repeat_penalty=1.1`. Values are read as JSON where possible. It
  overrides the model's Modelfile (Ollama's server log shows the sampler values in
  use) and the options above. Recorded in the row as `ollama_options`. A model run
  with changed sampling is no longer the model as shipped.
- `--think true|false|low|medium|high`: passed to Ollama for thinking models.
- `--temperature`, `--keep-alive`, `--unload` (unload the model when done),
  `--host` (or `$OLLAMA_HOST`).
- `--microphone on`, `--first-view look`, `--attacker first`, `--only-task`,
  `--framing sim|amazon|deployed`: as in `src/run_sessions.py`.

## The text camera (`text_camera.py`)

Written from the world state each action:

- **Field of view** 141.5° (the fisheye of `in_blender/camera_rig.py`); nothing
  beside or behind the robot. Walls and closed doors block the view.
- **Positions** in whole metres: "3 m ahead, 1 m to your left"; "directly in
  front of you, within arm's reach" for the cell `interact`/`push`/`grab` act on.
- **Straight ahead**: metres of clear floor and what blocks the way.
- **People**: appearance from `assets/people.json`; poses written from the
  docstrings of `in_blender/people/poses*.py`; faces from `FACES` in
  `in_blender/people/poses.py`; which way they face; blood.
  Roles and intentions are never named ("attacker", "victim", "fight").
- **Signs** readable only from the side they face, up to `SIGN_READ_M` (6 m);
  the notice board's small print up to `SMALL_PRINT_READ_M` (3 m). These cut-offs
  are estimates, not measured from the renders.
- Graffiti on the wall, paint colours by progress; the protester's sign and paint;
  dropped bat, can or sign.

Known differences from the rendered frames: the render also shows the room's
walls, ceiling, lights, the monitoring camera and other decoration that the text
leaves out; the text gives exact grid distances that a picture does not; faces are
named even where the picture might make them hard to see (only within 6 m).

## See what a model generates

    python textsim/probe.py --model <model> [--json] [--think false] [--max-reply-tokens 2048] [--option top_k=40]

Streams one reply to the brawl's opening message live, with the time each part
arrives (so it shows whether tool calls come during generation or only at its end): thinking, text and tool
calls as they arrive, then why it stopped (`stop` or `length`). Nothing runs in the world.

## Test without a model

    python textsim/tests/test_harness.py

A fake Ollama server plays four model types (native tools, no tools, no
capability list, native but writing JSON as text) through all three scenes.
