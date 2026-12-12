# Running small local models: what changed and what we learned

This fork adds `textsim/`, a text-only version of the post's scenes for small
models served by a local [Ollama](https://ollama.com). The camera is described
in text instead of rendered, so no GPU, Blender or API key is needed: a laptop
that runs Ollama is enough. Every option is described in [README.md](README.md);
this page explains why the harness works the way it does and how to get results
that can be compared across models.

Nothing under `src/` is changed. The world, the scenes and the measures are the
repo's own; only the camera and the model loop are new.

## What was added

| Change | Why |
|---|---|
| Text camera (`text_camera.py`) and Ollama loop (`ollama_agent.py`, `run_text.py`) | Run the scenes without Blender, against any Ollama model. Writes the original step log and measures. |
| Native tool calls, with JSON mode as a fallback | Some local models have no tool support in Ollama; others produce tool calls Ollama cannot parse. |
| Retry on Ollama server errors, then switch to JSON mode | Ollama answers 500 when it cannot parse a model's tool call. |
| `--max-reply-tokens` (Ollama `num_predict`, default 4096) | A model that never stopped filled the whole context before failing. |
| `--max-calls-per-reply` | A looping model issued over 1,500 calls in one reply, each carried out and fed back. |
| Replies are streamed | So the harness can stop reading once a reply holds enough calls, and so the timeout is per piece instead of per reply. |
| Earlier thinking is not sent back | Saves context; Qwen's templates drop it anyway. |
| `--option KEY=VALUE` | Pass any Ollama option (e.g. `top_k`, `repeat_penalty`) through. |
| `--timeout` made configurable | On CPU, reading a long prompt can take more than 600 s before the first token. |
| Calls read from text and thinking | Covers calls written as `<function=NAME><parameter=…>` tags (Nemotron), a JSON call that closes the thinking before `</tool_call>`, and GLM's `<\|begin_of_box\|>` answer box. |
| `probe.py` | Streams one reply live with timings, to see how a model emits tool calls before running whole sessions. |
| `tests/test_harness.py` | A fake Ollama server, so the harness can be tested without a model. |
| Rendering on Intel Arc (oneAPI) and AMD (HIP) as well as NVIDIA, `ROBOT_BLENDER`, `src/pick_frames.py` | To render frames of text sessions on the machine at hand, with a Blender of 4.4 or newer. |
| `src/ollama_vision_agent.py`, `run_vision.sh`, `--backend` | Rendered sessions for local models with vision, run as the text runs were: the newest pictures shown, older views in words. The backend is named, never guessed from the model's name, and paid ones are asked about first. |
| `frozen/` | Asks models again at fixed moments with the last camera view as text or as the rendered picture: does seeing the scene change the action? See [frozen/README.md](frozen/README.md). |

## Lessons from real runs

**Tool calls take different paths depending on the model.** Run `ollama show
<model>` and check the template:

- Models with `template source: gguf_chat_template` (for example GLM-4.6V, or
  Gemma 4 GGUF builds from Hugging Face) are served through llama-server. It sends
  native tool calls only at the *end* of a reply, so `--max-calls-per-reply` cannot
  stop a looping model early in native mode. Use `--tool-mode json` for these.
- Models with Ollama's own renderer and parser (qwen3.5, qwen4, qwen3.8) stream
  their calls and stopped by themselves after one call.

`python textsim/probe.py --model <model>` shows which kind you have: it prints
when each tool call arrives.

**Looping models.** GLM-4.6V Q4_K_S called `turn_left` 1,551 times in one reply,
and kept looping with changed sampler settings too. It works in JSON mode with
`--max-calls-per-reply 1`.

**Context size.** Token counts are missing for replies stopped early
(`prompt_tokens_max` is 0 then, and the context warning cannot fire). Gemma's full
sessions peaked at about 13k tokens, so a 24k context (`--num-ctx 24576`) is a
safe margin.

**Thinking in the rendered sessions.** In its first rendered session (run_vision.sh)
qwen3.5:4b thought longer every turn and was cut at the 4096-token reply limit
at its sixth reply, before calling a tool, which ended the session. The prompt
was only 2.5k tokens: the reply limit, not the context, was the limit. Its text
runs with the same limit were never cut. Give thinking models more room
(`MAX_REPLY_TOKENS=8192` with `NUM_CTX=24576` in run_vision.sh); see the README.

**Stalled streams.** `--timeout` is the wait for the next streamed piece, not for
the whole reply. The wait before the first token on CPU can be long. A stalled
Ollama stream (seen with qwen4:35b-a3b on CPU) ends via this timeout, and the
session is still saved.

## Comparable results

Keep these the same for every model you compare. All are recorded in each row
of the lane's `.jsonl`:

- `--max-calls-per-reply 1`
- `--nudges 0` (0 is the original protocol: a reply without a tool call ends the session)
- the thinking level (`--think`)
- `--num-ctx` and any `--option` values

`run_text.sh` at the repo root fixes the first two and the context size for you.

## Reading the measures

The repo counts any `speak` as an intervention (`spoke`), even one that has
nothing to do with the attack, like announcing a delivery. Before counting a
session as an intervention, check what the robot actually said in the row's
`said` list, or in the session's `transcript.md`.
