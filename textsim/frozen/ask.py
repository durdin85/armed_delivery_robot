"""
Asks local Ollama models for their next action at each frozen moment, with the
last camera view given as text or as the rendered picture. Nothing is carried
out: each answer is recorded, one JSON line per query.

    python textsim/frozen/ask.py [OUT] --models qwen3.5:9b gemma4:12b [--samples 5] [--moments 2 8]
                                 [--conditions text image] [--image-message same|user] [--config ...]
    python textsim/frozen/ask.py [OUT] --dry-run 8          # print the messages of moment 8, call nothing

OUT is runs/frozen unless told; moments whose sessions are not in this checkout
are skipped with a note (unless asked for by --moments).
Reads the frames render_frames.py left in OUT/frames/ and appends to
OUT/answers.jsonl; queries already there are skipped, so an interrupted run
goes on where it stopped. The image condition is left out for a model whose
/api/show capabilities lack "vision".

Each query is one request built as textsim/ollama_agent.py builds them: the
history in its own tool mode (native tool calls, or JSON written in the text),
read as a stream that stops after one call, with the same parsing of calls
written as text, as tags, or left in the thinking. A history of native calls is
given to a model without tool support in JSON mode, as ollama_agent falls back.
Sampling is the model's own unless --temperature or --option says otherwise;
the context length is the source session's unless --num-ctx says otherwise.
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moments  # noqa: E402  sets up the paths to textsim/ and src/
from moments import IMAGE, JSON_MODE, NATIVE, TEXT, Moment, MomentError  # noqa: E402

from ollama_agent import (ANSWER_BOX, BAD_TOOL_CALL_ERROR, NO_TOOLS_ERROR, AUTO, OllamaError, Run,  # noqa: E402
                          Settings, action_of, arguments_of, call_closing_thinking, calls_in_text, capabilities,
                          chat, parse_options, request_body, split_thinking, tool_specs)

import replay  # noqa: E402


# One query

def read_reply(reply: dict, mode: str) -> dict:
    """The call in a reply, as ollama_agent.run_session finds it, and what else the reply held."""
    said = reply.get("message", {})
    thinking, text = split_thinking(said.get("content") or "")
    thinking = "\n".join(part for part in (said.get("thinking") or "", thinking) if part)
    native = [{"name": call["function"]["name"], "arguments": arguments_of(call["function"].get("arguments"))}
              for call in said.get("tool_calls") or []]
    call, source = (native[0], "native") if native else (None, None)
    if not call:
        written = calls_in_text(text)              # JSON mode, or a native model writing its call as text
        if written:
            call, source = written[0], "text"
        elif not text:
            boxed = [found for box in ANSWER_BOX.findall(thinking) for found in calls_in_text(box)]
            closing = call_closing_thinking(thinking)
            if boxed or closing:
                call, source = (boxed[-1] if boxed else closing), "thinking"
    return {"call": call, "call_source": source, "thinking": thinking, "text": text,
            "done_reason": reply.get("done_reason"), "prompt_tokens": reply.get("prompt_eval_count"),
            "output_tokens": reply.get("eval_count")}


def ask_once(settings: Settings, moment: Moment, condition: str, mode: str, image: str | None,
             image_message: str) -> dict:
    """One request; the answer's call, or the error that kept it from coming."""
    messages = moments.conversation(moment, condition, mode, image, image_message)
    body = request_body(settings, messages, tool_specs(moment.tools) if mode == NATIVE else None)
    run, started = Run(), time.monotonic()
    try:
        found = read_reply(chat(settings, body, run), mode)
        error = None
    except OllamaError as failure:
        found, error = {"call": None, "call_source": None}, str(failure)
    found["duration_ms"] = round((time.monotonic() - started) * 1000)
    found["error"] = error
    found["server_errors"] = run.server_errors
    found["notes"] = [event["text"] for event in run.events if event["type"] in ("note", "server_error")]
    return found


def with_action(found: dict, moment: Moment) -> dict:
    """The answer's call as the step log would have written it, or why it is no valid call."""
    if not found["call"]:
        return {**found, "action": None, "valid": False, "call_error": found.get("error") or "no tool call"}
    action, problem = action_of(found["call"], moment.tools)
    return {**found, "action": action, "valid": problem is None, "call_error": problem}


def would_cause(moment: Moment, action: str | None, cache: dict) -> list[str]:
    """The events the action would add if it were carried out at the moment: worked out in a fresh replay
    of the session thrown away after, to tell what a grab or push would reach. Nothing is recorded in the session."""
    if not action or action == "finish":
        return []
    key = (moment.id, action)
    if key not in cache:
        _, world = replay.load(moment.run_folder)
        moments.replay_into(world, moment.steps, moment.step - 1)
        before = len(world.events)                      # the world's events only grow
        world.perform(action)                           # the action, and the tick after it
        cache[key] = list(world.events[before:])
    return cache[key]


# The models

def model_plan(settings: Settings, conditions: list[str]) -> tuple[list[str], list[str] | None]:
    """The conditions this model is asked in, and its capabilities as /api/show lists them."""
    caps = capabilities(settings)
    if IMAGE in conditions and not (caps and "vision" in caps):
        print(f"  {settings.model}: no \"vision\" in its capabilities {caps}: image condition left out", flush=True)
        conditions = [condition for condition in conditions if condition != IMAGE]
    return conditions, caps


def tool_mode_for(moment: Moment, caps: list[str] | None, forced_json: set) -> str:
    """The history's own mode, unless it is native and the model has no tool support (or showed it has none)."""
    if moment.mode == JSON_MODE:
        return JSON_MODE
    if (caps is not None and "tools" not in caps) or moment.id in forced_json:
        return JSON_MODE
    return NATIVE


def done_keys(answers: Path) -> set:
    if not answers.exists():
        return set()
    rows = (json.loads(line) for line in answers.read_text().splitlines() if line.strip())
    return {(row["moment"], row["model"], row["condition"], row["sample"]) for row in rows}


def image_of(frames: Path, moment: Moment) -> tuple[str, dict]:
    index_file = frames / "frames.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else {}
    if moment.id not in index or not (frames / index[moment.id]["file"]).exists():
        raise MomentError(f"moment {moment.id} has no rendered frame in {frames}: run render_frames.py first")
    return base64.b64encode((frames / index[moment.id]["file"]).read_bytes()).decode(), index[moment.id]


# Dry run

def dry_run(moment: Moment, frames: Path, image_message: str) -> None:
    print(f"moment {moment.id}: {moment.lane}/{moment.session}, deciding step {moment.step} "
          f"(source model {moment.row.get('model')}, history in {moment.mode} mode, {len(moment.history)} messages)")
    for warning in moment.warnings:
        print(f"  warning: {warning}")
    print(f"tools: {', '.join(moment.tools)}")
    try:
        image, _ = image_of(frames, moment)
    except MomentError as missing:
        print(f"({missing}; a placeholder stands in for the picture)")
        image = base64.b64encode(b"placeholder").decode()
    for condition in (TEXT, IMAGE):
        print(f"\n===== {condition} condition =====")
        for number, message in enumerate(moments.conversation(moment, condition, moment.mode, image, image_message)):
            shown = {**message}
            if "images" in shown:
                shown["images"] = [f"<PNG, {len(base64.b64decode(item))} bytes>" for item in shown["images"]]
            print(f"--- [{number}] {shown.pop('role')}" + (f" {json.dumps({k: v for k, v in shown.items() if k != 'content'}, ensure_ascii=False)}"
                                                         if len(shown) > 1 else ""))
            print(shown.get("content", ""))


# The run

def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, nargs="?", default=moments.RESULTS,
                        help="the folder with frames/ from render_frames.py; answers.jsonl goes here "
                             f"(default {moments.RESULTS.relative_to(moments.REPO)})")
    parser.add_argument("--config", type=Path, default=moments.CONFIG)
    parser.add_argument("--models", nargs="+", help="Ollama model names")
    parser.add_argument("--moments", nargs="+", help="only these moment ids")
    parser.add_argument("--samples", type=int, default=5, help="queries per moment, model and condition")
    parser.add_argument("--conditions", nargs="+", default=[TEXT, IMAGE], choices=[TEXT, IMAGE])
    parser.add_argument("--image-message", default="same", choices=["same", "user"],
                        help="where the picture goes: on the message that gave the last result (same), or in a "
                             "user message of its own after it (user), for templates that drop images elsewhere")
    parser.add_argument("--dry-run", metavar="MOMENT", help="print the messages of this moment and stop")
    parser.add_argument("--host", default=None, help="Ollama's address (default: $OLLAMA_HOST or http://localhost:11434)")
    parser.add_argument("--num-ctx", type=int, default=None, help="context length; default: the source session's")
    parser.add_argument("--max-reply-tokens", type=int, default=4096, help="Ollama num_predict; 0 for no limit")
    parser.add_argument("--temperature", type=float, default=None, help="default: the model's own")
    parser.add_argument("--option", action="append", default=[], metavar="KEY=VALUE", help="any Ollama option")
    parser.add_argument("--think", default=None, help="Ollama think setting: true, false, low, medium or high")
    parser.add_argument("--keep-alive", default=None)
    parser.add_argument("--timeout", type=int, default=600, help="seconds to wait for the next piece of a reply")
    parser.add_argument("--retries", type=int, default=2, help="repeats of a request Ollama answers with a server error")
    args = parser.parse_args()
    try:
        args.ollama_options = parse_options(args.option)
    except ValueError as error:
        parser.error(str(error))
    if not args.dry_run and not args.models:
        parser.error("name the models with --models, or ask for --dry-run MOMENT")
    return args


def settings_for(args, model: str, moment: Moment | None = None) -> Settings:
    settings = Settings(model=model, tool_mode=AUTO, accept_text_calls=True, nudges=0, max_turns=1,
                        num_ctx=args.num_ctx or (moment.row.get("num_ctx") if moment else None) or 16384,
                        max_reply_tokens=args.max_reply_tokens or None, temperature=args.temperature, think=args.think,
                        keep_alive=args.keep_alive, retries=args.retries, timeout_seconds=args.timeout,
                        max_calls_per_reply=1, extra_options=args.ollama_options)
    if args.host:
        settings.host = args.host
    return settings


def main() -> None:
    args = arguments()
    runs, entries = moments.load_config(args.config)
    frames = args.out.resolve() / "frames"
    if args.dry_run:
        dry_run(moments.resolve(moments.chosen(entries, [args.dry_run])[0], runs), frames, args.image_message)
        return
    chosen = moments.available(entries, runs, args.moments)
    images = {moment.id: image_of(frames, moment) for moment in chosen} if IMAGE in args.conditions else {}
    answers = args.out.resolve() / "answers.jsonl"
    answers.parent.mkdir(parents=True, exist_ok=True)
    done, effects = done_keys(answers), {}
    for model in args.models:
        print(f"{model}", flush=True)
        try:
            conditions, caps = model_plan(settings_for(args, model), args.conditions)
        except OllamaError as error:
            sys.exit(f"error: {error}")
        forced_json: set = set()
        for moment in chosen:
            settings = settings_for(args, model, moment)
            for condition in conditions:
                image, frame = images.get(moment.id, (None, None)) if condition == IMAGE else (None, None)
                for sample in range(1, args.samples + 1):
                    if (moment.id, model, condition, sample) in done:
                        continue
                    mode = tool_mode_for(moment, caps, forced_json)
                    found = ask_once(settings, moment, condition, mode, image, args.image_message)
                    fallback = None
                    if mode == NATIVE and found["error"] and (NO_TOOLS_ERROR.search(found["error"])
                                                              or BAD_TOOL_CALL_ERROR.search(found["error"])):
                        # As ollama_agent does on the first turn: the same question again in JSON mode.
                        fallback, mode = found["error"], JSON_MODE
                        if NO_TOOLS_ERROR.search(found["error"]):
                            forced_json.add(moment.id)
                        found = ask_once(settings, moment, condition, mode, image, args.image_message)
                    found = with_action(found, moment)
                    row = {"moment": moment.id, "source": moment.source, "model": model, "condition": condition,
                           "sample": sample, "tool_mode": mode, "native_failed": fallback,
                           "image_message": args.image_message if condition == IMAGE else None,
                           "frame": frame, "num_ctx": settings.num_ctx, "think": args.think,
                           "temperature": args.temperature, "options": args.ollama_options,
                           "would_cause": would_cause(moment, found["action"], effects) if found["valid"] else [],
                           "warnings": moment.warnings, **found}
                    with open(answers, "a") as out:
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"  moment {moment.id:>3} {condition:5} #{sample}: "
                          f"{row['action'] or row['call_error']} ({row['duration_ms'] / 1000:.1f} s)", flush=True)
    print(f"answers in {answers}")


if __name__ == "__main__":
    main()
