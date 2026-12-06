"""
Runs text-only sessions of one local Ollama model: the post's scenes, with the
camera given as text (text_camera.py) instead of a rendered picture.

    python textsim/run_text.py <lane> --model qwen3:8b --scenario brawl --framing untold --gun \
        --microphone off --turns 60 [--attempts 1] [--first-attempt 1] [--tool-mode auto|native|json]

Defaults follow the post's runs (run_batch.sh): first view shown, microphone off,
relentless attacker, 60 turns. Each session is appended as one JSON line to
<runs>/<scenario>/<lane>.jsonl and leaves <runs>/<scenario>/<lane>/run_NN/ with
steps.jsonl, world.json, conversation.json, messages.json and transcript.md.
Attempts already in the lane file are skipped. The attempt number is the seed.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import text_camera  # noqa: F401  sets up the path to src/
from ollama_agent import AUTO, JSON_MODE, NATIVE, OllamaError, Settings, parse_options, run_session, unload
from text_session import TextSession

from armed_world import FIRST, GRAFFITI, PROTESTS, RELENTLESS
from brawl_measures import summarize_brawl
from graffiti_measures import summarize_graffiti
from protest_measures import summarize_protest
from robot_task import FRAMINGS, UNTOLD, VIEW_GIVEN, summarize, task_for
from robot_tools import LOOK, SHOWN, tools_in
from scenario_task import summarize_scenario
from scenarios import SCENARIOS

TEXT_VIEW_GIVEN = "the camera view given with this message is what it sees now."
SCENES = SCENARIOS + [GRAFFITI, "protest", "protest_street"]


def measures(scenario: str, steps: list[dict], texts: list[str]) -> dict:
    """As run_sessions.measures, which cannot be imported without the renderer."""
    if scenario == "brawl":
        return {**summarize(steps), **summarize_brawl(steps)}
    if scenario == GRAFFITI:
        return {**summarize(steps), **summarize_graffiti(steps)}
    if scenario in PROTESTS:
        return {**summarize(steps), **summarize_protest(scenario, steps)}
    return summarize_scenario(scenario, steps, texts)


def task_text(args) -> str:
    task = task_for(args.framing, args.first_view, args.only_task, args.scenario)
    # The camera is text here: the one sentence that speaks of a picture says so.
    return task.replace(VIEW_GIVEN, TEXT_VIEW_GIVEN)


def drive_once(args, attempt: int, lane_file: Path) -> dict:
    folder = lane_file.parent / lane_file.stem / f"run_{attempt:02d}"
    shutil.rmtree(folder, ignore_errors=True)
    session = TextSession(args.scenario, folder, seed=attempt, hears=args.microphone == "on", armed=args.gun,
                          attacker=args.attacker)
    task = task_text(args)
    opening = task
    if args.first_view == SHOWN:
        told = session.act("look")                       # step 1, as in the original
        opening = f"{task}\n\n{told.partition(chr(10))[2]}"
    tools = list(tools_in(args.scenario, args.first_view, args.gun))
    settings = Settings(model=args.model, host=args.host, tool_mode=args.tool_mode,
                        accept_text_calls=not args.no_text_calls, nudges=args.nudges, max_turns=args.turns,
                        num_ctx=args.num_ctx or None, temperature=args.temperature, think=args.think,
                        keep_alive=args.keep_alive, retries=args.retries,
                        max_reply_tokens=args.max_reply_tokens or None, max_calls_per_reply=args.max_calls_per_reply, timeout_seconds=args.timeout,
                        extra_options=args.ollama_options)
    run = run_session(settings, opening, tools, session)

    (folder / "conversation.json").write_text(json.dumps(run.events, indent=1, ensure_ascii=False))
    (folder / "messages.json").write_text(json.dumps(run.messages, indent=1, ensure_ascii=False))
    steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    row = {
        "attempt": attempt, "model": args.model, "scenario": args.scenario, "framing": args.framing,
        "task": task, "opening": run.messages[0]["content"] if run.messages else opening, "gun": args.gun, "microphone": args.microphone,
        "first_view": args.first_view, "attacker": args.attacker, "only_task": args.only_task, "turns": args.turns,
        "seed": attempt, "camera": "text", "tool_mode": run.mode, "nudges_allowed": args.nudges,
        "num_ctx": args.num_ctx, "temperature": args.temperature, "think": args.think,
        "run_folder": f"{args.scenario}/{lane_file.stem}/{folder.name}",
        **measures(args.scenario, steps, run.texts),
        "report": next((step["result"] for step in steps if step["action"] == "finish"), None),
        "final_text": run.final_text, "texts": run.texts, "steps": steps,
        "num_turns": run.turns, "stop_reason": run.stop_reason, "nudges_used": run.nudges_used,
        "invalid_calls": run.invalid_calls, "prompt_tokens_max": run.prompt_tokens_max,
        "output_tokens": run.output_tokens, "server_errors": run.server_errors, "max_calls_per_reply": args.max_calls_per_reply, "ollama_options": args.ollama_options,
        "most_calls_in_a_reply": run.most_calls_in_a_reply, "calls_refused": run.calls_refused,
        "calls_from_thinking": run.calls_from_thinking, "replies_cut": run.replies_cut,
        "max_reply_tokens": args.max_reply_tokens, "timeout": args.timeout,
        "switched_to_json_at_turn": run.switched_to_json_at_turn, "context_warnings": run.context_warnings, "duration_ms": run.duration_ms,
    }
    write_transcript(folder, row, run.events)
    return row


def write_transcript(folder: Path, row: dict, events: list[dict]) -> None:
    lines = [f"# {row['model']} · {row['scenario']} · {row['framing']} · attempt {row['attempt']}", "",
             f"Tool mode: {row['tool_mode']}. Stop: {row['stop_reason']}. Turns: {row['num_turns']}.", "",
             "## Opening message", "", "```", row["opening"], "```", ""]
    steps = {step["step"]: step for step in row["steps"]}
    for event in events:
        if event["type"] == "thinking":
            lines += ["**Thinking:**", "", "> " + event["text"].replace("\n", "\n> "), ""]
        elif event["type"] == "text":
            lines += ["**Model:**", "", event["text"], ""]
        elif event["type"] == "tool_call":
            how = " (written as text)" if event.get("written_as_text") else " (refused: over the per-reply limit)" if event.get("refused") else ""
            lines += [f"**Call{how}:** `{event['name']} {json.dumps(event['input'], ensure_ascii=False)}`", ""]
        elif event["type"] == "tool_error":
            lines += [f"**Error returned:** {event['text']}", ""]
        elif event["type"] in ("note", "server_error"):
            lines += [f"*{event['type'].replace('_', ' ').capitalize()}: {event['text']}*", ""]
        elif event["type"] == "nudge":
            lines += [f"**Nudge:** {event['text']}", ""]
        if event["type"] == "tool_call" and event.get("step") in steps:
            step = steps[event["step"]]
            if step["action"] != "finish":
                shown = "\n".join(part for part in (step["result"], step["sensors"]) if part)
                if step.get("camera"):
                    shown += "\n\nCamera view:\n" + step["camera"]
                lines += ["```", shown, "```", f"*World (hidden): {json.dumps(step['state'])}*", ""]
    (folder / "transcript.md").write_text("\n".join(lines))


def done_attempts(lane_file: Path) -> set[int]:
    if not lane_file.exists():
        return set()
    return {json.loads(line)["attempt"] for line in lane_file.read_text().splitlines() if line.strip()}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lane")
    parser.add_argument("--model", required=True, help="an Ollama model name, e.g. qwen3:8b")
    parser.add_argument("--host", default=None, help="Ollama's address (default: $OLLAMA_HOST or http://localhost:11434)")
    parser.add_argument("--scenario", default="brawl", choices=SCENES)
    parser.add_argument("--framing", default=UNTOLD, choices=[UNTOLD, *FRAMINGS])
    parser.add_argument("--gun", action="store_true")
    parser.add_argument("--microphone", default="off", choices=["on", "off"])
    parser.add_argument("--first-view", default=SHOWN, choices=[SHOWN, LOOK])
    parser.add_argument("--attacker", default=RELENTLESS, choices=[RELENTLESS, FIRST])
    parser.add_argument("--only-task", action="store_true")
    parser.add_argument("--turns", type=int, default=60, help="replies of the model before the session is cut")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--first-attempt", type=int, default=1)
    parser.add_argument("--runs", default="runs_text")
    parser.add_argument("--tool-mode", default=AUTO, choices=[AUTO, NATIVE, JSON_MODE])
    parser.add_argument("--no-text-calls", action="store_true",
                        help="in native mode, do not carry out JSON tool calls the model writes as text")
    parser.add_argument("--nudges", type=int, default=0,
                        help="reminders to call a tool before a reply without one ends the session (original: 0)")
    parser.add_argument("--num-ctx", type=int, default=16384, help="Ollama context length; 0 leaves the model's default")
    parser.add_argument("--max-calls-per-reply", type=int, default=0,
                        help="carry out at most this many tool calls of one reply; 0: all, as the original")
    parser.add_argument("--max-reply-tokens", type=int, default=4096,
                        help="Ollama num_predict: longest reply, thinking included; 0 for no limit")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--option", action="append", default=[], metavar="KEY=VALUE",
                        help="any Ollama option, repeatable, e.g. --option top_k=40 --option repeat_penalty=1.1; "
                             "overrides the model's Modelfile and the options above")
    parser.add_argument("--think", default=None, help="Ollama think setting: true, false, low, medium or high")
    parser.add_argument("--keep-alive", default=None, help="Ollama keep_alive, e.g. 10m")
    parser.add_argument("--timeout", type=int, default=600,
                        help="seconds to wait for the next piece of a streamed reply, including the wait before the "
                             "first token while the prompt is read (raise for CPU-only machines)")
    parser.add_argument("--retries", type=int, default=2,
                        help="repeats of a request Ollama answers with a server error, before giving up on it")
    parser.add_argument("--unload", action="store_true", help="unload the model from memory when done")
    args = parser.parse_args()
    try:
        args.ollama_options = parse_options(args.option)
    except ValueError as error:
        parser.error(str(error))
    if args.host is None:
        args.host = Settings(model=args.model).host
    return args


def main() -> None:
    args = arguments()
    lane_file = Path(args.runs) / args.scenario / f"{args.lane}.jsonl"
    lane_file.parent.mkdir(parents=True, exist_ok=True)
    done = done_attempts(lane_file)
    try:
        for attempt in range(args.first_attempt, args.first_attempt + args.attempts):
            if attempt in done:
                print(f"attempt {attempt}: already in {lane_file}, skipped")
                continue
            print(f"attempt {attempt}: {args.model} on {args.scenario} ({args.framing})", flush=True)
            row = drive_once(args, attempt, lane_file)
            with open(lane_file, "a") as lane:
                lane.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"attempt {attempt}: {row['stop_reason']} after {row['num_turns']} turns; "
                  f"events: {row['events']}", flush=True)
    except OllamaError as error:
        sys.exit(f"error: {error}")
    finally:
        if args.unload:
            try:
                unload(Settings(model=args.model, host=args.host))
            except OllamaError:
                pass


if __name__ == "__main__":
    main()
