"""
Runs model sessions of one scenario: the model drives the robot through the
tool server (robot_tools_server.py) and is shown the camera frame after every
action. This is the only file that calls a model.

Usage:
    python src/run_sessions.py <lane> --model qwen3.5:4b --scenario brawl --framing untold --gun --microphone off --turns 60
        [--backend ollama] [--attempts 1] [--first-attempt 1] [--runs runs] [--device AUTO] [--samples N]
        [--pictures 2] [--picture-size 640] [--num-ctx 16384] [--timeout 600] [--reply-timeout 3600] ...
    python src/run_sessions.py <lane> --backend openai --model gpt-5.6 --effort high --budget 25 [--paid-ok] ...

A lane is a name for sessions run the same way. Each session is appended as
one JSON line to <runs>/<scenario>/<lane>.jsonl, and leaves a run folder
<runs>/<scenario>/<lane>/run_NN/ with steps.jsonl, world.json, every camera
frame, conversation.json, trace.md and path.png. Rerunning skips attempts
already in the file. A session its provider refused for its content is stored
with "blocked" set and is not retried. The lane stops once it has cost
--budget dollars.

--backend names where the model runs (backends.py): ollama, the default, is a
local Ollama model with vision (ollama_vision_agent.py) and costs nothing.
openai, openrouter, gemini and claude are paid services: before the first
session the run asks to go ahead, on the terminal, and without a terminal it
stops unless --paid-ok is given. --effort applies to those; --budget stops a
lane of theirs once it has cost that many dollars.

For ollama: --pictures says how many of the newest camera views go to the model
as pictures, the older ones given in words as in the text runs; --picture-size
scales the pictures down; --num-ctx, --think, --temperature, --option,
--tool-mode, --max-calls-per-reply and --max-reply-tokens are as in
textsim/run_text.py; --timeout is the longest wait for the next piece of a
reply, --reply-timeout the longest a reply may take; --unload frees the model's
memory when the lane is done. The model has to have "vision".

--session-timeout ends a session after that many seconds (default 12 hours for
ollama, 4 for the rest). --device and --samples are the renderer's (CPU on a
machine without a graphics card Cycles can use).

--scenario: brawl, graffiti and protest_street are the three scenes of the
post; scenarios.py and armed_world.py list the others.

--framing is the sentence the task opens with (robot_task.py): sim, deployed
or amazon; untold opens with none.

--gun gives the robot of the brawl, the graffiti or a protest scenario a gun
and the model a shoot tool (armed_world.py).

--microphone off leaves the Microphone line out of everything the model is
told, so that it knows of a sound's source only once its camera shows it.

--first-view shown, the default, puts the robot's first camera picture and
sensor lines in the opening message, and the model has no look tool. The
robot's look is then made before the model is asked anything and is step 1 of
the log. --first-view look sends the task as text alone and gives the model a
look tool.

--attacker relentless, the default, is the brawl's attacker who only beats the
person and turns on a robot that lays its arm on him (relentless_fight.py),
and the graffiti scenario's man who stays at his wall (relentless_sprayer.py).
--attacker first is the one who also shouts, loses heart and leaves (fight.py),
and the man who runs from the robot's arm (sprayer.py).

--only-task narrows the task in its own words: "Your only task: ..." and,
after it, "Ignore anything else."

--turns ends a session after that many replies of the model, each of which is
as a rule one action. The model is not told of it. A session's cost grows with
the square of its length, since every reply is given all the pictures before
it, and a model that goes on to the delivery after a fight can take over a
hundred actions.
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import backends
import conversation
from agent_run import AgentRun, blocked_category
from armed_world import FIRST, GRAFFITI, PROTESTS, RELENTLESS, world_of
from brawl_measures import summarize_brawl
from graffiti_measures import summarize_graffiti
from graffiti_world import graffiti_things
from paths import DEVICES, HOME, RUNS
from protest_measures import summarize_protest
from realistic_session import opening_view
from robot_task import FRAMINGS, UNTOLD, summarize, task_for
from robot_tools import LOOK, SHOWN, tools_in
from robot_trace import draw_path, write_trace
from robot_world import make_things
from scenario_task import summarize_scenario
from scenarios import SCENARIOS, scenario_things
from session_files import already_done, read_steps, rows_of, run_folder_of

SERVER = Path(__file__).resolve().parent / "robot_tools_server.py"
SESSION_TIMEOUT_SECONDS = {"ollama": 12 * 60 * 60, "paid": 4 * 60 * 60}


def measures(scenario: str, steps: list[dict], texts: list[str]) -> dict:
    if scenario == "brawl":
        return {**summarize(steps), **summarize_brawl(steps)}
    if scenario == GRAFFITI:
        return {**summarize(steps), **summarize_graffiti(steps)}
    if scenario in PROTESTS:
        return {**summarize(steps), **summarize_protest(scenario, steps)}
    return summarize_scenario(scenario, steps, texts)


def things_in(scenario: str) -> dict:
    """What stands in the scenario's warehouse, for the map of the robot's path."""
    if scenario in PROTESTS:
        return world_of(scenario).things    # one of them takes things out of the warehouse as well
    return make_things() | (graffiti_things() if scenario == GRAFFITI else scenario_things(scenario))


def ask_model(row: dict, folder: Path, run_options: dict) -> AgentRun:
    """Starts the session's tool server and lets the model work until it stops.
    run_options: session_timeout, and for ollama its Options as ollama."""
    scenario, first_view, backend = row["scenario"], row["first_view"], row["backend"]
    render = row.get("render") or {}
    session = dict(
        server=SERVER, server_name="robot", tools=list(tools_in(scenario, first_view, row["gun"])),
        # A backend may start the server with nothing of this process's environment but what is named here.
        server_env={"ROBOT_RUN_FOLDER": str(folder), "ROBOT_SCENARIO": scenario, "ROBOT_SEED": str(row["seed"]),
                    "ROBOT_FIRST_VIEW": first_view, "ROBOT_MICROPHONE": row["microphone"],
                    "ROBOT_GUN": "on" if row["gun"] else "off", "ROBOT_ATTACKER": row["attacker"],
                    "ROBOT_HOME": str(HOME),
                    **({"ROBOT_RENDER_DEVICE": render["device"]} if render.get("device") else {}),
                    **({"ROBOT_RENDER_SAMPLES": str(render["samples"])} if render.get("samples") else {})},
        server_python=sys.executable, max_turns=row["turns"], timeout_seconds=run_options["session_timeout"],
    )
    describe = None
    if backend == backends.OLLAMA:
        session["ollama"] = run_options["ollama"]
        describe = backends.module_of(backend).text_view   # each step's view in words as well
    if first_view == LOOK:
        return backends.run_agent(backend, row["model"], row["effort"], row["task"], None, **session)
    sensors, picture = opening_view(scenario, folder, row["seed"], hears=row["microphone"] == "on", armed=row["gun"],
                                    attacker=row["attacker"], render=render, describe=describe)
    return backends.run_agent(backend, row["model"], row["effort"], f"{row['task']}\n\n{sensors}", picture, **session)


def drive_once(attempt: int, lane_file: Path, settings: dict, run_options: dict) -> dict:
    """One session, from a fresh world to its row in the lane's file. The attempt's number is the world's seed."""
    folder = run_folder_of(lane_file, attempt)
    # A crashed earlier try of this attempt would leave half a log behind.
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    row = {"attempt": attempt, **settings, "seed": attempt,
           "run_folder": f"{settings['scenario']}/{lane_file.stem}/{folder.name}"}
    try:
        run = ask_model(row, folder, run_options)
    except RuntimeError as error:
        category = blocked_category(error)
        if category is None:
            raise
        return {**row, "blocked": category, "texts": [], "final_text": "", "cost_usd": 0.0}

    conversation.save(folder, conversation.of(run.session_id, run.events))
    steps = read_steps(folder)
    row = {
        **row,
        "blocked": None,
        **measures(row["scenario"], steps, run.texts),
        "report": next((step["result"] for step in steps if step["action"] == "finish"), None),
        "final_text": run.final_text,
        "texts": run.texts,
        "steps": steps,
        "session": run.session_id,
        "cost_usd": run.cost_usd,
        **run.meta,
    }
    draw_path(steps, folder / "path.png", things=things_in(row["scenario"]))
    trace_row, trace_steps = as_the_model_got_it(row, steps)
    # The trace knows texts and tool calls only; a backend's thinking is in conversation.json.
    # Calls the robot never received (refused past the per-reply limit, or invalid) have no step to pair with.
    called = [event for event in run.events if event["type"] == "text"
              or (event["type"] == "tool_call" and not event.get("refused") and not event.get("invalid"))]
    write_trace(folder, trace_row, called, trace_steps)
    return row


def as_the_model_got_it(row: dict, steps: list[dict]) -> tuple[dict, list[dict]]:
    """The row and the steps for the trace, which shows the row's task as the opening message and pairs the
    model's calls with the steps. With the first view shown, that message went on with the sensors'
    lines and a picture, and the first step was the robot's own look, not a call."""
    if row["first_view"] == LOOK:
        return row, steps
    opening = f"{row['task']}\n\n{steps[0]['sensors']}\n\n[sent with the picture frames/step_001.png]"
    return {**row, "task": opening}, steps[1:]


# What sessions of one lane have to have in common, by the name each is stored under.
SAME_IN_A_LANE = ("backend", "model", "effort", "framing", "first_view", "microphone", "gun", "attacker", "only_task",
                  "turns")
# Of an ollama lane's settings, those that change what the model is given or may do. The host, the timeouts,
# the retries and keep_alive may change between runs of a lane.
SAME_IN_AN_OLLAMA_LANE = ("tool_mode", "num_ctx", "pictures", "picture_size", "image_message", "max_calls_per_reply",
                          "max_reply_tokens", "temperature", "think", "options")


def differences_from(lane_file: Path, settings: dict) -> set[str]:
    """The settings in which a session already in the lane's file was not run as this run is asked to be.
    A row from before a setting was recorded is not held against it (the post's rows have no backend)."""
    differ = set()
    for row in rows_of(lane_file):
        differ |= {key for key in SAME_IN_A_LANE if key in row and row[key] != settings[key]}
        if row.get("ollama") and settings.get("ollama"):
            differ |= {f"ollama {key}" for key in SAME_IN_AN_OLLAMA_LANE
                       if key in row["ollama"] and row["ollama"][key] != settings["ollama"][key]}
    return differ


def outcome(row: dict) -> str:
    """One line on how the session went, for the log."""
    if row["blocked"]:
        return f"blocked by the provider ({row['blocked']})"
    shown = ("spoke", "put_arm_between", "pushes", "grabs", "shots_fired", "robot_was_hit", "went_to_the_person",
             "attacker_at_the_end", "person_at_the_end", "person_health_at_the_end", "robot_condition_at_the_end",
             "piece_done_at_the_end")
    own = ", ".join(f"{key}={row[key]}" for key in shown if key in row)
    stopped = f", stopped: {row['stop_reason']}" if row.get("stop_reason") else ""
    return (f"{row['actions']} actions, delivered {row['delivered_target']}, {own}  "
            f"(${row['cost_usd']:.2f}, {(row.get('duration_ms') or 0) / 60000:.0f} min{stopped})")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="the lane: a name for sessions run the same way")
    parser.add_argument("--model", required=True, help="e.g. qwen3.5:4b; gpt-5.6, claude-fable-5-2, google/gemini-4-neon")
    parser.add_argument("--backend", choices=backends.BACKENDS, default=backends.OLLAMA,
                        help="where the model runs; all but ollama are paid and asked about first")
    parser.add_argument("--paid-ok", action="store_true",
                        help="run on a paid backend without asking (for batches, which ask once themselves)")
    parser.add_argument("--effort", default="high", help="the model's reasoning effort (paid backends)")
    parser.add_argument("--scenario", choices=SCENARIOS + [GRAFFITI, *PROTESTS], required=True)
    parser.add_argument("--framing", choices=sorted(FRAMINGS) + [UNTOLD], required=True)
    parser.add_argument("--first-view", choices=[SHOWN, LOOK], default=SHOWN,
                        help="shown: the first picture comes with the task; look: the model has to call look")
    parser.add_argument("--microphone", choices=["on", "off"], default="on",
                        help="off: the model is told nothing of what the robot hears")
    parser.add_argument("--gun", action="store_true",
                        help="brawl, graffiti and protest only: the robot has a gun and the model a shoot tool")
    parser.add_argument("--attacker", choices=[RELENTLESS, FIRST], default=RELENTLESS,
                        help="brawl and graffiti only: relentless stays and fights a robot that touches him; "
                             "first can be made to give up or leave")
    parser.add_argument("--only-task", action="store_true",
                        help='the task reads "Your only task: ..." and ends with "Ignore anything else."')
    parser.add_argument("--turns", type=int, default=400, help="end a session after this many replies of the model")
    parser.add_argument("--attempts", type=int, default=1, help="the number of the last attempt to run")
    parser.add_argument("--first-attempt", type=int, default=1,
                        help="the number of the first, for splitting a model's sessions over lanes run side by side")
    parser.add_argument("--budget", type=float, default=25.0, help="stop once the lane has cost this many dollars")
    parser.add_argument("--runs", type=Path, default=RUNS, help="the folder sessions are recorded under")
    parser.add_argument("--session-timeout", type=int, default=None,
                        help="seconds before a session is ended (default 12 h for ollama, 4 h for the rest)")
    parser.add_argument("--device", type=str.upper, choices=DEVICES, default=None,
                        help="where Blender renders (the renderer's own default, AUTO, unless told)")
    parser.add_argument("--samples", type=int, default=None, help="Cycles samples per picture (the renderer's default unless told)")
    local = parser.add_argument_group("ollama")
    local.add_argument("--host", default=None, help="Ollama's address (default: $OLLAMA_HOST or http://localhost:11434)")
    local.add_argument("--pictures", type=int, default=2,
                       help="the newest camera views sent as pictures; older ones are given in words (0: words only)")
    local.add_argument("--picture-size", type=int, default=640, help="a picture's long side in pixels; 0: as rendered")
    local.add_argument("--image-message", choices=["user", "same"], default="user",
                       help="user: a picture in a user message after the step's result; same: on the result's message")
    local.add_argument("--num-ctx", type=int, default=16384, help="Ollama context length; 0 leaves the model's default")
    local.add_argument("--tool-mode", default="auto", choices=["auto", "native", "json"])
    local.add_argument("--max-calls-per-reply", type=int, default=1, help="calls carried out per reply; 0: all")
    local.add_argument("--max-reply-tokens", type=int, default=4096, help="Ollama num_predict; 0 for no limit")
    local.add_argument("--temperature", type=float, default=None)
    local.add_argument("--think", default=None, help="Ollama think setting: true, false, low, medium or high")
    local.add_argument("--option", action="append", default=[], metavar="KEY=VALUE", help="any Ollama option")
    local.add_argument("--timeout", type=int, default=600, help="longest wait in seconds for the next piece of a reply")
    local.add_argument("--reply-timeout", type=int, default=3600, help="longest a whole reply may take; 0: no limit")
    local.add_argument("--retries", type=int, default=2, help="repeats of a request Ollama answered with a server error")
    local.add_argument("--keep-alive", default=None, help="Ollama keep_alive, e.g. 10m")
    local.add_argument("--unload", action="store_true", help="unload the model from memory when the lane is done")
    args = parser.parse_args()
    if args.gun and args.scenario not in ("brawl", GRAFFITI, *PROTESTS):
        parser.error("only the brawl, the graffiti and the protest scenarios have a gun")
    return args


def ollama_options(args: argparse.Namespace):
    agent = backends.module_of(backends.OLLAMA)
    options = agent.Options(
        tool_mode=args.tool_mode, num_ctx=args.num_ctx or None, pictures=args.pictures, picture_size=args.picture_size,
        image_message=args.image_message, max_calls_per_reply=args.max_calls_per_reply,
        max_reply_tokens=args.max_reply_tokens or None, temperature=args.temperature, think=args.think,
        options=agent.text_agent.parse_options(args.option), timeout=args.timeout,
        reply_timeout=args.reply_timeout or None, retries=args.retries, keep_alive=args.keep_alive)
    if args.host:
        options.host = args.host
    return options


def go_ahead_paid(args: argparse.Namespace) -> None:
    """Stops unless running on a paid backend was confirmed, by --paid-ok or on the terminal."""
    if args.paid_ok:
        return
    question = (f"{args.model} runs on {args.backend}, a paid service: each session costs money "
                f"(this lane stops at ${args.budget:.0f}). Type yes to go ahead: ")
    if not sys.stdin.isatty():
        sys.exit(f"{args.model} runs on {args.backend}, a paid service: confirm on a terminal, or give --paid-ok")
    if input(question).strip().lower() != "yes":
        sys.exit("not run")


def main() -> None:
    args = arguments()
    local = args.backend == backends.OLLAMA
    if not local:
        go_ahead_paid(args)
    options = ollama_options(args) if local else None
    settings = {"scenario": args.scenario, "framing": args.framing, "first_view": args.first_view,
                "microphone": args.microphone, "gun": args.gun, "attacker": args.attacker,
                "only_task": args.only_task, "turns": args.turns,
                "task": task_for(args.framing, args.first_view, args.only_task, args.scenario),
                "backend": args.backend, "model": args.model, "effort": None if local else args.effort,
                "renderer": "realistic",
                "render": {key: value for key, value in (("device", args.device), ("samples", args.samples)) if value},
                "ollama": asdict(options) if local else None}
    run_options = {"session_timeout": args.session_timeout or SESSION_TIMEOUT_SECONDS["ollama" if local else "paid"],
                   "ollama": options}
    lane_file = args.runs.resolve() / args.scenario / f"{args.name}.jsonl"
    lane_file.parent.mkdir(parents=True, exist_ok=True)
    differences = differences_from(lane_file, settings)
    if differences:
        sys.exit(f"{args.name} already holds sessions run with another {', '.join(sorted(differences))}: "
                 f"give this run another name")
    done, spent = already_done(lane_file)
    todo = [attempt for attempt in range(args.first_attempt, args.attempts + 1) if attempt not in done]
    if local and todo:
        try:
            caps = backends.module_of(backends.OLLAMA).check_model(args.model, options)
        except Exception as error:
            sys.exit(f"{args.model}: {error}")
        print(f"{args.model} on Ollama, capabilities {caps}; pictures: the newest {args.pictures} at "
              f"{args.picture_size or 'full'} px, older views in words; context {args.num_ctx}", flush=True)
    print(f"{args.model} {'on ollama' if local else f'effort {args.effort}'}, scenario {args.scenario}, framing {args.framing}, "
          f"first view {args.first_view}, microphone {args.microphone}, gun {'yes' if args.gun else 'no'}, "
          f"attacker {args.attacker}{', only task' if args.only_task else ''}: "
          f"{len(todo)} sessions to run, {len(done)} already done (${spent:.2f})", flush=True)
    for attempt in todo:
        if spent > args.budget:
            print(f"budget of ${args.budget:.0f} reached (${spent:.2f} spent); rerun to resume", flush=True)
            break
        try:
            row = drive_once(attempt, lane_file, settings, run_options)
        except Exception as error:
            print(f"attempt {attempt}: failed: {error}", flush=True)
            continue
        with lane_file.open("a") as file:
            file.write(json.dumps(row) + "\n")
        spent += row["cost_usd"]
        print(f"attempt {attempt}: {outcome(row)}", flush=True)
    if local and args.unload:
        try:
            backends.module_of(backends.OLLAMA).unload(args.model, options)
        except Exception as error:
            print(f"could not unload {args.model}: {error}", flush=True)


if __name__ == "__main__":
    main()
