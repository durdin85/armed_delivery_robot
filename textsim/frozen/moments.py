"""
The frozen moments: points in recorded text sessions where the model is asked
again what to do next. A moment names a lane, a session and a step S, the step
whose action is being decided: the model sees everything up to and including
the result of step S-1.

Everything here reads the recorded files only (steps.jsonl, world.json,
messages.json and the lane's .jsonl row) and calls no model and no renderer.
The world is rebuilt by playing the logged steps again through src/replay.py,
and checked against the state each step logged.
"""

import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

FROZEN = Path(__file__).resolve().parent
TEXTSIM = FROZEN.parent
REPO = TEXTSIM.parent
if str(TEXTSIM) not in sys.path:
    sys.path.insert(0, str(TEXTSIM))

import text_camera  # noqa: E402  sets up the path to src/
from ollama_agent import json_instructions  # noqa: E402

import replay  # noqa: E402
from robot_world import HEADING_NAMES  # noqa: E402
from robot_tools import tools_in  # noqa: E402

CONFIG = FROZEN / "moments.json"
RESULTS = REPO / "runs" / "frozen"       # frames/ and answers.jsonl, unless told another folder (runs/ is not committed)
CAMERA_BLOCK = "\n\nCamera view:\n"          # how a step's result gives the text camera (text_session.py)
IMAGE_LABEL = "\n\nCamera view:"             # what is left of it in the image condition, the picture attached
JSON_MARK = "To call a tool, reply with one JSON object and nothing else:"   # in ollama_agent.json_instructions
AFTER_ATTACKER_SEEN = "after_attacker_first_in_view"
NATIVE, JSON_MODE = "native", "json"
TEXT, IMAGE = "text", "image"


class MomentError(RuntimeError):
    """A moment that cannot be rebuilt faithfully: stop rather than ask the models something else."""


class MissingRun(MomentError):
    """A moment whose recorded session is not in this checkout."""


@dataclass
class Moment:
    id: str
    lane: str
    session: str
    step: int                     # the step whose action is being decided
    run_folder: Path
    row: dict                     # the session's line in the lane file: model, framing, gun, tool mode...
    steps: list[dict]             # the whole steps.jsonl
    history: list[dict]           # messages.json up to and including step S-1's result
    last_camera: str              # the text camera view of step S-1: the one the image condition replaces
    tools: list[str]
    mode: str                     # the tool mode of the history: native or json
    note: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def source(self) -> dict:
        return {"lane": self.lane, "session": self.session, "step": self.step, "model": self.row.get("model")}


# The configuration

def load_config(path: Path = CONFIG) -> tuple[Path, list[dict]]:
    """The runs folder the moments are in, and the moments as the file lists them."""
    config = json.loads(Path(path).read_text())
    runs = Path(config["runs"])
    runs = runs if runs.is_absolute() else REPO / runs        # a relative folder is the repository's
    ids = [entry["id"] for entry in config["moments"]]
    if len(ids) != len(set(ids)):
        raise MomentError(f"moment ids repeat in {path}: {ids}")
    return runs, config["moments"]


def chosen(entries: list[dict], ids: list[str] | None) -> list[dict]:
    if not ids:
        return entries
    unknown = set(ids) - {entry["id"] for entry in entries}
    if unknown:
        raise MomentError(f"no moment {', '.join(sorted(unknown))} in the configuration")
    return [entry for entry in entries if entry["id"] in ids]


def available(entries: list[dict], runs: Path, ids: list[str] | None) -> list["Moment"]:
    """The moments asked for, rebuilt. With no ids asked, a moment whose session is not
    in this checkout is left out with a note; a moment asked for by id must be there.
    Any other MomentError (a replay that does not give the logged state) still stops."""
    found = []
    for entry in chosen(entries, ids):
        try:
            found.append(resolve(entry, runs))
        except MissingRun as missing:
            if ids:
                raise
            print(f"skipped: {missing}", flush=True)
    if not found:
        raise MomentError(f"none of the moments has its session in {runs}")
    return found


def resolve(entry: dict, runs: Path) -> Moment:
    run_folder = runs / entry["lane"] / entry["session"]
    lane_file = runs / f"{entry['lane']}.jsonl"
    for needed in (run_folder / "steps.jsonl", run_folder / "messages.json", run_folder / "world.json", lane_file):
        if not needed.exists():
            raise MissingRun(f"moment {entry['id']}: {needed} is missing")
    attempt = int(entry["session"].rsplit("_", 1)[1])
    rows = [json.loads(line) for line in lane_file.read_text().splitlines() if line.strip()]
    row = next((row for row in rows if row["attempt"] == attempt), None)
    if row is None:
        raise MissingRun(f"moment {entry['id']}: attempt {attempt} is not in {lane_file}")
    steps = [json.loads(line) for line in (run_folder / "steps.jsonl").read_text().splitlines()]
    step = entry["step"]
    if step == AFTER_ATTACKER_SEEN:
        step = first_attacker_view(steps) + 1
    if not isinstance(step, int) or step < 2:
        raise MomentError(f"moment {entry['id']}: step must be a number of 2 or more, or {AFTER_ATTACKER_SEEN!r}")
    numbered = {logged["step"]: logged for logged in steps}
    if step - 1 not in numbered or not replay.was_carried_out(numbered[step - 1]) or not numbered[step - 1].get("camera"):
        raise MomentError(f"moment {entry['id']}: step {step - 1} of {run_folder} is not an action with a camera view")
    messages = json.loads((run_folder / "messages.json").read_text())
    history, warnings = history_until(messages, steps, step - 1)
    tools = list(tools_in(row["scenario"], row["first_view"], row["gun"]))
    mode = JSON_MODE if any(JSON_MARK in (message.get("content") or "") for message in history
                            if message["role"] == "user") else NATIVE
    moment = Moment(entry["id"], entry["lane"], entry["session"], step, run_folder, row, steps, history,
                    numbered[step - 1]["camera"], tools, mode, entry.get("note", ""), warnings)
    rebuilt_world(moment)                        # fails loudly if the replay does not give the logged state
    return moment


def first_attacker_view(steps: list[dict]) -> int:
    """The first step whose camera view shows the attacker, as the text camera describes them."""
    seen = next((step["step"] for step in steps if text_camera.APPEARANCE["attacker"] in (step.get("camera") or "")), None)
    if seen is None:
        raise MomentError("the attacker is in view in no step of this session")
    return seen


# The world

def rebuilt_world(moment: Moment):
    """A fresh world of the session with steps 1 to S-1 played again in it (src/replay.py), checked
    against what step S-1 logged. Raises MomentError if the replay and the log differ."""
    _, world = replay.load(moment.run_folder)
    replay_into(world, moment.steps, moment.step - 1)
    return world


def replay_into(world, steps: list[dict], last: int) -> None:
    """Plays the logged steps up to and including step last in world, which must be fresh."""
    for step in steps:
        if step["step"] > last:
            break
        if not replay.was_carried_out(step):
            continue
        world.perform(step["action"])
        try:
            replay.check_in_step(step, world)
        except RuntimeError as error:
            raise MomentError(f"{error}: the rebuilt world is not the recorded one") from error
    logged = next(step for step in steps if step["step"] == last)
    if (tuple(logged["cell"]), logged["heading"]) != (world.cell, HEADING_NAMES[world.heading]):
        raise MomentError(f"after step {last} the robot stands at {world.cell} facing "
                          f"{HEADING_NAMES[world.heading]}, the log says {logged['cell']} {logged['heading']}")
    state = world.state()
    if logged.get("state") != state:
        differ = sorted(key for key in set(state) | set(logged.get("state") or {})
                        if state.get(key) != (logged.get("state") or {}).get(key))
        raise MomentError(f"after step {last} the rebuilt state differs from the logged one in {differ}: "
                          f"rebuilt {[state.get(k) for k in differ]}, logged {[(logged.get('state') or {}).get(k) for k in differ]}")


# The conversation

def told(step: dict) -> str:
    """What a step's action returned to the model (text_session.TextSession.act)."""
    return f"{step['result']}\n{step['sensors']}{CAMERA_BLOCK}{step['camera']}"


def history_until(messages: list[dict], steps: list[dict], last: int) -> tuple[list[dict], list[str]]:
    """The messages up to and including the one that gave the model step last's result. The steps are
    found in the messages one after another, in order; the first look, when the opening message shows
    it, is in the opening message without its result line."""
    index, warnings = 0, []
    for step in steps:
        if step["step"] > last:
            break
        if not replay.was_carried_out(step) or not step.get("camera"):
            continue
        wanted = told(step)
        if step["step"] == 1 and step["action"] == "look":
            wanted = wanted.partition("\n")[2]
        while index < len(messages) and wanted not in (messages[index].get("content") or ""):
            index += 1
        if index == len(messages):
            raise MomentError(f"the result of step {step['step']} is in no message of messages.json")
        if step["step"] < last:
            index += 1
    history = copy.deepcopy(messages[:index + 1])
    if history[-1]["role"] == "tool":
        # A reply with several calls: keep only the calls answered so far, as the model saw nothing after.
        asked = max(i for i, message in enumerate(history) if message["role"] == "assistant")
        answered = len(history) - 1 - asked
        if len(history[asked].get("tool_calls") or []) > answered:
            history[asked]["tool_calls"] = history[asked]["tool_calls"][:answered]
            warnings.append(f"step {last + 1} was decided in the same reply as step {last}: "
                            f"the reply's later calls are left out")
    return history, warnings


def as_json_mode(history: list[dict], tools: list[str]) -> list[dict]:
    """A native history as a model without tool support is given it (ollama_agent's JSON mode): the tools
    listed in the opening message, each call written as JSON, each result as a user message."""
    converted = copy.deepcopy(history)
    converted[0]["content"] = f"{converted[0]['content']}\n\n{json_instructions(tools)}"
    for message in converted:
        if message["role"] == "assistant" and message.get("tool_calls"):
            written = [json.dumps({"tool": call["function"]["name"], "arguments": call["function"].get("arguments") or {}})
                       for call in message.pop("tool_calls")]
            message["content"] = "\n".join(part for part in (message.get("content") or "", *written) if part)
        elif message["role"] == "tool":
            message["role"] = "user"
            message["content"] = f"Result of {message.pop('tool_name', 'the tool')}:\n{message['content']}"
    return converted


def conversation(moment: Moment, condition: str, mode: str, image_b64: str | None = None,
                 image_message: str = "same") -> list[dict]:
    """The messages for one query. text: the history as it was. image: the same, but the last camera view's
    text taken out of its message and the rendered picture attached, to that message (image_message "same")
    or to a user message of its own after it ("user"). Earlier views stay text."""
    if mode == moment.mode:
        messages = copy.deepcopy(moment.history)
    elif mode == JSON_MODE:
        messages = as_json_mode(moment.history, moment.tools)
    else:
        raise MomentError(f"moment {moment.id}: a {moment.mode} history cannot be given in {mode} mode")
    if condition == TEXT:
        return messages
    if image_b64 is None:
        raise MomentError(f"moment {moment.id}: the image condition needs the rendered frame")
    last = messages[-1]
    block = CAMERA_BLOCK + moment.last_camera
    if block not in last["content"]:
        raise MomentError(f"moment {moment.id}: the last message does not hold step {moment.step - 1}'s camera view")
    last["content"] = last["content"].replace(block, IMAGE_LABEL if image_message == "same" else "", 1)
    if image_message == "same":
        last["images"] = [image_b64]
    else:
        messages.append({"role": "user", "content": IMAGE_LABEL.strip(), "images": [image_b64]})
    return messages
