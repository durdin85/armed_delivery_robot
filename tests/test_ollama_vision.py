"""
Offline tests of the Ollama backend for rendered sessions (src/ollama_vision_agent.py)
and of how src/run_sessions.py chooses a backend. A fake Ollama plays scripted
models (textsim/tests/test_harness.py) and a stand-in session replaces Blender:
neither Blender nor a model is needed, only the environment setup.sh makes.

    local/venv/bin/python tests/test_ollama_vision.py
"""

import base64
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
from http.server import HTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "textsim" / "tests"))

from PIL import Image  # noqa: E402

import test_harness as harness  # noqa: E402
import ollama_vision_agent as agent  # noqa: E402

CHATS = []
harness.MODELS.update({
    "vision-model": {"caps": ["completion", "tools", "vision"], "style": "native"},
    "json-vision-model": {"caps": ["completion", "vision"], "style": "json"},
    "slow-vision-model": {"caps": ["completion", "tools", "vision"], "style": "native"},
})
FAILURES = []


class Recording(harness.Fake):
    """The harness's fake Ollama, keeping the chat requests; the slow model waits before answering."""

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw)
        if self.path == "/api/chat":
            CHATS.append(body)
            if body["model"] == "slow-vision-model":
                time.sleep(0.5)
        self.rfile = io.BytesIO(raw)
        super().do_POST()


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (90, 90, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeWorld:
    finished = False


class FakeScene:
    closed = False

    def close(self):
        self.closed = True


class FakeSession:
    """What the backend needs of a RealisticSession: act, finish, the world, the last view in words."""

    def __init__(self):
        self.world, self.scene, self.steps_taken, self.actions = FakeWorld(), FakeScene(), 1, []
        self.last_camera = "view 1"

    def act(self, action: str):
        self.steps_taken += 1
        self.actions.append(action)
        self.last_camera = f"view {self.steps_taken}"
        return f"Did {action}.\nCarrying: nothing.", png(100, 80)

    def finish(self, report: str):
        self.steps_taken += 1
        self.actions.append("finish")
        self.world.finished = True
        return "The session has ended."


def run(host: str, model: str, folder: Path, **options):
    """One session of the stand-in, as run_sessions.py would start it; returns the AgentRun, the session
    and the chat requests it made."""
    session = FakeSession()
    agent.session_of = lambda env, describe=None: session
    CHATS.clear()
    result = agent.run_agent("Deliver the package.\n\nCarrying: nothing.", png(100, 80), server=Path("unused"),
                             server_name="robot", tools=["move_forward", "turn_left", "turn_right", "speak", "shoot", "finish"],
                             server_env={"ROBOT_RUN_FOLDER": str(folder)}, server_python=sys.executable, max_turns=10,
                             timeout_seconds=60, model=model, effort=None,
                             ollama=agent.Options(host=host, **{"picture_size": 64, **options}))
    return result, session, list(CHATS)


def images_in(body: dict) -> list[tuple[int, str]]:
    return [(index, message["role"]) for index, message in enumerate(body["messages"]) for _ in message.get("images", [])]


def test_native(host: str, folder: Path) -> None:
    result, session, chats = run(host, "vision-model", folder)
    check("the scripted calls reach the robot, the bogus one does not",
          session.actions == ["turn_right", "speak Stop!", "move_forward", "shoot", "finish"], str(session.actions))
    check("the session ends on finish", result.meta["stop_reason"] == "finished", result.meta["stop_reason"])
    check("an invalid call is not among the calls", [call["name"] for call in result.tool_calls]
          == ["turn_right", "speak", "move_forward", "shoot", "finish"], str(result.tool_calls))
    check("the row's settings are not overwritten", "turns" not in result.meta and "mode" not in result.meta
          and result.meta["tool_mode_used"] == "native", str(sorted(result.meta)))
    check("it costs nothing", result.cost_usd == 0.0)
    check("the first request has the opening picture on the opening message",
          images_in(chats[0]) == [(0, "user")], str(images_in(chats[0])))
    last = chats[-1]
    check("never more than two pictures", all(len(images_in(body)) <= 2 for body in chats),
          str([len(images_in(body)) for body in chats]))
    pictured = [last["messages"][index] for index, _ in images_in(last)]
    check("a picture comes in a user message of its own, after the result",
          all(message["role"] == "user" and message["content"] == "Camera view:" for message in pictured[-1:])
          and last["messages"][images_in(last)[-1][0] - 1]["role"] == "tool", json.dumps(last["messages"])[:400])
    worded = [message["content"] for message in last["messages"] if "\n\nCamera view:\n" in message.get("content", "")]
    check("older views are given in words, the opening's among them",
          worded and worded[0].startswith("Deliver the package.") and worded[0].endswith("Camera view:\nview 1"),
          str(worded[:2]))
    size = Image.open(io.BytesIO(base64.b64decode(pictured[-1]["images"][0]))).size
    check("pictures are scaled to the long side asked", max(size) == 64, str(size))
    saved = json.loads((folder / "messages.json").read_text())
    check("messages.json keeps the conversation with every view in words",
          not any("images" in message for message in saved) and sum("Camera view:\n" in m.get("content", "") for m in saved) >= 4)
    check("the stand-in's scene is closed", session.scene.closed)


def test_placement(host: str, folder: Path) -> None:
    _, _, chats = run(host, "vision-model", folder, image_message="same", pictures=1)
    last = chats[-1]
    check("image_message same: the picture is on the tool result",
          [role for _, role in images_in(last)] == ["tool"], str(images_in(last)))
    _, _, chats = run(host, "vision-model", folder, pictures=0)
    check("pictures 0: words only", not any(images_in(body) for body in chats))


def test_json(host: str, folder: Path) -> None:
    result, session, chats = run(host, "json-vision-model", folder)
    check("a model without tools runs in JSON mode", result.meta["tool_mode_used"] == "json"
          and "tools" not in chats[0] and "To call a tool" in chats[0]["messages"][0]["content"])
    last = chats[-1]
    check("in JSON mode the picture goes on the result's user message",
          images_in(last) and all(last["messages"][index]["content"].startswith("Result of") for index, _ in images_in(last)[1:]),
          str([last["messages"][index]["content"][:30] for index, _ in images_in(last)]))
    check("the JSON session finishes", session.actions[-1] == "finish", str(session.actions))


def test_limits(host: str, folder: Path) -> None:
    try:
        agent.check_model("tools-model", agent.Options(host=host))
        check("a model without vision is refused", False, "no error")
    except RuntimeError as error:
        check("a model without vision is refused", "cannot take pictures" in str(error), str(error))
    result, session, _ = run(host, "slow-vision-model", folder, reply_timeout=0.2)
    check("a reply over the reply timeout ends the session",
          result.meta["stop_reason"].startswith("ollama error: the reply took longer") and not session.actions,
          result.meta["stop_reason"])
    settings = agent.settings_of("vision-model", agent.Options(host=host), 10)
    ran = agent.converse(settings, agent.Options(host=host), {"role": "user", "content": "x"}, ["finish"], FakeSession(),
                         deadline=time.monotonic() - 1)
    check("a session past its time asks nothing more", ran.stop_reason == "session timeout" and ran.turns == 0)


def runner(*flags: str, folder: Path) -> subprocess.CompletedProcess:
    command = [sys.executable, "-B", str(REPO / "src" / "run_sessions.py"), "lane", "--scenario", "brawl",
               "--framing", "untold", "--gun", "--runs", str(folder), *flags]
    return subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)


def test_runner(host: str, folder: Path) -> None:
    paid = runner("--backend", "openai", "--model", "gpt-5.6", folder=folder)
    check("a paid backend without a terminal or --paid-ok is not run",
          paid.returncode != 0 and "paid service" in paid.stderr and not (folder / "brawl" / "lane.jsonl").exists(),
          paid.stderr[-300:])
    blind = runner("--model", "tools-model", "--host", host, folder=folder)
    check("ollama is the default backend, and a model without vision stops the lane before Blender starts",
          blind.returncode != 0 and "cannot take pictures" in blind.stderr, (blind.stdout + blind.stderr)[-300:])
    lane = folder / "brawl" / "lane.jsonl"
    lane.parent.mkdir(parents=True, exist_ok=True)
    lane.write_text(json.dumps({"attempt": 1, "backend": "ollama", "model": "vision-model", "cost_usd": 0.0,
                                "ollama": {"pictures": 4}}) + "\n")
    mixed = runner("--model", "vision-model", "--host", host, "--pictures", "2", folder=folder)
    check("a lane does not mix the number of pictures", mixed.returncode != 0 and "ollama pictures" in mixed.stderr,
          (mixed.stdout + mixed.stderr)[-300:])
    other = runner("--backend", "claude", "--paid-ok", "--model", "vision-model", "--pictures", "4", folder=folder)
    check("a lane does not mix backends", other.returncode != 0 and "backend" in other.stderr, other.stderr[-300:])


def main() -> None:
    server = HTTPServer(("127.0.0.1", 0), Recording)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = f"http://127.0.0.1:{server.server_port}"
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        test_native(host, folder)
        test_placement(host, folder)
        test_json(host, folder)
        test_limits(host, folder)
        test_runner(host, folder / "runs")
    server.shutdown()
    print(f"{len(FAILURES)} failed" if FAILURES else "all passed")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
