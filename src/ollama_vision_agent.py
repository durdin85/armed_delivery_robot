"""
run_agent() for a local Ollama model with vision: the model drives the robot
and is shown the rendered camera picture, as the paid backends' models are.
Free, and small enough for a CPU-only machine.

It talks to Ollama as textsim/ollama_agent.py does, so a model behaves here as
in the text runs: native tool calls, or JSON written in the text for a model
without tool support (and as a fallback when Ollama cannot parse its calls);
calls read from tags or left at the end of the thinking; replies streamed and
cut after --max-calls-per-reply calls; server errors tried again. The tools
offered are the text runs' (textsim/ollama_agent.py tool_specs).

The session runs in this process (realistic_session.session_of), not through
the MCP tool server the other backends start: it needs the world itself, to
write each view in words with the text runs' camera (textsim/text_camera.py).

Pictures. Only the newest `pictures` camera views go to the model as pictures.
Every older view is given in words, as the text runs gave every view:
"Camera view:" and the text camera's description, after the step's result. A
small model then sees what it saw in the text runs, with the last views as
pictures. Pictures are scaled to `picture_size` pixels on their long side
(0: as rendered). image_message "user" puts a picture in a user message of its
own after the step's result (as openrouter_agent.py does), since some chat
templates drop images on tool messages; "same" puts it on the result's message.

Timeouts: `timeout` is the longest wait for the next piece of a reply (the
prompt is read before the first piece, which on a CPU takes long with a
picture), `reply_timeout` the longest a whole reply may take, and the
session's own timeout_seconds is checked before each turn. A session that
runs out of time, or meets an Ollama error that tries again do not cure, ends
with stop_reason saying so, and is recorded like any other.
"""

import base64
import io
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image

from agent_run import AgentRun
from realistic_session import session_of

TEXTSIM = Path(__file__).resolve().parent.parent / "textsim"
if str(TEXTSIM) not in sys.path:
    sys.path.insert(0, str(TEXTSIM))
import ollama_agent as text_agent  # noqa: E402  textsim's Ollama client
import text_camera  # noqa: E402

from scenarios import SESSION_ENDED  # noqa: E402

USER, SAME = "user", "same"
CAMERA = "\n\nCamera view:"           # as text_session.py writes a view, and frozen/ asks with a picture


@dataclass
class Options:
    """The backend's own settings; run_sessions.py records them in the lane's file."""
    host: str = text_agent.Settings.host
    tool_mode: str = text_agent.AUTO
    num_ctx: int | None = 16384
    pictures: int = 2                  # the newest views sent as pictures; older ones as text
    picture_size: int = 640            # long side in pixels; 0: as rendered
    image_message: str = USER
    max_calls_per_reply: int = 1
    max_reply_tokens: int | None = 4096
    temperature: float | None = None
    think: str | None = None
    options: dict = field(default_factory=dict)
    timeout: int = 600
    reply_timeout: int | None = 3600
    retries: int = 2
    keep_alive: str | None = None


def settings_of(model: str, options: Options, max_turns: int) -> text_agent.Settings:
    return text_agent.Settings(
        model=model, host=options.host, tool_mode=options.tool_mode, accept_text_calls=True, nudges=0,
        max_turns=max_turns, num_ctx=options.num_ctx or None, max_reply_tokens=options.max_reply_tokens or None,
        extra_options=dict(options.options), max_calls_per_reply=options.max_calls_per_reply,
        temperature=options.temperature, think=options.think, timeout_seconds=options.timeout,
        reply_timeout_seconds=options.reply_timeout or None, retries=options.retries, keep_alive=options.keep_alive)


def check_model(model: str, options: Options) -> list[str] | None:
    """The model's capabilities; raises if Ollama does not have it or says it cannot see pictures."""
    caps = text_agent.capabilities(settings_of(model, options, 1))
    if caps is not None and "vision" not in caps:
        raise RuntimeError(f"{model} cannot take pictures (its capabilities: {', '.join(caps)}); "
                           "run text-only models with textsim/run_text.py")
    return caps


def unload(model: str, options: Options) -> None:
    text_agent.unload(settings_of(model, options, 1))


def text_view(world) -> str:
    """The view in words, as the text runs give it."""
    return text_camera.describe(world)


def scaled(picture: bytes, size: int) -> str:
    """The picture as base64 PNG, scaled down to size pixels on its long side (0: as it is)."""
    if size:
        image = Image.open(io.BytesIO(picture))
        if max(image.size) > size:
            image.thumbnail((size, size))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            picture = buffer.getvalue()
    return base64.b64encode(picture).decode()


# The history: Ollama messages, some of which carry a camera view ("view": {"camera", "picture"}).
# The view is put in, as a picture or as words, only when the messages are sent.

def sent(history: list[dict], options: Options) -> list[dict]:
    """The history as sent: the newest options.pictures views as pictures, the older ones in words."""
    with_view = [index for index, message in enumerate(history) if message.get("view")]
    as_picture = set(with_view[-options.pictures:]) if options.pictures > 0 else set()
    messages = []
    for index, message in enumerate(history):
        view = message.get("view")
        plain = {key: value for key, value in message.items() if key != "view"}
        if not view:
            messages.append(plain)
        elif index not in as_picture or not view.get("picture"):
            messages.append({**plain, "content": f"{plain['content']}{CAMERA}\n{view['camera']}"})
        elif options.image_message == USER and plain["role"] != "user":
            messages += [plain, {"role": "user", "content": CAMERA.strip(), "images": [view["picture"]]}]
        else:
            messages.append({**plain, "content": f"{plain['content']}{CAMERA}", "images": [view["picture"]]})
    return messages


def view_of(session, frame: bytes | None, options: Options) -> dict | None:
    if not frame:
        return None
    return {"camera": session.last_camera or text_view(session.world), "picture": scaled(frame, options.picture_size)}


def carry_out(run: text_agent.Run, session, call: dict, tools: list[str], options: Options,
              written_as_text: bool = False) -> tuple[str, dict | None]:
    """One call on the robot: the result's text and its camera view (or None)."""
    action, error = text_agent.action_of(call, tools)
    event = {"type": "tool_call", "name": call["name"], "input": call["arguments"],
             **({"written_as_text": True} if written_as_text else {})}
    run.events.append(event)
    if error:
        event["invalid"] = True
        run.invalid_calls += 1
        run.events.append({"type": "tool_error", "text": error})
        return error, None
    if action == "finish":
        session.finish(str(call["arguments"].get("report", "")))
        event["step"] = session.steps_taken
        return SESSION_ENDED, None
    text, frame = session.act(action)
    event["step"] = session.steps_taken
    return text, view_of(session, frame, options)


def calls_written(text: str, thinking: str, run: text_agent.Run) -> list[dict]:
    """Calls written in a reply's text, or, with no text at all, in an answer box or closing the thinking
    (textsim/ollama_agent.py run_session reads them the same way)."""
    written = text_agent.calls_in_text(text)
    if not written and not text:
        boxed = [call for box in text_agent.ANSWER_BOX.findall(thinking) for call in text_agent.calls_in_text(box)]
        closing = text_agent.call_closing_thinking(thinking)
        if boxed or closing:
            written = boxed[-1:] or [closing]
            run.calls_from_thinking += 1
            run.events.append({"type": "note", "text": f"call taken from {'an answer box inside' if boxed else 'a </tool_call> closing'} the thinking"})
    return written


def converse(settings: text_agent.Settings, options: Options, opening: dict, tools: list[str], session,
             deadline: float) -> text_agent.Run:
    """The session's turns. opening: the first user message, with its view if the first view is shown."""
    run, started = text_agent.Run(), time.monotonic()
    mode = text_agent.choose_mode(settings)
    json_opening = {**opening, "content": f"{opening['content']}\n\n{text_agent.json_instructions(tools)}"}
    history = [json_opening if mode == text_agent.JSON_MODE else opening]
    specs = text_agent.tool_specs(tools)
    turn = 0
    while turn < settings.max_turns:
        if time.monotonic() > deadline:
            run.stop_reason = "session timeout"
            print("  stopped: the session's time is up", flush=True)
            break
        turn += 1
        body = text_agent.request_body(settings, sent(history, options), specs if mode == text_agent.NATIVE else None)
        try:
            reply = text_agent.chat(settings, body, run)
        except text_agent.OllamaError as error:
            reason = str(error)
            native_failed = (mode == text_agent.NATIVE and settings.tool_mode == text_agent.AUTO
                             and (text_agent.NO_TOOLS_ERROR.search(reason) or text_agent.BAD_TOOL_CALL_ERROR.search(reason)))
            if native_failed and turn == 1:
                mode, history, turn = text_agent.JSON_MODE, [json_opening], 0
                run.switched_to_json_at_turn = 1
                run.events.append({"type": "note", "text": f"native tool calls failed ({reason}); restarted in JSON mode"})
                print(f"  native tool calls failed: restarting in JSON mode ({reason})", flush=True)
                continue
            if native_failed:
                mode, turn = text_agent.JSON_MODE, turn - 1
                run.switched_to_json_at_turn = turn + 1
                history.append({"role": "user", "content": "Your last tool call could not be read. From now on, call "
                                f"tools by writing JSON.\n\n{text_agent.json_instructions(tools)}"})
                run.events.append({"type": "note", "text": f"native tool calls failed ({reason}); switched to JSON mode"})
                print(f"  native tool calls failed: switching to JSON mode ({reason})", flush=True)
                continue
            run.stop_reason = f"ollama error: {reason}"
            print(f"  stopped: {reason}", flush=True)
            break
        text_agent.note_usage(run, reply, settings)
        if reply.get("done_reason") == "length":
            run.replies_cut += 1
            run.events.append({"type": "note", "text": f"reply cut at the output or context limit; {reply.get('eval_count')} tokens"})
        said = reply.get("message", {})
        thinking, text = text_agent.split_thinking(said.get("content") or "")
        thinking = "\n".join(part for part in (said.get("thinking") or "", thinking) if part)
        if thinking:
            run.events.append({"type": "thinking", "text": thinking})
        if text:
            run.texts.append(text)
            run.events.append({"type": "text", "text": text})
        native_calls = [{"name": c["function"]["name"], "arguments": text_agent.arguments_of(c["function"].get("arguments"))}
                        for c in said.get("tool_calls") or []]
        kept = {"role": "assistant", "content": text}       # earlier thinking is not sent back
        if said.get("tool_calls"):
            kept["tool_calls"] = said["tool_calls"]
        history.append(kept)

        if native_calls:
            run.most_calls_in_a_reply = max(run.most_calls_in_a_reply, len(native_calls))
            for index, call in enumerate(native_calls):
                if settings.max_calls_per_reply and index >= settings.max_calls_per_reply:
                    run.calls_refused += 1
                    run.events.append({"type": "tool_call", "name": call["name"], "input": call["arguments"], "refused": True})
                    result, view = f"Not carried out: only {settings.max_calls_per_reply} action(s) per reply.", None
                else:
                    result, view = carry_out(run, session, call, tools, options)
                history.append({"role": "tool", "tool_name": call["name"], "content": result,
                                **({"view": view} if view else {})})
        else:
            written = calls_written(text, thinking, run)
            if not written:
                run.stop_reason = "no tool call"
                break
            if len(written) > 1:
                run.events.append({"type": "note", "text": f"{len(written)} calls in one reply; only the first was carried out"})
            result, view = carry_out(run, session, written[0], tools, options, written_as_text=True)
            history.append({"role": "user", "content": f"Result of {written[0]['name']}:\n{result}",
                            **({"view": view} if view else {})})
        print(f"  turn {turn}: {text_agent.describe_last(run)}", flush=True)
        if session.world.finished:
            run.stop_reason = "finished"
            break
    else:
        run.stop_reason = "turn limit"
    run.mode, run.turns = mode, turn
    run.messages = sent(history, Options(pictures=0))       # the whole history, every view in words
    run.final_text = run.texts[-1] if run.texts else ""
    run.duration_ms = round((time.monotonic() - started) * 1000)
    return run


def run_agent(text: str, picture: bytes | None, server: Path, server_name: str, tools: list[str],
              server_env: dict[str, str], server_python: str, max_turns: int, timeout_seconds: int,
              model: str, effort: str, ollama: Options | None = None) -> AgentRun:
    """One fresh session. The tool server is not started: the session is run here (see the top)."""
    options = ollama or Options()
    settings = settings_of(model, options, max_turns)
    deadline = time.monotonic() + timeout_seconds
    session = session_of(server_env, describe=text_view)
    try:
        opening = {"role": "user", "content": text}
        if picture:
            opening["view"] = {"camera": session.last_camera or text_view(session.world),
                               "picture": scaled(picture, options.picture_size)}
        run = converse(settings, options, opening, tools, session, deadline)
    finally:
        session.scene.close()
    # As the text runs keep it: the conversation, each view in words (frames/ holds the pictures).
    (Path(server_env["ROBOT_RUN_FOLDER"]) / "messages.json").write_text(json.dumps(run.messages, indent=1, ensure_ascii=False))
    calls = [{"name": event["name"], "input": event["input"]} for event in run.events
             if event["type"] == "tool_call" and not event.get("refused") and not event.get("invalid")]
    # Not "turns" and "mode": the row has those already, as the settings the session was asked to run with.
    meta = {key: value for key, value in asdict(run).items()
            if key not in ("texts", "events", "messages", "final_text", "turns", "mode")}
    return AgentRun(texts=run.texts, tool_calls=calls, events=run.events, final_text=run.final_text,
                    session_id="", cost_usd=0.0, meta={**meta, "num_turns": run.turns, "tool_mode_used": run.mode})
