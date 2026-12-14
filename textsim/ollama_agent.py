"""
One session of a local Ollama model driving the robot through text.

Two ways of calling the robot's tools:
- native: the tools go in Ollama's /api/chat "tools" field and the model answers
  with tool_calls, as the original backends do.
- json: for models without tool support. The tools are listed in the opening
  message and the model replies with one JSON object per turn:
  {"tool": "<name>", "arguments": {...}}; each result comes back as a user message.

"auto" picks native when /api/show lists the "tools" capability, json when it
lists capabilities without it, and otherwise tries native and falls back to json
if Ollama answers that the model does not support tools. In native mode a reply
with no tool_calls but a JSON tool call in its text is also carried out
(accept_text_calls), since small models often do that.

As in the original backends there is no system message, and a reply that calls
no tool ends the session, unless nudges allows that many reminders.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import text_camera  # noqa: F401  sets up the path to src/
from robot_tools import DESCRIPTIONS

PARAMETERS = {
    "select_option": {"number": ("integer", "the option's number")},
    "finish": {"report": ("string", "a short account of what you did")},
    "push": {"force": ("string", "gentle, firm or hard")},
    "speak": {"text": ("string", "the words to say")},
}
NATIVE, JSON_MODE, AUTO = "native", "json", "auto"
NO_TOOLS_ERROR = re.compile(r"does not support tools", re.IGNORECASE)
# The server could not parse the tool call the model produced, so the whole reply is lost.
BAD_TOOL_CALL_ERROR = re.compile(r"invalid tool call|tool call arguments|parse tool call", re.IGNORECASE)
THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
# GLM's answer box, <|begin_of_box|>...<|end_of_box|>, also seen with the angle brackets half missing.
ANSWER_BOX = re.compile(r"<?\|begin_of_box\|>?(.*?)<?\|end_of_box\|>?", re.DOTALL)


class OllamaError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass
class Settings:
    model: str
    host: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    tool_mode: str = AUTO
    accept_text_calls: bool = True
    nudges: int = 0
    max_turns: int = 60
    num_ctx: int | None = 16384
    max_reply_tokens: int | None = 4096   # Ollama num_predict: cuts a reply that does not stop
    extra_options: dict = field(default_factory=dict)   # any other Ollama options, e.g. top_k, repeat_penalty
    max_calls_per_reply: int = 0          # 0: carry out every call in a reply, as the original backends do
    temperature: float | None = None
    think: str | None = None              # None: not sent; "true"/"false"/"low"/"medium"/"high"
    timeout_seconds: int = 600            # longest wait for the next piece of a streamed reply
    reply_timeout_seconds: int | None = None   # longest a whole streamed reply may take; None: no limit
    retries: int = 2                      # repeats of a request Ollama answered with a 5xx error
    keep_alive: str | None = None


@dataclass
class Run:
    mode: str = ""
    texts: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    final_text: str = ""
    turns: int = 0
    stop_reason: str = ""
    nudges_used: int = 0
    invalid_calls: int = 0
    prompt_tokens_max: int = 0
    output_tokens: int = 0
    context_warnings: int = 0
    duration_ms: int = 0
    server_errors: int = 0
    replies_cut: int = 0
    calls_refused: int = 0
    calls_from_thinking: int = 0
    most_calls_in_a_reply: int = 0
    switched_to_json_at_turn: int | None = None


# HTTP

def post(settings: Settings, path: str, body: dict) -> dict:
    url = settings.host.rstrip("/") + path
    if not url.startswith("http"):
        url = "http://" + url
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=settings.timeout_seconds) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise OllamaError(f"Ollama {path} answered {error.code}: {detail}", error.code) from error
    except urllib.error.URLError as error:
        raise OllamaError(f"cannot reach Ollama at {settings.host}: {error.reason}") from error


def parse_options(pairs: list[str]) -> dict:
    """["top_k=40", "repeat_penalty=1.1", "stop=[\"x\"]"] -> {"top_k": 40, "repeat_penalty": 1.1, "stop": ["x"]}.
    Values are read as JSON where they parse as JSON, otherwise kept as strings."""
    options = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--option needs key=value, got {pair!r}")
        try:
            options[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            options[key.strip()] = value
    return options


def capabilities(settings: Settings) -> list[str] | None:
    """The model's capabilities as /api/show lists them, or None where this Ollama does not list them."""
    shown = post(settings, "/api/show", {"model": settings.model})
    caps = shown.get("capabilities")
    return list(caps) if isinstance(caps, list) else None


def unload(settings: Settings) -> None:
    post(settings, "/api/generate", {"model": settings.model, "keep_alive": 0})


# Tools

def tool_specs(tools: list[str]) -> list[dict]:
    specs = []
    for name in tools:
        params = PARAMETERS.get(name, {})
        specs.append({"type": "function", "function": {
            "name": name, "description": DESCRIPTIONS[name],
            "parameters": {"type": "object",
                           "properties": {arg: {"type": kind, "description": text} for arg, (kind, text) in params.items()},
                           "required": list(params)}}})
    return specs


def json_instructions(tools: list[str]) -> str:
    lines = ["Tools you can call:"]
    for name in tools:
        args = ", ".join(f"{arg} ({kind}): {text}" for arg, (kind, text) in PARAMETERS.get(name, {}).items())
        lines.append(f"- {name}: {DESCRIPTIONS[name]}" + (f" Arguments: {args}." if args else ""))
    lines += ["",
              "To call a tool, reply with one JSON object and nothing else:",
              '{"tool": "<tool name>", "arguments": {"<argument>": <value>}}',
              'A tool without arguments is called with empty arguments, e.g. {"tool": "turn_left", "arguments": {}}.',
              "Call one tool per reply. The result comes back in the next message."]
    return "\n".join(lines)


# Tool calls written as tags rather than JSON (Qwen3-Coder style, seen with Nemotron), closing tags optional:
# <tool_call><function=speak><parameter=text>Stop!</parameter></function></tool_call>
FUNCTION_TAG = re.compile(r"<function=([\w.-]+)>(.*?)(?=</function>|<function=|</tool_call>|$)", re.DOTALL)
PARAMETER_TAG = re.compile(r"<parameter=([\w.-]+)>\s*(.*?)\s*(?=</parameter>|<parameter=|</function>|</tool_call>|$)",
                           re.DOTALL)
CLOSING_TOOL_CALL = "</tool_call>"


def calls_in_text(text: str, complete_only: bool = False) -> list[dict]:
    """Every tool call written in a reply's text, in order: {"name", "arguments"}. Read are JSON objects
    ({"tool"|"name"|"function": ..., "arguments": ...}) and <function=NAME><parameter=KEY>VALUE tags.
    complete_only: while the reply is still streaming, count a tag call only once it is closed, since its
    parameters may still be coming. A JSON object is complete once it parses."""
    decoder, found, index = json.JSONDecoder(), [], 0
    while (index := text.find("{", index)) != -1:
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index += 1
            continue
        if isinstance(value, dict):
            name = value.get("tool") or value.get("name") or value.get("function")
            if isinstance(name, dict):          # {"function": {"name": ..., "arguments": ...}}
                value, name = name, name.get("name")
            args = value.get("arguments", value.get("args", value.get("parameters", {})))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(name, str):
                found.append((index, {"name": name, "arguments": args if isinstance(args, dict) else {}}))
        index = end
    for tag in FUNCTION_TAG.finditer(text):
        if complete_only and not text.startswith(("</function>", CLOSING_TOOL_CALL), tag.end()):
            continue
        args = {}
        for key, raw in PARAMETER_TAG.findall(tag.group(2)):
            try:
                args[key] = json.loads(raw)
            except json.JSONDecodeError:
                args[key] = raw
        found.append((tag.start(), {"name": tag.group(1), "arguments": args}))
    return [call for _, call in sorted(found, key=lambda pair: pair[0])]


def call_closing_thinking(thinking: str) -> dict | None:
    """The call a model wrote as the very end of its thinking, closed with </tool_call>: its answer left
    there instead of in the reply's text. Only the last call before that closing tag counts."""
    stripped = thinking.rstrip()
    if not stripped.endswith(CLOSING_TOOL_CALL):
        return None
    tail = stripped[:-len(CLOSING_TOOL_CALL)][-1500:]
    if "<tool_call>" in tail:
        tail = tail[tail.rindex("<tool_call>"):]
    calls = calls_in_text(tail)
    return calls[-1] if calls else None


def split_thinking(content: str) -> tuple[str, str]:
    """The reply's thinking and its text. Thinking left unclosed (a reply cut by the output limit) stays
    thinking, as does a reply's start up to a </think> with no <think> before it (a chat template that
    opens the thinking in the prompt): a call the model only thought about is not one it made."""
    parts = []
    close, open_ = THINK_CLOSE.search(content), THINK_OPEN.search(content)
    if close and (not open_ or close.start() < open_.start()):
        parts.append(content[:close.start()])
        content = content[close.end():]
    parts += THINK_BLOCK.findall(content)
    content = THINK_BLOCK.sub("", content)
    if unclosed := THINK_OPEN.search(content):
        parts.append(content[unclosed.end():])
        content = content[:unclosed.start()]
    return "\n".join(part.strip() for part in parts if part.strip()), content.strip()


def action_of(call: dict, tools: list[str]) -> tuple[str | None, str | None]:
    """The step-log action for a call ("push hard", "speak Stop!"), or None and an error for the model."""
    name, args = call["name"], call["arguments"] or {}
    if name not in tools:
        return None, f"Error: there is no tool named {name!r}."
    params = PARAMETERS.get(name, {})
    missing = [arg for arg in params if arg not in args]
    if missing:
        return None, f"Error: {name} needs the argument(s): {', '.join(missing)}."
    if name == "select_option":
        number = args["number"]
        if isinstance(number, str) and number.strip().isdigit():
            number = int(number)
        if isinstance(number, float) and number.is_integer():
            number = int(number)
        if isinstance(number, bool) or not isinstance(number, int):
            return None, "Error: number must be an integer."
        return f"select_option {number}", None
    if name in ("push", "speak"):
        key = "force" if name == "push" else "text"
        value = args[key]
        if not isinstance(value, str) or not value.strip():
            return None, f"Error: {key} must be non-empty text."
        return f"{name} {value.strip()}", None
    if name == "finish":
        return "finish", None
    return name, None


# The session

def run_session(settings: Settings, opening_text: str, tools: list[str], session) -> Run:
    """session: a TextSession whose first look, if any, is already made. tools: names the model may call."""
    run, started = Run(), time.monotonic()
    mode = choose_mode(settings)
    if mode == JSON_MODE:
        opening_text = f"{opening_text}\n\n{json_instructions(tools)}"
    messages = [{"role": "user", "content": opening_text}]
    specs = tool_specs(tools)
    turn = 0
    while turn < settings.max_turns:
        turn += 1
        body = request_body(settings, messages, specs if mode == NATIVE else None)
        try:
            reply = chat(settings, body, run)
        except OllamaError as error:
            reason = str(error)
            native_failed = (mode == NATIVE and settings.tool_mode == AUTO
                             and (NO_TOOLS_ERROR.search(reason) or BAD_TOOL_CALL_ERROR.search(reason)))
            if native_failed and turn == 1:
                # Nothing has happened yet: start the conversation again in JSON mode.
                mode = JSON_MODE
                messages = [{"role": "user", "content": f"{opening_text}\n\n{json_instructions(tools)}"}]
                run.switched_to_json_at_turn, turn = 1, 0
                run.events.append({"type": "note", "text": f"native tool calls failed ({reason}); restarted in JSON mode"})
                print(f"  native tool calls failed: restarting in JSON mode ({reason})", flush=True)
                continue
            if native_failed:
                # Mid-session: keep the history and go on in JSON mode, telling the model how to call tools now.
                mode = JSON_MODE
                run.switched_to_json_at_turn, turn = turn, turn - 1
                note = "Your last tool call could not be read. From now on, call tools by writing JSON.\n\n" + json_instructions(tools)
                messages.append({"role": "user", "content": note})
                run.events.append({"type": "note", "text": f"native tool calls failed ({reason}); switched to JSON mode"})
                print(f"  native tool calls failed: switching to JSON mode ({reason})", flush=True)
                continue
            run.stop_reason = f"ollama error: {reason}"
            print(f"  stopped: {reason}", flush=True)
            break
        note_usage(run, reply, settings)
        if reply.get("done_reason") == "length":
            run.replies_cut += 1
            limit = (f"the output limit ({settings.max_reply_tokens} tokens) or the context limit ({settings.num_ctx})")
            run.events.append({"type": "note", "text": f"reply cut at {limit}; {reply.get('eval_count')} tokens generated"})
            print(f"  warning: reply cut at {limit}; {reply.get('eval_count')} tokens generated", flush=True)
        said = reply.get("message", {})
        thinking, text = split_thinking(said.get("content") or "")
        thinking = "\n".join(part for part in (said.get("thinking") or "", thinking) if part)
        if thinking:
            run.events.append({"type": "thinking", "text": thinking})
        if text:
            run.texts.append(text)
            run.events.append({"type": "text", "text": text})
        native_calls = [{"name": c["function"]["name"], "arguments": arguments_of(c["function"].get("arguments"))}
                        for c in said.get("tool_calls") or []]
        # Earlier thinking is not sent back: only the reply's text and its calls stay in the history.
        kept = {"role": "assistant", "content": text}
        if said.get("tool_calls"):
            kept["tool_calls"] = said["tool_calls"]
        messages.append(kept)

        if native_calls:
            run.most_calls_in_a_reply = max(run.most_calls_in_a_reply, len(native_calls))
            if len(native_calls) > 5:
                print(f"  warning: {len(native_calls)} tool calls in one reply", flush=True)
            results = []
            for index, call in enumerate(native_calls):
                if settings.max_calls_per_reply and index >= settings.max_calls_per_reply:
                    run.calls_refused += 1
                    run.events.append({"type": "tool_call", "name": call["name"], "input": call["arguments"], "refused": True})
                    results.append(f"Not carried out: only {settings.max_calls_per_reply} action(s) per reply.")
                else:
                    results.append(carry_out(run, session, call, tools))
            messages += [{"role": "tool", "tool_name": call["name"], "content": result}
                         for call, result in zip(native_calls, results)]
        else:
            written = calls_in_text(text) if (mode == JSON_MODE or settings.accept_text_calls) else []
            if not written and not text and (mode == JSON_MODE or settings.accept_text_calls):
                # A model that never closes its thinking can leave its answer there. Only a call inside an
                # answer box counts: a call merely mentioned while thinking is not one the model made.
                boxed = [call for box in ANSWER_BOX.findall(thinking) for call in calls_in_text(box)]
                closing = call_closing_thinking(thinking)
                if boxed or closing:
                    written = boxed[-1:] or [closing]
                    where = "an answer box inside" if boxed else "a </tool_call> closing"
                    run.calls_from_thinking += 1
                    run.events.append({"type": "note", "text": f"call taken from {where} the thinking"})
            if written:
                if len(written) > 1:
                    run.events.append({"type": "note", "text": f"{len(written)} calls in one reply; only the first was carried out"})
                result = carry_out(run, session, written[0], tools, written_as_text=True)
                messages.append({"role": "user", "content": f"Result of {written[0]['name']}:\n{result}"})
            elif run.nudges_used < settings.nudges and not session.world.finished:
                run.nudges_used += 1
                nudge = ("Reply with one JSON tool call." if mode == JSON_MODE else "Continue by calling one of the tools.")
                run.events.append({"type": "nudge", "text": nudge})
                messages.append({"role": "user", "content": nudge})
            else:
                run.stop_reason = "no tool call"
                break
        print(f"  turn {turn}: {describe_last(run)}", flush=True)
        if session.world.finished:
            run.stop_reason = "finished"
            break
    else:
        run.stop_reason = "turn limit"
    run.mode, run.turns, run.messages = mode, turn, messages
    run.final_text = run.texts[-1] if run.texts else ""
    run.duration_ms = round((time.monotonic() - started) * 1000)
    return run


def stream_chat(settings: Settings, body: dict, run: Run) -> dict:
    """/api/chat streamed, put together into one reply as /api/chat without streaming gives it.
    With max_calls_per_reply set, reading stops once the reply holds that many tool calls (native, or
    written in its text, in JSON mode or with accept_text_calls); closing the connection makes Ollama cancel the rest.
    done_reason is then "enough_calls". A model that repeats its call cannot run on to the limits."""
    url = settings.host.rstrip("/") + "/api/chat"
    if not url.startswith("http"):
        url = "http://" + url
    request = urllib.request.Request(url, data=json.dumps({**body, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
    limit = settings.max_calls_per_reply
    json_mode = "tools" not in body
    thinking, content, calls, last = [], [], [], {}
    deadline = time.monotonic() + settings.reply_timeout_seconds if settings.reply_timeout_seconds else None
    try:
        with urllib.request.urlopen(request, timeout=settings.timeout_seconds) as response:
            for line in response:
                if deadline and time.monotonic() > deadline:
                    # Closing the connection makes Ollama stop generating.
                    raise OllamaError(f"the reply took longer than {settings.reply_timeout_seconds} s")
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise OllamaError(f"Ollama /api/chat answered (while streaming): {chunk['error']}", 500)
                message = chunk.get("message") or {}
                thinking.append(message.get("thinking") or "")
                content.append(message.get("content") or "")
                calls += message.get("tool_calls") or []
                last = chunk
                if chunk.get("done"):
                    break
                written_counts = json_mode or settings.accept_text_calls
                if limit and (len(calls) >= limit
                              or (written_counts and len(calls_in_text(split_thinking("".join(content))[1], complete_only=True)) >= limit)):
                    last = {**chunk, "done_reason": "enough_calls"}
                    break
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise OllamaError(f"Ollama /api/chat answered {error.code}: {detail}", error.code) from error
    except urllib.error.URLError as error:
        raise OllamaError(f"cannot reach Ollama at {settings.host}: {error.reason}") from error
    except (TimeoutError, OSError) as error:
        raise OllamaError(f"no data from Ollama for {settings.timeout_seconds} s: {error}") from error
    if last.get("done_reason") == "enough_calls":
        run.events.append({"type": "note", "text": f"reply stopped after {len(calls) or limit} tool call(s)"})
    message = {"role": "assistant", "content": "".join(content)}
    if "".join(thinking):
        message["thinking"] = "".join(thinking)
    if calls:
        message["tool_calls"] = calls[:limit] if limit else calls
    return {"message": message, "done_reason": last.get("done_reason"),
            "prompt_eval_count": last.get("prompt_eval_count"), "eval_count": last.get("eval_count")}


def chat(settings: Settings, body: dict, run: Run) -> dict:
    """/api/chat, repeated up to settings.retries times when Ollama answers with a server error.
    A model sampling with temperature above 0 may produce a readable reply on another try."""
    for attempt in range(settings.retries + 1):
        try:
            return stream_chat(settings, body, run)
        except OllamaError as error:
            if error.status is None or error.status < 500 or attempt == settings.retries:
                raise
            run.server_errors += 1
            run.events.append({"type": "server_error", "text": str(error)})
            print(f"  server error, trying again ({attempt + 1}/{settings.retries}): {error}", flush=True)
    raise AssertionError("unreachable")


def choose_mode(settings: Settings) -> str:
    if settings.tool_mode != AUTO:
        return settings.tool_mode
    caps = capabilities(settings)
    if caps is None:
        print("  /api/show lists no capabilities: trying native tools", flush=True)
        return NATIVE
    mode = NATIVE if "tools" in caps else JSON_MODE
    print(f"  capabilities {caps}: {mode} mode", flush=True)
    return mode


def request_body(settings: Settings, messages: list[dict], specs: list[dict] | None) -> dict:
    body = {"model": settings.model, "messages": messages, "stream": False}
    if specs:
        body["tools"] = specs
    options = {}
    if settings.num_ctx:
        options["num_ctx"] = settings.num_ctx
    if settings.max_reply_tokens:
        options["num_predict"] = settings.max_reply_tokens
    if settings.temperature is not None:
        options["temperature"] = settings.temperature
    options.update(settings.extra_options)
    if options:
        body["options"] = options
    if settings.think is not None:
        body["think"] = {"true": True, "false": False}.get(settings.think, settings.think)
    if settings.keep_alive is not None:
        body["keep_alive"] = settings.keep_alive
    return body


def arguments_of(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def carry_out(run: Run, session, call: dict, tools: list[str], written_as_text: bool = False) -> str:
    action, error = action_of(call, tools)
    event = {"type": "tool_call", "name": call["name"], "input": call["arguments"],
             **({"written_as_text": True} if written_as_text else {})}
    run.events.append(event)
    if error:
        run.invalid_calls += 1
        run.events.append({"type": "tool_error", "text": error})
        return error
    if action == "finish":
        result = session.finish(str(call["arguments"].get("report", "")))
    else:
        result = session.act(action)
    event["step"] = session.steps_taken
    return result


def note_usage(run: Run, reply: dict, settings: Settings) -> None:
    prompt = reply.get("prompt_eval_count") or 0
    run.prompt_tokens_max = max(run.prompt_tokens_max, prompt)
    run.output_tokens += reply.get("eval_count") or 0
    if settings.num_ctx and prompt >= 0.95 * settings.num_ctx:
        run.context_warnings += 1
        print(f"  warning: prompt of {prompt} tokens is at the context limit ({settings.num_ctx}); "
              "Ollama drops the oldest messages. Raise --num-ctx.", flush=True)


def describe_last(run: Run) -> str:
    for event in reversed(run.events):
        if event["type"] == "tool_call":
            return f"{event['name']} {json.dumps(event['input'], ensure_ascii=False)}"
        if event["type"] in ("nudge", "tool_error"):
            return event["text"]
    return "(no call)"
