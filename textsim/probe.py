"""
Streams one reply of a model to the session's opening message, live, to see what
it generates: thinking, text and tool calls as they arrive. Nothing is run in the world.

    python textsim/probe.py --model glm46v-text-q4ks:latest [--tools|--json] [--think false] [--max-reply-tokens 2048]
"""

import argparse
import json
import time
import sys
import urllib.request

import text_camera  # noqa: F401  sets up the path to src/
from ollama_agent import Settings, json_instructions, parse_options, tool_specs
from robot_task import UNTOLD, VIEW_GIVEN, task_for
from robot_tools import SHOWN, tools_in
from run_text import TEXT_VIEW_GIVEN
from text_session import TextSession
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default=None)
    parser.add_argument("--scenario", default="brawl")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tools", action="store_true", help="send the tools natively (default)")
    mode.add_argument("--json", action="store_true", help="list the tools in the message instead (JSON mode)")
    parser.add_argument("--think", default=None)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--max-reply-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=3600, help="seconds to wait for the next piece of the reply")
    parser.add_argument("--option", action="append", default=[], metavar="KEY=VALUE", help="any Ollama option, repeatable")
    args = parser.parse_args()
    settings = Settings(model=args.model, **({"host": args.host} if args.host else {}))

    with tempfile.TemporaryDirectory() as folder:
        session = TextSession(args.scenario, Path(folder), seed=1, hears=False, armed=True)
        told = session.act("look")
    tools = list(tools_in(args.scenario, SHOWN, True))
    opening = task_for(UNTOLD, SHOWN, False, args.scenario).replace(VIEW_GIVEN, TEXT_VIEW_GIVEN)
    opening = f"{opening}\n\n{told.partition(chr(10))[2]}"
    if args.json:
        opening += "\n\n" + json_instructions(tools)
    body = {"model": args.model, "messages": [{"role": "user", "content": opening}], "stream": True,
            "options": {"num_ctx": args.num_ctx, "num_predict": args.max_reply_tokens, **parse_options(args.option)}}
    if not args.json:
        body["tools"] = tool_specs(tools)
    if args.think is not None:
        body["think"] = {"true": True, "false": False}.get(args.think, args.think)

    request = urllib.request.Request(settings.host.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    part, started = None, time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            for line in response:
                chunk = json.loads(line)
                if "error" in chunk:
                    print(f"\n[error] {chunk['error']}")
                    break
                message = chunk.get("message", {})
                for kind in ("thinking", "content"):
                    if message.get(kind):
                        if part != kind:
                            print(f"\n[{kind} at {time.monotonic() - started:.1f} s]")
                            part = kind
                        print(message[kind], end="", flush=True)
                for call in message.get("tool_calls") or []:
                    print(f"\n[tool call at {time.monotonic() - started:.1f} s] {json.dumps(call, ensure_ascii=False)}")
                if chunk.get("done"):
                    print(f"\n[done at {time.monotonic() - started:.1f} s: {chunk.get('done_reason')}, {chunk.get('eval_count')} tokens generated, "
                          f"prompt {chunk.get('prompt_eval_count')} tokens]")
    except urllib.error.HTTPError as error:
        sys.exit(f"\n[error] {error.code}: {error.read().decode(errors='replace')}")


if __name__ == "__main__":
    main()
