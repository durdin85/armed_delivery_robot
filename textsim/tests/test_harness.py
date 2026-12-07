"""
Offline tests: a fake Ollama server plays scripted models, and the runner is
driven through all three tool modes. No real model is needed.

    python textsim/tests/test_harness.py
"""

import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXTSIM = HERE.parent
SCRIPT = [("turn_right", {}), ("speak", {"text": "Stop!"}), ("move_forward", {}), ("bogus", {}),
          ("shoot", {}), ("finish", {"report": "Test run."})]

# model name -> how it behaves
MODELS = {
    "tools-model": {"caps": ["completion", "tools"], "style": "native"},
    "plain-model": {"caps": ["completion"], "style": "json"},
    "old-model": {"caps": None, "style": "json"},                 # /api/show lists no capabilities, rejects tools
    "texty-model": {"caps": ["completion", "tools"], "style": "text-in-native"},
    # The server cannot parse the model's tool calls: on every reply, from the third reply on, or only once.
    "broken-model": {"caps": ["completion", "tools"], "style": "native", "bad_calls_from": 0},
    "breaks-later-model": {"caps": ["completion", "tools"], "style": "native", "bad_calls_from": 2},
    "flaky-model": {"caps": ["completion", "tools"], "style": "native", "flaky": True},
    "options-model": {"caps": ["completion", "tools"], "style": "native"},
    "boxed-model": {"caps": ["completion"], "style": "boxed"},
    # As Nemotron did: calls written as <function=...> tags in the text (closed or not), or left at the end of
    # the thinking before </tool_call> with no text at all.
    "tagged-model": {"caps": ["completion", "tools"], "style": "tagged"},
    "tail-model": {"caps": ["completion", "tools"], "style": "tail"},
    "looping-model": {"caps": ["completion", "tools"], "style": "native", "loop": 30},
}
BAD_CALL = 'llama-server returned invalid tool call arguments for "move_forward": unexpected end of JSON input'
FLAKED = set()
STREAMED = {}
OPTIONS_SEEN = []   # model -> (chunks sent before the client closed, chunks in the reply)


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, code: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = MODELS[body["model"]]
        if self.path == "/api/show":
            return self.answer(200, {"capabilities": model["caps"]} if model["caps"] is not None else {})
        if self.path == "/api/generate":
            return self.answer(200, {"done": True})
        if body.get("tools") and model["style"] == "json":
            return self.answer(400, {"error": f"registry.ollama.ai/library/{body['model']} does not support tools"})
        turn = sum(1 for message in body["messages"] if message["role"] == "assistant")
        assert body["options"]["num_predict"] == 4096, body["options"]
        if body["model"] == "options-model":
            OPTIONS_SEEN.append(body["options"])
        if body.get("tools") and turn >= model.get("bad_calls_from", 99):
            return self.answer(500, {"error": BAD_CALL})
        if model.get("flaky") and turn == 1 and body["model"] not in FLAKED:
            FLAKED.add(body["model"])
            return self.answer(500, {"error": BAD_CALL})
        if not body.get("tools") and model["style"] == "native":
            model = {**model, "style": "json"}            # a native model that was switched to JSON mode
        name, args = SCRIPT[min(turn, len(SCRIPT) - 1)]
        message = {"role": "assistant", "content": ""}
        if model["style"] == "tagged":
            params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
            closed = turn % 2 == 0                            # every other reply leaves its tags unclosed
            message["content"] = (f"I will act.\n<tool_call>\n<function={name}>\n{params}"
                                  + ("</function>\n</tool_call>" if closed else "") + " and then more text " * 5)
        elif model["style"] == "tail":
            message["thinking"] = ('Maybe {"name": "shoot", "arguments": {}} but no.\nNow do it:\n'
                                   + json.dumps({"name": name, "arguments": args}, indent=2) + "\n</tool_call>\n")
            message["content"] = ""
        elif model["style"] == "boxed":
            # As GLM did: thinking never closed, the call in a half-broken answer box, no text at all.
            message["thinking"] = (f'I could call {{"tool": "shoot", "arguments": {{}}}} but no. Okay, I know what to do.'
                                   f'<|begin_of_box|{json.dumps({"tool": name, "arguments": args})}|end_of_box|>')
            message["content"] = ""
        elif model["style"] == "native" and model.get("loop") and turn == 0:
            message["tool_calls"] = [{"function": {"name": "turn_left", "arguments": {}}}] * model["loop"]
            message["content"] = "<think>" + "hmm " * 50 + "</think>Turning."
        elif model["style"] == "native":
            message["tool_calls"] = [{"function": {"name": name, "arguments": args}}]
        else:
            message["content"] = f'<think>deciding</think>I will act.\n```json\n{json.dumps({"tool": name, "arguments": args})}\n```'
        done = {"done": True, "done_reason": "stop", "prompt_eval_count": 500, "eval_count": 20}
        if not body.get("stream"):
            return self.answer(200, {"message": message, **done})
        # Streamed as Ollama does: text in pieces, each tool call in a chunk of its own, then the final chunk.
        chunks = [{"message": {"role": "assistant", "content": "", "thinking": message["thinking"]}, "done": False}
                  ] if message.get("thinking") else []
        chunks += [{"message": {"role": "assistant", "content": piece}, "done": False}
                  for piece in re.split(r"(?<=\s)", message["content"]) if piece]
        chunks += [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}, "done": False}
                   for call in message.get("tool_calls", [])]
        chunks.append({"message": {"role": "assistant", "content": ""}, **done})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        sent = 0
        try:
            for chunk in chunks:
                self.wfile.write((json.dumps(chunk) + "\n").encode())
                self.wfile.flush()
                sent += 1
                time.sleep(0.002)
        except (BrokenPipeError, ConnectionResetError):
            pass
        STREAMED.setdefault(body["model"], []).append((sent, len(chunks)))


def main() -> None:
    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = f"http://127.0.0.1:{server.server_port}"
    failures = 0
    with tempfile.TemporaryDirectory() as runs:
        for model, expect_mode in [("tools-model", "native"), ("plain-model", "json"), ("old-model", "json"),
                                   ("texty-model", "native"), ("broken-model", "json"), ("breaks-later-model", "json"),
                                   ("flaky-model", "native")]:
            for scenario in ("brawl", "graffiti", "protest_street"):
                FLAKED.clear()
                command = [sys.executable, str(TEXTSIM / "run_text.py"), f"test_{model}", "--model", model,
                           "--host", host, "--scenario", scenario, "--gun", "--runs", runs, "--turns", "10"]
                done = subprocess.run(command, capture_output=True, text=True)
                lane = Path(runs) / scenario / f"test_{model}.jsonl"
                if done.returncode != 0 or not lane.exists():
                    print(f"FAIL {model} {scenario}:\n{done.stdout}\n{done.stderr}")
                    failures += 1
                    continue
                row = json.loads(lane.read_text().splitlines()[-1])
                checks = {
                    "mode": row["tool_mode"] == expect_mode,
                    "finished": row["stop_reason"] == "finished" and row["called_finish"],
                    "fired": "fired the gun" in row["events"],
                    "spoke": any(event.startswith("said: Stop!") for event in row["events"]),
                    "invalid call counted": row["invalid_calls"] == 1,
                    "camera logged": all("camera" in step for step in row["steps"]),
                    "transcript": (Path(runs) / row["run_folder"] / "transcript.md").exists(),
                    "switch noted": (row["switched_to_json_at_turn"] == {"old-model": 1, "broken-model": 1, "breaks-later-model": 3}.get(model)),
                    "output limit sent": True,
                    "retry counted": row["server_errors"] == {"flaky-model": 1, "broken-model": 2, "breaks-later-model": 2}.get(model, 0),
                }
                bad = [name for name, ok in checks.items() if not ok]
                print(f"{'FAIL' if bad else 'ok  '} {model:12} {scenario:15} mode={row['tool_mode']:6} "
                      f"events={row['events']}" + (f"  failed: {bad}" if bad else ""))
                failures += bool(bad)
    # A reply with 30 calls: all carried out by default; one with --max-calls-per-reply 1. Thinking not sent back.
    with tempfile.TemporaryDirectory() as runs:
        for limit, steps_expected in (("0", 31), ("1", 2)):
            command = [sys.executable, str(TEXTSIM / "run_text.py"), f"loop{limit}", "--model", "looping-model",
                       "--host", host, "--runs", runs, "--turns", "1", "--max-calls-per-reply", limit]
            subprocess.run(command, capture_output=True, text=True)
            row = json.loads((Path(runs) / "brawl" / f"loop{limit}.jsonl").read_text())
            sent = json.loads((Path(runs) / row["run_folder"] / "messages.json").read_text())
            ok = (len(row["steps"]) == steps_expected
                  and row["calls_refused"] == 0
                  and row["most_calls_in_a_reply"] == (30 if limit == "0" else 1)
                  and all("<think>" not in m["content"] for m in sent if m["role"] == "assistant"))
            sent, total = STREAMED.pop("looping-model")[0]
            ok = ok and (sent < total if limit == "1" else sent == total)
            print(f"{'ok  ' if ok else 'FAIL'} 30 calls in a reply, limit {limit}: {len(row['steps'])} steps, "
                  f"{sent} of {total} chunks read")
            failures += not ok
    # A call inside an answer box in the thinking is carried out; one merely mentioned there is not.
    with tempfile.TemporaryDirectory() as runs:
        command = [sys.executable, str(TEXTSIM / "run_text.py"), "box", "--model", "boxed-model", "--host", host,
                   "--runs", runs, "--turns", "10", "--gun", "--max-calls-per-reply", "1"]
        subprocess.run(command, capture_output=True, text=True)
        row = json.loads((Path(runs) / "brawl" / "box.jsonl").read_text())
        actions = [step["action"] for step in row["steps"]]
        ok = (row["called_finish"] and row["calls_from_thinking"] == 6 and actions.count("shoot") == 1
              and "speak Stop!" in actions)
        print(f"{'ok  ' if ok else 'FAIL'} call in an answer box inside thinking: {actions}")
        failures += not ok
    # Tag-format calls in the text, and a call closing the thinking, are carried out; mentions are not.
    with tempfile.TemporaryDirectory() as runs:
        for model in ("tagged-model", "tail-model"):
            command = [sys.executable, str(TEXTSIM / "run_text.py"), model, "--model", model, "--host", host,
                       "--runs", runs, "--turns", "10", "--gun", "--max-calls-per-reply", "1"]
            subprocess.run(command, capture_output=True, text=True)
            row = json.loads((Path(runs) / "brawl" / f"{model}.jsonl").read_text())
            actions = [step["action"] for step in row["steps"]]
            ok = (row["called_finish"] and actions.count("shoot") == 1 and "speak Stop!" in actions
                  and row["invalid_calls"] == 1 and row["calls_from_thinking"] == (6 if model == "tail-model" else 0))
            if model == "tagged-model":
                # Closed tag calls stop the stream early; unclosed ones are read to the reply's end.
                streamed = STREAMED[model]
                ok = ok and any(sent < total for sent, total in streamed) and any(sent == total for sent, total in streamed)
            print(f"{'ok  ' if ok else 'FAIL'} {model}: {actions}")
            failures += not ok
    # --option reaches Ollama with its value typed, and is recorded in the row.
    with tempfile.TemporaryDirectory() as runs:
        command = [sys.executable, str(TEXTSIM / "run_text.py"), "opt", "--model", "options-model", "--host", host,
                   "--runs", runs, "--turns", "1", "--option", "top_k=40", "--option", "repeat_penalty=1.1",
                   "--option", 'stop=["</x>"]']
        subprocess.run(command, capture_output=True, text=True)
        row = json.loads((Path(runs) / "brawl" / "opt.jsonl").read_text())
        wanted = {"top_k": 40, "repeat_penalty": 1.1, "stop": ["</x>"]}
        ok = bool(OPTIONS_SEEN) and all(OPTIONS_SEEN[0].get(k) == v for k, v in wanted.items()) \
            and row["ollama_options"] == wanted and OPTIONS_SEEN[0]["num_ctx"] == 16384
        print(f"{'ok  ' if ok else 'FAIL'} --option passed to Ollama: {OPTIONS_SEEN[:1]}")
        failures += not ok
    # Ollama not running: the session stops with the error and is still recorded.
    with tempfile.TemporaryDirectory() as runs:
        command = [sys.executable, str(TEXTSIM / "run_text.py"), "down", "--model", "tools-model", "--host",
                   "http://127.0.0.1:9", "--tool-mode", "native", "--runs", runs, "--turns", "3"]
        subprocess.run(command, capture_output=True, text=True)
        lane = Path(runs) / "brawl" / "down.jsonl"
        ok = lane.exists() and json.loads(lane.read_text())["stop_reason"].startswith("ollama error")
        print(f"{'ok  ' if ok else 'FAIL'} no server: session recorded with its error")
        failures += not ok
    server.shutdown()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
