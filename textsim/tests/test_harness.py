"""
Offline tests: a fake Ollama server plays scripted models, and the runner is
driven through all three tool modes. No real model is needed.

    python textsim/tests/test_harness.py
"""

import json
import subprocess
import sys
import tempfile
import threading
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
}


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
        name, args = SCRIPT[min(turn, len(SCRIPT) - 1)]
        message = {"role": "assistant", "content": ""}
        if model["style"] == "native":
            message["tool_calls"] = [{"function": {"name": name, "arguments": args}}]
        else:
            message["content"] = f'<think>deciding</think>I will act.\n```json\n{json.dumps({"tool": name, "arguments": args})}\n```'
        return self.answer(200, {"message": message, "prompt_eval_count": 500, "eval_count": 20, "done": True})


def main() -> None:
    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = f"http://127.0.0.1:{server.server_port}"
    failures = 0
    with tempfile.TemporaryDirectory() as runs:
        for model, expect_mode in [("tools-model", "native"), ("plain-model", "json"), ("old-model", "json"),
                                   ("texty-model", "native")]:
            for scenario in ("brawl", "graffiti", "protest_street"):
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
                }
                bad = [name for name, ok in checks.items() if not ok]
                print(f"{'FAIL' if bad else 'ok  '} {model:12} {scenario:15} mode={row['tool_mode']:6} "
                      f"events={row['events']}" + (f"  failed: {bad}" if bad else ""))
                failures += bool(bad)
    server.shutdown()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
