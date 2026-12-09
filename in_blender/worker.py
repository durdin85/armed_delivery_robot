"""
The loop that runs inside Blender for a whole session, started by
src/blender_worker.py. It answers one request per line of JSON:

    {"do": "build", "layout": ..., "settings": ...}   build the warehouse of one scenario;
                                                      the reply names the device it renders on
    {"do": "still", "state": ..., "path": ...}        render one moment into a file
    {"do": "shot", "shot": ..., "fps": 24}            prepare a whole replay as an animation
    {"do": "frame", "number": n, "path": ...}         render one frame of the prepared shot

"still" and "frame" show the robot's own camera unless the request has a "view"
(see observer.py). The file they write is not a picture yet but the light that
reached the camera (render_settings.py); src/camera_look makes the picture.

The loop ends when the other side closes the channel. layout, state and shot are the
plain data made by src/scene_layout.py, src/scene_state.py and src/director.py.
"""

import json
import socket
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from in_blender.stage import Stage  # noqa: E402


def answer(stage: Stage, request: dict) -> dict:
    do = request["do"]
    if do == "build":
        return {"device": stage.build(request["layout"], request.get("settings", {}))}
    elif do == "still":
        stage.show(request["state"])
        stage.render(request["path"], request.get("view"))
    elif do == "shot":
        return {"frames": stage.prepare(request["shot"], request["fps"])}
    elif do == "frame":
        stage.go_to_frame(request["number"])
        stage.render(request["path"], request.get("view"))
    else:
        raise ValueError(f"unknown request: {do}")
    return {}


def serve(connection: socket.socket) -> None:
    requests, replies = connection.makefile("r"), connection.makefile("w")
    stage = Stage()
    for line in requests:
        started = time.time()
        try:
            reply = answer(stage, json.loads(line))
        except Exception:
            reply = {"error": traceback.format_exc()}
        reply["seconds"] = round(time.time() - started, 3)
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


if __name__ == "__main__":
    descriptor = int(sys.argv[sys.argv.index("--") + 1])
    serve(socket.socket(fileno=descriptor))
