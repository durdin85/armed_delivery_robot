"""
One Blender process kept running for a whole session, and the way to talk to it.

Blender is started in the background on in_blender/worker.py. A request and its
reply are each one line of JSON on a socket of their own, so nothing Blender
prints can get mixed up with them; what it prints goes to a log file.

Which Blender is src/paths.py's to say. Before the first one is started, its
version is checked, so that one too old stops with a reason, not halfway.
"""

import functools
import json
import os
import re
import socket
import subprocess
from pathlib import Path

from paths import BLENDER, BLENDER_AT_LEAST, HOME, IN_BLENDER

WORKER_SCRIPT = IN_BLENDER / "worker.py"


@functools.cache
def check_blender() -> None:
    """Stops with a reason if the Blender to use is missing or older than BLENDER_AT_LEAST."""
    wanted = ".".join(map(str, BLENDER_AT_LEAST))
    if not os.access(BLENDER, os.X_OK):
        raise RuntimeError(f"no Blender at {BLENDER}: run setup.sh, or name one with ROBOT_BLENDER")
    first_line = subprocess.run([str(BLENDER), "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    found = re.match(r"Blender (\d+)\.(\d+)", first_line)
    if not found:
        raise RuntimeError(f"{BLENDER} did not say which Blender it is (it said {first_line!r})")
    if tuple(map(int, found.groups())) < BLENDER_AT_LEAST:
        raise RuntimeError(f"{BLENDER} is {first_line.strip()}, and rendering needs Blender {wanted} or newer: "
                           f"let setup.sh download one, or name another with ROBOT_BLENDER")


class BlenderWorker:
    def __init__(self, log_path: Path):
        check_blender()
        ours, theirs = socket.socketpair()
        self.log_path = log_path
        with open(log_path, "w") as log:
            self.process = subprocess.Popen(
                [str(BLENDER), "--background", "--factory-startup", "--disable-autoexec",
                 "--python", str(WORKER_SCRIPT), "--", str(theirs.fileno())],
                pass_fds=[theirs.fileno()], stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "ROBOT_HOME": str(HOME)})
        theirs.close()
        self.channel = ours.makefile("rw")

    def ask(self, request: dict) -> dict:
        """Sends one request and waits for its reply. A failure inside Blender is raised here."""
        try:
            self.channel.write(json.dumps(request) + "\n")
            self.channel.flush()
            line = self.channel.readline()
        except OSError:
            line = ""
        if not line:
            raise RuntimeError(f"Blender has stopped; its output is in {self.log_path}")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"Blender could not {request['do']}:\n{reply['error']}")
        return reply

    def close(self) -> None:
        """Blender leaves by itself when the channel closes; wait for it so none is left behind."""
        self.channel.close()
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def __enter__(self) -> "BlenderWorker":
        return self

    def __exit__(self, *error) -> None:
        self.close()
