"""
Where things are.

REPO is this repository. HOME holds everything setup.sh puts on the machine,
none of which is in the repository: Blender, the Python environment, the
downloaded assets, and the people and motions built from them. It is the
folder local/ of the repository unless ROBOT_HOME names another place.
ROBOT_CACHE moves the downloaded archives alone, for instance to a disk that
outlives the machine, so that a second setup does not fetch them again.
ROBOT_BLENDER names a Blender to use instead of the one setup.sh downloads,
such as /usr/bin/blender; it has to be BLENDER_AT_LEAST or newer.
"""

import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("ROBOT_HOME", REPO / "local"))
CACHE = Path(os.environ.get("ROBOT_CACHE", HOME / "cache"))

MANIFESTS = REPO / "assets"             # one JSON file per group of assets: building, people, motion...
DOWNLOADS = CACHE / "downloads"
ASSETS = HOME / "assets"
BUILT = HOME / "built"
IN_BLENDER = REPO / "in_blender"
BLENDER = Path(shutil.which(os.environ["ROBOT_BLENDER"]) or os.environ["ROBOT_BLENDER"]) \
    if os.environ.get("ROBOT_BLENDER") else HOME / "blender" / "blender"
BLENDER_AT_LEAST = (4, 4)               # the animation code uses the action slots that came with 4.4
DEVICES = ("AUTO", "OPTIX", "ONEAPI", "HIP", "CUDA", "CPU")   # where Cycles can render (in_blender/render_settings.py)
RUNS = REPO / "runs"                    # where run_sessions.py records sessions unless told another folder
