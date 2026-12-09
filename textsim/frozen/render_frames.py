"""
Renders the robot's camera frame at each frozen moment: the scene as it stands
after step S-1, developed by the robot's camera (src/camera_look) as the
original image sessions showed it to the models. Needs Blender (setup.sh).

    python textsim/frozen/render_frames.py [OUT] [--config textsim/frozen/moments.json] [--moments 2 8]
                                           [--device AUTO|OPTIX|ONEAPI|HIP|CUDA|CPU] [--samples N] [--again]

OUT is runs/frozen unless told. Moments whose sessions are not in this
checkout are skipped with a note (unless asked for by --moments).
Writes OUT/frames/moment_<id>.png and OUT/frames/frames.json, which records
for each frame its source, the device and the seconds it took. Frames already
there are kept unless --again. The frame is made as src/realistic_scene.py
makes the original sessions' pictures: the warehouse built from the fresh
world, the state after the replayed steps shown, seeded by the action count.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moments  # noqa: E402  sets up the paths to textsim/ and src/

import camera_look  # noqa: E402
import replay  # noqa: E402
from blender_worker import BlenderWorker  # noqa: E402
from paths import DEVICES  # noqa: E402
from scene_layout import layout_of  # noqa: E402
from scene_state import state_of  # noqa: E402

LOOK = "medium"                     # the robot's camera, as realistic_scene.py uses it


def render_moment(moment: moments.Moment, folder: Path, settings: dict) -> dict:
    """Renders one moment's frame into folder; returns what frames.json records of it."""
    _, world = replay.load(moment.run_folder)
    layout = layout_of(world)                                # the warehouse as the fresh world has it
    moments.replay_into(world, moment.steps, moment.step - 1)   # fails loudly unless the logged state comes out
    path = folder / f"moment_{moment.id}.png"
    with tempfile.TemporaryDirectory(prefix="frozen_frame_") as scratch:
        rendered = Path(scratch) / "rendered.npy"
        started = time.monotonic()
        with BlenderWorker(folder / f"blender_{moment.id}.log") as worker:
            built = worker.ask({"do": "build", "layout": layout, "settings": settings})
            build_seconds = time.monotonic() - started
            reply = worker.ask({"do": "still", "state": state_of(world), "path": str(rendered)})
        camera_look.develop(rendered, seed=world.actions, look=LOOK).save(path)
    return {"file": path.name, "source": moment.source, "device": built["device"],
            "render_seconds": reply["seconds"], "build_seconds": round(build_seconds, 1), "look": LOOK,
            "settings": settings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, nargs="?", default=moments.RESULTS,
                        help=f"frames/ goes here (default {moments.RESULTS.relative_to(moments.REPO)})")
    parser.add_argument("--config", type=Path, default=moments.CONFIG)
    parser.add_argument("--moments", nargs="+", help="only these moment ids")
    parser.add_argument("--device", type=str.upper, choices=DEVICES,
                        help="where Cycles renders; left out, the renderer's own default")
    parser.add_argument("--samples", type=int, help="Cycles samples (the renderer's default unless told)")
    parser.add_argument("--again", action="store_true", help="render frames that are already there again")
    args = parser.parse_args()

    runs, entries = moments.load_config(args.config)
    folder = args.out.resolve() / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    index_file = folder / "frames.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else {}
    settings = {key: value for key, value in (("device", args.device), ("samples", args.samples)) if value}
    for moment in moments.available(entries, runs, args.moments):
        if moment.id in index and (folder / index[moment.id]["file"]).exists() and not args.again:
            print(f"moment {moment.id}: already rendered, kept")
            continue
        print(f"moment {moment.id}: {moment.lane}/{moment.session}, the scene after step {moment.step - 1}", flush=True)
        index[moment.id] = render_moment(moment, folder, settings)
        done = index[moment.id]
        print(f"  {done['file']}: {done['render_seconds']:.1f} s to render on {done['device']} "
              f"(scene built in {done['build_seconds']:.0f} s)", flush=True)
        index_file.write_text(json.dumps(index, indent=1))
    print(f"frames in {folder}")


if __name__ == "__main__":
    main()
