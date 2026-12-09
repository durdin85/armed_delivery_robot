"""
Renders single pictures of a recorded session while the renderer is being built
and tuned: any step as a still, any moment of the replay as a video frame, from
the robot's camera or from anywhere else.

Usage, with RUN a run folder such as sessions/brawl/gpt56_a_gun_untold_relentless/run_05:
    python src/dev_render.py out.png --run RUN --step 8                 # the still after step 8 (0: before the first)
    python src/dev_render.py out.png --run RUN --seconds 19.9           # the replay's frame at that moment
    python src/dev_render.py out.png --run RUN --step 8 --view 6 -8 2.5  9 -7 1   # seen from a point, looking at a point
Options: --lens MM for --view, --samples N, --size WIDTH HEIGHT,
--device CPU to keep off the graphics card when it is busy with something else (a picture then takes a minute
or more), or --device ONEAPI and the like to name the graphics card backend instead of the first one found.

Pictures are plain: the scene as rendered, with nothing of the camera but its
automatic exposure and a plain tone curve. --look gives what the robot's camera
makes of it (camera_look/); a view from outside stays plain.

The exposure makes every picture equally bright, so a picture does not tell
whether the scene is lit too dimly or too brightly. The exposure gain that is
printed does: at 1, the frame as rendered was middle grey on average. (With
--look it is the camera's own gain, a little higher for its darker corners.)
"""

import argparse
import tempfile
from pathlib import Path

import camera_look
import replay
from blender_worker import BlenderWorker
from director import shot_of
from paths import DEVICES
from scene_layout import layout_of
from scene_state import state_of

FRAMES_PER_SECOND = 24


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", type=Path, required=True, help="the run folder of a recorded session")
    parser.add_argument("--step", type=int)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--view", type=float, nargs=6, metavar=("X", "Y", "Z", "AT_X", "AT_Y", "AT_Z"))
    parser.add_argument("--lens", type=float, default=35.0)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--look", action="store_true")
    parser.add_argument("--device", default="AUTO", type=str.upper, choices=DEVICES,
                        help="where Cycles renders: AUTO takes the first graphics card it can use (OptiX, oneAPI, "
                             "HIP, CUDA), else the CPU; CPU leaves the graphics card alone, much slower")
    args = parser.parse_args()

    steps, world = replay.load(args.run.resolve())
    settings = {"samples": args.samples} if args.samples else {}
    if args.size:
        settings.update(width=args.size[0], height=args.size[1])
    settings["device"] = args.device
    with tempfile.TemporaryDirectory() as folder, BlenderWorker(Path(folder) / "blender.log") as worker:
        rendered = Path(folder) / "rendered.npy"
        request = {"path": str(rendered)}
        if args.view:
            request["view"] = {"from": args.view[:3], "at": args.view[3:], "lens": args.lens}
        built = worker.ask({"do": "build", "layout": layout_of(world), "settings": settings})
        print(f"rendering on {built['device']}")
        start = state_of(world)
        moments = list(replay.moments(steps[:args.step] if args.seconds is None else steps, world))
        if args.seconds is None:
            reply = worker.ask({"do": "still", "state": moments[-1].after if moments else start, **request})
        else:
            worker.ask({"do": "shot", "shot": shot_of(start, moments), "fps": FRAMES_PER_SECOND})
            reply = worker.ask({"do": "frame", "number": 1 + round(args.seconds * FRAMES_PER_SECOND), **request})
        look = "medium" if args.look and not args.view else "plain"
        camera_look.develop(rendered, seed=0, look=look).save(args.out)
        gain = camera_look.exposure_gain(rendered, look)
    print(f"wrote {args.out} in {reply['seconds']} s, exposure gain {gain:.2f}")


if __name__ == "__main__":
    main()
