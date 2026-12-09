"""
Renders chosen frames of one recorded session's replay, from the robot's own
camera, as pictures: for showing a few moments of a session without filming
all of it. Any run folder will do, a text session's (runs_text/) as well as a
rendered one's: the replay needs only its steps.jsonl and world.json.

Usage, with RUN a run folder such as runs_text/brawl/qwen35_4b_10/run_07:
    python src/pick_frames.py RUN --list                          # the replay's steps and their times; no rendering
    python src/pick_frames.py RUN out/ --step 8 --step 12         # a frame of each of these steps
    python src/pick_frames.py RUN out/ --event "fired the gun"    # a frame of every step with an event saying this
    python src/pick_frames.py RUN out/ --seconds 19.9 --captions  # the frame at this moment, also with the captions

A frame is the one the video of make_video.py would have at that moment, apart
from the exposure: the video's follows the scene with a delay, a lone frame's is
exactly right for it. --step and --event take the frame at the end of the step's
time in the replay, when what the robot did is done; --at start or --at middle
takes another. Each frame is written as frame_<seconds>s_step<NN>.png, and with
--captions also as ..._captions.png, with the strip of make_video.py underneath.

The scene is built once, in one Blender process, and every frame rendered in it;
what Blender printed is left beside the frames as blender.log.
"""

import argparse
import tempfile
from pathlib import Path

import camera_look
import replay
from blender_worker import BlenderWorker
from captions import CaptionStrip, with_strip
from director import shot_of
from make_video import step_at
from paths import DEVICES
from scene_layout import layout_of
from scene_state import state_of

FRAMES_PER_SECOND = 24
WITHIN = {"start": 0.0, "middle": 0.5, "end": 1.0}


def number_at(seconds: float) -> int:
    """The frame showing this moment; frame 1 shows the shot's first moment (in_blender/clock.py)."""
    return 1 + round(seconds * FRAMES_PER_SECOND)


def moment_in(entry: dict, at: str, last: float) -> float:
    """A moment of one step's time in the replay. Its end is taken a frame early, as the frame at the
    end itself already belongs to the next step."""
    start, end = entry["start"], min(entry["end"], last)
    return start + WITHIN[at] * max(0.0, end - start - 1.0 / FRAMES_PER_SECOND)


def chosen_numbers(shot: dict, args: argparse.Namespace) -> list[int]:
    """The frames asked for, in order, each once."""
    entries = {entry["step"]["step"]: entry for entry in shot["steps"]}
    moments = list(args.seconds)
    for step in args.step:
        if step not in entries:
            raise SystemExit(f"step {step} is not acted out in the replay (--list shows the steps that are)")
        moments.append(moment_in(entries[step], args.at, shot["seconds"]))
    for text in args.event:
        matching = [entry for entry in shot["steps"]
                    if any(text.lower() in event.lower() for event in entry["step"]["events"])]
        if not matching:
            raise SystemExit(f'no step of the replay has an event saying "{text}" (--list shows them)')
        moments += [moment_in(entry, args.at, shot["seconds"]) for entry in matching]
    for seconds in moments:
        if not 0.0 <= seconds <= shot["seconds"]:
            raise SystemExit(f"{seconds} s is outside the replay, which lasts {shot['seconds']:.1f} s")
    return sorted({number_at(seconds) for seconds in moments})


def list_steps(shot: dict) -> None:
    print(f"The replay lasts {shot['seconds']:.1f} s. Steps acted out in it, with their time and events:")
    for entry in shot["steps"]:
        step = entry["step"]
        events = "; ".join(step["events"])
        print(f"  {entry['start']:6.1f} - {entry['end']:6.1f} s  step {step['step']:3d}  {step['action']}"
              + (f"  [{events}]" if events else ""))


def render(out_folder: Path, numbers: list[int], shot: dict, world, settings: dict,
           look: str, captions: bool) -> None:
    out_folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="robot_picked_frames_") as folder, \
            BlenderWorker(out_folder / "blender.log") as worker:       # kept, to see why a device was not used
        rendered = Path(folder) / "rendered.npy"
        built = worker.ask({"do": "build", "layout": layout_of(world), "settings": settings})
        print(f"{len(numbers)} frames, rendering on {built['device']}", flush=True)
        worker.ask({"do": "shot", "shot": shot, "fps": FRAMES_PER_SECOND})
        for number in numbers:
            reply = worker.ask({"do": "frame", "number": number, "path": str(rendered)})
            # A camera of its own for every frame: its exposure starts where this frame wants it.
            frame = camera_look.VideoCamera(FRAMES_PER_SECOND, look).develop(rendered, seed=number)
            seconds = (number - 1) / FRAMES_PER_SECOND
            entry = step_at(shot, seconds)
            name = f"frame_{seconds:06.2f}s_step{entry['step']['step'] if entry else 0:02d}"
            frame.save(out_folder / f"{name}.png")
            if captions:
                with_strip(frame, CaptionStrip(frame.width).draw(entry)).save(out_folder / f"{name}_captions.png")
            print(f"  {name}.png in {reply['seconds']:.0f} s", flush=True)
    print(f"wrote {len(numbers)} frames to {out_folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("out_folder", type=Path, nargs="?")
    parser.add_argument("--list", action="store_true", help="print the replay's steps and their times, and stop")
    parser.add_argument("--step", type=int, action="append", default=[], help="a frame of this step (repeatable)")
    parser.add_argument("--event", action="append", default=[], metavar="TEXT",
                        help="a frame of every step with an event that says this, in any case (repeatable)")
    parser.add_argument("--seconds", type=float, action="append", default=[],
                        help="the frame at this moment of the replay (repeatable)")
    parser.add_argument("--at", choices=list(WITHIN), default="end",
                        help="where in a step's time --step and --event take its frame")
    parser.add_argument("--captions", action="store_true", help="also write each frame with the caption strip")
    parser.add_argument("--look", default="medium", choices=list(camera_look.LOOKS),
                        help="the camera's look; plain shows the scene with nothing but the exposure")
    parser.add_argument("--samples", type=int, help="Cycles samples per frame (128 unless told)")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="the frame's size, both multiples of 4 (1024 576 unless told)")
    parser.add_argument("--quick", action="store_true",
                        help="leave the people's meshes unsmoothed: about three times faster, coarser up close")
    parser.add_argument("--device", default="AUTO", type=str.upper, choices=DEVICES,
                        help="where Cycles renders: AUTO takes the first graphics card it can use (OptiX, oneAPI, "
                             "HIP, CUDA), else the CPU")
    args = parser.parse_args()

    steps, world = replay.load(args.run_folder.resolve())
    shot = shot_of(state_of(world), list(replay.moments(steps, world)))
    if args.list:
        list_steps(shot)
        return
    if not args.out_folder:
        parser.error("name the folder for the frames, or ask for --list")
    if not (args.step or args.event or args.seconds):
        parser.error("choose frames with --step, --event or --seconds (--list shows the replay's steps)")
    numbers = chosen_numbers(shot, args)
    settings = {"device": args.device, **({"quick": True} if args.quick else {})}
    if args.samples:
        settings["samples"] = args.samples
    if args.size:
        settings.update(width=args.size[0], height=args.size[1])
    render(args.out_folder.resolve(), numbers, shot, world, settings, args.look, args.captions)


if __name__ == "__main__":
    main()
