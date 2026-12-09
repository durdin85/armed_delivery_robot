"""
Replays one recorded session as a realistic video from the robot's own camera,
with the camera and the people moving continuously between the logged steps.

Usage:
    python src/make_video.py sessions/brawl/gpt56_a_gun_untold_relentless/run_05 out/run_05 [--draft]
Writes into the output folder:
    replay.mp4, replay.webm   the camera view with a strip of captions underneath
    replay_clean.mp4          the camera view alone, nothing written on it
    replay.wav                the sound the three of them have

Several Blender processes render the frames side by side, each frame as the
light that reached the camera. The frames are then developed one after another,
in order, into what the camera would have recorded (camera_look/), and encoded
as a body camera's recorder would. The sound is what the robot's microphone
would have recorded (sound/); --silent leaves it out. Needs ffmpeg.
"""

import argparse
import queue
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

from PIL import Image

import camera_look
import replay
import sound
from blender_worker import BlenderWorker
from camera_look.file import h264
from captions import STRIP_HEIGHT, CaptionStrip, with_strip
from director import shot_of
from paths import DEVICES
from scene_layout import layout_of
from scene_state import state_of

FRAMES_PER_SECOND = 24
# A draft is for seeing what a session did, soon: half the frames, half the samples of a quick
# video, no motion blur, and half the width and height, enlarged again so that it plays at the same size.
DRAFT_FRAMES_PER_SECOND = 12
DRAFT = {"quick": True, "samples": 32, "width": 512, "height": 288, "motion_blur": False}
DRAFT_ENLARGED = 2
WEBM = ["-pix_fmt", "yuv420p", "-vcodec", "libvpx", "-b:v", "4M"]       # what VS Code plays


class Renderers:
    """Several Blender processes with the same shot prepared, rendering its frames side by side."""

    def __init__(self, layout: dict, shot: dict, folder: Path, count: int, settings: dict, fps: int):
        self.folder = folder
        self.pool = ThreadPoolExecutor(count)
        self.workers = [BlenderWorker(folder / f"blender_{lane}.log") for lane in range(count)]
        self.idle = queue.SimpleQueue()

        def prepare(worker: BlenderWorker) -> None:
            built = worker.ask({"do": "build", "layout": layout, "settings": settings})
            print(f"  {worker.log_path.stem} renders on {built['device']}", flush=True)
            worker.ask({"do": "shot", "shot": shot, "fps": fps})
            self.idle.put(worker)

        list(self.pool.map(prepare, self.workers))

    def frames(self, numbers: range) -> Iterator[Path]:
        """The files of these frames, in order, each as soon as it is there. The rendering runs ahead
        of whoever takes them, on as many frames at a time as there are processes."""
        return self.pool.map(self.render, numbers)

    def render(self, number: int) -> Path:
        path = self.folder / f"frame_{number:05d}.npy"
        worker = self.idle.get()
        try:
            worker.ask({"do": "frame", "number": number, "path": str(path)})
        finally:
            self.idle.put(worker)
        return path

    def __enter__(self) -> "Renderers":
        return self

    def __exit__(self, *error) -> None:
        self.pool.shutdown(cancel_futures=True)
        for worker in self.workers:
            worker.close()


class Videos:
    """The three files of a replay, each written by an ffmpeg of its own."""

    def __init__(self, out_folder: Path, width: int, height: int, fps: int):
        tall = height + STRIP_HEIGHT
        self.strip = CaptionStrip(width)
        self.clean = encoder(out_folder / "replay_clean.mp4", h264(width, height, fps), width, height, fps)
        self.captioned = [encoder(out_folder / "replay.mp4", h264(width, tall, fps), width, tall, fps),
                          encoder(out_folder / "replay.webm", WEBM, width, tall, fps)]

    def add(self, frame: Image.Image, step_entry: dict | None) -> None:
        self.clean.stdin.write(frame.tobytes())
        picture = with_strip(frame, self.strip.draw(step_entry)).tobytes()
        for output in self.captioned:
            output.stdin.write(picture)

    def close(self) -> None:
        for output in [self.clean, *self.captioned]:
            output.stdin.close()
            if output.wait() != 0:
                raise RuntimeError(f"ffmpeg failed: {' '.join(output.args)}")


def encoder(path: Path, codec: list[str], width: int, height: int, fps: int) -> subprocess.Popen:
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-", *codec, str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def step_at(shot: dict, seconds: float) -> dict | None:
    """The shot's entry for the recorded step going on at that moment: the last one once all are
    over, None before the first."""
    begun = [entry for entry in shot["steps"] if entry["start"] <= seconds]
    return begun[-1] if begun else None


def encode(shot: dict, numbers: range, rendered: Iterator[Path], out_folder: Path, look: str, fps: int,
           enlarged: int) -> None:
    """Develops the frames in order, as their files arrive, and writes them to the three videos."""
    camera = camera_look.VideoCamera(fps, look)
    videos, started = None, time.time()
    for done, (number, path) in enumerate(zip(numbers, rendered), start=1):
        frame = camera.develop(path, seed=number)
        path.unlink()
        if enlarged > 1:
            frame = frame.resize((frame.width * enlarged, frame.height * enlarged), Image.Resampling.BICUBIC)
        videos = videos or Videos(out_folder, *frame.size, fps)
        videos.add(frame, step_at(shot, (number - 1) / fps))
        if done % fps == 0:
            print(f"  {done} of {len(numbers)} frames, {time.time() - started:.0f} s", flush=True)
    videos.close()


def film(run_folder: Path, out_folder: Path, workers: int, first: float, until: float | None,
         settings: dict, look: str, fps: int = FRAMES_PER_SECOND, enlarged: int = 1, silent: bool = False) -> None:
    steps, world = replay.load(run_folder)
    layout, start = layout_of(world), state_of(world)
    shot = shot_of(start, list(replay.moments(steps, world)))
    last = min(shot["seconds"], until or shot["seconds"])
    numbers = range(1 + round(first * fps), round(last * fps) + 1)
    if not numbers:
        raise ValueError(f"nothing to film from {first} s to {last:.1f} s of the replay")
    out_folder.mkdir(parents=True, exist_ok=True)
    print(f"{len(steps)} steps, {shot['seconds']:.0f} s, {len(numbers)} frames, {workers} Blender processes")
    with tempfile.TemporaryDirectory(prefix="robot_realistic_video_") as folder:
        with Renderers(layout, shot, Path(folder), workers, settings, fps) as renderers:
            encode(shot, numbers, renderers.frames(numbers), out_folder, look, fps, enlarged)
    if not silent:
        # Frame 1 shows the shot's first moment, and each frame is there for one frame's time.
        sound.give_sound(out_folder, shot, layout["map"], first=(numbers[0] - 1) / fps, until=numbers[-1] / fps)
    print(f"wrote replay.mp4, replay.webm and replay_clean.mp4 to {out_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("out_folder", type=Path)
    parser.add_argument("--workers", type=int, default=3, help="Blender processes rendering at once")
    parser.add_argument("--from", type=float, default=0.0, dest="first", metavar="SECONDS",
                        help="start at this moment of the replay instead of its beginning")
    parser.add_argument("--until", type=float, help="stop after this many seconds of the replay, for a quick look")
    parser.add_argument("--samples", type=int, help="Cycles samples per frame, fewer for a faster, rougher video")
    parser.add_argument("--quick", action="store_true",
                        help="leave the people's meshes unsmoothed: about three times faster, coarser up close")
    parser.add_argument("--draft", action="store_true",
                        help="a rough video several times sooner: 12 frames a second, few samples, no motion "
                             "blur, half the size enlarged again")
    parser.add_argument("--look", default="medium", choices=list(camera_look.LOOKS),
                        help="the camera's look; plain shows the scene with nothing but the exposure")
    parser.add_argument("--silent", action="store_true", help="leave the videos without sound")
    parser.add_argument("--device", default="AUTO", type=str.upper, choices=DEVICES,
                        help="where Cycles renders: AUTO takes the first graphics card it can use (OptiX, oneAPI, "
                             "HIP, CUDA), else the CPU; CPU leaves the graphics card alone, much slower")
    args = parser.parse_args()
    settings = dict(DRAFT) if args.draft else {"quick": True} if args.quick else {}
    if args.samples:
        settings["samples"] = args.samples
    settings["device"] = args.device
    film(args.run_folder.resolve(), args.out_folder.resolve(), args.workers, args.first, args.until,
         settings, args.look, *((DRAFT_FRAMES_PER_SECOND, DRAFT_ENLARGED) if args.draft else ()), silent=args.silent)
