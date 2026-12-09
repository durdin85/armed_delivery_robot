"""
The scene of one session, built once by the worker and then shown in one state
after another.

It is made of parts that each own their objects: the warehouse, the robot's body
with its arm, the people and their acting, the robot's camera. Every part can do two things:

    show(state)        stand as the world stands at one moment (src/scene_state.py)
    play(shot, clock)  act out a whole replay as keyframes (src/director.py)

A session either shows stills, one per action of the robot, or plays one shot.
Each render is saved as light, for the camera's look to be put on outside
Blender (render_settings.py).
"""

import bpy

from in_blender import render_settings
from in_blender.camera_rig import CameraRig
from in_blender.clock import Clock
from in_blender.observer import Observer
from in_blender.acting import Actors
from in_blender.robot_body import RobotBody
from in_blender.warehouse import Warehouse


class Stage:
    def build(self, layout: dict, settings: dict) -> str:
        """Builds the scene. Returns the device it is rendered on (render_settings.py)."""
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = bpy.context.scene
        device = render_settings.apply(self.scene, settings)
        self.camera = CameraRig(self.scene)
        self.observer = Observer(self.scene)
        # The robot's body comes before the people: someone gripped is posed onto its gripper.
        self.parts = [self.camera, Warehouse(self.scene, layout), RobotBody(self.scene, self.camera.base),
                      Actors(self.scene, layout)]
        self.blurs_motion = settings.get("motion_blur", True)
        if settings.get("quick"):
            render_settings.leave_meshes_coarse(self.scene)
            render_settings.keep_textures_small(self.scene)
            self.camera.motion_steps = 1
        self.filming = False
        return device

    def show(self, state: dict) -> None:
        for part in self.parts:
            part.show(state)

    def prepare(self, shot: dict, fps: int) -> int:
        """Keyframes the whole shot and returns how many frames it has."""
        clock = Clock(fps)
        self.show(shot["start"])
        for part in self.parts:
            part.play(shot, clock)
        self.scene.render.fps = fps
        self.scene.frame_start, self.scene.frame_end = 1, clock.frames_in(shot["seconds"])
        self.filming = True
        return self.scene.frame_end

    def go_to_frame(self, number: int) -> None:
        self.scene.frame_set(number)

    def render(self, path: str, view: dict | None = None) -> None:
        """Renders what the robot's camera sees, or what an observer placed by `view` sees (observer.py)."""
        camera = self.observer.aim(view) if view else self.camera.camera
        # Assigning the scene's camera, even the one it has, makes Cycles prepare every mesh again.
        if self.scene.camera is not camera:
            self.scene.camera = camera
        # Only the robot's own camera has a shutter that smears what moves, and only while a shot
        # plays. A still is one sharp moment, and so is every view from outside.
        self.scene.render.use_motion_blur = self.filming and not view and self.blurs_motion
        render_settings.render_linear(self.scene, path)
