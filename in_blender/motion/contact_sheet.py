"""
Contact sheets of a movement on a character's real body, for looking at it
frame by frame: frozen copies of the body side by side, each seen from its
right side (top row) and from the front (row below).

A sheet is laid out in its own scene, in metres: columns along x, rows along z,
looked at along +y by a camera without perspective. Each row of the sheet is
one small Cycles render; the rows are then joined into one picture.

Used by show_clips.py and by whatever else checks the library by eye; nothing
in a session needs it.
"""

import os
from math import radians
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from in_blender import render_settings
from in_blender.motion import keying
from in_blender.motion.pose import Pose
from in_blender.motion.skeleton import Skeleton

COLUMN_WIDTH, ROW_HEIGHT = 1.25, 2.15       # metres of sheet per panel
SHEET_PIXELS = 1024
SAMPLES = 32
LEFT_TINT, RIGHT_TINT, MIDDLE = (0.25, 0.45, 0.85), (0.85, 0.3, 0.25), (0.72, 0.68, 0.62)
BACKGROUND, FLOOR_GREY, INK = (0.9, 0.9, 0.9, 1.0), (0.35, 0.35, 0.37), (0.0, 0.0, 0.0)


class Sheet:
    """The scene a sheet is laid out in, and the character whose copies fill it."""

    def __init__(self, armature: bpy.types.Object, skeleton: Skeleton, tinted: bool = False):
        self.armature, self.skeleton = armature, skeleton
        self.scene = bpy.data.scenes.new("contact sheet")
        self.meshes = [thing for thing in armature.children_recursive if thing.type == "MESH"]
        self.tints = [side_tints(mesh, skeleton) for mesh in self.meshes] if tinted else None
        self.tinted_material = tinted_material() if tinted else None
        # Seen from the character's right, it faces the sheet's right; seen from the front, it faces the viewer.
        to_sheet = Matrix((skeleton.ahead, Vector((0.0, 0.0, 1.0)).cross(skeleton.ahead), (0.0, 0.0, 1.0))).to_4x4()
        self.from_the_side = to_sheet
        self.from_the_front = Matrix.Rotation(radians(-90), 4, "Z") @ to_sheet

    def add_copy(self, pose: Pose, placement: Matrix, extras: list[bpy.types.Object] = ()) -> None:
        """A frozen copy of the character in a pose, and of anything else given, moved by placement."""
        keying.apply(self.armature, self.skeleton, pose)
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for number, thing in enumerate([*self.meshes, *extras]):
            posed = thing.evaluated_get(depsgraph)
            mesh = bpy.data.meshes.new_from_object(posed)
            mesh.transform(placement @ posed.matrix_world)
            if self.tints and number < len(self.meshes):
                mesh.color_attributes.new("side", "FLOAT_COLOR", "POINT").data.foreach_set("color", self.tints[number])
                mesh.materials.clear()
                mesh.materials.append(self.tinted_material)
            self.scene.collection.objects.link(bpy.data.objects.new("copy", mesh))

    def centred(self, pose: Pose, view: Matrix, column: float, row: float) -> Matrix:
        """The placement that stands a pose in a panel, its hips over the panel's middle."""
        under_hips = Vector((pose.hips_position.x, pose.hips_position.y, 0.0))
        return Matrix.Translation((column * COLUMN_WIDTH, 0.0, -row * ROW_HEIGHT)) @ view @ Matrix.Translation(-under_hips)

    def add_floor(self, left: float, right: float, row: float) -> None:
        """A slab seen edge-on: the floor line of one row."""
        mesh = bpy.data.meshes.new("floor")
        corners = [(x, y, z) for x in (left, right) for y in (-1.2, 1.2) for z in (-0.03, 0.0)]
        mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (1, 5, 7, 3), (0, 2, 6, 4)])
        mesh.materials.append(plain_material("sheet floor", FLOOR_GREY))
        floor = bpy.data.objects.new("floor", mesh)
        floor.location = (0.0, 0.0, -row * ROW_HEIGHT)
        self.scene.collection.objects.link(floor)

    def add_label(self, text: str, across: float, up: float, size: float = 0.12) -> None:
        """Writing on the sheet, its lower left corner at that place of the sheet, in metres."""
        curve = bpy.data.curves.new("label", "FONT")
        curve.body, curve.size = text, size
        curve.materials.append(plain_material("sheet ink", INK))
        label = bpy.data.objects.new("label", curve)
        label.location = (across, -1.3, up)
        label.rotation_euler = (radians(90), 0.0, 0.0)
        self.scene.collection.objects.link(label)

    def label_panel(self, text: str, column: float, row: float) -> None:
        """A few words in the top left corner of a panel."""
        self.add_label(text, column * COLUMN_WIDTH - 0.55, -row * ROW_HEIGHT + ROW_HEIGHT - 0.32, size=0.1)

    def render(self, path: str, left: float, right: float, bands: list[tuple[float, float]]) -> None:
        """Renders the sheet between left and right, one picture per band (bottom, top), and joins them."""
        camera = self.light_and_camera(right - left)
        pixels_per_metre = SHEET_PIXELS / (right - left)
        strips = []
        for bottom, top in bands:
            camera.location = ((left + right) / 2, -30.0, (bottom + top) / 2)
            self.scene.render.resolution_y = round((top - bottom) * pixels_per_metre)
            self.scene.render.filepath = f"{path}.band.png"
            bpy.ops.render.render(write_still=True, scene=self.scene.name)
            strips.append(pixels_of(self.scene.render.filepath))
        Path(self.scene.render.filepath).unlink()
        save_pixels(np.concatenate(strips[::-1]), path)       # Blender counts an image's rows from the bottom

    def light_and_camera(self, width: float) -> bpy.types.Object:
        scene = self.scene
        camera = bpy.data.objects.new("sheet camera", bpy.data.cameras.new("sheet camera"))
        camera.data.type, camera.data.sensor_fit, camera.data.ortho_scale = "ORTHO", "HORIZONTAL", width
        camera.data.clip_end = 100.0
        camera.rotation_euler = (radians(90), 0.0, 0.0)
        sun = bpy.data.objects.new("sheet sun", bpy.data.lights.new("sheet sun", "SUN"))
        sun.data.energy, sun.data.angle = 3.0, radians(8)
        sun.rotation_euler = (radians(55), 0.0, radians(-25))
        for thing in (camera, sun):
            scene.collection.objects.link(thing)
        scene.camera = camera
        scene.world = bpy.data.worlds.new("sheet world")
        scene.world.use_nodes = True
        scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = BACKGROUND
        use_cycles(scene)
        return camera


def use_cycles(scene: bpy.types.Scene) -> None:
    """On the device ROBOT_RENDER_DEVICE names (render_settings.DEVICES), OptiX unless it names another."""
    device = render_settings.chosen_device(os.environ.get("ROBOT_RENDER_DEVICE", "OPTIX"))
    if device != "CPU":
        render_settings.use_gpu(device)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU" if device == "CPU" else "GPU"
    scene.cycles.samples = SAMPLES
    render_settings.set_denoiser(scene.cycles, device)
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_percentage = SHEET_PIXELS, 100
    scene.render.image_settings.file_format = "PNG"


def pixels_of(path: str) -> np.ndarray:
    """A picture file as rows of RGBA values, bottom row first."""
    image = bpy.data.images.load(path)
    pixels = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    rows = pixels.reshape(image.size[1], image.size[0], 4)
    bpy.data.images.remove(image)
    return rows


def save_pixels(rows: np.ndarray, path: str) -> None:
    image = bpy.data.images.new("joined sheet", rows.shape[1], rows.shape[0], alpha=True)
    image.pixels.foreach_set(rows.ravel())
    image.filepath_raw, image.file_format = path, "PNG"
    image.save()
    bpy.data.images.remove(image)


def side_tints(mesh_object: bpy.types.Object, skeleton: Skeleton) -> np.ndarray:
    """RGBA per vertex from where the vertex is at rest: blue on the character's left, red on its right,
    so that a flipped or twisted limb shows."""
    points = np.empty(len(mesh_object.data.vertices) * 3)
    mesh_object.data.vertices.foreach_get("co", points)
    to_the_left = np.array(Vector((0.0, 0.0, 1.0)).cross(skeleton.ahead))
    side = np.clip(points.reshape(-1, 3) @ to_the_left / 0.06, -1.0, 1.0)[:, None]
    colour = np.where(side > 0, MIDDLE + side * (np.array(LEFT_TINT) - MIDDLE), MIDDLE - side * (np.array(RIGHT_TINT) - MIDDLE))
    return np.hstack([colour, np.ones((len(colour), 1))]).ravel()


def tinted_material() -> bpy.types.Material:
    material = bpy.data.materials.new("sheet tint")
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    attribute = material.node_tree.nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = "side"
    material.node_tree.links.new(attribute.outputs["Color"], shader.inputs["Base Color"])
    shader.inputs["Roughness"].default_value = 0.7
    return material


def plain_material(name: str, colour: tuple[float, float, float]) -> bpy.types.Material:
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.diffuse_color = (*colour, 1.0)
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*colour, 1.0)
    return material


def side_and_front(sheet: Sheet, poses: list[Pose], labels: list[str], columns: int, title: str,
                   extras: list[bpy.types.Object] = ()) -> list[tuple[float, float]]:
    """Lays the poses out in blocks of two rows, side view over front view, and returns the bands to render."""
    blocks = -(-len(poses) // columns)
    for number, (pose, label) in enumerate(zip(poses, labels)):
        column, block = number % columns, number // columns
        sheet.add_copy(pose, sheet.centred(pose, sheet.from_the_side, column, 2 * block), extras)
        sheet.add_copy(pose, sheet.centred(pose, sheet.from_the_front, column, 2 * block + 1), extras)
        sheet.label_panel(label, column, 2 * block)
    left, right = -COLUMN_WIDTH / 2, (columns - 0.5) * COLUMN_WIDTH
    for row in range(2 * blocks):
        sheet.add_floor(left, right, row)
    sheet.add_label(title, left + 0.08, ROW_HEIGHT + 0.06, size=0.14)
    title_band = [(ROW_HEIGHT - 0.02, ROW_HEIGHT + 0.26)]
    return title_band + [(-row * ROW_HEIGHT - 0.1, -row * ROW_HEIGHT + ROW_HEIGHT - 0.02) for row in range(2 * blocks)]
