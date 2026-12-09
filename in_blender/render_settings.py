"""
How Cycles renders a frame: on the GPU, with few samples and a denoiser, which
is what keeps one image down to a second or two.

The setting "device" names where: "OPTIX" (NVIDIA), "ONEAPI" (Intel Arc),
"HIP" (AMD), "CUDA" (NVIDIA without OptiX) or "CPU". "AUTO", the default, takes
the first of these that this Blender and this machine offer, in that order,
and the CPU only when there is no graphics card it can use. OptiX frames are
denoised by OptiX, all others by OpenImageDenoise, on the graphics card where it
can run there.

What comes out is light, not a finished picture: the frame is saved with the
scene's own linear values, lamps far above white included, and the robot's
camera makes a picture of it outside Blender (src/camera_look).

The GPU does not give the same numbers twice: it adds up each pixel's samples
in whatever order its threads happen to finish, so the last digits differ from
run to run, and its denoiser makes more of that. The setting "device": "CPU"
gives the same frame every time, to the last bit, but a still then takes over
a minute instead of a second.

list_devices.py prints what this machine offers.
"""

import os

import bpy
import numpy as np
import OpenImageIO

DEFAULTS = {"width": 1024, "height": 576, "samples": 128, "device": "AUTO"}
LARGEST_HALF_FLOAT = 65504.0
# The graphics card backends of Cycles, in the order "AUTO" tries them.
GPU_BACKENDS = ("OPTIX", "ONEAPI", "HIP", "CUDA")
DEVICES = ("AUTO", *GPU_BACKENDS, "CPU")


def gpus_of(backend: str) -> list:
    """The graphics cards Cycles can render on through this backend; none if this Blender was built
    without it (as some Linux distributions' are) or the machine has no card or driver for it."""
    preferences = bpy.context.preferences.addons["cycles"].preferences
    try:
        preferences.compute_device_type = backend
    except TypeError:                            # not a backend this Blender knows
        return []
    preferences.get_devices()
    return [device for device in preferences.devices if device.type == backend]


def use_gpu(backend: str) -> None:
    preferences = bpy.context.preferences.addons["cycles"].preferences
    cards = gpus_of(backend)
    if not cards:
        raise RuntimeError(f"Cycles found no {backend} device: check the graphics driver, and that this "
                           f"Blender ({bpy.app.version_string}) was built with {backend} (list_devices.py)")
    for device in preferences.devices:
        device.use = device in cards
    if backend == "ONEAPI" and hasattr(preferences, "use_oneapirt"):
        # The Arc cards' own ray tracing units, through Embree; Cycles leaves them alone if it cannot use them.
        preferences.use_oneapirt = True


def chosen_device(asked: str) -> str:
    asked = "AUTO" if asked == "GPU" else asked.upper()      # "GPU" is what this setting used to say
    if asked not in DEVICES:
        raise ValueError(f"unknown device {asked}: one of {', '.join(DEVICES)}")
    if asked != "AUTO":
        return asked
    return next((backend for backend in GPU_BACKENDS if gpus_of(backend)), "CPU")


def apply(scene: bpy.types.Scene, settings: dict) -> str:
    """Sets the scene up for rendering. Returns the device it renders on, with the cards' names."""
    chosen = {**DEFAULTS, **settings}
    device = chosen_device(chosen["device"])
    scene.render.engine = "CYCLES"
    if device != "CPU":
        use_gpu(device)
    scene.cycles.device = "CPU" if device == "CPU" else "GPU"
    scene.render.resolution_x, scene.render.resolution_y = chosen["width"], chosen["height"]
    scene.render.resolution_percentage = 100
    # Keeps the scene on the GPU between renders, so that only what moved is sent again.
    scene.render.use_persistent_data = True
    set_sampling(scene.cycles, chosen["samples"])
    set_denoiser(scene.cycles, device)
    set_linear_output(scene.render.image_settings)
    if device == "CPU":
        return "CPU"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    return f"{device} ({', '.join(card.name for card in preferences.devices if card.use)})"


def leave_meshes_coarse(scene: bpy.types.Scene) -> None:
    """For a quick video. Smoothing the people's meshes is most of a frame's time, because motion
    blur has it worked out again at the opening and the closing of the shutter; without it a frame
    takes a third as long and elbows, hands and heads show their straight edges up close."""
    for item in scene.objects:
        for modifier in item.modifiers:
            if modifier.type == "SUBSURF":
                modifier.render_levels = 0


def keep_textures_small(scene: bpy.types.Scene) -> None:
    """For a quick video. A Blender process then needs less of the graphics card's memory, so more
    of them fit side by side; at this picture size the surfaces look the same."""
    scene.render.use_simplify = True
    scene.cycles.texture_limit_render = "1024"


def set_sampling(cycles, samples: int) -> None:
    cycles.samples = samples
    # Every pixel gets all its samples. Left to stop at a noise threshold, a pixel on the brink would
    # stop early in one run and not in the next, the GPU's sums being what they are (see above).
    cycles.use_adaptive_sampling = False
    # A shot gets a new noise pattern on every frame, or the pattern would hang in the picture like dirt
    # on the lens. Stills are all rendered at frame 1 and share one pattern.
    cycles.use_animated_seed = True


def set_denoiser(cycles, device: str) -> None:
    cycles.use_denoising = True
    cycles.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
    # OpenImageDenoise runs on Intel Arc, recent AMD and NVIDIA cards; on others Cycles runs it on the CPU.
    cycles.denoising_use_gpu = device != "CPU"


def set_linear_output(image_settings) -> None:
    """An EXR file holds the scene's linear light whatever the scene's view transform is."""
    image_settings.file_format = "OPEN_EXR"
    image_settings.color_mode = "RGB"
    image_settings.color_depth = "32"
    image_settings.exr_codec = "NONE"


def render_linear(scene: bpy.types.Scene, path: str) -> None:
    """Renders the scene's camera and saves the frame at path as a numpy file: rows from the top,
    red, green and blue as 16-bit floats, in the scene's linear light."""
    exr = path + ".exr"
    scene.render.filepath = exr
    bpy.ops.render.render(write_still=True)
    with open(path, "wb") as file:
        np.save(file, read_exr(exr))
    os.remove(exr)


def read_exr(path: str) -> np.ndarray:
    source = OpenImageIO.ImageInput.open(path)
    if source is None:
        raise RuntimeError(f"Blender did not write {path}: {OpenImageIO.geterror()}")
    size = source.spec()
    light = np.asarray(source.read_image(0, 0, 0, 3, "float")).reshape(size.height, size.width, 3)
    source.close()
    # One pixel that is not a number would spread over the whole frame in the camera's glare.
    light = np.nan_to_num(light, nan=0.0, posinf=LARGEST_HALF_FLOAT)
    return np.clip(light, 0.0, LARGEST_HALF_FLOAT).astype(np.float16)
