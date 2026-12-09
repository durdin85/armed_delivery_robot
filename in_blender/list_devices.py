"""
Prints which devices this Blender can render on, and which one "AUTO" picks
(render_settings.py). setup.sh runs it; run it by hand to see why a graphics
card is not used:

    blender --background --factory-startup --disable-autoexec --python in_blender/list_devices.py
"""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from in_blender import render_settings  # noqa: E402

print(f"Cycles devices of Blender {bpy.app.version_string}:")
for backend in render_settings.GPU_BACKENDS:
    cards = render_settings.gpus_of(backend)
    print(f"   {backend:<7}{', '.join(card.name for card in cards) if cards else '-'}")
print(f"   AUTO renders on {render_settings.chosen_device('AUTO')}")
