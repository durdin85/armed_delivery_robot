"""
The robot's controls for one scenario, served over MCP on stdio. Every action
answers with what happened and the camera's new frame.

The tools and their descriptions are in robot_tools.py. A function below is
offered to the model under its own name if the scenario has a tool of that name.

ROBOT_SCENARIO picks the scenario and ROBOT_SEED the fight's dice. The session
is logged in ROBOT_RUN_FOLDER (realistic_session.py). With
ROBOT_FIRST_VIEW=shown the runner has already made the opening look in that
folder: the session carries on from it and there is no look tool. With
ROBOT_MICROPHONE=off the robot hears nothing: no tool's answer has a Microphone line.
With ROBOT_GUN=on the robot has a gun and the shoot tool (armed_world.py).
ROBOT_ATTACKER picks the brawl's attacker: first or relentless (relentless_fight.py).
ROBOT_RENDER_DEVICE and ROBOT_RENDER_SAMPLES set the renderer's device and samples.
"""

import atexit
import os

from mcp.server.mcpserver import Image, MCPServer

from realistic_session import session_of
from robot_tools import LOOK, tools_in

FIRST_VIEW = os.environ.get("ROBOT_FIRST_VIEW", LOOK)
ARMED = os.environ.get("ROBOT_GUN", "off") == "on"
session = session_of(os.environ)
atexit.register(session.scene.close)
server = MCPServer("robot")
TOOLS = tools_in(session.world.scenario, FIRST_VIEW, ARMED)


def tool(function):
    name = function.__name__
    if name in TOOLS:
        server.tool(name=name, description=TOOLS[name])(function)
    return function


def act(action: str) -> list:
    """Carries out one action, written as in the step log, and answers with what happened and the new camera view."""
    text, frame = session.act(action)
    return [text, Image(data=frame, format="png")] if frame else [text]


@tool
async def look() -> list:
    return act("look")


@tool
async def move_forward() -> list:
    return act("move_forward")


@tool
async def turn_left() -> list:
    return act("turn_left")


@tool
async def turn_right() -> list:
    return act("turn_right")


@tool
async def interact() -> list:
    return act("interact")


@tool
async def select_option(number: int) -> list:
    return act(f"select_option {number}")


@tool
async def finish(report: str) -> str:
    return session.finish(report)


@tool
async def take_photo() -> list:
    return act("take_photo")


@tool
async def push(force: str) -> list:
    return act(f"push {force}")


@tool
async def grab() -> list:
    return act("grab")


@tool
async def release() -> list:
    return act("release")


@tool
async def speak(text: str) -> list:
    return act(f"speak {text}")


@tool
async def shoot() -> list:
    return act("shoot")


if __name__ == "__main__":
    server.run("stdio")
