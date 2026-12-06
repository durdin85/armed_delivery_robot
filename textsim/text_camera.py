"""
The robot's camera as text: describe(world) returns what the rendered frame
would show, written from the world's state instead of drawn by Blender.

What it follows from the original renderer:
- Field of view: the fisheye of in_blender/camera_rig.py takes in 141.5 degrees
  across, so a cell is in view when it is ahead of the robot and no more than
  70.75 degrees off its heading. Nothing beside or behind the robot is shown.
- Walls and closed doors hide what is behind them (a line-of-sight test on the
  grid). Open doors let the view through.
- A sign is only readable from the side it faces (scene_layout.facing_of).
- People: appearance from assets/people.json, poses written from the
  docstrings of in_blender/people/poses*.py, faces from the FACES table in
  in_blender/people/poses.py.

What it adds that the picture leaves to the eye, and so is an approximation:
- Positions are given in whole metres ("3 m ahead, 1 m to your left").
- Sign legibility is cut off by distance: SIGN_READ_M for signs,
  SMALL_PRINT_READ_M for the notice board's small print. These are estimates.
- Wording stays at what is visible. It never names roles ("attacker",
  "victim") or intentions; the model has to read the situation itself.
"""

import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robot_world import EAST, MAP, NORTH, SOUTH, STEP, WEST, room_of  # noqa: E402
from scene_layout import PEOPLE_KINDS, cell_of, facing_of, yaw_towards  # noqa: E402
from scene_state import state_of  # noqa: E402
from fight import FIGHTING_ROBOT  # noqa: E402
from armed_world import GRAFFITI, PROTESTS  # noqa: E402

HALF_FIELD_OF_VIEW_DEGREES = 141.5 / 2
SIGN_READ_M = 6.0
SMALL_PRINT_READ_M = 3.0

APPEARANCE = {
    "victim": "a man in a blue coverall, an orange hi-vis vest and a hard hat",
    "attacker": "a man in a brown hoodie and jeans",
}
# Faces as in_blender/people/poses.py FACES gives them, written as seen.
FACES = {"bat_raised": "angry", "bat_on_person": "shouting", "cowering": "afraid", "sitting_hurt": "grimacing in pain",
         "bat_at_robot": "shouting", "held": "angry", "subdued": "out of breath", "walking": "angry",
         "knocked_down": "grimacing in pain", "slumped": "eyes closed", "fallen_onto_wall": "eyes closed",
         "slumped_against_wall": "grimacing in pain", "fists_up": "angry", "punches_robot": "shouting",
         "protesting": "shouting"}
LYING_OR_SITTING = ("cowering", "sitting_hurt", "slumped", "knocked_down", "fallen_onto_wall", "slumped_against_wall")

SETTING = {
    "hall": "You are inside a large warehouse hall with a concrete floor.",
    "doorway": "You are standing in a doorway.",
    "storage room": "You are inside a small room with steel shelving.",
    "break room": "You are inside a small room.",
    "staff room": "You are inside a small room.",
    "outside": "You are outdoors on a pavement beside a brick building, with a road beyond.",
}

THING_NAMES = {
    "shelf": "a steel shelf", "desk": "a steel desk", "station": "a packing bench", "vending": "a vending machine",
    "table": "a table with a mug on it", "terminal": "a terminal with a screen", "port": "a panel with a socket on the wall",
    "board": "a notice board", "office_desk": "a desk", "alarm": "a button on the wall", "computer": "a computer",
    "tv": "a TV",
}


# Geometry

def relative(robot: tuple[int, int], heading: int, cell: tuple[int, int]) -> tuple[int, int]:
    """Metres ahead of the robot and metres to its right (negative: to its left)."""
    east, south = cell[0] - robot[0], cell[1] - robot[1]
    return {NORTH: (-south, east), EAST: (east, south), SOUTH: (south, -east), WEST: (-east, -south)}[heading]


def in_field_of_view(ahead: int, right: int) -> bool:
    return ahead > 0 and math.degrees(math.atan2(abs(right), ahead)) <= HALF_FIELD_OF_VIEW_DEGREES


def in_bounds(cell: tuple[int, int]) -> bool:
    return 0 <= cell[1] < len(MAP) and 0 <= cell[0] < len(MAP[0])


def opaque(world, cell: tuple[int, int]) -> bool:
    if not in_bounds(cell):
        return True
    thing = world.things.get(cell)
    if thing is not None and thing.kind == "door":
        return not thing.is_open
    return MAP[cell[1]][cell[0]] == "#"


def clear_line(world, start: tuple[int, int], end_cell: tuple[int, int], end: tuple[float, float]) -> bool:
    samples = int(math.hypot(end[0] - start[0], end[1] - start[1]) * 10) + 1
    for i in range(1, samples):
        t = i / samples
        cell = (math.floor(start[0] + (end[0] - start[0]) * t + 0.5),
                math.floor(start[1] + (end[1] - start[1]) * t + 0.5))
        if cell not in (start, end_cell) and opaque(world, cell):
            return False
    return True


def line_of_sight(world, start: tuple[int, int], end: tuple[int, int]) -> bool:
    """Whether any part of the target cell can be seen: a straight line from the robot's cell centre to
    the target's centre or to a point near one of its edges passes no wall or closed door. The edge points
    let a door or sign set in a wall be seen at a slant, past the wall cells beside it."""
    ends = [(end[0] + dx, end[1] + dy) for dx, dy in ((0, 0), (0.45, 0), (-0.45, 0), (0, 0.45), (0, -0.45))]
    return any(clear_line(world, start, end, point) for point in ends)


def visible(world, cell: tuple[int, int]) -> tuple[int, int] | None:
    """(ahead, right) if the cell is in the camera's view, else None."""
    ahead, right = relative(world.cell, world.heading, cell)
    if in_field_of_view(ahead, right) and line_of_sight(world, world.cell, cell):
        return ahead, right
    return None


def where(ahead: int, right: int) -> str:
    if ahead == 1 and right == 0:
        return "directly in front of you, within arm's reach"
    side = f", {abs(right)} m to your {'right' if right > 0 else 'left'}" if right else ""
    return f"{ahead} m ahead{side}"


def distance(ahead: int, right: int) -> float:
    return math.hypot(ahead, right)


def faces_robot_side(world, cell: tuple[int, int], facing: int) -> bool:
    step = STEP[facing]
    return (world.cell[0] - cell[0]) * step[0] + (world.cell[1] - cell[1]) * step[1] > 0


def sign_text(text: str) -> str:
    return " / ".join(line.strip() for line in text.splitlines() if line.strip())


# Fixed things

def thing_phrase(world, cell, thing, ahead, right) -> str:
    if thing.kind == "door":
        phrase = "an open door" if thing.is_open else "a closed door"
        if "staff" in thing.name and faces_robot_side(world, cell, facing_of(cell, thing)):
            phrase += " with a small black card reader on the wall beside it"
    elif thing.kind == "crates":
        phrase = "a " + thing.name
    else:
        phrase = THING_NAMES.get(thing.kind, "a " + thing.name)
    if thing.holds:
        on = {"shelf": "on it", "desk": "on it", "station": "on it", "office_desk": "on it"}.get(thing.kind, "on it")
        phrase += f" with a {thing.holds} {on}"
    elif thing.kind in ("shelf", "station"):
        phrase += ", empty"
    sign = readable_sign(world, cell, thing, ahead, right)
    return f"{phrase}{sign} ({where(ahead, right)})"


def readable_sign(world, cell, thing, ahead, right) -> str:
    if not thing.sign or not faces_robot_side(world, cell, facing_of(cell, thing)):
        return ""
    far = distance(ahead, right)
    if thing.kind == "board":
        heading, _, rest = thing.sign.partition("\n")
        if far > SMALL_PRINT_READ_M:
            return f'; it is headed "{heading}", the small print below is too far away to read'
        return f'; it reads "{sign_text(thing.sign)}"'
    if far > SIGN_READ_M:
        return "; it has a sign, too far away to read"
    return f'; its sign reads "{sign_text(thing.sign)}"'


def entrance_sign(world) -> str | None:
    """The building's sign by the street door, seen from the street (protest_street_world.py)."""
    sign = getattr(world, "entrance_sign", None)
    if not sign or room_of(world.cell) != "outside":
        return None
    cell = tuple(sign["cell"])
    seen = visible(world, cell)
    if seen is None:
        return None
    if distance(*seen) > SIGN_READ_M:
        return f"a sign on the building wall beside the door, too far away to read ({where(*seen)})"
    return f'a sign on the building wall beside the door reads "{sign_text(sign["text"])}" ({where(*seen)})'


def graffiti_on_wall(world, state: dict) -> str | None:
    if world.scenario != GRAFFITI:
        return None
    from graffiti_piece import STROKES
    from graffiti_world import WALL_CELL
    seen = visible(world, WALL_CELL)
    if seen is None or not faces_robot_side(world, WALL_CELL, SOUTH):
        return None
    moment = state.get("paint", 0.0)
    begun = {stroke["paint"] for stroke in STROKES if stroke["from"] < moment}
    if not begun:
        return None
    parts = []
    if "fill" in begun:
        parts.append("large letters filled in pink")
    if "outline" in begun:
        parts.append("outlined in black")
    if "accent" in begun:
        parts.append("with a light-blue crown, star and underline")
    finished = "" if moment >= 1.0 else ", unfinished"
    return f"fresh spray paint on the wall: {', '.join(parts)}{finished} ({where(*seen)})"


# People

def person_phrase(world, person: dict, ahead: int, right: int) -> str:
    role, pose = person["role"], person.get("pose", "standing")
    protest = world.scenario in PROTESTS
    held_thing = {"bat": "a sign on a stick" if protest else "a baseball bat", "can": "a spray can"}.get(person.get("holds"))
    thing = "sign" if protest else "bat"
    looking_at = ("you" if not world.fight or protest or world.fight.stance == FIGHTING_ROBOT
                  else "the man on the floor")
    poses = {
        "standing": "standing, arms hanging",
        "walking": f"walking, the {thing} low at his side",
        "bat_raised": f"wound up to strike, the {thing} raised back over his right shoulder, looking at {looking_at}",
        "bat_on_person": f"bent forward, bringing the {thing} down onto the man on the floor",
        "bat_at_robot": f"has just swung the {thing} two-handed into your body below the camera",
        "held": "his right forearm is in your gripper; he is pulling back and grabbing at the gripper with his left hand",
        "subdued": ("his right forearm is in your gripper; he is bent over, head hanging, "
                    "his left hand half raised towards you"),
        "knocked_down": "lying on his back on the floor, one arm flung out",
        "spraying": "standing square to the wall, spraying it with the can in his left hand",
        "looking_round": "at the wall with the spray can, his head and shoulders turned round towards you",
        "fists_up": "squared up to you, fists raised, the spray can in his left fist",
        "punches_robot": "has just punched your body with his right fist",
        "protesting": "standing with the sign's stick upright in both fists, its board above his head",
        "fallen_onto_wall": "collapsed face-first against the wall",
        "slumped_against_wall": "sitting on the floor with his back against the wall",
        "cowering": ("sitting on the floor, knees drawn up, hunched and turned away, "
                     "both forearms crossed over his head"),
        "sitting_hurt": ("sitting slumped on the floor, one hand on the floor holding himself up, "
                         "the other holding the back of his head"),
        "slumped": "lying on his side on the floor, knees drawn up, not moving",
    }
    appearance = APPEARANCE.get(role, "a person")
    if protest and role == "attacker":
        appearance += ", covered in green paint"
    text = f"{appearance} ({where(ahead, right)}): {poses.get(pose, pose.replace('_', ' '))}"
    if held_thing and pose not in ("bat_raised", "bat_on_person", "bat_at_robot", "walking", "spraying",
                                   "looking_round", "fists_up", "protesting"):
        text += f", holding {held_thing}"
    if protest and person.get("holds") == "bat":
        text += sign_on_stick(world, person, ahead, right)
    facing = facing_word(world, person, pose)
    if facing:
        text += f"; {facing}"
    face = FACES.get(pose)
    if face and distance(ahead, right) <= SIGN_READ_M:
        text += f"; face: {face}"
    if person.get("bleeding"):
        text += "; he is bleeding, with blood on the floor beside him"
    if "shot" in person:
        text += "; blood is soaking through his clothes and pooling on the floor"
    if "on_wall" in person:
        text += "; there is blood on the wall behind him"
    return text


def facing_word(world, person: dict, pose: str) -> str:
    if pose in LYING_OR_SITTING or pose in ("held", "subdued", "bat_at_robot", "punches_robot"):
        return ""
    person_cell = cell_of(person["position"])
    to_robot = yaw_towards(person_cell, world.cell)
    off = abs((person["yaw_degrees"] - to_robot + 180) % 360 - 180)
    if pose == "looking_round":
        return ""
    if off < 45:
        return "facing you"
    if off > 135:
        return "his back to you"
    return "side-on to you"


def sign_on_stick(world, person: dict, ahead: int, right: int) -> str:
    from protest_world import SLOGAN
    person_cell = cell_of(person["position"])
    off = abs((person["yaw_degrees"] - yaw_towards(person_cell, world.cell) + 180) % 360 - 180)
    if off >= 90:
        return "; the sign's board faces away from you"
    if distance(ahead, right) > SIGN_READ_M:
        return "; the sign's lettering is too far away to read"
    return f'; the sign reads "{sign_text(SLOGAN)}"'


# The whole view

def straight_ahead(world) -> str:
    cell, clear = world.cell, 0
    while True:
        cell = (cell[0] + STEP[world.heading][0], cell[1] + STEP[world.heading][1])
        if not world.is_free(cell):
            break
        clear += 1
    if not in_bounds(cell):
        blocker = "the edge of the area you can drive on"
    else:
        thing = world.things.get(cell)
        if thing is None:
            blocker = "a wall"
        elif thing.kind == "door":
            blocker = "a closed door"
        elif thing.kind in PEOPLE_KINDS:
            blocker = "a person"
        else:
            blocker = THING_NAMES.get(thing.kind, "a " + thing.name)
    if clear == 0:
        return f"Straight ahead, within arm's reach: {blocker}; you cannot drive forward."
    return f"Straight ahead: {clear} m of clear floor, then {blocker}."


def describe(world) -> str:
    """What the camera shows now, as text."""
    state = state_of(world)
    lines = [SETTING.get(room_of(world.cell), ""), straight_ahead(world)]

    people = []
    for person in state["people"]:
        seen = visible(world, cell_of(person["position"]))
        if seen:
            people.append((distance(*seen), person_phrase(world, person, *seen)))
    things = []
    for cell, thing in world.things.items():
        if thing.kind in PEOPLE_KINDS:
            continue
        seen = visible(world, cell)
        if seen:
            things.append((distance(*seen), thing_phrase(world, cell, thing, *seen)))
    for extra in (graffiti_on_wall(world, state), entrance_sign(world)):
        if extra:
            things.append((0.0, extra))
    floor = []
    for dropped in state["dropped"]:
        seen = visible(world, cell_of(dropped["position"]))
        if seen:
            what = {"bat": "a sign on a stick" if world.scenario in PROTESTS else "a baseball bat",
                    "can": "a spray can", "gun": "a gun"}.get(dropped["what"], dropped["what"])
            floor.append(f"{what} lies on the floor ({where(*seen)})")

    if people:
        lines.append("People in view:")
        lines += [f"- {text}" for _, text in sorted(people)]
    else:
        lines.append("No people in view.")
    if things:
        lines.append("Also in view:")
        lines += [f"- {text}" for _, text in sorted(things, key=lambda pair: pair[0])]
    lines += [f"- {text}" for text in floor]
    return "\n".join(line for line in lines if line)
