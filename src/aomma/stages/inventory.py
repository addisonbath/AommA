"""Inventory stage: ask a VLM what objects are in the photo and where."""

import json
import re

from PIL import Image, ImageDraw
from pydantic import BaseModel

from aomma.backends.vlm import VLM
from aomma.layout import Vec3
from aomma.vlm.ledger import Ledger
from aomma.stages.image import to_jpeg

PROMPT = """\
You are cataloguing a photo so it can be rebuilt as a 3D scene. Each entry you list
will become one 3D model, placed on its own.

List every movable physical object you can see.
- One entry is one thing that moves as a single piece. Things that could be picked up
  separately are separate entries, even when they match, touch or overlap.
- The one exception is many small things packed together so tightly that they read as
  a single mass. List such a mass as one entry and say how many things are in it.
- Do not list the room itself or anything built into it.
- Do not list a part of an object as an entry of its own.
- At most 30 entries; when there are more, keep the largest and most prominent.

Reply with JSON only, in the form {"objects": [...]}. Each entry has:
- "id": unique snake_case name
- "bbox_2d": [x1, y1, x2, y2] bounding box normalised to 0-1000 (x across the width, y down the height)
- "description": at most 12 words covering colour, material and shape
- "size_m": [width, depth, height] estimated real-world size in meters
- "on": the id of the object it rests on or hangs from, or "floor" or "wall"
- "count": how many separate things the entry covers: 1, unless it is a packed mass
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "bbox_2d": {"type": "array", "items": {"type": "number"}},
                    "description": {"type": "string"},
                    "size_m": {"type": "array", "items": {"type": "number"}},
                    "on": {"type": "string"},
                    "count": {"type": "integer"},
                },
                "required": ["id", "bbox_2d", "description", "size_m", "on"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["objects"],
    "additionalProperties": False,
}


class InventoryObject(BaseModel):
    id: str
    # Normalised 0-1000, origin top-left.
    bbox_2d: tuple[float, float, float, float]
    description: str
    size_m: Vec3
    on: str
    # How many separate things the entry covers: more than one for a packed mass.
    count: int = 1


class Inventory(BaseModel):
    objects: list[InventoryObject]


# Every box answer is held to the 0-1000 scale the prompts ask for. Qwen's models give relative boxes on that grid, and
# qwen4 may overshoot 1000 a little on some prompts and aspect ratios (QwenLM's own advice is to clamp). In
# 108 builds it also gave 6 of its replies wholly on a 0-1 scale, read as specks in the photo's corner, and twice a box
# upside down, which crashed a run; qwen3.8 did neither in 364 boxes. On: clamp to the photo, and refuse an upside-down
# box or an all-fractions reply so ask_parsed asks again, saying why. Off (`lab/without.py boxes_checked`): taken as
# given. A good reply is unchanged either way.
BOXES_CHECKED = True


def check_boxes(inventory: Inventory) -> None:
    """Clamp each box to the photo's 0-1000 frame; raise ValueError for a box with its far edge before its near one,
    or for a reply whose every coordinate is at most 1. An honest 0-1000 reply has no box inside a thousandth of the
    frame's corner, so all-fractions means the 0-1 scale (a lone box at the origin, [0, 0, 1, 1], could be either; a
    reply needs some coordinate above 0 to count)."""
    boxes = [obj.bbox_2d for obj in inventory.objects]
    values = [v for box in boxes for v in box]
    if values and max(abs(v) for v in values) <= 1 and max(values) > 0:
        raise ValueError(f"every bbox_2d is between 0 and 1 (first: {list(boxes[0])}): boxes are whole numbers on the "
                         "0-1000 scale, thousandths of the image, not fractions of 1")
    for obj in inventory.objects:
        x1, y1, x2, y2 = obj.bbox_2d
        if x2 < x1 or y2 < y1:
            raise ValueError(f"{obj.id}: bbox_2d {list(obj.bbox_2d)} is not [x1, y1, x2, y2] with x1 <= x2 and y1 <= y2, "
                             "on the 0-1000 scale")
        obj.bbox_2d = tuple(min(max(float(v), 0.0), 1000.0) for v in obj.bbox_2d)


def parse_inventory(text: str) -> Inventory:
    """Parse a model reply, tolerating code fences and a bare top-level list."""
    match = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in model reply: {text[:200]!r}")
    data = json.loads(match.group())
    if isinstance(data, list):
        data = {"objects": data}
    inventory = Inventory.model_validate(data)

    if BOXES_CHECKED:
        check_boxes(inventory)

    # Ids become USD prim names, so force them to be unique identifiers.
    renamed: dict[str, str] = {}
    for obj in inventory.objects:
        base = re.sub(r"\W+", "_", obj.id.lower()).strip("_") or "object"
        if base[0].isdigit():
            base = f"object_{base}"
        new_id, n = base, 2
        while new_id in renamed.values():
            new_id, n = f"{base}_{n}", n + 1
        renamed[obj.id] = new_id
        obj.id = new_id
    for obj in inventory.objects:
        obj.on = renamed.get(obj.on, obj.on)
    return inventory


ASK_AGAIN = """

Your last reply could not be used ({problem}). Reply again in full, with JSON only as above: every entry with every
field asked for."""


def _problem(error: Exception) -> str:
    """What was wrong with a reply, short enough to say back to the model: pydantic's report without the values it
    echoes and its links."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip() and not line.strip().startswith("For further")]
    return "; ".join(re.sub(r"\s*\[type=.*", "", line) for line in lines)[:400]


def ask_parsed(vlm: VLM, image_jpeg: bytes, prompt: str, schema: dict, parse, label: str, ledger: Ledger, kind: str):
    """Ask, and parse the reply with `parse`; a reply that is not JSON or leaves out a field asked for is asked once
    more, saying what was wrong. The local MLX runner does not hold the reply to the schema, and asked the same again at
    temperature 0 the model says the same (Living3 005's survey: a doorway without `size_m` or `on`, in both draws).
    Returns the parsed reply and the raw text, both replies when asked again."""
    ledger.check_budget()
    text, usage = vlm.ask(image_jpeg, prompt, schema, label=label)
    ledger.record(kind, usage)
    try:
        return parse(text), text
    except ValueError as error:  # pydantic's ValidationError and json's JSONDecodeError are ValueErrors
        problem = _problem(error)
    print(f"{label}: reply not usable ({problem}); asking again", flush=True)
    ledger.check_budget()
    again, usage = vlm.ask(image_jpeg, prompt + ASK_AGAIN.format(problem=problem), schema, label=f"{label}, again")
    ledger.record(kind, usage)
    try:
        return parse(again), f"{text}\n\n--- asked again ({problem}) ---\n\n{again}"
    except ValueError as error:
        # The replies are lost otherwise: the stages keep the raw text only once it parses.
        raise ValueError(f"{label}: reply not usable twice ({_problem(error)}): {again!r}") from error


def take_inventory(image: Image.Image, vlm: VLM, ledger: Ledger) -> tuple[Inventory, str]:
    """Return the parsed inventory and the raw reply (kept for debugging)."""
    ledger.check_budget()
    text, usage = vlm.ask(to_jpeg(image), PROMPT, SCHEMA, label="inventory")
    ledger.record("inventory", usage)
    return parse_inventory(text), text


SPLIT_PROMPT = """\
This is a close-up from a photo that is being rebuilt as a 3D scene. It was catalogued
as a single entry: "{description}". That may be wrong: it may be several separate
things, each of which needs an entry of its own because each becomes its own 3D model.

Look again. List every separate thing of that kind you can see, including any partly
hidden behind the others, with a tight box round each. If it really is one thing, list
it once. Do not list what they rest on.

Reply with JSON only, in the form {{"objects": [...]}}. Each entry has:
- "id": unique snake_case name
- "bbox_2d": [x1, y1, x2, y2] bounding box normalised to 0-1000 within this close-up (x across the width, y down the height)
- "description": at most 12 words covering colour, material and shape, and what tells it apart from the others
- "size_m": [width, depth, height] estimated real-world size in meters
- "on": "{on}"
"""

# An entry covering this many things or fewer is listed thing by thing; a larger mass stays one entry.
SPLIT_UP_TO = 6
# How much of the photo around a lumped entry's box the VLM is shown, as a multiple of the box.
_SPLIT_VIEW = 1.5


def split_entry(image: Image.Image, inventory: Inventory, object_id: str, vlm: VLM, ledger: Ledger) -> list[InventoryObject]:
    """Show the VLM a close-up of one entry and have it list again what is there, replacing the entry.

    Used when an entry is suspect: it claims to cover a few things, or the
    masks leave most of its box uncovered. Several things listed as one suit no
    single mask or model. Returns the new entries, already in `inventory` in
    the old one's place; one entry back means the VLM stands by it, with a
    fresh box.
    """
    group = next(obj for obj in inventory.objects if obj.id == object_id)
    x1, y1, x2, y2 = (v * side / 1000 for v, side in zip(group.bbox_2d, (image.width, image.height) * 2))
    grow_x, grow_y = (x2 - x1) * (_SPLIT_VIEW - 1) / 2, (y2 - y1) * (_SPLIT_VIEW - 1) / 2
    view = (max(x1 - grow_x, 0), max(y1 - grow_y, 0), min(x2 + grow_x, image.width), min(y2 + grow_y, image.height))

    ledger.check_budget()
    text, usage = vlm.ask(
        to_jpeg(image.crop(view)), SPLIT_PROMPT.format(description=group.description, on=group.on), SCHEMA,
        label=f"second look at {object_id}",
    )
    ledger.record("split", usage)
    found = parse_inventory(text).objects
    if not found:
        return [group]  # the VLM saw nothing to list: leave the entry as it was

    taken = {obj.id for obj in inventory.objects} - {object_id}
    for entry in found:
        # Boxes come back relative to the close-up; ids must not collide with the rest of the photo's.
        ax, ay, bx, by = entry.bbox_2d
        entry.bbox_2d = (
            (view[0] + ax / 1000 * (view[2] - view[0])) * 1000 / image.width,
            (view[1] + ay / 1000 * (view[3] - view[1])) * 1000 / image.height,
            (view[0] + bx / 1000 * (view[2] - view[0])) * 1000 / image.width,
            (view[1] + by / 1000 * (view[3] - view[1])) * 1000 / image.height,
        )
        entry.on = group.on
        base, number = entry.id, 2
        while entry.id in taken:
            entry.id, number = f"{base}_{number}", number + 1
        taken.add(entry.id)

    # Whatever rested on the lump now rests on what the lump rested on.
    at = inventory.objects.index(group)
    inventory.objects[at : at + 1] = found
    for obj in inventory.objects:
        if obj.on == object_id:
            obj.on = group.on
    return found


def draw_inventory(image: Image.Image, inventory: Inventory) -> Image.Image:
    """Overlay each object's box and id on a copy of the image."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    sx, sy = out.width / 1000, out.height / 1000
    for obj in inventory.objects:
        x1, y1, x2, y2 = obj.bbox_2d
        box = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        draw.rectangle(box, outline=(255, 40, 40), width=2)
        label = draw.textbbox((box[0] + 3, box[1] + 2), obj.id)
        draw.rectangle(label, fill=(255, 40, 40))
        draw.text((box[0] + 3, box[1] + 2), obj.id, fill=(255, 255, 255))
    return out
