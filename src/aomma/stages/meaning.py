"""What each instance is: one VLM question per thing found in 3D, on the views the geometry chose for it.

The instance stage (`stages.instances`) splits a per-venue run's off-shell cells into things but does not say what
they are; its label is the panoptic model's, from one frame's segments, and many instances have none (those found by
geometry alone). Here each instance is shown to the VLM once, however many frames saw it,
on the picture `stages.views` draws: up to two sides of it, outlined. The answer is short and schema-checked: a name
in a few words, a class from a fixed list, and how many separate things the outline holds.

- **The class list** is ARKitScenes' 17 annotated classes, so that the names can be judged against its boxes on dev,
  plus `other` (a thing not on the list; its name says what) and `room` (the outline holds part of the room, not a
  thing: a wall, the floor, a doorway, which the shell did not build). An instance is no thing at all often enough to
  need that answer: on a train kitchen, the wall over a door and a chimney breast the shell left unbuilt were each
  an instance.
- **The count** is there because an instance can be several things of one kind side by side: the instance stage links
  segments by label, and on the 10 train rooms 23 of 88 seen objects were merged, nearly all in runs of kitchen
  fittings (`lab/20261210-train-dense/report.md`). The count says so; it does not split them.
- **Nothing is quoted** into the question: not the panoptic label, nor any earlier answer. Each question stands alone,
  so a reworded answer cannot move a later one, and the VLM's answer can be judged apart from the segmenter's.

An instance no frame sees well enough (`views.MIN_SEEN_CELLS`) is not asked about, and has no meaning.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, get_args

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from aomma.backends.vlm import VLM
from aomma.stages import views as V
from aomma.stages.instances import Instance
from aomma.vlm.ledger import Ledger

MEANING_FILE = "meaning.json"
# How `inventory.ask_parsed` marks a reply that was asked for again.
ASKED_AGAIN = "--- asked again ("

# ARKitScenes' annotated classes, as its annotations spell them, then the two that are not.
ANNOTATED = ("cabinet", "refrigerator", "shelf", "stove", "bed", "sink", "washer", "toilet", "bathtub", "oven",
             "dishwasher", "fireplace", "stool", "chair", "table", "tv_monitor", "sofa")
Kind = Literal["cabinet", "refrigerator", "shelf", "stove", "bed", "sink", "washer", "toilet", "bathtub", "oven",
               "dishwasher", "fireplace", "stool", "chair", "table", "tv_monitor", "sofa", "other", "room"]
assert get_args(Kind) == (*ANNOTATED, "other", "room")
# A name longer than this is a description, not a name.
NAME_CHARS = 40
# More than this in one outline is a reply gone wrong, not a count: the largest merge on the train rooms held 6.
MOST = 30
# Whether an instance is outlined by the pixels it holds in each view (the instance stage's `held.npz`) rather than by
# its masks drawn whole. A mask that touched a thing and spread over the floor stays whole in the thing's record while
# the shell takes the floor's cells: on OfficeA 48% of the outlined pixels land on the shell's cells, 27-68% a venue on
# the ARKitScenes train venues (lab/20261220-officea-walk), so the VLM is shown what the instance does not hold. Off
# until judged at this stage's own bench: it changes what the VLM answers.
OUTLINE_HELD = False

PROMPT = """The picture shows one thing in a room, outlined in magenta. Each panel is a different view of the same \
thing; the outline marks it in every panel. The outline was drawn from a 3D scan and may be rough at the edges.

What is the outlined thing? Reply with JSON only, in this shape:
{{"name": "...", "kind": "...", "count": 1}}

- name: what it is, in one to four words.
- kind: one of {kinds}. Use "other" for any other thing (its name says what it is). Use "room" when the outline \
holds part of the room itself rather than a thing in it: a stretch of wall, floor or ceiling, a doorway or window, a \
beam or column.
- count: how many separate things of that kind the outline holds: 1 for a single thing, more when it takes in \
several separate things side by side. If it takes in things of different kinds, give the kind and count of the \
largest."""

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": NAME_CHARS},
        "kind": {"type": "string", "enum": list(get_args(Kind))},
        "count": {"type": "integer", "minimum": 1, "maximum": MOST},
    },
    "required": ["name", "kind", "count"],
}


class Answer(BaseModel):
    """The VLM's answer about one instance."""

    name: str = Field(min_length=1, max_length=NAME_CHARS)
    kind: Kind
    count: int = Field(ge=1, le=MOST)


def parse(text: str) -> Answer:
    """A reply as an `Answer`, tolerating code fences around the JSON; ValueError when it is not one."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in the reply: {text[:200]!r}")
    return Answer.model_validate(json.loads(match.group()))


@dataclass
class Shown:
    """A view the instance was shown on: the frame, and how many of the instance's cells it sees."""

    frame: str
    seen: int


@dataclass
class Meaning:
    """One instance's meaning: what it was shown on and what the VLM said (`name`, `kind`, `count`; None where it was
    not asked, having no view)."""

    instance: int
    shown: list[Shown]
    name: str | None = None
    kind: str | None = None
    count: int | None = None
    reply: str = ""


@dataclass
class Meanings:
    """A run's meanings, one per instance in `instances.json`'s order."""

    vlm: str
    asks: int  # questions put, asked-again ones included
    meanings: list[Meaning] = field(default_factory=list)

    def write(self, run_dir: Path) -> None:
        (run_dir / MEANING_FILE).write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def read(cls, run_dir: Path) -> "Meanings":
        data = json.loads((run_dir / MEANING_FILE).read_text())
        found = [Meaning(**{**m, "shown": [Shown(**s) for s in m["shown"]]}) for m in data.pop("meanings")]
        return cls(**data, meanings=found)


@dataclass
class Frames:
    """What the pictures are drawn from, per given frame by name: the frame (`capture.GivenFrame`), its panoptic
    segments (one id per pixel), its LiDAR at the segments' size, and its photo at that size."""

    frame: dict
    segments: dict[str, np.ndarray]
    lidar: dict[str, np.ndarray]
    photo: dict[str, Image.Image]
    # Where the instances came from SAM 3.1's masks (`stages.masks`), each frame's masks ((N, H, W) booleans at the
    # segments' size): an instance's segment ids then number these masks, not the panoptic segments.
    masks: dict[str, np.ndarray] | None = None
    # With `OUTLINE_HELD`, each frame's pixels the instances hold ((H, W) instance ids at the masks' size,
    # `instances.held_pixels`), where the instance stage wrote them.
    held: dict[str, np.ndarray] | None = None

    @property
    def size(self) -> dict[str, tuple[int, int]]:
        return {name: (s.shape[1], s.shape[0]) for name, s in self.segments.items()}


def picture_of(instance: Instance, cells: np.ndarray, frames: Frames) -> tuple[list[V.View], bytes | None]:
    """The views chosen for an instance with `cells` (run's world) and the picture drawn from them; None where no
    frame sees it well enough."""
    chosen = V.choose(V.views_of(cells, list(frames.frame.values()), frames.size, frames.lidar))
    if not chosen:
        return [], None
    crops = []
    for view in chosen:
        ids = [s.segment for s in instance.segments if s.frame == view.frame]
        held = frames.held[view.frame] == instance.id if OUTLINE_HELD and frames.held and view.frame in frames.held \
            else None
        if held is not None and held.any():
            mask = held  # where it holds no pixel of the view, its masks are drawn whole, as before
        elif frames.masks is not None and ids:
            mask = frames.masks[view.frame][ids].any(0)
        else:
            mask = V.outline_mask(frames.segments[view.frame], [] if frames.masks is not None else ids, cells,
                                  frames.frame[view.frame], frames.lidar[view.frame])
        crops.append(V.crop(frames.photo[view.frame], mask))
    return chosen, V.picture(crops)


def ask_all(instances: list[Instance], cells_of, frames: Frames, vlm: VLM, vlm_name: str,
            ledger: Ledger) -> Meanings:
    """Each instance's meaning, asked once (and once more where a reply does not parse); `cells_of(id)` gives an
    instance's cells."""
    from aomma.stages.inventory import ask_parsed

    found = Meanings(vlm_name, 0)
    prompt = PROMPT.format(kinds=", ".join(f'"{k}"' for k in get_args(Kind)))
    for instance in instances:
        chosen, image = picture_of(instance, cells_of(instance.id), frames)
        shown = [Shown(v.frame, v.seen) for v in chosen]
        if image is None:
            found.meanings.append(Meaning(instance.id, shown))
            continue
        answer, reply = ask_parsed(vlm, image, prompt, SCHEMA, parse, f"meaning of instance {instance.id}", ledger,
                                   "meaning")
        found.asks += 1 + (ASKED_AGAIN in reply)
        found.meanings.append(Meaning(instance.id, shown, answer.name, answer.kind, answer.count, reply))
    return found

