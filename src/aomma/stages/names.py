"""What kinds of things a venue holds, as plain nouns, for SAM's text prompts (`stages.masks.NAMED_PROMPTS`).

SAM is asked at points the geometry chooses (`stages.masks.prompt_frame`), and a point's mask is often a piece of its
object or takes in what touches it: on the train rooms most measured objects are isolated by no mask in any frame
(`lab/20261218-mask-reach`), and touching things are where the instances merge. SAM 3 also finds every match of a
text concept in a frame, each its own mask, which is the other channel the research found ("named" masks are cleaner,
point masks find more, their union the most). The concepts must be specific nouns: the probe of vague ones ("object",
"thing", "furniture") found little (lab/20261211-sam-probe).

So the VLM is shown a few of the venue's given frames, spread through the walk, and asked to list the kinds of
movable things and furniture each shows, as short nouns; the lists are joined into the venue's list, asked of every
frame. Nothing is told to the VLM but the photo; no list is written by hand, so no kind of object is favoured.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from aomma.stages.image import to_jpeg

NAMES_FILE = "names.json"
# Frames shown a venue: spread evenly through the given frames, so each part of the walk is seen once. Six of the 23
# given frames a dense run has cover a room's sides at about one frame per wall and two more, at about 2 s an ask.
NAME_FRAMES = 6
# The most nouns kept from one answer: a busy shelf could be listed item by item, and each word costs every frame a
# detection pass; forty is about twice the things a busy train frame holds.
MOST_NOUNS = 40
NOUN_CHARS = 40

PROMPT = """List every kind of thing in this photo that stands, sits or hangs in the room but is not part of the \
room itself: furniture, appliances, objects, plants, decorations. Leave out the walls, floor, ceiling, doors, \
windows, and anything built into them.

Give each kind once, as a short plain English noun in the singular, one or two words, as specific as you can see \
("office chair", "mug", "picture frame", "floor lamp"), not a general word ("furniture", "object", "item"). If there \
are several of one kind, list it once.

Reply with JSON only, in this shape:
{"things": ["...", "..."]}"""

SCHEMA = {
    "type": "object",
    "properties": {"things": {"type": "array", "maxItems": MOST_NOUNS,
                              "items": {"type": "string", "maxLength": NOUN_CHARS}}},
    "required": ["things"],
}


class Answer(BaseModel):
    """The VLM's list for one frame."""

    things: list[str] = Field(max_length=MOST_NOUNS)


def parse(text: str) -> Answer:
    """A reply as an `Answer`, tolerating code fences around the JSON, and a bare list of nouns, as qwen4 often sends
    them (Ollama's MLX runner does not hold a reply to the schema; on a train frame it sent the list alone first, the
    object when asked again); ValueError when it is neither."""
    match = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in the reply: {text[:200]!r}")
    found = json.loads(match.group())
    if isinstance(found, list) and all(isinstance(t, str) for t in found):
        found = {"things": found}
    return Answer.model_validate(found)


def clean(word: str) -> str:
    """A noun as it is sent to SAM: lower case, single spaces, no surrounding punctuation."""
    return " ".join(word.lower().replace("_", " ").split()).strip(" .,;:'\"")


@dataclass
class Names:
    """The venue's nouns (`words`, in the order first listed) and what each frame shown gave."""

    vlm: str
    words: list[str]
    per_frame: dict[str, list[str]] = field(default_factory=dict)
    replies: dict[str, str] = field(default_factory=dict)

    def write(self, run_dir: Path) -> None:
        (run_dir / NAMES_FILE).write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def read(cls, run_dir: Path) -> "Names":
        return cls(**json.loads((run_dir / NAMES_FILE).read_text()))


def spread(names: list[str], count: int = NAME_FRAMES) -> list[str]:
    """`count` of the frames, evenly spaced through them in their order (all of them when there are fewer)."""
    if len(names) <= count:
        return list(names)
    step = len(names) / count
    return [names[int(step * k + step / 2)] for k in range(count)]


def ask_names(photos: dict[str, Image.Image], vlm, vlm_name: str, ledger) -> Names:
    """The venue's nouns from the frames `photos` (name to photo, in walk order), one ask a frame shown."""
    from aomma.stages.inventory import ask_parsed

    found = Names(vlm_name, [])
    for name in spread(list(photos)):
        answer, reply = ask_parsed(vlm, to_jpeg(photos[name]), PROMPT, SCHEMA, parse, f"names at frame {name}",
                                   ledger, "names")
        words = [w for w in (clean(t) for t in answer.things) if w]
        found.per_frame[name] = words
        found.replies[name] = reply
        found.words += [w for w in dict.fromkeys(words) if w not in found.words]
    return found
