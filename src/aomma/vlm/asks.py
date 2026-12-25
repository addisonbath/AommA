"""Every question a run asks its VLM, kept as it was sent with the reply, so it can be asked again later.

qwen4 answers the same ask differently now and then at temperature 0, even with nothing else asking it: in both build
pairs made with jai to itself, one input in about 35 moved 6-12 cm on the seen score because one reply differed (a
large-items survey that listed a table leg as an item of its own; a wall-confirm piece called thing in one build and
wall in the other). Builds are a costly way to count a rare event; asking the recorded questions again is cheap (an ask
takes about 2 s, a build about 2.7 min). A run's usage.jsonl keeps only each ask's stage and token counts, so this
keeps the rest: `{run}/asks/NNNN.json` with the prompt and schema as sent (after `backends.vlm.box_wording`), the
model's options and the reply, and `NNNN.jpg`, the image as sent. `askreplay` asks them again.

Recording changes no result: the wrapper passes every ask through unchanged and writes after the reply is back. It
costs about 2.5 MB a run (about 16 images of up to 160 KB) and milliseconds against the 34 s a build spends asking.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

from aomma.backends.vlm import VLM, OllamaVLM, Usage, box_wording

FOLDER = "asks"
# What a label says beyond its kind of ask: "small items on sofa", "second look at lamp_2", "faces of desk".
_DETAIL = (" on ", " at ", " of ")
_AGAIN = ", again"


def ask_kind(label: str) -> str:
    """The kind of ask a label names, without the thing it is about: "small items on sofa" -> "small items". An ask
    made again because the first reply was not usable keeps ", again", since its prompt is a different question."""
    again = _AGAIN in label
    base = label.split(_AGAIN, 1)[0]
    cuts = [base.find(d) for d in _DETAIL if d in base]
    base = base[: min(cuts)] if cuts else base
    return (base.strip() or "unlabelled") + (_AGAIN if again else "")


@dataclass
class RecordedAsk:
    """One ask as sent and its reply. `prompt` and `schema` are as sent, after the box wording, so asking again
    sends the same request whatever the switch says then."""

    index: int
    label: str
    kind: str
    vlm: str  # the name under `vlms` in the config, so a replay finds the same model on whichever machine it runs
    backend: str
    model: str
    options: dict
    prompt: str
    schema: dict
    reply: str
    image: str  # the image's file name beside this record
    seconds: float
    at: str
    server_version: str = ""
    usage: dict = field(default_factory=dict)
    # Where the reply was reused from (`vlm.replay`): a baseline run's record; empty when the model was asked.
    replayed_from: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def read(cls, path: Path) -> "RecordedAsk":
        return cls(**json.loads(path.read_text()))


def _ollama_version(url: str) -> str:
    try:
        return httpx.get(f"{url.rstrip('/')}/api/version", timeout=5).json().get("version", "")
    except (httpx.HTTPError, ValueError):
        return ""


class RecordingVLM:
    """A VLM that keeps every ask it passes on to `inner` in `folder`. With `replay` (`vlm.replay.Replies`), a request
    the baseline run asked is answered with its recorded reply instead, and recorded as reused from there."""

    def __init__(self, inner: VLM, folder: Path, vlm_name: str, replay=None):
        self.inner, self.folder, self.vlm_name, self.replay = inner, Path(folder), vlm_name, replay
        self._version: str | None = None

    def __getattr__(self, name):
        # chat() and the rest pass straight through; only single-image asks are recorded.
        return getattr(self.inner, name)

    def ask(self, image_jpeg: bytes, prompt: str, schema: dict, label: str = "",
            ticket: int | None = None) -> tuple[str, Usage]:
        sent_prompt, sent_schema = box_wording(prompt, schema)
        model, options = getattr(self.inner, "model", ""), dict(getattr(self.inner, "options", {}))
        reused = None
        if self.replay is not None:
            from aomma.vlm.replay import request_key

            reused = self.replay.take(request_key(model, options, sent_prompt, sent_schema, image_jpeg))
        if reused is not None:
            text, usage = reused.reply, Usage(model=model, input_tokens=0, output_tokens=0, seconds=0.0, billed=False)
        else:
            text, usage = self.inner.ask(image_jpeg, prompt, schema, label=label, ticket=ticket)
        ollama = isinstance(self.inner, OllamaVLM)
        if self._version is None:
            self._version = _ollama_version(self.inner.url) if ollama else ""
        index, image = self._claim(image_jpeg)
        record = RecordedAsk(
            index=index, label=label, kind=ask_kind(label), vlm=self.vlm_name,
            backend="ollama" if ollama else type(self.inner).__name__, model=model,
            options=options, prompt=sent_prompt, schema=sent_schema, reply=text,
            image=image, seconds=usage.seconds, at=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            server_version=self._version, usage=usage.to_dict(),
            replayed_from=self.replay.source(reused) if reused is not None else "",
        )
        # The record is written last and whole, so a record present means its image is too.
        scratch = self.folder / f"{index:04d}.json.tmp"
        scratch.write_text(record.to_json())
        scratch.replace(self.folder / f"{index:04d}.json")
        return text, usage

    def _claim(self, image_jpeg: bytes) -> tuple[int, str]:
        """The next free number and its image's name, the image written there. The image is created exclusively, so
        it is the claim and two writers never share a number; a stage run again adds its asks after the earlier ones."""
        self.folder.mkdir(parents=True, exist_ok=True)
        index = len(list(self.folder.glob("[0-9][0-9][0-9][0-9].jpg")))
        while True:
            name = f"{index:04d}.jpg"
            try:
                handle = os.open(self.folder / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                index += 1
                continue
            with os.fdopen(handle, "wb") as out:
                out.write(image_jpeg)
            return index, name


def read_asks(run_dir: Path) -> list[RecordedAsk]:
    """A run's recorded asks, in the order they were asked."""
    return [RecordedAsk.read(p) for p in sorted((Path(run_dir) / FOLDER).glob("[0-9][0-9][0-9][0-9].json"))]


def answered_by(run_dir: Path) -> list[list[str]]:
    """The models and Ollama versions that answered a run's asks, as sorted [model, version] pairs. An ask reused from
    a baseline run (`replayed_from`) is left out: its reply came from whatever answered the baseline."""
    return [list(pair) for pair in sorted({(a.model, a.server_version) for a in read_asks(run_dir)
                                          if not a.replayed_from})]


def mixed(answered: list[list[list[str]]]) -> list[tuple[str, str]]:
    """Every (model, version) pair in `answered` (each a run's `answered_by`) when there is more than one, else none.
    Two arms are compared only when one model under one Ollama version answered both: a rebuild repeats exactly only
    then (lab/20261214-baseline-sam-b), so a server updated between the arms would read as the change's effect."""
    pairs = sorted({(model, version) for run in answered for model, version in run})
    return pairs if len(pairs) > 1 else []
