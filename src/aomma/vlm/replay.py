"""Replies reused from a baseline run: an attempt's build gives the same answer wherever it asks the same question.

qwen4 at temperature 0 now and then answers the same prompt and image differently, and under the 3D-first pipeline a
flip into or out of "part of the room" adds or removes a whole box. A model sees only its request, so a reply that
differs on the same request is not the change's doing (`loop.flips`). The one-photo loop left such inputs out of dev's
verdict; under `dense` an input is a whole venue, so that would throw out venues for a flip in one of about 35
questions (the user, 10 December: no flip throws out a whole venue). Instead an attempt's build reuses the baseline
run's recorded reply for every question whose request is the same, and asks only what the change altered: a flip
cannot enter the comparison, and every venue stays in it.

A request is the same when its model, options, prompt and schema as sent (`backends.vlm.box_wording`) and its image's
bytes all are. Repeated identical requests in one run are matched in the order they were asked. The model server is
not part of the request: a block's arms are refused where the servers differ from its baseline (`loop.baseline`).
"""

import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

from aomma.vlm.asks import FOLDER, RecordedAsk, read_asks


def request_key(model: str, options: dict, prompt: str, schema: dict, image_jpeg: bytes) -> str:
    """One request's identity: the model, its options, the prompt and schema as sent, and the image's bytes."""
    text = json.dumps([model, options, prompt, schema], sort_keys=True)
    return hashlib.sha256(text.encode() + b"\0" + image_jpeg).hexdigest()


class Replies:
    """A baseline run's recorded replies by request, each given out once, in the order the baseline asked them."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self._by_key: dict[str, deque[RecordedAsk]] = defaultdict(deque)
        for ask in read_asks(self.run_dir):
            image = (self.run_dir / FOLDER / ask.image).read_bytes()
            self._by_key[request_key(ask.model, ask.options, ask.prompt, ask.schema, image)].append(ask)
        self.reused = 0

    def take(self, key: str) -> RecordedAsk | None:
        """The baseline's next unused reply to this request, or None where it never asked it (or no more times)."""
        queue = self._by_key.get(key)
        if not queue:
            return None
        self.reused += 1
        return queue.popleft()

    def source(self, ask: RecordedAsk) -> str:
        """Where a reused reply came from, as a run's record names it."""
        return f"{self.run_dir.name}/{FOLDER}/{ask.index:04d}.json"


def baseline_run(score_folder: Path, venue: str, runs: Path = Path("runs")) -> Path | None:
    """The run of `venue` a baseline score folder (`e2e-score`'s views.jsonl) scored, or None where it scored none."""
    from aomma.scoring.endtoend import read_rows

    names = {row["run"] for row in read_rows(score_folder) if row["venue"] == venue}
    if len(names) > 1:
        raise SystemExit(f"{score_folder} scored {len(names)} runs of one venue; replay needs one")
    return runs / names.pop() if names else None
