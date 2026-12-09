"""A VLM reply the local runner did not hold to the schema is asked again, saying what was wrong."""

import json

import pytest
from PIL import Image

from aomma.backends.vlm import Usage
from aomma.vlm.ledger import Ledger
from aomma.stages.inventory import ask_parsed
from aomma.stages.shell import take_survey

WALL = {"id": "blue_wall", "bbox_2d": [0, 0, 1000, 600], "description": "blue wall"}
# Living3 005's survey, both draws: an opening without its size or support.
DOORWAY = {"id": "doorway", "kind": "doorway", "bbox_2d": [10, 0, 200, 700], "description": "doorway to another room"}
WHOLE = {**DOORWAY, "size_m": [0.9, 0.05, 2.0], "on": "floor"}


def survey(openings):
    return json.dumps({"indoor": True, "room_type": "living room", "walls": [WALL], "built_ins": [], "openings": openings})


class Model:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def ask(self, image, prompt, schema, label=""):
        self.prompts.append(prompt)
        return self.replies.pop(0), Usage(model="m", input_tokens=1, output_tokens=1, seconds=0.0, billed=False)


def test_a_survey_leaving_out_a_field_keeps_that_entry_out_and_is_asked_once(tmp_path):
    # The survey's own rule (dev, stages.shell.parse_survey): a size made up here would be used as measured.
    model = Model([survey([DOORWAY])])
    found, raw = take_survey(Image.new("RGB", (8, 8)), model, Ledger(tmp_path / "usage.jsonl", 1000))
    assert found.openings == [] and found.incomplete == {"doorway": ["size_m", "on"]}
    assert len(model.prompts) == 1


def test_a_whole_survey_is_asked_once(tmp_path):
    model = Model([survey([WHOLE])])
    take_survey(Image.new("RGB", (8, 8)), model, Ledger(tmp_path / "usage.jsonl", 1000))
    assert len(model.prompts) == 1


def _strict(text):
    data = json.loads(text)
    if "size_m" not in data:
        raise ValueError("Field required: size_m")
    return data


def test_a_reply_that_does_not_parse_is_asked_again_with_what_was_wrong(tmp_path):
    model = Model([json.dumps({}), json.dumps({"size_m": [1, 1, 1]})])
    found, raw = ask_parsed(model, b"", "List it.", {}, _strict, "x", Ledger(tmp_path / "usage.jsonl", 1000), "x")
    assert found == {"size_m": [1, 1, 1]}
    assert len(model.prompts) == 2 and "Field required" in model.prompts[1] and "asked again" in raw


def test_a_reply_wrong_twice_fails_with_the_second(tmp_path):
    model = Model([json.dumps({}), json.dumps({})])
    with pytest.raises(ValueError, match="not usable twice"):
        ask_parsed(model, b"", "List it.", {}, _strict, "x", Ledger(tmp_path / "usage.jsonl", 1000), "x")
