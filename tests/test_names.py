"""The venue's nouns for SAM's text prompts: frames spread through the walk, answers cleaned and joined in order."""

import json

import pytest
from PIL import Image

from aomma.stages import names as N


def test_frames_are_spread_through_the_walk():
    frames = [f"f{k:02d}" for k in range(23)]
    picked = N.spread(frames, 6)
    assert len(picked) == 6 and picked == sorted(picked) and picked[0] != frames[0] and picked[-1] != frames[-1]
    assert N.spread(frames[:4], 6) == frames[:4]


def test_nouns_are_cleaned_and_joined_once_each_in_the_order_first_listed(tmp_path):
    replies = iter([{"things": ["Office Chair", "mug.", "  desk "]}, {"things": ["desk", "floor_lamp", "", "mug"]}])

    class VLM:
        def ask(self, image, prompt, schema, label=""):
            from aomma.backends.vlm import Usage

            return json.dumps(next(replies)), Usage(model="m", input_tokens=1, output_tokens=1, seconds=0.1,
                                                    billed=False)

    class Ledger:
        def check_budget(self):
            pass

        def record(self, kind, usage):
            assert kind == "names"

    photos = {f"f{k}": Image.new("RGB", (8, 6)) for k in range(2)}
    found = N.ask_names(photos, VLM(), "qwen4", Ledger())
    assert found.words == ["office chair", "mug", "desk", "floor lamp"]
    assert found.per_frame == {"f0": ["office chair", "mug", "desk"], "f1": ["desk", "floor lamp", "mug"]}
    found.write(tmp_path)
    assert N.Names.read(tmp_path) == found


def test_a_reply_listing_too_many_nouns_is_refused():
    with pytest.raises(ValueError):
        N.parse(json.dumps({"things": ["x"] * (N.MOST_NOUNS + 1)}))


def test_a_fenced_reply_or_a_bare_list_of_nouns_is_read_and_other_shapes_refused():
    assert N.parse('```json\n{"things": ["sofa", "vase"]}\n```').things == ["sofa", "vase"]
    assert N.parse('```json\n[\n  "television",\n  "vase"\n]\n```').things == ["television", "vase"]
    for reply in ('```json\n[{"noun": "hair dryer"}]\n```', "a sofa and a vase", '{"nouns": ["cabinet"]}'):
        with pytest.raises(ValueError):
            N.parse(reply)
