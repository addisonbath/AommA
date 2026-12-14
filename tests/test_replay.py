"""Replies reused from a baseline run (`vlm.replay`): the same request gets the baseline's reply, in order, and the
rest is asked; dev's verdict under dense leaves no venue out."""

import json

from aomma.backends.vlm import Usage
from aomma.loop import flips
from aomma.vlm import asks
from aomma.vlm.replay import Replies, baseline_run


class Toy:
    """A model that answers with a count of how often it was asked."""

    model, options = "toy", {"temperature": 0}

    def __init__(self):
        self.asked = 0

    def ask(self, image_jpeg, prompt, schema, label="", ticket=None):
        self.asked += 1
        return f"fresh {self.asked}", Usage(self.model, 10, 5, 1.0, False)


def test_a_request_asked_the_same_way_gets_the_baselines_reply_and_the_rest_is_asked(tmp_path):
    base = tmp_path / "base"
    first = asks.RecordingVLM(Toy(), base / asks.FOLDER, "toy")
    for image, prompt in ((b"a", "what is it"), (b"a", "what is it"), (b"b", "what is it")):
        first.ask(image, prompt, {"type": "object"}, label="meaning")
    assert [a.reply for a in asks.read_asks(base)] == ["fresh 1", "fresh 2", "fresh 3"]

    model, arm = Toy(), tmp_path / "arm"
    replay = Replies(base)
    vlm = asks.RecordingVLM(model, arm / asks.FOLDER, "toy", replay)
    # The same request twice gets the baseline's two replies in their order; a changed image or prompt is asked.
    got = [vlm.ask(image, prompt, {"type": "object"})[0]
           for image, prompt in ((b"a", "what is it"), (b"a", "what is it"), (b"a", "what is it"),
                                 (b"c", "what is it"), (b"b", "what is this"))]
    assert got == ["fresh 1", "fresh 2", "fresh 1", "fresh 2", "fresh 3"]
    assert model.asked == 3 and replay.reused == 2
    recorded = asks.read_asks(arm)
    assert [r.replayed_from for r in recorded[:3]] == ["base/asks/0000.json", "base/asks/0001.json", ""]
    assert recorded[0].usage["input_tokens"] == 0 and recorded[2].usage["input_tokens"] == 10


def test_another_model_or_its_options_is_another_request(tmp_path):
    base = tmp_path / "base"
    asks.RecordingVLM(Toy(), base / asks.FOLDER, "toy").ask(b"a", "p", {})
    other = Toy()
    other.options = {"temperature": 0.7}
    vlm = asks.RecordingVLM(other, tmp_path / "arm" / asks.FOLDER, "toy", Replies(base))
    assert vlm.ask(b"a", "p", {})[0] == "fresh 1" and other.asked == 1


def test_the_baseline_run_of_a_venue_is_found_in_its_score_folder(tmp_path):
    rows = [{"run": "r1", "venue": "111"}, {"run": "r1", "venue": "111"}, {"run": "r2", "venue": "222"}]
    (tmp_path / "views.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert baseline_run(tmp_path, "111", runs=tmp_path / "runs") == tmp_path / "runs" / "r1"
    assert baseline_run(tmp_path, "333") is None


def test_dense_leaves_no_input_out_and_the_one_photo_conditions_still_do():
    assert "dense" not in flips.LEAVE_OUT and {"depth", "photo"} <= flips.LEAVE_OUT
