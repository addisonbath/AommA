"""Recorded asks and their replay: a recorded ask sends the same request again, and the counts on a toy replay."""

import json
from types import SimpleNamespace

import pytest

from aomma.vlm import askreplay, asks
from aomma.backends import vlm as vlm_module
from aomma.backends.vlm import OllamaVLM

SCHEMA = {"type": "object", "properties": {"objects": {"type": "array"}}}
BOX_PROMPT = "List them. Each has bbox_2d normalised to 0-1000."


@pytest.fixture
def ollama(monkeypatch):
    """httpx.post captured: every request body sent, answered with the next queued reply."""
    sent, replies = [], []

    def post(url, json=None, timeout=None):
        sent.append(json)
        reply = replies.pop(0) if replies else '{"objects": []}'
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"message": {"content": reply}, "prompt_eval_count": 1, "eval_count": 1})

    monkeypatch.setattr(vlm_module.httpx, "post", post)
    monkeypatch.setattr(asks, "_ollama_version", lambda url: "0.40.21")
    return SimpleNamespace(sent=sent, replies=replies)


def _config(model="qwen4:35b-a3b", same_weights=()):
    return SimpleNamespace(vlms={"qwen4": SimpleNamespace(model=model, url="http://jai:11434",
                                                          same_weights=list(same_weights))})


@pytest.mark.parametrize("label,kind", [
    ("small items on sofa", "small items"),
    ("small items on the floor and walls", "small items"),
    ("second look at lamp_2", "second look"),
    ("missed listing at segment 12", "missed listing"),
    ("faces of desk", "faces"),
    ("large items", "large items"),
    ("large items, again", "large items, again"),
    ("small items on sofa, again", "small items, again"),
    ("", "unlabelled"),
])
def test_kind_drops_what_the_ask_is_about(label, kind):
    assert asks.ask_kind(label) == kind


@pytest.mark.parametrize("firm", [False, True])
def test_a_recorded_ask_sends_the_same_request_again(tmp_path, ollama, monkeypatch, firm):
    monkeypatch.setattr(vlm_module, "FIRM_BOX_WORDING", firm)
    run = tmp_path / "run"
    recorder = asks.RecordingVLM(OllamaVLM("http://jai:11434", "qwen4:35b-a3b"), run / asks.FOLDER, "qwen4")
    ollama.replies.append('{"objects": [{"id": "a"}]}')
    text, _ = recorder.ask(b"jpeg-bytes", BOX_PROMPT, SCHEMA, label="large items")
    assert text == '{"objects": [{"id": "a"}]}'

    [ask] = asks.read_asks(run)
    assert (ask.index, ask.kind, ask.reply, ask.server_version) == (0, "large items", text, "0.40.21")
    assert (run / asks.FOLDER / ask.image).read_bytes() == b"jpeg-bytes"
    # The switch is turned the other way before the replay: the recorded ask is sent as it was, not as worded now.
    monkeypatch.setattr(vlm_module, "FIRM_BOX_WORDING", not firm)
    askreplay._send(_config(), run, ask)
    assert ollama.sent[1] == ollama.sent[0]


def test_asks_are_numbered_on_after_earlier_ones(tmp_path, ollama):
    folder = tmp_path / "run" / asks.FOLDER
    for _ in range(2):  # a stage run twice: a fresh recorder each time
        asks.RecordingVLM(OllamaVLM("http://x", "m"), folder, "qwen4").ask(b"i", "p", SCHEMA, label="survey")
    assert [a.index for a in asks.read_asks(tmp_path / "run")] == [0, 1]


def test_replay_refuses_another_model(tmp_path, ollama):
    run = tmp_path / "run"
    asks.RecordingVLM(OllamaVLM("http://x", "qwen4:35b-a3b"), run / asks.FOLDER, "qwen4").ask(b"i", "p", SCHEMA)
    with pytest.raises(SystemExit, match="qwen3.8"):
        askreplay._send(_config("qwen3.8"), run, asks.read_asks(run)[0])


def test_replay_of_a_renamed_model_asks_the_configured_tag(tmp_path, ollama):
    run = tmp_path / "run"
    asks.RecordingVLM(OllamaVLM("http://x", "qwen4:35b-a3b"), run / asks.FOLDER, "qwen4").ask(b"i", "p", SCHEMA)
    ollama.replies.append("{}")
    askreplay._send(_config("qwen4:35b-a3b-nvfp4", same_weights=["qwen4:35b-a3b"]), run, asks.read_asks(run)[0])
    assert ollama.sent[-1]["model"] == "qwen4:35b-a3b-nvfp4"


def test_replay_to_another_model_sends_the_same_request_to_it(tmp_path, ollama):
    run = tmp_path / "run"
    asks.RecordingVLM(OllamaVLM("http://x", "qwen4:35b-a3b"), run / asks.FOLDER, "qwen4").ask(b"i", "p", SCHEMA)
    config = _config()
    config.vlms["local"] = SimpleNamespace(backend="ollama", model="qwen3.8:27b", url="http://jai:11434",
                                           same_weights=[])
    ollama.replies.append("{}")
    askreplay._send(config, run, asks.read_asks(run)[0], vlm="local")
    first, again = ollama.sent
    assert again["model"] == "qwen3.8:27b"
    assert {k: v for k, v in again.items() if k != "model"} == {k: v for k, v in first.items() if k != "model"}


def test_the_first_json_value_is_read_past_extra_data():
    assert askreplay.parse_reply('Here: {"a": 1}\n{"b": 2}') == {"a": 1}
    assert askreplay.parse_reply("no json here") is None


def _item(**over):
    return {"id": "table", "bbox_2d": [100, 200, 300, 400], "description": "oak table", "size_m": [1.2, 0.8, 0.75],
            "on": "floor", "count": 1} | over


@pytest.mark.parametrize("b,same", [
    (_item(description="a light wooden table"), True),      # prose only
    (_item(bbox_2d=[110, 200, 300, 400]), True),            # a corner 10 thousandths off
    (_item(bbox_2d=[111, 200, 300, 400]), False),           # 11 off
    (_item(size_m=[1.25, 0.8, 0.75]), True),                # 4% on a size
    (_item(size_m=[1.3, 0.8, 0.75]), False),                # 8%
    (_item(on="rug"), False),
    (_item(count=2), False),
])
def test_decision_by_hand(b, same):
    assert askreplay.same_decision({"objects": [_item()]}, {"objects": [b]}) is same


def test_an_extra_item_and_a_flipped_verdict_are_changes():
    assert not askreplay.same_decision({"objects": [_item()]}, {"objects": [_item(), _item(id="table_leg")]})
    assert not askreplay.same_decision({"what": "a poster", "answer": "wall"}, {"what": "a poster", "answer": "thing"})
    assert askreplay.same_decision({"what": "a poster", "answer": "wall"}, {"what": "a book", "answer": "wall"})


def test_unparseable_replies_are_a_decision_of_their_own():
    assert askreplay.judge("nonsense", "other nonsense")[1] is True
    assert askreplay.judge('{"answer": "wall"}', "nonsense")[1] is False


def test_alongside_never_pairs_an_ask_with_itself_and_repeats_with_its_seed():
    found = {"r": [SimpleNamespace(index=i) for i in range(3)]}
    order = askreplay.plan(found, repeats=4, seed=7, alongside=True)
    assert len(order) == 12
    assert all(partner[1].index != ask.index for _, ask, _, partner in order)
    assert [(a.index, r, p[1].index) for _, a, r, p in order] == \
        [(a.index, r, p[1].index) for _, a, r, p in askreplay.plan(found, repeats=4, seed=7, alongside=True)]


def test_toy_replay_counts_and_resumes(tmp_path, ollama, monkeypatch):
    # Two runs: run a's wall confirm says wall when recorded and thing on one repeat of two; the rest repeat.
    for name, replies in (("a", ['{"answer": "wall"}', '{"objects": []}']), ("b", ['{"answer": "wall"}'])):
        recorder = asks.RecordingVLM(OllamaVLM("http://x", "qwen4:35b-a3b"), tmp_path / name / asks.FOLDER, "qwen4")
        for reply, label in zip(replies, ["wall confirm", "large items"]):
            ollama.replies.append(reply)
            recorder.ask(b"i", f"{name} {label}", SCHEMA, label=label)
    sent = []

    def fake_send(config, run_dir, ask, vlm=""):
        sent.append((run_dir.name, ask.index))
        flip = run_dir.name == "a" and ask.kind == "wall confirm" and sent.count((run_dir.name, ask.index)) == 2
        return ('{"answer": "thing"}' if flip else ask.reply), 1.0

    monkeypatch.setattr(askreplay, "_send", fake_send)
    runs = [tmp_path / "a", tmp_path / "b"]
    found = askreplay.replay(runs, repeats=2, seed=1, into=tmp_path / "out", config=_config())
    assert (found["asks"], found["replies"], found["asks_changed"], found["replies_changed"]) == (3, 6, 1, 1)
    wall = found["kinds"]["wall confirm"]
    assert (wall["asks"], wall["asks_changed"], wall["replies_changed"]) == (2, 1, 1)
    assert found["per_run"]["a"]["chance_any_changes"] == pytest.approx(0.5)
    assert found["per_run"]["b"]["chance_any_changes"] == 0
    assert found["mean_chance_a_run_changes"] == pytest.approx(0.25)
    assert "changed 1 of 2" in (tmp_path / "out" / "summary.txt").read_text()

    # Run again: nothing is asked twice, the counts stand.
    asked = len(sent)
    again = askreplay.replay(runs, repeats=2, seed=1, into=tmp_path / "out", config=_config())
    assert len(sent) == asked and again["replies_changed"] == 1
    assert len((tmp_path / "out" / "replies.jsonl").read_text().splitlines()) == 7  # 6 and the warm-up
    assert json.loads((tmp_path / "out" / "replay.json").read_text())["seed"] == 1


def test_what_answered_a_run_leaves_out_replies_reused_from_a_baseline(tmp_path):
    folder = tmp_path / asks.FOLDER
    folder.mkdir()
    common = dict(label="meaning of instance 0", kind="meaning", vlm="qwen4", backend="ollama", options={},
                  prompt="p", schema={}, reply="{}", image="0000.jpg", seconds=1.0, at="2026-12-15 10:00:00")
    records = [asks.RecordedAsk(index=0, model="qwen4", server_version="0.40.21", **common),
               asks.RecordedAsk(index=1, model="qwen4", server_version="0.41.0", replayed_from="runs/base#1", **common),
               asks.RecordedAsk(index=2, model="qwen4", server_version="0.40.21", **common)]
    for r in records:
        (folder / f"{r.index:04d}.json").write_text(r.to_json())
    assert asks.answered_by(tmp_path) == [["qwen4", "0.40.21"]]
    assert asks.answered_by(tmp_path / "no-asks") == []


def test_arms_answered_by_two_servers_are_mixed_and_by_one_are_not():
    one = [["qwen4", "0.40.21"]]
    assert asks.mixed([one, one, []]) == []
    assert asks.mixed([one, [["qwen4", "0.41.0"]]]) == [("qwen4", "0.40.21"), ("qwen4", "0.41.0")]
    assert asks.mixed([one, [["gemma4:31b", "0.40.21"]]]) == [("gemma4:31b", "0.40.21"), ("qwen4", "0.40.21")]
