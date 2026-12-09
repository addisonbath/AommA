"""Held-out ARKitScenes venues: recognised by fold or by name, fetched only where held-out data lives, never copied
to another machine by a round."""

import json
from types import SimpleNamespace

import pytest

from aomma.data import arkitscenes

from aomma.ops import remote, rounds

NAMES = {"900001", "90000001", "90000002"}  # a held-out visit and its two videos


@pytest.mark.parametrize("text,held", [
    ("datasets/arkitscenes/data/raw/Validation/12345678", True),          # the fold, whatever the venue
    ("runs/20261207-090000-arkitscenes-90000001-123.456-depth", True),    # a run of a held-out video
    ("datasets/arkitscenes/data/laser_scanner_point_clouds/900001", True),  # a held-out visit as a path part
    ("runs/20261207-090000-arkitscenes-44796358-123.456-depth", False),  # a dev run
    ("datasets/arkitscenes/data/raw/Training/44796358", False),
    ("runs/20261207-900001-arkitscenes-44796358-900001.000-photo", False),  # a time stamp or shot time, not a part
])
def test_held_out_by_fold_or_whole_name(text, held):
    assert arkitscenes.is_held_out(text, NAMES) is held


@pytest.mark.parametrize("role,holds,allowed", [
    ("dev", False, True), ("train", False, True),
    ("val", False, False), ("val", True, True),
    ("test", True, False), ("reserve", True, False), (None, True, False),
])
def test_val_is_fetched_only_where_held_out_data_lives(monkeypatch, role, holds, allowed):
    from aomma import config

    monkeypatch.setattr(config, "load_config", lambda path=None: SimpleNamespace(holds_held_out=holds))
    assert arkitscenes.may_fetch(role) is allowed


def test_the_default_config_holds_no_held_out_data():
    import yaml

    from aomma.config import DEFAULT_CONFIG

    assert "holds_held_out" not in (yaml.safe_load(DEFAULT_CONFIG.read_text()) or {})


def test_a_round_never_copies_a_held_out_venue(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rounds, "held_out_scans", lambda: {})
    monkeypatch.setattr(arkitscenes, "held_out_names", lambda splits=None: NAMES)
    run = tmp_path / "runs" / "renamed"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"scan": "datasets/arkitscenes/data/raw/Validation/90000002"}))
    with pytest.raises(SystemExit, match="held-out ARKitScenes"):
        remote._held_out_check({}, ["runs/renamed"])
    with pytest.raises(SystemExit, match="held-out ARKitScenes"):  # not even as a capture check
        remote._held_out_check({"held_out": "references"}, ["runs/20261207-090000-arkitscenes-90000001-1.0-depth"])
    dev = tmp_path / "runs" / "dev"
    dev.mkdir()
    (dev / "run.json").write_text(json.dumps({"scan": "datasets/arkitscenes/data/raw/Training/44796358"}))
    assert remote._held_out_check({}, ["runs/dev"]) == []


def test_roles_are_added_for_new_videos_and_never_redrawn(tmp_path, monkeypatch):
    from dataclasses import asdict

    monkeypatch.setattr(arkitscenes, "Recording", lambda folder, sky="Up": SimpleNamespace(video_id=folder.name))
    monkeypatch.setattr(arkitscenes, "sky_of", lambda video: "Up")
    monkeypatch.setattr(arkitscenes, "choose_roles", lambda recording, rule: {"1.0": "input", "seed": rule.seed})
    rule = arkitscenes.RoleRule(inputs=3, references=6, seed=1)
    path = tmp_path / "shot_roles.json"
    path.write_text(json.dumps({"rule": asdict(rule), "frozen": False, "videos": {"dev1": {"9.0": "input"}}}))

    record = arkitscenes.assign_roles([tmp_path / "dev1", tmp_path / "val1"], rule, path)
    assert record["videos"]["dev1"] == {"9.0": "input"}  # untouched
    assert record["videos"]["val1"] == {"1.0": "input", "seed": 1}
    assert json.loads(path.read_text()) == record

    other = arkitscenes.RoleRule(inputs=2, references=6, seed=1)
    with pytest.raises(SystemExit, match="redraws only with redraw"):
        arkitscenes.assign_roles([tmp_path / "val2"], other, path)
    path.write_text(json.dumps({**record, "frozen": True}))
    with pytest.raises(SystemExit, match="frozen"):
        arkitscenes.assign_roles([tmp_path / "val2"], other, path, redraw=True)
    assert "val2" in arkitscenes.assign_roles([tmp_path / "val2"], rule, path)["videos"]  # frozen still gains videos


def test_a_held_out_score_log_gives_no_single_venue_number():
    from aomma.scoring import endtoend

    summary = {"runs": 3, "scene": "boxes.usda", "problems": [], "lidar.capped_seen_cm": {"a": 10.0, "b": 20.0, "c": None}}
    assert "min 10" in endtoend.describe(summary)
    held = endtoend.describe(summary, aggregate_only=True)
    assert "mean 15 cm over 2 venues (1 without)" in held and "min" not in held and "max" not in held
