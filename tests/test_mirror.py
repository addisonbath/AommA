import json
import os
import time

import pytest

from aomma.data import arkitscenes

from aomma.ops import mirror, remote, rounds


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rounds, "held_out_scans", lambda: {"Scan-DiningScan-17": "DiningScan"})
    # A held-out ARKitScenes venue: visit 900001, video 90000001.
    monkeypatch.setattr(arkitscenes, "held_out_names", lambda splits=None: {"900001", "90000001"})
    (tmp_path / "runs").mkdir()
    return tmp_path / "runs"


def _run(runs, name, age_s, scan=None):
    folder = runs / name
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"scan": scan} if scan else {}))
    when = time.time() - age_s
    for path in (folder / "run.json", folder):
        os.utime(path, (when, when))
    return folder


def test_sends_settled_recent_runs_newest_first(runs):
    _run(runs, "older", 3 * 3600)
    _run(runs, "newer", 3600)
    assert [p for p, _ in mirror.to_send(14, {})] == ["runs/newer", "runs/older"]


def test_leaves_out_unsettled_old_and_held_out_runs(runs):
    _run(runs, "writing", 60)
    _run(runs, "old", 20 * 86400)
    _run(runs, "20261201-DiningScan-001", 3600)
    _run(runs, "from-held-out", 3600, scan="scans/Scan-DiningScan-17")
    _run(runs, "20261207-090000-arkitscenes-90000001-123.456-depth", 3600)
    _run(runs, "renamed-val-run", 3600, scan="datasets/arkitscenes/data/raw/Validation/90000002")
    _run(runs, "20261207-090000-arkitscenes-44796358-123.456-depth", 3600,
         scan="datasets/arkitscenes/data/raw/Training/44796358")
    (runs / "archive").mkdir()
    assert mirror.to_send(14, {}) == [("runs/20261207-090000-arkitscenes-44796358-123.456-depth",
                                       pytest.approx(time.time() - 3600, abs=5))]


def test_leaves_out_runs_sent_since_they_changed(runs):
    _run(runs, "sent", 3600)
    (record := dict(mirror.to_send(14, {})))
    assert mirror.to_send(14, record) == []


def test_refuses_without_a_held_out_list(runs, monkeypatch):
    monkeypatch.setattr(rounds, "held_out_scans", lambda: {})
    _run(runs, "a", 3600)
    with pytest.raises(SystemExit):
        mirror.to_send(14, {})


def test_gives_way_to_a_round_copying_its_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lab/r").mkdir(parents=True)
    note = tmp_path / "lab/r" / remote.REMOTE
    note.write_text(json.dumps({"host": "jai", "phase": "running"}))
    assert mirror._round_copying() is None
    note.write_text(json.dumps({"host": "jai", "phase": "copying its inputs"}))
    assert mirror._round_copying() == "lab/r"


def test_sends_again_a_run_rebuilt_in_place(runs):
    folder = _run(runs, "rebuilt", 3 * 3600)
    record = dict(mirror.to_send(14, {}))
    # A stage run again rewrites a file in place: the folder's own time stays as it was.
    when = time.time() - 3600
    os.utime(folder / "run.json", (when, when))
    os.utime(folder, (time.time() - 3 * 3600,) * 2)
    assert [p for p, _ in mirror.to_send(14, record)] == ["runs/rebuilt"]
