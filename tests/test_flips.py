"""The flip report on two hand-made arms: an input moved by a flipped reply, one moved by a changed prompt, one not
moved."""

import json
from pathlib import Path

from aomma.loop import flips


def _arm(root: Path, name: str, rows: dict[str, float]) -> Path:
    folder = root / name
    folder.mkdir()
    lines = [{"run": f"{name}-{i}", "venue": "v1", "input": i, "condition": "depth", "view": "0", "reference": "lidar",
              "scored": True, "capped_cm": cm} for i, cm in rows.items()]
    (folder / "views.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    return folder


def _ask(runs: Path, run: str, prompt: str, reply: str) -> None:
    folder = runs / run / "asks"
    folder.mkdir(parents=True)
    (folder / "0000.jpg").write_bytes(b"same image")
    record = {"index": 0, "label": "survey", "kind": "survey", "vlm": "q", "backend": "ollama", "model": "m",
              "options": {}, "prompt": prompt, "schema": {}, "reply": reply, "image": "0000.jpg", "seconds": 1.0,
              "at": "now", "server_version": "1"}
    (folder / "0000.json").write_text(json.dumps(record))


def test_moved_inputs_are_listed_with_what_first_differs(tmp_path):
    runs = tmp_path / "runs"
    before = _arm(tmp_path, "b", {"flip": 10.0, "prompt": 10.0, "still": 10.0})
    after = _arm(tmp_path, "a", {"flip": 12.0, "prompt": 9.0, "still": 10.001})
    for arm in ("b", "a"):
        _ask(runs, f"{arm}-flip", "p", "yes" if arm == "b" else "no")
        _ask(runs, f"{arm}-prompt", "p" if arm == "b" else "p2", "yes")
    changes = {c.input: c for c in flips.changed_inputs(before, after, runs)}
    assert set(changes) == {"flip", "prompt"}
    assert changes["flip"].moved_cm == {"lidar": 2.0} and changes["flip"].first == "survey: reply only"
    assert changes["flip"].replies_differ == 1
    assert changes["prompt"].first == "survey: prompt differ" and changes["prompt"].replies_differ == 0
    assert flips.describe(list(changes.values()), 3)[0].startswith("2 of 3 inputs moved; 1 of them")


def _scored_arm(root: Path, name: str, moved: dict[str, float]) -> Path:
    """Three venues of two inputs, every view 10 cm, plus `moved` ("<venue>:<input>" -> cm added)."""
    folder = root / name
    folder.mkdir()
    rows = []
    for venue in ("v1", "v2", "v3"):
        for inp in ("i1", "i2"):
            cm = 10.0 + moved.get(f"{venue}:{inp}", 0.0)
            rows.append({"run": f"{name}-{venue}-{inp}", "venue": venue, "input": inp, "condition": "depth",
                         "source": "arkitscenes", "view": "0", "reference": "lidar", "scored": True,
                         "valid_pixels": 100, "capped_cm": cm, "capped_seen_cm": cm})
    (folder / "views.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return folder


def test_a_change_that_does_nothing_compares_at_exactly_zero_once_flips_are_left_out(tmp_path):
    runs = tmp_path / "runs"
    before = _scored_arm(tmp_path, "b", {})
    after = _scored_arm(tmp_path, "a", {"v1:i1": 3.0, "v2:i1": 2.0})
    for venue in ("v1", "v2", "v3"):
        for inp in ("i1", "i2"):
            flipped = f"{venue}:{inp}" in ("v1:i1", "v2:i1")
            _ask(runs, f"b-{venue}-{inp}", "p", "yes")
            _ask(runs, f"a-{venue}-{inp}", "p", "no" if flipped else "yes")
    compare = tmp_path / "compare"
    compare.mkdir()
    (compare / "compare.json").write_text(json.dumps({"before": str(before), "after": str(after), "seed": 1,
                                                       "one_sided": False}))
    free = flips.flip_free(compare, tmp_path / "free", runs)
    assert free["dropped"] == ["v1:i1", "v2:i1"]
    for headline in ("capped_cm", "capped_seen_cm"):
        entry = free[f"arkitscenes/lidar.{headline}"]
        assert (entry["mean_difference_cm"], entry["low_cm"], entry["high_cm"], entry["venues"]) == (0.0, 0.0, 0.0, 3)
    assert json.loads((tmp_path / "free" / "compare.json").read_text())["dropped"] == free["dropped"]


def test_a_change_to_a_prompt_is_the_change_at_work_and_stays(tmp_path):
    runs = tmp_path / "runs"
    before = _scored_arm(tmp_path, "b", {})
    after = _scored_arm(tmp_path, "a", {"v1:i1": 3.0})
    for venue in ("v1", "v2", "v3"):
        for inp in ("i1", "i2"):
            _ask(runs, f"b-{venue}-{inp}", "p", "yes")
            _ask(runs, f"a-{venue}-{inp}", "p2" if (venue, inp) == ("v1", "i1") else "p", "no")
    assert flips.flipped(before, after, runs) == ["v1:i2", "v2:i1", "v2:i2", "v3:i1", "v3:i2"]
