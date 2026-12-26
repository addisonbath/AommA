"""The stage timer (`ops/stagetimes.py`): a stage's own time leaves out the stages it calls, and a failure is kept."""

import time
from pathlib import Path

import pytest

from aomma.ops import stagetimes as ST


def test_a_stage_called_inside_another_is_taken_out_of_its_time(tmp_path: Path):
    with ST.timed(tmp_path, "outer"):
        time.sleep(0.05)
        with ST.timed(tmp_path, "inner"):
            time.sleep(0.30)
    inner, outer = ST.read(tmp_path)  # the inner stage ends first
    assert (inner.stage, outer.stage) == ("inner", "outer")
    assert 0.29 <= inner.wall_s < 1.0
    # 0.35 s in all, less the inner 0.30. The bound leaves 0.2 s for sleeps that overrun (a shared CI runner overran
    # by 0.06 s) and still fails if the inner stage is not taken out, which would leave at least 0.35 s.
    assert 0.04 <= outer.wall_s < 0.25
    assert inner.outcome == outer.outcome == "done"


def test_cpu_time_is_counted_and_sleeping_is_not(tmp_path: Path):
    with ST.timed(tmp_path, "busy"):
        end = time.perf_counter() + 0.1
        while time.perf_counter() < end:
            pass
    with ST.timed(tmp_path, "idle"):
        time.sleep(0.1)
    busy, idle = ST.read(tmp_path)
    assert busy.cpu_s > 0.05 and idle.cpu_s < 0.05


def test_a_failed_stage_is_recorded_and_raised(tmp_path: Path):
    with pytest.raises(ValueError):
        with ST.timed(tmp_path, "broken"):
            raise ValueError("no frames")
    assert [(t.stage, t.outcome) for t in ST.read(tmp_path)] == [("broken", "failed")]


def test_the_decorator_times_a_function_of_the_run(tmp_path: Path):
    @ST.stage("fuse")
    def fuse(run_dir: Path, scale: int) -> int:
        return 2 * scale

    assert fuse(tmp_path, scale=3) == 6
    assert [t.stage for t in ST.read(tmp_path)] == ["fuse"]
    assert "stage_times.jsonl" in (tmp_path / "provenance.json").read_text()
