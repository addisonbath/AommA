"""The Blender launcher's startup watchdog: a launch that never uses CPU is killed and retried, then fails loudly."""

import os
import stat
from pathlib import Path

import pytest

from aomma.render import blender


def _fake_blender(tmp_path: Path, body: str) -> Path:
    """A stand-in for Blender: a shell script that logs each launch to `launches` and then runs `body`."""
    script = tmp_path / "fake-blender"
    script.write_text(f"#!/bin/sh\necho launch >> {tmp_path / 'launches'}\n{body}\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def _launches(tmp_path: Path) -> int:
    log = tmp_path / "launches"
    return len(log.read_text().splitlines()) if log.exists() else 0


@pytest.fixture
def quick(monkeypatch, tmp_path):
    """Short waits, and timings written inside the test's folder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(blender, "STARTUP_WAIT_S", 0.3)
    monkeypatch.setattr(blender, "_POLL_S", 0.05)


def test_cpu_seconds_reads_a_live_process_and_none_for_a_gone_one():
    assert blender._cpu_seconds(os.getpid()) > 0
    assert blender._cpu_seconds(2**22 + 12345) is None


def test_a_launch_that_never_starts_is_retried_then_fails(quick, monkeypatch, tmp_path):
    monkeypatch.setenv("AOMMA_BLENDER", str(_fake_blender(tmp_path, "sleep 30")))
    # Launches are counted by the pids the watchdog asks about: the script may be killed before it logs its own.
    watched: set[int] = set()
    monkeypatch.setattr(blender, "_cpu_seconds", lambda pid: watched.add(pid) or 0.0)
    with pytest.raises(blender.BlenderStuck):
        blender.render(tmp_path / "scene.usda", tmp_path / "out.png", 8, 8)
    assert len(watched) == 1 + blender.STARTUP_RETRIES


def test_a_stuck_launch_is_replaced_by_one_that_starts(quick, monkeypatch, tmp_path):
    out = tmp_path / "out.png"
    monkeypatch.setenv("AOMMA_BLENDER", str(_fake_blender(tmp_path, f"sleep 0.5; touch {out}")))
    watched: list[int] = []

    def cpu(pid: int) -> float:
        if pid not in watched:
            watched.append(pid)
        return 0.0 if pid == watched[0] else 1.0

    monkeypatch.setattr(blender, "_cpu_seconds", cpu)
    blender.render(tmp_path / "scene.usda", out, 8, 8)
    assert out.exists()
    assert len(watched) == 2


def test_a_failed_script_still_reports_blenders_output(quick, monkeypatch, tmp_path):
    monkeypatch.setenv("AOMMA_BLENDER", str(_fake_blender(tmp_path, "echo boom >&2; exit 1")))
    with pytest.raises(RuntimeError, match="boom"):
        blender.render(tmp_path / "scene.usda", tmp_path / "out.png", 8, 8)
    assert _launches(tmp_path) == 1
