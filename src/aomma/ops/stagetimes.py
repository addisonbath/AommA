"""How long each stage of a run's build took, in wall and CPU seconds, written into the run as `stage_times.jsonl`.

A stage is weighed by what it costs as well as what it earns, and a build's log says only when the build began and
ended. Read back from the files each stage writes, instances were half the build and meaning a third
(lab/20261219-control-walk), but file times cannot split CPU from waiting. The stages call one another for what they
lack (the twin asks for the boxes, the boxes for the instances, the instances for the shell), so each stage's own
time is its wall time less that of the stages it called, and the times of a build add up to the build.

CPU seconds are this process's user and system time over all its threads, and apart from them the CPU time of the
subprocesses it waited for (Mask2Former's panoptic segments run in their own environment). What runs elsewhere is
recorded where it runs: SAM's server seconds in each frame's `sam.npz`, the VLM's seconds per ask in `usage.jsonl`.
"""

from __future__ import annotations

import json
import resource
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Callable, Iterator

STAGE_TIMES_FILE = "stage_times.jsonl"


@dataclass
class StageTime:
    stage: str
    started: str  # local time, as code.jsonl's
    wall_s: float  # the stage's own: the stages it called are taken out
    cpu_s: float  # this process, all threads, user and system, its own as wall_s is
    child_cpu_s: float  # subprocesses waited for (user and system), its own as wall_s is
    outcome: str  # "done", or "failed" when the stage raised


def _children_cpu() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


# Per stage open now, innermost last: the wall, CPU and child CPU seconds of the stages it has called so far.
_open: list[list[float]] = []


@contextmanager
def timed(run_dir: Path, stage: str) -> Iterator[None]:
    """Time the block as `stage` of the run's build and append its line to the run's `stage_times.jsonl`, failed or
    not (a failure is re-raised)."""
    started = datetime.now()
    wall0, cpu0, child0 = time.perf_counter(), time.process_time(), _children_cpu()
    _open.append([0.0, 0.0, 0.0])
    outcome = "failed"
    try:
        yield
        outcome = "done"
    finally:
        whole = (time.perf_counter() - wall0, time.process_time() - cpu0, _children_cpu() - child0)
        called = _open.pop()
        if _open:
            for i, v in enumerate(whole):
                _open[-1][i] += v
        own = [max(0.0, w - c) for w, c in zip(whole, called)]
        wall1, cpu1 = time.perf_counter(), time.process_time()
        write(run_dir, StageTime(stage, f"{started:%Y-%m-%d %H:%M:%S}", round(own[0], 3), round(own[1], 3),
                                 round(own[2], 3), outcome))
        if _open:  # writing the line is no stage's work: taken out of the stage around it too
            _open[-1][0] += time.perf_counter() - wall1
            _open[-1][1] += time.process_time() - cpu1


def stage(name: str) -> Callable:
    """`timed` for a function whose first argument is the run's folder."""
    def wrap(fn: Callable) -> Callable:
        @wraps(fn)
        def timed_fn(run_dir: Path, *args, **kwargs):
            with timed(run_dir, name):
                return fn(run_dir, *args, **kwargs)
        return timed_fn
    return wrap


def write(run_dir: Path, entry: StageTime) -> None:
    from aomma.provenance import note_made

    with open(Path(run_dir) / STAGE_TIMES_FILE, "a") as f:
        f.write(json.dumps(asdict(entry)) + "\n")
    note_made(Path(run_dir), STAGE_TIMES_FILE, "stagetimes", what="each stage's own wall and CPU seconds, a line a run")


def read(run_dir: Path) -> list[StageTime]:
    path = Path(run_dir) / STAGE_TIMES_FILE
    if not path.exists():
        return []
    return [StageTime(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
