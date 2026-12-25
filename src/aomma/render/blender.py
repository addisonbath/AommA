"""Headless Blender jobs: render a USD scene or its depth, convert a GLB model to USD, export a scene for the web."""

import os
import subprocess
import tempfile
import time
from pathlib import Path

from aomma.ops import background, timings

DEFAULT_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
_SCRIPTS = Path(__file__).parent

# macOS can leave a launch stuck before its first instruction (at dyld's start, waiting on the system's code checks):
# the process exists, uses no CPU and never finishes. On jai one sat there 3 h 20 min and stalled a round, and every
# new Blender hung the same way until the check was cleared. A healthy Blender uses CPU within a second of launch
# (`--version` returns in 1 s there), so one with none after this long is stuck, not slow.
STARTUP_WAIT_S = 60.0
# A stuck launch is killed and Blender launched again this many more times before the job fails.
STARTUP_RETRIES = 2
_POLL_S = 1.0


class BlenderStuck(RuntimeError):
    """Blender never started running: the launch is held by the system, not by our script."""


def _cpu_seconds(pid: int) -> float | None:
    """CPU time a process has used so far, from `ps` (macOS and Linux); None once the process is gone."""
    done = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True)
    text = done.stdout.strip()
    if done.returncode != 0 or not text:
        return None
    return background.cpu_time_s(text)


def _launch(command: list[str], out, err) -> subprocess.Popen:
    """Start `command` and return it once it is running; kill and relaunch a launch that never starts, and raise
    BlenderStuck when every try sticks."""
    for attempt in range(1 + STARTUP_RETRIES):
        proc = subprocess.Popen(command, stdout=out, stderr=err, text=True)
        deadline = time.monotonic() + STARTUP_WAIT_S
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return proc
            used = _cpu_seconds(proc.pid)
            if used is None or used > 0:
                return proc
            time.sleep(_POLL_S)
        proc.kill()
        proc.wait(timeout=30)
        print(f"Blender used no CPU in {STARTUP_WAIT_S:.0f} s of launch try {attempt + 1}: killed", flush=True)
    raise BlenderStuck(
        f"Blender never started in {1 + STARTUP_RETRIES} launches of {STARTUP_WAIT_S:.0f} s each (no CPU used): the "
        "system is holding launches. Check that `Blender --version` returns on this machine (clearing it may need "
        "`sudo killall syspolicyd amfid` or a restart), then rerun the step."
    )


def _run(script: str, *args: str, expect: Path) -> None:
    blender = os.environ.get("AOMMA_BLENDER", DEFAULT_BLENDER)
    expect.unlink(missing_ok=True)
    started = time.monotonic()
    command = [blender, "--background", "--factory-startup", "--python", str(_SCRIPTS / script), "--", *args]
    # Output goes to files, not pipes, so nothing blocks while the launch is watched.
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        try:
            returncode = _launch(command, out, err).wait()
        except BlenderStuck:
            timings.record(
                {
                    "kind": "blender",
                    "label": f"{script} -> {expect.name}",
                    "run": timings.run_of(expect),
                    "outcome": "stuck",
                    "ran_s": round(time.monotonic() - started, 2),
                }
            )
            raise
        out.seek(0)
        err.seek(0)
        output = out.read() + err.read()
    # Blender can exit 0 even when the script raised, so check for the output file.
    failed = returncode != 0 or not expect.exists()
    timings.record(
        {
            "kind": "blender",
            "label": f"{script} -> {expect.name}",
            "run": timings.run_of(expect),
            "outcome": "failed" if failed else "done",
            "ran_s": round(time.monotonic() - started, 2),
        }
    )
    if failed:
        tail = "\n".join(output.splitlines()[-20:])
        raise RuntimeError(f"Blender {script} failed:\n{tail}")


def render(scene: Path, out: Path, width: int, height: int) -> None:
    """Render `scene` through its camera to a PNG."""
    _run("blender_script.py", str(scene.resolve()), str(out.resolve()), str(width), str(height), expect=out)


def render_depth(scene: Path, out: Path, width: int, height: int, objects: Path | None = None) -> None:
    """Render `scene`'s depth through its camera to a .npy array, and which model each pixel shows to `objects` (see depth_script.py)."""
    extra = [str(objects.resolve())] if objects else []
    if objects:
        objects.unlink(missing_ok=True)
    _run("depth_script.py", str(scene.resolve()), str(out.resolve()), str(width), str(height), *extra, expect=out)


def render_depth_views(scene: Path, views: Path, out: Path, last: str, colour: int = 0) -> None:
    """Render `scene`'s depth, and which model each pixel shows, from each camera listed in `views` into `out`, and with
    `colour` (a whole multiple of the depth's size) its colours too (see depth_script.py); `last` is the last camera's
    name, whose files are written last."""
    out.mkdir(parents=True, exist_ok=True)
    extra = [f"--colour={colour}"] if colour else []
    _run("depth_script.py", str(scene.resolve()), "--views", str(views.resolve()), str(out.resolve()), *extra, expect=out / f"{last}.npy")


def glb_to_usd(glb: Path, usd: Path) -> None:
    """Convert a GLB model into a normalised USD asset (see convert_script.py)."""
    usd.parent.mkdir(parents=True, exist_ok=True)
    _run("convert_script.py", str(glb.resolve()), str(usd.resolve()), expect=usd)


def usd_to_glb(scene: Path, glb: Path, max_texture: int = 1024, cameras: bool = True, part_names: bool = False) -> None:
    """Export `scene` as one compact GLB file, for viewers that cannot read USD (see export_script.py). `cameras`
    False leaves the scene's cameras out, for a scene whose camera is not a real one (a twin's is an empty
    placeholder at the origin, which a viewer would otherwise start from). `part_names` keeps each mesh's parent Xform
    as a named node, for a scene whose parts are named there (a twin's floor_1, wall_2, box_7)."""
    glb.parent.mkdir(parents=True, exist_ok=True)
    _run("export_script.py", str(scene.resolve()), str(glb.resolve()), str(max_texture), str(int(cameras)),
         str(int(part_names)), expect=glb)
