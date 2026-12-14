"""A per-venue run's build (`capture.PER_VENUE`): every frame it was given, fused, the shell from the fused depth, and
the things inside it as instances, and what each instance is.

The first stages of the 3D-first pipeline. Each reads its inputs from the run folder and writes its outputs there, so
any can be run again alone: `fuse` from the frames `capture.inputs` gives, `shell` from the fused cells, `segment`
from the given frames' photos, `instances` from the cells, the shell and the segments,
`meaning` from the instances and the frames' photos (the only step that asks the VLM), `shape` from the cells, their
instances and the shell, `twin` from the shell, the boxes and the meanings.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.data.capture import inputs
from aomma.provenance import note_made
from aomma.stages import fuse as F
from aomma.stages import fusedshell
from aomma.stages import instances as I
from aomma.stages import meaning as M
from aomma.stages import shape as SH
from aomma.stages import twin as T
from aomma.services import vlm_for
from aomma.vlm.ledger import Ledger


def fuse(run_dir: Path) -> dict:
    """The run's given frames fused into cells (`stages.fuse`), written to the run; returns the summary."""
    frames = inputs(run_dir).get("frames")
    if not frames:
        raise SystemExit(f"{run_dir}: its condition gives no frames to fuse (a per-venue run is `dense`)")
    summary = F.write(F.fuse_frames(frames), run_dir, frames)
    for file in (F.POINTS_FILE, F.NORMALS_FILE, F.COUNTS_FILE, F.SUMMARY_FILE):
        note_made(run_dir, file, "fuse", inputs=[f"{f.kind} {f.name}" for f in frames], voxel_m=F.VOXEL_M)
    return summary


def shell(run_dir: Path) -> dict:
    """The shell from the run's fused cells (`stages.fusedshell`), fusing first if they are not there yet; written as
    shell.json and shell.usda. Returns what was found."""
    if not (run_dir / F.POINTS_FILE).exists():
        fuse(run_dir)
    planes, info = fusedshell.build(F.read(run_dir))
    fusedshell.write(planes, info, run_dir)
    for file in (fusedshell.SHELL_FILE, fusedshell.SHELL_USD):
        note_made(run_dir, file, "fusedshell", inputs=[F.POINTS_FILE, F.NORMALS_FILE, F.COUNTS_FILE], seed=info["seed"])
    return info


def _given_frames(run_dir: Path) -> list:
    frames = inputs(run_dir).get("frames")
    if not frames:
        raise SystemExit(f"{run_dir}: its condition gives no frames (a per-venue run is `dense`)")
    return frames


def segment(run_dir: Path) -> int:
    """Each given frame's panoptic segments (`backends/panoptic.py`, in its own pinned environment): the photo,
    upright at `instances.SEGMENT_LONG_PX` on its long side, to <run>/frames/<frame>/input.jpg, and its segments
    beside it. A frame already segmented is kept. Returns how many frames were segmented now."""
    from aomma.stages.relook import PANOPTIC_ENV

    todo = []
    for frame in _given_frames(run_dir):
        folder = run_dir / I.FRAMES_DIR / frame.name
        if (folder / I.PANOPTIC_FILE).exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        photo = frame.photo().convert("RGB")
        scale = I.SEGMENT_LONG_PX / max(photo.size)
        photo.resize((round(photo.width * scale), round(photo.height * scale))).save(folder / "input.jpg", quality=95)
        (folder / "frame.json").write_text(json.dumps({"name": frame.name, "kind": frame.kind}) + "\n")
        todo.append(folder)
    if todo:
        backend = Path(__file__).resolve().parents[1] / "backends" / "panoptic.py"
        subprocess.run([*PANOPTIC_ENV, str(backend), *map(str, todo)], check=True)
        for folder in todo:
            name = folder.name
            note_made(run_dir, f"{I.FRAMES_DIR}/{name}/input.jpg", "segment", inputs=[f"frame {name}"],
                      long_px=I.SEGMENT_LONG_PX)
            note_made(run_dir, f"{I.FRAMES_DIR}/{name}/{I.PANOPTIC_FILE}", "panoptic",
                      inputs=[f"{I.FRAMES_DIR}/{name}/input.jpg"])
    return len(todo)


def instances(run_dir: Path) -> I.Instances:
    """The things inside the run's shell as instances (`stages.instances`): the shell built and the frames segmented
    first where they are not yet; written as instances.json and instance_cells.npy."""
    if not (run_dir / fusedshell.SHELL_FILE).exists():
        shell(run_dir)
    segment(run_dir)
    frames = _given_frames(run_dir)
    found = json.loads((run_dir / fusedshell.SHELL_FILE).read_text())["found"]
    fused, planes = F.read(run_dir), fusedshell.read(run_dir)
    if I.SAM_MASKS:
        from aomma.config import load_config
        from aomma.services import comfy_client
        from aomma.stages import masks as MK

        off = I.off_shell(fused.points, planes, found)
        made = MK.build(run_dir, frames, fused.points[off], comfy_client(load_config().comfy.light[0], run_dir),
                        I.FRAMES_DIR)
        print(f"masks: {made}", flush=True)
        for f in frames:
            note_made(run_dir, f"{I.FRAMES_DIR}/{f.name}/{MK.SAM_FILE}", "masks",
                      inputs=[F.POINTS_FILE, fusedshell.SHELL_FILE, f"{I.FRAMES_DIR}/{f.name}/input.jpg"])
        sam = {f.name: MK.FrameMasks.read(run_dir / I.FRAMES_DIR / f.name).masks for f in frames}
        cell_label, record = I.build(fused, planes, found, frames, sam=sam)
        source = f"{I.FRAMES_DIR}/*/{MK.SAM_FILE}"
    else:
        panoptic = {f.name: I.read_panoptic(run_dir / I.FRAMES_DIR / f.name) for f in frames}
        cell_label, record = I.build(fused, planes, found, frames, panoptic)
        source = f"{I.FRAMES_DIR}/*/{I.PANOPTIC_FILE}"
    I.write(cell_label, record, run_dir)
    for file in (I.INSTANCES_FILE, I.CELLS_FILE):
        note_made(run_dir, file, "instances", inputs=[F.POINTS_FILE, F.NORMALS_FILE, F.COUNTS_FILE,
                                                      fusedshell.SHELL_FILE, source])
    return record


def meaning(run_dir: Path, config, vlm_name: str | None = None, replay_from: Path | None = None) -> M.Meanings:
    """What each of the run's instances is (`stages.meaning`): one VLM question each, on the views `stages.views`
    chooses; the instances found first where they are not yet. Written as meaning.json. With `replay_from`, a
    baseline run, a question it asked the same way gets its reply (`vlm.replay`)."""
    if not (run_dir / I.INSTANCES_FILE).exists():
        instances(run_dir)
    given = {f.name: f for f in _given_frames(run_dir)}
    segments = {n: I.read_panoptic(run_dir / I.FRAMES_DIR / n)[0] for n in given}
    record = I.Instances.read(run_dir)
    sam = None
    if record.masks == "sam":
        from aomma.stages import masks as MK

        sam = {n: MK.FrameMasks.read(run_dir / I.FRAMES_DIR / n).masks for n in given}
    frames = M.Frames(given, segments,
                      {n: f.upsampled_depth((segments[n].shape[1], segments[n].shape[0])) for n, f in given.items()},
                      {n: Image.open(run_dir / I.FRAMES_DIR / n / "input.jpg") for n in given}, sam)
    cell_label = np.load(run_dir / I.CELLS_FILE)
    points = F.read(run_dir).points
    name = vlm_name or config.vlm
    found = M.ask_all(record.instances, lambda n: points[cell_label == n], frames, vlm_for(config, name, run_dir, replay_from),
                      name, Ledger(run_dir / "usage.jsonl", config.max_billed_tokens))
    found.write(run_dir)
    note_made(run_dir, M.MEANING_FILE, "meaning", inputs=[I.INSTANCES_FILE, I.CELLS_FILE, F.POINTS_FILE,
                                                         f"{I.FRAMES_DIR}/*/{I.PANOPTIC_FILE}",
                                                         f"{I.FRAMES_DIR}/*/input.jpg"], vlm=name)
    return found


def shape(run_dir: Path) -> SH.Shapes:
    """Each instance's box (`stages.shape`), from the fused cells, their instances and the shell; the instances found
    first where they are not yet. Written as shape.json."""
    if not (run_dir / I.INSTANCES_FILE).exists():
        instances(run_dir)
    fused = F.read(run_dir)
    found = SH.build(fused.points, fused.normals, np.load(run_dir / I.CELLS_FILE), fusedshell.read(run_dir))
    found.write(run_dir)
    note_made(run_dir, SH.SHAPE_FILE, "shape", inputs=[F.POINTS_FILE, F.NORMALS_FILE, I.CELLS_FILE,
                                                       fusedshell.SHELL_FILE])
    return found


def twin(run_dir: Path, config=None, vlm_name: str | None = None, replay_from: Path | None = None) -> T.Twin:
    """The twin (`stages.twin`): the shell and the boxes as twin.usda, leaving out what the meaning stage called part
    of the room; the boxes and the meanings made first where they are not yet (the meanings ask the VLM). Its record
    is twin.json."""
    if not (run_dir / SH.SHAPE_FILE).exists():
        shape(run_dir)
    if not (run_dir / M.MEANING_FILE).exists():
        if config is None:
            raise SystemExit(f"{run_dir}: no meanings yet, and no config to ask the VLM for them")
        meaning(run_dir, config, vlm_name, replay_from)
    kind_of = {m.instance: m.kind for m in M.Meanings.read(run_dir).meanings}
    inputs = [fusedshell.SHELL_FILE, SH.SHAPE_FILE, M.MEANING_FILE]
    thick = None
    if T.ROOM_ONLY_IF_FLAT:
        thick = T.thickness(F.read(run_dir).points, np.load(run_dir / I.CELLS_FILE))
        inputs += [F.POINTS_FILE, I.CELLS_FILE]
    record = T.build(fusedshell.read(run_dir), SH.Shapes.read(run_dir).boxes, kind_of, run_dir / T.TWIN_USD, thick)
    record.write(run_dir)
    for file in (T.TWIN_USD, T.TWIN_FILE):
        note_made(run_dir, file, "twin", inputs=inputs)
    return record
