"""A per-venue run's build (`capture.PER_VENUE`): every frame it was given, fused, the shell from the fused depth, and
the things inside it as instances, and what each instance is.

The first stages of the 3D-first pipeline. Each reads its inputs from the run folder and writes its outputs there, so
any can be run again alone: `fuse` from the frames `capture.inputs` gives, `shell` from the fused cells, `segment`
from the given frames' photos, `instances` from the cells, the shell and the segments,
`meaning` from the instances and the frames' photos (the only step that asks the VLM), `shape` from the cells, their
instances and the shell, `twin` from the shell, the boxes and the meanings.

Under `dense+assoc` the instance stage is also given association frames (`capture.inputs`, "association"): their SAM
masks are lifted and linked with the given frames', so two pieces a given frame never saw together can be matched by
one that did. They are kept apart from the given frames (`<run>/association/<frame>/`) and nothing else reads them.

Each stage's own wall and CPU seconds go to the run's `stage_times.jsonl` (`ops.stagetimes`), the masks timed apart
from the instance stage that holds them.
"""

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.data.capture import inputs
from aomma.ops.stagetimes import stage, timed
from aomma.provenance import note_made
from aomma.stages import fuse as F
from aomma.stages import fusedshell
from aomma.stages import instances as I
from aomma.stages import meaning as M
from aomma.stages import shape as SH
from aomma.stages import twin as T
from aomma.services import vlm_for
from aomma.vlm.ledger import Ledger


@stage("fuse")
def fuse(run_dir: Path) -> dict:
    """The run's given frames fused into cells (`stages.fuse`), written to the run; returns the summary."""
    frames = inputs(run_dir).get("frames")
    if not frames:
        raise SystemExit(f"{run_dir}: its condition gives no frames to fuse (a per-venue run is `dense`)")
    summary = F.write(F.fuse_frames(frames), run_dir, frames)
    for file in (F.POINTS_FILE, F.NORMALS_FILE, F.COUNTS_FILE, F.SUMMARY_FILE):
        note_made(run_dir, file, "fuse", inputs=[f"{f.kind} {f.name}" for f in frames], voxel_m=F.VOXEL_M)
    return summary


@stage("shell")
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


def _write_input(frame, folder: Path) -> None:
    """The frame's photo, upright at `instances.SEGMENT_LONG_PX` on its long side, as <folder>/input.jpg, and its name
    and kind as frame.json."""
    folder.mkdir(parents=True, exist_ok=True)
    photo = frame.photo().convert("RGB")
    scale = I.SEGMENT_LONG_PX / max(photo.size)
    photo.resize((round(photo.width * scale), round(photo.height * scale))).save(folder / "input.jpg", quality=95)
    (folder / "frame.json").write_text(json.dumps({"name": frame.name, "kind": frame.kind}) + "\n")


@stage("segment")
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
        _write_input(frame, folder)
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


def names(run_dir: Path, frames: list, config) -> list[str]:
    """The venue's nouns for SAM's text prompts (`stages.names`), asked of the VLM on a few given frames where
    names.json is not yet written; written there and read back on a rerun."""
    from aomma.stages import names as N

    if (run_dir / N.NAMES_FILE).exists():
        return N.Names.read(run_dir).words
    photos = {f.name: Image.open(run_dir / I.FRAMES_DIR / f.name / "input.jpg") for f in frames}
    found = N.ask_names(photos, vlm_for(config, None, run_dir), config.vlm,
                        Ledger(run_dir / "usage.jsonl", config.max_billed_tokens))
    found.write(run_dir)
    note_made(run_dir, N.NAMES_FILE, "names", inputs=[f"{I.FRAMES_DIR}/*/input.jpg"], vlm=config.vlm)
    print(f"names: {len(found.words)} nouns from {len(found.per_frame)} frames: {', '.join(found.words)}", flush=True)
    return found.words


class _MasksOnDisk(Mapping):
    """Each frame's SAM masks, read from its folder when asked for and not kept: a hundred frames' masks held at once
    would take about 1.6 GB (twenty 1024 x 768 masks a frame)."""

    def __init__(self, folders: dict[str, Path]):
        self.folders = folders

    def __getitem__(self, name: str):
        from aomma.stages import masks as MK

        return MK.FrameMasks.read(self.folders[name]).masks

    def __contains__(self, name) -> bool:
        return name in self.folders  # without reading the frame's masks

    def __iter__(self):
        return iter(self.folders)

    def __len__(self) -> int:
        return len(self.folders)


def _from_cache(run_dir: Path) -> bool:
    """Whether the run's masks come from the capture's kept masks (`stages.samcache`): under `walk`, whose masks are
    asked from each frame alone."""
    from aomma.data.capture import _manifest

    return _manifest(run_dir).get("condition") == "walk"


@stage("instances")
def instances(run_dir: Path) -> I.Instances:
    """The things inside the run's shell as instances (`stages.instances`): the shell built and the frames segmented
    first where they are not yet; written as instances.json and instance_cells.npy. Association frames, where the
    condition gives them, get SAM masks of their own and are linked with the given frames (SAM masks only: the
    panoptic path reads the given frames alone)."""
    if not (run_dir / fusedshell.SHELL_FILE).exists():
        shell(run_dir)
    segment(run_dir)
    given = inputs(run_dir)
    frames = given.get("frames")
    if not frames:
        raise SystemExit(f"{run_dir}: its condition gives no frames (a per-venue run is `dense`)")
    extra = given.get("association", [])
    found = json.loads((run_dir / fusedshell.SHELL_FILE).read_text())["found"]
    fused, planes = F.read(run_dir), fusedshell.read(run_dir)
    if I.NO_MASKS:
        # Geometry alone: no frame's masks or segments are read, and nothing is asked.
        cell_label, record = I.build(fused, planes, found, frames)
        source = F.POINTS_FILE
    elif I.SAM_MASKS:
        # SAM's masks, asked or copied from the cache: timed apart from the linking that follows.
        with timed(run_dir, "masks"):
            from aomma.config import load_config
            from aomma.backends import lightservers
            from aomma.services import comfy_client, light_clients
            from aomma.stages import masks as MK

            off = I.off_shell(fused.points, planes, found)
            config = load_config()
            from_cache = _from_cache(run_dir)
            # Only the frames whose masks the stage reads get any (`I.frames_to_read`), as `aomma sam-cache` keeps.
            read = set(I.frames_to_read(frames + extra))
            print(f"masks: {len(read)} of {len(frames) + len(extra)} frames read", flush=True)
            if from_cache:
                comfy = None
            elif MK.ALL_LIGHT_SERVERS and len(config.comfy.light) > 1:
                comfy = lightservers.proved_equal(light_clients(config, run_dir), say=lambda line: print(f"masks: {line}", flush=True))
                print(f"masks: frames spread over {', '.join(c.url for c in comfy)}", flush=True)
            else:
                comfy = comfy_client(config.comfy.light[0], run_dir)
            folders = {}
            if from_cache:
                # Under `walk` every frame's masks were asked once from the frame alone (`stages.samcache`), so no stage
                # here changes what SAM was asked; they are copied in, not asked again.
                from aomma.data.capture import open_run_capture
                from aomma.stages import samcache

                kept = [f for f in frames if f.name in read]
                copied = samcache.copy_to_run(run_dir, kept, open_run_capture(run_dir), I.FRAMES_DIR, I.SEGMENT_LONG_PX)
                print(f"masks: {copied} frames copied from the capture's kept masks", flush=True)
                for f in kept:
                    note_made(run_dir, f"{I.FRAMES_DIR}/{f.name}/{MK.SAM_FILE}", "masks-kept",
                              inputs=[f"{I.FRAMES_DIR}/{f.name}/input.jpg", f"frame {f.name}"],
                              prompting=samcache.PROMPTING)
                folders = {f.name: run_dir / I.FRAMES_DIR / f.name for f in kept}
                extra = []
            words = names(run_dir, frames, config) if MK.NAMED_PROMPTS else None
            for group, where in (() if folders else ((frames, I.FRAMES_DIR), (extra, I.ASSOCIATION_DIR))):
                for f in group:
                    if not (run_dir / where / f.name / "input.jpg").exists():
                        _write_input(f, run_dir / where / f.name)
                        note_made(run_dir, f"{where}/{f.name}/input.jpg", "association-photo",
                                  inputs=[f"frame {f.name}"], long_px=I.SEGMENT_LONG_PX)
                group = [f for f in group if f.name in read]
                if not group:
                    continue
                made = MK.build(run_dir, group, fused.points[off], comfy, where,
                                fused.normals[off] if MK.PROMPT_INSIDE else None, words=words)
                made_names, servers, moved = made.pop("frames_made"), made.pop("servers"), made.pop("moved")
                print(f"masks ({where}): {made}", flush=True)
                for line in moved:
                    print(f"masks ({where}): asked again elsewhere: {line}", flush=True)
                for f in (f for f in group if f.name in made_names):
                    note_made(run_dir, f"{where}/{f.name}/{MK.SAM_FILE}", "masks", server=servers[f.name],
                              inputs=[F.POINTS_FILE, fusedshell.SHELL_FILE, f"{where}/{f.name}/input.jpg"])
                folders |= {f.name: run_dir / where / f.name for f in group}
        masks_on_disk = _MasksOnDisk(folders)
        cell_label, record = I.build(fused, planes, found, frames + extra, sam=masks_on_disk)
        for file in I.write_held(run_dir, folders, frames + extra, masks_on_disk, cell_label, record):
            note_made(run_dir, file, "instances-held", inputs=[F.POINTS_FILE, I.CELLS_FILE, I.INSTANCES_FILE,
                                                               str(Path(file).parent / MK.SAM_FILE)])
        source = f"{I.FRAMES_DIR}/*/{MK.SAM_FILE}"
        if extra:
            source += f", {I.ASSOCIATION_DIR}/*/{MK.SAM_FILE}"
    else:
        panoptic = {f.name: I.read_panoptic(run_dir / I.FRAMES_DIR / f.name) for f in frames}
        cell_label, record = I.build(fused, planes, found, frames, panoptic)
        source = f"{I.FRAMES_DIR}/*/{I.PANOPTIC_FILE}"
    I.write(cell_label, record, run_dir)
    for file in (I.INSTANCES_FILE, I.CELLS_FILE):
        note_made(run_dir, file, "instances", inputs=[F.POINTS_FILE, F.NORMALS_FILE, F.COUNTS_FILE,
                                                      fusedshell.SHELL_FILE, source])
    return record


@stage("meaning")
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

        # Only the frames the stage read have masks to draw (an instance's segments lie in no other frame).
        read = record.mask_frames if record.mask_frames is not None else list(given)
        sam = {n: MK.FrameMasks.read(run_dir / I.FRAMES_DIR / n).masks for n in read if n in given}
    held = None
    if M.OUTLINE_HELD and record.held:
        held = {n: I.read_held(run_dir / I.FRAMES_DIR / n) for n in given
                if (run_dir / I.FRAMES_DIR / n / record.held).exists()}
    frames = M.Frames(given, segments,
                      {n: f.upsampled_depth((segments[n].shape[1], segments[n].shape[0])) for n, f in given.items()},
                      {n: Image.open(run_dir / I.FRAMES_DIR / n / "input.jpg") for n in given}, sam, held)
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


@stage("shape")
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


@stage("twin")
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
