"""Commands that build or change a run folder: the staged steps, the single stages, labels, and the
checks of a built scene. Each one runs a function from `aomma.pipeline` (or a stage) on the run.
"""

import argparse
from datetime import datetime
from pathlib import Path

from aomma.commands import FOREGROUND_HELP
from aomma.config import DEFAULT_CONFIG, load_config
from aomma.ops import background
from aomma.pipeline.assets import asset, assets
from aomma.pipeline.checks import collisions, depth_check
from aomma.pipeline.large import large
from aomma.pipeline.photo import demo, layout, perceive, split
from aomma.pipeline.placement import pose
from aomma.pipeline.room_assets import add_ceiling
from aomma.pipeline.shell import shell
from aomma.pipeline.small import small, small_models
from aomma.pipeline.squareup import square_up
from aomma.pipeline.staged import box_layout, staged
from aomma.provenance import new_run, note_code
from aomma.services import comfy_client, vlm_for
from aomma.vlm.ledger import Ledger


def add_parsers(sub: argparse._SubParsersAction) -> None:
    """Add the commands that build or change a run folder."""
    p = sub.add_parser("demo", help="compose and render a hand-authored proxy scene")
    p.set_defaults(run=_run_demo)
    p = sub.add_parser("staged", help="a photo through the layout-first build steps: shell, large and small items' masks, labels, relook, box layout (no models); picks up a run left part-way")
    p.add_argument("target", type=Path, help="a photo, or an existing run folder to pick up")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.add_argument("--foreground", action="store_true", help=FOREGROUND_HELP)
    p.set_defaults(run=_run_staged)
    p = sub.add_parser("venue-shell", help="a per-venue (dense) run's fused depth and the shell from it: fused_*.npy, shell.json, shell.usda; --fuse-again redoes the fusion")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders")
    p.add_argument("--fuse-again", action="store_true", help="fuse the frames again even where the run has fused cells")
    p.set_defaults(run=_run_venue_shell)
    p = sub.add_parser("venue-instances", help="a per-venue (dense) run's things as instances in 3D: each given frame segmented, the masks lifted onto the fused cells and linked by label; instances.json, instance_cells.npy (the shell first where it is not built)")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders")
    p.set_defaults(run=_run_venue_instances)
    p = sub.add_parser("venue-meaning", help="what each of a per-venue (dense) run's instances is: one VLM question per instance on up to two views the geometry chose, outlined; meaning.json (the instances first where they are not found yet)")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.set_defaults(run=_run_venue_meaning)
    p = sub.add_parser("venue-shape", help="each of a per-venue (dense) run's instances as an upright box fitted to its fused cells, stood on the level measured under it and backed onto a wall it stands against; shape.json (the instances first where they are not found yet)")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders")
    p.set_defaults(run=_run_venue_shape)
    p = sub.add_parser("venue-twin", help="a per-venue (dense) run's twin: the shell's built cells and one box per instance, leaving out instances called part of the room; twin.usda (score it with e2e-score2 --scene twin.usda) and twin.json (the boxes and meanings first where they are not made yet; the meanings ask the VLM)")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config, should the meanings be asked")
    p.add_argument("--replay-from", type=Path, help="a baseline score folder (e2e-score): each run reuses the replies "
                   "its venue's run there gave to questions asked the same way (vlm/replay.py), asking only the rest")
    p.set_defaults(run=_run_venue_twin)
    p = sub.add_parser("shell", help="first stage of a staged run: survey a photo and build only the room (floor, walls, built-ins)")
    p.add_argument("target", type=Path, help="a photo, or an existing run folder to build again")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.add_argument("--foreground", action="store_true", help=FOREGROUND_HELP)
    p.set_defaults(run=_run_shell_or_large)
    p = sub.add_parser("large", help="second stage of a staged run: list, model and place the furniture and appliances inside the shell")
    p.add_argument("target", type=Path, help="a photo, or a run folder (its shell is built first if it has none)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.add_argument("--foreground", action="store_true", help=FOREGROUND_HELP)
    p.set_defaults(run=_run_shell_or_large)
    p = sub.add_parser("small", help="gate 3: list and segment a run's small items, support by support (no models); writes small_survey.json and masks")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.set_defaults(run=_run_small)
    p = sub.add_parser("relook", help="after the small items and the labels: list what a panoptic segmenter flags as unclaimed and no mask took; adds masks and survey entries, labels again; writes relook.json, debug/relook.jpg")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.add_argument("--off-wall-only", action="store_true",
                   help="ask only about what the run calls wall but stands in front of its built wall, behind a step; keeps the earlier relook's entries; writes relook_off_wall.json")
    p.set_defaults(run=_run_relook)
    p = sub.add_parser("small-models", help="gate 5: generate and pose a model for each small item the box layout built as a box (not one thinner than the depth's spread)")
    p.add_argument("run_dir", type=Path)
    p.add_argument("object_ids", nargs="*", help="items to do (default: all)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.set_defaults(run=_run_small_models)
    p = sub.add_parser("boxes", help="gate 4: every large and small item as a box in the shell, from the label map, stood on its support (no models)")
    p.add_argument("runs", type=Path, nargs="+")
    p.set_defaults(run=_run_boxes)
    p = sub.add_parser("labels", help="one label for every pixel of each run's photo, from its masks; writes labels.png, labels.json, debug/labels.jpg")
    p.add_argument("runs", type=Path, nargs="+")
    p.set_defaults(run=_run_labels)
    p = sub.add_parser("perceive", help="inventory, segment and estimate depth for a photo")
    p.add_argument("image", type=Path)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.set_defaults(run=_run_perceive)
    p = sub.add_parser("layout", help="build a proxy-box USD scene from a perceived run")
    p.add_argument("run_dir", type=Path)
    p.set_defaults(run=_run_layout)
    p = sub.add_parser("asset", help="generate a 3D model for one object and swap it into the scene")
    p.add_argument("run_dir", type=Path)
    p.add_argument("object_id")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.set_defaults(run=_run_asset)
    p = sub.add_parser("assets", help="generate and place models for every object in a run")
    p.add_argument("run_dir", type=Path)
    p.add_argument("object_ids", nargs="*", help="objects to do (default: all)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.set_defaults(run=_run_assets)
    p = sub.add_parser("pose", help="fit rotation, scale and position of generated assets to the photo")
    p.add_argument("run_dir", type=Path)
    p.add_argument("object_ids", nargs="*", help="objects to solve (default: all with a generated asset)")
    p.set_defaults(run=_run_pose)
    p = sub.add_parser("ceiling", help="give a finished staged run a ceiling: segment it if need be, build it, render")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.set_defaults(run=_run_ceiling)
    p = sub.add_parser("square-up", help="square a staged run's built-ins with its walls and its large items with each other")
    p.add_argument("run_dir", type=Path)
    p.set_defaults(run=_run_square_up)
    p = sub.add_parser("collisions", help="find generated models in a run that pass through each other")
    p.add_argument("run_dir", type=Path)
    p.set_defaults(run=_run_collisions)
    p = sub.add_parser("depth-check", help="compare the whole scene, as placed, with the photo's depth map")
    p.add_argument("run_dir", type=Path)
    p.set_defaults(run=_run_depth_check)
    p = sub.add_parser("split", help="look again at suspect inventory entries and list separately the things each covers")
    p.add_argument("run_dir", type=Path)
    p.add_argument("object_ids", nargs="*", help="entries to look at (default: those whose box the masks leave mostly uncovered)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.set_defaults(run=_run_split)


def _run_demo(args: argparse.Namespace) -> None:
    """`aomma demo`."""
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    demo(Path("runs") / f"{stamp}-demo")


def _run_staged(args: argparse.Namespace) -> None:
    """`aomma staged`."""
    run_dir = args.target if args.target.is_dir() else new_run(args.target)
    with background.recorded(run_dir / background.PID):
        staged(run_dir, args.config, args.vlm)


def _run_venue_shell(args: argparse.Namespace) -> None:
    """`aomma venue-shell`."""
    from aomma.pipeline import venue

    for run_dir in args.runs:
        note_code(run_dir, "venue-shell")
        if args.fuse_again:
            venue.fuse(run_dir)
        found = venue.shell(run_dir)
        floor, ceiling = found["floor"], found["ceiling"]
        print(f"{run_dir.name}: floor {'%.3f m' % floor['level'] if floor.get('found') and not floor.get('refused') else 'none'}, "
              f"ceiling {'%.3f m' % ceiling['level'] if ceiling.get('found') and not ceiling.get('refused') else 'none'}, "
              f"{found['walls']['kept']} walls", flush=True)


def _run_venue_instances(args: argparse.Namespace) -> None:
    """`aomma venue-instances`."""
    from aomma.pipeline import venue

    for run_dir in args.runs:
        note_code(run_dir, "venue-instances")
        found = venue.instances(run_dir)
        named = sum(i.label is not None for i in found.instances)
        print(f"{run_dir.name}: {found.off_shell} of {found.cells} cells off the shell, {found.segments} segments in "
              f"{found.groups} groups, {len(found.instances)} instances ({named} named by masks)", flush=True)


def _run_venue_meaning(args: argparse.Namespace) -> None:
    """`aomma venue-meaning`."""
    from collections import Counter

    from aomma.pipeline import venue

    config = load_config(args.config)
    for run_dir in args.runs:
        note_code(run_dir, "venue-meaning")
        found = venue.meaning(run_dir, config, args.vlm)
        kinds = Counter(m.kind for m in found.meanings if m.kind)
        unasked = sum(m.kind is None for m in found.meanings)
        print(f"{run_dir.name}: {len(found.meanings)} instances, {found.asks} asks, {unasked} not seen well enough to "
              f"ask; " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()), flush=True)


def _run_venue_shape(args: argparse.Namespace) -> None:
    """`aomma venue-shape`."""
    from collections import Counter

    from aomma.pipeline import venue

    for run_dir in args.runs:
        note_code(run_dir, "venue-shape")
        found = venue.shape(run_dir)
        stood = Counter(b.stood for b in found.boxes)
        turned = Counter(b.heading for b in found.boxes)
        print(f"{run_dir.name}: {len(found.boxes)} boxes; stood on " + ", ".join(f"{k} {n}" for k, n in stood.most_common())
              + "; heading from " + ", ".join(f"{k} {n}" for k, n in turned.most_common()), flush=True)


def _run_venue_twin(args: argparse.Namespace) -> None:
    """`aomma venue-twin`."""
    from aomma.pipeline import venue

    config = load_config(args.config)
    for run_dir in args.runs:
        note_code(run_dir, "venue-twin")
        replay_from = None
        if args.replay_from is not None:
            from aomma.data.views import run_scan
            from aomma.vlm.replay import baseline_run

            capture, _ = run_scan(run_dir)
            replay_from = baseline_run(args.replay_from, getattr(capture, "video_id", capture.name))
            if replay_from is None:
                print(f"{run_dir.name}: the baseline scored no run of this venue; every question is asked", flush=True)
        found = venue.twin(run_dir, config, args.vlm, replay_from)
        left = sum(len(v) for v in found.left_out.values())
        print(f"{run_dir.name}: " + ", ".join(f"{n} {k}" for k, n in sorted(found.planes.items()))
              + f", {len(found.boxed)} boxes; {left} instances left out", flush=True)


def _run_shell_or_large(args: argparse.Namespace) -> None:
    """`aomma shell / large`."""
    run_dir = args.target if args.target.is_dir() else new_run(args.target)
    with background.recorded(run_dir / background.PID):
        (shell if args.command == "shell" else large)(run_dir, args.config, args.vlm)


def _run_small(args: argparse.Namespace) -> None:
    """`aomma small`."""
    for run_dir in args.runs:
        note_code(run_dir, "small")
        with background.recorded(run_dir / background.PID):
            small(run_dir, args.config, args.vlm)


def _run_relook(args: argparse.Namespace) -> None:
    """`aomma relook`."""
    from aomma.stages.relook import describe as describe_relook
    from aomma.stages.relook import predict, relook

    config = load_config(args.config)
    if not args.off_wall_only:
        predict(args.runs)
    failed = []
    for run_dir in args.runs:
        note_code(run_dir, "relook")
        # A run that can't be looked at again (no masks: its shell failed) is reported and the rest go on.
        try:
            with background.recorded(run_dir / background.PID):
                ledger = Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)
                result = relook(run_dir, vlm_for(config, args.vlm, run_dir), ledger, comfy_client(config.comfy.light[0], run_dir),
                                off_wall_only=args.off_wall_only)
        except SystemExit as why:
            print(why, flush=True)
            failed.append(run_dir)
            continue
        print(describe_relook(run_dir, result), flush=True)
    if failed:
        raise SystemExit(f"relook failed on {len(failed)} of {len(args.runs)} runs: {', '.join(str(r) for r in failed)}")


def _run_small_models(args: argparse.Namespace) -> None:
    """`aomma small-models`."""
    small_models(args.run_dir, args.object_ids, args.config)


def _run_boxes(args: argparse.Namespace) -> None:
    """`aomma boxes`."""
    for run_dir in args.runs:
        note_code(run_dir, "boxes")
        print(f"== {run_dir}", flush=True)
        box_layout(run_dir)


def _run_labels(args: argparse.Namespace) -> None:
    """`aomma labels`."""
    from aomma.stages.labels import describe, label_run

    failed = []
    for run_dir in args.runs:
        note_code(run_dir, "labels")
        # A run with nothing to label (no masks: its shell failed) is reported and the rest go on.
        try:
            print(describe(run_dir, label_run(run_dir)), flush=True)
        except SystemExit as why:
            print(why, flush=True)
            failed.append(run_dir)
    if failed:
        raise SystemExit(f"labels failed on {len(failed)} of {len(args.runs)} runs: {', '.join(str(r) for r in failed)}")


def _run_perceive(args: argparse.Namespace) -> None:
    """`aomma perceive`."""
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    perceive(args.image, Path("runs") / f"{stamp}-{args.image.stem}", args.config, args.vlm)


def _run_layout(args: argparse.Namespace) -> None:
    """`aomma layout`."""
    layout(args.run_dir)


def _run_asset(args: argparse.Namespace) -> None:
    """`aomma asset`."""
    asset(args.run_dir, args.object_id, args.config)


def _run_assets(args: argparse.Namespace) -> None:
    """`aomma assets`."""
    assets(args.run_dir, args.object_ids, args.config)


def _run_pose(args: argparse.Namespace) -> None:
    """`aomma pose`."""
    pose(args.run_dir, args.object_ids)


def _run_ceiling(args: argparse.Namespace) -> None:
    """`aomma ceiling`."""
    add_ceiling(args.run_dir, args.config)


def _run_square_up(args: argparse.Namespace) -> None:
    """`aomma square-up`."""
    square_up(args.run_dir)


def _run_collisions(args: argparse.Namespace) -> None:
    """`aomma collisions`."""
    collisions(args.run_dir)


def _run_depth_check(args: argparse.Namespace) -> None:
    """`aomma depth-check`."""
    depth_check(args.run_dir)


def _run_split(args: argparse.Namespace) -> None:
    """`aomma split`."""
    split(args.run_dir, args.object_ids, args.config, args.vlm)
