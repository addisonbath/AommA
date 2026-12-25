"""Commands that judge and score built runs: each gate's judge, scenes merged across shots, the
end-to-end scores and their comparisons, and the acceptance check.

Held-out runs give aggregate numbers only: their per-venue results stay in files for the user.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from aomma.commands import runs_listed
from aomma.config import DEFAULT_CONFIG, load_config
from aomma.services import QUEUE, any_held_out


def add_parsers(sub: argparse._SubParsersAction) -> None:
    """Add the commands that judge and score built runs."""
    p = sub.add_parser("shell-check", help="each per-venue run's shell (shell.json) against the laser truth's (frozen once per capture beside the video) and CA-1M's structure, with coverage of what the given frames saw, the LiDAR's version beside it; writes <into>/shell_check.jsonl; held-out runs print means only")
    p.add_argument("runs", type=Path, nargs="*", help="per-venue run folders with a shell")
    p.add_argument("--runs-from", type=Path, action="append", default=[],
                   help="a file naming run folders, one a line, as a round's import log does (repeatable)")
    p.add_argument("--into", type=Path, required=True, help="folder for shell_check.jsonl")
    p.set_defaults(run=_run_shell_check)
    p = sub.add_parser("venue-built", help="each per-venue run's venue built: the share of ARKit's mesh of the whole walk within 5 cm of its twin, beside the share its fused frames allowed (scoring/venuebuilt.py); writes <into>/venue_built.jsonl; held-out runs print means only")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders with a twin")
    p.add_argument("--into", type=Path, required=True, help="folder for venue_built.jsonl")
    p.add_argument("--scene", default="twin.usda", help="the run's scene to measure (default twin.usda)")
    p.set_defaults(run=_run_venue_built)
    p = sub.add_parser("instance-check", help="each per-venue run's instances (instances.json) against ARKitScenes' annotated boxes: found, merged, impure, split, missed; writes <into>/instance_check.jsonl; held-out runs print totals only")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders with instances")
    p.add_argument("--into", type=Path, required=True, help="folder for instance_check.jsonl")
    p.set_defaults(run=_run_instance_check)
    p = sub.add_parser("twin-form", help="each per-venue run's twin (twin.usda) against the twin's form: the shell's planes and one box per instance, nothing else (scoring/form.py); writes <into>/twin_form.jsonl; held-out runs print totals only; exits 1 if any twin is out of form")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders with a twin")
    p.add_argument("--into", type=Path, required=True, help="folder for twin_form.jsonl")
    p.set_defaults(run=_run_twin_form)
    p = sub.add_parser("object-check", help="each per-venue run's twin against ARKitScenes' annotated objects, by place alone: of the objects the inputs saw, how many a box stands for (one to one, 3D IoU 0.25), and how many of the twin's boxes stand for one (scoring/objects.py); writes <into>/object_check.jsonl; held-out runs print totals only")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders with a twin")
    p.add_argument("--into", type=Path, required=True, help="folder for object_check.jsonl")
    p.set_defaults(run=_run_object_check)
    p = sub.add_parser("object-key", help="each per-venue run's twin against CA-1M's exhaustive boxes (scoring/objectkey.py): recall at IoU 0.25 matched one to one, by size; splits and merges; precision over annotated space; writes <into>/totals.json, and object_key.jsonl per venue except for held-out runs, which print and write totals only")
    p.add_argument("runs", type=Path, nargs="*", help="per-venue run folders with a twin")
    p.add_argument("--runs-from", type=Path, action="append", default=[],
                   help="a file naming run folders, one a line (repeatable)")
    p.add_argument("--into", type=Path, required=True, help="folder for totals.json and object_key.jsonl")
    p.set_defaults(run=_run_object_key)
    p = sub.add_parser("meaning-check", help="each per-venue run's meanings (meaning.json) against ARKitScenes' annotated labels: per object an instance holds, its kind right, wrong or unasked, beside the panoptic label's; writes <into>/meaning_check.jsonl; held-out runs print totals only")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders with meanings")
    p.add_argument("--into", type=Path, required=True, help="folder for meaning_check.jsonl")
    p.set_defaults(run=_run_meaning_check)
    p = sub.add_parser("shape-check", help="each per-venue run's boxes (shape.json) against ARKitScenes' annotated boxes: per object an instance holds, the overlap, centre, heading and size errors; writes <into>/shape_check.jsonl; held-out runs print totals only")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue run folders with boxes")
    p.add_argument("--into", type=Path, required=True, help="folder for shape_check.jsonl")
    p.set_defaults(run=_run_shape_check)
    p = sub.add_parser("judge-models", help="each run's posed models against the scan's reference items, by gate 4's matching and bars (gate 5); writes <run>/judge_models.json")
    p.add_argument("runs", type=Path, nargs="+")
    p.set_defaults(run=_run_judge_models)
    p = sub.add_parser("judge-boxes", help="each run's box layout against the scan's reference items (gate 4); writes <run>/judge_boxes.json")
    p.add_argument("runs", type=Path, nargs="+")
    p.set_defaults(run=_run_judge_boxes)
    p = sub.add_parser("judge-small", help="each run's label map against its shot's small-item reference (gate 3); writes <run>/judge_small.json")
    p.add_argument("runs", type=Path, nargs="+")
    p.set_defaults(run=_run_judge_small)
    p = sub.add_parser("judge-large", help="each run's label map against its shot's large-item reference, pixel by pixel (gate 2); writes <run>/judge_large.json")
    p.add_argument("runs", type=Path, nargs="+")
    p.set_defaults(run=_run_judge_large)
    p = sub.add_parser("judge-shell", help="each run's label map against its shot's shell reference, pixel by pixel (gate 1); writes <run>/judge_shell.json")
    p.add_argument("runs", type=Path, nargs="+")
    p.set_defaults(run=_run_judge_shell)
    p = sub.add_parser("scene", help="a scan's input shots as one scene: items matched across shots, one box each; writes <into>/<scan>/scene.json")
    p.add_argument("runs", type=Path, nargs="*", help="runs, one per shot (or give --round and --step)")
    p.add_argument("--round", type=Path, help="a round folder: take the runs of its --step")
    p.add_argument("--step", help="the round's step whose runs to take (e.g. base)")
    p.add_argument("--into", type=Path, help="where to write (default: <round>/scene-<step>, else lab/scene)")
    p.add_argument("--confirm", action="store_true", help="allow a held-out scan (only to confirm a committed change; prints counts only)")
    p.set_defaults(run=_run_scene)
    p = sub.add_parser("judge-scene", help="a scan's scene boxes against the reference items, beside each shot's alone and gate 4 boxes (gate 4, several shots); writes <scene>/judge_scene.json")
    p.add_argument("scenes", type=Path, nargs="*", help="scene folders (<round>/scene-<step>/<scan>), or give --round and --step")
    p.add_argument("--round", type=Path, help="a round folder: judge every scan of its scene-<step>")
    p.add_argument("--step", help="the round's step whose scenes to judge (e.g. base)")
    p.add_argument("--confirm", action="store_true", help="allow a held-out scan (only to confirm a committed change; prints counts only)")
    p.set_defaults(run=_run_judge_scene)
    p = sub.add_parser("score", help="judge capture runs at views of their scan they were not given; adds rows to <into>/results.jsonl")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--keyframes", type=int, default=4, help="keyframes scored from each distance group (default 4)")
    p.add_argument("--into", type=Path, help="folder for results.jsonl and the pictures (default lab/<stamp>-score)")
    p.add_argument("--label", default="", help='put on every row, to tell scorings of the same runs apart (e.g. "after review")')
    p.add_argument("--scene", choices=["scene", "boxes", "diorama"], default="scene",
                   help="what to score: scene.usda and its models (default), boxes: gate 4's box layout (boxes.usda), "
                        "or diorama: the run's own depth unprojected with the photo on it (lab/diorama.py)")
    p.add_argument("--small-items", action="store_true",
                   help="also score each of gate 3's reference small items on its own pixels: outline, colour and depth (renders colour too)")
    p.add_argument("--small-match", type=Path,
                   help="with --small-items, one match per shot shared by every scene (aomma small-match's file)")
    p.set_defaults(run=_run_score)
    p = sub.add_parser("small-shape", help="small items' 3D shape against the scan's LiDAR, as placed, moved, and with an oracle pose (rows in <into>/results.jsonl)")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--small-match", type=Path, required=True, help="aomma small-match's file: one match per shot shared by every scene")
    p.add_argument("--into", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--reference", choices=["shots", "views"], default="shots", help="the item's measured surface: its reference shots' LiDAR, or refs/<scan>/small_views/ (aomma ref-views)")
    p.set_defaults(run=_run_small_shape)
    p = sub.add_parser("small-match", help="from scorings with --small-items, one match of small items per shot shared by every scene (JSON)")
    p.add_argument("results", type=Path, help="results.jsonl holding every scene's scoring")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_run_small_match)
    p = sub.add_parser("e2e-score", help="the end-to-end score (specs/score.md): runs' scenes at their capture's reference shots, against LiDAR and laser; writes <into>/views.jsonl, venues.json")
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--into", type=Path, required=True)
    p.add_argument("--scene", default="boxes.usda", help="the run's scene file to score (boxes.usda: no models)")
    p.add_argument("--runs-from", type=Path, action="append", default=[],
                   help="also score the run folders listed in this file, one a line (an earlier round's import log)")
    p.set_defaults(run=_run_e2e_score)
    p = sub.add_parser("capture-mesh", help="write each run's capture's own mesh (ARKit's) into the run as capture_mesh.usda, for e2e-score --scene: a baseline that costs nothing")
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--runs-from", type=Path, action="append", default=[], help="run folders listed in this file")
    p.set_defaults(run=_run_capture_mesh)
    p = sub.add_parser("pose-drift", help="how far ARKit's poses disagree across each run's recording, by its laser depth (data.posedrift); writes <into>/<video>.json and summary.json")
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--runs-from", type=Path, action="append", default=[], help="run folders listed in this file")
    p.add_argument("--into", type=Path, required=True)
    p.add_argument("--every", type=int, default=1, help="every n-th high-resolution keyframe (the shots always)")
    p.set_defaults(run=_run_pose_drift)
    p = sub.add_parser("e2e-compare", help="two e2e-score folders paired by venue, input and view (specs/score.md, Comparing two arms): after minus before with a venue-bootstrap interval; writes <after>/compare.json")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--one-sided", action="store_true", help="the one-sided 80%% interval (val's confirm)")
    p.add_argument("--drop", action="append", default=[], metavar="VENUE:INPUT",
                   help="leave this input out of both arms (repeatable): a figure read beside the full comparison")
    p.add_argument("--into", type=Path, help="write compare.json here instead of into <after>")
    p.add_argument("--conditions-differ", action="store_true",
                   help="the arms were built under different conditions (dense against dense+assoc): pair them by "
                        "venue, input, view and reference alone; without it a condition mismatch is refused")
    p.set_defaults(run=_run_e2e_compare)
    p = sub.add_parser("e2e-accept", help="the acceptance rule (config/protocol.json) on an e2e-compare result: accepted, rejected or undecided; writes accept-<split>.json beside it; exits 1 unless accepted")
    p.add_argument("comparison", type=Path, help="an e2e-compare compare.json, or the folder holding it")
    p.add_argument("--split", choices=("dev", "val"), required=True)
    p.set_defaults(run=_run_e2e_accept)
    p = sub.add_parser("e2e-score2", help="the second end-to-end scorer (score2.py, written apart from the first from specs/score.md): score runs into a folder; writes views.jsonl, venues.json, score.json")
    p.add_argument("runs", nargs="*", type=Path)
    p.add_argument("--into", type=Path, required=True)
    p.add_argument("--runs-from", type=Path, action="append", default=[], help="a file naming run folders, one a line (repeatable)")
    p.add_argument("--scene", default="boxes.usda")
    p.set_defaults(run=_run_e2e_score2)
    p = sub.add_parser("e2e-compare2", help="two e2e-score2 folders compared by the second scorer, each reference and variant apart (after minus before, negative better); writes <after>/compare2.json")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--seed", type=int, default=20261204,
                   help="the bootstrap's seed; the default is the splits' seed, the same fixed default e2e-compare uses, so neither scorer's seed is picked after seeing results")
    p.add_argument("--one-sided", action="store_true", help="the one-sided 80%% bound (val's confirm)")
    p.set_defaults(run=_run_e2e_compare2)
    p = sub.add_parser("e2e-pair", help="two e2e-score folders side by side, paired by venue, input, view and reference whatever their conditions (the input ladder's columns): per input or per view, each arm's mean capped_cm, capped_seen_cm over views both score, coverage")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--by", choices=("input", "view"), default="input")
    p.set_defaults(run=_run_e2e_pair)
    p = sub.add_parser("ask-replay", help="ask runs' recorded VLM questions again (askreplay.py) and count how often the decision changes, per kind of ask; writes <into>/replies.jsonl, summary.json, summary.txt")
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--into", type=Path, required=True)
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--seed", type=int, required=True, help="the order of asking (and the partners alongside)")
    p.add_argument("--alongside", action="store_true", help="send a different recorded ask at the same moment")
    p.add_argument("--vlm", default="", help="put every ask to this configured model instead of the recorded one")
    p.add_argument("--runs-from", type=Path, action="append", default=[], help="a file naming run folders, one a line")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.set_defaults(run=_run_ask_replay)


def _run_judge_models(args: argparse.Namespace) -> None:
    """`aomma judge-models`."""
    from aomma.judges.judgemodels import describe as describe_models
    from aomma.judges.judgemodels import judge_run as judge_models

    for run_dir in args.runs:
        print(describe_models(run_dir, judge_models(run_dir)))


def _run_judge_boxes(args: argparse.Namespace) -> None:
    """`aomma judge-boxes`."""
    from aomma.judges.judgeboxes import describe as describe_boxes
    from aomma.judges.judgeboxes import judge_run as judge_boxes

    for run_dir in args.runs:
        print(describe_boxes(run_dir, judge_boxes(run_dir)))


def _run_judge_small(args: argparse.Namespace) -> None:
    """`aomma judge-small`."""
    from aomma.judges.judgesmall import describe as describe_small
    from aomma.judges.judgesmall import judge_run as judge_small

    marked = []
    for run_dir in args.runs:
        result = judge_small(run_dir)
        print(describe_small(run_dir, result))
        if result.get("marked"):
            marked.append(result["marked"])
    if marked:
        found, real = sum(m["found"] for m in marked), sum(m["real"] for m in marked)
        print(f"hand-marked small things, {len(marked)} shots: {found} of {real} found ({100 * found / max(1, real):.0f}%)")


def _run_judge_large(args: argparse.Namespace) -> None:
    """`aomma judge-large`."""
    from aomma.judges.judgelarge import describe as describe_large
    from aomma.judges.judgelarge import judge_run as judge_large

    for run_dir in args.runs:
        print(describe_large(run_dir, judge_large(run_dir)))


def _run_judge_shell(args: argparse.Namespace) -> None:
    """`aomma judge-shell`."""
    from aomma.judges.judgeshell import describe as describe_shell
    from aomma.judges.judgeshell import judge_run

    for run_dir in args.runs:
        print(describe_shell(run_dir, judge_run(run_dir)))


def _run_scene(args: argparse.Namespace) -> None:
    """`aomma scene`."""
    from aomma.ops.rounds import held_out_scans
    from aomma.pipeline.scene import build as build_scene
    from aomma.pipeline.scene import by_scan, runs_of_round
    from aomma.pipeline.scene import describe as describe_scene

    runs = list(args.runs)
    if args.round:
        if not args.step:
            raise SystemExit("--round needs --step")
        runs += runs_of_round(args.round, args.step)
    if not runs:
        raise SystemExit("no runs given")
    into = args.into or (args.round / f"scene-{args.step}" if args.round else Path("lab") / "scene")
    held = held_out_scans()
    for scan_name, scan_runs in sorted(by_scan(runs).items()):
        if scan_name in held and not args.confirm:
            raise SystemExit(f"{scan_name} is held out (lab/held_out.toml): give --confirm, and only to confirm a committed change")
        result = build_scene(scan_runs, into / scan_name)
        if scan_name in held:
            items = result["items"]
            print(f"== {scan_name} (held out): {len(items)} scene items, {sum(not i['one_view'] for i in items)} seen by two or more shots")
        else:
            print(describe_scene(result))


def _run_judge_scene(args: argparse.Namespace) -> None:
    """`aomma judge-scene`."""
    from aomma.judges.judgescene import describe as describe_judged
    from aomma.judges.judgescene import judge_dir
    from aomma.ops.rounds import held_out_scans

    scenes = list(args.scenes)
    if args.round:
        if not args.step:
            raise SystemExit("--round needs --step")
        scenes += sorted(p.parent for p in (args.round / f"scene-{args.step}").glob("*/scene.json"))
    if not scenes:
        raise SystemExit("no scenes given")
    held = held_out_scans()
    for scene_dir in scenes:
        scan_name = json.loads((scene_dir / "scene.json").read_text())["scan"]
        if scan_name in held and not args.confirm:
            raise SystemExit(f"{scan_name} is held out (lab/held_out.toml): give --confirm, and only to confirm a committed change")
        result = judge_dir(scene_dir)
        if scan_name in held:
            counts = result["counts"]["large"]
            print(f"== {scan_name} (held out): {counts['seen']} large reference items seen; several shots: {counts['several']['judged']}"
                  f" judged, bars pass scene {counts['several']['scene_pass']}, alone any {counts['several']['alone_any_pass']}")
        else:
            print(describe_judged(result))


def _run_score(args: argparse.Namespace) -> None:
    """`aomma score`."""
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    from aomma.scoring.scoring import score

    print(f"-> {score(args.runs, args.into or Path('lab') / f'{stamp}-score', args.keyframes, label=args.label, scene=args.scene, small_items=args.small_items, small_match=args.small_match)}")


def _run_small_shape(args: argparse.Namespace) -> None:
    """`aomma small-shape`."""
    from aomma.judges.smallshape import small_shape

    print(f"-> {small_shape(args.runs, args.small_match, args.into, args.label, reference=args.reference)}")


def _run_small_match(args: argparse.Namespace) -> None:
    """`aomma small-match`."""
    from aomma.scoring.scoring import joint_small_match

    args.out.write_text(json.dumps(joint_small_match(args.results), indent=2) + "\n")
    print(f"-> {args.out}")


def _run_e2e_score(args: argparse.Namespace) -> None:
    """`aomma e2e-score`."""
    from aomma.scoring import endtoend

    runs = [*args.runs, *runs_listed(args.runs_from)]
    if not runs:
        raise SystemExit("no runs to score")
    summary = endtoend.score_runs(runs, args.into, args.scene)
    _note_answered(runs, args.into)
    # Held-out runs' per-venue numbers stay in the folder's files (views.jsonl, venues.json), for the user only.
    print(endtoend.describe(summary, aggregate_only=any_held_out(runs)))


ANSWERED = "answered_by.json"


def _note_answered(runs: list[Path], into: Path) -> None:
    """Which models and Ollama versions answered the scored runs' asks, as one list for the folder (no run named, so
    a held-out run's name is not written again), for a comparison to refuse arms two servers answered."""
    from aomma.vlm import asks

    pairs = sorted({tuple(p) for run in runs for p in asks.answered_by(run)})
    into.mkdir(parents=True, exist_ok=True)
    (into / ANSWERED).write_text(json.dumps({"answered_by": [list(p) for p in pairs], "runs": len(runs)}) + "\n")


def _refuse_mixed(*folders: Path) -> None:
    """Refuse to compare score folders whose runs two models or Ollama versions answered (`vlm.asks.mixed`): a rebuild
    repeats exactly only under one. A folder scored before this was recorded is said so and not checked."""
    from aomma.vlm import asks

    found = {f: json.loads((f / ANSWERED).read_text())["answered_by"] for f in folders if (f / ANSWERED).is_file()}
    unrecorded = [str(f) for f in folders if f not in found]
    if unrecorded:
        print(f"which VLM answered is not recorded for {', '.join(unrecorded)}: not checked here "
              f"(aomma vlm-check on the runs)")
    if pairs := asks.mixed(list(found.values())):
        raise SystemExit("refused: the arms' asks were answered by " + "; ".join(f"{m} under Ollama {v or '?'}"
                                                                           for m, v in pairs)
                         + ". Compare only arms one model and one Ollama version answered.")


def _run_capture_mesh(args: argparse.Namespace) -> None:
    """`aomma capture-mesh`."""
    from aomma.usd.mesh import capture_mesh

    runs = [*args.runs, *runs_listed(args.runs_from)]
    if not runs:
        raise SystemExit("no runs given")
    for run in runs:
        print(capture_mesh(Path(run)), flush=True)


def _run_pose_drift(args: argparse.Namespace) -> None:
    """`aomma pose-drift`: one measure per recording, however many runs were made of it. Train and dev only: it reads
    every high-resolution frame of a recording, and prints per-venue numbers."""
    from aomma.data import posedrift
    from aomma.data.views import run_scan

    runs = [*args.runs, *runs_listed(args.runs_from)]
    if not runs:
        raise SystemExit("no runs given")
    if any_held_out(runs):
        raise SystemExit("pose-drift reads every frame of a recording and prints per-venue numbers: never on held-out runs")
    done: dict[str, dict] = {}
    for run in runs:
        capture, _ = run_scan(Path(run))
        if getattr(capture, "video_id", None) is None or capture.video_id in done:
            continue
        done[capture.video_id] = found = posedrift.write(capture, args.into, args.every)
        print(f"{capture.video_id}: {found.get('frames', 0)} frames, lateral median {found.get('lateral_median_cm')} cm,"
              f" p90 {found.get('lateral_p90_cm')} cm at {found.get('median_depth_m')} m", flush=True)
    medians = [v["lateral_median_cm"] for v in done.values() if v.get("frames")]
    (args.into / "summary.json").write_text(json.dumps({"recordings": done}, indent=1) + "\n")
    if medians:
        print(f"{len(medians)} recordings: median of their medians {sorted(medians)[len(medians) // 2]} cm, "
              f"largest {max(medians)} cm")


def _run_e2e_compare(args: argparse.Namespace) -> None:
    """`aomma e2e-compare`."""
    from aomma.scoring import endtoend

    _refuse_mixed(args.before, args.after)
    result = endtoend.compare_scores(args.before, args.after, args.seed, args.one_sided, args.drop,
                                     conditions_differ=args.conditions_differ)
    into = args.into or args.after
    into.mkdir(parents=True, exist_ok=True)
    (into / "compare.json").write_text(json.dumps(result, indent=1) + "\n")
    print(endtoend.describe_comparison(result))


def _run_e2e_accept(args: argparse.Namespace) -> None:
    """`aomma e2e-accept`."""
    from aomma.loop import acceptance

    path = args.comparison / "compare.json" if args.comparison.is_dir() else args.comparison
    verdict = acceptance.judge(json.loads(path.read_text()), args.split, acceptance.load())
    acceptance.write(verdict, path.parent / f"accept-{args.split}.json")
    print(acceptance.describe(verdict))
    if verdict.accepted is not True:
        raise SystemExit(1)


def _run_e2e_score2(args: argparse.Namespace) -> None:
    """`aomma e2e-score2`."""
    from aomma.scoring import score2

    runs = list(args.runs) + runs_listed(args.runs_from)
    if not runs:
        raise SystemExit("no runs given")
    print(score2.describe_scores(score2.score_runs(runs, args.into, args.scene)))
    _note_answered(runs, args.into)


def _run_e2e_compare2(args: argparse.Namespace) -> None:
    """`aomma e2e-compare2`."""
    from aomma.scoring import score2

    _refuse_mixed(args.before, args.after)
    print(score2.describe_comparisons(score2.compare_folders(args.before, args.after, args.seed, args.one_sided)))


def _run_e2e_pair(args: argparse.Namespace) -> None:
    """`aomma e2e-pair`."""
    from aomma.scoring import endtoend

    groups = endtoend.pair_rows(endtoend.read_rows(args.a), endtoend.read_rows(args.b), by_view=args.by == "view")
    print(endtoend.describe_pairs(args.a, args.b, groups))


def _run_ask_replay(args: argparse.Namespace) -> None:
    """`aomma ask-replay`."""
    from aomma.vlm import askreplay

    runs = [*args.runs, *runs_listed(args.runs_from)]
    if not runs:
        raise SystemExit("no runs to replay")
    found = askreplay.replay(runs, args.repeats, args.seed, args.into, load_config(args.config),
                             alongside=args.alongside, queue=QUEUE, vlm=args.vlm)
    print(askreplay.describe(found))


def _run_meaning_check(args: argparse.Namespace) -> None:
    """`aomma meaning-check`."""
    from collections import Counter

    from aomma.judges.meaningcheck import check

    held = any_held_out(args.runs)
    args.into.mkdir(parents=True, exist_ok=True)
    total = {k: Counter() for k in ("verdicts", "mask_label", "merged_counts", "in_no_box")}
    by_label, asks, objects = {}, 0, 0
    with open(args.into / "meaning_check.jsonl", "w") as out:
        for run_dir in args.runs:
            row = check(run_dir)
            out.write(json.dumps(row) + "\n")
            out.flush()
            for k in total:
                total[k].update(row[k])
            for label, c in row["by_label"].items():
                by_label.setdefault(label, Counter()).update(c)
            asks += row["asks"]
            objects += row["held"]
            if not held:
                v = row["verdicts"]
                print(f"{row['venue']}: {row['held']} objects held by an instance: right {v.get('right', 0)}, wrong "
                      f"{v.get('wrong', 0)}, unasked {v.get('unasked', 0)}; mask label right "
                      f"{row['mask_label'].get('right', 0)}; {row['asks']} asks", flush=True)
    show = lambda c: ", ".join(f"{k} {n}" for k, n in c.most_common())  # noqa: E731
    print(f"{len(args.runs)} venues, {asks} asks: {objects} annotated objects held by an instance; kind "
          f"{show(total['verdicts'])}; the mask's label {show(total['mask_label'])}; merged instances' counts "
          f"{show(total['merged_counts']) or 'none'}; instances in no box called {show(total['in_no_box'])}")
    if not held:
        for label, c in sorted(by_label.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"  {label:12s} {sum(c.values()):3d}: " + show(c))


def _run_shape_check(args: argparse.Namespace) -> None:
    """`aomma shape-check`."""
    import numpy as np

    from aomma.judges.shapecheck import check

    held = any_held_out(args.runs)
    args.into.mkdir(parents=True, exist_ok=True)
    judged = []

    def show(rows: list[dict]) -> str:
        pick = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
        size = np.median(np.array([r["size_m"] for r in rows], float), 0)
        return (f"overlap median {np.median(pick('iou')):.2f}, at least 0.5 in {np.mean(pick('iou') >= 0.5):.0%}; "
                f"centre {np.median(pick('centre_plan_m')):.3f} m in plan, {np.median(np.abs(pick('centre_up_m'))):.3f} up; "
                f"heading {np.median(pick('heading_deg')):.1f} deg (over 10: {int((pick('heading_deg') > 10).sum())}); "
                f"size, ours less theirs, {size[0]:+.3f} {size[1]:+.3f} {size[2]:+.3f} m; "
                f"bottom {np.median(np.abs(pick('bottom_m'))):.3f} m off")

    with open(args.into / "shape_check.jsonl", "w") as out:
        for run_dir in args.runs:
            row = check(run_dir)
            out.write(json.dumps(row) + "\n")
            out.flush()
            judged += row["objects"]
            found = [r for r in row["objects"] if r["verdict"] == "found"]
            if not held and found:
                print(f"{row['venue']}: {len(found)} found objects: {show(found)}", flush=True)
    print(f"{len(args.runs)} venues:")
    for verdict in ("found", "merged", "impure"):
        rows = [r for r in judged if r["verdict"] == verdict]
        if rows:
            print(f"  {verdict} {len(rows)}: {show(rows)}")


def _run_object_check(args: argparse.Namespace) -> None:
    """`aomma object-check`."""
    from dataclasses import asdict

    from aomma.scoring.objects import score_run

    held = any_held_out(args.runs)
    args.into.mkdir(parents=True, exist_ok=True)
    seen = matched = boxes = 0
    with open(args.into / "object_check.jsonl", "w") as out:
        for run_dir in args.runs:
            score = score_run(run_dir)
            if score is None:
                print(f"{run_dir.name}: no twin, or no annotations")
                continue
            out.write(json.dumps({**asdict(score), "recall_pct": score.recall_pct}) + "\n")
            seen, matched, boxes = seen + score.seen, matched + score.matched, boxes + score.boxes
            if not held:
                print(f"{score.venue}: {score.matched} of {score.seen} annotated objects seen held by a box; "
                      f"{score.boxes} boxes", flush=True)
    print(f"{len(args.runs)} runs: {matched} of {seen} annotated objects seen held by a box "
          f"({100 * matched / seen if seen else 0:.0f}%); {matched} of {boxes} boxes stand for one "
          f"({100 * matched / boxes if boxes else 0:.0f}%)")


def _run_object_key(args: argparse.Namespace) -> None:
    """`aomma object-key`."""
    from dataclasses import asdict

    from aomma.scoring import objectkey
    from aomma.vlm import asks

    runs = [*args.runs, *runs_listed(args.runs_from)]
    if not runs:
        raise SystemExit("object-key: no runs named")
    held = any_held_out(runs)
    args.into.mkdir(parents=True, exist_ok=True)
    scores, unscored, answered = [], 0, {}
    for run_dir in runs:
        score = objectkey.score_run(run_dir)
        # What answered the run's asks, so a comparison can refuse arms two servers answered (vlm.asks.mixed).
        answered[run_dir.name] = asks.answered_by(run_dir)
        if score is None:
            unscored += 1
            if not held:
                print(f"{run_dir.name}: no twin, or no CA-1M boxes for its venue")
            continue
        scores.append(score)
        if not held:
            print(f"{score.venue}: recall {score.matched}/{score.seen}, splits {score.splits}, merges {score.merges}, duplicates {score.duplicates}, "
                  f"boxes {score.boxes} ({score.right} right, {score.on_structure} on structure, {score.wrong_other} "
                  f"other wrong, {score.unscored} unscored)", flush=True)
    if not held:
        (args.into / "object_key.jsonl").write_text("".join(
            json.dumps({**asdict(s), "recall_pct": s.recall_pct, "precision_pct": s.precision_pct,
                        "answered_by": answered[s.run]}) + "\n"
            for s in scores))
    totals = {**objectkey.totals(scores), "runs_unscored": unscored}
    (args.into / "totals.json").write_text(json.dumps(totals, indent=1) + "\n")
    print(objectkey.describe(totals) + f"; {unscored} runs unscored (no twin or no CA-1M boxes)")


def _run_twin_form(args: argparse.Namespace) -> None:
    """`aomma twin-form`."""
    from dataclasses import asdict

    from aomma.scoring.form import check_run

    held = any_held_out(args.runs)
    args.into.mkdir(parents=True, exist_ok=True)
    broken = past = 0
    with open(args.into / "twin_form.jsonl", "w") as out:
        for run_dir in args.runs:
            form = check_run(run_dir)
            out.write(json.dumps({"run": str(run_dir), **asdict(form)}) + "\n")
            broken += not form.kept
            past += form.past_measured
            if not held:
                said = "kept" if form.kept else f"OUT OF FORM: {form.broken[0]}" + (
                    f" (and {len(form.broken) - 1} more)" if len(form.broken) > 1 else "")
                beyond = f"; {form.past_measured} past what was measured" if form.past_measured else ""
                print(f"{run_dir.name}: {form.planes} planes, {form.boxes} boxes{beyond}; {said}", flush=True)
    print(f"{len(args.runs)} twins: {broken} out of form; {past} boxes reach past what their run measured "
          "(reported, not yet refused)")
    if broken:
        raise SystemExit(1)


def _run_instance_check(args: argparse.Namespace) -> None:
    """`aomma instance-check`."""
    from collections import Counter

    from aomma.judges.instancecheck import VERDICTS, check

    held = any_held_out(args.runs)
    args.into.mkdir(parents=True, exist_ok=True)
    total, by_label = Counter(), {}
    with open(args.into / "instance_check.jsonl", "w") as out:
        for run_dir in args.runs:
            row = check(run_dir)
            out.write(json.dumps(row) + "\n")
            out.flush()
            total.update(row["counts"])
            total["instances"] += row["instances"]
            total["instances_in_no_box"] += row["instances_in_no_box"]
            for o in row["objects"]:
                if o["verdict"] != "unseen":
                    by_label.setdefault(o["label"], Counter())[o["verdict"]] += 1
            if not held:
                counts = ", ".join(f"{v} {row['counts'][v]}" for v in VERDICTS if row["counts"][v])
                print(f"{row['venue']}: {row['instances']} instances ({row['instances_in_no_box']} in no box); "
                      f"{len(row['objects'])} annotated: {counts}", flush=True)
    seen = sum(total[v] for v in VERDICTS if v != "unseen")
    print(f"{len(args.runs)} venues: {seen} of {sum(total[v] for v in VERDICTS)} annotated objects seen; "
          + ", ".join(f"{v} {total[v]}" for v in VERDICTS if v != "unseen")
          + f"; {total['instances']} instances, {total['instances_in_no_box']} in no box")
    if not held:
        for label, c in sorted(by_label.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"  {label:12s} {sum(c.values()):3d} seen: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))


def _run_venue_built(args: argparse.Namespace) -> None:
    """`aomma venue-built`."""
    import numpy as np

    from aomma.scoring.venuebuilt import measure

    held = any_held_out(args.runs)
    args.into.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(args.into / "venue_built.jsonl", "w") as out:
        for run_dir in args.runs:
            row = measure(run_dir, args.scene)
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            if not held:
                print(f"{row['venue']}: built {row['built']:.1%} of the venue ({row['venue_m2']} m2), allowed "
                      f"{row['allowed']:.1%}, built of allowed {row['built_of_allowed']:.1%}", flush=True)
    for key in ("built", "allowed", "built_of_allowed"):
        values = [r[key] for r in rows]
        print(f"{key}: {len(rows)} venues, median {np.median(values):.1%}, mean {np.mean(values):.1%}")


def _run_shell_check(args: argparse.Namespace) -> None:
    """`aomma shell-check`."""
    import numpy as np

    from aomma.commands import runs_listed
    from aomma.judges.shellcheck import check

    args.runs = [*args.runs, *runs_listed(args.runs_from)]
    if not args.runs:
        raise SystemExit("no runs given")
    held = any_held_out(args.runs)
    args.into.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(args.into / "shell_check.jsonl", "w") as out:
        for run_dir in args.runs:
            row = check(run_dir)
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            if not held:
                shell = row["shell"]
                floor = shell["floor_error_m"]
                structure = (f", CA-1M structure drawn {shell['structure_drawn']:.2f}" if "structure_drawn" in shell
                             else ", no CA-1M structure")
                print(f"{row['venue']}: coverage {shell['coverage']:.2f} (of what was seen "
                      f"{shell['coverage_seen']:.2f}){structure}, false {shell['false_shell']:.3f}, floor "
                      f"{floor if isinstance(floor, str) or floor is None else f'{100 * floor:+.1f} cm'}, walls "
                      f"{shell['walls_matched']} of {row['truth_walls']} (LiDAR version: coverage "
                      f"{row['lidar_version']['coverage']:.2f})", flush=True)
    for arm in ("shell", "lidar_version"):
        floors = [r[arm]["floor_error_m"] for r in rows]
        right = sum(isinstance(f, float) and abs(f) < 0.05 for f in floors)
        with_ca1m = [r[arm] for r in rows if "structure_drawn" in r[arm]]
        kinds = {}
        for r in with_ca1m:
            for kind, v in r["structure"].items():
                kinds.setdefault(kind, [0, 0])
                kinds[kind][0] += v["pixels"]
                kinds[kind][1] += v["drawn"]
        by_kind = ", ".join(f"{k} {d / max(n, 1):.2f}" for k, (n, d) in kinds.items())
        print(f"{arm}: {len(rows)} venues, coverage {np.mean([r[arm]['coverage'] for r in rows]):.3f} (of what was "
              f"seen {np.mean([r[arm]['coverage_seen'] for r in rows]):.3f}), false shell "
              f"{np.mean([r[arm]['false_shell'] for r in rows]):.3f}, floor within 5 cm in {right}, walls matched "
              f"{sum(r[arm]['walls_matched'] for r in rows)} of {sum(r['truth_walls'] for r in rows)}; CA-1M "
              f"structure drawn over {len(with_ca1m)} venues "
              f"{np.mean([r['structure_drawn'] for r in with_ca1m]) if with_ca1m else float('nan'):.3f} "
              f"(pooled by kind: {by_kind})")
