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
    p = sub.add_parser("scene", help="a scan's input shots as one scene: items matched across shots, one box each (archive/photo/PLAN-multi-shot.md); writes <into>/<scan>/scene.json")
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
    p = sub.add_parser("e2e-compare", help="two e2e-score folders paired by venue, input and view (specs/score.md, Comparing two arms): after minus before with a venue-bootstrap interval; writes <after>/compare.json")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--one-sided", action="store_true", help="the one-sided 80%% interval (val's confirm)")
    p.add_argument("--drop", action="append", default=[], metavar="VENUE:INPUT",
                   help="leave this input out of both arms (repeatable): a figure read beside the full comparison")
    p.add_argument("--into", type=Path, help="write compare.json here instead of into <after>")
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
    # Held-out runs' per-venue numbers stay in the folder's files (views.jsonl, venues.json), for the user only.
    print(endtoend.describe(summary, aggregate_only=any_held_out(runs)))


def _run_e2e_compare(args: argparse.Namespace) -> None:
    """`aomma e2e-compare`."""
    from aomma.scoring import endtoend

    result = endtoend.compare_scores(args.before, args.after, args.seed, args.one_sided, args.drop)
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


def _run_e2e_compare2(args: argparse.Namespace) -> None:
    """`aomma e2e-compare2`."""
    from aomma.scoring import score2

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
                             alongside=args.alongside, queue=QUEUE)
    print(askreplay.describe(found))
