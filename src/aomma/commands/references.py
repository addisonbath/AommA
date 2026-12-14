"""Commands that prepare captures and references: importing scans and ARKitScenes videos as runs,
assigning shots their roles, and building each reference the judges compare against.

References are made from whole scans, which a run never sees (`capture.inputs`); held-out scans print counts only.
"""

import argparse
import shutil
from pathlib import Path

from aomma.config import DEFAULT_CONFIG


def add_parsers(sub: argparse._SubParsersAction) -> None:
    """Add the commands that import captures and build references from them."""
    p = sub.add_parser("import-capture", help="make a run for each input shot in an AommACapture scan (one for the whole scan under dense); what the capture measured goes to refs/, for scoring only")
    p.add_argument("scan", type=Path, help="the scan folder, as shared from the app")
    p.add_argument("--seed-offset", type=int, default=0, help="move every model's seeds by this much, for another draw of the same shots (the noise floor)")
    p.add_argument("--condition", default="photo", help="what each run may read of the capture (capture.CONDITIONS): photo, depth, ...; dense is one run per scan")
    p.set_defaults(run=_run_import_capture)
    p = sub.add_parser("scan-roles", help="choose input and reference shots for scans whose app left them to us (contract 0.10): the board's shots and a seeded draw held back; written once to refs/<scan>/shot_roles.json, never drawn again")
    p.add_argument("scans", type=Path, nargs="+", help="scan folders")
    p.set_defaults(run=_run_scan_roles)
    p = sub.add_parser("scan-check", help="check a scan's shots against its mesh, and its LiDAR's scale against the printed marker; writes refs/<scan>/scan_check.json")
    p.add_argument("scans", type=Path, nargs="+", help="scan folders")
    p.set_defaults(run=_run_scan_check)
    p = sub.add_parser("ref-items", help="list, segment and lift each large item in a scan's reference shots, for scoring; writes refs/<scan>/items.json")
    p.add_argument("scan", type=Path)
    p.add_argument("--all-shots", action="store_true", help="every shot that passed the scan check, not only the reference shots")
    p.add_argument("--merge-only", action="store_true", help="merge the saved lists and masks again (a new merge rule), with no listing or segmenting")
    p.add_argument("--small", action="store_true", help="the small items instead (gate 3's reference), listed per support in the shots the large items were; writes refs/<scan>/small_items.json")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--vlm", help="name of an entry under `vlms` in the config")
    p.set_defaults(run=_run_ref_items)
    p = sub.add_parser("ref-views", help="each small reference item from many views: the scan's keyframes beside its reference shots, SAM masks from the item's box, medium LiDAR confirmed across the views; writes refs/<scan>/small_views/")
    p.add_argument("scan", type=Path)
    p.add_argument("--only", nargs="+", help="these items only")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.set_defaults(run=_run_ref_views)
    p = sub.add_parser("ref-views-sheets", help="a sheet per small reference item of its views and masks (aomma ref-views), to look at")
    p.add_argument("scans", type=Path, nargs="+")
    p.add_argument("--into", type=Path, required=True)
    p.set_defaults(run=_run_ref_views_sheets)
    p = sub.add_parser("ref-large", help="which of RoomPlan's furniture, lone storage and appliance boxes each pixel of a scan's input shots shows (gate 2's reference); writes refs/<scan>/<shot>/large_labels.png")
    p.add_argument("scans", type=Path, nargs="+", help="scan folders")
    p.set_defaults(run=_run_ref_large)
    p = sub.add_parser("ref-small", help="which small reference item each pixel of a scan's input shots shows (gate 3's reference); writes refs/<scan>/<shot>/small_labels.png")
    p.add_argument("scans", type=Path, nargs="+", help="scan folders")
    p.set_defaults(run=_run_ref_small)
    p = sub.add_parser("ref-shell", help="what each pixel of a scan's input shots is, for the shell, from RoomPlan snapped to the shot's LiDAR; writes refs/<scan>/<shot>/shell_labels.png")
    p.add_argument("scans", type=Path, nargs="+", help="scan folders")
    p.set_defaults(run=_run_ref_shell)
    p = sub.add_parser("pose-check", help="whether each shot's pose puts its LiDAR where RoomPlan and the reference shots say the room is; writes refs/<scan>/pose_check.json")
    p.add_argument("scans", type=Path, nargs="+", help="scan folders")
    p.set_defaults(run=_run_pose_check)
    p = sub.add_parser("arkitscenes-fetch", help="download the first <count> venues of a role in their frozen order (videos only); val only on the machine that holds held-out data (config holds_held_out)")
    p.add_argument("--role", required=True)
    p.add_argument("--count", type=int, required=True)
    p.set_defaults(run=_run_arkitscenes_fetch)
    p = sub.add_parser("ca1m-fetch", help="CA-1M's exhaustive object boxes for each run's ARKitScenes capture (dev and train; val only where held-out data lives, never named): the world boxes and frame poses kept, the rest of the archive streamed past; then the laser frame fitted into the run's world (data/ca1m.py)")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue ARKitScenes runs")
    p.set_defaults(run=_run_ca1m_fetch)
    p = sub.add_parser("ca1m-check", help="per run's venue: objects in ARKitScenes and in CA-1M, seen by the run's inputs, and how many ARKitScenes boxes CA-1M also has (the alignment's check)")
    p.add_argument("runs", type=Path, nargs="+", help="per-venue ARKitScenes runs")
    p.add_argument("--into", type=Path, help="also write the rows here as JSON lines")
    p.set_defaults(run=_run_ca1m_check)
    p = sub.add_parser("arkitscenes-roles", help="choose shot roles for a split's fetched ARKitScenes videos that have none yet, by the recorded rule (videos already there are never changed)")
    p.add_argument("--role", default="dev", help="the split whose fetched videos get roles (val only where held-out data lives; never test or reserve)")
    p.add_argument("--redraw", action="store_true", help="a different rule redraws every video named (only while not frozen)")
    p.add_argument("--inputs", type=int, required=True)
    p.add_argument("--references", type=int, required=True)
    p.add_argument("--filtered", type=int, default=0, help="references also from moments the high-resolution set filtered out (LiDAR frames; a diagnostic, never acceptance)")
    p.add_argument("--seed", type=int, default=20261204)
    p.set_defaults(run=_run_arkitscenes_roles_or_import)
    p = sub.add_parser("keyframes-draw", help="draw, once, the keyframes a split's ARKitScenes videos give their runs (frozen: never drawn again); a held-out split prints counts only")
    p.add_argument("--role", default="dev", help="the split (val only where held-out data lives; never test or reserve)")
    p.add_argument("--venues", nargs="*", help="only these venues (visit ids)")
    p.set_defaults(run=_run_keyframes_draw)
    p = sub.add_parser("pose-audit", help="whether each of a split's ARKitScenes videos' given frames (inputs and drawn keyframes) agree with Apple's laser at their poses; writes datasets/arkitscenes/pose_audit.json; a held-out split prints counts only")
    p.add_argument("--role", default="dev", help="the split (val only where held-out data lives; never test or reserve)")
    p.add_argument("--venues", nargs="*", help="only these venues (visit ids)")
    p.set_defaults(run=_run_pose_audit)
    p = sub.add_parser("arkitscenes-import", help="a run per input shot of a split's fetched ARKitScenes videos, upright, under a condition")
    p.add_argument("--role", default="dev")
    p.add_argument("--condition", default="photo")
    p.add_argument("--venues", nargs="*", help="only these venues (visit ids)")
    p.set_defaults(run=_run_arkitscenes_roles_or_import)


def _run_import_capture(args: argparse.Namespace) -> None:
    """`aomma import-capture`."""
    from aomma.data.capture import import_capture

    for run_dir in import_capture(args.scan, seed_offset=args.seed_offset, condition=args.condition):
        print(run_dir)


def _run_scan_roles(args: argparse.Namespace) -> None:
    """`aomma scan-roles`."""
    from aomma.data.capture import Scan
    from aomma.data.scanroles import assign, board_keyframes, counts, needs_roles

    for scan in args.scans:
        whole = Scan(scan)
        # Counts only: a test room is held out, and its shots are not for an agent to read one by one.
        print(f"{scan.name}: " + (", ".join(f"{n} {role}" for role, n in counts(assign(whole)).items())
                                  if needs_roles(whole) else "its roles are the app's (contract 0.9 or earlier)")
              + f"; {len(board_keyframes(whole))} of {len(whole.keyframes)} keyframes show the board, never given to a run")


def _run_scan_check(args: argparse.Namespace) -> None:
    """`aomma scan-check`."""
    from aomma.data.capture import Scan
    from aomma.data.scancheck import check_scan, describe
    from aomma.data.scanroles import assign, board_keyframes, needs_roles

    for scan in args.scans:
        print(f"== {scan.name}")
        whole = Scan(scan)
        if needs_roles(whole):
            assign(whole)
            whole = Scan(scan)
        print(f"  {len(board_keyframes(whole))} of {len(whole.keyframes)} keyframes show the board: never given to a run")
        print("\n".join(describe(check_scan(whole))))


def _run_ref_items(args: argparse.Namespace) -> None:
    """`aomma ref-items`."""
    from aomma.data.capture import Scan
    from aomma.references.refitems import merge_saved, reference_items, reference_small

    if args.small:
        for item in reference_small(Scan(args.scan), args.config, args.vlm):
            print(f"  {item['id']}: {len(item['shots'])} shots, size {item['size']}"
                  + (f"; left out shots {', '.join(item['left_out'])}" if item["left_out"] else ""))
        return
    made = merge_saved(Scan(args.scan)) if args.merge_only else reference_items(
        Scan(args.scan), args.config, args.vlm, shots="all" if args.all_shots else "reference")
    for item in made:
        print(f"  {item['id']} ({item['kind']}): {len(item['shots'])} shots, size {item['size']}, heading {item['heading_deg']} deg"
              + (f"; left out shots {', '.join(item['left_out'])}" if item["left_out"] else ""))


def _run_ref_views(args: argparse.Namespace) -> None:
    """`aomma ref-views`."""
    from aomma.data.capture import Scan
    from aomma.references.refviews import reference_views

    record = reference_views(Scan(args.scan), args.config, only=args.only)
    items = record["items"].values()
    print(f"== {len(items)} items; points from 2+ views on {sum(i['views_with_points'] >= 2 for i in items)}; "
          f"thin {sum(i['thin'] for i in items)}")


def _run_ref_views_sheets(args: argparse.Namespace) -> None:
    """`aomma ref-views-sheets`."""
    from aomma.data.capture import Scan
    from aomma.references.refviews import sheets

    for scan in args.scans:
        made = sheets(Scan(scan), args.into)
        print(f"== {scan.name}: {len(made)} sheets in {args.into}")


def _run_ref_large(args: argparse.Namespace) -> None:
    """`aomma ref-large`."""
    from aomma.data.capture import Scan
    from aomma.references.refthings import reference_large

    for scan in args.scans:
        print(f"== {scan.name}")
        for shot, boxes in reference_large(Scan(scan)).items():
            print(f"  {shot}: " + ", ".join(f"{b['id']} {b['pixels']} px" for b in boxes))


def _run_ref_small(args: argparse.Namespace) -> None:
    """`aomma ref-small`."""
    from aomma.data.capture import Scan
    from aomma.judges.judgesmall import reference_small as reference_small_labels

    for scan in args.scans:
        print(f"== {scan.name}")
        for shot, found in reference_small_labels(Scan(scan)).items():
            print(f"  {shot}: " + (", ".join(f"{f['id']} {f['pixels']} px" for f in found) or "-"))


def _run_ref_shell(args: argparse.Namespace) -> None:
    """`aomma ref-shell`."""
    from aomma.data.capture import Scan
    from aomma.references.refshell import reference_shell

    for scan in args.scans:
        print(f"== {scan.name}")
        for shot, made in reference_shell(Scan(scan)).items():
            moved = ", ".join(sid + (" unseen" if s["moved_m"] is None else f" {100 * s['moved_m']:+.1f} cm")
                              for sid, s in made["snaps"].items() if s["points"] >= 100)
            top = ", ".join(f"{k} {100 * v:.0f}%" for k, v in sorted(made["shares"].items(), key=lambda kv: -kv[1]))
            print(f"  {shot}: {moved}\n    {top}")


def _run_pose_check(args: argparse.Namespace) -> None:
    """`aomma pose-check`."""
    from aomma.data.capture import Scan
    from aomma.data.posecheck import check_poses
    from aomma.data.posecheck import describe as describe_poses

    for scan in args.scans:
        print(f"== {scan.name}")
        print("\n".join(describe_poses(check_poses(Scan(scan)))))


def _run_ca1m_fetch(args: argparse.Namespace) -> None:
    """`aomma ca1m-fetch`."""
    from aomma.data import ca1m
    from aomma.services import any_held_out

    # A held-out run is never named, and its fit is summed with the others' rather than printed: agents read logs.
    held = {run for run in args.runs if any_held_out([run])}
    fits, missing = [], 0
    for n, run in enumerate(args.runs, 1):
        found = ca1m.fetch_run(run)
        missing += found is None
        if found is not None:
            fits.append(found)
        if run in held:
            continue
        if found is None:
            print(f"{n}/{len(args.runs)} {run.name}: not in CA-1M", flush=True)
            continue
        print(f"{n}/{len(args.runs)} {found.video}: {found.frames} frames, centres within {100 * found.median_m:.1f} cm "
              f"(p90 {100 * found.p90_m:.1f}), rotations within {found.rotation_spread_deg} deg"
              + ("" if found.ok else " -- FIT REFUSED"), flush=True)
    if fits:
        medians = sorted(f.median_m for f in fits)
        print(f"{len(fits)} fitted, {missing} not in CA-1M; centre medians {100 * medians[0]:.1f}-{100 * medians[-1]:.1f} cm; "
              f"refused: {sum(not f.ok for f in fits)}" + (f" ({len(held)} held-out runs, not named)" if held else ""))


def _run_ca1m_check(args: argparse.Namespace) -> None:
    """`aomma ca1m-check`."""
    import json

    from aomma.data import ca1m

    from aomma.services import any_held_out

    if any_held_out(args.runs):
        raise SystemExit("ca1m-check prints per-venue rows: not run on held-out runs")
    rows = [r for r in (ca1m.check_run(run) for run in args.runs) if r is not None]
    for r in rows:
        print(f"{r['video']}: fit {r['fit_median_cm']} cm (p90 {r['fit_p90_cm']}), {r['rotation_spread_deg']} deg; "
              f"ARKitScenes {r['arkitscenes_seen']} seen of {r['arkitscenes']}, CA-1M {r['ca1m_seen']} seen of "
              f"{r['ca1m']}; ARKitScenes boxes CA-1M has: {r['found_at_0.25']} at 0.25, {r['found_at_0.5']} at 0.5 "
              f"of {r['arkitscenes']} (median best IoU {r['median_best_iou']})")
    total = {k: sum(r[k] for r in rows) for k in ("arkitscenes_seen", "ca1m_seen", "arkitscenes", "found_at_0.25",
                                                  "found_at_0.5")}
    print(f"{len(rows)} venues: seen objects {total['arkitscenes_seen']} in ARKitScenes, {total['ca1m_seen']} in CA-1M; "
          f"of {total['arkitscenes']} ARKitScenes boxes, CA-1M has {total['found_at_0.25']} at 0.25 and "
          f"{total['found_at_0.5']} at 0.5; fits refused: {sum(not r['fit_ok'] for r in rows)}")
    if args.into:
        args.into.parent.mkdir(parents=True, exist_ok=True)
        args.into.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _run_arkitscenes_fetch(args: argparse.Namespace) -> None:
    """`aomma arkitscenes-fetch`."""
    from aomma.data import arkitscenes

    splits = arkitscenes.load()
    held = args.role in arkitscenes.HELD_OUT
    if not arkitscenes.may_fetch(args.role):
        raise SystemExit(f"{args.role}: not fetched on this machine")
    chosen = splits.take(args.role, args.count)
    for n, visit_id in enumerate(chosen, 1):
        folder = arkitscenes.fetch_video(splits, visit_id)
        free = shutil.disk_usage(folder).free / 1e9
        # A held-out venue is never named in the log: agents read logs.
        print(f"{args.role} {n}/{len(chosen)}" + ("" if held else f" {visit_id}: {folder}") + f" ({free:.0f} GB free)",
              flush=True)


def _run_keyframes_draw(args: argparse.Namespace) -> None:
    """`aomma keyframes-draw`."""
    from aomma.data import arkitscenes, keyframes

    # As for roles: held-out videos are drawn only where held-out data lives, and their output names no venue.
    if not arkitscenes.may_fetch(args.role):
        raise SystemExit(f"{args.role} is held out: not drawn on this machine")
    held = args.role in arkitscenes.HELD_OUT
    splits = arkitscenes.load()
    venues = [v for v in splits.roles[args.role] if not args.venues or v in args.venues]
    folders = [f for f in (arkitscenes.video_folder(splits.venues[v], splits.venues[v].videos[0]) for v in venues)
               if (f / "fetched.json").exists()]
    given = 0
    for folder in folders:
        entry = keyframes.assign(arkitscenes.open_recording(folder))
        given += len(entry["given"])
        if not held:
            print(f"{folder.name}: {len(entry['given'])} given of {entry['eligible']} eligible "
                  f"({entry['candidates']} keyframes with depth)", flush=True)
    print(f"{args.role}: keyframes drawn for {len(folders)} videos, {given} given in all")


def _run_pose_audit(args: argparse.Namespace) -> None:
    """`aomma pose-audit`."""
    from aomma.data import arkitscenes, keyframes

    if not arkitscenes.may_fetch(args.role):
        raise SystemExit(f"{args.role} is held out: not audited on this machine")
    held = args.role in arkitscenes.HELD_OUT
    splits = arkitscenes.load()
    venues = [v for v in splits.roles[args.role] if not args.venues or v in args.venues]
    folders = [f for f in (arkitscenes.video_folder(splits.venues[v], splits.venues[v].videos[0]) for v in venues)
               if (f / "fetched.json").exists()]
    passed = 0
    for folder in folders:
        recording = arkitscenes.open_recording(folder)
        frames = [s for s in recording.shots if s.role == "input"] + keyframes.given(recording)
        verdict = arkitscenes.write_audit(recording, frames)
        passed += verdict["passed"]
        if not held:
            print(f"{folder.name}: {'passed' if verdict['passed'] else 'FAILED'}, worst frame {verdict['worst_frame_cm']} "
                  f"cm of {verdict['frames']} ({verdict['unjudged']} unjudged)", flush=True)
    print(f"{args.role}: {passed} of {len(folders)} videos passed the pose audit")


def _run_arkitscenes_roles_or_import(args: argparse.Namespace) -> None:
    """`aomma arkitscenes-roles / arkitscenes-import`."""
    from aomma.data import arkitscenes

    # Val is imported and built only where held-out data lives (the same check as fetching it); test and reserve
    # never. A held-out role's output names no venue and gives counts only: agents read these logs.
    if not arkitscenes.may_fetch(args.role):
        raise SystemExit(f"{args.role} is held out: not imported on this machine")
    held = args.role in arkitscenes.HELD_OUT
    splits = arkitscenes.load()
    venues = [v for v in splits.roles[args.role] if not getattr(args, "venues", None) or v in args.venues]
    folders = [f for f in (arkitscenes.video_folder(splits.venues[v], splits.venues[v].videos[0]) for v in venues)
               if (f / "fetched.json").exists()]
    if args.command == "arkitscenes-roles":
        rule = arkitscenes.RoleRule(inputs=args.inputs, references=args.references, seed=args.seed,
                                    filtered=args.filtered)
        record = arkitscenes.assign_roles(folders, rule, redraw=args.redraw)
        for folder in folders:
            roles = record["videos"][folder.name]
            counts = (f"{sum(r == 'input' for r in roles.values())} inputs, "
                      f"{sum(r == 'reference' for r in roles.values())} references, "
                      f"{sum(r == 'filtered' for r in roles.values())} from filtered moments")
            if not held:
                print(f"{folder.name}: {counts}")
        if held:
            print(f"{args.role}: roles for {len(folders)} videos")
    else:
        from aomma.data.capture import PER_VENUE

        # A video fetched by older code lacks the assets added to the list since, and a run's checks read them
        # (jai's train videos, fetched from a checkout two days old, had no annotations, and the round's instance
        # check failed there). The fetch adds only what is missing, so a complete video costs nothing.
        folders = [arkitscenes.fetch_video(splits, v) for v in venues
                   if (arkitscenes.video_folder(splits.venues[v], splits.venues[v].videos[0]) / "fetched.json").exists()]
        made = 0
        for folder in folders:
            recording = arkitscenes.open_recording(folder)
            runs = ([arkitscenes.import_venue(recording, condition=args.condition)] if args.condition in PER_VENUE
                    else arkitscenes.import_recording(recording, condition=args.condition))
            for run in runs:
                print(run)  # a run's path: a name, which the rounds that build it need
                made += 1
        print(f"{args.role}: {made} runs from {len(folders)} videos", flush=True)
