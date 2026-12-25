"""The end-to-end score: how far a run's scene is from the room, seen from views the run was never given.

The definition is `specs/score.md`; this is one of its two implementations (the other is written apart, from the same
text, and the two must agree before either is trusted). Everything here works on depth maps already rendered and
measured, so it can be checked by hand: rendering is `views.render_views`, references come from the capture.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# A surface this far off is as wrong as a missing one.
CAP_M = 0.50
# A view with fewer trusted reference pixels is not scored: its mean would rest on a sliver.
MIN_VALID = 500
# The laser reference is compared on a 480x360 grid, each cell the median of a 4x4 block of the 1920x1440 laser depth,
# trusted where at least half the block is.
LASER_BLOCK = 4
LASER_MIN_SHARE = 0.5
BOOTSTRAP_RESAMPLES = 10000
# Minimum detectable effect: a true difference this many standard errors from 0 lands outside a two-sided 95%
# interval 80% of the time (1.96 + 0.84). The standard error is the bootstrap's spread of venue means.
MDE_FACTOR = 2.80
# A reference point is seen by an input when the input's sure LiDAR there is within this of the point's depth.
SEEN_WITHIN_M = 0.05


@dataclass
class ViewScore:
    scored: bool
    valid_pixels: int
    capped_cm: float | None = None
    coverage: float | None = None
    covered_median_cm: float | None = None
    # Share of valid pixels built but at least `CAP_M` off, so the capped mean splits into not built (1 - coverage),
    # built badly wrong (this) and the rest's error: one pixel at the cap weighs as 50 pixels 1 cm off, so the mean
    # alone cannot say which (`specs/score.md`). Reported, never accepted on.
    built_at_cap: float | None = None
    # The same over the valid pixels an input saw (`specs/score.md`, "Seen by an input"), when there are enough.
    seen_share: float | None = None
    capped_seen_cm: float | None = None
    coverage_seen: float | None = None
    covered_median_seen_cm: float | None = None
    built_at_cap_seen: float | None = None
    # The same over the valid pixels no input saw: reported beside the headline, never for acceptance (`specs/score.md`).
    capped_unseen_cm: float | None = None
    coverage_unseen: float | None = None
    covered_median_unseen_cm: float | None = None
    built_at_cap_unseen: float | None = None


def _block_median(values: np.ndarray, block: int, ignore: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median of each `block` x `block` cell over the values not `ignore`d, and how many each cell used."""
    rows, cols = values.shape[0] // block, values.shape[1] // block
    cells = values[:rows * block, :cols * block].reshape(rows, block, cols, block).transpose(0, 2, 1, 3)
    cells = cells.reshape(rows, cols, block * block).astype(float)
    keep = ~ignore[:rows * block, :cols * block].reshape(rows, block, cols, block).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    masked = np.where(keep, cells, np.nan)
    used = keep.sum(axis=-1)
    # An all-ignored cell's median is NaN; callers replace it by `used`.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(masked, axis=-1)
    return median, used


def reduce_render(rendered: np.ndarray) -> np.ndarray:
    """A render at twice the grid's size each way, reduced by the median of each 2x2 block, ignoring `inf` unless all
    four are."""
    median, used = _block_median(rendered, 2, ~np.isfinite(rendered))
    return np.where(used > 0, median, np.inf)


def laser_grid(highres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The laser depth on the scoring grid, and where it is trusted."""
    median, used = _block_median(highres, LASER_BLOCK, ~(highres > 0))
    valid = used >= LASER_MIN_SHARE * LASER_BLOCK * LASER_BLOCK
    return np.where(valid, median, 0.0), valid


def lidar_valid(depth: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Where the LiDAR is trusted: ARKit sure of it, and a real depth."""
    return (conf == 2) & np.isfinite(depth) & (depth > 0)


def _errors(rendered: np.ndarray, reference: np.ndarray,
            where: np.ndarray) -> tuple[float, float, float | None, float]:
    """Capped mean (cm), coverage, covered median (cm) and the share built at the cap, over the pixels `where`."""
    found, truth = rendered[where], reference[where]
    finite = np.isfinite(found)
    off = np.abs(np.where(finite, found, 0.0) - truth)
    error = np.where(finite, np.minimum(off, CAP_M), CAP_M)
    return (float(error.mean() * 100), float(finite.mean()),
            float(np.median(off[finite]) * 100) if finite.any() else None, float((finite & (off >= CAP_M)).mean()))


def score_view(rendered: np.ndarray, reference: np.ndarray, valid: np.ndarray, seen: np.ndarray | None = None) -> ViewScore:
    """One view: `rendered` and `reference` on the same grid, metres; `rendered` inf where the scene has no surface;
    `seen`, where given, the pixels an input saw (the seen variant over them, the unseen over the rest)."""
    count = int(valid.sum())
    if count < MIN_VALID:
        return ViewScore(False, count)
    capped, coverage, median, at_cap = _errors(rendered, reference, valid)
    score = ViewScore(True, count, capped_cm=capped, coverage=coverage, covered_median_cm=median, built_at_cap=at_cap)
    if seen is not None:
        both = valid & seen
        score.seen_share = float(both.sum() / count)
        if both.sum() >= MIN_VALID:
            (score.capped_seen_cm, score.coverage_seen, score.covered_median_seen_cm,
             score.built_at_cap_seen) = _errors(rendered, reference, both)
        rest = valid & ~seen
        if rest.sum() >= MIN_VALID:
            (score.capped_unseen_cm, score.coverage_unseen, score.covered_median_unseen_cm,
             score.built_at_cap_unseen) = _errors(rendered, reference, rest)
    return score


def venue_score(views: list[ViewScore], field: str = "capped_cm") -> float | None:
    """A venue's score: the mean of `field` over its views where it is scored; None if it has none."""
    scored = [getattr(v, field) for v in views if v.scored and getattr(v, field) is not None]
    return float(np.mean(scored)) if scored else None


def seen_by_inputs(capture, view, reference: np.ndarray, valid: np.ndarray, inputs: list) -> np.ndarray:
    """Which valid pixels of `view`'s grid (the shape of `reference`) show a point one of `inputs` saw (the spec's
    "Seen by an input")."""
    rows, cols = reference.shape
    k = view.k.copy()
    k[0] *= cols / view.size[0]
    k[1] *= rows / view.size[1]
    v, u = np.nonzero(valid)
    d = reference[v, u]
    camera = np.c_[(u + 0.5 - k[0, 2]) / k[0, 0] * d, -(v + 0.5 - k[1, 2]) / k[1, 1] * d, -d]
    points = camera @ view.camera_to_world[:3, :3].T + view.camera_to_world[:3, 3]
    seen = np.zeros(len(points), bool)
    for shot in inputs:
        pixels, depth = shot.project(points)
        measured = capture.depth_at(shot, pixels, sure=True)
        seen |= np.isfinite(measured) & (depth > 0) & (np.abs(measured - depth) <= SEEN_WITHIN_M)
    mask = np.zeros(reference.shape, bool)
    mask[v, u] = seen
    return mask


@dataclass
class Comparison:
    venues: int
    mean_difference_cm: float
    low_cm: float  # interval's lower end (two-sided 95%; -inf when one-sided)
    high_cm: float  # interval's upper end (97.5th percentile, or the 80th for one-sided)
    one_sided: bool
    mde_cm: float  # the smallest true difference this many venues would detect (`MDE_FACTOR`); meaningful on a noise pair


def compare(before: dict[str, float], after: dict[str, float], seed: int, one_sided: bool = False,
            resamples: int = BOOTSTRAP_RESAMPLES) -> Comparison:
    """After minus before, per venue (negative is better), with a percentile bootstrap over venues.

    The two arms must hold the same venues: a comparison on fewer is a different comparison, not a smaller one.
    """
    if set(before) != set(after):
        raise ValueError(f"arms differ in venues: {sorted(set(before) ^ set(after))}")
    venues = sorted(before)
    differences = np.array([after[v] - before[v] for v in venues])
    rng = np.random.default_rng(seed)
    means = differences[rng.integers(0, len(venues), size=(resamples, len(venues)))].mean(axis=1)
    if one_sided:
        low, high = float("-inf"), float(np.percentile(means, 80))
    else:
        low, high = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return Comparison(len(venues), float(differences.mean()), low, high, one_sided, MDE_FACTOR * float(means.std()))


# ---- A scene scored at a capture's reference views ------------------------------------------------------------

LASER_GRID = (480, 360)
# References at views from moments the high-resolution set filtered out (`specs/score.md`, "Filtered moments"): named
# apart so they are never pooled with the headline's, and never match an `accept_on` score.
FILTERED_LIDAR = "filtered-lidar"
FILTERED_CLOUD = "filtered-cloud"


def cloud_grid(cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cloud reference on its grid (already the laser's), and where it is trusted: wherever a laser point landed."""
    valid = np.isfinite(cloud) & (cloud > 0)
    return np.where(valid, cloud, 0.0).astype(float), valid


def _camera(view, scan_to_scene: np.ndarray, grid: tuple[int, int], name: str) -> dict:
    """The view's camera for the depth render, at twice `grid` each way (reduced by `reduce_render`)."""
    width, height = grid[0] * 2, grid[1] * 2
    across, down = width / view.size[0], height / view.size[1]
    return {"name": name, "camera_to_world": (scan_to_scene @ view.camera_to_world).tolist(), "width": width,
            "height": height, "fx": view.k[0, 0] * across, "fy": view.k[1, 1] * down,
            "cx": view.k[0, 2] * across, "cy": view.k[1, 2] * down}


def score_scene(capture, scene, scan_to_scene: np.ndarray, views: list, out, inputs: list | None = None,
                kinds: dict[str, str] | None = None, cells_into: dict | None = None) -> dict[str, dict[str, ViewScore]]:
    """Render `scene` (a USD file whose world is `scan_to_scene` applied to the capture's) at each of `views` and score it
    against each reference the view has: "lidar" always, "laser" where the capture has `highres_depth` for it. A view
    from a filtered moment (a LiDAR frame, `info["lidar_only"]`) is scored against `FILTERED_LIDAR` and `FILTERED_CLOUD`
    instead; where it has no cloud reference (none projected, or its venue flagged) that row is reported unscored.
    `inputs` are the shots the run was given, for the seen variant (default: every input shot of the capture).
    With `kinds` (`failures.part_kinds`), each scored view's failure cells (`failures.cells`, whole view and seen) go
    into `cells_into[view][reference]`; the scores are the same with or without them."""
    import json
    from pathlib import Path

    from aomma.render.blender import render_depth_views

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = inputs if inputs is not None else [s for s in capture.shots if s.role == "input"]
    cameras, plans, unscored = [], [], []
    for view in views:
        depth, conf = capture.depth(view)
        filtered = bool(view.info.get("lidar_only"))
        lidar = FILTERED_LIDAR if filtered else "lidar"
        plans.append((view, lidar, depth.astype(float), lidar_valid(depth, conf)))
        cameras.append(_camera(view, scan_to_scene, (depth.shape[1], depth.shape[0]), f"{view.name}_{lidar}"))
        if filtered:
            from aomma.data.arkitscenes import cloud_depth

            cloud = cloud_depth(capture.video_id, view.name)
            if cloud is None:
                unscored.append((view, FILTERED_CLOUD))
                continue
            grid_depth, grid_valid = cloud_grid(cloud)
            plans.append((view, FILTERED_CLOUD, grid_depth, grid_valid))
            cameras.append(_camera(view, scan_to_scene, (cloud.shape[1], cloud.shape[0]), f"{view.name}_{FILTERED_CLOUD}"))
            continue
        laser = capture.laser_depth(view) if hasattr(capture, "laser_depth") else None
        if laser is not None:
            grid_depth, grid_valid = laser_grid(laser)
            plans.append((view, "laser", grid_depth, grid_valid))
            grid = (grid_depth.shape[1], grid_depth.shape[0])  # 480x360, or 360x480 for an upright portrait frame
            cameras.append(_camera(view, scan_to_scene, grid, f"{view.name}_laser"))
    (out / "views.json").write_text(json.dumps(cameras))
    render_depth_views(Path(scene), out / "views.json", out, cameras[-1]["name"])
    scores: dict[str, dict[str, ViewScore]] = {}
    for view, reference, truth, valid in plans:
        full = np.load(out / f"{view.name}_{reference}.npy")
        rendered = reduce_render(full)
        seen = seen_by_inputs(capture, view, truth, valid, inputs) if inputs else None
        score = scores.setdefault(view.name, {})[reference] = score_view(rendered, truth, valid, seen)
        if kinds is not None and cells_into is not None and score.scored:
            from aomma.scoring import failures

            with np.load(out / f"{view.name}_{reference}.npz") as found:
                ids, names = failures.reduce_ids(found["ids"], full, rendered), [str(n) for n in found["names"]]
            found_cells = {"cells_cm": failures.cells(rendered, truth, valid, ids, names, kinds)}
            if score.capped_seen_cm is not None:
                found_cells["cells_seen_cm"] = failures.cells(rendered, truth, valid & seen, ids, names, kinds)
            cells_into.setdefault(view.name, {})[reference] = found_cells
    for view, reference in unscored:
        scores.setdefault(view.name, {})[reference] = ViewScore(False, 0)
    return scores


def score_runs(runs: list, into, scene: str = "boxes.usda") -> dict:
    """Score each run's `scene` at its capture's reference shots (and those from filtered moments, under their own
    reference names), and sum up by venue (`specs/score.md`).

    Writes `<into>/views.jsonl` (a row per run, view and reference) and `<into>/venues.json` (per reference and
    variant, each venue's score over all its runs' views, and the views and runs that could not be scored).
    """
    import json
    from pathlib import Path

    from aomma.data.capture import _manifest
    from aomma.data.views import given_views, run_scan, run_to_scan

    into = Path(into)
    into.mkdir(parents=True, exist_ok=True)
    rows, problems = [], []
    for run in map(Path, runs):
        try:
            capture, shot = run_scan(run)
            references = [s for s in capture.shots if s.role in ("reference", "filtered")]
            if not (run / scene).exists() or not references:
                problems.append({"run": str(run), "why": f"no {scene}" if references else "no reference shots"})
                continue
            scan_to_scene = np.linalg.inv(run_to_scan(run, shot))
            from aomma.scoring.failures import part_kinds

            found_cells: dict = {}
            scores = score_scene(capture, run / scene, scan_to_scene, references, into / "renders" / run.name,
                                 given_views(run, capture, shot), part_kinds(run), found_cells)
        except (Exception, SystemExit) as error:  # noqa: BLE001 - one run's failure is reported, the rest still scored
            problems.append({"run": str(run), "why": repr(error)})
            continue
        venue = getattr(capture, "video_id", capture.name)
        for view, by_reference in scores.items():
            for reference, score in by_reference.items():
                manifest = _manifest(run)
                # The folder as scored, not only its name: an arm's runs may be copies outside runs/ named as the
                # baseline's, and a comparison that looked them up by name in runs/ read the baseline for both arms.
                rows.append({"run": run.name, "run_dir": str(run), "capture": capture.name, "venue": venue, "input": shot.name if shot else None,
                             "source": manifest.get("dataset", OUR_SCANS), "condition": manifest.get("condition"), "view": view, "reference": reference,
                             **score.__dict__, **found_cells.get(view, {}).get(reference, {})})
    with open(into / "views.jsonl", "w") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    summary: dict = {"runs": len(runs), "problems": problems, "scene": scene}
    for reference in sorted({r["reference"] for r in rows}):
        for field in ("capped_cm", "capped_seen_cm", "coverage", "coverage_seen", "built_at_cap", "built_at_cap_seen",
                      "capped_unseen_cm", "coverage_unseen"):
            by_venue: dict[str, list[ViewScore]] = {}
            for r in (r for r in rows if r["reference"] == reference):
                by_venue.setdefault(r["venue"], []).append(ViewScore(**{k: r[k] for k in ViewScore.__dataclass_fields__}))
            summary[f"{reference}.{field}"] = {v: venue_score(views, field) for v, views in sorted(by_venue.items())}
    (into / "venues.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def describe(summary: dict, aggregate_only: bool = False) -> str:
    """The headline numbers, one line per reference and variant: the venues' mean and spread. `aggregate_only` for
    held-out venues: the mean and the counts, without the min and max, each of which is one venue's number."""
    lines = [f"{summary['runs']} runs scored on {summary['scene']}; {len(summary['problems'])} not scored"]
    for key, by_venue in summary.items():
        if "." not in key:
            continue
        values = [v for v in by_venue.values() if v is not None]
        if values:
            unit = "" if "coverage" in key or "at_cap" in key else " cm"
            spread = "" if aggregate_only else f"min {min(values):.3g}, max {max(values):.3g}; "
            lines.append(f"{key}: mean {np.mean(values):.3g}{unit} over {len(values)} venues "
                         f"({spread}{len(by_venue) - len(values)} without)")
    return "\n".join(lines)


# ---- Two scored arms compared (the spec's "Comparing two arms") -----------------------------------------------

HEADLINES = ("capped_cm", "capped_seen_cm")
# A run's source when its manifest names no dataset: a scan from our own capture app. Sources are compared apart,
# never pooled: the two devices' depth and meshes differ, and a gain on one can hide a loss on the other.
OUR_SCANS = "ours"


def _pairing(row: dict, condition: bool = True) -> tuple:
    """What must match between two arms for a row to pair: the venue, the input it was given under its condition,
    the reference view and the reference. Run names differ between arms, since each arm builds its own runs.

    Without `condition` the condition is left out (kept in the key as None, so the key's fields stay in place):
    two columns of the input ladder give the same input under different conditions, and that is what they compare.
    """
    if "input" not in row or "source" not in row:
        raise ValueError(f"{row['run']} was scored before rows named their input and source; score it again with e2e-score")
    return (row["venue"], row["input"], row["condition"] if condition else None, row["view"], row["reference"],
            row["source"])


def _paired(before: list[dict], after: list[dict], condition: bool = True) -> list[dict[tuple, dict]]:
    """Both arms' rows keyed by `_pairing`, refused, as the spec does, where they differ in their venues, inputs,
    conditions (when `condition`), views or which views were scored: a comparison on fewer is a different
    comparison, not a smaller one."""
    keyed = [{_pairing(r, condition): r for r in rows} for rows in (before, after)]
    if len(keyed[0]) != len(before) or len(keyed[1]) != len(after):
        raise ValueError("an arm scores the same input, view and reference twice")
    if keyed[0].keys() != keyed[1].keys():
        odd = sorted(keyed[0].keys() ^ keyed[1].keys(), key=str)
        raise ValueError(f"arms differ in {len(odd)} (venue, input, condition, view, reference) rows, e.g. {odd[:3]}")
    # Which views are scored depends on the reference and the input alone, so it must match; a mismatch means the
    # arms were scored against different data.
    for what, scored in (("scored", lambda r: r["scored"]), ("seen-scored", lambda r: r.get("capped_seen_cm") is not None)):
        differ = [k for k in keyed[0] if scored(keyed[0][k]) != scored(keyed[1][k])]
        if differ:
            raise ValueError(f"arms differ in which views are {what}: {differ[:3]}")
    return keyed


def compare_rows(before: list[dict], after: list[dict], seed: int, one_sided: bool = False,
                 resamples: int = BOOTSTRAP_RESAMPLES, conditions_differ: bool = False) -> dict:
    """Pair two arms' `views.jsonl` rows and compare them per source, reference and headline (`HEADLINES`), keyed
    `<source>/<reference>.<headline>`.

    Refuses arms that do not pair (`_paired`). Venues with no score in either arm are counted, not compared.
    The rows pair within one condition unless `conditions_differ`: an arm built under another condition (dense+assoc
    against dense) is then paired by venue, input, view and reference alone, as the spec asks, and each arm's
    conditions are reported. Without it a condition mismatch is refused, so arms are not crossed by accident.
    """
    keyed = _paired(before, after, condition=not conditions_differ)
    result: dict = {"rows": len(keyed[0]), "seed": seed, "one_sided": one_sided}
    if conditions_differ:
        result["conditions"] = {"before": sorted({r["condition"] for r in before}),
                                "after": sorted({r["condition"] for r in after})}
    for source, reference in sorted({(k[5], k[4]) for k in keyed[0]}):
        for field in HEADLINES:
            arms = []
            for rows in keyed:
                by_venue: dict[str, list[ViewScore]] = {}
                for key, r in rows.items():
                    if key[4] == reference and key[5] == source:
                        by_venue.setdefault(key[0], []).append(
                            ViewScore(**{k: r[k] for k in ViewScore.__dataclass_fields__ if k in r}))
                arms.append({v: venue_score(views, field) for v, views in by_venue.items()})
            unscored = sorted(v for v in arms[0] if arms[0][v] is None)
            pair = [{v: s for v, s in arm.items() if v not in unscored} for arm in arms]
            entry: dict = {"venues_without_score": unscored}
            if pair[0]:
                entry.update(compare(pair[0], pair[1], seed, one_sided, resamples).__dict__)
                entry["before_cm"] = float(np.mean(list(pair[0].values())))
                entry["after_cm"] = float(np.mean(list(pair[1].values())))
            result[f"{source}/{reference}.{field}"] = entry
    return result


def compare_scores(before, after, seed: int, one_sided: bool = False, drop: list[str] = (),
                   conditions_differ: bool = False) -> dict:
    """`compare_rows` on two `e2e-score` folders' `views.jsonl`.

    `drop` names inputs ("<venue>:<input>") left out of both arms before pairing, so the arms still match: a figure
    without runs known to be broken by something other than the change (a model's reply in the wrong format, say),
    read beside the full comparison, never instead of it. Every input named must be in both arms, or the list is wrong.
    """
    rows = [read_rows(before), read_rows(after)]
    drop = sorted(set(drop))
    if drop:
        for name, arm in zip(("before", "after"), rows):
            present = {f"{r['venue']}:{r['input']}" for r in arm}
            missing = [d for d in drop if d not in present]
            if missing:
                raise ValueError(f"{name} has no rows for {missing}: name inputs as <venue>:<input>, as views.jsonl does")
        rows = [[r for r in arm if f"{r['venue']}:{r['input']}" not in drop] for arm in rows]
    result = {"before": str(before), "after": str(after),
              **compare_rows(*rows, seed, one_sided, conditions_differ=conditions_differ)}
    result.update(_form(rows, one_sided))
    result.update(_objects(rows, seed, one_sided))
    return {**result, "dropped": drop} if drop else result


class RunsUnknown(ValueError):
    """An arm's per-venue runs cannot be found as they were scored, so nothing is read from them."""


def _dense_arms(rows: list[list[dict]]) -> list[dict[str, Path]]:
    """Each arm's per-venue (dense) runs, venue -> the run folder it was scored from; empty for arms of one-photo runs.

    Raises RunsUnknown for rows scored before they named their folder (never guessed from runs/: an arm of copies
    keeps the baseline's run names), and for a folder that is not here."""
    arms = []
    for arm in rows:
        dense = [r for r in arm if r.get("input") is None and r.get("source") == "arkitscenes"]
        if any("run_dir" not in r for r in dense):
            raise RunsUnknown("its rows were scored before they named their run folder; score it again with e2e-score")
        by_venue = {r["venue"]: Path(r["run_dir"]) for r in dense}
        for venue, run in by_venue.items():
            if not run.is_dir():
                raise RunsUnknown(f"{run} (venue {venue}) is not on this machine")
        arms.append(by_venue)
    return arms


def _runs_part(rows: list[list[dict]], part) -> dict:
    """`part(arms)` on both arms' per-venue runs, or a note of why they could not be read: the depth comparison stands
    without them, so a score folder that cannot name its runs costs only these lines."""
    try:
        arms = _dense_arms(rows)
    except RunsUnknown as error:
        return {"runs_unread": str(error)}
    return part(arms) if arms[0] and arms[1] else {}


def _objects(rows: list[list[dict]], seed: int, one_sided: bool) -> dict:
    """The object measure (`scoring.objects`) on both arms' per-venue runs, reported beside the depth scores."""
    from aomma.scoring import objects

    return _runs_part(rows, lambda arms: objects.compare_runs(*arms, seed, one_sided))


def _form(rows: list[list[dict]], one_sided: bool) -> dict:
    """The twin's form (`scoring.form`) in both arms' per-venue (dense) runs, each venue's run by arm from the rows; a
    one-sided comparison is val's, whose venues are held out, so it keeps counts only. A one-photo run is one of a
    venue's several inputs and builds no twin, so arms of those have none."""
    from aomma.scoring import form

    return _runs_part(rows, lambda arms: form.compare_runs(*arms, named=not one_sided))


def read_rows(folder) -> list[dict]:
    """An `e2e-score` folder's `views.jsonl`, one dict a row."""
    import json
    from pathlib import Path

    return [json.loads(line) for line in (Path(folder) / "views.jsonl").read_text().splitlines() if line.strip()]


@dataclass
class PairedGroup:
    """One line of `pair_rows`: two arms' means over the same rows. `seen_*_cm` are over only the rows where both
    arms have a seen score, so the two are over the same pixels' views; `seen_rows` says how many."""
    source: str
    reference: str
    venue: str
    input: str
    view: str | None
    rows: int
    a_cm: float | None
    b_cm: float | None
    seen_rows: int
    a_seen_cm: float | None
    b_seen_cm: float | None
    a_coverage: float | None
    b_coverage: float | None


def pair_rows(a: list[dict], b: list[dict], by_view: bool = False) -> list[PairedGroup]:
    """Two arms' `views.jsonl` rows paired by venue, input, view and reference, whatever their conditions (the ladder's
    columns give the same input under different conditions), and averaged per input, or per view with `by_view`.
    Refuses arms that do not pair (`_paired`). Unscored rows are counted in `rows` but averaged nowhere."""
    keyed = _paired(a, b, condition=False)
    groups: dict[tuple, list[tuple]] = {}
    for key in keyed[0]:
        venue, inp, _, view, reference, source = key
        groups.setdefault((source, reference, venue, inp, view if by_view else None), []).append(key)

    def mean(values: list) -> float | None:
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    out = []
    for (source, reference, venue, inp, view), keys in sorted(groups.items(), key=lambda g: tuple(map(str, g[0]))):
        ra, rb = [keyed[0][k] for k in keys], [keyed[1][k] for k in keys]
        seen = [i for i, k in enumerate(keys)
                if ra[i].get("capped_seen_cm") is not None and rb[i].get("capped_seen_cm") is not None]
        out.append(PairedGroup(
            source, reference, venue, inp, view, len(keys),
            mean([r.get("capped_cm") for r in ra if r["scored"]]), mean([r.get("capped_cm") for r in rb if r["scored"]]),
            len(seen), mean([ra[i]["capped_seen_cm"] for i in seen]), mean([rb[i]["capped_seen_cm"] for i in seen]),
            mean([r.get("coverage") for r in ra if r["scored"]]), mean([r.get("coverage") for r in rb if r["scored"]])))
    return out


def describe_pairs(a, b, groups: list[PairedGroup]) -> str:
    """The table `aomma e2e-pair` prints: one line per input (or view), arm A then arm B, cm to one decimal."""
    def cm(v):
        return "    -" if v is None else f"{v:5.1f}"

    def cov(v):
        return "   -" if v is None else f"{v:4.2f}"

    lines = [f"A = {a}", f"B = {b}",
             "source/reference  venue  input  view  rows | capped A     B | seen A     B  (rows) | coverage A    B"]
    for g in groups:
        lines.append(f"{g.source}/{g.reference}  {g.venue}  {g.input}  {g.view or '-'}  {g.rows} | {cm(g.a_cm)} {cm(g.b_cm)}"
                     f" | {cm(g.a_seen_cm)} {cm(g.b_seen_cm)} ({g.seen_rows}) | {cov(g.a_coverage)} {cov(g.b_coverage)}")
    return "\n".join(lines)


def describe_comparison(result: dict) -> str:
    """One line per reference and headline: after minus before (negative is better), its interval, the venues."""
    lines = [f"{result['after']} minus {result['before']}: {result['rows']} paired rows, seed {result['seed']}"]
    if result.get("dropped"):
        lines.append(f"without {len(result['dropped'])} inputs, left out of both arms: {', '.join(result['dropped'])}")
    from aomma.scoring import form, objects

    if conditions := result.get("conditions"):
        lines.append(f"conditions: {', '.join(conditions['before'])} -> {', '.join(conditions['after'])}")
    if result.get("runs_unread"):
        lines.append(f"twin form and objects not compared: {result['runs_unread']}")
    for key, entry in result.items():
        if not isinstance(entry, dict) or key in ("form", "objects", "conditions"):
            continue
        if "venues" not in entry:
            lines.append(f"{key}: no venue scored")
            continue
        interval = (f"80% one-sided upper {entry['high_cm']:+.2f}" if entry["one_sided"]
                    else f"95% [{entry['low_cm']:+.2f}, {entry['high_cm']:+.2f}]")
        lines.append(f"{key}: {entry['before_cm']:.2f} -> {entry['after_cm']:.2f} cm, difference "
                     f"{entry['mean_difference_cm']:+.2f} cm, {interval} over {entry['venues']} venues"
                     f" ({len(entry['venues_without_score'])} without a score); MDE {entry['mde_cm']:.2f} cm")
    return "\n".join(lines + form.describe(result) + objects.describe(result))
