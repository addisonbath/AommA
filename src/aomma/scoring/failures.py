"""Failure groups: where the end-to-end score's error comes from, so the loop works on what costs most.

The headline score is a capped mean over a view's trusted reference pixels (`endtoend._errors`), so it splits exactly:
each pixel's capped error belongs to one cell, and a view's cells sum to its score. A cell is two measured facts
about the pixel:

- which part of the twin drew it, by the kind the run itself gave that part (a wall from `walls.json`, otherwise the
  class `labels.json` gave its id: floor, ceiling, builtin, large, small, ...), or `none` where nothing was built. A
  per-venue run's twin (`stages.twin`) names its own parts: its planes by kind (floor, ceiling, wall) and its boxes
  as `box`, or `box-no-mask` where the instance was grouped by geometry alone, no frame's mask landing on it (such
  groups join what touches: a sofa's seat and a lamp in one 1.9 m box on a train room);
- how it is wrong: `unbuilt` (no surface, counted at the cap), `front` (the surface is nearer than the room's, so
  something stands where there is nothing), `behind` (farther, so a surface is missing or set back), or `close`
  (within the tolerance the scorer already trusts a LiDAR match at, `endtoend.SEEN_WITHIN_M`).

Kinds are only labels on groups: no rule here differs by kind, and no threshold is new. A group's cost is the
centimetres of the headline it accounts for, averaged by venue as the headline is, so the groups of a score folder
sum to its headline and rank what a change could gain at most.
"""

import json
from pathlib import Path

import numpy as np

from aomma.scoring.endtoend import CAP_M, SEEN_WITHIN_M

NONE = "none"  # no part drew the pixel
OTHER = "other"  # a part the run's files do not name
HOWS = ("unbuilt", "front", "behind", "close")


def twin_kinds(run: Path) -> dict[str, str]:
    """A per-venue run's twin parts by the names its scene gives them (`stages.twin`): each plane `<kind>_<n>` its
    kind, each box `box_<instance>` `box`, or `box-no-mask` where no frame's mask named the instance."""
    from aomma.stages import instances as I
    from aomma.stages import twin as T

    record = T.Twin.read(run)
    kinds = {f"{kind}_{n}": kind for kind, count in record.planes.items() for n in range(1, count + 1)}
    masked = {i.id: i.label is not None for i in I.Instances.read(run).instances}
    kinds.update({f"box_{n}": "box" if masked.get(n) else "box-no-mask" for n in record.boxed})
    return kinds


def part_kinds(run: Path) -> dict[str, str]:
    """Each part's kind as the run's own files give it: a per-venue run's twin by its record (`twin_kinds`); else
    walls from `walls.json`, the rest by `labels.json`'s class."""
    from aomma.stages.twin import TWIN_FILE

    if (run / TWIN_FILE).exists():
        return twin_kinds(run)
    kinds: dict[str, str] = {}
    labels_path = run / "labels.json"
    if labels_path.exists():
        labels = json.loads(labels_path.read_text())
        for entry in labels if isinstance(labels, list) else labels.get("labels", []):
            kinds[entry["id"]] = entry["class"]
    walls_path = run / "walls.json"
    if walls_path.exists():
        kinds.update({wall["id"]: "wall" for wall in json.loads(walls_path.read_text())})
    return kinds


def reduce_ids(ids: np.ndarray, rendered: np.ndarray, reduced: np.ndarray) -> np.ndarray:
    """The part at each cell of a render reduced by 2x2 blocks (`endtoend.reduce_render`): of the block's built pixels,
    the one whose depth is nearest the cell's reduced depth, so the part named is the one the scored depth came from;
    0 where the block has none."""
    rows, cols = reduced.shape
    def blocks(values: np.ndarray) -> np.ndarray:
        cut = values[:rows * 2, :cols * 2].reshape(rows, 2, cols, 2).transpose(0, 2, 1, 3)
        return cut.reshape(rows, cols, 4)
    depth, part = blocks(rendered).astype(float), blocks(ids)
    gap = np.where(np.isfinite(depth), np.abs(depth - np.where(np.isfinite(reduced), reduced, 0.0)[..., None]), np.inf)
    nearest = np.take_along_axis(part, gap.argmin(axis=-1)[..., None], axis=-1)[..., 0]
    return np.where(np.isfinite(reduced), nearest, 0)


def cells(rendered: np.ndarray, reference: np.ndarray, where: np.ndarray, ids: np.ndarray, names: list[str],
          kinds: dict[str, str]) -> dict[str, float]:
    """Each cell's share of the capped mean error over the pixels `where`, in cm, named `<kind>/<how>`; the values sum
    to `endtoend._errors`' capped mean. `ids` are 1-based indices into `names`, 0 where nothing was drawn."""
    found, truth, part = rendered[where], reference[where], ids[where]
    finite = np.isfinite(found)
    signed = np.where(finite, found, 0.0) - truth
    error = np.where(finite, np.minimum(np.abs(signed), CAP_M), CAP_M)
    how = np.where(~finite, 0, np.where(np.abs(signed) <= SEEN_WITHIN_M, 3, np.where(signed < 0, 1, 2)))
    kind_of = np.array([NONE] + [kinds.get(name, OTHER) for name in names])
    kind = kind_of[np.where(finite, part, 0)]
    out: dict[str, float] = {}
    count = error.size
    for k in np.unique(kind):
        for h in range(len(HOWS)):
            pick = (kind == k) & (how == h)
            if pick.any():
                out[f"{k}/{HOWS[h]}"] = float(error[pick].sum() / count * 100)
    return out


def groups(rows: list[dict], field: str = "cells_seen_cm") -> list[dict]:
    """Rank the cells of score rows (one reference and source, as `endtoend.score_runs` writes them) by the
    centimetres of the headline each accounts for: per venue the mean over its scored views (a cell absent from a
    view counts 0 there), then the mean over venues, as `endtoend.venue_score` and the comparison average."""
    by_venue: dict[str, list[dict[str, float]]] = {}
    runs_hit: dict[str, set[str]] = {}
    for row in rows:
        view_cells = row.get(field)
        if view_cells is None:
            continue
        by_venue.setdefault(row["venue"], []).append(view_cells)
        for name, cost in view_cells.items():
            if cost > 0:
                runs_hit.setdefault(name, set()).add(row["run"])
    if not by_venue:
        return []
    names = sorted({name for views in by_venue.values() for view in views for name in view})
    venue_costs = {name: [float(np.mean([view.get(name, 0.0) for view in views])) for views in by_venue.values()]
                   for name in names}
    ranked = [{"cell": name, "cost_cm": float(np.mean(costs)), "venues": int(sum(c > 0 for c in costs)),
               "runs": len(runs_hit.get(name, ())), "worst_venue_cm": float(max(costs))}
              for name, costs in venue_costs.items()]
    ranked.sort(key=lambda g: -g["cost_cm"])
    return ranked


def describe(ranked: list[dict], headline_cm: float | None = None, top: int = 12) -> str:
    """The ranking as a few plain lines: each group's cost, its share of the headline, and how widely it falls."""
    total = sum(g["cost_cm"] for g in ranked)
    lines = [f"{len(ranked)} groups, summing to {total:.2f} cm" +
             (f" (headline {headline_cm:.2f} cm)" if headline_cm is not None else "")]
    for g in ranked[:top]:
        lines.append(f"  {g['cell']:<22} {g['cost_cm']:6.2f} cm  {g['cost_cm'] / total:5.1%}  "
                     f"{g['venues']} venues, {g['runs']} runs, worst venue {g['worst_venue_cm']:.2f} cm")
    return "\n".join(lines)


def group_folder(folder: Path, seen: bool = True) -> dict[str, list[dict]]:
    """An e2e-score folder's groups, one ranking per source, condition and reference (never pooled across them: the
    devices, the input ladder's rungs and the two references fail differently). Rows scored before the cells existed
    have none, and are left out; the result says how many."""
    from aomma.scoring.endtoend import read_rows

    field = "cells_seen_cm" if seen else "cells_cm"
    rows = read_rows(folder)
    out: dict[str, list[dict]] = {}
    for key in sorted({(r["source"], r["condition"], r["reference"]) for r in rows}):
        picked = [r for r in rows if (r["source"], r["condition"], r["reference"]) == key]
        if any(field in r for r in picked):
            out["/".join(map(str, key))] = groups(picked, field)
    return out


def describe_folder(found: dict[str, list[dict]], top: int = 12) -> str:
    if not found:
        return "no row has failure cells: score the runs again with this code (aomma e2e-score)"
    return "\n\n".join(f"{key}\n{describe(ranked, top=top)}" for key, ranked in found.items())
