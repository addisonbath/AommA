"""Depth proposes walls, the VLM confirms: the shell's wall pixels checked against the room's deepest layer.

The survey's wall boxes say where wall is by meaning, and a box drawn round a pantry or a tall cabinet makes the
cabinet's face a wall. Depth says where the farthest upright surface is, since nothing in a room stands behind its
walls, but where a cabinet hides the wall the cabinet is the farthest thing there. So each asks the other:

- depth's walls (`depth_walls`): from the camera, in plan, each `BIN_DEG` of bearing keeps its deepest layer of
  upright points (within `room._LAYER_M` of its `DEEP_PERCENTILE` reach); walls are lines through those layers, one
  vote per bearing, so a cabinet near the camera, filling many pixels and few bearings, outvotes nothing. A line most
  of whose bearings see something behind it stands in front of the walls and is dropped. A pixel is depth's wall if
  its point lies on one of those walls' layers within its span;
- the pieces (`pieces`): the pixels depth or the survey's wall masks call wall, split into both / depth only /
  survey only; each connected piece of `MIN_SHARE` of the photo or more;
- each piece is shown to the VLM outlined on the whole photo (the rest dimmed) and asked: the room's own wall, a
  thing in front of a wall, or both (`ask`). On the 48 test runs the whole photo kept gate 1 from losing a wall that
  a close-up, cropped to a bed or a counter, called a thing.

Then (`confirm`): a piece the VLM calls a thing leaves every wall mask; a piece only depth proposed that it calls wall
joins the survey wall whose mask holds most of the same depth wall, or a wall of its own. "both" changes nothing.
The shell fits its walls from the masks so edited, and the label map takes the same edits from
masks/wall_confirm/ (`rejected.png`, `added_<wall>.png`).

On unless `WALL_CONFIRM` is False (on by default since the milestone round on 48 runs: gate 1 36 -> 37 of 45, the
pantry wall on KitchenScan 006 fixed, gates 1b-4 no worse, passed by eye). Writes wall_confirm.json (each piece, its part, the
answer and what was done), debug/wall_confirm/<n>.jpg (what the VLM was shown) and debug/wall_confirm.jpg.
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_opening, label as connected

from aomma.vlm.ledger import Ledger
from aomma.stages.image import to_jpeg
from aomma.stages.proxy import Proxy
from aomma.stages.relook import close_up
from aomma.stages.room import _LAYER_M, tidy_walls, wall_face
from aomma.stages.wallpoints import _SIDEWAYS_DEG
from aomma.stages.world import facing, surface_normals

# Depth proposes the walls and the VLM confirms each piece where depth and the survey disagree. On since its milestone
# round was passed by eye: gate 1 36 -> 37 of 45, the pantry that had been built as wall right (wall IoU 0.46 -> 0.94),
# gates 1b-4 no worse.
WALL_CONFIRM = True
# Pieces split by the depth wall each pixel lies on, so that one question is about one surface: on KitchenScan 010 a
# cabinet's side and the backsplash, on two depth walls, joined under the wall cabinets into one piece the VLM called
# wall; asked apart, the side was a cabinet. Off until judged in a round.
SPLIT_BY_DEPTH_WALL = False
# A wall stands upright, and the points say whether a surface does. On 42897863's input 340976.976 the camera looks 79
# degrees down at a book on a level surface: the survey called that surface a wall, and depth's walls took it in too,
# since `on_walls` places pixels by plan position alone; asked "the room's own wall, or a thing in front of one" about
# a surface that is neither, qwen4 answered thing 7 times in 10 and wall 3, and that one answer moved the input's
# score by 12-30 cm between builds. On: a piece most of whose measured points do not face sideways (the test
# `envelope_samples` uses) is not asked about; where the survey called it wall it is taken out of the walls. Per piece,
# not per pixel, since a wall's normals are noisy at its edges. Off until judged in a round (`lab/with.py
# walls_upright`).
WALLS_UPRIGHT = False
# A piece is not upright when more than this share of its pixels with a measured normal do not face sideways: the
# majority, with no finer number measured to prefer.
NOT_UPRIGHT_SHARE = 0.5

# The envelope: bearings this wide, each kept if it holds this many upright points, its deep layer measured from this
# percentile of their reach (the farthest few are noise past the wall), above this height (the floor's own edge).
BIN_DEG = 0.5
DEEP_PERCENTILE = 98
MIN_BIN_POINTS = 20
ABOVE_FLOOR_M = 0.15
# A bearing's sample lies on a wall's line within this: the reference's 4 cm on a surface plus the bin's own width at a
# few metres.
LINE_TOL_M = 0.06
# A wall is seen over at least this many bearings (2.5 degrees).
MIN_BEARINGS = 5
MAX_WALLS = 6
# A piece smaller than this share of the photo is not asked about.
MIN_SHARE = 0.002

PROMPT = """\
This is a photo of a {room_type}. The room is being rebuilt as a 3D scene: first the room's own walls,
then everything in it. Look at the surface inside the magenta outline (what lies outside the outline is dimmed).

Is that surface the room's own wall, or something in front of a wall?
- "wall": the wall itself: painted plaster or drywall, tiles or a backsplash fixed to it, the wall around a window
  or a door, or a wall seen through an arch or a doorway.
- "thing": the front, side, end panel or top of something built in or standing in front of a wall, such as a
  cabinet, a pantry, a range hood, an appliance, shelving or furniture.
- "both": the outline clearly takes in a large part of each.

Reply with JSON only: {{"what": "<what the outlined surface is, at most 8 words>", "answer": "wall", "thing" or "both"}}
"""
SCHEMA = {"type": "object",
          "properties": {"what": {"type": "string"}, "answer": {"type": "string", "enum": ["wall", "thing", "both"]}},
          "required": ["what", "answer"], "additionalProperties": False}

FOLDER = Path("masks") / "wall_confirm"
REPORT = "wall_confirm.json"


def envelope_samples(world: np.ndarray, eye: np.ndarray, held: np.ndarray) -> np.ndarray:
    """One plan point per bearing (the median of its deep layer) and the layer's top, as rows (x, y, top)."""
    valid = np.isfinite(world).all(-1)
    normals = surface_normals(world)
    sideways = np.isfinite(normals).all(-1) & ~facing(normals, np.array([0.0, 0.0, 1.0]), _SIDEWAYS_DEG)
    with np.errstate(invalid="ignore"):
        cand = valid & sideways & ~held & (world[..., 2] > ABOVE_FLOOR_M)
    rows, cols = np.nonzero(cand)
    d = world[rows, cols, :2] - eye[:2]
    bins = np.floor(np.degrees(np.arctan2(d[:, 1], d[:, 0])) / BIN_DEG).astype(int)
    reach = np.hypot(d[:, 0], d[:, 1])
    order = np.argsort(bins)
    samples = []
    for group in np.split(order, np.flatnonzero(np.diff(bins[order])) + 1):
        if len(group) < MIN_BIN_POINTS:
            continue
        layer = group[reach[group] >= np.percentile(reach[group], DEEP_PERCENTILE) - _LAYER_M]
        pts = world[rows[layer], cols[layer]]
        samples.append((*np.median(pts[:, :2], axis=0), float(np.percentile(pts[:, 2], 99))))
    return np.array(samples).reshape(-1, 3)


def fit_lines(samples: np.ndarray, eye: np.ndarray) -> list[Proxy]:
    """Walls as lines through the bearings' samples, each bearing one vote: sequential RANSAC, `LINE_TOL_M`,
    `MIN_BEARINGS`. A line standing in front of the envelope (`stands_in_front`) is not a wall."""
    rng = np.random.default_rng(0)
    plan, tops = samples[:, :2], samples[:, 2]
    walls = []
    left = np.ones(len(plan), bool)
    while left.sum() >= MIN_BEARINGS and len(walls) < MAX_WALLS:
        idx = np.flatnonzero(left)
        best = None
        for _ in range(400):
            a, b = plan[rng.choice(idx, 2, replace=False)]
            along = b - a
            if np.linalg.norm(along) < 0.2:
                continue
            normal = np.array([-along[1], along[0]]) / np.linalg.norm(along)
            inl = left & (np.abs((plan - a) @ normal) < LINE_TOL_M)
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < MIN_BEARINGS:
            break
        centre = plan[best].mean(0)
        along = np.linalg.svd(plan[best] - centre, full_matrices=False)[2][0]
        normal = np.array([-along[1], along[0]])
        if normal @ (eye[:2] - centre) < 0:
            normal = -normal
        on = left & (np.abs((plan - centre) @ normal) < LINE_TOL_M)
        span = (plan[on] - centre) @ along
        start, end = np.percentile(span, [1, 99])
        face = float(np.median((plan[on] - centre) @ normal))
        middle = centre + along * (start + end) / 2 + normal * (face - 0.025)
        walls.append(Proxy(id=f"depth_wall_{len(walls) + 1}",
                           size=(float(end - start), 0.05, float(max(np.percentile(tops[on], 99), 2.4))),
                           translate=(float(middle[0]), float(middle[1]), 0.0),
                           yaw_deg=float(np.degrees(np.arctan2(along[1], along[0]))), color=(0.5, 0.5, 0.5)))
        left &= ~on
    return [w for w in walls if not stands_in_front(w, plan, eye)]


def stands_in_front(wall: Proxy, plan: np.ndarray, eye: np.ndarray) -> bool:
    """Whether most bearings that cross the wall's line within its span see the envelope behind it (by more than
    `LINE_TOL_M`): nothing in the room stands behind a wall."""
    origin, along, normal = wall_face(wall, eye)
    rays = plan - eye[:2]
    reach = np.linalg.norm(rays, axis=1)
    dirs = rays / reach[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((origin[:2] - eye[:2]) @ normal[:2]) / (dirs @ normal[:2])
        hit = eye[:2] + dirs * t[:, None]
        share = (hit - origin[:2]) @ along[:2] / (along[:2] @ along[:2])
    crossed = np.isfinite(t) & (t > 0) & (share >= 0) & (share <= 1)
    if not crossed.any():
        return False
    return bool((reach[crossed] > t[crossed] + LINE_TOL_M).mean() > 0.5)


def on_walls(world: np.ndarray, eye: np.ndarray, walls: list[Proxy]) -> np.ndarray:
    """Which wall (index) each pixel's point lies on, -1 for none: within its span (5 cm past each end), from 10 cm
    behind its face to `_LAYER_M` in front (the fitter puts the face at the back of the layer), below its top."""
    best = np.full(world.shape[:2], -1)
    gap = np.full(world.shape[:2], np.inf)
    for i, wall in enumerate(walls):
        origin, along, normal = wall_face(wall, eye)
        rel = world[..., :2] - origin[:2]
        length = float(np.linalg.norm(along[:2]))
        t = rel @ (along[:2] / length)
        ahead = rel @ normal[:2]
        with np.errstate(invalid="ignore"):
            on = (t >= -0.05) & (t <= length + 0.05) & (ahead >= -0.10) & (ahead <= _LAYER_M) \
                & (world[..., 2] <= wall.size[2] + 0.1)
        nearer = on & (np.abs(ahead) < gap)
        best[nearer], gap[nearer] = i, np.abs(ahead)[nearer]
    return best


def depth_walls(world: np.ndarray, eye: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, list[Proxy]]:
    """Each pixel's depth wall (index, -1 for none; never a `held` pixel), and the walls."""
    samples = envelope_samples(world, eye, held)
    walls = tidy_walls(fit_lines(samples, eye)) if len(samples) >= MIN_BEARINGS else []
    which = on_walls(world, eye, walls) if walls else np.full(world.shape[:2], -1)
    which[held | ~np.isfinite(world).all(-1)] = -1
    return which, walls


def not_upright(world: np.ndarray) -> np.ndarray:
    """Per pixel: 1 where the point's measured surface does not face sideways, 0 where it does, -1 where unmeasured."""
    normals = surface_normals(world)
    measured = np.isfinite(normals).all(-1)
    out = np.full(world.shape[:2], -1, np.int8)
    out[measured] = facing(normals[measured], np.array([0.0, 0.0, 1.0]), _SIDEWAYS_DEG)
    return out


def lies_level(mask: np.ndarray, level: np.ndarray) -> bool:
    """Whether most of the piece's measured pixels do not face sideways (`NOT_UPRIGHT_SHARE`)."""
    measured = mask & (level >= 0)
    return bool(measured.any()) and float((level[measured] == 1).mean()) > NOT_UPRIGHT_SHARE


def pieces(survey_wall: np.ndarray, depth_wall: np.ndarray, which: np.ndarray | None = None) -> list[tuple[str, np.ndarray]]:
    """The connected pieces, `MIN_SHARE` of the photo or more, of where both, depth only or the survey only call wall.
    Given `which` (the depth wall each pixel lies on, -1 for none), a piece is also split where it crosses from one
    depth wall to another."""
    least = MIN_SHARE * survey_wall.size
    found = []
    for part, mask in (("both", survey_wall & depth_wall), ("depth_only", depth_wall & ~survey_wall),
                       ("survey_only", survey_wall & ~depth_wall)):
        mask = binary_opening(mask, iterations=2)
        groups = [mask] if which is None else [mask & (which == i) for i in np.unique(which[mask])]
        for group in groups:
            parts, n = connected(group)
            for i in range(1, n + 1):
                piece = parts == i
                if piece.sum() >= least:
                    found.append((part, piece))
    return found


def ask(vlm, ledger: Ledger, photo: Image.Image, mask: np.ndarray, room_type: str) -> tuple[dict, Image.Image]:
    """The VLM's answer on one piece ({"answer", "what"}; "error" if the reply would not parse), and what it was shown."""
    shown = close_up(photo, mask, (0, 0, mask.shape[1], mask.shape[0]))
    ledger.check_budget()  # one call per piece, so a room of many pieces could run well past the cap; raises
    text = ""
    try:
        text, usage = vlm.ask(to_jpeg(shown), PROMPT.format(room_type=room_type or "room"), SCHEMA, label="wall confirm")
        ledger.record("wall-confirm", usage)
        found = re.search(r"\{.*\}", text, re.S)
        reply = json.loads(found.group(0) if found else text)
        return {"answer": reply.get("answer"), "what": reply.get("what")}, shown
    except Exception as error:  # an unparsed reply changes nothing
        return {"error": repr(error)[:200], "raw": text[:300]}, shown


def _key(mask: np.ndarray) -> str:
    return hashlib.sha1(np.packbits(mask).tobytes() + bytes(str(mask.shape), "ascii")).hexdigest()[:16]


def clear(run_dir: Path) -> None:
    """Take out an earlier confirm's edits (the switch off, or before a new one)."""
    shutil.rmtree(run_dir / FOLDER, ignore_errors=True)
    (run_dir / REPORT).unlink(missing_ok=True)


def confirm(run_dir: Path, photo: Image.Image, world: np.ndarray, eye: np.ndarray, wall_masks: dict[str, np.ndarray],
            held: np.ndarray, vlm, ledger: Ledger) -> dict[str, np.ndarray]:
    """The survey's wall masks with the VLM's word on each piece; writes masks/wall_confirm/, wall_confirm.json and the
    debug pictures. Answers already given to the same piece (the shell built again, the same masks) are reused."""
    earlier = {}
    if (run_dir / REPORT).exists():
        earlier = {p["key"]: p for p in json.loads((run_dir / REPORT).read_text()).get("pieces", []) if "answer" in p}
    shutil.rmtree(run_dir / FOLDER, ignore_errors=True)
    size = next(iter(wall_masks.values())).shape
    survey_wall = np.any(list(wall_masks.values()), axis=0) & ~held
    which, walls = depth_walls(world, eye, held)
    room_type = json.loads((run_dir / "survey.json").read_text()).get("room_type", "room")
    (run_dir / "debug" / "wall_confirm").mkdir(parents=True, exist_ok=True)
    rejected = np.zeros(size, bool)
    added: dict[str, np.ndarray] = {}
    report = []
    found = pieces(survey_wall, which >= 0, which if SPLIT_BY_DEPTH_WALL else None)
    level = not_upright(world) if WALLS_UPRIGHT else None
    for n, (part, mask) in enumerate(found, start=1):
        key = _key(mask)
        if level is not None and lies_level(mask, level):
            done = "taken out of the walls" if part != "depth_only" else "nothing"
            if part != "depth_only":
                rejected |= mask
            report.append({"n": n, "key": key, "part": part, "share": round(float(mask.mean()), 4),
                           "answer": "not upright", "what": "measured: its points do not face sideways", "done": done})
            print(f"wall confirm {n:02d} ({part}, {mask.mean():.1%} of the photo): not upright, not asked; {done}",
                  flush=True)
            continue
        if key in earlier:
            reply = {k: earlier[key][k] for k in ("answer", "what")}
        else:
            reply, shown = ask(vlm, ledger, photo, mask, room_type)
            shown.save(run_dir / "debug" / "wall_confirm" / f"{n:02d}.jpg", quality=85)
        done = "nothing"
        if reply.get("answer") == "thing":
            rejected |= mask
            done = "taken out of the walls"
        elif reply.get("answer") == "wall" and part == "depth_only":
            on = which[mask]
            wall_index = int(np.bincount(on[on >= 0]).argmax()) if (on >= 0).any() else -1
            same = which == wall_index
            owner = max(wall_masks, key=lambda oid: int((wall_masks[oid] & same).sum()))
            if not (wall_masks[owner] & same).any():
                owner = f"wall_confirmed_{wall_index + 1}"
            added[owner] = added.get(owner, np.zeros(size, bool)) | mask
            done = f"added to {owner}"
        report.append({"n": n, "key": key, "part": part, "share": round(float(mask.mean()), 4), **reply, "done": done})
        print(f"wall confirm {n:02d} ({part}, {mask.mean():.1%} of the photo): {reply.get('answer', 'no answer')}"
              f" ({reply.get('what', reply.get('error', ''))}); {done}", flush=True)
    edited = {oid: m & ~rejected for oid, m in wall_masks.items()}
    for oid, mask in added.items():
        edited[oid] = edited.get(oid, np.zeros(size, bool)) | mask
    (run_dir / FOLDER).mkdir(parents=True, exist_ok=True)
    Image.fromarray(rejected).save(run_dir / FOLDER / "rejected.png")
    for oid, mask in added.items():
        Image.fromarray(mask).save(run_dir / FOLDER / f"added_{oid}.png")
    (run_dir / REPORT).write_text(json.dumps({
        "depth_walls": len(walls), "pieces": report,
        "rejected_share": round(float(rejected.mean()), 4),
        "added": {oid: round(float(m.mean()), 4) for oid, m in added.items()},
    }, indent=2))
    _picture(photo, report, found).save(run_dir / "debug" / "wall_confirm.jpg", quality=85)
    return edited


def _picture(photo: Image.Image, report: list[dict], found: list[tuple[str, np.ndarray]]) -> Image.Image:
    """The photo with each piece tinted by what was done: red taken out, green added, grey left; numbered."""
    image = photo.convert("RGB")
    out = np.asarray(image).astype(float)
    colours = {"taken": (230, 40, 40), "added": (40, 200, 60), "nothing": (150, 150, 150)}
    marks = []
    for entry, (_, mask) in zip(report, found):
        big = np.asarray(Image.fromarray(mask).resize(image.size, Image.NEAREST)) if mask.shape[::-1] != image.size else mask
        colour = colours[entry["done"].split()[0] if entry["done"] != "nothing" else "nothing"]
        out[big] = out[big] * 0.5 + np.array(colour) * 0.5
        rows, cols = np.nonzero(big)
        marks.append((int(cols.mean()), int(rows.mean()), str(entry["n"])))
    picture = Image.fromarray(out.astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    for x, y, text in marks:
        draw.text((x, y), text, fill=(255, 255, 255))
    return picture
