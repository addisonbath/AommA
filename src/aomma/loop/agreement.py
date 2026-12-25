"""The agreement test's blind pairs: the user's eye on two twins of one room, to see whether the object measure picks
the twin the user would (specs/score.md, "Objects, beside depth": reported, not judged, until it agrees).

A pair is two twins of one venue that differ by one registered setting (`lab/agreement_variants.toml` builds and
draws them). Each goes to the dashboard's Review tab as A and B, sides set by the draw, with nothing that says which
arm either is: the pictures are drawn here into neutral folders, and the item's words name neither arm. The user
answers one question, "Which twin holds this room's objects better as separate things?": A, B, or about the same.

The pictures need no rendering and no score, so nothing the measure computes can reach the eye:
- from above: the measured points in grey and each twin's boxes outlined over them, one colour a box, with the
  cameras of the views below marked by number and their field of view, so a view can be found on the plan;
- from two of the venue's reference cameras, chosen where the two twins' boxes differ most on the photo: the photo,
  then each twin's box edges drawn on it, faint where the camera's own LiDAR measured a surface in front of them.

The repeats (the same pairs again, sides swapped) are posted only once every first pair is judged and
`REPEAT_GAP_DAYS` have passed since the last of those verdicts, so the user's self-agreement is measured on a memory
that has faded somewhat. Verdicts are collected into the round's folder by pair; the key is never read here.
"""

from __future__ import annotations

import colorsys
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# The repeats come at least this long after the last first verdict, so the first answers are not simply recalled:
# memory inflates self-agreement, and studies of raters' self-agreement wait about two weeks.
REPEAT_GAP_DAYS = 14.0
QUESTION = "Which twin holds this room's objects better as separate things?"
MEANINGS = {"pass": "A holds the room's objects better as separate things",
            "fail": "B holds them better",
            "unsure": "about the same, or can't tell"}
CHOICES = {"pass": "A", "fail": "B", "unsure": "about the same"}
ANSWER = {"pass": "A", "fail": "B", "unsure": "same"}
HOW_TO_READ = (
    "What you are judging: two twins of the same room, built from the same scan, differing in which of the room's "
    "things got a box and how they were boxed. Which is A and which is B was drawn at random, and nothing here says how "
    "either was made. Judge only the objects: does each real thing have one box of its own, around it, not shared with "
    "its neighbours or cut into pieces, and is there no box where there is no thing? Walls, floor and ceiling are not "
    "drawn.\n\n"
    "What counts as one object (the same rules the measure uses):\n"
    "- Anything you could pick up or move on its own is its own object: a chair pushed under a table, a cushion on a "
    "sofa, a lamp on a table, each thing on a shelf. A shelf's or a cabinet's box may contain its contents.\n"
    "- A unit is one object: a cabinet run, a vanity, a sideboard, a toilet with its cistern, a sectional sofa.\n"
    "- Fixtures standing off a wall are objects: taps, towel rails, pipes, a toilet-roll holder; so are curtains.\n"
    "- Anything flat in the wall's, floor's or ceiling's plane is part of the room, not an object: sockets, switches, "
    "recessed lights, baseboards, pictures flush on a wall. A missing box on one costs nothing; a box on one is wrong.\n"
    "- Door frames and closed doors are part of the room: a box on one is wrong. An open door's leaf may have a box.\n"
    "- A missing box counts against a twin, however small the thing. A box clearly the wrong size or place does not "
    "hold its thing. One box over two things holds at most one of them; the other is missing.\n"
    "How much each object matters is yours to weigh.\n\n"
    "The pictures:\n"
    "- From above: the measured points in grey, and the twin's boxes outlined, one colour a box (the colours mean "
    "nothing beyond telling boxes apart). The numbered wedges are the cameras of the views below: where each stood "
    "and what it saw.\n"
    "- From two of the room's cameras (the two where A and B differ most): each twin's boxes drawn on the photo, A "
    "above B. An edge drawn faint lies behind a surface that camera measured, so it is hidden from there.\n"
    "- Each box has a number, the same from above and from the cameras. Beside each camera's picture, the boxes it "
    "shows are listed one a line with the name the twin gave each (\"61  piano\"): what it took the box to hold; "
    "beside the views from above, all of them. A name can be wrong; judge what the box holds, and use the name to find boxes "
    "that miss their thing.\n\n"
    "Answer A, B, or about the same. About the same is a fair answer when the difference is too small to matter or "
    "you cannot tell.")
# A box edge is drawn faint where the camera's LiDAR measured a surface more than this in front of it: a few times
# the LiDAR's scatter (1-1.5 cm) plus a box's own slack, so edges on a surface's face stay solid.
HIDDEN_M = 0.15
# Points along each box edge, enough for a smooth line at the photo's size.
EDGE_SAMPLES = 200
PLAN_PX = 900
PLAN_MARGIN_M = 0.3
# A camera's field of view is drawn on the plan this far out: about across a room, so the wedge reads as where it looks
# without reaching over the whole plan.
FRUSTUM_M = 2.0
# The plan shows at most this many measured points: enough to read the room's furniture, fast to draw.
PLAN_POINTS = 80_000
VIEWS_SHOWN = 2
STATE = "eye_pairs.json"
VERDICTS = "verdicts.json"


def _colours(n: int) -> list[tuple[int, int, int]]:
    """n colours far apart in hue, bright enough on a dimmed photo."""
    return [tuple(round(255 * c) for c in colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.85, 1.0)) for i in range(n)]


def _ordered_ids(boxes: dict) -> list:
    """A twin's box keys (its instances) in plan order (by centre, x then y), so colours and numbers follow place."""
    return sorted(boxes, key=lambda k: (round(float(boxes[k][0][:, 0].mean()), 2),
                                        round(float(boxes[k][0][:, 1].mean()), 2)))


def _ordered(boxes: dict) -> list[tuple[np.ndarray, float, float]]:
    """A twin's boxes in plan order; box n is numbered n + 1 in the pictures."""
    return [boxes[k] for k in _ordered_ids(boxes)]


def _tag(draw: ImageDraw.ImageDraw, at: tuple[float, float], texts: list[str], colour: tuple, size: int,
         taken: list[tuple[float, float, float, float]], force: bool = False) -> bool:
    """A box's tag (the first of `texts` that fits, such as its number), in its colour on a dark patch so it
    reads over points, photos and other boxes, kept inside the picture. Each text is tried at `at`, then a tag's height
    or width away, so crowded tags spread out rather than stack; one that still overlaps a tag in `taken` is left out,
    unless `force`, when the last text goes at `at` anyway. Returns whether one was drawn."""
    width, height = draw.im.size

    def place(text: str, dx: float, dy: float) -> tuple[tuple[float, float, float, float], float]:
        left, top, right, bottom = draw.textbbox((0, 0), text, font_size=size, anchor="lt")
        w, h = right - left + 8, bottom - top + 6
        x = min(max(at[0] - w / 2 + dx * w, 0), width - w)
        y = min(max(at[1] - h + dy * h, 0), height - h)
        return (x, y, x + w, y + h), h

    def clear(rect) -> bool:
        return not any(rect[0] < o[2] and o[0] < rect[2] and rect[1] < o[3] and o[1] < rect[3] for o in taken)

    def draw_at(text: str, rect) -> bool:
        draw.rectangle(rect, fill=(20, 20, 20))
        draw.text((rect[0] + 4, rect[1] + 3), text, fill=colour, font_size=size, anchor="lt")
        taken.append(rect)
        return True

    shifts = ((0, 0), (0, 1), (0, -1), (0, 2), (-0.6, 0), (0.6, 0), (0, -2), (0, 3))
    for text in texts:
        for dx, dy in shifts:
            rect, _ = place(text, dx, dy)
            if clear(rect):
                return draw_at(text, rect)
    return draw_at(texts[-1], place(texts[-1], 0, 0)[0]) if force else False


def box_names(run: Path, boxes: dict) -> list[str]:
    """What the twin named each box (the meaning stage's name for its instance), in plan order."""
    meaning = json.loads((run / "meaning.json").read_text()) if (run / "meaning.json").is_file() else {}
    names = {m["instance"]: m.get("name", "") for m in meaning.get("meanings", [])}
    return [names.get(k, "") or "unnamed" for k in _ordered_ids(boxes)]


def legend(names: list[str], only: list[int] | None = None) -> str:
    """The numbered names, one a line (`only`: just those box indices, plan order)."""
    shown = range(len(names)) if only is None else sorted(only)
    return "\n".join(f"{i + 1:>3}  {names[i]}" for i in shown) or "  (none)"


def box_corners(footprint: np.ndarray, bottom: float, top: float) -> np.ndarray:
    """A box's corners in the run's world (+z up): the footprint at its bottom, then at its top."""
    return np.vstack([np.c_[footprint, np.full(len(footprint), bottom)], np.c_[footprint, np.full(len(footprint), top)]])


def box_edges(footprint: np.ndarray, bottom: float, top: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """A box's edges as pairs of run-world points: around the bottom, around the top, and the uprights."""
    corners = box_corners(footprint, bottom, top)
    n = len(footprint)
    return ([(corners[i], corners[(i + 1) % n]) for i in range(n)]
            + [(corners[n + i], corners[n + (i + 1) % n]) for i in range(n)]
            + [(corners[i], corners[n + i]) for i in range(n)])


def camera_wedge(view, to_run: np.ndarray, reach: float = FRUSTUM_M) -> tuple[np.ndarray, np.ndarray]:
    """A camera from above, in the run's frame: its centre, and its frustum's four far corners `reach` metres along the
    view direction (x, y each), so a camera tilted up or down draws a narrower wedge, as it sees less of the floor plan.
    `to_run` takes the scan's world to the run's (+z up)."""
    w, h = view.size
    fx, fy, cx, cy = view.k[0, 0], view.k[1, 1], view.k[0, 2], view.k[1, 2]
    # Camera axes x right, y up, looking down -z; image rows grow downwards.
    corners = np.array([[(u - cx) / fx * reach, -(v - cy) / fy * reach, -reach, 1.0]
                        for u, v in ((0, 0), (w, 0), (w, h), (0, h))])
    to = to_run @ view.camera_to_world
    centre = (to @ np.array([0.0, 0, 0, 1]))[:2]
    return centre, (corners @ to.T)[:, :2]


def plan_picture(points: np.ndarray, boxes: dict, bounds: tuple[float, float, float, float],
                 cameras: list[tuple[str, np.ndarray, np.ndarray]] = ()) -> Image.Image:
    """The room from above: measured points grey, each box's footprint outlined and lightly filled, and each camera in
    `cameras` (its label, centre and far corners from `camera_wedge`) as a shaded wedge (its frustum's outline from above) with its label. `bounds` (x0,
    y0, x1, y1, metres) is shared by both twins of a pair so their pictures line up."""
    x0, y0, x1, y1 = bounds
    scale = PLAN_PX / max(x1 - x0, y1 - y0)
    size = (round((x1 - x0) * scale), round((y1 - y0) * scale))

    def px(xy: np.ndarray) -> np.ndarray:
        # +y in the room is up on the page.
        return np.c_[(xy[:, 0] - x0) * scale, (y1 - xy[:, 1]) * scale]

    image = Image.new("RGB", size, (250, 250, 250))
    step = max(1, len(points) // PLAN_POINTS)
    dots = px(points[::step, :2]).round().astype(int)
    inside = (dots[:, 0] >= 0) & (dots[:, 0] < size[0]) & (dots[:, 1] >= 0) & (dots[:, 1] < size[1])
    grid = np.asarray(image).copy()
    grid[dots[inside, 1], dots[inside, 0]] = (165, 165, 165)
    image = Image.fromarray(grid)
    fill = Image.new("RGBA", size, (0, 0, 0, 0))
    draw_fill, draw = ImageDraw.Draw(fill), ImageDraw.Draw(image)
    ordered = _ordered(boxes)
    for (footprint, _, _), colour in zip(ordered, _colours(len(ordered))):
        draw_fill.polygon([tuple(p) for p in px(footprint)], fill=(*colour, 50))
    image = Image.alpha_composite(image.convert("RGBA"), fill).convert("RGB")
    draw = ImageDraw.Draw(image)
    for (footprint, _, _), colour in zip(ordered, _colours(len(ordered))):
        corners = [tuple(p) for p in px(footprint)]
        draw.line(corners + corners[:1], fill=colour, width=3)
    # Numbers where they fit, larger boxes first; a crowded box is found from the cameras and the list instead.
    taken: list = []
    colours = _colours(len(ordered))
    by_size = sorted(range(len(ordered)), key=lambda i: -float(np.ptp(ordered[i][0], axis=0).prod()))
    for i in by_size:
        centre = px(ordered[i][0]).mean(axis=0)
        _tag(draw, (float(centre[0]), float(centre[1]) + 9), [str(i + 1)], colours[i], 16, taken)
    if cameras:
        shade = Image.new("RGBA", size, (0, 0, 0, 0))
        for _, centre, far in cameras:
            ImageDraw.Draw(shade).polygon(_hull(px(np.vstack([centre, far]))), fill=(30, 30, 30, 40))
        image = Image.alpha_composite(image.convert("RGBA"), shade).convert("RGB")
        draw = ImageDraw.Draw(image)
    for label, centre, far in cameras:
        c, outline = tuple(px(centre[None])[0]), _hull(px(np.vstack([centre, far])))
        draw.line(outline + outline[:1], fill=(30, 30, 30), width=2)
        draw.ellipse([c[0] - 7, c[1] - 7, c[0] + 7, c[1] + 7], fill=(20, 20, 20))
        draw.text((c[0] + 10, c[1] - 10), label, fill=(20, 20, 20), font_size=22)
    return image


def _hull(xy: np.ndarray) -> list[tuple[float, float]]:
    """The convex hull of a few 2D points, in order (Andrew's monotone chain): a frustum's outline from above."""
    pts = sorted(set(map(tuple, np.round(xy, 3))))
    if len(pts) < 3:
        return pts

    def half(points):
        out = []
        for q in points:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]

    return half(pts) + half(pts[::-1])


def plan_bounds(points: np.ndarray) -> tuple[float, float, float, float]:
    """The plan's extent: the measured points' 1st to 99th percentile, with a margin (a few stray cells far out do not
    shrink the room)."""
    lo = np.percentile(points[:, :2], 1, axis=0) - PLAN_MARGIN_M
    hi = np.percentile(points[:, :2], 99, axis=0) + PLAN_MARGIN_M
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def edge_samples(boxes: dict, view, to_scan: np.ndarray, depth: np.ndarray | None
                 ) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Each box edge as pixels in `view` (the camera, `capture.View`), which of them are hidden behind a measured
    surface (`depth`, the view's LiDAR in metres at its own grid, NaN where unsure), and the box's index in plan
    order. Samples behind the camera are dropped."""
    found = []
    for index, (footprint, bottom, top) in enumerate(_ordered(boxes)):
        for a, b in box_edges(footprint, bottom, top):
            t = np.linspace(0.0, 1.0, EDGE_SAMPLES)[:, None]
            run_points = a + t * (b - a)
            scan_points = run_points @ to_scan[:3, :3].T + to_scan[:3, 3]
            pixels, along = view.project(scan_points)
            front = along > 0.05
            hidden = np.zeros(len(pixels), bool)
            if depth is not None:
                gh, gw = depth.shape
                gx = np.floor(pixels[:, 0] * gw / view.size[0]).astype(int)
                gy = np.floor(pixels[:, 1] * gh / view.size[1]).astype(int)
                on = front & (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
                measured = np.full(len(pixels), np.nan)
                measured[on] = depth[gy[on], gx[on]]
                hidden = np.isfinite(measured) & (along > measured + HIDDEN_M)
            found.append((pixels[front], hidden[front], index))
    return found


def visible(samples: list, size: tuple[int, int]) -> dict[int, tuple[float, float]]:
    """The boxes with an unhidden edge inside the picture: box index -> its topmost such point (where its tag goes)."""
    width, height = size
    seen: dict[int, tuple[float, float]] = {}
    for pixels, hidden, index in samples:
        keep = ~hidden & np.all(np.isfinite(pixels), axis=1)
        keep &= (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        if keep.any():
            top = pixels[keep][np.argmin(pixels[keep][:, 1])]
            if index not in seen or top[1] < seen[index][1]:
                seen[index] = (float(top[0]), float(top[1]))
    return seen


def view_picture(photo: Image.Image, samples: list, count: int) -> Image.Image:
    """The photo dimmed a little, each box's edges drawn in its colour (faint where hidden), and each box in view
    tagged with its number (names on the picture crowded it; they are listed under it instead)."""
    picture = Image.fromarray((np.asarray(photo.convert("RGB"), float) * 0.7).round().astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    colours = _colours(count)
    for pixels, hidden, index in samples:
        colour = colours[index]
        faint = tuple(round(0.45 * c + 0.55 * 128) for c in colour)
        for i in range(len(pixels) - 1):
            if not (np.all(np.isfinite(pixels[i])) and np.all(np.isfinite(pixels[i + 1]))):
                continue
            seg = [tuple(pixels[i]), tuple(pixels[i + 1])]
            if hidden[i] and hidden[i + 1]:
                if i % 4 < 2:  # dashed
                    draw.line(seg, fill=faint, width=2)
            else:
                draw.line(seg, fill=colour, width=4)
    # Tags sized to the photo, so they read at the size the Review tab shows it.
    size, taken = max(20, picture.size[1] // 30), []
    for index, at in sorted(visible(samples, picture.size).items(), key=lambda kv: kv[1][1]):
        _tag(draw, at, [str(index + 1)], colours[index], size, taken, force=True)
    return picture


def _edge_mask(samples: list, size: tuple[int, int], shrink: int = 4) -> np.ndarray:
    """Where a twin's visible box edges fall on the photo, at 1/`shrink` of its size, labelled by box index + 1."""
    w, h = size[0] // shrink, size[1] // shrink
    mask = np.zeros((h, w), int)
    for pixels, hidden, index in samples:
        keep = ~hidden
        x = np.floor(pixels[keep, 0] / shrink).astype(int)
        y = np.floor(pixels[keep, 1] / shrink).astype(int)
        on = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        mask[y[on], x[on]] = index + 1
    return mask


def differing_views(samples_a: dict[str, list], samples_b: dict[str, list], sizes: dict[str, tuple[int, int]],
                    n: int = VIEWS_SHOWN) -> list[str]:
    """The `n` views where the two twins' visible box edges differ on the most pixels (in either twin, not both),
    most first; ties in name order."""
    score = {}
    for name in sorted(samples_a):
        a, b = _edge_mask(samples_a[name], sizes[name]) > 0, _edge_mask(samples_b[name], sizes[name]) > 0
        score[name] = int((a ^ b).sum())
    return sorted(score, key=lambda name: (-score[name], name))[:n]


def pair_pictures(a_run: Path, b_run: Path, into: Path) -> list[dict]:
    """Draw a pair's pictures into `into` (named by side only) and return the Review tab's groups."""
    from aomma.data.capture import VENUE_RUN_TO_SCAN, Y_UP_TO_Z_UP
    from aomma.data.views import run_scan
    from aomma.scoring.endtoend import lidar_valid
    from aomma.scoring.objects import twin_boxes
    from aomma.stages import fuse as F

    into.mkdir(parents=True, exist_ok=True)
    boxes = {"A": twin_boxes(a_run / "twin.usda"), "B": twin_boxes(b_run / "twin.usda")}
    points = F.read(a_run).points
    capture, _ = run_scan(a_run)
    references = [v for v in capture.shots if v.role == "reference"]
    samples: dict[str, dict[str, list]] = {"A": {}, "B": {}}
    sizes = {}
    for view in references:
        depth, conf = capture.depth(view)
        depth = np.where(lidar_valid(depth, conf), depth, np.nan)
        sizes[view.name] = view.size
        for side in ("A", "B"):
            samples[side][view.name] = edge_samples(boxes[side], view, VENUE_RUN_TO_SCAN, depth)
    shown = differing_views(samples["A"], samples["B"], sizes)
    # Drawn after the views are chosen, so the plan marks the cameras shown below it.
    cameras = [(str(i), *camera_wedge(capture.view(name), Y_UP_TO_Z_UP)) for i, name in enumerate(shown, 1)]
    bounds = plan_bounds(points)
    names = {"A": box_names(a_run, boxes["A"]), "B": box_names(b_run, boxes["B"])}
    # A above B, each with its list of boxes beside it, one a line.
    groups = [{"label": "From above", "layout": "stack", "pictures": []}]
    for side in ("A", "B"):
        path = into / f"plan-{side}.png"
        plan_picture(points, boxes[side], bounds, cameras).save(path)
        groups[0]["pictures"].append({"label": f"{side}, from above ({len(boxes[side])} boxes)", "path": str(path),
                                      "side": f"{side}'s boxes\n{legend(names[side])}"})
    for number, name in enumerate(shown, 1):
        view = capture.view(name)
        photo = capture.photo(view)
        group = {"label": f"From camera {number} ({name})", "layout": "stack", "pictures": []}
        for side in ("A", "B"):
            path = into / f"view-{name}-{side}.jpg"
            view_picture(photo, samples[side][name], len(boxes[side])).save(path, quality=90)
            # The boxes this camera sees, one a line, beside the picture: no scrolling to look a number up.
            seen = legend(names[side], list(visible(samples[side][name], view.size)))
            group["pictures"].append({"label": side, "path": str(path), "side": f"{side}'s boxes seen here\n{seen}"})
        groups.append(group)
    return groups


def _read_pairs(folder: Path) -> dict:
    return json.loads((folder / "pairs.json").read_text())


def item_id(folder: Path, pair: str) -> str:
    return f"pair-{folder.name}-{pair}"


def post(folder: Path, eye_root: Path, which: str, now: float | None = None, pictures=pair_pictures) -> list[str]:
    """Put a draw's pairs in the Review tab: `which` is "first" (the drawn pairs) or "repeats" (refused until every
    first pair is judged and `REPEAT_GAP_DAYS` have passed since the last of those verdicts). Pairs already posted
    are skipped. Returns the new items' ids."""
    from aomma.dashboard import eye

    now = time.time() if now is None else now
    drawn = _read_pairs(folder)
    if which == "repeats":
        judged = [_verdict(eye_root, item_id(folder, p["pair"])) for p in drawn["first"]]
        if any(v is None for v in judged):
            waiting = sum(v is None for v in judged)
            raise SystemExit(f"{waiting} of the {len(judged)} first pairs are not judged yet; the repeats wait for all")
        ready = max(v["at"] for v in judged) + REPEAT_GAP_DAYS * 86400
        if now < ready:
            raise SystemExit(f"the repeats wait until {time.strftime('%d %b %H:%M', time.localtime(ready))}, "
                             f"{REPEAT_GAP_DAYS:g} days after the last first verdict")
    elif which != "first":
        raise ValueError("which is first or repeats")
    made = []
    for pair in drawn[which]:
        ident = item_id(folder, pair["pair"])
        if (eye_root / ident).exists():
            continue
        groups = pictures(Path(pair["a"]), Path(pair["b"]), folder / "pictures" / pair["pair"])
        # Named by when it was posted too: two draws may share pair names (S01 ...), and a judged card stays listed.
        title = f"Blind pair {pair['pair']}, posted {time.strftime('%d %b', time.localtime(now))}"
        eye.ask(eye_root, "pair", title, QUESTION, text=HOW_TO_READ, groups=groups,
                source="the agreement test", item_id=ident, meanings=MEANINGS, choices=CHOICES)
        made.append(ident)
    state = folder / STATE
    record = json.loads(state.read_text()) if state.is_file() else {}
    record.setdefault(which, now)
    state.write_text(json.dumps(record, indent=1) + "\n")
    return made


def _verdict(eye_root: Path, ident: str) -> dict | None:
    path = eye_root / ident / "verdict.json"
    return json.loads(path.read_text()) if path.is_file() else None


def collect(folder: Path, eye_root: Path) -> dict:
    """The user's answers so far, by pair (A, B or same, and when), written to the round's verdicts.json. Reads the
    Review tab only: the key stays unread."""
    drawn = _read_pairs(folder)
    found = {}
    for which in ("first", "repeats"):
        for pair in drawn[which]:
            v = _verdict(eye_root, item_id(folder, pair["pair"]))
            if v is not None:
                found[pair["pair"]] = {"answer": ANSWER[v["verdict"]], "at": v["at"], "note": v.get("note", ""),
                                       **({"of": pair["of"]} if "of" in pair else {})}
    out = {"first": len(drawn["first"]), "repeats": len(drawn["repeats"]), "answers": found}
    (folder / VERDICTS).write_text(json.dumps(out, indent=1) + "\n")
    return out
