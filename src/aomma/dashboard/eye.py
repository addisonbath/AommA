"""The by-eye review queue: things waiting for the user's eye, and the verdicts they give back.

Under the working rules a fix goes in on the user's eye, so what they look at has one place: the dashboard's Review
tab. An item is a folder `eye/<id>/` holding `item.json` (what it is, the question, a text, groups of pictures copied
in so a later rebuild cannot change what was judged) and, once judged, `verdict.json`. Each verdict is also appended
to `eye/verdicts.jsonl`, in the order given; Claude reads the new ones (`aomma eye-verdicts`) when the user asks.

Items come from four places: a round that has finished (made here, the first time the queue is read after it
ends), a fix waiting to go in, a gate failure, and a report from a handed-off exploration (the last three by
`aomma eye-ask <spec.json>`).
"""

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

KINDS = ("round", "fix", "gate", "report", "audit", "digest", "pair")
VERDICTS = ("pass", "fail", "unsure")
# What each verdict means, shown at the top of every item, by kind; an item can give its own.
MEANINGS = {
    "round": {"pass": "the change does what it is meant to on the targets and nothing else is worse: it goes in",
              "fail": "it does not fix the targets, or it makes something else worse: it stays out",
              "unsure": "the pictures do not show enough to say"},
    "fix": {"pass": "the fix does what it is meant to and nothing else is worse: it goes in",
            "fail": "it does not fix it, or it makes something else worse: it stays out",
            "unsure": "the pictures do not show enough to say"},
    "gate": {"pass": "the run looks right: the gate is failing it wrongly (the measure or its reference is wrong)",
             "fail": "the run really gets it wrong: the gate is right",
             "unsure": "the pictures do not show enough to say"},
    "report": {"pass": "the findings hold up in the pictures",
               "fail": "they do not",
               "unsure": "the pictures do not show enough to say"},
    # The loop's audit of a decided change on one dev venue (loop/audit.py, which gives the full wording).
    "audit": {"pass": "better", "fail": "worse", "unsure": "can't see a difference"},
    # The loop's weekly digest (loop/digest.py): read, and either nothing in it needs the user or something does.
    "digest": {"pass": "read: nothing in it needs me beyond what it lists",
               "fail": "something in it needs acting on: say what in the note",
               "unsure": "I need more than the digest shows to say"},
    # A blind pair of the agreement test (loop/agreement.py, which gives the full wording).
    "pair": {"pass": "A", "fail": "B", "unsure": "about the same"},
}
LOG = "verdicts.jsonl"
# What the user has typed on an item and not yet saved as a verdict, kept as they type so a reload loses nothing.
DRAFT = "draft.json"
# Rounds that ended before the queue existed were judged the old way; only later ones are added.
_SINCE = "since.json"
_READ = "read.json"
# The pictures a round's run gets by default, the first of each pair that the run has.
_ROUND_PICTURES = (("render.png", "boxes.png"), ("labels.png",))
# What a review shows for labels.png, and what it is drawn from.
_TINTED = "labels_tinted.jpg"
_TINTED_FROM = ("labels.png", "labels.json", "input.jpg")
_LONGEST_SIDE = 1600
# The dashboard asks every few seconds and a remote round's pictures take a minute to fetch: one sync at a time.
_SYNCING = threading.Lock()
# A round whose item could not be made (its pictures not fetched, the other machine offline) is tried again only after
# this long; each try may wait on ssh and rsync, and the dashboard polls every few seconds.
_RETRY_S = 600
_FAILED: dict[str, float] = {}


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:60] or "item"


def _since(root: Path) -> float:
    path = root / _SINCE
    if not path.is_file():
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"since": time.time()}))
    return json.loads(path.read_text())["since"]


def _copy_picture(source: Path, into: Path, name: str) -> str:
    """A smaller JPEG copy of the picture in `into` (transparent parts on mid grey); returns its file name."""
    into.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image.thumbnail((_LONGEST_SIDE, _LONGEST_SIDE))
        flat = Image.new("RGB", image.size, (128, 128, 128))
        rgba = image.convert("RGBA")
        flat.paste(rgba, mask=rgba.getchannel("A"))
        target = into / f"{name}.jpg"
        flat.save(target, quality=85)
    return target.name


def ask(root: Path, kind: str, title: str, question: str, text: str = "", groups: list[dict] | None = None,
        source: str = "", item_id: str | None = None, change: str = "", meanings: dict | None = None,
        marks: list[str] | None = None, choices: dict | None = None) -> str:
    """Add an item to the queue; returns its id. `groups` is [{"label": ..., "pictures": [{"label": ..., "path": ...}]}],
    paths to pictures anywhere; each is copied in. A group may carry `links` ([{"label", "url"}]), shown under it, and
    `layout: "stack"` to show its pictures one a row; a picture may carry `side`, text shown beside it. `meanings` says what pass, fail and unsure mean for this item (the
    kind's by default). `marks` (1 to 9) puts a button per mark under every picture, with keys 1-9 for the next unmarked
    one, so many pictures are each answered in one stroke: the mark is kept as that picture's note. `choices` gives the
    verdict buttons other words (a blind pair's A, B and about the same); the verdict saved is still pass, fail or
    unsure."""
    if marks is not None and not 1 <= len(marks) <= 9:
        raise ValueError("an item takes 1 to 9 marks")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    item_id = item_id or f"{datetime.now():%Y%m%d-%H%M%S}-{kind}-{_slug(title)}"
    folder = root / item_id
    if folder.exists():
        raise ValueError(f"{folder} already exists")
    shown = []
    for g, group in enumerate(groups or []):
        pictures = []
        for p, picture in enumerate(group.get("pictures", [])):
            source_path = Path(picture["path"])
            if not source_path.is_file():
                pictures.append({"label": picture.get("label", ""), "missing": str(source_path)})
                continue
            name = _copy_picture(source_path, folder / "pics", f"{g:02d}-{p:02d}")
            pictures.append({"label": picture.get("label", source_path.name), "file": name, "from": str(source_path),
                             **({"side": picture["side"]} if picture.get("side") else {})})
        shown.append({"label": group.get("label", ""), "role": group.get("role", ""), "note": group.get("note", ""),
                      "pictures": pictures, "links": group.get("links", []),
                      **({"layout": group["layout"]} if group.get("layout") else {})})
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "item.json").write_text(json.dumps({
        "id": item_id, "kind": kind, "title": title, "change": change, "question": question, "text": text, "groups": shown,
        "source": source, "meanings": {**MEANINGS[kind], **(meanings or {})}, "marks": marks or [], "choices": choices or {},
        "created": time.time()},
        indent=1))
    return item_id


def _round_runs(folder: Path) -> dict[tuple[str, str], dict[str, Path]]:
    """A round's runs by (build, shot), then by arm (the subfolder they sit in). Builds are named as arms_compare.py
    names them: the oldest run stamp `base`, then `draw1`, `draw2`..."""
    found: dict[tuple[str, str], dict[str, Path]] = {}
    runs = [path.parent for path in sorted(folder.glob("*/*/run.json"))]
    stamps = sorted({run.name[:15] for run in runs})
    builds = {stamp: "base" if i == 0 else f"draw{i}" for i, stamp in enumerate(stamps)}
    for run in runs:
        shot = re.sub(r"-photo.*$", "", run.name[16:])
        found.setdefault((builds[run.name[:15]], shot), {})[run.parent.name] = run
    return found


def _changed(compare: str) -> dict[tuple[str, str], list[str]]:
    """compare.txt's per-shot lines, by (build, shot): only the shots whose numbers changed are listed there."""
    found: dict[tuple[str, str], list[str]] = {}
    current = None
    for line in compare.splitlines():
        head = re.fullmatch(r"(base|draw\d+)\s+(\S+)", line.strip()) if not line.startswith(" ") else None
        if head:
            current = (head.group(1), head.group(2))
            found[current] = []
        elif current and line.startswith("  ") and line.strip():
            found[current].append(line.strip())
        else:
            current = None
    # Later sections list things per shot on one line ("  base KitchenScan-008 wall_1_seen_through_1: 0.61 m wide"):
    # each goes with its shot, and counts as a change there.
    for line in compare.splitlines():
        each = re.fullmatch(r"\s+(base|draw\d+) (\S+) (.+)", line)
        if each:
            found.setdefault((each.group(1), each.group(2)), []).append(each.group(3))
    return found


def _fetch_pictures(folder: Path, names: list[str]) -> None:
    """A round run on another machine leaves its runs there (remote.py: too large to bring back); fetch just the
    pictures a review shows, and each run's run.json, into the same places here."""
    note = folder / "remote.json"
    if not note.is_file():
        return
    from aomma.ops import remote

    record = json.loads(note.read_text())
    if not record.get("host") or not record.get("left_there"):
        return
    machine = remote.host(record["host"])
    if _TINTED in names:
        names = [*names, *_TINTED_FROM]
    # Each run's own files only (`<arm>/<run>/<name>`), not the same names deeper in its assets and debug folders.
    wanted = ["--include=/*/", *[f"--include=/*/{name}" for name in ["run.json", "input.jpg", "photo.jpg", *names]],
              "--exclude=*"]
    for path in record["left_there"]:
        Path(path).mkdir(parents=True, exist_ok=True)
        remote.rsync(*wanted, remote.there(machine, f"{path}/"), f"{path}/")


def _picture_in(run: Path, name: str) -> Path | None:
    """The run's picture by that name; the tinted label map is drawn from labels.png and labels.json if not there, or
    drawn again if older than either (a copied run carries its source's picture, which no longer matches its labels)."""
    path = run / name
    sources = [run / f for f in _TINTED_FROM]
    if name == _TINTED and all(f.is_file() for f in sources) and (
            not path.is_file() or path.stat().st_mtime < max(f.stat().st_mtime for f in sources[:2])):
        from aomma.stages.labels import tinted

        tinted(run).save(path, quality=88)
    return path if path.is_file() else None


def _first_paragraph(notes: str) -> str:
    lines = [line[2:] if line.startswith("# ") else line[1:] for line in notes.splitlines() if line.startswith("#")]
    text = "\n".join(lines).strip()
    return text.split("\n\n")[0] if text else ""


def from_round(root: Path, folder: Path, change: str = "", targets: list[str] | None = None, question: str = "",
               pictures: list[str] | None = None, first: list[dict] | None = None) -> str:
    """An item for a finished round. It says what the change is (the plan's `[eye]` table, or the first paragraph of
    its notes), shows its target shots first, then the other shots compare.txt says changed, each with its numbers
    without -> with; shots that did not change are left out. `first` ([{"shot", "build", "look"}], or the plan's
    `[eye] first`) puts those shot builds at the very top, in that order, each with what to look for."""
    state = json.loads((folder / "round.json").read_text())
    plan = state.get("plan", {})
    spec = plan.get("eye", {}) if isinstance(plan.get("eye"), dict) else {}
    wanted = [(name,) for name in (pictures or spec.get("pictures", []))] or _ROUND_PICTURES
    change = change or spec.get("change") or _first_paragraph(plan.get("notes", ""))
    targets = targets if targets is not None else spec.get("targets", [])
    question = question or spec.get("question") or (
        f"On {', '.join(t.replace('-', ' ') for t in targets)}: does the change fix what it is meant to? "
        "On the other changed shots: is anything worse?" if targets else
        "Does the change look right where it changed something, and is anything worse?")
    # The label map is shown coloured by class over the photo, never as raw values.
    wanted = [tuple(_TINTED if name == "labels.png" else name for name in choices) for choices in wanted]
    _fetch_pictures(folder, [name for choices in wanted for name in choices])
    compare = (folder / "compare.txt").read_text() if (folder / "compare.txt").is_file() else ""
    changed = _changed(compare)
    runs = _round_runs(folder)

    def is_target(shot: str) -> bool:
        return any(t.replace(" ", "-") == shot for t in targets)

    first = first if first is not None else spec.get("first", [])
    looks = {(entry["build"], entry["shot"].replace(" ", "-")): entry.get("look", "") for entry in first}
    rank = {key: i for i, key in enumerate(looks)}
    # The shot builds named first, in their order; then targets, shot by shot; then the other shots that changed.
    order = sorted(runs, key=lambda key: (rank.get(key, len(rank)), not is_target(key[1]),
                                          not is_target(key[1]) and key not in changed, key[1], key[0]))
    groups, left_out = [], 0
    for key in order:
        if changed and key not in changed and not is_target(key[1]) and key not in looks:
            left_out += 1
            continue
        arms = runs[key]
        pictures = []
        first = next(iter(arms.values()))
        photo = next((first / name for name in ("input.jpg", "photo.jpg") if (first / name).is_file()), None)
        if photo:
            pictures.append({"label": "photo", "path": str(photo)})
        for arm, run in sorted(arms.items(), key=lambda a: (a[0] != "without", a[0])):
            for choices in wanted:
                found = next((path for path in (_picture_in(run, name) for name in choices) if path), None)
                if found:
                    pictures.append({"label": f"{arm}: {found.stem}", "path": str(found)})
        role = "target" if is_target(key[1]) else "changed: check nothing is worse" if key in changed else ""
        if key in looks:
            role = f"look first ({rank[key] + 1})" + (f", {role}" if role else "")
        note = "\n".join(changed.get(key, [])) or ("no numbers changed" if changed else "")
        if looks.get(key):
            note = f"Look for: {looks[key]}\n{note}"
        groups.append({"label": f"{key[1].replace('-', ' ')} · {key[0]}", "role": role, "note": note, "pictures": pictures})
    if left_out:
        change += f"\n\n{left_out} shot builds with no numbers changed are left out."
    item = ask(root, "round", folder.name, question, compare or state.get("outcome", ""), groups, source=str(folder),
               item_id=f"round-{folder.name}", meanings=spec.get("meanings"))
    path = root / item / "item.json"
    record = json.loads(path.read_text())
    record["change"] = change.strip()
    path.write_text(json.dumps(record, indent=1))
    return item


def sync_rounds(root: Path, lab_dir: Path) -> None:
    """Add an item for every round that finished since the queue began and has none yet; does nothing while another
    call is still at it."""
    if not _SYNCING.acquire(blocking=False):
        return
    try:
        _sync_rounds(root, lab_dir)
    finally:
        _SYNCING.release()


def _sync_rounds(root: Path, lab_dir: Path) -> None:
    since = _since(root)
    for path in lab_dir.glob("*/round.json"):
        if (root / f"round-{path.parent.name}").exists():
            continue
        try:
            state = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        # A round on another machine says done there before its runs are back here: wait for them, or the item
        # is made with no pictures.
        remote_note = path.parent / "remote.json"
        try:
            if remote_note.is_file() and json.loads(remote_note.read_text()).get("phase") != "back":
                continue
        except (OSError, json.JSONDecodeError):
            continue
        # A round with nothing to look at (a trial that only writes a table) says so in its plan: `[eye] review = false`.
        eye_spec = (state.get("plan") or {}).get("eye")
        if isinstance(eye_spec, dict) and eye_spec.get("review") is False:
            continue
        # A round that made no runs (capture checks, references) has nothing to picture: its item came out empty.
        # One whose plan has an `[eye]` table still gets its item.
        if not isinstance(eye_spec, dict) and not _round_runs(path.parent):
            continue
        if (state.get("finished") or 0) > since and str(state.get("outcome", "")).startswith("done"):
            if time.time() - _FAILED.get(str(path.parent), 0) < _RETRY_S:
                continue
            try:
                from_round(root, path.parent)
                _FAILED.pop(str(path.parent), None)
            except (OSError, ValueError, KeyError, RuntimeError, SystemExit) as error:
                _FAILED[str(path.parent)] = time.time()
                print(f"eye: no review item for {path.parent} (tried again in {_RETRY_S // 60} min): {error!r}")


def items(root: Path) -> list[dict]:
    """Every item, waiting ones first (oldest first), then judged ones (newest verdict first)."""
    found = []
    for path in root.glob("*/item.json"):
        try:
            item = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        verdict = path.parent / "verdict.json"
        item["verdict"] = json.loads(verdict.read_text()) if verdict.is_file() else None
        item.setdefault("meanings", MEANINGS.get(item.get("kind"), {}))
        draft = path.parent / DRAFT
        try:
            item["draft"] = json.loads(draft.read_text()) if draft.is_file() and not item["verdict"] else None
        except (OSError, json.JSONDecodeError):
            item["draft"] = None
        found.append(item)
    waiting = sorted((i for i in found if not i["verdict"]), key=lambda i: i["created"])
    judged = sorted((i for i in found if i["verdict"]), key=lambda i: -i["verdict"]["at"])
    return waiting + judged


def save_draft(root: Path, item_id: str, verdict: str, note: str, picture_notes: dict[str, str]) -> None:
    """Keep what the user has typed on a waiting item; `judge` clears it."""
    folder = root / item_id
    if not re.fullmatch(r"[A-Za-z0-9._-]+", item_id) or not (folder / "item.json").is_file():
        raise KeyError(item_id)
    if (folder / "verdict.json").is_file():
        return
    if verdict not in ("", *VERDICTS):
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
    (folder / DRAFT).write_text(json.dumps({"verdict": verdict, "note": note, "pictures": picture_notes}, indent=1))


def judge(root: Path, item_id: str, verdict: str, note: str, picture_notes: dict[str, str] | None = None) -> dict:
    """Save the user's verdict on an item, and append it to the verdicts log. `picture_notes` maps a picture's file
    name to what the user saw in it; each is kept with the shot and picture it is about."""
    folder = root / item_id
    if not re.fullmatch(r"[A-Za-z0-9._-]+", item_id) or not (folder / "item.json").is_file():
        raise KeyError(item_id)
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
    item = json.loads((folder / "item.json").read_text())
    where = {picture["file"]: (group["label"], picture["label"])
             for group in item["groups"] for picture in group["pictures"] if picture.get("file")}
    pictures = [{"file": name, "shot": where[name][0], "picture": where[name][1], "note": text.strip()}
                for name, text in (picture_notes or {}).items() if name in where and text.strip()]
    record = {"id": item_id, "kind": item["kind"], "title": item["title"], "source": item["source"],
              "verdict": verdict, "note": note.strip(), "pictures": pictures, "at": time.time()}
    (folder / "verdict.json").write_text(json.dumps(record, indent=1))
    with (root / LOG).open("a") as log:
        log.write(json.dumps(record) + "\n")
    (folder / DRAFT).unlink(missing_ok=True)
    return record


def unread(root: Path, mark: bool = True) -> list[dict]:
    """Verdicts Claude has not yet read, oldest first; marks them read unless `mark` is False."""
    log = root / LOG
    lines = log.read_text().splitlines() if log.is_file() else []
    read_path = root / _READ
    done = json.loads(read_path.read_text())["lines"] if read_path.is_file() else 0
    new = [json.loads(line) for line in lines[done:] if line.strip()]
    if mark:
        read_path.write_text(json.dumps({"lines": len(lines)}))
    return new
