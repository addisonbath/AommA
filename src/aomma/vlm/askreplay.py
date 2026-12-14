"""Ask a run's recorded VLM questions again and count how often the answer changes, per kind of ask.

The end-to-end score's run-to-run noise with qwen4 is rare whole-answer flips at temperature 0, not a spread: one
input in about 35 moved 6-12 cm between two builds, the rest repeated to 0.3 cm. The floors and val's size need the
flip rate, and a build pair sees too few flips to give it. Each recorded ask (`asks`) is asked again N times, in a
seeded shuffled order so the ask before it differs from the build's, as it does between builds. With `alongside`, a
different recorded ask is sent at the same moment, so two requests are in flight, as when a round on this Mac and one
on jai both ask jai's Ollama (each machine's job queue lets one ask through at a time, so two rounds on one machine
never overlap).

A reply's decision is what later stages read from it: every field of the reply's schema except the prose ones
(`PROSE`), with box corners the same within `BOX_TOLERANCE` and other numbers within `NUMBER_TOLERANCE`. A reply that
cannot be parsed is a decision of its own (it makes the stage ask again). Exact-text changes are counted beside it,
which bounds what the decision leaves out. A replay asks each question as recorded, so it misses cascades: a changed
survey reply changes later prompts in a build, which no replay of the later asks sees. The build pairs show those.

Outputs in the `into` folder: replies.jsonl (one `Replay` a line; a replay run again skips what is there) and
summary.json and summary.txt (per kind, the asks whose decision changed with their answers, and per run the chance
that at least one of its asks changes).

With `vlm`, every ask is put to that configured model instead of the one that answered it, the same prompt, image and
options: a second model judged on the first one's questions. "Same decision" then reads as "agrees with the recorded
model", and the repeats' agreement with each other is the second model's own steadiness. Later prompts quote the
recorded model's earlier answers, so this measures each question alone, not a build made with the second model.
"""

import json
import random
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from aomma.vlm.asks import RecordedAsk, read_asks

# Fields the prompts ask for as free wording ("at most 12 words covering colour, material and shape", "what you see",
# the meaning stage's "one to four words"); no later stage branches on them, so a reworded description is not a
# different decision. The meaning stage's decision is its kind and count.
PROSE = frozenset({"description", "what", "name"})
# Box corners are in thousandths of the image. 10 is 1% of a side: about 2 pixels of a mask at the working size, under
# what a box's own mask moves it. The largest corner difference among replies whose decision is otherwise the same is
# reported, so the tolerance is checked against the replies, not assumed.
BOX_TOLERANCE = 10.0
BOX_KEY = "bbox_2d"
# Other numbers (sizes in metres, mostly) count as the same within 5% of the larger, so a nudged estimate in an
# otherwise identical reply is not called a flip; exact-text changes are reported beside.
NUMBER_TOLERANCE = 0.05


@dataclass
class Replay:
    run: str
    index: int
    kind: str
    label: str
    repeat: int  # -1: the warm-up ask
    alongside: str  # "run#index" of the ask sent at the same moment, or ""
    reply: str
    seconds: float
    same_text: bool
    same_decision: bool
    box_diff: float  # the largest box-corner difference against the recorded reply, where the shapes match


def parse_reply(text: str):
    """The first JSON value in a reply, as the stages read it; None when there is none."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char in "{[":
            try:
                return decoder.raw_decode(text, start)[0]
            except ValueError:
                continue
    return None


def _close(a: float, b: float, tolerance: float, relative: bool) -> bool:
    gap = abs(a - b)
    return gap <= tolerance * max(abs(a), abs(b)) if relative else gap <= tolerance


def same_decision(a, b, key: str = "") -> bool:
    """Whether two parsed replies decide the same: prose fields left out, boxes and numbers within tolerance, lists
    the same length and the same item by item, every other value equal."""
    if isinstance(a, dict) and isinstance(b, dict):
        keys = (set(a) | set(b)) - PROSE
        return all(k in a and k in b and same_decision(a[k], b[k], k) for k in keys)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_decision(x, y, key) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if key == BOX_KEY:
            return _close(a, b, BOX_TOLERANCE, relative=False)
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return _close(a, b, NUMBER_TOLERANCE, relative=True)
    return a == b


def box_difference(a, b, key: str = "") -> float:
    """The largest box-corner difference between two replies of the same shape; 0 where shapes differ or none."""
    if isinstance(a, dict) and isinstance(b, dict):
        return max((box_difference(a[k], b[k], k) for k in set(a) & set(b)), default=0.0)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        if key == BOX_KEY and all(isinstance(v, (int, float)) for v in a + b):
            return max((abs(x - y) for x, y in zip(a, b)), default=0.0)
        return max((box_difference(x, y, key) for x, y in zip(a, b)), default=0.0)
    return 0.0


def judge(recorded: str, reply: str) -> tuple[bool, bool, float]:
    """Same text, same decision, and the largest box-corner difference, of a reply against the recorded one."""
    a, b = parse_reply(recorded), parse_reply(reply)
    if a is None or b is None:
        return recorded == reply, (a is None) == (b is None), 0.0
    return recorded == reply, same_decision(a, b), box_difference(a, b)


def _key(run: str, index: int) -> str:
    return f"{run}#{index}"


def plan(asks: dict[str, list[RecordedAsk]], repeats: int, seed: int, alongside: bool) -> list[tuple]:
    """The order of asking: every (run, ask, repeat) shuffled with `seed`; with `alongside`, each paired with a
    different ask drawn with the same generator."""
    rng = random.Random(seed)
    every = [(run, ask) for run, found in asks.items() for ask in found]
    order = [(run, ask, r) for r in range(repeats) for run, ask in every]
    rng.shuffle(order)
    if not alongside:
        return [(run, ask, r, None) for run, ask, r in order]
    if len(every) < 2:
        raise SystemExit("asking alongside needs at least two recorded asks")
    paired = []
    for run, ask, r in order:
        while True:
            partner = rng.choice(every)
            if _key(partner[0], partner[1].index) != _key(run, ask.index):
                break
        paired.append((run, ask, r, partner))
    return paired


def _sender(config, ask: RecordedAsk, vlm: str = ""):
    from aomma.backends.vlm import OllamaVLM

    if ask.backend != "ollama":
        raise SystemExit(f"ask {ask.index} was asked of {ask.backend}; only local models are replayed")
    if vlm:
        entry = config.vlms[vlm]
        if entry.backend != "ollama":
            raise SystemExit(f"config's {vlm} is a {entry.backend} model; only local models are asked")
        return OllamaVLM(entry.url, entry.model, None, "", ask.options)
    entry = config.vlms[ask.vlm]
    if ask.model != entry.model and ask.model not in entry.same_weights:
        raise SystemExit(f"config's {ask.vlm} is {entry.model}, but the ask was put to {ask.model}")
    # Sent to the configured tag, not the recorded one: a renamed model's old tag may since name other weights.
    # The recorded options in full (temperature 0, or a noise draw's), and no queue: the caller takes the turn.
    return OllamaVLM(entry.url, entry.model, None, "", ask.options)


def _send(config, run_dir: Path, ask: RecordedAsk, vlm: str = "") -> tuple[str, float]:
    image = (run_dir / "asks" / ask.image).read_bytes()
    text, usage = _sender(config, ask, vlm)._ask(image, ask.prompt)
    return text, usage.seconds


def replay(runs: list[Path], repeats: int, seed: int, into: Path, config, alongside: bool = False,
           queue=None, vlm: str = "") -> dict:
    """Ask every recorded ask of `runs` again `repeats` times into `into`; the summary. With `vlm`, of that
    configured model instead of the recorded one."""
    if vlm and vlm not in config.vlms:
        raise SystemExit(f"no {vlm} under vlms in the config")
    if vlm and alongside:
        raise SystemExit("asking alongside measures the recorded model's own answers; not with another model")
    into.mkdir(parents=True, exist_ok=True)
    asks = {Path(r).name: read_asks(r) for r in runs}
    folders = {Path(r).name: Path(r) for r in runs}
    missing = [name for name, found in asks.items() if not found]
    if missing:
        raise SystemExit(f"no recorded asks in {len(missing)} runs, e.g. {missing[0]}")
    out = into / "replies.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["run"], r["index"], r["repeat"]))
    (into / "replay.json").write_text(json.dumps({
        "runs": [str(r) for r in runs], "repeats": repeats, "seed": seed, "alongside": alongside,
        "box_tolerance": BOX_TOLERANCE, "number_tolerance": NUMBER_TOLERANCE, "prose": sorted(PROSE),
        "vlm": vlm, "model": config.vlms[vlm].model if vlm else "",
        "started": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}, indent=1))

    def turn(label: str):
        from contextlib import nullcontext

        return queue.turn("vlm", label, "ask-replay") if queue else nullcontext()

    def write(entry: Replay) -> None:
        with out.open("a") as log:
            log.write(json.dumps(asdict(entry)) + "\n")

    first_run, first = next((run, found[0]) for run, found in asks.items())
    if (first_run, first.index, -1) not in done:
        # The first ask after a model loads is slow and may differ; it is kept apart from the counts.
        with turn("ask-replay warm-up"):
            text, seconds = _send(config, folders[first_run], first, vlm)
        same_text, same, box = judge(first.reply, text)
        write(Replay(first_run, first.index, first.kind, first.label, -1, "", text, seconds, same_text, same, box))

    order = plan(asks, repeats, seed, alongside)
    for n, (run, ask, r, partner) in enumerate(order, 1):
        if (run, ask.index, r) in done:
            continue
        with turn(f"ask-replay {ask.kind}"):
            if partner is None:
                text, seconds = _send(config, folders[run], ask, vlm)
            else:
                text, seconds = _together(config, folders, (run, ask), partner)
        same_text, same, box = judge(ask.reply, text)
        write(Replay(run, ask.index, ask.kind, ask.label, r, _key(partner[0], partner[1].index) if partner else "",
                     text, seconds, same_text, same, box))
        if n % 50 == 0:
            print(f"{n} of {len(order)} asked", flush=True)
    found = summarise(asks, [json.loads(line) for line in out.read_text().splitlines() if line.strip()])
    (into / "summary.json").write_text(json.dumps(found, indent=1) + "\n")
    (into / "summary.txt").write_text(describe(found) + "\n")
    return found


def _together(config, folders: dict[str, Path], primary: tuple, partner: tuple) -> tuple[str, float]:
    """Send two asks at the same moment; the first one's reply."""
    gate = threading.Barrier(2)
    replies: dict[int, tuple[str, float]] = {}
    errors: list[BaseException] = []

    def go(slot: int, run: str, ask: RecordedAsk) -> None:
        try:
            gate.wait()
            replies[slot] = _send(config, folders[run], ask)
        except BaseException as error:  # surfaced below, from the main thread
            errors.append(error)

    threads = [threading.Thread(target=go, args=(i, *pair)) for i, pair in enumerate((primary, partner))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return replies[0]


def summarise(asks: dict[str, list[RecordedAsk]], rows: list[dict]) -> dict:
    """Per kind: asks, replies, the share of asks whose decision changed in any repeat and of replies that changed;
    the changed asks with their answers; per run, the chance that at least one of its asks changes."""
    counted = [r for r in rows if r["repeat"] >= 0]
    by_ask: dict[tuple, list[dict]] = {}
    for r in counted:
        by_ask.setdefault((r["run"], r["index"]), []).append(r)
    recorded = {(run, a.index): a for run, found in asks.items() for a in found}
    kinds: dict[str, dict] = {}
    for (run, index), replies in sorted(by_ask.items()):
        ask = recorded[(run, index)]
        k = kinds.setdefault(ask.kind, {"asks": 0, "replies": 0, "asks_changed": 0, "replies_changed": 0,
                                        "replies_text_changed": 0, "largest_box_diff_kept": 0.0, "changed": []})
        changed = [r for r in replies if not r["same_decision"]]
        k["asks"] += 1
        k["replies"] += len(replies)
        k["replies_changed"] += len(changed)
        k["replies_text_changed"] += sum(not r["same_text"] for r in replies)
        k["largest_box_diff_kept"] = max([k["largest_box_diff_kept"]] +
                                         [r["box_diff"] for r in replies if r["same_decision"]])
        if changed:
            k["asks_changed"] += 1
            answers: dict[str, int] = {"recorded: " + _short(ask.reply): 1}
            for r in replies:
                label = ("same: " if r["same_decision"] else "changed: ") + _short(r["reply"])
                answers[label] = answers.get(label, 0) + 1
            k["changed"].append({"run": run, "index": index, "label": ask.label, "changed": len(changed),
                                 "of": len(replies), "alongside": [r["alongside"] for r in changed if r["alongside"]],
                                 "answers": answers})
    runs = {}
    for run, found in asks.items():
        stay = 1.0
        for a in found:
            replies = by_ask.get((run, a.index), [])
            if replies:
                stay *= 1 - sum(not r["same_decision"] for r in replies) / len(replies)
        runs[run] = {"asks": len(found), "chance_any_changes": 1 - stay,
                     "changed_seen": any(not r["same_decision"] for a in found for r in by_ask.get((run, a.index), []))}
    every = counted
    return {
        "asks": len(by_ask), "replies": len(every),
        "asks_changed": sum(k["asks_changed"] for k in kinds.values()),
        "replies_changed": sum(not r["same_decision"] for r in every),
        "replies_text_changed": sum(not r["same_text"] for r in every),
        "mean_chance_a_run_changes": sum(r["chance_any_changes"] for r in runs.values()) / max(len(runs), 1),
        "runs_with_a_change_seen": sum(r["changed_seen"] for r in runs.values()),
        "runs": len(runs), "kinds": kinds, "per_run": runs,
    }


def _short(reply: str, length: int = 160) -> str:
    parsed = parse_reply(reply)
    if parsed is None:
        return "unparseable: " + " ".join(reply.split())[:length]
    return json.dumps(_without_prose(parsed))[:length]


def _without_prose(value):
    if isinstance(value, dict):
        return {k: _without_prose(v) for k, v in value.items() if k not in PROSE}
    if isinstance(value, list):
        return [_without_prose(v) for v in value]
    return value


def _share(n: int, of: int) -> str:
    return f"{n}/{of} ({100 * n / of:.1f}%)" if of else "0/0"


def describe(found: dict) -> str:
    lines = [
        f"{found['asks']} asks, {found['replies']} replies: decision changed in "
        f"{_share(found['asks_changed'], found['asks'])} of asks, {_share(found['replies_changed'], found['replies'])}"
        f" of replies; text changed in {_share(found['replies_text_changed'], found['replies'])} of replies",
        f"chance a run has at least one changed ask, mean over {found['runs']} runs: "
        f"{100 * found['mean_chance_a_run_changes']:.1f}%; runs with a change seen: {found['runs_with_a_change_seen']}",
        "", f"{'kind':28} {'asks changed':>16} {'replies changed':>18} {'text changed':>18} {'box diff kept':>13}",
    ]
    order = sorted(found["kinds"].items(), key=lambda kv: (-kv[1]["asks_changed"], kv[0]))
    for kind, k in order:
        lines.append(f"{kind:28} {_share(k['asks_changed'], k['asks']):>16} "
                     f"{_share(k['replies_changed'], k['replies']):>18} "
                     f"{_share(k['replies_text_changed'], k['replies']):>18} {k['largest_box_diff_kept']:>13.1f}")
    for kind, k in order:
        for c in k["changed"]:
            lines += ["", f"{kind}: {c['run']} ask {c['index']} ({c['label']}), changed {c['changed']} of {c['of']}"]
            lines += [f"  {n} x {answer}" for answer, n in c["answers"].items()]
    return "\n".join(lines)
