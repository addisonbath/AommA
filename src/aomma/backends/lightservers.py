"""SAM's light servers used together: one stage's frames spread over several servers, and the test frame that proves a
server gives the main server's masks, pixel for pixel, before it is used.

SAM masks take about 60% of a dense build's time, and one server holds jai's GPU 95% busy (lab/20261218-sam-throughput),
so more SAM means another machine's GPU: this Mac's light server, set up at jai's ComfyUI commit, package versions,
node and checkpoint, gave jai's masks to the pixel (lab/20261218-sam-mac). A server is used only after it shows that
on the test frame, so which server made a frame changes nothing in it.
"""

from __future__ import annotations

import io
import threading
from queue import Empty, Queue
from typing import Callable

import httpx
import numpy as np
from PIL import Image

from aomma.backends.comfy import ComfyError

# What a server failing looks like, as against a fault in the work: an item whose server fails is done again on
# another; anything else stops the work.
SERVER_ERRORS = (httpx.HTTPError, ComfyError, ConnectionError)


def spread_over(items: list, workers: int, do: Callable) -> tuple[dict, dict, list]:
    """`do(item, worker)` for every item, `workers` at once, each worker taking the next item as it finishes one. An
    item whose worker fails with a server error (`SERVER_ERRORS`) goes back for another, and that worker takes no more;
    any other error stops every worker and is raised. Items are told apart by their `name`. Returns each item's result
    and the worker that made it, by name, and (name, worker, error) for each item a failed worker gave back."""
    todo: Queue = Queue()
    for item in items:
        todo.put(item)
    results: dict = {}
    by: dict = {}
    moved: list = []
    fatal: list[BaseException] = []
    lock = threading.Lock()
    stop = threading.Event()

    def work(k: int) -> None:
        while not stop.is_set():
            try:
                item = todo.get_nowait()
            except Empty:
                return
            try:
                result = do(item, k)
            except SERVER_ERRORS as error:
                with lock:
                    moved.append((item.name, k, f"{type(error).__name__}: {error}"))
                todo.put(item)
                return
            except BaseException as error:  # a fault in the stage, not the server: stop everyone
                with lock:
                    fatal.append(error)
                stop.set()
                return
            with lock:
                results[item.name], by[item.name] = result, k

    threads = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if fatal:
        raise fatal[0]
    if not todo.empty():
        raise RuntimeError(f"every server failed, {todo.qsize()} items left: {'; '.join(e for _, _, e in moved)}")
    return results, by, moved


# The test frame every light server is asked before it is used: shapes on a shaded ground, drawn from a fixed seed so
# every server and every run sees the same pixels, at the segmenting size; one point at each shape's middle.
CANARY_SEED = 0
CANARY_SIZE = (1024, 768)
_PROVED: dict[tuple[str, ...], tuple[str, ...]] = {}


def canary() -> tuple[bytes, list[tuple[int, int]]]:
    """The test frame as PNG bytes, and its points."""
    width, height = CANARY_SIZE
    rng = np.random.default_rng(CANARY_SEED)
    y, x = np.mgrid[0:height, 0:width]
    picture = np.stack([90 + 60 * x / width, 110 + 40 * y / height, 130 - 30 * x / width], -1)
    picture += rng.normal(0, 6, picture.shape)
    points = []
    for k in range(6):
        cx, cy = int(120 + k * 160), int(height * (0.3 if k % 2 else 0.65))
        rx, ry = int(rng.integers(40, 70)), int(rng.integers(40, 90))
        colour = rng.integers(0, 255, 3)
        inside = (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1) if k % 2 else ((abs(x - cx) <= rx) & (abs(y - cy) <= ry))
        picture[inside] = colour + rng.normal(0, 4, (int(inside.sum()), 3))
        points.append((cx, cy))
    buffer = io.BytesIO()
    Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue(), points


def proved_equal(clients: list, say: Callable[[str], None] = print) -> list:
    """The clients whose servers give the first one's masks on the test frame (`canary`), pixel for pixel, on the same
    ComfyUI and torch versions; the first always, its failure raised. A server that fails or differs is left out, and
    `say` says why. Asked once a process for each set of servers."""
    urls = tuple(c.url for c in clients)
    if urls not in _PROVED:
        data, points = canary()

        from aomma.stages.masks import sam_asker

        def ask(client) -> tuple[list, dict]:
            name = client.upload_image(data, "aomma-canary.png")
            return sam_asker(client, name, CANARY_SIZE)(points), client.versions()

        want, versions = ask(clients[0])
        kept = [clients[0].url]
        for client in clients[1:]:
            try:
                got, theirs = ask(client)
            except SERVER_ERRORS as error:
                say(f"{client.url}: not used, it failed the test frame ({type(error).__name__}: {error})")
                continue
            if theirs != versions:
                say(f"{client.url}: not used, its versions {theirs} differ from {clients[0].url}'s {versions}")
                continue
            differ = sum(not np.array_equal(a if a is not None else 0, b if b is not None else 0)
                         for a, b in zip(got, want))
            if differ or len(got) != len(want):
                say(f"{client.url}: not used, {differ} of {len(want)} test masks differ from {clients[0].url}'s")
                continue
            kept.append(client.url)
        _PROVED[urls] = tuple(kept)
    return [c for c in clients if c.url in _PROVED[urls]]
