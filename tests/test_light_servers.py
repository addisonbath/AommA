"""SAM's frames spread over several light servers: the queue's lanes per GPU, the spreading, and the test frame that
proves a server gives the main one's masks before it is used."""

import io
import json
import threading
import time

import httpx
import numpy as np
import pytest
from PIL import Image

from aomma.backends import lightservers as LS
from aomma.ops import jobqueue
from aomma.ops.jobqueue import JobQueue
from aomma.services import gpu_lane
from aomma.stages import masks as MK


def test_jobs_on_another_gpu_run_alongside_and_one_gpu_takes_one_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(jobqueue, "_POLL_S", 0.005)
    queue = JobQueue(tmp_path / "queue.json")
    running: dict[str, int] = {"": 0, "mac": 0}
    most = {"": 0, "both": 0}
    lock = threading.Lock()

    def job(gpu: str) -> None:
        with queue.turn("light", f"mask on {gpu or 'main'}", gpu=gpu):
            with lock:
                running[gpu] += 1
                most[""] = max(most[""], running[""])
                most["both"] = max(most["both"], running[""] + running["mac"])
            time.sleep(0.05)
            with lock:
                running[gpu] -= 1

    threads = [threading.Thread(target=job, args=(g,)) for g in ("", "", "mac", "")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most[""] == 1  # the main GPU never ran two at once
    assert most["both"] == 2  # this Mac's job ran beside one of them


def test_a_server_is_named_by_its_host_and_the_main_one_shares_the_vlms_lanes():
    main = "http://localhost:8189"
    assert gpu_lane("http://127.0.0.1:8189", main) == ""
    assert gpu_lane("http://localhost:8190", main) == ""
    assert gpu_lane("http://100.120.80.88:8189", main) == "100.120.80.88"
    assert gpu_lane("http://localhost:8189", "http://jai.example:8189") == "localhost"


class Item:
    def __init__(self, name: str):
        self.name = name


def test_every_item_is_done_once_and_a_failed_servers_item_is_done_by_another():
    items = [Item(str(k)) for k in range(20)]
    calls: list[tuple[str, int]] = []
    lock = threading.Lock()

    def do(item, worker):
        with lock:
            calls.append((item.name, worker))
        if worker == 1 and int(item.name) >= 3:
            raise httpx.ConnectError("asleep")
        time.sleep(0.002)
        return int(item.name) * 10

    results, by, moved = LS.spread_over(items, 2, do)
    assert results == {str(k): k * 10 for k in range(20)}
    assert len(moved) == 1 and moved[0][1] == 1  # one item given back, by worker 1, which then stopped
    assert all(by[name] == 0 for name, _, _ in moved)
    assert sum(1 for _, w in calls if w == 1) <= 4  # worker 1 took nothing after it failed


def test_a_fault_in_the_stage_stops_every_worker_and_is_raised():
    def do(item, worker):
        if item.name == "2":
            raise ValueError("a bug, not a server")
        return item.name

    with pytest.raises(ValueError, match="a bug"):
        LS.spread_over([Item(str(k)) for k in range(6)], 2, do)


def test_when_every_server_fails_the_items_left_are_reported():
    def do(item, worker):
        raise httpx.ConnectError("down")

    with pytest.raises(RuntimeError, match="every server failed"):
        LS.spread_over([Item("a"), Item("b")], 2, do)


class FakeServer:
    """Answers the point node with a disc around each point, as a server's masks; `shift` moves them a pixel. With
    `fail_after` it fails every job after that many and sets `failed`; with `wait_for` it answers nothing until that
    is set (10 s at most, so a fault cannot hang the suite)."""

    def __init__(self, url, shift=0, versions=None, fails=False, size=LS.CANARY_SIZE, fail_after=None,
                 failed: threading.Event | None = None, wait_for: threading.Event | None = None):
        self.url, self.shift, self.fails, self.size, self.fail_after = url, shift, fails, size, fail_after
        self.failed, self.wait_for = failed, wait_for
        self.jobs = 0
        self._versions = versions or {"comfyui": "0.44.1", "torch": "2.15.0"}
        self.pictures: list[bytes] = []

    def upload_image(self, data, name):
        if self.fails:
            raise httpx.ConnectError("unreachable")
        return name

    def versions(self):
        return self._versions

    def run(self, workflow, label=""):
        if self.wait_for is not None:
            self.wait_for.wait(10)
        self.jobs += 1
        if self.fail_after is not None and self.jobs > self.fail_after:
            if self.failed is not None:
                self.failed.set()
            raise httpx.ReadTimeout("went to sleep")
        width, height = self.size
        y, x = np.mgrid[0:height, 0:width]
        self.pictures = []
        for px, py in json.loads(workflow["points"]["inputs"]["value"]):
            mask = ((x - px - self.shift) ** 2 + (y - py) ** 2 <= 400).astype(np.uint8) * 255
            buffer = io.BytesIO()
            Image.fromarray(mask).save(buffer, format="PNG")
            self.pictures.append(buffer.getvalue())
        return {"out": {"images": [{"filename": str(n)} for n in range(len(self.pictures))]}}

    def fetch(self, file):
        return self.pictures[int(file["filename"])]


def test_only_servers_giving_the_main_ones_masks_on_its_versions_are_used(monkeypatch):
    monkeypatch.setattr(LS, "_PROVED", {})
    said: list[str] = []
    servers = [FakeServer("main"), FakeServer("same"), FakeServer("shifted", shift=1),
               FakeServer("old", versions={"comfyui": "0.43.0", "torch": "2.15.0"}), FakeServer("asleep", fails=True)]
    kept = LS.proved_equal(servers, said.append)
    assert [s.url for s in kept] == ["main", "same"]
    assert len(said) == 3 and any("6 of 6 test masks differ" in line for line in said)


def test_the_main_servers_failure_is_raised(monkeypatch):
    monkeypatch.setattr(LS, "_PROVED", {})
    with pytest.raises(httpx.ConnectError):
        LS.proved_equal([FakeServer("main", fails=True), FakeServer("other")])


def test_the_test_frame_is_the_same_every_time_with_a_point_inside_each_shape():
    first, points = LS.canary()
    again, _ = LS.canary()
    assert first == again and len(points) == 6
    picture = np.asarray(Image.open(io.BytesIO(first)))
    assert picture.shape == (LS.CANARY_SIZE[1], LS.CANARY_SIZE[0], 3)


def test_frames_built_on_two_servers_equal_those_built_on_one_and_name_their_server(tmp_path, monkeypatch):
    size = (64, 48)
    things = np.zeros((48, 64), bool)
    things[5:25, 5:25] = True
    things[28:46, 35:60] = True
    monkeypatch.setattr(MK, "thing_pixels", lambda points, frame, size, depth: things)

    class Frame:
        def __init__(self, name):
            self.name = name

        def upsampled_depth(self, size):
            return np.ones((size[1], size[0]))

    frames = [Frame(f"{k:03d}") for k in range(8)]

    def run(folder, servers):
        for f in frames:
            (folder / "frames" / f.name).mkdir(parents=True)
            Image.new("RGB", size).save(folder / "frames" / f.name / "input.jpg")
        return MK.build(folder, frames, np.zeros((0, 3)), servers)

    one = run(tmp_path / "one", FakeServer("main", size=size))
    # The main server waits until mac has failed: left to the threads, on a slow machine main can take every frame
    # before mac's thread takes one, and then no frame moves.
    mac_failed = threading.Event()
    two = run(tmp_path / "two", [FakeServer("main", size=size, wait_for=mac_failed),
                                 FakeServer("mac", size=size, fail_after=3, failed=mac_failed)])
    for f in frames:
        a, b = (MK.FrameMasks.read(tmp_path / r / "frames" / f.name) for r in ("one", "two"))
        assert np.array_equal(a.masks, b.masks) and np.array_equal(a.points, b.points)
    assert {k: one[k] for k in ("made", "kept", "masks", "prompts", "frames_made")} == \
        {k: two[k] for k in ("made", "kept", "masks", "prompts", "frames_made")}
    assert set(one["servers"].values()) == {"main"} and set(two["servers"]) == {f.name for f in frames}
    assert set(two["servers"].values()) <= {"main", "mac"} and len(two["moved"]) == 1  # mac's frame finished on main
