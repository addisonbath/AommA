import json

import httpx

from aomma.backends import comfy
from aomma.backends.comfy import ComfyClient


def _client(handler, tmp_path) -> ComfyClient:
    client = ComfyClient("http://comfy.test", tmp_path / "jobs.jsonl")
    client._http = httpx.Client(base_url="http://comfy.test", transport=httpx.MockTransport(handler))
    return client


def test_requests_wait_out_a_dropped_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(comfy, "_RETRY_PAUSE_S", 0)
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.path)
        if len(attempts) < 3:
            raise httpx.ConnectError("network is down")
        return httpx.Response(200, json={"system": {"ram_free": 40e9}})

    assert _client(handler, tmp_path).free_memory_gb() == 40.0
    assert len(attempts) == 3


def test_run_picks_up_a_job_already_under_way_instead_of_resubmitting(tmp_path):
    (tmp_path / "jobs.jsonl").write_text(json.dumps({"id": "abc", "label": "3D model bed"}) + "\n")
    posted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(request.url.path)
            return httpx.Response(200, json={"prompt_id": "new"})
        if request.url.path == "/api/jobs":
            running = request.url.params["status"] == "in_progress"
            return httpx.Response(200, json={"jobs": [{"id": "abc"}] if running else []})
        return httpx.Response(200, json={"abc": {"status": {"status_str": "success"}, "outputs": {"n": 1}}})

    assert _client(handler, tmp_path).run({}, label="3D model bed") == {"n": 1}
    assert posted == []


def test_a_queued_job_is_waited_for_and_a_hung_one_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(comfy, "_POLL_S", 0)
    monkeypatch.setattr(comfy, "_STARTED_CHECK_EVERY", 1)
    seen = {"polls": 0, "cancelled": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "job"})
        if request.method == "POST":
            seen["cancelled"].append((path, json.loads(request.content)))
            return httpx.Response(200, json={})
        if path == "/api/jobs":
            # Queued for the first 50 polls, far longer than the time limit; running after that, for ever.
            started = seen["polls"] > 50
            running = request.url.params["status"] == "in_progress"
            return httpx.Response(200, json={"jobs": [{"id": "job"}] if started == running else []})
        seen["polls"] += 1
        return httpx.Response(200, json={})  # never finishes

    client = _client(handler, tmp_path)
    client.timeout_s = 0.05
    try:
        client.run({"node": {}}, label="3D model shelf")
        raise AssertionError("a hung job should raise")
    except comfy.ComfyError as error:
        assert "was stopped" in str(error)
    # It outlasted its queue wait, and was then taken off the server: out of the queue and interrupted.
    assert seen["polls"] > 50
    assert seen["cancelled"] == [("/queue", {"delete": ["job"]}), ("/interrupt", {"prompt_id": "job"})]


def _server(tmp_path, route=True):
    """A fake server: uploads named back, one job whose outputs name two files, and the forget route."""
    seen = {"forgot": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            return httpx.Response(200, json={"name": "aomma_run.jpg", "subfolder": ""})
        if path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "job"})
        if path == "/api/jobs":
            return httpx.Response(200, json={"jobs": []})
        if path == "/aomma/forget":
            if not route:
                return httpx.Response(404)
            files = json.loads(request.content)["files"]
            seen["forgot"].append(files)
            return httpx.Response(200, json={"removed": len(files), "missing": 0, "refused": 0})
        outputs = {"9": {"images": [{"filename": "mask_00001_.png", "subfolder": "", "type": "temp"}]},
                   "12": {"result": [{"filename": "points.ply", "subfolder": "aomma", "type": "output"}], "text": ["x"]}}
        return httpx.Response(200, json={"job": {"status": {"status_str": "success"}, "outputs": outputs}})

    client = ComfyClient("http://comfy.test", tmp_path / "jobs.jsonl", files_log=tmp_path / "comfy_files.jsonl")
    client._http = httpx.Client(base_url="http://comfy.test", transport=httpx.MockTransport(handler))
    return client, seen


def test_forget_deletes_the_uploads_and_every_output_a_job_listed(tmp_path):
    client, seen = _server(tmp_path)
    client.upload_image(b"jpeg", "aomma_run.jpg")
    client.run({}, label="masks")
    assert client.forget() == 3
    assert seen["forgot"] == [[
        {"type": "input", "filename": "aomma_run.jpg", "subfolder": ""},
        {"type": "temp", "filename": "mask_00001_.png", "subfolder": ""},
        {"type": "output", "filename": "points.ply", "subfolder": "aomma"},
    ]]
    assert client.forget() == 0  # nothing left to delete
    lines = [json.loads(line) for line in (tmp_path / "comfy_files.jsonl").read_text().splitlines()]
    assert [line.get("forgotten") for line in lines] == [None, None, None, 3]


def test_inputs_stay_while_a_job_of_ours_is_still_on_the_server(tmp_path):
    client, seen = _server(tmp_path)
    client.upload_image(b"jpeg", "aomma_run.jpg")
    client._in_flight = 1  # as left by a process interrupted while its job waited
    assert client.forget() == 0 and seen["forgot"] == []


def test_a_server_without_the_route_keeps_the_list_for_a_sweep(tmp_path, capsys):
    client, _ = _server(tmp_path, route=False)
    client.upload_image(b"jpeg", "aomma_run.jpg")
    assert client.forget() == 0
    assert "no /aomma/forget route" in capsys.readouterr().out
    assert client._made  # still listed


def test_the_sweep_sends_each_server_its_files(tmp_path, monkeypatch):
    log = tmp_path / "comfy_files.jsonl"
    log.write_text("\n".join(json.dumps(e) for e in [
        {"server": "http://a", "file": {"type": "input", "filename": "x.jpg", "subfolder": ""}},
        {"server": "http://b", "file": {"type": "output", "filename": "y.png", "subfolder": ""}},
        {"server": "http://a", "forgotten": 1, "at": "then"},
    ]) + "\n")
    sent = {}

    def fake_forget(request, files):
        sent[request.__self__.base_url.host] = files
        return len(files)

    monkeypatch.setattr(comfy, "forget_files", fake_forget)
    assert comfy.forget_logged(log) == {"http://a": 1, "http://b": 1}
    assert sent == {"a": [{"type": "input", "filename": "x.jpg", "subfolder": ""}],
                    "b": [{"type": "output", "filename": "y.png", "subfolder": ""}]}
