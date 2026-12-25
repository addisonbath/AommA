"""The shared services every command reaches through one place: the ComfyUI servers, the VLM, and the one
job queue they all wait in.

Every run and every command on this machine shares the same GPU servers, so their jobs go through one queue
(`QUEUE`) and are logged to one file (`JOB_LOG`) that `aomma jobs` and the dashboard read. The VLM is wrapped so each
ask is recorded with the run (`asks.RecordingVLM`).
"""

import json
from pathlib import Path
from urllib.parse import urlparse

from aomma.backends.comfy import ComfyClient
from aomma.backends.vlm import make_vlm
from aomma.config import Config
from aomma.ops.jobqueue import JobQueue
from aomma.provenance import note_made

# Labels of submitted ComfyUI jobs, shared by all runs so `aomma jobs` can show them.
JOB_LOG = Path("runs") / "comfy_jobs.jsonl"
# Where rounds keep their folders; the dashboard and experiment-status read them there.
LAB_ROOT = Path("lab")
# The one queue every job waits in, whichever command and run it comes from.
QUEUE = JobQueue()
# The longest a job may run once started, in seconds. A bulky object's model has taken
# 55 minutes and a bulkier one was still going at 60, so a model gets three hours.
QUICK_JOB_LIMIT_S, MODEL_LIMIT_S = 3600, 3 * 3600
# How long an extra light server that cannot be reached is retried before its frames go to the others: long enough for
# a dropped connection over the tailnet to come back, short of holding up a build that the main server can finish (the
# main server is retried for 15 minutes, `backends.comfy._RETRY_FOR_S`, as nothing else can do its work).
EXTRA_RETRY_S = 30


def comfy_client(url: str, run_dir: Path, heavy: bool = False, gpu: str = "",
                 retry_for_s: float | None = None) -> ComfyClient:
    """A client for one ComfyUI server whose jobs wait their turn in the queue (in the lanes of GPU `gpu`). The files it
    makes on the server are listed in the run's comfy_files.jsonl and deleted there when this process ends
    (`ComfyClient.forget`)."""
    import atexit

    client = ComfyClient(
        url, JOB_LOG, timeout_s=MODEL_LIMIT_S if heavy else QUICK_JOB_LIMIT_S,
        queue=QUEUE, kind="3d" if heavy else "light", run=run_dir.name, files_log=run_dir / "comfy_files.jsonl",
        gpu=gpu, retry_for_s=retry_for_s,
    )
    atexit.register(_forget_quietly, client)
    return client


def _host(url: str) -> str:
    host = urlparse(url).hostname or ""
    return "localhost" if host in ("127.0.0.1", "::1") else host


def gpu_lane(url: str, main: str) -> str:
    """The job queue's name for the GPU that serves `url`: "" when it is the main light server's machine (`main`), whose
    VLM shares its lanes, else the server's host, so another machine's jobs run alongside."""
    return "" if _host(url) == _host(main) else _host(url)


def light_clients(config: Config, run_dir: Path) -> list[ComfyClient]:
    """A client for every light server in config (`comfy.light`), the main one first. The others queue in their own
    machine's lanes and are given up on after `EXTRA_RETRY_S` without an answer."""
    main = config.comfy.light[0]
    return [comfy_client(main, run_dir)] + [
        comfy_client(url, run_dir, gpu=gpu_lane(url, main), retry_for_s=EXTRA_RETRY_S)
        for url in config.comfy.light[1:]]


def any_held_out(runs: list[Path]) -> bool:
    """Whether any of `runs` was made from a held-out ARKitScenes venue (by its name or its run.json's scan)."""
    from aomma.data import arkitscenes

    names = arkitscenes.held_out_names()
    for run in runs:
        manifest = Path(run) / "run.json"
        scan = json.loads(manifest.read_text()).get("scan", "") if manifest.is_file() else ""
        if arkitscenes.is_held_out(str(run), names) or arkitscenes.is_held_out(str(scan), names):
            return True
    return False


def _forget_quietly(client: ComfyClient) -> None:
    # At exit a failure to reach the server must not hide the command's own result; the list stays for comfy-forget.
    try:
        client.forget()
    except Exception as error:  # noqa: BLE001
        print(f"{client.url}: files not deleted ({type(error).__name__}); `aomma comfy-forget` can sweep them",
              flush=True)


def vlm_for(config: Config, name: str | None, run_dir: Path, replay_from: Path | None = None):
    """The configured VLM (or the one named), its questions waiting their turn in the queue; sampled with the run's
    seed when run.json names one (a noise draw, `backends.vlm.noise_sampling`). With `replay_from`, a baseline run, a
    question it asked the same way is answered with its reply (`vlm.replay`)."""
    from aomma.vlm import asks

    manifest = run_dir / "run.json"
    sampling = json.loads(manifest.read_text()).get("vlm_sampling") if manifest.exists() else None
    name = name or config.vlm
    note_made(run_dir, f"{asks.FOLDER}/", "asks.RecordingVLM", what="every VLM ask as sent, its image and its reply",
              vlm=name)
    replay = None
    if replay_from is not None:
        from aomma.vlm.replay import Replies

        replay = Replies(replay_from)
        note_made(run_dir, f"{asks.FOLDER}/", "vlm.replay", what="replies reused from a baseline run where asked the "
                  "same", replay_from=str(replay_from))
    return asks.RecordingVLM(make_vlm(config.vlms[name], QUEUE, run_dir.name, sampling), run_dir / asks.FOLDER, name,
                             replay)
