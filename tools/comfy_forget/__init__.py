"""A ComfyUI route that deletes the files a client made: POST /aomma/forget {"files": [{type, filename, subfolder}]}.

ComfyUI keeps every upload and every file a job writes, and its API cannot delete them, so held-out scans' pictures,
sent to jai for masks and depth by builds on this Mac, stayed on jai's disk. `aomma.backends.comfy.ComfyClient.forget`
calls this when a run's process ends. Only files inside the server's input, output and temp folders are deleted; a
path that leaves them is refused. Installed into ComfyUI's custom_nodes folder as `aomma_forget` (it defines no
nodes, only the route); the server must be restarted to load it.
"""

import os

from aiohttp import web

import folder_paths
from server import PromptServer

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

_FOLDERS = {
    "input": folder_paths.get_input_directory,
    "output": folder_paths.get_output_directory,
    "temp": folder_paths.get_temp_directory,
}


def _inside(path: str, base: str) -> bool:
    return os.path.commonpath([path, base]) == base and path != base


@PromptServer.instance.routes.post("/aomma/forget")
async def forget(request: web.Request) -> web.Response:
    body = await request.json()
    removed, missing, refused = 0, 0, 0
    for entry in body.get("files", []):
        folder = _FOLDERS.get(entry.get("type", "output"))
        name = entry.get("filename", "")
        if folder is None or not name:
            refused += 1
            continue
        base = os.path.realpath(folder())
        path = os.path.realpath(os.path.join(base, entry.get("subfolder", ""), name))
        if not _inside(path, base):
            refused += 1
        elif os.path.isfile(path):
            os.remove(path)
            removed += 1
        else:
            missing += 1
    return web.json_response({"removed": removed, "missing": missing, "refused": refused})
