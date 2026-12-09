"""The ComfyUI forget route (tools/comfy_forget): deletes only inside the server's input, output and temp folders.

ComfyUI, aiohttp and the route's server are not installed here, so their few names the route uses are stubbed.
"""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

ROUTE = Path(__file__).parents[1] / "tools" / "comfy_forget" / "__init__.py"


def _load(tmp_path, monkeypatch):
    folders = {name: tmp_path / "comfy" / name for name in ("input", "output", "temp")}
    for folder in folders.values():
        folder.mkdir(parents=True)
    web = types.SimpleNamespace(Request=object, Response=object, json_response=lambda body: body)
    routes = types.SimpleNamespace(post=lambda path: (lambda handler: handler))
    fakes = {
        "aiohttp": types.SimpleNamespace(web=web),
        "folder_paths": types.SimpleNamespace(get_input_directory=lambda: str(folders["input"]),
                                              get_output_directory=lambda: str(folders["output"]),
                                              get_temp_directory=lambda: str(folders["temp"])),
        "server": types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("aomma_forget", ROUTE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, folders


def _ask(module, files):
    class Request:
        async def json(self):
            return {"files": files}

    return asyncio.run(module.forget(Request()))


def test_deletes_inside_its_folders_and_refuses_paths_that_leave_them(tmp_path, monkeypatch):
    module, folders = _load(tmp_path, monkeypatch)
    (folders["input"] / "aomma_run.jpg").write_bytes(b"x")
    (folders["output"] / "aomma").mkdir()
    (folders["output"] / "aomma" / "points_00001_.ply").write_bytes(b"x")
    decoy = tmp_path / "comfy" / "main.py"
    decoy.write_text("keep")

    result = _ask(module, [
        {"type": "input", "filename": "aomma_run.jpg", "subfolder": ""},
        {"type": "output", "filename": "points_00001_.ply", "subfolder": "aomma"},
        {"type": "temp", "filename": "gone.png", "subfolder": ""},
        {"type": "input", "filename": "../main.py", "subfolder": ""},
        {"type": "output", "filename": "main.py", "subfolder": ".."},
        {"type": "output", "filename": "", "subfolder": "aomma"},
        {"type": "elsewhere", "filename": "main.py"},
    ])
    assert result == {"removed": 2, "missing": 1, "refused": 4}
    assert decoy.read_text() == "keep"
    assert (folders["output"] / "aomma").is_dir()  # a folder is never removed
    assert not (folders["input"] / "aomma_run.jpg").exists()
