from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

# The checkout this package was loaded from. A round runs its commands from a checkout of its own commit
# (rounds.py), in the project's folder, so the settings and workflows that go with the code are found from here.
CODE_ROOT = Path(__file__).resolve().parents[2]


def code_path(path: Path) -> Path:
    """A path to one of the code's own files (settings, workflows), from this checkout.

    Left as written when this checkout is the folder the command runs in, so records keep the short form.
    """
    if path.is_absolute() or CODE_ROOT == Path.cwd().resolve():
        return path
    return CODE_ROOT / path


DEFAULT_CONFIG = Path("config/default.yaml")
# This machine's own settings (server addresses, chiefly), kept out of git and laid over the defaults. Looked for in
# the folder the command runs in first, then beside the code: a round runs from a checkout of its commit, which holds
# no untracked files.
LOCAL_CONFIG = Path("config/local.yaml")


def _merge(base: dict, over: dict) -> dict:
    """`over` laid on `base`: mappings merged key by key, anything else replaced."""
    out = dict(base)
    for key, value in over.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def local_config_path() -> Path | None:
    for path in (Path.cwd() / LOCAL_CONFIG, CODE_ROOT / LOCAL_CONFIG):
        if path.exists():
            return path
    return None


class VLMConfig(BaseModel):
    backend: Literal["ollama", "anthropic", "claude-code"]
    model: str
    url: str | None = None
    effort: str = "low"
    # Other names for exactly this model: tags whose manifests name the same weights, config and template. Asks
    # recorded under one of them may be replayed against `model` (askreplay); nothing else reads it.
    same_weights: list[str] = []


class ComfyServers(BaseModel):
    light: list[str]
    heavy: list[str]

    @property
    def all(self) -> list[str]:
        """Every distinct server, light lane first."""
        return list(dict.fromkeys(self.light + self.heavy))


class Config(BaseModel):
    vlm: str
    vlms: dict[str, VLMConfig]
    comfy: ComfyServers
    min_free_memory_gb: float = 30
    # Whether this machine is where held-out data lives (val is fetched and built only there). Set in a machine's
    # own config/local.yaml, never in the default, so a machine holds held-out data only by saying so.
    holds_held_out: bool = False
    # Whether this machine runs aomma only as rounds sent to it, pinned to their commit (`ops.rounds.ad_hoc_refusal`).
    # Set in the machine's own config/local.yaml (jai's), since its working copy moves only when a round arrives.
    rounds_only: bool = False
    image_to_3d_workflow: Path
    repair_workflow: Path
    # Redraws a top-down crop of a floor as a texture of it (see stages/floor.py).
    floor_texture_workflow: Path = Path("workflows/flux2_klein_texture.json")
    max_billed_tokens: int = 50000
    image_max_side: int = 1024


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """The settings, with the default file and every workflow in it taken from this checkout (`code_path`).

    The default file is overlaid with `config/local.yaml` where one exists (`local_config_path`).
    """
    data = yaml.safe_load(code_path(path).read_text() if path == DEFAULT_CONFIG else path.read_text())
    if path == DEFAULT_CONFIG and (local := local_config_path()):
        data = _merge(data, yaml.safe_load(local.read_text()) or {})
    config = Config.model_validate(data)
    for field in ("image_to_3d_workflow", "repair_workflow", "floor_texture_workflow"):
        setattr(config, field, code_path(getattr(config, field)))
    return config
