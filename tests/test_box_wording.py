import importlib
import pkgutil

import aomma.stages
from aomma.backends import vlm
from aomma.backends.vlm import box_wording


def _stage_prompts():
    """Every module-level string in the stages that asks for a bbox_2d."""
    for info in pkgutil.iter_modules(aomma.stages.__path__):
        module = importlib.import_module(f"aomma.stages.{info.name}")
        for name, value in vars(module).items():
            if isinstance(value, str) and '"bbox_2d"' in value:
                yield f"{info.name}.{name}", value


def test_off_by_default_nothing_changes():
    schema = {"properties": {"bbox_2d": {"type": "array", "items": {"type": "number"}}}}
    assert box_wording("normalised to 0-1000", schema) == ("normalised to 0-1000", schema)


def test_on_every_box_prompt_asks_for_whole_thousandths(monkeypatch):
    monkeypatch.setattr(vlm, "FIRM_BOX_WORDING", True)
    prompts = dict(_stage_prompts())
    assert len(prompts) >= 7
    for name, prompt in prompts.items():
        asked, _ = box_wording(prompt, {})
        if "0-1000" in prompt:
            assert "never fractions of 1" in asked and "normalised to 0-1000" not in asked, name


def test_on_box_coordinates_become_integers_wherever_the_schema_nests_them(monkeypatch):
    monkeypatch.setattr(vlm, "FIRM_BOX_WORDING", True)
    schema = {"type": "object", "properties": {"objects": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "bbox_2d": {"type": "array", "items": {"type": "number"}}}}}}}
    _, firm = box_wording("", schema)
    assert firm["properties"]["objects"]["items"]["properties"]["bbox_2d"]["items"] == {"type": "integer"}
    assert schema["properties"]["objects"]["items"]["properties"]["bbox_2d"]["items"] == {"type": "number"}
