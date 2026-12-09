import json

from aomma.loop import tunables
from aomma.loop.tunables import Tunable


def test_the_registry_matches_the_code():
    drifted = tunables.drift(tunables.load(), tunables.discover())
    assert not drifted, "a tunable changed without the registry; run `aomma tunables --write`:\n" + "\n".join(drifted)


def test_discovery_reads_constants_settings_and_switches_with_their_reasons(tmp_path, monkeypatch):
    root = tmp_path / "src" / "aomma" / "stages"
    root.mkdir(parents=True)
    (root / "toy.py").write_text(
        "# How far a thing may be, in metres.\nNEAR_M = 0.3\nFAR_M = 2\nNAME = 'x'\n\nLONE = (1, 2)\n"
        "SIDE = 4  # said at the end of its line\nGROUPED = 5\n"
        "class PoseSettings:\n    # Weight of the toy.\n    weight: float = 0.5\n")
    monkeypatch.setattr(tunables, "PIPELINE", ("stages/*.py",))
    monkeypatch.setattr(tunables, "SETTINGS_CLASSES", {"stages/toy.py": ("PoseSettings",)})
    monkeypatch.setattr("aomma.loop.switches.SWITCHES", {})
    found = {t.name: t for t in tunables.discover(tmp_path)}
    assert set(found) == {"stages.toy.NEAR_M", "stages.toy.FAR_M", "stages.toy.LONE", "stages.toy.SIDE",
                          "stages.toy.GROUPED", "stages.toy.PoseSettings.weight"}
    assert found["stages.toy.SIDE"].reason == "said at the end of its line"
    assert found["stages.toy.GROUPED"].reason == ""  # a trailing comment explains its own line only
    assert found["stages.toy.FAR_M"].reason == "How far a thing may be, in metres."  # one comment over a group
    assert found["stages.toy.LONE"].value == [1, 2] and found["stages.toy.LONE"].reason == ""
    assert found["stages.toy.PoseSettings.weight"].kind == "setting"


def test_drift_names_what_changed_and_ignores_reworded_reasons(tmp_path):
    before = [Tunable("a.X", "constant", 1, "why"), Tunable("a.Y", "constant", 2, "")]
    after = [Tunable("a.X", "constant", 1, "reworded"), Tunable("a.Y", "constant", 3, ""), Tunable("a.Z", "switch", True, "")]
    assert tunables.drift(before, after) == ["added: a.Z = True", "changed: a.Y: 2 -> 3"]
    path = tmp_path / "t.json"
    tunables.write(after, path)
    assert tunables.load(path) == after and json.loads(path.read_text())[0]["name"] == "a.X"
