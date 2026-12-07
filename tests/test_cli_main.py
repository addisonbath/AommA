"""`cli.main` is one long function: a name imported or assigned anywhere in it is local to all of it, so a branch
that uses the module's `json` (or a command function such as `large`) fails with UnboundLocalError when another branch
imports or assigns the same name. `aomma large` was broken that way."""

from aomma import cli


def test_main_shadows_no_module_level_name():
    module_names = set(vars(cli))
    shadowed = sorted(module_names & set(cli.main.__code__.co_varnames))
    assert not shadowed, f"cli.main makes these module-level names local, breaking every other branch: {shadowed}"
