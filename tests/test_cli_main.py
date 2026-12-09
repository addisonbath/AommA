"""Every `aomma` command reaches a handler: each group under `aomma.commands` sets one beside the command's
arguments, and a command added without one would parse and then do nothing."""

from aomma import cli


def test_every_command_has_a_handler():
    parser = cli.build_parser()
    [sub] = [a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction"]
    assert len(sub.choices) > 60
    missing = sorted(name for name, p in sub.choices.items() if not callable(p.get_default("run")))
    assert not missing, f"commands without a handler: {missing}"


def test_a_command_runs_its_handler(monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", ["aomma", "tunables"])
    cli.main()
    assert "tunables" in capsys.readouterr().out
