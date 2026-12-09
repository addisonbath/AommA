"""The `aomma` commands, grouped by what they work on, each module adding its own arguments and
handlers to the parser (`add_parsers`). Helpers the groups share are kept here.
"""

from pathlib import Path

FOREGROUND_HELP = "stay in this terminal, printing as it goes, instead of carrying on in the background"


def runs_listed(files: list[Path]) -> list[Path]:
    """The run folders named in `files`, one a line, as a round's import log lists them; other lines are skipped."""
    return [Path(line.strip()) for f in files for line in f.read_text().splitlines()
            if line.strip() and Path(line.strip()).is_dir()]
