"""A round's charts, kept beside its report as `charts.json` and drawn by the dashboard's Rounds tab.

A round's report says what its numbers mean; its charts let the reader see them. Each chart is one of a few plain
kinds, its rows already worked out from the round's own outputs by whatever script wrote the file, so the dashboard
only draws and never computes. Every chart names its source files, so a number on screen can be traced to the log
that printed it.

Kinds:
- `bars`: one bar a row (`value`), its colour from the row's `series` (the chart's series in order), `text` printed
  at its end.
- `stacked`: one bar a row, cut into the chart's series (`values`, by series name).
- `dots`: one line a row with a dot for each series (`values`), over a faint bar to `extent` (the most it could be).
- `intervals`: one line a row, a dot at `value` and a line from `low` to `high`, with the chart's `marks` drawn as
  vertical lines (zero, a limit).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

CHARTS_FILE = "charts.json"

Kind = Literal["bars", "stacked", "dots", "intervals"]


@dataclass
class Row:
    label: str
    value: float | None = None
    values: dict[str, float] = field(default_factory=dict)
    low: float | None = None
    high: float | None = None
    extent: float | None = None
    series: str | None = None  # the series whose colour a `bars` or `intervals` row takes
    text: str = ""  # printed beside the row
    strong: bool = False  # drawn heavier: the judged row
    detail: dict[str, str] = field(default_factory=dict)  # shown when the pointer is on the row


@dataclass
class Mark:
    at: float
    label: str = ""


@dataclass
class Chart:
    kind: Kind
    title: str
    rows: list[Row]
    series: list[str] = field(default_factory=list)  # in colour order; the same name takes the same colour throughout
    note: str = ""
    unit: str = ""
    marks: list[Mark] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # the round's files the rows were read from


@dataclass
class Charts:
    made_by: str  # the script that wrote the file
    charts: list[Chart]

    def write(self, folder: Path) -> None:
        (folder / CHARTS_FILE).write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def read(cls, folder: Path) -> "Charts | None":
        path = folder / CHARTS_FILE
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        charts = []
        for chart in data["charts"]:
            rows = [Row(**row) for row in chart.pop("rows")]
            marks = [Mark(**mark) for mark in chart.pop("marks", [])]
            charts.append(Chart(**chart, rows=rows, marks=marks))
        return cls(made_by=data["made_by"], charts=charts)
