"""What the agent loop may change: every pipeline constant and switch, with its value and the reason it has it.

A number that changes what the pipeline builds is a tunable. The loop changes only what is registered here, so that
each proposal's ledger entry can say exactly which values it moved. The registry (`config/tunables.json`) is made
from the code (`discover`) and checked against it by a test: a value changed, added or removed in the code without
the registry being written again fails, the way a changed measure does (`measures`). Writing it again
(`aomma tunables --write`) puts the change in the diff, where review sees it.

Covered: module-level numeric constants (numbers and tuples of numbers) in the pipeline's modules, the numeric
fields of `PoseSettings`, and the boolean switches (`switches.SWITCHES`). Not covered: the judges and references
(changing them is a measure change, `measures`), infrastructure (queue, dashboard, mirroring), and numbers written
inline or as function defaults; those are moved to a named constant when the loop first needs to change one.
"""

import ast
import io
import json
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path

from aomma.config import CODE_ROOT

REGISTRY = Path("config") / "tunables.json"
# The pipeline: what builds the scene from the inputs. Paths under src/aomma.
PIPELINE = ("stages/*.py", "pipeline/*.py")
# Classes whose numeric field defaults are settings the pipeline runs with.
SETTINGS_CLASSES = {"stages/pose.py": ("PoseSettings",)}


@dataclass
class Tunable:
    name: str  # "stages.room._ON_SURFACE_M", or "stages.pose.PoseSettings.wall_weight"
    kind: str  # "constant", "setting" or "switch"
    value: float | int | bool | list
    reason: str  # the comment the code gives it; "" where it has none yet


def _literal(node: ast.AST):
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    numeric = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if numeric(value):
        return value
    if isinstance(value, tuple) and value and all(numeric(v) for v in value):
        return list(value)
    return None


def _trailing(source: str) -> dict[int, str]:
    """The comment ending each line that has code before it, by line number."""
    found = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and token.line[:token.start[1]].strip():
            found[token.start[0]] = token.string.lstrip("#").strip()
    return found


def _reasons(lines: list[str], body: list[ast.stmt]) -> dict[int, str]:
    """The comment that explains each statement: the block of `#` lines right above it, else the comment at the end
    of its own line, else the block above the run of assignments it belongs to (one comment often explains a group)."""
    trailing = _trailing("\n".join(lines) + "\n")
    found, last = {}, ""
    previous_end = 0
    for stmt in body:
        above = []
        row = stmt.lineno - 2
        while row >= 0 and lines[row].lstrip().startswith("#"):
            above.insert(0, lines[row].strip().lstrip("#").strip())
            row -= 1
        adjacent = stmt.lineno - 1 == previous_end
        if above:
            last = " ".join(above)
        elif not adjacent:
            last = ""
        found[stmt.lineno] = " ".join(above) or trailing.get(stmt.end_lineno or stmt.lineno) or last
        previous_end = stmt.end_lineno or stmt.lineno
    return found


def _module_name(path: Path, root: Path) -> str:
    return ".".join(path.relative_to(root).with_suffix("").parts)


def discover(code_root: Path = CODE_ROOT) -> list[Tunable]:
    """Every tunable as the code stands, sorted by name."""
    from aomma.loop import switches

    root = code_root / "src" / "aomma"
    found: list[Tunable] = []
    for pattern in PIPELINE:
        for path in sorted(root.glob(pattern)):
            source = path.read_text()
            lines = source.splitlines()
            tree = ast.parse(source)
            reasons = _reasons(lines, tree.body)
            module = _module_name(path, root)
            for stmt in tree.body:
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
                for target in targets:
                    if not (isinstance(target, ast.Name) and target.id.isupper()) or stmt.value is None:
                        continue
                    value = _literal(stmt.value)
                    if value is not None:
                        found.append(Tunable(f"{module}.{target.id}", "constant", value, reasons[stmt.lineno]))
            for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
                if cls.name not in SETTINGS_CLASSES.get(str(path.relative_to(root)), ()):
                    continue
                field_reasons = _reasons(lines, cls.body)
                for stmt in cls.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                        value = _literal(stmt.value)
                        if value is not None:
                            found.append(Tunable(f"{module}.{cls.name}.{stmt.target.id}", "setting", value,
                                                 field_reasons[stmt.lineno]))
    # Switches as the source sets them, not as this process may have turned them (`lab/with.py`).
    for name, switch in sorted(switches.SWITCHES.items()):
        path = code_root / switch.source
        source = path.read_text()
        tree = ast.parse(source)
        reasons = _reasons(source.splitlines(), tree.body)
        [(value, line)] = [(stmt.value.value, stmt.lineno) for stmt in tree.body if isinstance(stmt, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == switch.attr for t in stmt.targets)
                           and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool)]
        found.append(Tunable(name, "switch", value, reasons[line]))
    return sorted(found, key=lambda t: t.name)


def write(tunables: list[Tunable], path: Path = REGISTRY) -> None:
    path.write_text(json.dumps([asdict(t) for t in tunables], indent=1) + "\n")


def load(path: Path = REGISTRY) -> list[Tunable]:
    return [Tunable(**t) for t in json.loads(path.read_text())]


def drift(registered: list[Tunable], current: list[Tunable]) -> list[str]:
    """What differs between the registry and the code: values changed, tunables added or removed. Reasons are not
    compared, so rewording a comment needs no new registry."""
    before = {t.name: t for t in registered}
    after = {t.name: t for t in current}
    lines = [f"added: {n} = {after[n].value}" for n in sorted(after.keys() - before.keys())]
    lines += [f"removed: {n} (was {before[n].value})" for n in sorted(before.keys() - after.keys())]
    lines += [f"changed: {n}: {before[n].value} -> {after[n].value}"
              for n in sorted(before.keys() & after.keys()) if before[n].value != after[n].value]
    return lines
