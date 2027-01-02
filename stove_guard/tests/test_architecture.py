"""Small dependency checks for the boundaries used by all entry points."""
import ast
from pathlib import Path
import re

from stove_guard import interfaces
from stove_guard.detector import StoveDetector
from stove_guard.notifier import Notifier
from stove_guard.sources import FrameSource
from stove_guard.storage import Storage

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "stove_guard"


def imports(path):
    tree = ast.parse(path.read_text(encoding="utf8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module in (None, "stove_guard"):
                yield from (item.name for item in node.names)
            else:
                yield node.module.removeprefix("stove_guard.")


def test_dependency_direction():
    independent = {"state_machine", "filters", "health", "event_reporting", "alerts", "timestamps"}
    adapters = {"storage", "persistence", "sqlite3", "notifier"}
    for path in PACKAGE.rglob("*.py"):
        modules = {name.split(".")[0] for name in imports(path)}
        if path.parent == PACKAGE and path.stem != "cli":
            assert modules.isdisjoint({"web", "PySide6"}), path
        if path.parent == PACKAGE and path.stem in independent:
            assert modules.isdisjoint(adapters | {"service", "camera_worker", "evaluator", "cli"}), path
        if path.stem in {"camera_worker", "model_runtime", "service", "temporal", "evaluator"}:
            assert modules.isdisjoint(adapters), path
        if path.parent.name == "persistence":
            assert modules.isdisjoint({"web", "service", "camera_worker", "cli", "PySide6"}), path


def test_only_persistence_contains_database_statements():
    sql = re.compile(r"^\s*(SELECT\s+.*?\s+FROM|INSERT\s+(?:OR REPLACE\s+)?INTO|DELETE FROM|UPDATE \w+ SET)\b", re.I | re.S)
    for path in PACKAGE.rglob("*.py"):
        if path.parent.name == "persistence":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not sql.match(node.value), (path, node.lineno)


def test_backend_methods_match_ports():
    for port, backend in [(interfaces.Store, Storage), (interfaces.EpisodeStore, Storage),
                          (interfaces.Notifier, Notifier), (interfaces.Detector, StoveDetector),
                          (interfaces.FrameSource, FrameSource)]:
        for name, method in vars(port).items():
            if not name.startswith("_") and callable(method):
                assert callable(getattr(backend, name, None)), (backend, name)
