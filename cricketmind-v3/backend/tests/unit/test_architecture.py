import ast
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "cricketmind_v3"


def imports_in(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                names.append("(relative import)")  # we only use absolute imports
            else:
                names.append(node.module)
    return names


def imports_in_layer(layer: str) -> list[tuple[str, str]]:
    found = []
    for py_file in sorted((PACKAGE / layer).rglob("*.py")):
        for name in imports_in(py_file):
            found.append((py_file.name, name))
    return found


def test_domain_uses_only_the_standard_library():
    bad = []
    for file_name, name in imports_in_layer("domain"):
        top = name.split(".")[0]
        if top in sys.stdlib_module_names:
            continue
        if name.startswith("cricketmind_v3.domain"):
            continue
        bad.append(file_name + " imports " + name)
    assert bad == []


def test_application_never_imports_outer_layers():
    outer = [
        "cricketmind_v3.infrastructure",
        "cricketmind_v3.pipeline",
        "cricketmind_v3.api",
    ]
    bad = []
    for file_name, name in imports_in_layer("application"):
        if name == "(relative import)":
            bad.append(file_name + " uses a relative import")
            continue
        for layer in outer:
            if name.startswith(layer):
                bad.append(file_name + " imports " + name)
    assert bad == []


def test_every_layer_exists():
    for layer in ["domain", "application", "infrastructure", "pipeline", "api"]:
        assert (PACKAGE / layer / "__init__.py").exists(), layer


# Architecture v5's planes (the restructure of 2026-11-28)

APPLICATION = PACKAGE / "application"
PLANES = ("control", "evidence", "assurance", "operations")
# the Writer is a model in the assurance plane, its words checked again (I10); the
# budget wraps the model to hold it to the cap, and decides nothing
MAY_USE_A_MODEL = {"synthesis.py", "budget.py"}


def names_from(py_file: Path, module: str) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module:
            for alias in node.names:
                names.append(alias.name)
    return names


def test_every_plane_exists():
    for plane in PLANES:
        assert (APPLICATION / plane / "__init__.py").exists(), plane
    assert (APPLICATION / "newsroom" / "__init__.py").exists()
    assert (APPLICATION / "fixed_workflow" / "__init__.py").exists()


def test_only_the_control_plane_decides_with_a_model():
    bad = []
    for plane in ("evidence", "assurance", "operations"):
        for py_file in sorted((APPLICATION / plane).rglob("*.py")):
            if py_file.name in MAY_USE_A_MODEL:
                continue
            if "LLM" in names_from(py_file, "cricketmind_v3.application.ports"):
                bad.append(f"{plane}/{py_file.name} uses a language model")
    assert bad == []


def test_the_evidence_plane_never_asks_the_control_plane():
    bad = []
    for py_file in sorted((APPLICATION / "evidence").rglob("*.py")):
        for name in imports_in(py_file):
            if name.startswith("cricketmind_v3.application.control"):
                bad.append(f"{py_file.name} imports {name}")
    assert bad == []
