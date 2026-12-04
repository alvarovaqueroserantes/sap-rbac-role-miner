from __future__ import annotations

import ast
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BANNED_IMPORTS = {
    "torch",
    "torch_geometric",
    "gensim",
    "pm4py",
    "sklearn",
    "numba",
    "z3",
    "z3-solver",
}
SCAN_TARGETS = [
    ROOT / "main.py",
    ROOT / "main_phase1.py",
    ROOT / "main_phase2.py",
    ROOT / "main_phase3.py",
    ROOT / "src",
    ROOT / "utils",
]


def _python_files() -> list[Path]:
    files: list[Path] = []
    for target in SCAN_TARGETS:
        if target.is_file() and target.suffix == ".py":
            files.append(target)
        elif target.is_dir():
            files.extend(sorted(path for path in target.rglob("*.py") if "__pycache__" not in path.parts))
    return sorted(set(files))


def _banned_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = str(alias.name).split(".", 1)[0]
                if root in BANNED_IMPORTS:
                    found.add(root)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = str(node.module).split(".", 1)[0]
            if root in BANNED_IMPORTS:
                found.add(root)
    return found


def _requirements_violations() -> list[str]:
    requirements = ROOT / "requirements.txt"
    if not requirements.exists():
        return []
    violations: list[str] = []
    for line in requirements.read_text(encoding="utf-8").splitlines():
        requirement = line.strip().lower()
        if not requirement or requirement.startswith("#"):
            continue
        package = requirement.split(">=", 1)[0].split("==", 1)[0].split("<", 1)[0].strip()
        if package in BANNED_IMPORTS:
            violations.append(package)
    return sorted(set(violations))


def main() -> int:
    violations: dict[str, list[str]] = {}
    for path in _python_files():
        banned = sorted(_banned_imports(path))
        if banned:
            violations[str(path.relative_to(ROOT))] = banned
    banned_requirements = _requirements_violations()
    if banned_requirements:
        violations["requirements.txt"] = banned_requirements

    if violations:
        print("runtime_readiness=failed")
        for target, modules in sorted(violations.items()):
            print(f"{target}: {', '.join(modules)}")
        return 1

    print(f"runtime_readiness=ok scanned_files={len(_python_files())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
