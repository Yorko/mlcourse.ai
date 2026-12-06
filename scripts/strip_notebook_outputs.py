#!/usr/bin/env python3
"""Strip outputs and execution counts from Jupyter notebooks (.ipynb).

Used both as a pre-commit hook (passing staged notebook paths as arguments)
and via `make strip_outputs` (scanning all jupyter_* directories when run with
no arguments).

Exits with status 1 if any notebook was modified so pre-commit stops and asks
the contributor to re-stage the cleaned files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT_DIRS = (
    "jupyter_english",
    "jupyter_russian",
    "jupyter_french",
    "jupyter_chinese",
    "jupyter_arabic",
)


def strip_notebook(path: Path) -> bool:
    """Strip cell outputs and execution_count in-place. Returns True if modified."""
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        return False

    changed = False
    for cell in nb["cells"]:
        if isinstance(cell, dict) and cell.get("cell_type") == "code":
            if cell.get("outputs"):
                cell["outputs"] = []
                changed = True
            if cell.get("execution_count") is not None:
                cell["execution_count"] = None
                changed = True

    if changed:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def collect_paths(args: list[str]) -> list[Path]:
    if args:
        return [Path(a) for a in args if a.endswith(".ipynb") and Path(a).is_file()]
    repo_root = Path(__file__).resolve().parent.parent
    paths: list[Path] = []
    for d in DEFAULT_DIRS:
        base = repo_root / d
        if base.is_dir():
            for p in sorted(base.rglob("*.ipynb")):
                if ".ipynb_checkpoints" not in p.parts:
                    paths.append(p)
    return paths


def main(argv: list[str]) -> int:
    modified: list[Path] = []
    for path in collect_paths(argv):
        if strip_notebook(path):
            modified.append(path)
            print(f"Stripped outputs from {path}")
    return 1 if modified else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
