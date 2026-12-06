#!/usr/bin/env python3
"""Execute all executable MyST notebooks in a topic folder and audit local assets.

Runs each executable .md file via myst_nb + nbclient twice (or captures as-is
stderr and unmasked warnings via warnings.simplefilter("always")) without
modifying any repository files.

Usage:
  uv run --frozen python .agents/skills/reviewing-mlcourse-materials/scripts/run_topic_notebooks.py mlcourse_ai_jupyter_book/book/topic01
"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import nbformat
from myst_nb.core.read import read_myst_markdown_notebook
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def check_local_assets(md_path: Path, book_root: Path) -> list[str]:
    text = md_path.read_text(encoding="utf-8")
    missing: list[str] = []
    candidates: list[str] = []

    for m in re.finditer(r"```\{figure\}\s*([^\n]+)", text):
        candidates.append(m.group(1).strip())
    for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", text):
        candidates.append(m.group(1).strip())
    for m in re.finditer(r"<img[^>]+src\s*=\s*['\"]([^'\"]+)['\"]", text):
        candidates.append(m.group(1).strip())

    for ref in candidates:
        if ref.startswith(("http://", "https://", "data:", "#")):
            continue
        if ref.startswith("/_static/"):
            resolved = (book_root / ref.lstrip("/")).resolve()
        else:
            resolved = (md_path.parent / ref).resolve()
        if not resolved.exists():
            missing.append(f"{ref} -> {resolved}")
    return missing


def execute_nb(nb: nbformat.NotebookNode, cwd: Path, unmask_warnings: bool = False) -> tuple[int, list[str], list[str]]:
    nb_copy = copy.deepcopy(nb)
    if unmask_warnings:
        probe_cell = nbformat.v4.new_code_cell(
            "import warnings\nwarnings.simplefilter('always')\nwarnings.filterwarnings = lambda *a, **kw: None\n"
        )
        nb_copy.cells.insert(0, probe_cell)

    client = NotebookClient(nb_copy, timeout=300, kernel_name="python3", allow_errors=True)
    client.execute(cwd=str(cwd))

    errors: list[str] = []
    stderr_lines: list[str] = []
    offset = 1 if unmask_warnings else 0
    for idx, cell in enumerate(nb_copy.cells[offset:]):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            if otype == "error":
                errors.append(f"cell {idx}: {out.get('ename')}: {out.get('evalue')}")
            elif otype == "stream" and out.get("name") == "stderr":
                txt = out.get("text", "").strip()
                if txt:
                    stderr_lines.append(f"cell {idx}: {txt.splitlines()[0][:180]}")

    code_count = sum(1 for c in nb.cells if c.cell_type == "code")
    return code_count, errors, stderr_lines


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: run_topic_notebooks.py <topic_dir_or_md_file> [...]", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parents[4]
    book_root = repo_root / "mlcourse_ai_jupyter_book"

    md_files: list[Path] = []
    for raw_arg in argv:
        p = Path(raw_arg)
        if p.is_dir():
            md_files.extend(sorted(p.glob("*.md")))
        elif p.is_file() and p.suffix == ".md":
            md_files.append(p)
        else:
            print(f"Path not found: {raw_arg}", file=sys.stderr)
            return 2

    any_error = False
    print(f"| {'File':55s} | Code | Errors | Stderr (as-is) | Warnings (unmasked) | Missing imgs |")
    print(f"| {'-' * 55} | ---: | -----: | -------------: | ------------------: | -----------: |")

    details: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        missing_imgs = check_local_assets(md_path, book_root)
        if missing_imgs:
            any_error = True
            details.append(f"[{md_path.name}] Missing images: {missing_imgs}")

        if "{code-cell}" not in text:
            print(f"| {md_path.name:55s} |    0 |      0 |              0 |                   0 | {len(missing_imgs):12d} |")
            continue

        nb = read_myst_markdown_notebook(text)
        code_n, errs, stderr_asis = execute_nb(nb, md_path.parent, unmask_warnings=False)
        _, _, stderr_unmasked = execute_nb(nb, md_path.parent, unmask_warnings=True)
        if errs:
            any_error = True
            details.append(f"[{md_path.name}] Execution errors:\n  " + "\n  ".join(errs))
        if stderr_asis:
            details.append(f"[{md_path.name}] Stderr (as-is):\n  " + "\n  ".join(stderr_asis))
        if stderr_unmasked:
            details.append(f"[{md_path.name}] Warnings/stderr (unmasked):\n  " + "\n  ".join(stderr_unmasked))

        print(
            f"| {md_path.name:55s} | {code_n:4d} | {len(errs):6d} | {len(stderr_asis):14d} | {len(stderr_unmasked):19d} | {len(missing_imgs):12d} |"
        )

    if details:
        print("\n--- Details ---")
        for d in details:
            print(d)

    return 1 if any_error else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
