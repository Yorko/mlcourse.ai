#!/usr/bin/env python3
"""Execute all executable MyST notebooks in a topic folder and audit assets/HTML.

Checks performed (read-only — never edits repo files):
1. Executes every executable .md file via myst_nb + nbclient twice:
   - As-is (checking execution errors and stderr)
   - With unmasked warnings (`warnings.simplefilter("always")` and neutralising
     `warnings.filterwarnings`) to surface hidden FutureWarning / DeprecationWarning.
2. Verifies all local image references exist on disk.
3. Compares CSVs referenced via raw GitHub DATA_URL/DATA_PATH against local `data/`.
4. Audits existing built HTML (if present) for empty links, literal `**`/backticks,
   double-slash iframe paths, and stderr/tracebacks.

Usage:
  uv run --frozen python .agents/skills/reviewing-mlcourse-materials/scripts/run_topic_notebooks.py mlcourse_ai_jupyter_book/book/topic02
"""

from __future__ import annotations

import copy
import re
import sys
import urllib.request
from pathlib import Path

import nbformat
from myst_nb.core.read import read_myst_markdown_notebook
from nbclient import NotebookClient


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


def check_remote_csvs(md_files: list[Path], repo_root: Path) -> list[str]:
    csvs: set[str] = set()
    for p in md_files:
        txt = p.read_text(encoding="utf-8")
        for m in re.finditer(r"(?:DATA_URL|DATA_PATH)\s*\+\s*['\"]([^'\"]+\.(?:csv|txt|tsv))['\"]", txt):
            csvs.add(m.group(1))
    notes: list[str] = []
    for fname in sorted(csvs):
        local_p = repo_root / "data" / fname
        if not local_p.exists():
            notes.append(f"{fname}: missing in local data/")
            continue
        try:
            remote = urllib.request.urlopen(
                f"https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/{fname}", timeout=15
            ).read()
            local = local_p.read_bytes()
            if local == remote:
                notes.append(f"{fname}: remote matches local data/ ({len(local):,} bytes)")
            else:
                notes.append(f"MISMATCH {fname}: local={len(local):,} vs remote={len(remote):,}")
        except Exception as e:
            notes.append(f"{fname}: could not verify remote ({e})")
    return notes


def check_built_html(md_files: list[Path], book_root: Path) -> list[str]:
    findings: list[str] = []
    for p in md_files:
        try:
            rel = p.resolve().relative_to(book_root.resolve())
        except ValueError:
            continue
        html_p = book_root / "_build" / "html" / rel.with_suffix(".html")
        if not html_p.exists():
            continue
        txt = html_p.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>\s*</a>', txt):
            tag = m.group(0)
            if not any(k in tag for k in ("headerlink", 'class="navbar-brand', "aria-label")):
                findings.append(f"{html_p.name}: empty <a> link -> {m.group(1)}")
        for m in re.finditer(r"<p>[^<]*\*\*[^<]*</p>", txt):
            findings.append(f"{html_p.name}: literal ** in <p> -> {m.group(0)[:110]}")
        for m in re.finditer(r"<p>[^<]*`[^<]*</p>", txt):
            findings.append(f"{html_p.name}: literal backtick in <p> -> {m.group(0)[:110]}")
        for m in re.finditer(r'<iframe[^>]+src="([^"]*//[^"]*)"', txt):
            src = m.group(1)
            if not re.match(r"^https?://[^/]+(?:/[^/]+)*/?$", src):
                findings.append(f"{html_p.name}: double-slash iframe src -> {src}")
        if "output traceback" in txt:
            findings.append(f"{html_p.name}: contains execution traceback in built HTML")
    return findings


def format_stderr(raw: str) -> str:
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    return " | ".join(lines[:4])[:320]


def execute_nb(
    nb: nbformat.NotebookNode, cwd: Path, unmask_warnings: bool = False
) -> tuple[int, list[str], list[str]]:
    nb_copy = copy.deepcopy(nb)
    if unmask_warnings:
        probe_cell = nbformat.v4.new_code_cell(
            "import warnings\n"
            "warnings.simplefilter('always')\n"
            "warnings.filterwarnings = lambda *a, **kw: None\n"
        )
        nb_copy.cells.insert(0, probe_cell)

    client = NotebookClient(nb_copy, timeout=300, kernel_name="python3", allow_errors=True)
    client.execute(cwd=str(cwd))

    errors: list[str] = []
    stderr_items: list[str] = []
    offset = 1 if unmask_warnings else 0
    code_idx = 0
    for cell in nb_copy.cells[offset:]:
        if cell.cell_type != "code":
            continue
        code_idx += 1
        first_code = next(
            (ln.strip() for ln in cell.source.splitlines() if ln.strip() and not ln.strip().startswith("#")),
            cell.source.strip()[:60],
        )[:70]
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            if otype == "error":
                errors.append(f"code#{code_idx} (`{first_code}`): {out.get('ename')}: {out.get('evalue')}")
            elif otype == "stream" and out.get("name") == "stderr":
                txt = out.get("text", "").strip()
                if txt:
                    stderr_items.append(f"code#{code_idx} (`{first_code}`): {format_stderr(txt)}")

    return code_idx, errors, stderr_items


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
    print(f"| {'File':62s} | Code | Errors | Stderr (as-is) | Warnings (unmasked) | Missing imgs |")
    print(f"| {'-' * 62} | ---: | -----: | -------------: | ------------------: | -----------: |")

    details: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        missing_imgs = check_local_assets(md_path, book_root)
        if missing_imgs:
            any_error = True
            details.append(f"[{md_path.name}] Missing images: {missing_imgs}")

        if "{code-cell}" not in text:
            print(f"| {md_path.name:62s} |    0 |      0 |              0 |                   0 | {len(missing_imgs):12d} |")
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
            f"| {md_path.name:62s} | {code_n:4d} | {len(errs):6d} | {len(stderr_asis):14d} | {len(stderr_unmasked):19d} | {len(missing_imgs):12d} |"
        )

    csv_notes = check_remote_csvs(md_files, repo_root)
    if csv_notes:
        print("\n--- Remote vs Local CSVs ---")
        for n in csv_notes:
            print(" ", n)

    html_findings = check_built_html(md_files, book_root)
    if html_findings:
        print("\n--- Built HTML Rendering Issues ---")
        for f in html_findings:
            print(" ", f)

    if details:
        print("\n--- Execution / Asset Details ---")
        for d in details:
            print(d)

    return 1 if any_error else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
