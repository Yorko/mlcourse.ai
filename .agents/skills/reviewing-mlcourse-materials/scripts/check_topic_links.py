#!/usr/bin/env python3
"""Audit external URLs, redirects, meta-refresh stubs, and Markdown/MyST link issues in a topic.

Usage:
  uv run --frozen python .agents/skills/reviewing-mlcourse-materials/scripts/check_topic_links.py mlcourse_ai_jupyter_book/book/topic02
"""

from __future__ import annotations

import re
import ssl
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def check_url(url: str) -> tuple[str, int | str, str, bool]:
    ctx = ssl.create_default_context()
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    )
    try:
        with urllib.request.urlopen(req, timeout=12, context=ctx) as resp:
            head = resp.read(2048).decode("utf-8", errors="ignore").lower()
            meta = 'http-equiv="refresh"' in head or "http-equiv='refresh'" in head
            return (url, resp.status, resp.geturl(), meta)
    except urllib.error.HTTPError as e:
        return (url, e.code, e.geturl() if hasattr(e, "geturl") else "", False)
    except Exception as e:
        return (url, str(e)[:60], "", False)


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: check_topic_links.py <topic_dir_or_md_file> [...]", file=sys.stderr)
        return 2

    md_files: list[Path] = []
    for raw in argv:
        p = Path(raw)
        if p.is_dir():
            md_files.extend(sorted(p.glob("*.md")))
        elif p.is_file() and p.suffix == ".md":
            md_files.append(p)
        else:
            print(f"Path not found: {raw}", file=sys.stderr)
            return 2

    url_map: dict[str, list[str]] = {}
    syntax_issues: list[str] = []

    for p in md_files:
        txt = p.read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), 1):
            for m in re.finditer(r"\[\s*\]\(([^)]+)\)", line):
                syntax_issues.append(f"{p.name}:{lineno}: empty Markdown link text -> {m.group(0)}")
            if "<a " in line and "</a>" not in line and not line.strip().endswith(">"):
                syntax_issues.append(f"{p.name}:{lineno}: possibly unclosed <a> tag")
            if '<a class="tocSkip">' in line and "</a>" not in line:
                syntax_issues.append(f"{p.name}:{lineno}: unclosed <a class=\"tocSkip\"> tag")
            for m in re.finditer(r"\*\*[^*\n]+ \*\*", line):
                syntax_issues.append(f"{p.name}:{lineno}: trailing space before closing ** -> {m.group(0)[:60]}")
            for m in re.finditer(r"https?://[^\s\)\"'>\]<]+", line):
                u = m.group(0).rstrip(".,;:")
                # Ignore raw DATA_URL/DATA_PATH base directory constants
                if u.endswith("/data/") or u.endswith("/data"):
                    continue
                url_map.setdefault(u, []).append(f"{p.name}:{lineno}")

    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(check_url, sorted(url_map.keys())))

    if syntax_issues:
        print("=== Markdown / HTML Syntax Flags ===")
        for s in syntax_issues:
            print(" ", s)

    print(f"\n=== URL Audit ({len(results)} unique URLs) ===")
    flagged = 0
    for url, status, final, meta in results:
        redirected = bool(final and final.rstrip("/") != url.rstrip("/"))
        is_http = url.startswith("http://")
        is_nbviewer = "nbviewer.org" in url or "nbviewer.jupyter.org" in url
        is_old_docs = "generated/pandas." in url or "/devdocs/" in url or "contents.html" in url
        if status != 200 or redirected or meta or is_http or is_nbviewer or is_old_docs:
            flagged += 1
            tags = []
            if is_http:
                tags.append("http")
            if meta:
                tags.append("meta-refresh")
            if is_nbviewer:
                tags.append("nbviewer")
            if is_old_docs:
                tags.append("old-docs")
            tag_str = f" ({', '.join(tags)})" if tags else ""
            print(f"  [{status}]{tag_str} {url}")
            if redirected:
                print(f"       -> {final}")
            print(f"       at: {', '.join(url_map[url][:5])}")
    print(f"\nFlagged {flagged} of {len(results)} URLs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
