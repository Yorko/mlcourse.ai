---
name: build-and-deploy-mlcourse-book
description: >-
  Builds the mlcourse.ai Jupyter Book v1 locally, verifies HTML output and
  warnings, strips _static/data bloat, and deploys cleanly to the gh-pages
  branch on GitHub Pages. Use when the user asks to build mlcourse.ai locally,
  check links, preview the book, or deploy to GitHub Pages / gh-pages.
---

# Build and Deploy mlcourse.ai Jupyter Book

This repository builds [mlcourse.ai](https://mlcourse.ai) from `mlcourse_ai_jupyter_book/` using **Jupyter Book v1** (`jupyter-book==1.0.4.post1`) managed with `uv`, and publishes the built HTML to the orphan `gh-pages` branch via `ghp-import`.

## Critical Guardrails

1. **Always pass `--frozen` to `uv run`** (e.g., `uv run --frozen jb build ...`): bare `uv run` can rewrite `uv.lock` with machine-specific registry URLs. Always verify `git diff uv.lock` is empty afterward.
2. **Never deploy `_static/data/` to `gh-pages`:** Local datasets downloaded into `mlcourse_ai_jupyter_book/_static/data/` (such as `aclImdb` — 100k+ files / 230+ MB) must be removed from `_build/html/_static/data` before running `ghp-import`.
3. **Always pass `-o` (`--no-history`) to `ghp-import`:** Keeps `gh-pages` as a single orphan commit (~40 MB packed) instead of accumulating hundreds of MB of historical build snapshots in `.git`.
4. **Confirm before pushing to production `gh-pages`** unless the user explicitly requested deployment in the current prompt.

---

## Step 1: Pre-Flight Check

For production deploys, ensure you are on up-to-date `main` with a clean working tree:

```bash
git status -s
git branch --show-current
```

If deploying from `main` after a PR merge:

```bash
git checkout main && git pull --ff-only
```

If `.venv` is missing or out of sync:

```bash
uv sync --frozen
```

---

## Step 2: Build the Book Locally

Run the standard cached build (notebooks are cached via `execute_notebooks: cache` in `mlcourse_ai_jupyter_book/_config.yml`):

```bash
uv run --frozen jb build mlcourse_ai_jupyter_book
```

If you need a full clean rebuild (e.g., to clear stale Sphinx or MyST execution cache):

```bash
uv run --frozen jb clean mlcourse_ai_jupyter_book && uv run --frozen jb build mlcourse_ai_jupyter_book
```

Optional external/internal link check:

```bash
uv run --frozen jupyter-book build mlcourse_ai_jupyter_book/ --builder linkcheck
```

### Verify the Local Build

1. Confirm exit code `0` and inspect the build log for Sphinx/MyST warnings (especially ambiguous cross-references or notebook execution errors).
2. Check for any execution error reports:
   ```bash
   ls -la mlcourse_ai_jupyter_book/_build/html/reports/ 2>/dev/null || echo "No error reports"
   ```
3. Preview locally:
   - Direct file: `file:///Users/kashnitsky/Documents/misc/mlcourse.ai/mlcourse_ai_jupyter_book/_build/html/index.html`
   - Or local HTTP server (required for Plotly `IFrame` plots):
     ```bash
     uv run --frozen python -m http.server -d mlcourse_ai_jupyter_book/_build/html 8000
     ```

---

## Step 3: Sanitize Build Output & Deploy to GitHub Pages

1. Remove any accidentally copied `_static/data` directory and verify the built HTML footprint before pushing:

```bash
rm -rf mlcourse_ai_jupyter_book/_build/html/_static/data
du -sh mlcourse_ai_jupyter_book/_build/html
find mlcourse_ai_jupyter_book/_build/html -type f | wc -l
```

Sanity check: expect roughly **100–130 MB** and **< 1,000 files**. If the file count is in the thousands, stop and check what leaked into `_build/html` (commonly `_static/data` or `.ipynb_checkpoints`).

2. Deploy to `gh-pages` as a single clean orphan commit with custom domain `mlcourse.ai`:

```bash
uv run --frozen ghp-import -n -o -p -f mlcourse_ai_jupyter_book/_build/html -c mlcourse.ai
```

*(Note: `make deploy` in `Makefile` runs the same `rm -rf` and `ghp-import -n -o -p -f ...` sequence, using `uv run` without `--frozen`; prefer the explicit `--frozen` command above or check `git diff uv.lock` afterward.)*

---

## Step 4: Post-Deploy Verification

Verify the deployed `gh-pages` branch and working tree:

```bash
# Confirm gh-pages is a single orphan commit with zero _static/data files
git rev-list --count gh-pages
git ls-tree -r gh-pages _static/data | wc -l

# Confirm essential root assets exist on gh-pages
git ls-tree gh-pages | grep -E 'CNAME|\.nojekyll|index\.html|prerequisites\.html|rating\.html|roadmap\.html|tutorials\.html'

# Confirm working tree and uv.lock are untouched
git status -s
```

Expected results:
- `git rev-list --count gh-pages` → `1`
- `git ls-tree -r gh-pages _static/data | wc -l` → `0`
- `CNAME`, `.nojekyll`, `index.html`, and the 4 redirect `.html` files are all present
- `git status -s` shows no unintended modifications (`uv.lock` untouched)

Optionally verify the live site returns HTTP `200` once GitHub Pages finishes publishing (~1–2 minutes):

```bash
curl -sI https://mlcourse.ai | head -5
```
