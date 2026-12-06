---
name: reviewing-mlcourse-materials
description: >-
  Reviews a topic or page in mlcourse_ai_jupyter_book/book/ for code execution,
  hidden warnings, correctness, rendering glitches, library deprecations,
  pedagogical clarity, and broken links. Use when the user asks to review,
  audit, proofread, modernize, or clean up any mlcourse.ai topic, article, or
  assignment.
---

# Reviewing mlcourse.ai Materials

Use this runbook whenever reviewing a topic folder (e.g., `mlcourse_ai_jupyter_book/book/topic02/`) or individual chapter/assignment under `mlcourse_ai_jupyter_book/book/`.

## Golden Source & Environment Rules

- **Golden reference:** `mlcourse_ai_jupyter_book/book/` is the single source of truth. Review and edit `.md` files there first.
- **Always use `uv run --frozen`:** Never run bare `uv run` without `--frozen` when executing scripts or `jb build` — otherwise `uv` may rewrite `uv.lock` with machine-specific registry URLs. Always check `git diff uv.lock` after running commands.
- **Review first, edit second:** Unless the user explicitly asks you to apply fixes immediately, run the execution and content audit **without modifying repository files**, present prioritized findings, and ask before editing.

---

## Step 1: Execute All Notebooks, Check Assets & Audit Links

Run both bundled verification scripts against the target topic directory:

```bash
uv run --frozen python .agents/skills/reviewing-mlcourse-materials/scripts/run_topic_notebooks.py mlcourse_ai_jupyter_book/book/<topicXX>
uv run --frozen python .agents/skills/reviewing-mlcourse-materials/scripts/check_topic_links.py mlcourse_ai_jupyter_book/book/<topicXX>
```

What these check automatically:
1. Executes every executable MyST `.md` notebook (`{code-cell}`) end-to-end with `myst_nb` + `nbclient` using the pinned project environment.
2. Captures **both** as-is stderr and **unmasked warnings** (`warnings.simplefilter("always")`, with full warning text and 1-based code-cell index) so `FutureWarning` / `DeprecationWarning` hidden by `warnings.filterwarnings("ignore")` are surfaced.
3. Verifies every local image referenced via `{figure}`, Markdown `![]()`, or HTML `<img>` resolves to an existing file under `mlcourse_ai_jupyter_book/_static/` or the topic folder.
4. Compares remote CSVs loaded via `DATA_URL`/`DATA_PATH` against local `data/` copies.
5. Audits existing built HTML in `mlcourse_ai_jupyter_book/_build/html/book/<topicXX>/` for empty `<a>` links, literal `**`/backticks, double-slash `<iframe>` paths, and execution tracebacks.
6. Audits all external URLs for HTTP errors, redirects, `http://` links, meta-refresh redirect stubs (e.g., old `pandas-docs/stable/generated/...` or `seaborn.pydata.org/introduction.html`), rate-limited `nbviewer.org` links, and Markdown/HTML link syntax glitches (`[](url)`, unclosed `<a class="tocSkip">`, trailing spaces before `**`).

---

## Step 2: 5-Axis Content & Technical Review

Read **every file** in the topic folder (`topicXX_intro.md`, articles, `videolectureXX.md`, demo assignment task, demo assignment solution, `bonus_assignmentXX*.md`) and audit across five axes:

### 1. High-Priority Correctness & Alignment
- **Math, logic & code-prose agreement:** Verify formulas, negation/boundary rules, feature names, and numerical results quoted in prose match actual cell outputs. Catch prose describing one feature or operation (e.g., *Total day minutes* or `DataFrame.apply(..., axis=1)`) while code runs another (`Total intl calls` or `Series.apply`), and check for **silent no-op pandas bugs** (such as `df.index.isin(other_df)` comparing integer indices to column names instead of `other_df.index`, or non-deterministic `list(set(df.columns) - ...)` column order).
- **Stale state/dtype narratives:** Check whether earlier cells mutate column dtypes (e.g., casting `bool` → `int64`, `future.no_silent_downcasting`) or drop NaNs in ways that contradict later prose or `describe(include=...)` / `info()` descriptions.
- **Translation bugs:** Watch for Russian-to-English false friends (e.g., *высшее образование* → *higher education*, not *high school*) and misspellings in prose (e.g., *decease* vs. *disease*; note: never rename existing `.md` filenames that appear in `_toc.yml` / public URLs without explicit approval).
- **Task vs. solution drift:** Compare every numbered question and sub-task between the demo assignment task and solution:
  - Identical wording, units (percentage vs. proportion), and inequalities (`<=50K` = "50K or less", not "less than 50K").
  - No missing sub-tasks in the student template (e.g., a plot task present in the solution but missing from the task) and every sub-question explicitly answered in the solution (verifying mean vs. median matches the statement).
  - Placeholder comments use `# Your code here` (not `# You code here`).

### 2. Markdown, MyST & HTML Rendering
- **Broken emphasis:** Look for trailing spaces before closing `**` or `*` that render literally in HTML.
- **Raw HTML vs. Markdown collisions:** Backticks inside `<p>...</p>` or `<details>` blocks render literally in MyST/Jupyter Book — use `<code>...</code>` or MyST ```` ```{dropdown} ```` / blank lines appropriately.
- **Hidden outputs in multi-expression cells:** Two bare expressions in one cell only display the last result; wrap in `print()` or split cells when both outputs are discussed.
- **Malformed HTML & accessibility:** Fix improperly nested tags (e.g., `**<center>...** </center>`), unquoted attributes (`width=200px%`), missing `alt` attributes on `<img>`, and deprecated `<iframe>` attributes (`align`, `frameborder`, empty `style=''`) — use responsive `aspect-ratio: 16 / 9` wrappers with a direct YouTube fallback link.
- **Ambiguous MyST cross-references:** If a MyST label shares a name with a file (e.g., `(videolecture01)=` in `videolecture01.md`), use ``{ref}`video lecture <videolecture01>` `` rather than `[video lecture](videolecture01)` to avoid Sphinx ambiguity warnings.

### 3. Code Modernization & Deprecations
- Surface and fix hidden `FutureWarning` / `DeprecationWarning` / `Pandas4Warning` (e.g., `aggfunc=np.mean` → `"mean"`, `inplace=True` in `sort_values` etc. under pandas 3.1+ PDEP-8, `sns.set()` → `sns.set_theme()`, `sns.factorplot` → `sns.catplot`, `sns.distplot` → `sns.histplot`, `sns.violinplot(..., scale="count", scale_hue=False)` → `density_norm="count", common_norm=True`, Plotly 7+ removing `show_link=False` from `plot()`/`iplot()`, silent downcasting `.infer_objects(copy=False)`).
- Watch for multi-facet plotting pitfalls (e.g., `plt.xticks(rotation=...)` on a `sns.catplot(..., col=...)` only rotates the last subplot — use `g.tick_params(axis="x", rotation=90)`), leftover blank axes in `plt.subplots` grids, and Plotly IFrame helper path issues (`plot_path` double slashes `//`, ensuring `_static/plotly_htmls/` exists).
- Flag outdated library/tooling advice (e.g., recommending archived `Multicore-TSNE` when modern `scikit-learn` `TSNE(n_jobs=...)`, `openTSNE`, and `UMAP` exist).
- Flag chained indexing (Copy-on-Write / pandas 3.x readiness) and pandas 3+ `str` (`StringDtype`) vs. legacy `object` dtype descriptions (`exclude="number"` instead of `include=["object", "bool"]`).
- Clean up Python 2/legacy idioms: unnecessary `float(...)` casts, `"{0}".format(...)` → f-strings, `print(df.info())` printing stray `None`, `int(100 * share)` truncation vs. `round(...)` / `:.1%`, verbose loops replaceable by `groupby().describe()`, blanket `warnings.filterwarnings("ignore")`, obsolete `%matplotlib inline`, unused imports, and collapsed `<details>` code cells that silently mutate global state.

### 4. Pedagogical & Conceptual Polish
- Add brief, high-value notes where students commonly stumble:
  - Imbalanced-class caveats (accuracy vs. precision/recall).
  - Missing-value placeholders (e.g., `"?"` in UCI Adult) and `isna().sum()`.
  - Correlation ≠ causation / obvious confounders.
  - Rounding differences between `display.precision` and numbers quoted in prose.
  - Original dataset quirks (e.g., UCI country spellings) so learners don't mistake them for course typos.
- Update outdated terminology (*Kaggle Kernel* → *Kaggle Notebook*; neutral group labels like `>50K` / `<=50K` instead of `"rich"` / `"poor"`).

### 5. Links, Assets & Cross-Topic Consistency
- Test every external URL for HTTP status and redirects:
  - Replace pinned old Kaggle `scriptVersionId` links with canonical `/code/kashnitsky/...` URLs.
  - Upgrade `http://` docs links to canonical `https://` URLs (pandas, scikit-learn, UCI `/dataset/...`, Habr `/ru/companies/ods/articles/...`).
  - Replace rate-limited `nbviewer.org` links to repo notebooks with direct GitHub `blob/main/...` links.
  - Prefer internal MyST `{ref}` links for cross-topic articles, video lectures, and bonus assignments instead of external/duplicate URLs.
  - Note LinkedIn anti-bot HTTP `999` vs. genuine `404`s; ask the user to confirm suspect profile URLs.
  - Check for stale operational notes (e.g., outdated Patreon billing text or wrong bonus-page headings).
- **Cross-topic sweep:** If you uncover a broken shared URL (such as a contributor profile or moved external doc), grep `mlcourse_ai_jupyter_book/book/` for other occurrences and fix them across all topics in a separate atomic commit.

---

## Step 3: Present the Review Report

Structure your findings clearly with clickable `file://` links and line numbers:

1. **Code Execution Summary** — Markdown table (`File | Code cells | Errors | Stderr (as-is) | Warnings (unmasked)`).
2. **High-Priority Issues** — Correctness, rendering, task/solution drift, broken links.
3. **Code Modernization & Deprecations** — FutureWarnings, pandas/seaborn/sklearn upgrades, clean idioms.
4. **Pedagogical & Content Suggestions** — Concise high-impact additions and terminology polish.
5. **Links, Formatting & Minor Typos by File** — Grouped file-by-file with line references.

End by asking the user whether to apply the fixes on a dedicated branch (e.g., `review/topicXX`).

---

## Step 4: Apply, Verify & Ship

Once approved:
1. Create a focused review branch from `main`: `git checkout -b review/topicXX`.
2. Apply the approved edits cleanly (keeping cross-topic sweeps in a separate commit if applicable).
3. Re-run `run_topic_notebooks.py` and confirm **0 errors** and **0 actionable warnings**.
4. Rebuild the book with `uv run --frozen jb build mlcourse_ai_jupyter_book` (see the `build-and-deploy-mlcourse-book` skill) and confirm **0 build errors** and **0 Sphinx/MyST warnings** for the reviewed topic.
5. Run pre-commit (`uv run --frozen pre-commit run`) and verify `git status` shows no unintended changes (especially `uv.lock`).
6. Commit cleanly and open a PR to `main`.
7. Remind the user if the corresponding `.ipynb` files under `jupyter_english/` and translated folders (`jupyter_russian/`, `jupyter_french/`, `jupyter_chinese/`, `jupyter_arabic/`) should also be synced afterward (always stripping outputs with `make strip_outputs` / `scripts/strip_notebook_outputs.py`).
