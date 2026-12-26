install:
	uv sync --frozen

build:
	uv run --frozen jb build mlcourse_ai_jupyter_book

.PHONY: serve
serve:
	@echo "Preview the book at http://127.0.0.1:8000/ (Ctrl+C to stop)"
	uv run --frozen --no-sync python -m http.server 8000 --bind 127.0.0.1 --directory mlcourse_ai_jupyter_book/_build/html

check_links:
	uv run --frozen jupyter-book build mlcourse_ai_jupyter_book/ --builder linkcheck

strip_outputs:
	uv run --frozen python scripts/strip_notebook_outputs.py

deploy:
	rm -rf mlcourse_ai_jupyter_book/_build/html/_static/data
	uv run --frozen ghp-import -n -o -p -f mlcourse_ai_jupyter_book/_build/html -c mlcourse.ai

test:
	uv run --no-sync python -m unittest discover -s tests -v