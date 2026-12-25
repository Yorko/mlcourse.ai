install:
	uv sync

build:
	uv run jb build mlcourse_ai_jupyter_book

check_links:
	uv run jupyter-book build mlcourse_ai_jupyter_book/ --builder linkcheck

strip_outputs:
	uv run python scripts/strip_notebook_outputs.py

deploy:
	rm -rf mlcourse_ai_jupyter_book/_build/html/_static/data
	uv run ghp-import -n -o -p -f mlcourse_ai_jupyter_book/_build/html -c mlcourse.ai

test:
	uv run --no-sync python -m unittest discover -s tests -v