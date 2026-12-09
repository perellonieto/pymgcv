# Commands are run in the pixi dev environment by default. If the environment is
# already activated (e.g. conda), override with: make docs RUN=
RUN ?= pixi run -e dev
PORT ?= 8000

.PHONY: help test docs docs-serve docs-web

help:
	@echo "make test        Run the test suite (including docstring examples)"
	@echo "make docs        Build the documentation into site/"
	@echo "make docs-serve  Serve the documentation locally with live reload"
	@echo "make docs-web    Build the documentation and serve it with a Python web"
	@echo "                 server at http://localhost:8000 (change with PORT=...)"

test:
	$(RUN) pytest

docs:
	$(RUN) mkdocs build

docs-serve:
	$(RUN) mkdocs serve

docs-web: docs
	$(RUN) python -m http.server --directory site $(PORT)
