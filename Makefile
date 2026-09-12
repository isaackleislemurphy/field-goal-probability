# ============================================================================ #
# Makefile for the kicking model project
#
# Usage:
#   make black   -> auto-format code (black + isort)
#   make lint    -> run linters / static checks (flake8 + isort + black check)
#   make format  -> alias for `black`
#   make check   -> run lint without modifying files (CI-friendly)
#   make install -> install the dev tooling used by these targets
#   make clean   -> remove caches
# ============================================================================ #

# Python interpreter
PYTHON := python

# Directories / files to operate on
SRC := constants.py utils.py data model

# Line length shared across black / isort / flake8
LINE_LENGTH := 110

.PHONY: help black format isort lint check install clean

# ---------------------------------------------------------------------------- #
# Default target
# ---------------------------------------------------------------------------- #
help:
	@echo "Available targets:"
	@echo "  make black    - auto-format all code (isort + black)"
	@echo "  make format   - alias for 'make black'"
	@echo "  make isort    - sort imports only"
	@echo "  make lint     - run flake8 + isort/black in check mode"
	@echo "  make check    - alias for 'make lint' (non-mutating, CI-friendly)"
	@echo "  make install  - install dev tooling (black, isort, flake8)"
	@echo "  make clean    - remove __pycache__ and tooling caches"

# ---------------------------------------------------------------------------- #
# Formatting
# ---------------------------------------------------------------------------- #
black:
	$(PYTHON) -m isort --profile black --line-length $(LINE_LENGTH) $(SRC)
	$(PYTHON) -m black --line-length $(LINE_LENGTH) $(SRC)

format: black

isort:
	$(PYTHON) -m isort --profile black --line-length $(LINE_LENGTH) $(SRC)

# ---------------------------------------------------------------------------- #
# Linting (non-mutating)
# ---------------------------------------------------------------------------- #
lint:
	$(PYTHON) -m isort --profile black --line-length $(LINE_LENGTH) --check-only --diff $(SRC)
	$(PYTHON) -m black --line-length $(LINE_LENGTH) --check --diff $(SRC)
	$(PYTHON) -m flake8 --max-line-length $(LINE_LENGTH) $(SRC)

check: lint

# ---------------------------------------------------------------------------- #
# Tooling install
# ---------------------------------------------------------------------------- #
install:
	$(PYTHON) -m pip install black isort flake8

# ---------------------------------------------------------------------------- #
# Cleanup
# ---------------------------------------------------------------------------- #
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache