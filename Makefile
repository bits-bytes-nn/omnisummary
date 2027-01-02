# The checks CI runs, in one place. `make check` is the local gate; CI also runs shellcheck, synthesizes CDK and
# builds the images.
# CI and the Dockerfile pin this uv: a newer one rewrites the lock file's revision and the pinned one then rejects it.
UV_VERSION := 0.13.15
PINNED_UV := uvx --from uv==$(UV_VERSION) uv

.PHONY: install check lock lock-check lint format typecheck imports shellcheck test e2e synth

install:
	uv sync --extra dev
	uv run pre-commit install

check: lock-check lint typecheck imports test

lock:
	$(PINNED_UV) lock

lock-check:
	$(PINNED_UV) lock --check

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy .

imports:
	uv run lint-imports

shellcheck:
	shellcheck scripts/*.sh

# Coverage scope and the fail-under threshold live in pyproject ([tool.coverage.*]).
test:
	uv run python -m pytest tests/ --cov --cov-report=term-missing

# One whole day per edition through the real handlers, with a fake network and fake models.
e2e:
	uv run python -m pytest tests/test_e2e_day.py

# Needs `npm ci` once. Synthesizes the tracked templates with a dummy account, so no AWS credentials are used.
synth:
	npx cdk synth -a "uv run python scripts/ci_synth.py"
