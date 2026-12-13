.PHONY: check format test

check:
	uv sync --extra benchmark --extra web --group dev --locked
	uv run --no-sync ruff format --check .
	uv run --no-sync ruff check .
	uv run --no-sync pyright
	uv run --no-sync python -m pronunciation_coach.web check
	uv run --no-sync python -m pronunciation_coach.web shell -c 'from django.db import connection; connection.ensure_connection()'
	uv run --no-sync python -m pronunciation_coach.web makemigrations --check --dry-run
	uv run --no-sync python -m pronunciation_coach.web test \
		pronunciation_coach.web.accounts pronunciation_coach.web.library \
		pronunciation_coach.web.practice
	HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 RUN_MODEL_TESTS=0 uv run --no-sync pytest -m "not model"
	npm --prefix frontend ci
	npm --prefix frontend run build

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest
