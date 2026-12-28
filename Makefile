.PHONY: gate test lint build

gate:
	uv run python experiments/run_calls.py
	uv run python experiments/run_repairs.py
	uv run python experiments/render_findings.py
	uv run python experiments/check_gate.py
	uv run python experiments/check_gate.py --check

test:
	uv run pytest -q

lint:
	uv run ruff check .

build:
	uv build
