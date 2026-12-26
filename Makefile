.PHONY: setup lint typecheck test check demo reproduce analysis docker clean

setup:            ## install pinned env + git hooks
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy src

test:
	uv run pytest

check: lint typecheck test   ## everything CI runs

demo:             ## synthetic end-to-end run (no competition data) -> results/results.json
	uv run python -m dischem.reproduce demo

reproduce:        ## rebuild the final submission from data/ (see docs/DATA_CARD.md) -> results/
	uv run python -m dischem.reproduce final

analysis:         ## gap-analysis scripts on data/ -> results/analysis/ (needs results/submission_v15a.csv)
	uv run --with numpy --with scikit-learn python scripts/analysis/s0_template_sources.py
	uv run --with numpy --with scikit-learn python scripts/analysis/s2_loo.py
	uv run --with numpy --with scikit-learn python scripts/analysis/s3_test_apply.py
	uv run --with numpy --with scikit-learn python scripts/analysis/s6_expected.py

docker:           ## demo inside a clean container
	docker build -t dischem-enrichment .
	docker run --rm -v "$(PWD)/results:/app/results" dischem-enrichment

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache results .coverage
