.DEFAULT_GOAL := help
.PHONY: help test lint lock verify check deploy

PY = uv run --no-project --python 3.12 --with-requirements requirements-dev.txt

help: ## Show targets
	@grep -hE '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "%-8s %s\n", $$1, $$2}'

test: ## Unit tests, no GPU or network needed (CI runs this)
	$(PY) pytest -q

lint: ## Lint and format check (CI runs this)
	$(PY) ruff check .
	$(PY) ruff format --check .

lock: ## Regenerate requirements.txt; vLLM's own dependencies stay at its release date
	echo 'vllm==0.17.0' | uv pip compile - --python-version 3.12 --python-platform x86_64-manylinux_2_31 --exclude-newer 2026-03-20 --no-annotate --no-header -o /tmp/vllm.lock
	printf 'vllm==0.17.0\nchandra-ocr==0.3.0\n' | uv pip compile - -c /tmp/vllm.lock --python-version 3.12 --python-platform x86_64-manylinux_2_31 --exclude-newer 2026-12-12 --no-annotate --no-header -o requirements.txt

verify: ## Check the published model on real papers; costs about 30 cents (PAPERS_DIR=folder for all 11)
	uv run tests/verify.py

check: verify

deploy: ## Build main on GitHub Actions, push it to Replicate and verify it
	gh workflow run deploy.yml --ref main
