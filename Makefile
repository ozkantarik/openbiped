PYTHON ?= PYTHONPATH=. .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff

.PHONY: help setup validate test lint benchmark verify-all clean

help:
	@echo "OpenBiped Targets:"
	@echo "  make validate    - Generate & validate MJCF/URDF, BOM, and manifest"
	@echo "  make test        - Run full pytest suite"
	@echo "  make lint        - Run ruff linter"
	@echo "  make benchmark   - Run headless physics & ONNX latency benchmarks"
	@echo "  make verify-all  - Run validate + lint + test + benchmark"

validate:
	$(PYTHON) description/generator.py
	$(PYTHON) hardware/sizing.py
	$(PYTHON) scripts/validate_model.py

test:
	$(PYTEST)

lint:
	$(RUFF) check .

benchmark:
	$(PYTHON) scripts/benchmark_all.py

verify-all: validate lint test benchmark
	@echo "ALL OPENBIPED GATES PASSED"

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
