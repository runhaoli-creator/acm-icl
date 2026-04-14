PY ?= python
PORT ?= 8000
IMAGE ?= runhaoli-creator/acm-icl:local

.PHONY: help install lint test serve docker async-eval clean

help:
	@echo "make install     - install package + serve extras"
	@echo "make lint        - ruff check (syntax + style)"
	@echo "make test        - run pytest suite"
	@echo "make serve       - run FastAPI inference service on :$(PORT)"
	@echo "make docker      - build local Docker image"
	@echo "make async-eval  - run scripts/async_eval.py against a live service"
	@echo "make clean       - remove caches and build artifacts"

install:
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[dev]" || $(PY) -m pip install -e .

lint:
	ruff check acm_icl serve scripts

test:
	pytest -q tests

serve:
	uvicorn serve.app:app --host 0.0.0.0 --port $(PORT) --reload

docker:
	docker build -t $(IMAGE) .

async-eval:
	$(PY) scripts/async_eval.py \
		--input data/trajectories_eval.jsonl \
		--output outputs/async_eval_out.jsonl \
		--concurrency 16

clean:
	rm -rf .ruff_cache .pytest_cache **/__pycache__ *.egg-info dist build
