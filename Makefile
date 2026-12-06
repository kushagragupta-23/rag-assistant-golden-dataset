.PHONY: install install-dense test lint run eval eval-dense docker-build clean

install:
	pip install -e ".[dev]"

install-dense:
	pip install -e ".[dev,dense]"

test:
	pytest -v

lint:
	ruff check src tests

run:
	uvicorn rag_engine:create_rag_app --factory --reload --app-dir src --port 8000

eval:
	python src/evaluate_recall.py --report results/eval_report.md

eval-dense:
	RAG_EMBEDDER=sentence-transformers python src/evaluate_recall.py --report results/eval_report_dense.md

docker-build:
	docker build -t rag-assistant:latest .

clean:
	rm -rf .pytest_cache .ruff_cache src/__pycache__ tests/__pycache__
