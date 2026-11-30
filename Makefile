.PHONY: install test run eval docker-build clean

install:
	pip install -e ".[dev]"

test:
	pytest -v

run:
	uvicorn src.rag_engine:create_rag_app --factory --reload --port 8000

eval:
	python src/evaluate_recall.py

docker-build:
	docker build -t rag-assistant:latest .

clean:
	rm -rf .pytest_cache __pycache__ src/__pycache__ tests/__pycache__
