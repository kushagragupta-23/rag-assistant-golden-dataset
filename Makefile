.PHONY: install install-dense test lint typecheck run eval eval-dense bench demo docker-build clean

install:
	pip install -e ".[dev]"

install-dense:
	pip install -e ".[dev,dense,qdrant]"

test:
	pytest -v

lint:
	ruff check src tests benchmarks streamlit_app.py

typecheck:
	mypy

run:
	uvicorn rag_engine:create_rag_app --factory --reload --app-dir src --port 8000

eval:
	python src/evaluate_recall.py --report results/eval_report.md

eval-dense:
	RAG_EMBEDDER=minilm python src/evaluate_recall.py --report results/eval_report_dense.md

bench:
	python benchmarks/squad_benchmark.py --qdrant --report results/squad_benchmark.md

demo:
	streamlit run streamlit_app.py

docker-build:
	docker build -t rag-assistant:latest .

clean:
	rm -rf .pytest_cache .ruff_cache src/__pycache__ tests/__pycache__
