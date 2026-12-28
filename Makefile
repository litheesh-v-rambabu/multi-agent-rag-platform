.PHONY: install test lint eval serve compose mcp

install:
	pip install -r requirements-dev.txt

test:
	python -m pytest

lint:
	ruff check .

eval:
	python -m support_rag.evaluation.run_eval --out reports --gate eval/thresholds.json

serve:
	uvicorn support_rag.services.gateway:app --reload --port 8000

compose:
	docker compose up --build

mcp:
	python -m support_rag.mcp_server
