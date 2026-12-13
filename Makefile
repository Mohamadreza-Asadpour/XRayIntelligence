.PHONY: help setup install install-frontend api frontend dev test test-fast lint format typecheck \
        smoke-checkpoint train-smoke evaluate-smoke docker-up docker-down clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: install install-frontend ## Install backend + frontend dependencies

install: ## Install backend dependencies (CPU torch on CPU-only machines)
	pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	pip install --no-deps -e .
	pip install pytest pytest-asyncio pytest-cov httpx ruff mypy types-PyYAML

install-frontend: ## Install frontend dependencies
	cd frontend && npm install

api: ## Run the FastAPI backend on :8000
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

frontend: ## Run the Vite dev server on :3000 (proxies /api to :8000)
	cd frontend && npm run dev

test: ## Run the full test suite
	pytest tests/ -q

test-fast: ## Run tests without the slow training integration test
	pytest tests/ -q -m "not slow"

lint: ## Ruff lint + mypy type check
	ruff check app training scripts tests
	mypy app training

format: ## Auto-format imports and safe fixes
	ruff check app training scripts tests --fix

typecheck: ## Frontend TypeScript check
	cd frontend && npx tsc -b --noEmit

smoke-checkpoint: ## Create random-init smoke-test weights and register them
	python scripts/create_smoke_checkpoint.py --architectures efficientnet_b0

train-smoke: ## Train 2 epochs on synthetic data (verifies the full training chain)
	python -m training.train --config training/experiments/exp_smoke_synthetic.yaml

evaluate-smoke: ## Evaluate the smoke checkpoint and write an evaluation report
	python -m training.evaluate --checkpoint artifacts/checkpoints/smoke_synthetic_efficientnet_b0/best.pt \
		--dataset synthetic --n-samples 100 --render

docker-up: ## Build and start backend+frontend containers
	docker compose up --build -d

docker-down: ## Stop the containers
	docker compose down

clean: ## Remove caches and build artifacts (keeps checkpoints/reports)
	rm -rf .pytest_cache .mypy_cache .ruff_cache frontend/dist frontend/node_modules/.vite
	find . -type d -name __pycache__ -prune -exec rm -rf {} \;
