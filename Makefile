BACKEND_PORT ?= 8080

.PHONY: install dev backend frontend test build gen-api image

install:
	cd backend && uv sync
	cd frontend && npm install

# Run the API and the Vite dev server (proxying /api to the API) together.
dev:
	$(MAKE) -j2 backend frontend

backend:
	cd backend && uv run uvicorn app.main:app --reload --port $(BACKEND_PORT)

frontend:
	cd frontend && LLAMACHAT_BACKEND=http://localhost:$(BACKEND_PORT) npm run dev

test:
	cd backend && uv run pytest -q
	cd frontend && npm test && npm run typecheck

# Build the UI; the backend serves frontend/dist at / when it exists.
build:
	cd frontend && npm run build

# Regenerate frontend/src/lib/api-types.ts from the backend OpenAPI schema.
gen-api:
	cd frontend && npm run gen:api

image:
	podman build -t llamachat:latest .
