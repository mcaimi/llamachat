# --- frontend build -----------------------------------------------------------
FROM docker.io/library/node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# --- runtime ------------------------------------------------------------------
FROM quay.io/centos/centos:stream10

# By default, listen on port 8000
EXPOSE 8000/tcp
ENV HOST=0.0.0.0
ENV PORT=8000

WORKDIR /projects

# Install uv; it provisions the Python 3.13 interpreter required by ogx-client
RUN dnf install -y python3 python3-pip && dnf clean all && \
  pip3 install --no-cache-dir uv
ENV UV_PYTHON=3.13 \
  UV_PYTHON_INSTALL_DIR=/opt/uv/python \
  UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT=/projects/.venv

# Install dependencies from the lockfile first to leverage layer caching
COPY backend/pyproject.toml backend/uv.lock ./backend/
RUN cd backend && uv sync --frozen --no-dev

# Application sources, default configuration and the built UI
COPY backend/app ./backend/app
COPY parameters.yaml ./
COPY --from=frontend /build/dist ./static

ENV PATH="/projects/.venv/bin:$PATH" \
  CONFIG_FILE=/projects/parameters.yaml \
  LLAMACHAT_SERVER__STATIC_DIR=/projects/static \
  LLAMACHAT_OPENAI__HISTORY_DIR=/projects/chat_histories

WORKDIR /projects/backend

# Override configuration by mounting /projects/parameters.yaml or with
# LLAMACHAT_<SECTION>__<KEY> environment variables.
ENTRYPOINT ["bash", "-c", "exec uvicorn app.main:app --host $HOST --port $PORT --proxy-headers --forwarded-allow-ips='*'"]
