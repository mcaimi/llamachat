FROM quay.io/centos/centos:stream10

# By default, listen on port 8000
EXPOSE 8000/tcp
ENV HOST=0.0.0.0
ENV PORT=8000

# Set the working directory in the container
WORKDIR /projects

# Install uv; it provisions the Python 3.13 interpreter required by ogx-client
RUN dnf install -y python3 python3-pip && dnf clean all && \
  pip3 install --no-cache-dir uv
ENV UV_PYTHON=3.13 \
  UV_PYTHON_INSTALL_DIR=/opt/uv/python \
  UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy

# Install dependencies from the lockfile first to leverage layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

# Copy the application sources
COPY . .
ENV PATH="/projects/.venv/bin:$PATH"

# Specify the command to run on container start
# Override configuration by overriding /projects/parameters.yaml
ENTRYPOINT ["bash", "-c", "streamlit run --server.address $HOST --server.port $PORT main.py"]
