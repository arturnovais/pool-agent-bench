# The agent's environment: the `pool` package, level configurations and documentation.
# No references, no verifier, no oracle.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app/pool-agent-bench
COPY context/ ./
RUN uv sync --frozen --extra torch
RUN mkdir -p /app/output/policies /app/output/history
