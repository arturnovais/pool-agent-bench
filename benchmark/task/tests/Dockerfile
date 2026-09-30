# The verifier: the same package plus the references and the verifier.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /opt/bench
COPY context/ ./
RUN uv sync --frozen --extra torch
COPY test.sh /tests/test.sh
