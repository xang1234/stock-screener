# Self-hosted stockscreen-mcp over stateless Streamable HTTP. Build from this folder:
#   docker build -t stockscreen-mcp . && docker run --rm -p 8000:8000 stockscreen-mcp
# Clients connect to http://localhost:8000/mcp. Behind a public name, pass --allowed-host to restrict Host headers.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable && rm /usr/local/bin/uv

RUN useradd --system --uid 10001 --no-create-home stockscreen
USER stockscreen
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["stockscreen-mcp", "serve", "--host", "0.0.0.0", "--port", "8000"]
