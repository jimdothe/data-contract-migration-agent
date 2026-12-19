FROM python:3.11-slim AS builder
WORKDIR /build
ENV UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
RUN pip install --no-cache-dir uv==0.10.1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src/ src/
COPY benchmarks/bird-mini-dev.lock.json benchmarks/
COPY LICENSE NOTICE THIRD_PARTY.md README.md ./
RUN uv sync --locked --no-dev --no-editable

FROM python:3.11-slim
COPY --from=builder /build/.venv /build/.venv
ENV PATH="/build/.venv/bin:$PATH" HOME=/tmp PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
EXPOSE 8863
HEALTHCHECK --interval=10s --timeout=4s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8863/health',timeout=3)"
CMD ["uvicorn", "dcma.demo:create_demo", "--factory", "--host", "0.0.0.0", "--port", "8863"]
