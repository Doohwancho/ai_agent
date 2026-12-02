# CPU image for serving. Query embedding (BGE-M3) runs fine on CPU; build the index on a GPU host.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
ENV PYTHONUNBUFFERED=1 UV_SYSTEM_PYTHON=1 HF_HOME=/models RAGBENCH_ROOT=/app
WORKDIR /app

# The lockfile pins CUDA 12.8 PyTorch for local GPU work. In the image, install the same torch
# version from the CPU index and skip the CUDA-only packages.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project -o /tmp/req.txt \
 && TORCH_VERSION=$(sed -n 's/^torch==\([0-9.]*\).*/\1/p' /tmp/req.txt) \
 && grep -vE '^(torch|triton|nvidia-)' /tmp/req.txt > /tmp/req-cpu.txt \
 && uv pip install --no-cache "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu \
 && uv pip install --no-cache -r /tmp/req-cpu.txt

COPY src ./src
COPY config ./config
COPY prompts ./prompts
RUN uv pip install --no-cache --no-deps .

RUN useradd --create-home app && mkdir -p /models /app/traces && chown -R app /models /app/traces
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "ragbench.api:app", "--host", "0.0.0.0", "--port", "8000"]
