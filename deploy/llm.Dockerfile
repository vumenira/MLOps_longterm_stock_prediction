FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
RUN useradd --create-home --uid 1000 app

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300 VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf HF_HUB_DISABLE_XET=1
WORKDIR /app
RUN uv venv /opt/venv

# CPU-only torch first: the lockfile's torch pulls in CUDA wheels on Linux.
ARG TORCH_VERSION=2.15.0
RUN --mount=type=cache,target=/root/.cache/uv arch=$(uname -m) && case "$arch" in \
        aarch64) wheel=manylinux_2_28_aarch64 ;; \
        x86_64) wheel=manylinux_2_28_x86_64 ;; \
        *) echo "unsupported arch $arch" && exit 1 ;; \
    esac \
    && uv pip install --no-deps \
        "torch @ https://download.pytorch.org/whl/cpu/torch-${TORCH_VERSION}%2Bcpu-cp312-cp312-${wheel}.whl"

# The rest of the rag group at the locked versions, without torch and its CUDA stack.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv export --frozen --no-dev --group rag --no-hashes --no-emit-project \
        | grep -vE '^(torch|triton|nvidia-|cuda-)' > /tmp/requirements.txt \
    && uv pip install --no-deps -r /tmp/requirements.txt \
    && python -c "import torch; print('torch', torch.__version__)"
COPY README.md ./
COPY src ./src
RUN uv pip install --no-deps . \
    && python -c "from mlops_longterm_stock_prediction.rag.config import load_rag_config; \
from mlops_longterm_stock_prediction.rag.embedding import load_model; \
load_model(load_rag_config()['index']['embedding_model'])" \
    && chmod -R a+rX /opt/hf

ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.revision=$GIT_COMMIT
ENV GIT_COMMIT=$GIT_COMMIT HF_HUB_OFFLINE=1
USER app
EXPOSE 8000
CMD ["uvicorn", "--factory", "mlops_longterm_stock_prediction.serving.llm_app:create_app", \
     "--host", "0.0.0.0", "--port", "8000"]
