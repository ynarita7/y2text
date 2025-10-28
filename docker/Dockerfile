FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG ALL_PROXY
ARG NO_PROXY

RUN set -eux; \
    export \
        http_proxy="${HTTP_PROXY}" \
        https_proxy="${HTTPS_PROXY}" \
        all_proxy="${ALL_PROXY}" \
        no_proxy="${NO_PROXY}"; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ffmpeg curl ca-certificates unzip; \
    rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    export \
        http_proxy="${HTTP_PROXY}" \
        https_proxy="${HTTPS_PROXY}" \
        all_proxy="${ALL_PROXY}" \
        no_proxy="${NO_PROXY}"; \
    curl -LsSf https://astral.sh/uv/install.sh | sh; \
    ln -s /root/.local/bin/uv /usr/local/bin/uv

# ---- Add Deno (JS runtime for yt-dlp's YouTube solver) ----
RUN set -eux; \
    export \
        http_proxy="${HTTP_PROXY}" \
        https_proxy="${HTTPS_PROXY}" \
        all_proxy="${ALL_PROXY}" \
        no_proxy="${NO_PROXY}"; \
    curl -fsSL https://deno.land/install.sh | sh; \
    ln -s /root/.deno/bin/deno /usr/local/bin/deno

WORKDIR /app
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --no-dev

RUN set -eux; \
    for dir in \
        "/app/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib" \
        "/app/.venv/lib/python3.11/site-packages/nvidia/cublas/lib" \
    ; do \
        if [ -d "${dir}" ]; then \
            for so in "${dir}"/lib*.so*; do \
                [ -f "$so" ] || continue; \
                ln -sf "$so" /usr/lib/x86_64-linux-gnu/; \
            done; \
        fi; \
    done; \
    ldconfig

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV LD_LIBRARY_PATH="/app/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib:/app/.venv/lib/python3.11/site-packages/nvidia/cublas/lib:/opt/conda/lib/python3.11/site-packages/torch/lib:/opt/conda/lib:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

RUN mkdir -p /app/Result /app/data

ENTRYPOINT ["uv", "run", "python", "-m", "app.cli"]
