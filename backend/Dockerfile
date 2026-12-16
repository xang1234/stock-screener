# syntax=docker/dockerfile:1.7

FROM python:3.11-slim AS builder

ARG INSTALL_THEME_ML=false
ARG INSTALL_EXPOSURE_DOCUMENTS=false

WORKDIR /build

RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY backend/requirements-runtime.lock backend/requirements-theme-ml.txt backend/requirements-exposure-documents.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements-runtime.lock && \
    if [ "$INSTALL_THEME_ML" = "true" ]; then pip install --no-cache-dir -r requirements-theme-ml.txt; fi && \
    if [ "$INSTALL_EXPOSURE_DOCUMENTS" = "true" ]; then pip install --no-cache-dir --require-hashes -r requirements-exposure-documents.lock; fi

# Everything except the backend source. Images copy backend/ last, so a source
# edit rebuilds only that layer, never the social-xui pip or Chromium installs.
FROM python:3.11-slim AS runtime-deps

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r -g 1000 stockscanner && \
    useradd -r -u 1000 -g stockscanner stockscanner

ENV HOME=/app/data
ENV XDG_CACHE_HOME=/app/data/.cache
ENV PATH=/opt/venv/bin:$PATH
ENV MARKET_CALENDAR_DATA_ROOT=/opt/stockscanner/market-calendars
# glibc allows up to 8 malloc arenas per core; freed pandas memory fragments
# across them and rarely goes back to the OS. Two keep RSS near live data.
ENV MALLOC_ARENA_MAX=2

COPY --from=builder /opt/venv /opt/venv

RUN mkdir -p /app/data/.cache && \
    chown -R stockscanner:stockscanner /app/data

EXPOSE 8000

# WEB_CONCURRENCY is uvicorn's native worker-count env var. Each worker is a
# spawned process with its own copy of the app (4 idle workers took 1.8 GiB,
# 2 took 0.9 GiB) and its own DB pool (DB_POOL_SIZE + DB_MAX_OVERFLOW).
ENV WEB_CONCURRENCY=2

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime-deps AS runtime-base
COPY --chown=stockscanner:stockscanner backend/data/market_calendars/ /opt/stockscanner/market-calendars/
COPY --chown=stockscanner:stockscanner backend/ .
USER stockscanner

FROM builder AS social-xui-builder
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    openssh-client \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /root/.ssh && chmod 700 /root/.ssh
ARG XUI_READER_REF
RUN test "${#XUI_READER_REF}" -eq 40 \
    && case "$XUI_READER_REF" in *[!0-9a-fA-F]*) exit 1 ;; *) true ;; esac
RUN --mount=type=ssh,required=true \
    --mount=type=secret,id=github_known_hosts,target=/root/.ssh/known_hosts,required=true \
    pip install --no-cache-dir \
    "xui-reader[cli] @ git+ssh://git@github.com/xang1234/xui.git@${XUI_READER_REF}"

FROM runtime-deps AS social-xui
COPY --from=social-xui-builder /opt/venv /opt/venv
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/stockscanner/playwright
# Playwright's bundled node driver links libatomic, which python:3.11-slim lacks.
# X blocks headless Chromium, so xui runs headful on an Xvfb display.
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 xvfb \
    && python -m playwright install --with-deps chromium \
    && chmod -R a+rX /opt/stockscanner/playwright \
    && rm -rf /var/lib/apt/lists/*
COPY --chown=stockscanner:stockscanner backend/data/market_calendars/ /opt/stockscanner/market-calendars/
COPY --chown=stockscanner:stockscanner backend/ .
USER stockscanner

FROM runtime-base AS public
