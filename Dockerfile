# Build from the repository root:
#   docker build -t crawl-data-for-ai .
#
# The default command serves the web app on port 8080. The same image runs a one-off crawl:
#   docker run --rm --env-file .env crawl-data-for-ai python -m src.scripts.crawl_site https://example.com

# Debian 12 explicitly: Playwright 1.49 installs Chromium's system libraries only on the distributions it knows.
FROM python:3.12-slim-bookworm

# Browsers go to a fixed place that the unprivileged user below can read.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# Dependencies and the browser in their own layers, cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt
# The crawler only runs headless, so Chromium's headless shell is enough, and much smaller than the full browser.
# --with-deps installs the libraries and fonts it needs through apt.
RUN python -m playwright install --with-deps --only-shell chromium \
    && rm -rf /var/lib/apt/lists/*

# A fixed, unprivileged user; Kubernetes runs the pod as this user (runAsNonRoot).
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /tmp --no-create-home --shell /usr/sbin/nologin app

COPY src ./src
COPY public ./public

USER 10001:10001
# Chromium writes its profile and crash reports under HOME: point it at /tmp, the one writable place in the pod.
ENV HOME=/tmp
EXPOSE 8080
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8080", "--no-server-header", "--timeout-graceful-shutdown", "20"]
