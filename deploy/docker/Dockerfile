FROM python:3.11-slim

# DIGITERRA_PROFILE=server turns on identity, CSRF, and rate limits. With no
# DIGITERRA_TRUSTED_PROXIES or DIGITERRA_SHARED_SECRET set, every request except
# /health and static files is refused with 401; see deploy/README.md.
# Writable XDG dirs for non-root user (defaults like /nonexistent break startup when libs try to create cache).
ARG WORK_DIR=/app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DIGITERRA_HOST=0.0.0.0 \
    DIGITERRA_PORT=5000 \
    URL_PREFIX=digiterra \
    DIGITERRA_PROFILE=server \
    XDG_DATA_HOME=${WORK_DIR} \
    XDG_CACHE_HOME=${WORK_DIR}

RUN addgroup --system app && adduser --system --ingroup app app

WORKDIR ${WORK_DIR}

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN chown -R app:app .
USER app

EXPOSE 5000

# waitress runs one process, which session state and trained models in process
# memory need. Eight threads let an open progress stream coexist with other requests.
# waitress reads a request in its input loop and gives a thread only to a complete
# request, so a connection that sends its request slowly does not occupy a thread.
# Such a connection still counts toward --connection-limit, so a reverse proxy that
# buffers requests remains the recommended front (see deploy/README.md).
# waitress removes X-Forwarded-For and X-Forwarded-Host unless told otherwise.
# --no-clear-untrusted-proxy-headers keeps them. The application reads the two
# headers only from an address listed in DIGITERRA_TRUSTED_PROXIES.
# Listen on 0.0.0.0 to accept connections from outside the container.
CMD ["waitress-serve", "--listen=0.0.0.0:5000", "--threads=8", "--connection-limit=1000", "--channel-timeout=60", "--no-clear-untrusted-proxy-headers", "app:app"]
