# Deployment

Docker and Kubernetes (Helm) assets for running DiGiTerra as a web app in a container.

## Docker

Build the image:

```bash
docker build -f deploy/docker/Dockerfile -t digiterra:local .
```

Run the container:

```bash
docker run --rm -p 5000:5000 digiterra:local
```

The image sets `DIGITERRA_PROFILE=server`. Identity, CSRF, and rate limits are on, and every request except `/health` and static files is refused with 401 until an identity source is configured (see "Sign-in" below). For a trial on one computer, the desktop profile turns those controls off:

```bash
docker run --rm -p 127.0.0.1:5000:5000 -e DIGITERRA_PROFILE=desktop digiterra:local
```

The app answers at `http://localhost:5000`. The image sets `URL_PREFIX=digiterra`, and the app also answers at `http://localhost:5000/digiterra/`. Both the root and the prefixed routes serve the page, and health checks and reverse proxies can use either.

The Dockerfile `CMD` starts waitress on port 5000 with one process and eight threads.

## Kubernetes with Helm

The chart in `deploy/helm/digiterra` needs `kubectl` configured for the cluster and `helm` installed.

No public image is published. Build the image with the Dockerfile above, push it to a registry the cluster can pull from, and pass that repository at install time. `image.repository` in `values.yaml` is empty, and with the value empty the pod image name is `:latest`, which no registry serves.

```bash
helm install digiterra deploy/helm/digiterra \
  --set image.repository=registry.example.com/digiterra \
  --set image.tag=latest
```

### Sign-in

DiGiTerra has no login page. In the server profile it accepts the user name that a single sign-on proxy puts in a header, and only from the proxy addresses listed in `DIGITERRA_TRUSTED_PROXIES`:

```bash
helm upgrade --install digiterra deploy/helm/digiterra \
  --set image.repository=registry.example.com/digiterra \
  --set env.DIGITERRA_TRUSTED_PROXIES=10.0.0.0/8 \
  --set env.DIGITERRA_AUTH_HEADER=X-Forwarded-User
```

Secrets go in a Kubernetes Secret named by `existingSecret`, not in `values.yaml`:

```bash
kubectl create secret generic digiterra-secrets \
  --from-literal=DIGITERRA_BUNDLE_KEY="$(openssl rand -hex 32)"
helm upgrade --install digiterra deploy/helm/digiterra \
  --set image.repository=registry.example.com/digiterra \
  --set existingSecret=digiterra-secrets
```

`DIGITERRA_BUNDLE_KEY` signs exported model bundles. Without it the app writes a key file to its data directory, and that key changes on each restart unless persistence is on. Bundles exported before a restart then no longer verify. `DIGITERRA_SHARED_SECRET` in the same Secret accepts a request whose `X-DiGiTerra-Token` header has the same value, for a deployment without a proxy. The liveness and readiness probes use `/health`, which needs no identity.

`DIGITERRA_SESSION_KEY` in the same Secret signs the session cookie and the CSRF token. Without it the app writes a key file to its data directory, and sessions end at a restart unless persistence is on.

`DIGITERRA_ALLOWED_HOSTS` lists the host names of the deployment, for example `--set env.DIGITERRA_ALLOWED_HOSTS=digiterra.example.com`. Without it the server answers to every `Host` header, and a redirect takes its host from that header.

For the rate limit to count each client behind the proxy, the proxy address must be in `DIGITERRA_TRUSTED_PROXIES`. The server then reads the client address from the last entry of `X-Forwarded-For`. The Dockerfile `CMD` starts waitress with `--no-clear-untrusted-proxy-headers`, because waitress removes that header and `X-Forwarded-Host` by default. A start command written by hand needs the same option.

### Reverse proxy

The container is meant to run behind a reverse proxy. waitress reads a request in its input loop and gives a thread only to a complete request. A connection that sends its request slowly does not occupy one of the eight threads. Such a connection still counts toward `--connection-limit` (1000 in the Dockerfile), and waitress closes a connection with no activity after `--channel-timeout` (60 seconds). A proxy that buffers the request and sets header and body time limits removes the remaining exposure. nginx and the nginx Ingress controller buffer requests by default. For nginx, the settings are `proxy_request_buffering on`, `client_header_timeout`, and `client_body_timeout`.

### Persistence

To keep uploads and generated visualizations across restarts:

```bash
helm upgrade --install digiterra deploy/helm/digiterra \
  --set image.repository=registry.example.com/digiterra \
  --set image.tag=latest \
  --set persistence.enabled=true \
  --set persistence.size=5Gi
```

Data is stored under `/data/DiGiTerra` in the container. The cluster must provision a `ReadWriteOnce` PVC, and the mounted volume must be writable by the `app` user.

### Ingress

To expose the app through an Ingress:

```bash
helm upgrade --install digiterra deploy/helm/digiterra \
  --set image.repository=registry.example.com/digiterra \
  --set image.tag=latest \
  --set ingress.enabled=true \
  --set ingress.className=nginx \
  --set "ingress.hosts[0].host=digiterra.example.com" \
  --set "ingress.hosts[0].paths[0].path=/" \
  --set "ingress.hosts[0].paths[0].pathType=Prefix"
```

`ingress.className` and `ingress.hosts` match the cluster's controller (nginx, traefik, and so on). TLS is set through `ingress.tls` and `ingress.annotations`, for example for cert-manager.

### Chart values

`deploy/helm/digiterra/values.yaml` defines:

- `replicaCount`: number of pods. Keep the default of 1. Sessions, trained models, and rate-limit counters are in process memory, and a second replica does not see the sessions of the first.
- `image.repository`, `image.tag`: image to run. The repository has no default.
- `service.port`: Service port and `containerPort` (default 5000). The Dockerfile `CMD` starts waitress on 5000, and a different value needs a matching change to the Dockerfile.
- `persistence.enabled`, `persistence.size`, `persistence.storageClassName`: PVC settings.
- `ingress.enabled`, `ingress.className`, `ingress.hosts`, `ingress.tls`: Ingress settings.
- `resources`: CPU and memory requests and limits (default request 500m and 2Gi, limit 2 CPUs and 4Gi).
- `existingSecret`: name of a Kubernetes Secret whose keys become environment variables.
- `env`: `DIGITERRA_PROFILE` (default `server`), `DIGITERRA_TRUSTED_PROXIES`, `DIGITERRA_AUTH_HEADER`, `DIGITERRA_ALLOWED_HOSTS`, `DIGITERRA_HOST`, `DIGITERRA_PORT`, and the upload limit variables.

## Production settings

- Workers: one waitress process, because session state is in process memory, with `--threads=8` to keep an open progress stream from delaying other requests. The thread count is the ceiling on concurrent requests, including open streams.
- HTTPS: a reverse proxy or an Ingress with TLS in front of the app.
- Secrets: none in the repository. `DIGITERRA_BUNDLE_KEY` and `DIGITERRA_SHARED_SECRET` come from a Kubernetes Secret (`existingSecret`) or the environment.
- Response headers: every response has Content-Security-Policy, X-Content-Type-Options, X-Frame-Options, Referrer-Policy, and Permissions-Policy, set in `core/security.py`.
- Logging: `LOG_LEVEL=INFO`, or `DEBUG` for troubleshooting. Logs go to stderr and, when the directory is writable, to `LOG_DIR` from `python_scripts/config.py`.
- Paths: `DIGITERRA_BASE_DIR`, `DIGITERRA_APP_SUPPORT_DIR`, `DIGITERRA_OUTPUT_DIR`, and `URL_PREFIX`. When `URL_PREFIX` is set, both `/` and `/<prefix>/` are served.
