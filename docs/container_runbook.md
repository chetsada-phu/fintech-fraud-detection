# Container runbook

The image holds the code and dependencies, not data or a model.

Build the model first (see the README), then:

```bash
docker build --tag fintech-fraud-demo:local .
```

```bash
docker run --rm --publish 8000:8000 \
  --mount type=bind,src="$(pwd)/models/ieee_serving",dst=/app/models/ieee_serving,readonly \
  fintech-fraud-demo:local
```

```bash
curl --fail http://127.0.0.1:8000/healthz
```

The process runs as UID and GID 10001 and writes nothing. The demo page is at
`http://127.0.0.1:8000/analyst-demo`. There is no authentication, so do not
expose the port beyond your machine.

## Checked

On 2026-12-23, with Docker 29.7.2, Engine 29.5.2 and Colima 0.10.3 on Apple
silicon, the image built, started with the real model mounted read-only, and
answered `/healthz`, `/analyst-demo` and `/scored-decisions`. This is one local
run, not a load test or a deployment.
