# Chapter 13 — Deployment

> **Where we are:** the system runs locally, the tests are green, and you can debug any class of failure (chapters 10–12).
>
> **Where we're going by the end of this chapter:** how to package and deploy TradingAgents — Docker, env wiring, secrets, persistent state, observability — and the operational considerations that don't matter on day one but matter on day thirty.

This chapter is short by design. TradingAgents is a CLI / library, not a long-running web service, so "deployment" is mostly about reproducible execution environments, not load balancers or auto-scaling.

## 13.1 The deployment shapes

There are three sensible ways to run TradingAgents in something resembling production:

| Shape | When | Tradeoffs |
|---|---|---|
| **Local CLI in a venv** | Personal use, research, prompt iteration | No isolation, host-Python pollution |
| **Docker container, on-demand** | Scheduled runs, CI artifacts, multi-user shared box | Reproducible env, slight cold-start cost |
| **Docker container behind a thin scheduler** | Cron-style nightly runs across N tickers | Adds ops surface; consider before going here |

What you almost certainly should *not* do day one:
- A long-running HTTP service. The system is request/response with each `propagate(...)` taking 5–10 minutes — that's not a web shape.
- Kubernetes. Single-process Python, no horizontal scaling story; k8s adds cost without benefit until you're orchestrating many concurrent runs.
- A queue (Celery / Sidekiq) for one user. Justified only if you have many concurrent runs to schedule.

Start with the venv. Move to Docker when you want reproducibility. Add a scheduler only after you're running >10 tickers a day.

## 13.2 Packaging

The package is configured in `pyproject.toml`. After `pip install .`, two things are installed:

- The `tradingagents` Python package (importable).
- The `tradingagents` CLI script (entry point).

The `pyproject.toml` declares Python `>=3.10` and pins LangChain ecosystem versions tightly. Looser pins risk LangChain's churn breaking the structured-output paths.

For wheels (no source build at install time):

```bash
pip install build
python -m build           # produces dist/tradingagents-X.Y.Z-py3-none-any.whl
pip install dist/tradingagents-*.whl
```

This is what the Docker image does internally.

## 13.3 The Docker image

[Dockerfile](../../Dockerfile) at the repo root, multi-stage:

```dockerfile
FROM python:3.12-slim AS builder
ENV PYTHONDONTWRITEBYTECODE=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
COPY . .
RUN pip install --no-cache-dir .

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN useradd --create-home appuser
USER appuser
WORKDIR /home/appuser/app
COPY --from=builder --chown=appuser:appuser /build .
ENTRYPOINT ["tradingagents"]
```

Why these choices:

- **Two stages.** The builder downloads pip cache and compiles wheels; the runtime image only carries the venv. Smaller, faster pulls.
- **Non-root user.** `appuser` owns `/home/appuser` so the bind-mounted volume can be written to without permission issues.
- **`PYTHONUNBUFFERED=1`.** CLI output is interactive; without unbuffered I/O, you'd see the run sit silently and dump output at the end.
- **Entry point is `tradingagents`.** `docker run myimage analyze` becomes the user-facing command.

Build:

```bash
docker build -t tradingagents:latest .
```

Run interactively:

```bash
docker run --rm -it --env-file .env -v ta_data:/home/appuser/.tradingagents tradingagents:latest analyze
```

The `-it` flags matter — the CLI is interactive and Rich rendering needs a TTY.

## 13.4 Compose

The `docker-compose.yml` ships two services and a volume:

```yaml
services:
  tradingagents:
    build: .
    env_file:
      - .env
    volumes:
      - tradingagents_data:/home/appuser/.tradingagents
    tty: true
    stdin_open: true

  ollama:
    image: ollama/ollama:latest
    volumes:
      - ollama_data:/root/.ollama
    profiles:
      - ollama

  tradingagents-ollama:
    build: .
    env_file:
      - .env
    environment:
      - LLM_PROVIDER=ollama
    volumes:
      - tradingagents_data:/home/appuser/.tradingagents
    depends_on:
      - ollama
    tty: true
    stdin_open: true
    profiles:
      - ollama

volumes:
  tradingagents_data:
  ollama_data:
```

Two things to notice:

- **`tradingagents_data` named volume.** Mounted at `/home/appuser/.tradingagents` so logs, cache, checkpoints, and the memory log persist across container runs. **Without this, every run starts cold** — no past_context, no checkpoints, no decision history. This is the most important deployment detail.
- **`ollama` profile.** The Ollama sidecar is opt-in via `--profile ollama`. Use this when you want a fully local stack:

  ```bash
  docker compose --profile ollama run --rm tradingagents-ollama analyze
  ```

  The Ollama service exposes the local LLM on its own volume; the TradingAgents container talks to it over the compose network.

Default invocation:

```bash
docker compose run --rm tradingagents
```

## 13.5 Secrets

Secrets are passed via `env_file: .env`. Two important properties:

- **The `.env` file is not committed.** `.env.example` is the template; `.env` is gitignored.
- **Compose loads it at runtime, into the container's env.** Not baked into the image. Rotating a key means editing `.env` and re-running, not rebuilding.

For a real production deployment, swap `.env` for your secret manager:

| Platform | Mechanism |
|---|---|
| AWS | Secrets Manager → environment via task definition |
| GCP | Secret Manager → environment via Cloud Run env-var binding |
| Kubernetes | Secret resource → `envFrom` in deployment spec |
| Vault | `vault agent` template + restart |

The shape of "every API key is an env var" matches all of these one-to-one. Don't refactor the secret-loading layer for production — keep `.env` for local, inject env vars by whatever platform-native mechanism for prod.

**Things to never do:**
- Pass secrets as `--build-arg`. They get baked into image layers.
- Put secrets in `docker-compose.yml`. Use `env_file` or `environment` references, not literal values.
- Log secrets. The CLI never echoes API keys; keep it that way.

## 13.6 Persistent state — what survives, what doesn't

Inside the volume `/home/appuser/.tradingagents/`:

| Path | Survives container restart? | Should you back it up? |
|---|---|---|
| `logs/<TICKER>/.../full_states_log_<DATE>.json` | Yes (volume) | Yes — your only audit trail |
| `cache/checkpoints/<TICKER>.db` | Yes (volume) | No — stale on success, ephemeral by design |
| `memory/trading_memory.md` | Yes (volume) | **Yes — the system's learned context** |

The memory log is the single most important file to back up. Without it, every new run starts cold; with it, you keep the Reflexion-style learning loop intact across container rebuilds. A nightly `cp ~/.tradingagents/memory/trading_memory.md s3://your-bucket/backup/` is sufficient.

If you're running across multiple machines, the memory log becomes a coordination problem (you want "what NVDA decided yesterday" on machine B even if the run was on machine A). Options:

- **Single shared volume** (NFS, EFS, GCS Fuse). Simple. Watch for write contention if two containers run simultaneously — the atomic-write pattern handles single-writer cases but not multi-writer.
- **Periodic sync to/from object storage.** One container is the writer; others read.
- **Database-backed memory.** Future work — see chapter 14.

## 13.7 Resource sizing

Per `propagate(...)`:

- **CPU.** Modest. The Python process is mostly waiting on the LLM. 1 vCPU is fine.
- **Memory.** ~500 MB peak. Pandas dataframes are the largest objects. 1 GB container limit comfortably covers it.
- **Disk.** Each run writes ~1–5 MB of JSON state log. Memory log grows ~1 KB per resolved entry. Checkpoints ~100 KB per active run.
- **Network.** Egress to the LLM provider is the dominant cost. ~1–10 MB per run depending on prompt size.

If you're running 100 tickers a day:
- 100 × 5 MB = 500 MB/day of state logs. Rotate with logrotate or a periodic cleanup script.
- Memory log: 100 × 1 KB = 100 KB/day. Negligible. Set `memory_log_max_entries` to 1000 if you want a cap.

## 13.8 Observability

The system writes structured Python logs via `logging`. By default, `INFO` level goes to stderr.

For production, route logs to something queryable:

```python
import logging, json

class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "ts": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        })

logging.basicConfig(handlers=[handler_with_JsonFormatter])
```

Then ship to Datadog / CloudWatch / your aggregator of choice.

What to alert on:

| Signal | Why |
|---|---|
| `WARNING` count from `tradingagents.agents.utils.structured` | Structured-output fallbacks indicate a provider degradation |
| `WARNING` "Could not resolve outcome" | Memory log entries piling up un-resolved — vendor or network issue |
| `propagate()` runtime > 30 minutes | Tool loop runaway or provider hang |
| Per-day spend on the LLM provider exceeds budget | Either tool loop runaway, or prompt length exploded |

There's no built-in metrics emitter today; if you want Prometheus / OpenTelemetry, that's an integration point — wrap `graph.invoke(...)` and emit a span per node from the stream events. Chapter 14 discusses this as future work.

## 13.9 Scheduling

Three sensible patterns:

### A. Cron in a long-running container

```cron
0 6 * * 1-5 docker compose run --rm tradingagents analyze --ticker NVDA --date $(date -I)
```

(Note: the CLI is interactive today; you'd add a `--ticker` and `--date` flag pair that bypasses the prompts. Worth adding for non-interactive use.)

### B. CI-as-cron

GitHub Actions / GitLab CI scheduled workflows. The action runs the Docker image with secrets injected from the platform's secret store. Outputs go to artefact storage.

### C. A real scheduler (Airflow, Dagster, Argo Workflows)

Justified once you're running:
- Multiple tickers in parallel.
- Run-dependencies (e.g. portfolio aggregator job that consumes per-ticker outputs).
- Per-run retry policies that vary by failure mode.

Don't reach for this until you're past 20 tickers/day.

## 13.10 Multi-tenant considerations

If multiple users share an instance:

- **Memory log isolation.** `TRADINGAGENTS_MEMORY_LOG_PATH` per user — each user's reflections shouldn't bleed into another's prompts.
- **Cost attribution.** Run logs include the model used and (for LLM gateway) the user header. Aggregate by user externally.
- **Rate limiting.** You're sharing API keys; one user's runaway can exhaust the team quota. Per-user `propagate(...)` rate caps are not built in — add at the calling layer.

## 13.11 CI

A minimal CI on PR:

```yaml
# .github/workflows/ci.yml
name: ci
on: [pull_request, push]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install -e .
      - run: pytest -q
```

No secrets needed — `conftest.py` sets dummy env vars for every provider, and no test hits a real API.

For nightly smoke (real provider, opt-in):

```yaml
  smoke-openai:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install -e .
      - run: python scripts/smoke_structured_output.py openai
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

Run nightly, not on every PR — saves cost.

## 13.12 Upgrading

Two things drift fastest:

1. **LangChain.** Minor versions occasionally break `with_structured_output` for one provider. Pin the working version; upgrade deliberately and re-run smoke for every provider before merging.
2. **yfinance.** Yahoo's HTML/JSON layout changes occasionally; yfinance breaks until they patch. Have an Alpha Vantage fallback configured in production (`data_vendors.X = "yfinance,alpha_vantage"`).

Other dependencies are relatively stable.

## 13.13 What's next

You can run, test, debug, and deploy. The system as it stands today is a complete artefact. But every chapter has been hinting at things we'd do differently with more time. Chapter 14 is the future-work catalogue.

Turn to [14_future_plans.md](14_future_plans.md).

## Learn more

- **`pyproject.toml`** spec — what each `[project.*]` section controls.
- **Multi-stage Docker builds** — official Docker docs on the pattern this image uses.
- **`logrotate`** — for state-log rotation.
- **Twelve-Factor App** (config / logs / processes sections especially) — the framing this chapter is implicitly using.
