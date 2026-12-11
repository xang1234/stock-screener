# Hermes Assistant Integration

StockScreenClaude now uses Hermes as a **private assistant runtime** behind the backend. The browser never calls Hermes directly. The backend owns auth, transcript persistence, SSE normalization, and watchlist confirmation flows.

The integration has three parts:

- Backend proxy: `/api/v1/assistant/*`
- Authenticated MCP data plane: `/mcp`
- Hermes skills: `integrations/hermes/skills/market-copilot/`

## Deployment posture

- Supported database: PostgreSQL
- Supported app posture: single-tenant server deployment
- Supported assistant posture: Hermes runs on the same host or Docker network as the backend
- Not supported: browser-direct Hermes access, desktop-mode Hermes wiring, repo/file/shell access in the product assistant path

## Backend configuration

In `backend/.env` or your Docker env source, keep these explicit:

```dotenv
DATABASE_URL=postgresql://user:password@localhost/stockscanner
SERVER_AUTH_PASSWORD=replace-me
MCP_API_KEY=replace-me
HERMES_API_BASE=http://127.0.0.1:8642/v1
HERMES_API_KEY=replace-me
HERMES_MODEL=hermes-agent
HERMES_REQUEST_TIMEOUT_SECONDS=120
MCP_SERVER_NAME=stockscreen-market-copilot
MCP_WATCHLIST_WRITES_ENABLED=false
MCP_HTTP_ENABLED=true
```

`MCP_WATCHLIST_WRITES_ENABLED=false` remains the safe default. The product assistant does not mutate watchlists directly; confirmed watchlist writes still go through the app backend.

## Hermes configuration

Hermes should call the backend’s authenticated HTTP MCP transport, not the old stdio-only path. A sample config template is included at [config.yaml.example](config.yaml.example).

Important points:

- Keep Hermes private on the Docker network or localhost.
- Configure Hermes to call `http://backend:8000/mcp/` in Docker or `http://127.0.0.1:8000/mcp/` locally.
- Authenticate with the scoped `MCP_API_KEY` as `Authorization: Bearer <MCP_API_KEY>`. That key unlocks `/mcp` only, never `/api/v1/*`. Do not put `SERVER_AUTH_PASSWORD` or an `x-server-auth` header in Hermes' `config.yaml`.
- Lock the API-server toolsets with `platform_toolsets.api_server: [web, skills, mcp-stockscreen_market]`. The product assistant gets web research, skills, and the StockScreen MCP server, and no `terminal`, `file`, `code_execution`, `browser`, `cronjob`, or `delegation` tools. Naming `mcp-stockscreen_market` makes the list an MCP allowlist on Hermes builds containing upstream commit `db8d8e1` (older builds still load `stockscreen_market`, but do not isolate extra MCP servers).
- Leave out `tools.include`. Hermes discovers every tool the server exposes (all 21 below), so the config cannot drift from the server. `watchlist_add` stays gated server-side by `MCP_WATCHLIST_WRITES_ENABLED`.
- Set `tools.resources: true` so Hermes can read `stockscreen://copilot/guide`, `stockscreen://copilot/fields`, and `stockscreen://copilot/strategy-profiles`. `tools.prompts` stays `false`.
- Register the external skills directory so Hermes can load `market-copilot`.

For local development, prefer the repo helper instead of hand-editing `~/.hermes`:

```bash
bash scripts/run_local_hermes_gateway.sh
```

That script:

- sources the repo `.env` and `backend/.env`
- runs Hermes with `HERMES_HOME=data/hermes`
- generates `data/hermes/config.yaml` with the local MCP URL `http://127.0.0.1:8000/mcp/`
- sends `MCP_API_KEY` as the MCP bearer token. It refuses to start without one unless `SERVER_AUTH_ENABLED=false`, in which case it writes no `headers:` block
- writes `web.backend` from `HERMES_WEB_BACKEND` when it is set, as the Docker helper does
- starts the OpenAI-compatible Hermes API on `http://127.0.0.1:8642/v1`

## Docker Compose

For Docker-first local or server runs, prefer the repo helper:

```bash
cp .env.docker.example .env.docker
# edit .env.docker and set at least SERVER_AUTH_PASSWORD, MCP_API_KEY, and your provider keys
bash scripts/start_docker_assistant_stack.sh .env.docker
```

That script:

- uses `.env.docker` instead of the root `.env`, so local `HERMES_API_BASE=http://127.0.0.1:8642/v1` values do not leak into the backend container
- writes `data/hermes/config.yaml` with Docker MCP access at `http://backend:8000/mcp/`, authenticated with `MCP_API_KEY` (the script fails when it is unset)
- writes `data/hermes/.env` with the resolved inference provider; compose passes the provider and web-search keys straight into the container
- starts `postgres`, `redis`, `backend`, `frontend`, and `hermes` under the `assistant` profile

The service is internal-only:

- no browser-facing Hermes port is published
- backend uses `HERMES_API_BASE=http://hermes:8642/v1`
- Hermes state lives under `data/hermes/`
- the Hermes image defaults to `nousresearch/hermes-agent:v1.0.0`. Override it with `HERMES_IMAGE` in `.env.docker`
- the Hermes image is pinned to `linux/amd64` by default because the upstream image is not currently multi-arch

Manual equivalent:

```bash
docker compose --env-file .env.docker --profile assistant up -d postgres redis backend frontend hermes
```

### Passing LLM keys to Hermes

For Docker runs, put Hermes' own inference keys in `.env.docker`. Compose passes them into the `hermes` container directly. The helper does not copy them into `data/hermes/.env`, so a changed key takes effect on the next `docker compose up`. Installs set up before this change still have keys in that file; rerun the helper once to remove them.

Use at least one of:

- `MINIMAX_API_KEY`
- `ZAI_API_KEY` or `GLM_API_KEY`
- `OPENROUTER_API_KEY`
- `OPENAI_API_KEY` together with `OPENAI_BASE_URL` for a custom OpenAI-compatible endpoint

Optional:

- `HERMES_INFERENCE_PROVIDER=minimax|zai|openrouter|custom` to force provider selection instead of auto-detecting from the available keys
- `HERMES_DEFAULT_MODEL=...` to override the model written into Hermes `config.yaml`

When no override is set, the repo helpers now write a sane default model for the chosen provider:

- `minimax` -> `MiniMax-M2.7`
- `zai` -> `glm-4.5-flash`
- `openrouter` -> `anthropic/claude-sonnet-4`
- `custom` -> `gpt-4o-mini`

If Hermes logs the large interactive ASCII banner and then exits, it is not running the gateway. The Docker assistant path should now start `hermes gateway`, not the interactive CLI.

## Assistant runtime contract

The backend proxy sends Hermes a system prompt that tells it to:

- use StockScreenClaude MCP tools first for scans, themes, breadth, watchlists, and symbol posture
- use broader web research only when internal data is missing or stale
- separate internal signals from external web/news context
- mention freshness caveats explicitly
- stay in research-assistant mode and avoid certainty language

The frontend assistant lives at `/chatbot` for v1, but the UI is labeled **Assistant** and also appears as a global popup drawer.

## Included MCP tools

The current deterministic MCP surface is:

- `market_overview`
- `compare_feature_runs`
- `find_candidates` (optional `preset` and `profile`)
- `find_setups`
- `list_presets`
- `explain_symbol`
- `list_watchlists`
- `watchlist_snapshot`
- `theme_state`
- `task_status`
- `watchlist_add`
- `group_rankings` (optional `market`)
- `search_stocks`
- `stock_lookup`
- `stock_snapshot`
- `breadth_snapshot`
- `daily_digest` (optional `profile`)
- `market_calendar_status`
- `earnings_lookup`
- `rs_line_summary`
- `options_analytics`

Every tool returns the same top-level envelope:

- `summary`
- `facts`
- `citations`
- `freshness`
- `next_actions`

The server also serves MCP resources (`stockscreen://copilot/guide`, `stockscreen://copilot/fields`,
`stockscreen://copilot/strategy-profiles`) and prompts (`daily_market_brief`, `watchlist_audit`,
`stock_deep_dive`, `candidate_hunt`). See [docs/MCP_INTEGRATION.md](../../docs/MCP_INTEGRATION.md#resources).
Hermes reads the resources (`tools.resources: true`) but not the prompts (`tools.prompts: false`).

## Manual smoke checks

Local backend + Hermes:

```bash
cd backend
PYTHONPATH="$PWD" ./venv/bin/python -m uvicorn app.main:app --reload
bash ../scripts/run_local_hermes_gateway.sh
curl -s -H "x-server-auth: $SERVER_AUTH_PASSWORD" http://127.0.0.1:8000/api/v1/assistant/health
```

MCP transport:

```bash
curl -s \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $MCP_API_KEY" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' \
  http://127.0.0.1:8000/mcp/
```

Full app:

- sign in through the normal server login
- open `/chatbot`
- ask for a scan/theme/breadth summary
- confirm the answer shows citations and tool activity
- open the global assistant drawer from a non-chat route
- test the watchlist preview flow from the latest assistant answer

## Docker-first startup order

If you want backend and Hermes both under Docker Compose:

1. Copy the Docker env file:
   `cp .env.docker.example .env.docker`
2. Set at least:
   `SERVER_AUTH_PASSWORD`, `MCP_API_KEY`, one Hermes inference key such as `MINIMAX_API_KEY`, and optional `TAVILY_API_KEY` / `SERPER_API_KEY` / `FIRECRAWL_API_KEY`
3. Start the stack:
   `bash scripts/start_docker_assistant_stack.sh .env.docker`
4. Verify:
   `docker compose --env-file .env.docker --profile assistant ps`
5. Open:
   `http://localhost/chatbot`

## Compose smoke check

To validate the Docker assistant profile end to end with fixture values:

```bash
bash scripts/run_docker_assistant_compose_smoke.sh
```

It will:

- generate a temporary Docker env file
- boot `postgres`, `redis`, `backend`, `frontend`, and `hermes`
- wait for frontend and assistant health through the real reverse-proxy path
- verify Hermes has both `/opt/data/config.yaml` and `/opt/data/.env`
- verify `config.yaml` has `platform_toolsets:` and the `MCP_API_KEY` bearer header, and contains no `x-server-auth` header or server password
- log in through `/api/v1/auth/login`
- create an assistant conversation through `/api/v1/assistant/conversations`
- tear the stack down on exit
