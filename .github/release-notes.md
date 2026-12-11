# Stock Scanner v2.0.0

Stock Scanner v2.0.0 collects 377 pull requests merged since v1.6.0. It moves theme discovery onto an evidence-backed Economic Taxonomy, adds the Social Signal Queue, a forward-return scoreboard, a no-install MCP server, watchlist scans and a factor-attribution card, and redesigns the frontend for phones. It also cuts CPU, memory and storage use across scans, caching and the database, and fixes data and reliability bugs across the multi-market pipeline.

## Breaking changes

- **Removed API routes:** the technical and digest routers are gone (#655).
- **Removed Celery tasks and settings:** unreachable tasks and settings that nothing read were removed (#656, #657).
- **Legacy themes are read-only:** while the Economic Taxonomy is the theme authority, legacy theme reads and writes return 409, including `POST /api/v1/themes/pipeline/run`. The 409 response names `/api/v1/economic-themes`, the economic read endpoint.
- **One RS formula:** balanced horizon percentile v2 is the only relative-strength formula (#667).
- **Older databases are refused:** databases created before Alembic must be upgraded first (#649).
- **New `redis-cache` service:** Docker deployments need it. With `REDIS_CACHE_HOST` unset, one Redis serves both roles.

## Major changes

### Economic Taxonomy theme detection
- Themes come from an economic taxonomy grounded in prepared article, image and social evidence, replacing free-form legacy themes (#363, #373, #550–#561).
- Theme developments, snapshots and Social baskets read only economic evidence. Legacy theme reads and writes are refused while the economic taxonomy is the authority.
- Reversible theme grouping, retirement of stale provisional themes, merge and plural handling, specific-facet naming, and a rerunnable tool to apply reviewed taxonomy operations (#364, #822–#836).
- A benchmark gate bound to the deployed policy versions, guarded garbage collection and a storage-prune CLI (#776, #789, #804, #864–#871).

### Social Signal Queue
- A new Social signals tab: posts are collected, screened for no-signal content before any LLM call, and extracted into labeled claims with kind and stance (#362, #600, #601, #607).
- Extraction defaults to `opencode-go/deepseek-v4-flash` (needs `OPENCODE_GO_API_KEY`). Claude Haiku through the Anthropic SDK and Ollama are available by selecting an `anthropic/*` or Ollama model (#383, #717).
- A Social 7D column in scan results, coverage-gap publishing, an evidence drawer, and budget-aware xui reads (#720, #722, #640, #844).

### Scoreboard, backtests and factor attribution
- A forward-return scoreboard records each preset screen's new matches and scores them 5, 20 and 60 sessions later against the market benchmark, including a risk-adjusted alpha column (#729, #730, #742, #805, #812).
- Minervini scan picks replay point-in-time as a Backtest source, grouped by stage, setup, extension and market state (#705, #707, #770).
- Calendar-time Fama-French factor attribution in the live app and on the static site for US, JP and HK (#779, #781, #788, #794, #800).

### stockscreen-mcp
- `uvx stockscreen-mcp` serves the published daily data to Claude, Cursor, VS Code or any MCP client, with no API keys and no server, plus a terminal `screen` command with TradingView export (#585, #728).
- Search, compare, presets, a field dictionary, `what_changed` between archived sessions, `screen_track_record`, `audit_stocks`, and Streamable HTTP serving with a scoped `MCP_API_KEY` (#699–#739, #853–#862). Current package version: 0.5.0.

### Watchlist scans
- Scan a saved watchlist, import TradingView exports, and include a watchlist in the daily scan (#680, #683, #687).

### Mobile-ready frontend
- Shared design tokens, a mobile app shell, stock card lists on phones, skeleton loading, tinted score cells and self-hosted fonts (#571–#579).
- Pre-rendered stock and screen pages on the static site for search engines (#604).

### Operations page
- Tabs for jobs, market coverage, pipeline chain claims and theme source health; confirmations before Run or Cancel; warnings when a queue has no responding worker or a refresh is stuck (#592–#643, #741).

### Performance and resource use
- Scans compute across processes and persist each chunk while the next one computes (#390, #694).
- Redis price frames are compressed (SSCF2), trimmed to the requested window, and stored in a dedicated non-persistent `redis-cache` service. The broker Redis now keeps only coordination state (#443, #875, #879, #883–#885).
- `stock_prices` is keyed by `(symbol, date)`. Feature-store payloads are deduplicated and compacted, retention was added, and redundant indexes were dropped (#868–#873).
- Faster Setup Engine detectors, breadth, Market RS and patterns; ML embeddings isolated from the API; scoped Celery worker profiles; less idle UI polling (#849, #850, #874–#881).
- Faster live and static dashboard loading: no request waterfalls, deferred bundles and SVG sparklines (#573, #582, #838, #842).

### Static site
- Each market publishes independently through a stateless publisher, with coherent data generations, resumable price checkpoints, a visible last-good fallback, and a per-market freshness chip (#540–#563).
- Every published session is archived per market (#738).

## Minor changes

- Sector and IBD stock matrix on the live and static Group pages (#365).
- CFTC COT positioning on the Daily pages (#368).
- IBD group gaps filled from the classifier, with schedules split by market (#367, #369).
- Company exposure map research, US verify-only shadow mode, disabled by default (#384).
- Market-cycle state machine, breadth participation, index divergence and follow-through-day quality, plus 20/50-day shares and trend-template entries after an FTD (#769, #771, #773).
- Stock pages show beat/miss and post-earnings drift from stored earnings (#689).
- Young stocks are rated on the RS horizons they have. Balanced horizon percentile v2 is now the only RS formula (#667, #668).
- Last-published scan data can be served while a fresh scan builds (#533, #534).
- A Server-Timing header reports request and database time (#581).
- A one-command Docker install (`scripts/quickstart.sh`) that CI runs before every release (#580).
- Hash-locked backend dependencies in Docker images (#725).
- A weekly cleanup of delisted symbols' cache and old telemetry (#618).
- Large removal of unreachable code, routes, tasks, settings, scripts and tests, about 65k lines (#649–#666).

## Bug fixes

### Prices and cache
- Repaired missing latest sessions from Yahoo quotes for US, JP, TW, SG, MY, AU, DE and CA, including builds that cross 00:00 UTC (#408, #433, #461, #486, #518).
- Freshness is judged by each symbol's own market calendar. Fetch metadata is stamped only after the database write commits (#436, #448, #450).
- Replaced pickle with data-only Redis payloads (#453).
- Hardened circuit breakers, leases, benchmark locks and UTC timestamps (#744, #752, #754, #756).
- Partial-bar markers, warmup heartbeats and prior-volume cache entries are now correct when `redis-cache` restarts (#883–#885).

### Scanner and screening
- Manual scans stay cache-only and are refused when the market benchmark is stale (#454, #458).
- 52-week high/low are computed over the newest 252 bars. ATR uses Wilder smoothing (#435, #749).
- Fixed Wave 1 scoring, alignment, EPS rating and Market RS (#846).
- Fully scored stocks rank ahead of IPO-only rows (#716).
- ETFs and closed-end funds are no longer marked as common stock (#715).
- Fixed the time direction in the stage trend regression (#671).

### Markets and calendars
- Restored TW static exports and repaired missing HK sessions (#399).
- Unblocked CN static builds (#401, #543).
- Fixed the JP listing source (#535).
- Built IN from NSE when BSE is refused (#487).
- Filtered AU securitisation trusts (#488).
- Corrected TW 2025 and 2026 holiday sessions (#469, #736).

### Pipelines and workers
- The first-run bootstrap now brings up Options, COT, Social and the scanner on fresh installs (#392).
- Per-market daily pipeline claims, catch-up for a missed session slot, fenced commits from superseded lease holders, and recovery after worker loss (#398, #603, #718, #845, #848).

### Security
- The session secret is generated and persisted instead of derived from the password (#768).
- nginx security headers (#758).
- Hermes toolsets and MCP authentication are locked down (#861).

## Deployment

Release images are published to GHCR under the `v2.0.0` tag:

- `ghcr.io/<owner>/stockscreenclaude-backend:v2.0.0`
- `ghcr.io/<owner>/stockscreenclaude-frontend:v2.0.0`

Update your checkout to `v2.0.0` first (`git fetch --tags && git checkout v2.0.0`), because the compose files that define `redis-cache` come from it. Then set `APP_IMAGE_TAG=v2.0.0`, pull the images, and recreate the services with your normal Docker Compose command, or run `APP_IMAGE_TAG=v2.0.0 scripts/quickstart.sh`. Quickstart otherwise picks the image tag from the checkout and overwrites `APP_IMAGE_TAG` in `.env.docker`.

## Upgrade notes

- **Migrations:** apply them through revision `0087`. Revision `0087` makes `(symbol, date)` the `stock_prices` primary key. It holds an exclusive lock on `stock_prices` while it runs, about 15 s per 12M rows on PostgreSQL 16. Databases created before Alembic are refused (#649).
- **New `redis-cache` service:** it is created by `docker compose up`. It has no persistence, and at `REDIS_CACHE_MAXMEMORY` (default `1gb`) it evicts only keys that have a TTL.
  - The old cache keys stay in the broker Redis's DB 2 until their 7-day TTL ends.
  - The first automatic price refresh per market refetches every symbol, because the new cache starts empty.
  - See the Redis caching section of `CLAUDE.md` before freeing the old keys early.
- **`WEB_CONCURRENCY` now defaults to 2.**
- **Session secret:** set `SERVER_AUTH_SESSION_SECRET`, or let the app generate and persist one. Existing sign-in sessions may need to sign in again.
- **New optional settings:**
  - `OPENCODE_GO_API_KEY` for the default Social extraction model, or `ANTHROPIC_API_KEY` when an `anthropic/*` model is selected.
  - `OLLAMA_API_KEY` and `OLLAMA_API_BASE`.
  - `MCP_API_KEY` for `/mcp`, required by the Hermes assistant stack.
  - `ADMIN_PRINCIPAL_ID` for Economic Taxonomy publication audit.
  - `EXPOSURE_RESEARCH_MODE`, which stays `disabled` by default.
- **Removed routes and tasks:** the uncalled technical and digest routers, plus the Celery tasks and settings that nothing read, were removed (#655–#657).

**Full changelog:** https://github.com/xang1234/stock-screener/compare/v1.6.0...v2.0.0
