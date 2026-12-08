# MCP Integration

> **No-install option:** [`stockscreen-mcp`](../stockscreen-mcp/) (`uvx stockscreen-mcp`) serves the published daily snapshot (screens, stock lookup, market health and breadth, group rankings) to any MCP client. It needs no running app. The server described below is the live app's own MCP server, which needs the full stack. It adds feature-run comparisons, watchlists, themes and task status.

StockScreenClaude exposes a [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server for AI copilot workflows. When connected to an MCP-capable agent (like [Hermes](https://hermes-agent.nousresearch.com/)), the agent can query market state, compare feature runs, inspect watchlists and themes, and prepare automated market briefs.

## Available Tools

The MCP server exposes 21 tools, 3 [resources](#resources) and 4 [prompts](#prompts):

| Tool | Description |
|------|-------------|
| `market_overview` | One market's latest run, its diff against that market's previous run, top candidates, US breadth, alerts and failed tasks; optional `market` |
| `compare_feature_runs` | Diff two published runs of one market (optional `market`), or two explicit runs |
| `find_candidates` | Query stocks with opinionated filters, optionally starting from a saved `preset` and a strategy `profile` (see [Screening with presets and profiles](#screening-with-presets-and-profiles)); a `market` argument pins that market's published run (see [Selecting a candidate market](#selecting-a-candidate-market)) |
| `find_setups` | Setup Engine setups in a published run: ready setups by default, filtered by pattern, early zone, extension, scores, distance to pivot, RS-line flags and squeeze; `market` fails closed as in `find_candidates` (see [`find_setups`](#find_setups)) |
| `list_presets` | The saved filter presets with the filters each one sets, and the strategy profiles with their minimums |
| `explain_symbol` | Why a stock is rated as it is (brief or full depth) |
| `list_watchlists` | Every watchlist with its id, item count and daily-scan flag |
| `watchlist_snapshot` | Rate one watchlist, each symbol in its own market's run |
| `theme_state` | Inspect theme rankings, momentum, and lifecycle |
| `task_status` | Check background job health and last execution times |
| `watchlist_add` | Add symbols to a watchlist (requires opt-in) |
| `group_rankings` | IBD industry group rankings and rank movers for one market (`market`, default `US`) |
| `search_stocks` | Active stocks matching a ticker or company-name fragment, in one market or all, ranked by match quality only |
| `stock_lookup` | Universe facts for one symbol, optionally with score, rating, RS and stage |
| `stock_snapshot` | Combined view of one symbol: candidate record, themes, US breadth, watchlists, plus optional `include_earnings` and `include_explanation` |
| `breadth_snapshot` | US breadth for the last N trading days |
| `daily_digest` | The narrative daily digest: stance, leaders, themes and risks; optional strategy `profile` |
| `market_calendar_status` | Canonical market-calendar facts for one market |
| `earnings_lookup` | Stored earnings-calendar observation with canonical freshness |
| `rs_line_summary` | One symbol's RS line against its market's benchmark over a period, from cached prices only |
| `options_analytics` | US-only published options analytics: the command center, or one symbol's detail |

Every tool returns a structured envelope with `summary`, `facts`, `citations`, `freshness`, and `next_actions`.

Every tool also publishes MCP `annotations`. The 20 read-only tools carry `readOnlyHint: true`,
`destructiveHint: false`, `idempotentHint: true` and `openWorldHint: false`. `watchlist_add` is the
one write: `readOnlyHint: false`, `destructiveHint: false`, `idempotentHint: true` (a symbol already
in the watchlist is skipped) and `openWorldHint: false`. Clients can use these hints to decide which
calls need confirmation. The `initialize` result's `instructions` say which tool to pick within each
group, and its `capabilities` advertise `tools`, `resources` and `prompts`.

Both transports resolve services the same way: the stdio entry point builds the process-scoped
runtime container at startup (`initialize_process_runtime_services()`), as the FastAPI lifespan and
the Celery worker do, so `group_rankings` and the calendar tools work over stdio too.

## Resources

`resources/list` names three read-only resources, and `resources/read` returns one as
`{"contents": [{"uri", "mimeType", "text"}]}`. `resources/templates/list` is empty.

| URI | Type | Content |
|-----|------|---------|
| `stockscreen://copilot/guide` | `text/markdown` | How to read this server: tool groups, per-market runs and why RS compares only within a market, US-only breadth and options analytics, cached-price RS lines, calendar and earnings freshness, presets and profiles, the `watchlist_add` write gate |
| `stockscreen://copilot/fields` | `application/json` | Candidate fields, which fields sort and filter, each field's preset key, the rating scale, stages 1-4 and the envelope sections |
| `stockscreen://copilot/strategy-profiles` | `application/json` | Each strategy profile: the minimums `find_candidates` applies, its scan defaults, and its digest, stewardship and stock-action settings |

The two JSON resources are generated on each read from `CANDIDATE_FIELDS`, the scan field contract
(`app/domain/scanning/scan_filter_fields.json`), `RATING_TO_INT`, `ToolEnvelope` and
`StrategyProfileService`, so they change when those sources change. An unknown URI is error
`-32002` (`Resource not found: <uri>`); a missing or non-string `uri` is `-32602`.

## Prompts

`prompts/list` names four prompts with their arguments, and `prompts/get` returns one user message
that walks an agent through the tool calls. MCP prompt arguments are strings.

| Prompt | Arguments | Workflow |
|--------|-----------|----------|
| `daily_market_brief` | `market` (optional, default `US`) | Calendar freshness, `market_overview`, `compare_feature_runs`, group rankings for the market, US breadth (skipped outside the US), themes |
| `watchlist_audit` | `watchlist` (required), `include_earnings` (`"true"`/`"false"`, default `"false"`) | `watchlist_snapshot`, `explain_symbol` for strong and weak symbols, per-market freshness, optional `earnings_lookup`; never writes |
| `stock_deep_dive` | `symbol` (required) | `stock_snapshot` with earnings and explanation, `explain_symbol` at full depth, calendar freshness |
| `candidate_hunt` | `market`, `preset`, `profile` (all optional) | `list_presets`, `find_candidates` with the given arguments, `explain_symbol` for the top five, calendar freshness |

Arguments are checked with the tools' own rules: `market` against the supported markets, `profile`
against the strategy profiles, `symbol` against the ticker shape. A blank value counts as missing.
An unknown prompt or argument name, a non-object `arguments`, a missing required argument or a
value that fails its check is `-32602`.

## Transports

**stdio** (`python -m app.interfaces.mcp.server`) reads the framing from the first message.
Standard MCP clients send one JSON message per line (newline-delimited JSON), and the server answers
the same way. A caller that frames messages with `Content-Length` headers gets `Content-Length`
frames back. Blank lines between messages are skipped. A line that is not JSON gets a `-32700`
parse error, and the session continues.

**HTTP** (Streamable HTTP, `MCP_HTTP_ENABLED`, on by default) accepts `POST` at both `/mcp` and
`/mcp/`, so a client posting to `/mcp` gets an answer instead of a redirect. `GET` answers `405` and
`DELETE` answers `200` at both paths. Responses echo `MCP-Protocol-Version`. Malformed JSON, a
non-object JSON body, or a non-`initialize` request carrying an unsupported `MCP-Protocol-Version`
header returns HTTP `400` with a JSON-RPC error payload (`initialize` ignores the header and
negotiates the protocol version from its request body).

With server auth on (`SERVER_AUTH_ENABLED`, on by default) or `MCP_API_KEY` set, every request needs
one of:

- `Authorization: Bearer <MCP_API_KEY>` or `x-mcp-api-key: <MCP_API_KEY>` (when `MCP_API_KEY` is set; scoped to `/mcp` only and never accepted on `/api/v1/*`)
- `Authorization: Bearer <SERVER_AUTH_PASSWORD>` (when `SERVER_AUTH_ENABLED=true`)
- `x-server-auth: <SERVER_AUTH_PASSWORD>` (when `SERVER_AUTH_ENABLED=true`)
- the session cookie from `POST /api/v1/auth/login` (when `SERVER_AUTH_ENABLED=true`)

A missing or wrong secret is `401`.

## Runs per Market

Each market publishes its own feature run under `latest_published_market:<MARKET>`, and the global
`latest_published` pointer is no longer maintained. Tools that read a run pick it per market:

1. the market's pointer;
2. the global pointer, when its run is that market's run;
3. the newest published run that is that market's run.

"That market's run" is a run whose universe kind is `market`, legacy `all`, or unrecorded and whose
market matches the requested market (an unrecorded market applies only to `US` or when no market is
named). A run of another market never answers, and neither does a custom or subset run (`custom`,
`exchange`, `index`, `test`) or a staged RS rollout run (published under `rollout_rs:*` and not yet
released by that market's or the global public pointer).

| Tool | Which run |
|------|-----------|
| `stock_lookup`, `stock_snapshot` | The symbol's market. `technicals.run_source` names the step that chose the run: `market_pointer`, `global_pointer` or `published_run`. When `include_explanation=true`, `stock_snapshot` explains that same resolved run. US breadth is dated by the US run. |
| `watchlist_snapshot` | Each symbol's own market. `run` is the run most of its symbols map to; when the symbols span several runs, `runs_by_market` lists each one and `citations` cites each one. A symbol outside the active universe is rated in `run`. |
| `market_overview` | With `market`, that market's run, compared with that market's previous run. Without it, the newest published run, still compared only with a run of the same market. |
| `compare_feature_runs` | With `market`, that market's latest two runs. Without it, the newest run and the previous run of its market. Explicit `run_a`/`run_b` are diffed as given. |
| `explain_symbol` | The symbol's market, through pointers only (steps 1 and 2). |
| `find_candidates`, `find_setups` | Strict: see [Selecting a candidate market](#selecting-a-candidate-market). |

`market` accepts the supported codes (`AU`, `CA`, `CN`, `DE`, `HK`, `IN`, `JP`, `KR`, `MY`, `SG`,
`TW`, `US`) in any case; anything else is `invalid_arguments`.

## Calendar and Earnings Facts

Both tools are read-only and replace the two facts consumers (the Hermes watchlist scanner among
them) still take from the temporary `xang-mcp-gateway`. Neither writes, fetches a provider or
derives its own rules.

### `market_calendar_status`

Input: `{"market": "US"}` (default `US`; an unsupported market is `invalid_arguments`).

The answer carries the canonical facts plus the keys the gateway used, so a consumer can read the
same names:

```json
{
  "market": "US",
  "market_timezone": "America/New_York",
  "market_now": "2026-10-15T11:00:00-04:00",
  "market_date": "2026-10-15",
  "is_trading_day": true,
  "is_market_open": true,
  "last_completed_trading_day": "2026-10-14",
  "calendar_source": "xang_market_calendar_service"
}
```

`last_completed_trading_day` is the day a run must carry, and the only date a freshness check may
compare against. Runs are published after the close, so while a session is open the newest run that
can exist belongs to the previous session; judging it against `market_date` would call it stale for
the whole session. `is_market_open` answers "a session is running now" for consumers that need the
phase, and never changes what counts as fresh. Values come from
`app.services.market_calendar_service.MarketCalendarService`; if the service cannot answer, the
call is `isError` with `code: "calendar_unavailable"` and **no** `last_completed_trading_day`.
There is no expected-date field: one date with one meaning is the contract.

### `earnings_lookup`

Input: `{"symbol": "AAPL"}`. The ticker shape is validated first (a letter or digit, then `A-Z`,
digits, `.` and `-`, up to 20 characters), so the stored provider forms `0700.HK`, `7203.T` and
`2330.TW` are accepted as well as `BRK.B`; a malformed symbol is `invalid_arguments` before any
query runs. Freshness is measured in the symbol's own market date, taken from the suffix registry
(`.HK`, `.T`, `.TW`, ...); a plain ticker keeps the Eastern date the scanners use. When a suffixed
symbol's calendar cannot answer, the Eastern date is used instead and the payload says so in
`freshness_reference_basis: "eastern_fallback"` - a successful answer is then not market-local
evidence. The field is `"market"` for a suffixed symbol served by its own calendar and
`"eastern"` for a plain ticker; `freshness_reference_date` names the date actually used. The answer
keeps the gateway contract per row of `public.stock_fundamentals`:

```json
{
  "symbol": "AAPL",
  "next_earnings_date": "2026-11-05",
  "event_calendar_as_of_date": "2026-10-10",
  "source": "xang_yahoo_calendar",
  "freshness_status": "ok",
  "date_confirmation": "unknown",
  "available": true,
  "reasons": ["date_confirmation_unrecorded"],
  "observation_age_days": 5,
  "freshness_reference_date": "2026-10-15",
  "freshness_reference_basis": "eastern",
  "event_calendar_max_age_days": 14,
  "event_calendar_producer_refresh_after_days": 7,
  "event_calendar_future_tolerance_days": 3,
  "generated_at": "..."
}
```

Rules, taken from `app.services.yahoo_earnings_calendar` (no second implementation):

- `freshness_status`: `ok` inside the observation window, `stale` past it or when the stored
  earnings date has already passed, `invalid` when the observation itself lies in the future
  beyond tolerance, `unknown` when there is no observation to judge. A past earnings date is a
  normal state of the weekly producer cadence, not damaged storage, and is named
  `earnings_date_in_past`.
- `available` answers "is there a usable observation": a current observation that reports **no**
  upcoming date is `available: true` with
  `reasons: ["no_upcoming_earnings_date", "date_confirmation_unrecorded"]`.
- `date_confirmation` is always `unknown`. The table stores no confirmation proof, so neither
  `confirmed` nor `estimated` can be claimed; a current date is not a confirmed date.
- Missing or stale facts are named in `reasons` instead of being filled in.

Deviations from the gateway, on purpose: a malformed symbol and a failing database are `isError`
(`invalid_arguments`, `database_unavailable`) rather than a success payload, because a consumer
must not read an envelope off a failed lookup. Neither message carries connection strings or
driver text.

## Setup, RS Line and Options Facts

All three tools read stored data only: published feature runs, the price cache and published
options runs. None of them fetches a provider.

### `find_setups`

Input: `{"pattern": "vcp", "exclude_extended": true, "min_readiness_score": 70, "market": "US"}`.
Every argument maps to one canonical scan field, and the conditions run through the same
feature-store query as `find_candidates`:

| Argument | Condition |
|----------|-----------|
| `ready_only` (default `true`) | `se_setup_ready` is true |
| `pattern` | `se_pattern_primary` equals the lower-cased value (`vcp`, `cup_with_handle`, `double_bottom`, `three_weeks_tight`, `high_tight_flag`, `first_pullback`, `nr7_inside_day`) |
| `in_early_zone`, `rs_line_new_high`, `rs_line_blue_dot`, `bb_squeeze` | the matching `se_*` flag equals the given value |
| `exclude_extended` | `se_extended_from_pivot` is false |
| `min_setup_score`, `min_readiness_score` | lower bound on `se_setup_score`, `se_readiness_score` |
| `max_distance_to_pivot_pct` | upper bound on `se_distance_to_pivot_pct` |

A boolean condition needs a stored value, as in the scan filters (`app/infra/query/sql_filter_compiler.py`):
`exclude_extended` drops a row that records no extension fact. `sort_field` is `se_setup_score`
(default, descending), `se_distance_to_pivot_pct`, `rs_rating` or `composite_score`;
`se_readiness_score` filters (via `min_readiness_score`) but does not sort. Each record is the
`find_candidates` projection plus `se_rs_line_new_high`, `se_rs_line_blue_dot` and `se_bb_squeeze`.
`market` selects the run exactly as in [Selecting a candidate market](#selecting-a-candidate-market).

### `rs_line_summary`

Input: `{"symbol": "NVDA", "period": "6mo"}` (`3mo`, `6mo`, `1y` or `2y`). The series is the
one `GET /api/v1/stocks/{symbol}/rs-line` draws: close divided by the benchmark close, scaled to 1.0
at the first cached session, with a blue dot where the RS line makes a new 252-session high while
price does not. Both are computed over the whole cached history, then trimmed to the period. The
answer is a summary, not the bars: `price` (latest close, period return, high, low, distance from
the high), `rs_line` (latest, period change, high, low, `at_period_high`, distance from the high),
`blue_dots` (count, latest date, up to 10 recent dates) and the last 10 sessions in `recent_points`.

The market comes from the symbol's `stock_universe` row (including retained inactive rows); if the
symbol has no universe market, the tool returns `available: false` instead of assuming `US`. The
benchmark is the first of that market's benchmark candidates (primary, then fallback) with cached
bars. Prices come from `PriceCacheService.get_cached_only` and the benchmark from
`BenchmarkCacheService`'s Redis and database readers for the `2y` cache window. The tool never calls
`get_benchmark_data`, which fetches from Yahoo when the cache is cold or stale. Missing history is
`available: false` with `price`, `rs_line` and `recent_points` empty, never a guess. A stale
benchmark ends the window at its last bar, and `as_of_date` names that session; `start_date` and the
summary name the actual first aligned session when history is shorter than `period`. During a
session the cache can hold a partial bar for today; `as_of_date` then shows today.

### `options_analytics`

US only, like `/api/v1/options-analytics`. Without `symbol` it returns the published command
center: `command_center.items` cut to `limit` (default 20, at most 80), with `total_items` and
`truncated`. With `symbol` it returns that symbol's `detail` (item, strike points and history).
Both use the API's response schemas. `stale: true` means the latest published US feature run is not
the run the options run was computed from. No published run, or an untracked symbol, is
`available: false`. A database error is `isError` with `code: "options_analytics_unavailable"`
and no driver text.

## Example Workflows

### After-Close Market Brief
Query `market_overview`, compare the latest two feature runs, snapshot your watchlists, and check theme state. The agent synthesizes a brief covering market health, notable movers, theme momentum, and risks.

### Feature Run Comparison
Use `compare_feature_runs` to see which stocks gained or lost the most score between two daily runs. Useful for identifying breakouts, breakdowns, and emerging setups.

### Watchlist Stewardship
Call `list_watchlists` to find the name, then combine `watchlist_snapshot` with `explain_symbol` to audit the watchlist. The agent identifies which positions still meet screening criteria and which have deteriorated.

### Run Freshness and Event Risk
Call `market_calendar_status` for the market, then `earnings_lookup` for each held symbol. Treat
`last_completed_trading_day` as the day the run should carry, and `freshness_status != "ok"` or
`available: false` as "no evidence" — never as a date.

### Theme Scouting
Use `theme_state` to review trending and emerging themes, then `find_candidates` to discover stocks associated with high-momentum themes.

### Screening with presets and profiles
`list_presets` returns the saved filter presets (ordered by position, then name) and the strategy
profiles. Each preset lists only the filters it sets in `active_filters`; a preset whose stored
filters cannot be read is listed with `filters_invalid: true`. Each profile lists the four
`filter_defaults` that `find_candidates` applies.

`find_candidates` takes both by name:

```json
{"preset":"Minervini Leaders","profile":"growth","filters":{"min_rs_rating":85},"limit":25}
```

The arguments build one filter expression in three layers. Each later layer replaces every
required condition the earlier layers set on the same field (for v2 presets, setup `groups` and
`group_join` are kept intact so OR/AND group logic is preserved):

1. `preset`: the saved filters, decoded from either a v2 grouped expression (`schema_version: 2`,
   preserving its `groups` and `group_join`) or a legacy flat filter object
   (`legacy_filters_to_expression`, which also serves the static site's preset screens). A relative
   `ipoAfter` such as `1y` counts back from the run's `as_of_date`.
2. `profile`: the profile's minimum `composite_score`, `rs_rating`, `eps_growth_qq` and
   `sales_growth_qq`. Its price, volume and market-cap defaults configure scans and do not apply.
3. `filters`: the explicit filters. `min_rs_rating: 85` above replaces both the preset's and the
   growth profile's RS bound; an explicit `max_price` replaces the preset's whole price range.

A caller who sets `filters.sort_field` or `filters.sort_order` owns the sort. Otherwise the
preset's stored sort applies when it names a sortable field, and the default is `composite_score`
descending. `preset.sort_applied` in the response says whether the stored sort was used.

`preset` matches an id, then a name in any case, then a substring. An unknown preset returns the
not-found envelope with empty `symbols`; a preset whose stored filters cannot be read is
`invalid_stored_data`. The response adds `preset` (id, name, stored sort) and `profile` (the
profile's `filter_defaults`) only when they were requested, and cites `filter_presets:<id>`.
Without either argument the response keeps its previous shape.

Run scope and watchlist scope (`universe`) apply the same expression: the run query compiles it to
SQL, and a watchlist's rows go through `evaluate_expression`. In both scopes `text_query` matches
the symbol, a missing value never satisfies a bound, and missing sort values sort last.

### Selecting a candidate market
`find_candidates` takes an optional top-level `market` argument:

```json
{"market":"DE","filters":{"min_rs_rating":80,"stage":2},"limit":100}
```

The server normalizes the code, validates it against the supported-market registry and resolves `latest_published_market:<MARKET>`, then verifies that the referenced run is published and that its stored market metadata agrees with the request. It fails closed: there is no global-pointer or other-market fallback. Errors are `market_run_unavailable` (missing pointer, unpublished run, custom universe, missing or conflicting market evidence) and `invalid_arguments` (bad market code); a stored row with an unknown status or run type returns `invalid_stored_data`, because the request was valid and the row is not.

A successful response keeps the candidate projection and adds the verified `market`, `universe_type: "market"` and `pointer_key` to `run`, plus `scope.market`. A valid empty result still carries that provenance, which distinguishes it from an unavailable publication. The one exception is an unknown watchlist name: it returns the existing not-found envelope with empty `symbols` and no `run`/`scope`, because it reports a bad scope rather than a missing publication.

Omitting `market` preserves the previous global latest-run behaviour and response shape. `universe` keeps its own meaning (`all`, `latest_published`, or a watchlist name) and is not a market selector, although it may be combined with an explicit market. The limit remains 100, so clients collecting a full universe must detect truncation and pin every query for one market to the same run identity; market-specific freshness must use that market's own calendar.

This argument changes nothing else: scoring, strategy rules, earnings collection, calendar calculation, authentication and write permissions are untouched, and the lookup creates or changes no pointer.

## Configuration

In `backend/.env`:

```dotenv
MCP_SERVER_NAME=stockscreen-market-copilot
MCP_WATCHLIST_WRITES_ENABLED=false
MCP_API_KEY=
```

`MCP_WATCHLIST_WRITES_ENABLED=false` is the safe default. Enable it only if you want MCP clients to modify watchlists via `watchlist_add`. Set `MCP_API_KEY` to issue a dedicated Bearer / `x-mcp-api-key` credential for remote HTTP MCP clients without sharing `SERVER_AUTH_PASSWORD`.

## Setup

For full setup instructions including Hermes configuration, smoke testing, and weekday automation, see [integrations/hermes/README.md](../integrations/hermes/README.md).

Quick smoke test:

```bash
cd backend
PYTHONPATH="$PWD" ./venv/bin/python -m app.interfaces.mcp.server
# The process waits on stdio for an MCP client (one JSON message per line). Ctrl+C to stop.
```
