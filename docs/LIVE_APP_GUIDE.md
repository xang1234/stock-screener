# Live App Guide

This guide covers the server-backed Stock Scanner application: the React UI, FastAPI backend, PostgreSQL database, Redis/Celery workers, and live runtime controls. It is a page-by-page tour with the methodology behind each feature. For deployment, see [Docker Deployment](INSTALL_DOCKER.md). For the read-only GitHub Pages build, see [Static Site Guide](STATIC_SITE.md).

![Live app tour — Daily Snapshot, multi-screener Scan with stock detail, Group rankings, the Relative Rotation Graph, and the Stock Matrix](gifs/scan-workflow.gif)
*Daily Snapshot → Scan → stock chart → Group Rankings → RRG → Stock Matrix*

Covers **12 markets** — US, mainland China A-shares, Hong Kong, Japan, Korea, Taiwan, India, Germany, Canada, Singapore, Malaysia, Australia — each with its own exchange calendar, data, and scans.

---

## First Launch

Server deployments can require browser login before protected API routes are available. Set `SERVER_AUTH_PASSWORD`, open the app, and sign in with the shared password.

On a fresh database the app opens to **first-run market bootstrap**:

1. Pick one **primary market** for startup defaults.
2. Optionally enable additional **markets** — only as many as the host can hydrate.
3. Start and wait for the primary market to reach `ready`; secondary markets hydrate in the background.

Enabling many markets at once noticeably slows the first run. Start with one, add the rest after the workspace opens. The header status chip links to Operations whenever runtime activity needs inspection.

| | |
|---|---|
| ![First-run primary-market picker](screenshots/bootstrap-setup.jpg) | ![Staged bootstrap progress](screenshots/bootstrap-progress.jpg) |
| *Primary-market picker* | *Staged hydration progress* |

Stage details, stale/failure handling, and re-runs: [Operations Guide](OPERATIONS.md).

### Where market data comes from

`MARKET_DATA_SOURCE_MODE` (a deploy-time setting) controls data sourcing:

- **`github_first`** *(default)* — imports prebuilt daily-price and weekly-reference bundles from the project's GitHub releases, then live-fetches only missing/stale symbols. Prices, universe, and fundamentals fall back to live on a GitHub miss; IBD classification is GitHub-only. Faster, with fewer provider rate limits.
- **`live_only`** — skips the GitHub bundles and fetches live from yfinance / Finviz (IBD classification is GitHub-only, so it won't refresh in this mode).

It is read once at startup, so changing it means editing `.env` and recreating the stack — see [Operations Guide → Market Data Source Mode](OPERATIONS.md#market-data-source-mode).

---

## Global Controls (header)

- **Runtime activity chip** — markets ready / bootstrapping / refreshing / stale / failed; opens `/operations`.
- **Market selector** — sets the active market context for market-aware pages.
- **Ticker search** — jump to `/stocks/:ticker`.
- **Strategy profile selector** — switches scan defaults (screeners, universe, filters, composite scoring).
- **Assistant drawer** — *(feature-gated)* research assistant when chatbot support is enabled.
- **Theme toggle** — dark/light mode.
- **Sign out** — appears when server auth is enabled.

![Market selector listing supported markets](screenshots/market-selector.jpg)
*Market selector — switches the active market context*

---

## Live Routes

| Route | Page | What it does |
|-------|------|--------------|
| `/` | Daily | Daily Snapshot, Key Markets, Themes, Watchlists, Stockbee MM tabs |
| `/scan` | Scan | Multi-market screener: strategy defaults, 80+ filters, named AND/OR setups, composite scoring, CSV export, chart drill-ins |
| `/breadth` | Breadth | StockBee-style breadth indicators, benchmark overlay, movers, trend windows |
| `/groups` | Groups | IBD-style group/sector rankings, movers, constituents, history, and the RRG |
| `/validation` | Backtest | Deterministic follow-through validation of each run's top 10 fully scored scan picks, of replayed Minervini picks, and of US theme alerts |
| `/themes` | Themes | *(feature-gated)* theme rankings, review/merge queues, source and pipeline controls |
| `/chatbot` | Assistant | *(feature-gated)* AI research assistant with web search, citations, history, watchlist actions |
| `/stocks/:ticker` | Stock Detail | Charts, fundamentals, technicals, theme membership, watchlist actions, validation history |
| `/operations` | Operations | Runtime activity, telemetry alerts, queue/job inventory, leases, safe job controls, *(feature-gated)* scheduled jobs with run-now |

Themes, Assistant, and the scheduled jobs section are gated by backend feature flags and related API keys. A disabled feature's route/control is intentionally absent.

---

## Daily

The market-review starting point, organized as vertical subtabs: **Daily Snapshot · Key Markets · Themes · Watchlists · Stockbee MM**.

### Daily Snapshot

![Daily Snapshot — index cards, Market Health & Exposure dashboard, and scan-leader panels](screenshots/daily-snapshot.png)
*Daily Snapshot — index cards, the Market Health & Exposure dashboard, and scan-derived leader panels*

- **Index / benchmark cards** — SPY, QQQ, IWM, DXY, BTC, GLD, TLT, VIX, … with price, 1-day change, and a 30-day sparkline.
- **Market Health & Exposure** — the regime gauge and stance (methodology below).
- **Top Scan Candidates** — highest composite-score names from the latest published scan run, with rating and a market-cap filter; click a row to chart.
- **Leaders in Leading Groups** — high-RS stocks that sit inside top-ranked IBD industry groups, where leadership tends to concentrate.
- **Top 10 Groups** — the highest-ranked industry groups with 1W/1M rank change and the lead stock in each.

#### Market Health & Exposure

A market-regime overlay for position sizing and risk posture — a 0–100 exposure gauge with a stance label and a "why this score" breakdown (visible in the snapshot above).

| Score | Stance |
|-------|--------|
| 85–100 | Power Trend |
| 65–84 | Confirmed Uptrend |
| 50–64 | Uptrend Under Pressure |
| 30–49 | Downtrend / Caution |
| 0–29 | Correction — In Cash |

**How it is calculated.** The score starts at **50**, then adjusts on fresh same-date market data:

| Input | Effect |
|-------|--------|
| Benchmark trend | Uses the market benchmark — SPY (US), ^HSI (HK), etc. |
| Distance from 200-DMA | `(price / ma200 − 1) × 250`, capped ±30 |
| Distance from 50-DMA | `(price / ma50 − 1) × 250`, capped ±12 |
| 50-DMA vs 200-DMA | +8 if the 50-DMA is above the 200-DMA, −8 otherwise |
| Distribution days | Last 25 sessions closing ≥ 0.2% down on higher volume; first 3 ignored, each extra −3, max −20 |
| Net 4% movers | −6 if (`stocks_up_4pct − stocks_down_4pct`) is negative |
| VIX (US only) | > 20 → −8; > 30 → a further −10 |
| Below 200-DMA | Hard cap: score ≤ 50 |
| Heavy distribution | ≥ 8 distribution days → hard cap: score ≤ 45 |
| Follow-through day | Recovery heuristic can lift the floor to 45 after a correction |

### Key Markets

A single-chart navigator for the benchmark watchlist (SPY, QQQ, IWM, AGG, GLD, …): a TradingView Advanced chart with **Space / Shift+Space** to step through symbols and a settings icon to manage the list (add / remove / reorder). It renders an external TradingView widget and has no methodology of its own.

### Themes  *(user-curated)*

Distinct from the AI-discovery Themes page (`/themes`, below): this subtab is a personal, hand-built tracker with a **Theme → Subgroup → Ticker** hierarchy.

![Themes subtab — a user theme with a subgroup and per-ticker sparklines](screenshots/daily-themes.png)
*Themes subtab — Theme → Subgroup → Ticker, with 30-day RS/price sparklines and 1D–3M change bars*

Each ticker row shows a 30-day RS sparkline, a 30-day price sparkline, and 1D/5D/2W/1M/3M change bars; subgroups collapse and expand.

**Adding themes, subgroups, and tickers** — open **Manage Themes** (the gear icon, or the `+` in the empty state):

![Manage Themes — add a theme, a subgroup, and a ticker](screenshots/theme-manager.png)
*Manage Themes — the three add controls (theme, subgroup, ticker)*

1. **Theme** — type a name in **New theme** (left column), press Enter.
2. **Subgroup** — select the theme, type in **New subgroup name** (right column), click **Add Subgroup**.
3. **Ticker** — expand a subgroup, type a symbol in **Add symbol**, click **Add**.

Drag handles reorder any level; the trash icon deletes (cascading to children).

### Watchlists

![Watchlist table with RS/price sparklines and change bars](screenshots/watchlist-table.png)
*Watchlist — RS/price sparklines and multi-period change bars*

- RS and price sparklines (252-day), RS-trend arrow (up / flat / down).
- Multi-period change bars: 1d / 5d / 2w / 1m / 3m / 6m / 12m.
- Optional status chips (Strengthening / Unchanged / Deteriorating / Exit-risk) when stewardship data is present; per-item IBD group, earnings date, theme affiliation; CSV export.
- Drag-and-drop folders, reorderable; full-screen chart navigation.

### Stockbee MM

Embeds the StockBee Market Monitor breadth page for quick internal-strength context; the in-app [Breadth](#breadth) page computes the same family of indicators natively.

---

## Scan

The core screener. Combines multiple methodologies over the selected market/universe, then ranks by a composite score.

![Scan results — composite scores, RS sparklines, screener ratings, classification columns](screenshots/scan-results.png)
*Scan results — composite + per-screener scores, Sector / IBD Industry / Themes / Group columns*

**Workflow:** pick market + universe → choose screeners → apply filter preset → start scan → sort/export, or open the chart modal and drill into Stock Detail. Manual scans run **cache-only**; if a market's cached prices haven't caught up to its last trading day, the scan is rejected (`409 market_data_stale`) until the refresh clears — check Operations.

### Screeners & methodologies

| Screener | What it finds | Key pass criteria |
|----------|---------------|-------------------|
| **Minervini** (Trend Template) | Stage-2 leaders in confirmed uptrends | RS ≥ 70 (leaders ≥ 80); price > 50 > 150 > 200-DMA; 200-DMA rising ≥ 1mo; ≥ 30% above 52-wk low; ≤ 25% below 52-wk high; Weinstein Stage 2. Optional VCP bonus. |
| **CANSLIM** (O'Neil) | Fundamental + technical leaders | **C** current qtr EPS ≥ 25% (strong ≥ 40%); **A** annual EPS growth ≥ 15–25%; **N** within ~15% of 52-wk high; **S** up/down volume ratio ≥ 1.3; **L** RS ≥ 80; **I** institutional ownership ~40–80%. |
| **IPO** | Recent IPOs basing constructively | Age sweet spot 6mo–2yr; post-IPO gain ≥ 50%; low 90-day volatility (< 5%); rising volume; revenue growth QoQ ≥ 20%. |
| **Volume Breakthrough** | Unusual-volume thrusts | Volume exceeds all prior 5-year / 1-year / since-IPO highs within the last 5 sessions; bonus when ≥ 20% above the prior high; recency time-decay; rating escalates with count/magnitude of breakthroughs. |
| **Setup Engine** | Chart-pattern setups near a pivot | Detectors: Cup-with-Handle, VCP, Three Weeks Tight, High Tight Flag, First Pullback, NR7 Inside Day, Double Bottom. Outputs a quality score + a readiness score (proximity to pivot) and a `setup_ready` flag. |
| **Custom** | User-defined screen | Toggle any filters (price, volume, RS, market cap, EPS/sales growth, MA alignment, near-52wk-high, debt/equity, sector include/exclude); each contributes to a 0–100 score; passes at the user-set minimum. |

### Relative Strength (RS) Rating

The canonical formula, `balanced-horizon-percentile-v2`, is calculated once per Market and trading date so every scanner and Group consumer reads the same stock ratings.

1. Resolve one Market-wide eligible stock set. Every included stock and the Market benchmark must have adjusted closes at the current session and the exact 21, 63, 126, 189, and 252 prior-session anchors. A stock missing any anchor is excluded from all five horizons, rather than entering only the shorter-period comparisons.
2. Calculate stock return minus benchmark return separately at 1M, 3M, 6M, 9M, and 12M.
3. Cross-sectionally rank each horizon over that same set to obtain 1–99 ratings P1, P3, P6, P9, and P12. Ties receive their average rank.
4. Calculate `20% × P1 + 30% × P3 + 20% × P6 + 15% × P9 + 15% × P12`.
5. Cross-sectionally rank that weighted score once more to produce overall RS, also from 1–99.

The 1M 20% and 3M 30% weights give recent performance half of the composite. Since each horizon is normalized before weighting, an old 1,000% gain cannot dominate by raw magnitude: increasing it to 10,000% without changing the stock's 12M ordering leaves its 12M percentile unchanged. A former long-term winner that has recently fallen 30–50% can therefore lose overall and Group rank as its 1M/3M percentiles deteriorate.

Scan rows display overall RS plus 1M, 3M, and 12M RS. The formula is IBD/CANSLIM-inspired in using benchmark-relative performance and market percentiles, but it is not the same as IBD's undisclosed proprietary calculation. Formula version, as-of date, Market/universe identity, and source run are retained so results can be audited and formula versions are not compared as though they were one continuous series.

**RS-line Blue Dot / RSBD** is the O'Neil/Minervini-style early-leadership signal. The app computes the stock's RS line as `stock close / market benchmark close` (SPY for US, the market benchmark elsewhere). A blue dot fires when the RS line reaches a new trailing 252-session high while price has **not** made its own new 252-session high on that same date. In practice this highlights names where relative strength is already breaking out before price has confirmed the breakout.

Where it appears in Scan:

- **Filter panel:** `RS Blue Dot` filters for rows with a blue dot in the last 5 stock trading sessions.
- **Results table:** `RSBD` shows a blue dot for the scan-row signal; `SEBD` shows the Setup Engine's current setup-specific RS blue-dot flag.
- **Chart modal:** blue-dot markers appear on valid RS-line leadership dates.
- **Blue Dot Leaders preset:** combines the RSBD signal with Stage 2 and high RS to surface leadership candidates before price breakouts.

Benchmark freshness matters. Missing benchmark sessions count as `false` in the 5-session recent window, and if the benchmark has not caught up to the latest stock bar the scan-row `RSBD` stays false rather than displaying an older stale dot as current. Old saved scans may not show this field until they are rerun or their daily snapshot rows are rebuilt.

**Composite scoring** aggregates the selected screeners — `weighted_average` (default), `maximum`, or `minimum` — to a single 0–100 score and rating: **Strong Buy** ≥ 80, **Buy** ≥ 70, **Watch** ≥ 60, **Pass** < 60. The rating is downgraded when fewer than half the screeners pass, and downgraded or forced to Pass when a stock's fundamental data is too sparse to trust.

### Filters

![Expanded filter panel](screenshots/scan-filters.png)
*Filter panel — saved presets across categories*

80+ saved-preset filter fields, grouped:

- **Valuation** — P/E, forward P/E, PEG, P/B, P/S, EV/EBITDA, target price.
- **Earnings & growth** — current EPS, EPS growth QoQ/YoY, sales growth QoQ/YoY, revenue growth, forward estimates.
- **Profitability** — profit/operating/gross margin, ROE, ROA, ROIC.
- **Financial health** — current/quick ratio, debt/equity.
- **Ownership & sentiment** — insider/institutional ownership and transactions, short float/ratio.
- **Technical** — beta, RSI(14), ATR(14), SMA 20/50/200, weekly/monthly volatility, stage, RS Blue Dot.
- **Performance & range** — perf week/month/quarter/half/year/YTD, 52-week high/low distance.
- **Rating & classification** — RS rating, EPS rating, sector (GICS), IBD industry, theme membership, market.

*Enhanced (Finviz-sourced) fields are US-centric and may be blank for non-US markets.*

#### Grouped AND/OR logic builder

The **Logic builder** turns flat result filters into explainable screening setups. It appears in the filter-panel header after a scan has completed (or been cancelled with results) when `FEATURE_GROUPED_SCAN_FILTERS=true` is enabled on the backend.

![Completed scan with the Logic builder entry point in the filter-panel header](screenshots/scan-logic-builder-entry.jpg)
*Open Logic builder from the filter-panel header on an existing scan — no scan migration or rerun is required*

Use two layers to express the screen:

- **Always require** — non-negotiable rules managed by the regular quick filters. Every matching stock must pass them.
- **Named setups** — alternative, recognizable routes into the result set, such as *Breakout ready* or *Pullback candidate*. A setup can match **all** or **any** of its own rules and can be temporarily disabled without deleting it.

Across named setups, choose:

- **Match any setup (broader)** — `Always require AND (Setup A OR Setup B)`.
- **Match all setups (narrower)** — `Always require AND Setup A AND Setup B`.

![Build scan logic dialog with a named Breakout ready setup](screenshots/scan-logic-builder.jpg)
*A named setup reads back as plain language while you build it; duplicate, disable, or delete setups without editing raw boolean syntax*

**Workflow:**

1. Apply ordinary quick filters for rules that must always hold.
2. Open **Logic builder** and choose how named setups combine.
3. Add a named setup, choose whether its rules match all/any, and add field rules.
4. Select **Apply logic**. The results query, pagination, sorting, symbol navigation, and CSV export all use the same applied expression.
5. Check the **Applied** summary and the named-setup chips on matching rows to understand why each stock qualified.

![Applied grouped scan logic with result count, summary, and matched-setup chips](screenshots/scan-logic-builder-applied.jpg)
*Applied logic shows the matching count, active setup count, combination rule, and the setup matched by each row*

Saved filter presets preserve the grouped expression. Existing flat presets remain loadable and are converted when opened; saving or updating them writes the grouped format. Existing completed scans can be filtered immediately as long as their stored result rows contain the selected fields.

### Strategy presets

Presets are one-click saved configurations (screeners + filter values), seeded at install and editable. Pick one from the **Strategy profile selector** in the header. The catalog:

*Leadership & growth*

| Preset | Filters | Detects |
|--------|---------|---------|
| Minervini Trend Template | Minervini ≥ 70, Stage 2, MA aligned, RS ≥ 70 | Textbook trend-template leaders |
| CANSLIM | CANSLIM ≥ 70, EPS growth ≥ 25%, RS ≥ 80 | O'Neil growth + leadership |
| Momentum Leaders | 3M perf ≥ 30%, 6M ≥ 80%, RS ≥ 85, Stage 2 | Strongest 3–6 month momentum |
| RS Power Play | RS ≥ 90, 3M RS ≥ 85, Stage 2 | Elite relative-strength leaders |
| Leaders in Leading Groups | IBD group rank ≤ 40, RS ≥ 80 | Strong stocks inside top groups |
| Oliver Kell Growth | Price ≥ $20, EPS ≥ 25%, sales ≥ 15%, RS ≥ 80, ≤ 15% off high | Growth names near highs |
| Growth Rockets | EPS growth ≥ 40%, sales ≥ 30%, RS ≥ 70 | Triple-digit growth |
| New Highs + Volume | ≤ 5% off 52-wk high, vol surge ≥ 1.3×, RS ≥ 70 | Breakouts at new highs |
| Volume Breakthrough | Volume-breakthrough score ≥ 33 | Record-volume thrusts |
| Recent IPOs | IPO score ≥ 50 | Young IPOs acting well |

*Chart patterns & setups*

| Preset | Filters | Detects |
|--------|---------|---------|
| Episodic Pivot | Gap ≥ 10%, vol surge ≥ 2.0×, RS ≥ 70 | Earnings/news gap-up momentum (Qullamaggie EP) |
| High Tight Flag | Pattern = high_tight_flag, RS ≥ 80 | Explosive flag after a sharp run |
| Cup with Handle | Pattern = cup_with_handle, RS ≥ 70 | Classic cup base |
| Double Bottom | Pattern = double_bottom, RS ≥ 70 | Two-test base |
| First Pullback | Pattern = first_pullback, RS ≥ 70 | First retrace after a breakout |
| Three Weeks Tight | Pattern = three_weeks_tight, RS ≥ 70 | Tight continuation |
| NR7 / Inside Day | Pattern = nr7_inside_day, RS ≥ 70 | Volatility-contraction trigger |
| VCP Setups | VCP detected, Minervini ≥ 50 | Volatility-contraction bases |
| Tight Setups | ADR ≤ 4%, VCP ≥ 30, RS ≥ 80, Stage 2 | Low-volatility coils |
| Pocket Pivot | Pocket-pivot signal, RS ≥ 70 | Up-volume exceeding any down day of the prior 10 |
| Power Trend | Power-trend flag, RS ≥ 80 | Minervini Power Trend regime |
| Under Accumulation | Up/down volume ratio ≥ 1.5, RS ≥ 80, Stage 2 | Institutional accumulation |
| Blue Dot Leaders | Stage 2, RS-line new-high "blue dot", RS ≥ 80 | Leadership emerging before price |

*Super-scanners (broad sweeps)*

| Preset | Filters | Detects |
|--------|---------|---------|
| 4% Daily Gainers | Day perf ≥ 4% | StockBee 4% breadth movers |
| 9M Movers | $ volume ≥ $100M, vol surge ≥ 1.25× | Heavy dollar-volume movers |
| 20% Weekly Movers | Week perf ≥ 20% | Big weekly thrusts |
| 97 Club | Day, week, and month perf each ≥ 97th percentile | Top-3% across all horizons |

### Multi-market

Each result row carries a color-coded **market badge**; cross-market scans interleave universes (US/HK/IN/JP/TW/…).

![Per-row market badges](screenshots/market-badges.png)
*Per-market badges in a mixed-universe view*

---

## Breadth

StockBee-style internal-strength view built from one shared daily calculation layer. Each formula uses only stocks with enough history and valid inputs for that formula, so eligibility can differ between metrics.

![Breadth overview with health bars and benchmark overlay](screenshots/breadth-chart.jpg)
*Market Breadth overview — advance/decline and new-high/new-low health bars, T2108, ATR extension, universe size, and the benchmark overlay*

The top health bars show the balance between **advancing and declining stocks** and between **new 52-week highs and lows**. Neutral advance/decline stocks remain visible as the center segment. The context cards display **T2108** (the percentage above the 40-day moving average), **10x ATR extensions**, and the broad-universe size.

![Breadth recent-history heatmap](screenshots/breadth-history.jpg)
*Recent History — compact primary, secondary, and context groups with significance-based green/red heat levels*

The history table is grouped by purpose:

- **Primary — Daily movers & ratios:** ±4% daily movers and their 5-day / 10-day ratios.
- **Secondary — Trend windows:** quarterly, monthly, and 34-session upside/downside participation.
- **Context — Market context:** 10x ATR extensions, T2108, and broad-universe size.

Directional cells use a dark neutral background for ordinary readings, lighter green/red for notable readings, and stronger green/red for the most significant readings in the visible history. Up and down metrics retain their own color direction, while group bands and vertical dividers make the three families easy to track across a row.

**Indicators (per market, daily):**

| Indicator | Definition |
|-----------|------------|
| ±4% movers | Count of liquid stocks closing ≥ +4% / ≤ −4% vs prior close, with StockBee volume filters |
| 5-day / 10-day ratio | Σ up-4% ÷ Σ down-4% over the trailing 5 / 10 sessions |
| 25% in a month | Count at least ±25% from the adjusted close 20 sessions earlier |
| 50% in a month | Count at least ±50% from the adjusted close 20 sessions earlier |
| 13% in 34 days | Count at least 13% above the 34-session low / below the 34-session high |
| 25% in a quarter | Count at least 25% above the 65-session low / below the 65-session high |
| T2108 | Percentage of eligible stocks closing above their 40-session simple moving average |
| 10x ATR extension | Count extended at least 10 ATR above the 50-session moving average |

Formula tooltips identify the source, required history, liquidity rule, and eligible denominator. The **Stockbee MM** tab on the Daily page surfaces the same daily counts in a market-monitor grid. The chart time-range selector covers 1M, 3M, 6M, and 1Y windows.

### StockBee market thresholds

StockBee eligibility uses fixed thresholds in each market's primary trading currency. These are rounded initial settings from a one-time cross-market calibration; they are maintained manually in the shared server-side policy and are not recalculated from daily FX or changing percentiles.

| Market | Currency | Minimum ADTV20 (local) | Minimum daily shares | Minimum raw reference price (local) |
|--------|----------|-----------------------:|---------------------:|------------------------------------:|
| US | USD | 250,000 | 100,000 | 5.00 |
| CA | CAD | 5,000 | 5,000 | 0.30 |
| DE | EUR | 5,000 | 300 | 8.00 |
| HK | HKD | 20,000 | 150,000 | 0.20 |
| IN | INR | 100,000 | 15,000 | 15.00 |
| JP | JPY | 8,000,000 | 50,000 | 500 |
| KR | KRW | 100,000,000 | 50,000 | 2,000 |
| TW | TWD | 3,500,000 | 400,000 | 20.00 |
| CN | CNY | 50,000,000 | 10,000,000 | 5.00 |

`ADTV20` is the 20-session mean of raw local close × shares traded. Monthly StockBee signals also require the raw close exactly 20 sessions earlier to meet the local reference-price floor. A listing whose currency differs from its market's policy currency is excluded from StockBee metrics, but it can still contribute to advance/decline, T2108, 52-week high/low, and ATR context indicators.

---

## Groups & Relative Rotation Graph

~197 IBD-style industry groups (and sector roll-ups), ranked per Market by the **average overall RS of their constituents** (min 3 eligible stocks). Group overall, 1M, and 3M RS are equal-weight means of the corresponding canonical stock ratings over the same eligible constituent set. The main Group Rank is based only on overall Group RS; the live and static tables also expose sortable **1M RS** and **3M RS** columns.

![IBD group rankings with movers](screenshots/group-rankings.png)
*Group Rankings — ranked table with top movers*

- **Movers** — rank change over 1W / 1M / 3M / 6M.
- **Group detail** — click a group row to open the detail modal. The **Overview** tab combines the one-year rank-history chart, 1W/1M/3M/6M rank-change cards, and the constituent-stock table with 30-day price and RS sparklines.
- **Constituent charts** — the **Charts** tab renders compact 6-month candlestick charts for the group's constituents, two charts per row on desktop and one per row on small screens.

![Group detail modal](screenshots/group-detail.png)
*Group detail — rank history, rank-change cards, and constituent stocks with price/RS sparklines*

![Group detail Charts tab with constituent stock charts](screenshots/group-detail-charts.png)
*Group detail Charts tab — constituent stock charts in a two-column grid*

### Relative Rotation Graph (RRG)

Plots each group's **RS-Ratio** (x, relative-strength level) against **RS-Momentum** (y, rate of change), both normalized around 100, with weekly tails (~8 weeks). Quadrants read clockwise:

- **Leading** (x≥100, y≥100) — strong and accelerating.
- **Weakening** (x≥100, y<100) — strong but momentum rolling over.
- **Lagging** (x<100, y<100) — weak and deteriorating.
- **Improving** (x<100, y≥100) — weak but momentum turning up.

**How the axes are computed** (weekly):

- **RS-Ratio (x)** — the group's weekly average RS rating → EMA (5-week) smoothing → z-score over a trailing 26 weeks → plotted as `100 + 5 × z`, clamped 80–120. Captures the *level* of relative strength.
- **RS-Momentum (y)** — the 4-week rate-of-change of RS-Ratio → EMA (3-week) smoothing → z-score over a trailing 13 weeks → `100 + 5 × z`, clamped 80–120. Captures whether that strength is *accelerating*.

A group needs ≥ 12 weeks of history to plot and ≥ 30 weeks for a non-provisional reading; the default tail shows the last 8 weeks.

The RRG transformation above is unchanged by `balanced-horizon-percentile-v2`; only its stored Group overall-RS input series changes. RRG history and rank-change comparisons read only balanced rows, so Group rows stored before the balanced cutover never enter them. Where balanced history is short, RRG reports insufficient history rather than mixing in older rows.

![RRG sector rotation with weekly tails](screenshots/rrg-rotation.png)
*RRG — sector rotation; full 197-group scope available from the same view*

---

## Stock Detail (`/stocks/:ticker`)

![Stock Detail — candlestick chart with moving averages and volume, ratings panel, theme chips, and expandable breakdowns](screenshots/stock-detail.png)
*Stock Detail — chart with moving averages and volume, the ratings/metrics panel, theme-membership chips, and expandable breakdown sections*

Symbol-level research view:

- **Chart** — OHLCV, 1mo–5y, with SMA 20/50/200, RSI(14), ATR.
- **Fundamentals** — market cap, sector/industry, EPS rating, growth, valuation metrics.
- **Technicals** — stage, Minervini score, VCP detection, MA alignment, ADR%, overall/1M/3M/12M RS and RS trend.
- **Market themes** — themes the stock currently belongs to.
- **Watchlist actions** and **validation history** (entry price, 1-/5-/20-/60-session returns, MFE/MAE, returns with a 7% stop).

---

## Backtest (`/validation`)

Deterministic follow-through check on the **top 10 fully scored stocks of each published scan run**, on **replayed Minervini picks**, and on **theme alerts** (breakout, velocity-spike). Outcomes come from cached OHLCV only, so results are reproducible.

- **Scan picks** — the 10 highest composite scores in each published run, ranked only among stocks both Minervini and CANSLIM scored. Rows only the IPO screener scored and non-common stock, which includes Exchange Traded Funds and closed-end funds, are never picks. Runs written before migration 0066 was deployed lack the typed score columns, so they yield no picks. A window that contains one, or whose 105-day overlap look-back does, reports the degraded reason `legacy_runs_without_typed_scores`. Backfilling the typed score columns and `hot_fields_stored` would restore those runs and clear the reason.
- **Market** — follows the header market selector. Picks come from runs published for that market, including symbols since delisted from the stock universe.
- **Theme alerts** — US only. Their entry timing follows the US session, so other markets show no alert events and the degraded reason `theme_alerts_us_only`. An alert ticker missing from the stock universe takes its market from its symbol suffix, else US.
- **Replay (Minervini)** — a separate source, `replay_pick`, that reaches back before published runs began and never mixes with scan picks. For each session with a completed Market RS run, it scores that run's symbols, funds excluded, with the Minervini screener alone, on stored prices and benchmark cut at that session and RS from that run. The session's picks are the 10 highest Minervini scores among stocks passing the template, ties by symbol. It is price-only, because CANSLIM, IPO and custom scores need fundamentals that have no history, so it is not the live composite: on 2026-10-13 to 10-15 and 10-29 none of its picks were in the published top 10. It is survivor-biased: the stored RS runs and prices cover only today's universe, so stocks delisted since are missing. The window is every session with a stored RS run, US from 2026-04-06, HK from 2026-04-08, JP and KR from 2026-04-17, and TW none. It scores every session with today's screener code, so sessions scored live before the stage-trend fix of 2026-10-22 (#671) differ from what the live screener produced then. On 2026-10-29 its picks and scores matched the live run's 10 best Minervini scores among non-fund template passes. Rows carry a definition version (`minervini-top10-v1`), and the page reads only the current one. With no rows for the market and window, the page reports `no_matching_replay_picks`.
- **Running the replay** — the table starts empty, and an operator fills it per market. Run one replay per market at a time: two overlapping runs on one market can abort on the unique rank constraint, though nothing is corrupted. Run it in a worker container rather than the API container, so a long replay stays off the process serving the app. `docker compose exec celery-general python -m app.scripts.replay_scan_picks --market US --dry-run` prints each session's picks and timing and writes nothing. On PostgreSQL every dry-run transaction is read-only. Run it again without `--dry-run` to write. `--start` and `--end` bound the sessions, and `--skip-existing` skips sessions that already have picks. Each session's picks replace its old ones in one transaction, so a rerun converges and an interrupted run resumes. A session fails when any symbol's scan errors or no benchmark candidate has a bar on that session. A failed session writes nothing, so its stored picks stay, its line reads `FAILED`, and the exit code is 1. It replays only sessions with a completed Market RS run, which are completed sessions, and it never fetches from a provider, so it is safe while a market is open. Off-hours is still the better time for a full replay, because it keeps one CPU core busy throughout. A US session took about 30 seconds (25 to 39, about 5,400 symbols), after about 25 seconds loading prices once (measured 2026-11-01), so all 145 US sessions take about 1 to 1.5 hours.
- **Lookback selector** — `30 / 90 / 180` days (default 90): which past signals to include.
- **Outcome horizons** — fixed **1-, 5-, 20- and 60-session** forward returns, entered at the next session's open and taken at the close of the horizon's last session, plus MFE/MAE over each horizon's window. Windows follow the market calendar, so an h-session horizon ends on the h-th trading session, counting the entry session as the first. A closed window with a session the cache has no usable bar for is skipped, not scored on shifted dates, and the page reports `incomplete_price_history`. The earliest scorable run is from 2026-10-13, so the 20- and 60-session samples stay small until runs are old enough: a US run first completes 20 sessions in November 2026 and 60 sessions in January 2027.
- **7% stop** — each horizon also reports the return with a stop 7% below the entry price. The first session that opens at or below the stop exits at that open, so a gap through the stop loses more than 7%. Otherwise the first session whose low reaches the stop exits at the stop, −7%. On the entry session only the low counts, since the entry was its open. A trade that never reaches the stop keeps its plain return. A zero or missing open or low never triggers the stop, and MFE/MAE skip zero or missing highs and lows.
- **Completed sessions only** — prices stop at the market's last completed trading day. While a session is open, the partial bar stored for today is ignored, so the newest picks show no outcome yet and count as pending. The calendar counts a session completed 30 minutes after its close, which can come before the after-close price refresh rewrites a bar fetched mid-session. Until that refresh, the newest picks can rest on a partial bar. When a symbol's cache lacks only the most recent completed session, its window ending on that session counts as pending, not skipped, so the evening gap before the refresh reaches its batch is not flagged as bad data. A symbol missing two or more trailing sessions has a stalled refresh: its closed windows are skipped and flagged `incomplete_price_history`. Past a market's verified calendar coverage, prices stop at the last verified date and the page reports `calendar_coverage_expired`.
- **Benchmark-relative returns** — each event's return minus the market benchmark's return over the same dates (benchmark open on the entry day to its close on the horizon's last session). The benchmark is the market candidate whose cached history ends latest, ties going to registry order (US: SPY, then IVV).
- **One window per symbol at each horizon** — a symbol picked again inside a counted pick's window counts once at that horizon. At 5, 20 and 60 sessions, an event counts only when it enters after the previous counted event's last session in that horizon for the same source and symbol, and a still-open window blocks later events. A pick repeated 10 sessions later therefore counts at 5 sessions but not at 20 or 60. The 1-session summary counts every event. Each summary reports its dropped count as `suppressed_overlapping`. The By Group figures apply the same rule at each horizon. Recent events keep the repeats. Each lists the horizons whose summaries count it (`counted_horizons`), and the table mutes its figures at the other horizons. A 5-session repeat is also labelled "repeat" (`counted: false`).
- **Counting before the lookback** — for scan picks and theme alerts, events from up to 105 days before the lookback start (one 60-session window plus 21 days for exchange holidays) take part in the overlap rule, so a pick before it, even one whose window spans a long exchange holiday, still blocks the repeats inside its window. Those earlier picks appear in no metric or list. Counting is exact only while no symbol has a chain of overlapping picks reaching further back than that look-behind. An older pick decides whether the next one counts, and so whether that one blocks a pick inside the lookback. Every pick since 2026-10-13 joins the rule through 2027-02-25 at the 30-day lookback, and later at longer ones. The exact fix replays every earlier pick of the window's symbols, which means ranking every earlier run. Replay picks are already stored, so their overlap rule runs over every stored pick for the market, and their counting is exact.
- **Metrics** — per horizon: sample size, positive rate (share of events with a return > 0), average and median return, average and median excess over the benchmark with the number of events they cover (`excess_sample_size`, shown as `n=`), average and median return with the 7% stop, and the share of the sample that hit the stop (`stopped_out_rate`). The benchmark and MFE/MAE figures ignore the stop. Skipped (`skipped_missing_history`) counts closed windows the cache cannot score, and Pending (`pending_windows`) counts windows whose last session has not completed, or is the most recent completed session when that is the only one the symbol's cache lacks. A zero or missing close on a window's last session leaves it skipped.
- **By Group** — the horizon metrics split by one attribute at a time, over every event the headline cards count, winners and losers alike. Scan picks group by rating, stage, action state, setup pattern and extension. Replay picks group by stage, RS band and extension. Theme alerts group by alert type, severity and extension. Extension is how far the close of the session before the entry sits above the average close of the 50 market sessions ending there. That is the run's as-of date for a pick, and the session before the entry for an alert, so no bar after the position opens is used. It is banded as below 50DMA, 0-10%, 10-20%, 20-30% and 30%+. Each band holds its lower edge, so a close exactly 20% above the average is 20-30%. An event has no extension group when any of those 50 sessions lacks a cached bar or has a zero or missing close, rather than an average stretched over the gap. An event with no value for an attribute is left out of that attribute's groups. Each group follows the headline cards' overlap rule, pending windows and stop. A horizon picker (1, 5, 20 or 60 sessions, default 20) sets the window every row shows: sample, positive rate, average return, average excess over the benchmark without the stop, average return with the 7% stop, and the share stopped out. When the benchmark covers fewer events than the sample, the excess figure is followed by the number it covers, such as `-3.1% (n=12)`. Action states and setup patterns show their display names, such as Setup Ready and Cup With Handle. A row is greyed when its window is thin: fewer than 20 events, or fewer than 5 effective dates, which weigh each entry session by how many events it holds so one busy day counts as about one. Hovering it shows "Small sample" or "Few dates", whichever applies. Each headline card with a closed window carries the same label when it is thin. The table is on this page only. A stock's Historical Validation leaves it out, because one window per symbol caps a single symbol at about 13 counted picks a year at 20 sessions, too few for any group to reach 20.
- **Freshness** — the latest published run for the selected market, and the latest replayed session for it (`latest_replay_as_of_date`). The replay is a backfill an operator reruns, so the Replay note shows that date as "Replayed through", or says nothing has been replayed for the market. Once the newest replayed session falls outside the lookback, the Replay view reports `no_matching_replay_picks`. Degraded-reason flags come from the events the summaries count: price history is missing (`missing_price_cache`), a cached history has no usable bar for a session of a closed window (`incomplete_price_history`), or the benchmark lacks a bar on an event's dates (`missing_benchmark_prices`).

---

## Themes (`/themes`)  *(feature-gated)*

AI-assisted market-narrative discovery.

![Theme discovery — rankings, emerging themes, sources](screenshots/themes.png)
*Themes — momentum rankings, emerging themes, source controls*

- **Sources** — Substack/news RSS, Twitter/X, Reddit (operator-managed, per-pipeline).
- **Extraction** — Minimax (primary), Gemini/Z.AI (fallback) extract theme name, tickers, sentiment, and confidence from ingested articles.
- **Dedup & merge** — embedding similarity + LLM verification; ambiguous pairs go to a human **merge-review** queue, new themes to a **candidate-review** queue.
- **Ranking signals** — mention counts (1d/7d/30d) and velocity (7d/30d ratio); equal-weight basket price returns (1d/1w/1m); RS vs SPY; breadth (% of constituents above 50/200-DMA); internal correlation.
- **Lifecycle** — candidate → active → dormant / reactivated / retired; surfaced as emerging / trending / fading.
- **Alerts** — new theme, velocity spike (≥ 3×), breakout (constituent RS > 70).
- **Pipeline controls** — source CRUD, and on-demand ingest / extract / metrics runs.

> Not to be confused with the user-curated **Themes** subtab on the Daily page, which is a personal Theme → Subgroup → Ticker tracker.

---

## Assistant (`/chatbot`)  *(feature-gated)*

LLM-backed research assistant (Groq by default) using an agent + tool-executor pattern — it answers from live app data, not just the model's training.

![AI research chatbot](screenshots/chatbot.png)
*Assistant — conversational research over live app data*

- **Tools** — market overview, daily digest, breadth snapshot, find candidates, explain symbol, stock lookup/snapshot, group rankings, theme state, watchlist snapshot/add, compare feature runs, task status.
- **Web sources** — the assistant prompt tells Hermes to search the web only when app data is missing or stale; links in its reply show as citations. Web search keys (`TAVILY_API_KEY` / `SERPER_API_KEY` / `FIRECRAWL_API_KEY`) go to Hermes, not the backend.
- **Persistence** — conversation history with folders.
- **Watchlist actions** — add-to-watchlist with a preview of addable/existing/invalid symbols.

---

## Operations (`/operations`)

Open Operations when the header chip warns, a scan is blocked by a refresh, or bootstrap looks stalled. It exposes runtime activity, telemetry alerts, the queue/job inventory, worker leases/ownership, and cancellable jobs. Detailed runtime and worker guidance: [Operations Guide](OPERATIONS.md).

Market calendars are checked by a weekly audit. Calendar-age warnings do not block
builds or publication. A calculation stops only when its requested calculation date
is beyond verified official coverage, at which point an
operator must import the exchange's newly published schedule and advance the
Market's coverage manifest. Provisional calendars through 2030 remain visible
for planning but are not treated as official verification.

---

## Methodology reference

| Signal | Threshold / window |
|--------|--------------------|
| RS rating | Same-set excess-return percentiles: 1M 20% · 3M 30% · 6M 20% · 9M 15% · 12M 15%; weighted score re-ranked to overall 1–99 |
| Breadth daily mover | ±4% vs prior close |
| Breadth momentum | ±13% / 34d · ±25% / 21d & 63d · ±50% / 21d |
| Group universe | ~197 IBD groups; overall/1M/3M are equal eligible-constituent means (min 3), ranked by overall only |
| RRG axes | RS-Ratio = EMA(5w)→z(26w); RS-Momentum = 4w-ROC→EMA(3w)→z(13w); both `100 + 5z`, clamp 80–120 |
| Health stance | 0–100 from base 50 → Power Trend / Confirmed / Under Pressure / Caution / In Cash |
| Composite rating | Strong Buy ≥ 80 · Buy ≥ 70 · Watch ≥ 60 · Pass < 60 |
| Backtest | lookback 30/90/180d · outcomes at 1, 5, 20 & 60 sessions · 7% stop, gap-through exits at the open |
| Theme alerts | new theme · velocity ≥ 3× · constituent RS > 70 |

---

*For educational and research purposes only — not financial advice.*
