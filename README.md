# Stock Screener 🇺🇸 🇨🇳 🇭🇰 🇯🇵 🇰🇷 🇹🇼 🇮🇳 🇩🇪 🇨🇦 🇸🇬 🇲🇾 🇦🇺

**Technical & fundamental scans, market breadth, group rankings, theme discovery, and AI research**

Covers **US, Hong Kong, India, Japan, Korea, Taiwan, mainland China A-shares, Germany, Canada, Singapore, Malaysia, and Australia**.

<p align="center">
  <img src="docs/gifs/scan-workflow.gif" width="72%" alt="Live app tour — Daily Snapshot, multi-screener Scan with stock detail, Group rankings, the Relative Rotation Graph, and the Stock Matrix">
  <img src="docs/gifs/static-site-mobile-tour.gif" width="26.4%" alt="Phone tour of the static site — Daily Snapshot, Scan stock cards with a chart, Market Breadth, and the sector Relative Rotation Graph, using the bottom tab bar">
</p>

*Live app: Daily → Scan → stock detail → Groups → RRG → Stock Matrix · Mobile static site: Daily → Scan cards → Breadth → RRG*

## Use it without installing

Read-only daily snapshot on GitHub Pages, updated after market close: **[xang1234.github.io/stock-screener](https://xang1234.github.io/stock-screener/)**

- **[Browse by market](https://xang1234.github.io/stock-screener/explore/)**: plain-HTML pages for every scannable stock, main screens, group rankings, and breadth in all 12 markets.
- **[Forward-return scoreboard](https://xang1234.github.io/stock-screener/#/scoreboard)**: 5/20/60-session price returns (before costs) and benchmark beat rates for new preset-screen entries since Oct 2026; thin samples are labeled ([details](docs/STATIC_SITE.md#forward-return-scoreboard)).
- **Factor attribution** (US, Japan, Hong Kong): below the scoreboard, tracks risk-adjusted alpha, growth-of-100, and factor exposures for the daily top-10 Minervini picks (distinct from the new-entry row). US uses Fama-French + momentum (~2-month lag); Japan and Hong Kong use the local market ([details](docs/STATIC_SITE.md#factor-attribution)).

See the **[Static Site Guide](docs/STATIC_SITE.md)** for what works in static mode.

## Use it from your terminal

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uvx stockscreen-mcp screen minervini --market US
```

Add `--tradingview` to export a TradingView-ready watchlist (skips Malaysia and Beijing listings). Other commands: **[stockscreen-mcp](stockscreen-mcp/#use-it-from-the-terminal)**.

## Ask your AI assistant

Query the daily data from Claude, Cursor, VS Code, or any MCP client via **[stockscreen-mcp](stockscreen-mcp/)** (no API keys or server needed):

```bash
claude mcp add stockscreen -- uvx stockscreen-mcp
```

Example: *"Which US stocks pass the Minervini trend template today, and which are in top-20 industry groups?"* Covers screens, RS ratings, market health, breadth, and group rankings for all 12 markets.

## Features

- **12 markets**: independent data, scans, and exchange calendars.
- **Multi-methodology screens**: Minervini, CANSLIM, IPO, Volume Breakthrough, and more, with composite scoring.
- **Market Health & Exposure**: regime overlay for position sizing and risk posture.
- **Market Breadth**: StockBee movers and trend windows, advance/decline and new-high/new-low bars, T2108, benchmark overlay, and history heatmap.
- **Industry groups, RRG & Matrix**: RS-ranked groups (1W/1M/3M/6M movers and constituents), RRG charts (RS-Ratio vs RS-Momentum: Leading → Weakening → Lagging → Improving), and Matrix Grid/Clusters colored by 1D/1W/1M change or Stock RS.
- **Watchlists & Themes**: RS/price sparklines, multi-period change bars, drag-and-drop folders, and full-screen chart navigation.
- **Theme discovery**: AI extraction from RSS, Twitter/X, and news feeds; tracks trending vs. emerging themes and momentum alerts.
- **AI research chatbot**: LLM assistant with optional web search and persistent chat history.
- **Operations**: startup bootstrap, runtime status, and console for queues, jobs, and telemetry.
- **Options Command Center**: opt-in US options analytics for current top Candidates and Leaders (gamma, volatility, skew, activity, and ticker history).
- **Backtest**: validates published scan picks and theme alerts against price history.

![Market Health and Exposure](docs/screenshots/health-exposure.jpg)
*Market Health and Exposure*

![Scan results with composite scores, RS sparklines, multi-screener ratings, and classification columns](docs/screenshots/scan-results.png)
*Scan results table*

![Group relative-strength rankings with movers and the rankings table](docs/screenshots/group-rs-table.png)
*Group RS: industry rankings, RS stats, and rank movers*

![Relative Rotation Graph — sector rotation with direction-arrowed weekly tails](docs/screenshots/rrg-rotation.png)
*RRG: sector rotation with arrowed weekly tails (switchable to all 197 groups)*

![Stock Matrix Grid colored by one-week change](docs/screenshots/group-matrix-grid.png)
*Matrix Grid: sector/IBD industry rows, market-cap columns, stock tiles*

![Stock Matrix Clusters colored by one-month change](docs/screenshots/group-matrix-clusters.png)
*Matrix Clusters: market-cap bubbles colored by 1D/1W/1M change or Stock RS, live and static ([Group Matrix Guide](docs/GROUP_MATRIX_README.md))*

*Market Breadth: A/D and new-high/new-low bars, SPY overlay, and primary/secondary/context history heatmap*

![Market Breadth overview with health bars and SPY overlay](docs/screenshots/breadth-chart.jpg)

![Market Breadth recent-history heatmap](docs/screenshots/breadth-history.jpg)

![Options Command Center — current liquid Candidates and Leaders ranked by estimated gamma exposure](docs/screenshots/options-command-center.png)
*Options Command Center: Gamma, Volatility, Skew, and Activity views ([Options Command Center Guide](docs/OPTIONS_COMMAND_CENTER.md))*

**Typical flow:** sign in → bootstrap → Daily → Scan → stock detail → Operations → Backtest. Full tour: **[Live App Guide](docs/LIVE_APP_GUIDE.md)**.

## Quickstart (Docker)

Requires Docker and Python 3.11+. `scripts/quickstart.sh` pulls matching images, creates `.env.docker` with a generated password, and waits for healthy services:

```bash
git clone https://github.com/xang1234/stock-screener.git
cd stock-screener
scripts/quickstart.sh
# Open the printed URL (http://localhost) and log in with the printed password
```

Override markets or port with `ENABLED_MARKETS=US,HK FRONTEND_PORT=8080 scripts/quickstart.sh`. Re-run after `git pull` to upgrade, or after adding an LLM key (e.g. `GROQ_API_KEY`) to `.env.docker` for the chatbot. CI runs this install on every `main` build and release tag before publishing a GitHub Release.

First launch opens a **bootstrap screen** (no pre-seeded DB needed): pick a primary market for startup defaults and optionally queue others in the background. Start with one market to keep the first run fast, then add more later.

- **Homelab / VPS / local-dev compose / GHCR options:** [Docker Deployment](docs/INSTALL_DOCKER.md)
- **Building from source:** [Development Guide](docs/DEVELOPMENT.md)
- **Bootstrap stages, stale/failure handling, re-runs:** [Operations Guide](docs/OPERATIONS.md)

## Configuration

Scanning and core features need **no API keys**; the AI chatbot needs at least one LLM key.

| Provider | Env Var | Free Tier | Notes |
|----------|---------|-----------|-------|
| Groq | `GROQ_API_KEY` | Yes | Default for chatbot and research |
| Gemini | `GEMINI_API_KEY` | Yes | Extraction fallback |
| Minimax | `MINIMAX_API_KEY` | No | Primary theme-extraction provider |
| Z.AI | `ZAI_API_KEY` | No | Optional alternate provider |

Optional web-search keys (`TAVILY_API_KEY`, `SERPER_API_KEY`) are used only by the Hermes assistant sidecar, not the backend. Full reference: **[Environment Variables](docs/ENVIRONMENT.md)**.

## Application pages

| Route | Page | Description |
|-------|------|-------------|
| `/` | Daily | Daily Snapshot, Key Markets, Themes, Watchlists, Stockbee MM |
| `/scan` | Bulk Scanner | Multi-market scanner with 80+ filters, market badges, CSV export |
| `/breadth` | Market Breadth | StockBee-style breadth indicators and trends |
| `/groups` | Group Rankings | IBD industry rankings, movers, RRG, and Stock Matrix (Grid/Clusters) |
| `/validation` | Backtest | Deterministic validation of scan picks and theme alerts |
| `/themes` | Themes | AI theme discovery, review queues, pipeline controls (feature-gated) |
| `/chatbot` | Assistant | AI research assistant with web search and watchlist actions (feature-gated) |
| `/stocks/:ticker` | Stock Detail | Charts, fundamentals, themes, watchlist actions, validation history |
| `/operations` | Operations | Runtime status, queue/job inventory, telemetry alerts, safe job controls |
| `/options` | Options Command Center | US Candidate/Leader options analytics (feature-gated; read-only in static mode when published) |
| `/options/:symbol` | Options Detail | Strike structure, model-estimated GEX, IV smile, and discontinuous observed history |

## Tech stack

**Backend:** FastAPI, SQLAlchemy, Alembic, Celery, Redis, PostgreSQL
**Frontend:** React 18, Vite, Material-UI, TanStack Query / Table, Recharts
**Data:** yfinance, Finviz, SEC EDGAR, official X API (optional)

## Documentation

| Guide | Audience |
|-------|----------|
| [Live App Guide](docs/LIVE_APP_GUIDE.md) | Live app users |
| [Group Matrix Guide](docs/GROUP_MATRIX_README.md) | Grid/Clusters, return periods, Stock RS, coverage, live/static |
| [Operations Guide](docs/OPERATIONS.md) | Live-app operators and maintainers |
| [Static Site Guide](docs/STATIC_SITE.md) | Static demo users and maintainers |
| [Options Command Center](docs/OPTIONS_COMMAND_CENTER.md) | Options cohort, metrics, history, and limitations |
| [Docker Deployment](docs/INSTALL_DOCKER.md) | Server, homelab, VPS users |
| [Development Guide](docs/DEVELOPMENT.md) | Contributors, developers |
| [Architecture](docs/ARCHITECTURE.md) | System design |
| [Environment Variables](docs/ENVIRONMENT.md) | Configuration reference |
| [MCP Integration](docs/MCP_INTEGRATION.md) | AI copilot workflows (21 tools, 3 resources, 4 prompts; stdio / Streamable HTTP) |
| [Backend API & Architecture](backend/README.md) | Backend developers |
| [Frontend Components](frontend/README.md) | Frontend developers |
| [Contributing](CONTRIBUTING.md) | How to contribute |

## Disclaimer

For educational and research purposes only, not financial advice. Do your own research and consult a licensed financial advisor before investing.

## License

Released under the [Apache License 2.0](LICENSE).
