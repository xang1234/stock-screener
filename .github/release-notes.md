# Stock Scanner v2.0.1

Stock Scanner v2.0.1 makes new US installs work again. Finviz redesigned its screener pages, so v2.0.0 cannot read the US stock list and a first-run bootstrap stops there (#733). It also corrects several fundamentals shown for US, Korean, Chinese and other non-US stocks, and adds the economic theme research pages finished since v2.0.0.

## Bug fixes

### US data
- The US universe and fundamentals are read from the redesigned Finviz pages (#924, #928). v2.0.0 fails with `Finviz read of 'exch_nyse' found 0 of ... rows`.
- A long US fundamentals refresh saves its place and continues in a new run, instead of starting again after a timeout or restart (#924).
- The weekly US data stores every number the Finviz screener shows, including P/E and return on equity (#929).
- The weekly US build runs again on another runner when Finviz refuses the first one (#931).

### Fundamentals in every market
- Return on equity, margins and debt/equity are stored in one unit. Korean and Chinese return on equity and margins were 100 times too low, and debt/equity in nine other non-US markets was 100 times too high (#935).
- The custom scan's debt/equity limit now fails a stock that has no debt/equity figure. It used to pass with full points (#935).
- The "Institutional ownership has faded" caution no longer appears just because the data provider changed (#937).

### Korea
- The Korean stock list loads again, and a list with only half the market is refused (#930).
- Shares whose code contains letters, such as `0001A0`, are included and priced (#936).

### Themes and Social
- Saved reads are reused for attachment evidence, and repeated dispatches are merged (#913).
- Claude can prepare live attachments, and a script requeues failed ones (#915).

## New in economic themes

- A redesigned themes overview, ranked and filterable, with a research page for each theme at `/themes/:themeId` (#891, #903, #906, #909, #910).
- Theme companies joined to scan results, with a market confirmation strip, a handoff to Scan and bulk watchlist saves (#904, #905, #907, #908).
- Theme history as it stood on a past date, and equal-weight theme baskets charted over time (#893, #900–#902, #918, #920).
- Following themes on your device, a relationship explorer, a rotation view and a daily evidence briefing (#917, #919, #921, #922).
- Optional usage measurement, off by default (#890, #892, #899).

## Deployment

Release images are published to GHCR under the `v2.0.1` tag:

- `ghcr.io/<owner>/stockscreenclaude-backend:v2.0.1`
- `ghcr.io/<owner>/stockscreenclaude-frontend:v2.0.1`

Update your checkout to `v2.0.1` first (`git fetch --tags && git checkout v2.0.1`). Then set `APP_IMAGE_TAG=v2.0.1`, pull the images and recreate the services with your normal Docker Compose command, or run `APP_IMAGE_TAG=v2.0.1 scripts/quickstart.sh`.

## Upgrade notes

- **Migrations:** startup applies revisions `0088` to `0092`. They add tables for theme events, history, market summaries and baskets.
- **Corrected figures arrive with the weekly data.** Non-US fundamentals keep their old units until the first weekly build made with this release has been imported. China needs at least two builds, because one build does not reach every stock.
- **US ownership change:** the 90-day institutional ownership change shows `-` for about 90 days after the first import of Finviz figures.
- **New optional settings:**
  - `LIVE_ATTACHMENT_PROVIDER` (default `auto`) uses `ANTHROPIC_API_KEY` when it is set, otherwise `OPENCODE_GO_API_KEY`. `LIVE_ATTACHMENT_ANTHROPIC_MODEL` picks the Claude model.
  - `THEME_MEASUREMENT_ENABLED` and the other `THEME_MEASUREMENT_*` settings, off by default.
- **Upgrading from v1.6.0 or earlier:** read the [v2.0.0 notes](https://github.com/xang1234/stock-screener/releases/tag/v2.0.0) first. They list the breaking changes and the new `redis-cache` service.

**Full changelog:** https://github.com/xang1234/stock-screener/compare/v2.0.0...v2.0.1
