"""Read a whole Finviz screener filter despite its 1,000-row cap.

Finviz answers anonymous screener requests past row 1,000 (``r > 1000``) with
HTTP 403, whatever the sort order, so NYSE funds (~3,200 rows) and NASDAQ
stocks (~3,400) cannot be paged in one query. Each pass reads to its natural
end (a short page), so a listing added mid-read cannot push a row past it. A
slice of up to 980 rows is read ascending; up to 1,980, from both ends with a
page of overlap; a bigger one is split by the next filter dimension,
recursively. Any read that cannot account for every row raises FinvizReadError
rather than return a partial list: the universe refresh would deactivate the
missing symbols.

Since mid-October 2026 an exchange spans two screeners, ``/screener/stocks``
and ``/screener/etf`` (ETFs and closed-end funds), and both render a div grid
plus a JSON island instead of ``table.screener_table``.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from finvizfinance.util import web_scrap

from ..domain.universe.ingestion import is_fund_industry

logger = logging.getLogger(__name__)

FINVIZ_SCREENER_URL = "https://finviz.com/screener/{screener}"
FINVIZ_OVERVIEW_VIEW = 111
FINVIZ_EXCHANGE_FILTER_CODES = {
    "AMEX": "amex",
    "NASDAQ": "nasd",
    "NYSE": "nyse",
}
FINVIZ_ROW_CAP = 1000
FINVIZ_PAGE_SIZE = 20
# Largest slice read from both ends with a page of overlap between the passes;
# the overlap absorbs a listing inserted between them.
TWO_ENDED_MAX_ROWS = 2 * FINVIZ_ROW_CAP - FINVIZ_PAGE_SIZE
# Largest slice read from one end: its natural end stays a page inside the cap.
ONE_ENDED_MAX_ROWS = FINVIZ_ROW_CAP - FINVIZ_PAGE_SIZE

# Each dimension: (filters that partition the parent, catcher filters). Finviz's
# u/o presets both exclude their boundary (a NASDAQ ETF at exactly $100 matched
# neither 50to100 nor o100 on 2026-10-05), so when a split comes up short the
# catchers, bands just wide enough to contain the boundary value, are read as
# well. A catcher must itself stay under TWO_ENDED_MAX_ROWS: on 2026-12-19 NYSE
# had 1,147 funds over $40 but 2,027 under $100 and 100K shares.
SplitDimensions = Sequence[tuple[Sequence[str], Sequence[str]]]
_PRICE_AND_VOLUME: SplitDimensions = (
    (("sh_price_u50", "sh_price_o50"), ("sh_price_o40",)),  # catches exactly $50
    (("sh_avgvol_u100", "sh_avgvol_o100"), ("sh_avgvol_o50",)),  # catches exactly 100K
)
STOCK_SPLIT_DIMENSIONS: SplitDimensions = (
    (
        tuple(
            f"sec_{sector}"
            for sector in (
                "basicmaterials",
                "communicationservices",
                "consumercyclical",
                "consumerdefensive",
                "energy",
                "financial",
                "healthcare",
                "industrials",
                "realestate",
                "technology",
                "utilities",
            )
        ),
        (),
    ),
    *_PRICE_AND_VOLUME,
)
# The ETF screener ignores sec_* and answers with the whole list, so it must
# never be split by sector.
FUND_SPLIT_DIMENSIONS: SplitDimensions = _PRICE_AND_VOLUME

# Grid labels that differ from the column names the app has always used.
_COLUMN_ALIASES = {"Change %": "Change"}
# What the universe refresh stores; without them it would blank new listings.
_STOCK_OVERVIEW_COLUMNS = {"Company", "Sector", "Industry", "Market Cap"}

# Industry of a fund whose type is missing or new; is_fund_industry accepts it.
_DEFAULT_FUND_INDUSTRY = "Exchange Traded Fund"

FetchPage = Callable[[str, str, int], Any]


class FinvizReadError(RuntimeError):
    """Finviz could not be read completely; callers treat it like a provider outage."""


class FinvizSliceTooLarge(FinvizReadError):
    """A slice still exceeds what two-ended reading covers after every split."""


class FinvizIncompleteRead(FinvizReadError):
    """A read cannot account for every row its filter matches."""


def _page_data(soup: Any) -> dict[str, Any] | None:
    """The page's JSON result island, or None on a page that is not a screener answer."""
    island = soup.find("script", attrs={"type": "application/json", "data-ssr-props": True})
    if island is None:
        return None
    try:
        data = json.loads(island.get_text()).get("data")
    except (ValueError, AttributeError):
        return None
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        return data
    return None


def screener_total(soup: Any) -> int | None:
    """Rows matching the page's filters, or None if the page shows no row total."""
    total = (_page_data(soup) or {}).get("totalCount")
    return total if isinstance(total, int) else None


def _row_details(data_rows: list[Any]) -> dict[str, dict[str, Any]]:
    """The JSON island's text fields by ticker."""
    details = {}
    for position, data_row in enumerate(data_rows, start=1):
        text = data_row.get("text") if isinstance(data_row, dict) else None
        ticker = text.get("ticker") if isinstance(text, dict) else None
        if not ticker or not isinstance(ticker, str):
            raise FinvizIncompleteRead(
                f"Finviz metadata for row {position} of the page has no readable ticker"
            )
        details[ticker] = text
    return details


def parse_screener_rows(
    soup: Any, *, unknown_fund_types: dict[str, str] | None = None
) -> list[dict[str, str]]:
    """One ``{column label: cell text}`` dict per result row of a screener page.

    The ETF screener has no Sector or Industry column; funds get the values the
    combined screener used to show ("Financial" and e.g. "Exchange Traded Fund"),
    which is how the rest of the app recognises a fund. Pass ``unknown_fund_types``
    for a page of that screener: a fund whose type is missing or new gets a generic
    fund industry instead of passing for a common stock, and is added to it as
    ``{ticker: raw type}``.
    """
    data = _page_data(soup)
    if data is None:
        return []
    headers = soup.find_all(attrs={"role": "columnheader"})
    labels = {
        header.get("data-column-id"): label.get_text(strip=True)
        for header in headers
        if (label := header.find(class_="fv-table_header-label"))
    }
    labels.pop("row", None)  # the "No." column
    details = _row_details(data["rows"])
    rows = []
    for grid_row in soup.find_all(attrs={"role": "row", "data-row-key": True}):
        row = {
            _COLUMN_ALIASES.get(label, label): cell.get_text(strip=True)
            for cell in grid_row.find_all(attrs={"role": "gridcell"})
            if (label := labels.get(cell.get("data-column-id")))
        }
        if len(row) != len(headers) - 1:  # all but "No."
            # Publishing rows with missing columns would blank names and sectors.
            raise FinvizIncompleteRead(
                f"Finviz row {grid_row['data-row-key']!r} shows {len(row)} of "
                f"{len(headers) - 1} columns"
            )
        # The ticker cell's text starts with the logo's letter ("AAA" for AA).
        row["Ticker"] = grid_row["data-row-key"]
        detail = details.get(row["Ticker"])
        if detail is None:
            raise FinvizIncompleteRead(f"Finviz row {row['Ticker']!r} has no metadata")
        security_type = str(detail.get("securityType") or "")
        if unknown_fund_types is not None and not is_fund_industry(security_type):
            if "Sector" in row or security_type == "Stock":
                # The stock screener's grid or type; labelling it would make a stock a fund.
                raise FinvizIncompleteRead(
                    f"Finviz fund screener shows stock row {row['Ticker']!r}"
                )
            unknown_fund_types[row["Ticker"]] = repr(detail.get("securityType"))
            security_type = _DEFAULT_FUND_INDUSTRY
        if is_fund_industry(security_type):
            row.update(
                Sector="Financial",
                Industry=security_type,
                Country=detail.get("country") or "",
            )
        rows.append(row)
    return rows


def read_exchange(exchange: str, *, view: int = FINVIZ_OVERVIEW_VIEW) -> list[dict[str, str]]:
    """Every row of an exchange in screener ``view``.

    The overview covers stocks and funds. Other views list stocks only: the ETF
    screener answers them with its overview columns.
    """
    screeners = [("stocks", STOCK_SPLIT_DIMENSIONS)]
    if view == FINVIZ_OVERVIEW_VIEW:
        screeners.append(("etf", FUND_SPLIT_DIMENSIONS))
    filters = f"exch_{FINVIZ_EXCHANGE_FILTER_CODES[exchange]}"
    rows: dict[str, dict[str, str]] = {}
    unknown_fund_types: dict[str, str] = {}
    for screener, dimensions in screeners:
        url = FINVIZ_SCREENER_URL.format(screener=screener)

        def fetch_page(filters: str, order: str, first_row: int, url: str = url) -> Any:
            params: dict[str, Any] = {"v": view, "f": filters, "o": order}
            if first_row > 1:
                params["r"] = first_row
            return web_scrap(url, params)

        screener_rows = read_screener(
            filters,
            fetch_page,
            parse_rows=partial(
                parse_screener_rows,
                unknown_fund_types=unknown_fund_types if screener == "etf" else None,
            ),
            row_key=lambda row: row["Ticker"],
            dimensions=dimensions,
        )
        if not screener_rows:
            # Every US exchange lists both; an empty half would drop its symbols.
            raise FinvizIncompleteRead(f"Finviz {screener} screener lists no rows for {exchange}")
        if screener == "stocks" and view == FINVIZ_OVERVIEW_VIEW:
            missing = set().union(
                *(_STOCK_OVERVIEW_COLUMNS - row.keys() for row in screener_rows)
            )
            if missing:
                raise FinvizIncompleteRead(
                    f"Finviz stock overview for {exchange} lacks {', '.join(sorted(missing))}"
                )
        rows.update((row["Ticker"], row) for row in screener_rows)
    if unknown_fund_types:
        types = ", ".join(f"{t}: {n}" for t, n in Counter(unknown_fund_types.values()).items())
        logger.warning(
            "Finviz lists %d %s funds of unknown type (%s), stored as %r, such as %s",
            len(unknown_fund_types),
            exchange,
            types,
            _DEFAULT_FUND_INDUSTRY,
            ", ".join(sorted(unknown_fund_types)[:5]),
        )
    return list(rows.values())


def read_screener(
    base_filters: str,
    fetch_page: FetchPage,
    *,
    parse_rows: Callable[[Any], list[dict[str, Any]]],
    row_key: Callable[[dict[str, Any]], str],
    total_of: Callable[[Any], int | None] = screener_total,
    pause: Callable[[], Any] = lambda: time.sleep(1),
    dimensions: SplitDimensions = STOCK_SPLIT_DIMENSIONS,
) -> list[dict[str, Any]]:
    """All rows matching ``base_filters``, one per ``row_key``.

    ``fetch_page(filters, order, first_row)`` returns one screener page, where
    ``order`` is ``"ticker"`` or ``"-ticker"`` and ``first_row`` is Finviz's
    1-based ``r``. ``pause`` runs before every request (the Finviz rate budget).
    """
    rows_by_key: dict[str, dict[str, Any]] = {}

    def fetch(filters: str, order: str, first_row: int) -> Any:
        pause()
        return fetch_page(filters, order, first_row)

    def read_pages(
        filters: str, order: str, rows: list[dict[str, Any]], limit: int
    ) -> list[dict[str, Any]]:
        """Page on until a short page (the natural end), ``limit`` rows or the cap.

        Reading to the end rather than to the advertised count picks up rows a
        listing added mid-read shifted onto a later page.
        """
        last_page_rows = len(rows) if rows else FINVIZ_PAGE_SIZE
        next_row = len(rows) + 1
        while (
            last_page_rows == FINVIZ_PAGE_SIZE
            and len(rows) < limit
            and next_row <= FINVIZ_ROW_CAP
        ):
            page_rows = parse_rows(fetch(filters, order, next_row))
            last_page_rows = len(page_rows)
            rows = rows + page_rows
            next_row += FINVIZ_PAGE_SIZE
        return rows

    def visit(filters: str, remaining: SplitDimensions) -> int:
        first_page = fetch(filters, "ticker", 1)
        first_rows = parse_rows(first_page)
        total = total_of(first_page)
        if total is None:
            # Not a screener answer (e.g. an HTTP-200 challenge page): reading it as
            # empty would drop the slice from an otherwise complete read.
            raise FinvizIncompleteRead(f"Finviz page for {filters!r} shows no row total")
        if total > TWO_ENDED_MAX_ROWS:
            if not remaining:
                raise FinvizSliceTooLarge(
                    f"Finviz slice {filters!r} has {total} rows; no filter left to split it "
                    f"below {TWO_ENDED_MAX_ROWS}"
                )
            values, catchers = remaining[0]
            children = sum(visit(f"{filters},{value}", remaining[1:]) for value in values)
            if children < total:
                # Overlapping rows are deduplicated; the final distinct check still guards.
                children += sum(visit(f"{filters},{value}", remaining[1:]) for value in catchers)
            if children < total:
                raise FinvizIncompleteRead(
                    f"Finviz split of {filters!r} covers {children} of {total} rows"
                )
            return total

        # Read to the natural end; up to ONE_ENDED_MAX_ROWS that end stays inside the
        # cap even if listings are added mid-read. Bigger slices are also read from
        # the far end, with a page of overlap.
        # An empty first page is the whole slice; paging on would refetch page 1.
        rows = read_pages(filters, "ticker", first_rows, FINVIZ_ROW_CAP) if first_rows else []
        if total > ONE_ENDED_MAX_ROWS:
            rows += read_pages(filters, "-ticker", [], total - FINVIZ_ROW_CAP + FINVIZ_PAGE_SIZE)
        slice_rows = {key: row for row in rows if (key := row_key(row))}
        if len(slice_rows) < total:
            # Short pages, keyless rows or ordering drift between page requests.
            raise FinvizIncompleteRead(
                f"Finviz read of {filters!r} found {len(slice_rows)} of {total} rows"
            )
        rows_by_key.update(slice_rows)
        return total

    total = visit(base_filters, dimensions)
    if len(rows_by_key) < total:
        # A ticker reclassified mid-read can fill two split slices while another is missed.
        raise FinvizIncompleteRead(
            f"Finviz read of {base_filters!r} found {len(rows_by_key)} of {total} rows"
        )
    return list(rows_by_key.values())
