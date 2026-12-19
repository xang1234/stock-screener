"""Reading whole Finviz screener filters through its 1,000-row cap."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from bs4 import BeautifulSoup
from bs4.element import Script

from app.domain.universe.ingestion import is_fund_industry
from app.services import finviz_screener_slices as slices

FINVIZ_PAGES = Path(__file__).parents[1] / "fixtures" / "finviz"


def _row(ticker, *, sector="technology", price=10.0, avgvol=50.0):
    return {"ticker": ticker, "sector": sector, "price": price, "avgvol": avgvol}


def _matches(row, token):
    kind, _, value = token.partition("_")
    if kind == "exch":
        return True
    if kind == "sec":
        return row["sector"] == value
    if token.startswith("sh_price_"):
        bound = float(token[len("sh_price_") + 1:])
        return row["price"] < bound if token[len("sh_price_")] == "u" else row["price"] > bound
    if token.startswith("sh_avgvol_"):
        bound = float(token[len("sh_avgvol_") + 1:])
        return row["avgvol"] < bound if token[len("sh_avgvol_")] == "u" else row["avgvol"] > bound
    raise AssertionError(f"unexpected filter {token}")


class _FakeFinviz:
    """Applies filters and sort order; refuses rows past 1,000 like Finviz since Oct 2026."""

    def __init__(self, rows):
        self.rows = rows
        self.requests = []

    def fetch_page(self, filters, order, first_row):
        self.requests.append((filters, order, first_row))
        if first_row > slices.FINVIZ_ROW_CAP:
            raise requests.HTTPError("403 Client Error: Forbidden")
        tokens = filters.split(",")
        matched = sorted(
            (row for row in self.rows if all(_matches(row, t) for t in tokens)),
            key=lambda row: row["ticker"],
            reverse=order == "-ticker",
        )
        start = first_row - 1
        return SimpleNamespace(
            total=len(matched), rows=matched[start:start + slices.FINVIZ_PAGE_SIZE]
        )


def _read(fake, **kwargs):
    return slices.read_screener(
        "exch_nyse",
        fake.fetch_page,
        parse_rows=lambda page: page.rows,
        row_key=lambda row: row["ticker"],
        total_of=lambda page: page.total,
        pause=lambda: None,
        **kwargs,
    )


def test_reads_every_row_of_an_exchange_larger_than_the_cap():
    rows = (
        [_row(f"T{i:04d}") for i in range(400)]
        + [_row(f"S{i:04d}", sector="financial") for i in range(300)]
        + [_row(f"E{i:04d}", sector="financial", price=20.0) for i in range(1500)]
        + [_row(f"F{i:04d}", sector="financial", price=80.0) for i in range(800)]
    )
    fake = _FakeFinviz(rows)

    collected = _read(fake)

    assert sorted(row["ticker"] for row in collected) == sorted(row["ticker"] for row in rows)
    assert all(first_row <= slices.FINVIZ_ROW_CAP for _, _, first_row in fake.requests)
    # The 1,800 cheap financials exceed the cap, so that slice is also read from the far end.
    assert any(order == "-ticker" for _, order, _ in fake.requests)


def test_a_slice_that_no_filter_can_split_below_twice_the_cap_fails_loudly():
    fake = _FakeFinviz([_row(f"E{i:04d}", sector="financial") for i in range(2500)])

    with pytest.raises(slices.FinvizSliceTooLarge, match="2500 rows"):
        _read(fake)


def test_a_small_exchange_is_read_in_one_ascending_pass():
    rows = [_row(f"A{i:03d}") for i in range(284)]
    fake = _FakeFinviz(rows)

    assert len(_read(fake)) == 284
    assert {order for _, order, _ in fake.requests} == {"ticker"}
    assert [filters for filters, _, _ in fake.requests] == ["exch_nyse"] * 15


def test_a_split_that_loses_rows_fails_instead_of_returning_a_partial_read():
    """A row no child filter matches (e.g. no sector yet) would otherwise vanish and
    the universe refresh would deactivate it."""
    rows = (
        [_row(f"T{i:04d}") for i in range(1000)]
        + [_row(f"F{i:04d}", sector="financial") for i in range(1100)]
        + [_row("NOSECTOR", sector="")]
    )
    fake = _FakeFinviz(rows)

    with pytest.raises(slices.FinvizIncompleteRead, match="2100 of 2101"):
        _read(fake)


def test_an_unreadable_total_on_a_full_page_fails_instead_of_truncating():
    fake = _FakeFinviz([_row(f"T{i:04d}") for i in range(50)])

    with pytest.raises(slices.FinvizIncompleteRead, match="no row total"):
        slices.read_screener(
            "exch_nyse",
            fake.fetch_page,
            parse_rows=lambda page: page.rows,
            row_key=lambda row: row["ticker"],
            total_of=lambda page: None,
            pause=lambda: None,
        )


def test_a_slice_with_rows_that_have_no_key_fails():
    """A row we cannot identify is a row we cannot account for."""
    fake = _FakeFinviz([_row("A001"), _row("")])

    with pytest.raises(slices.FinvizIncompleteRead, match="1 of 2"):
        _read(fake)


def test_a_slice_whose_pages_repeat_a_ticker_fails():
    """Ordering drift between page requests can repeat one ticker and skip another."""
    rows = [_row(f"A{i:03d}") for i in range(40)]
    fake = _FakeFinviz(rows)
    fetch = fake.fetch_page

    def drifting(filters, order, first_row):
        page = fetch(filters, order, first_row)
        if first_row == 21:  # second page repeats the first page's last ticker
            page.rows = [rows[19], *page.rows[1:]]
        return page

    fake.fetch_page = drifting

    with pytest.raises(slices.FinvizIncompleteRead, match="39 of 40"):
        _read(fake)


def test_reader_errors_are_finviz_read_errors():
    assert issubclass(slices.FinvizSliceTooLarge, slices.FinvizReadError)
    assert issubclass(slices.FinvizIncompleteRead, slices.FinvizReadError)


def test_a_page_without_a_row_total_fails_even_when_empty():
    """An HTTP-200 challenge or changed page has no table and no total; reading it as an
    empty exchange would let the universe refresh drop that exchange."""
    fake = _FakeFinviz([])

    with pytest.raises(slices.FinvizIncompleteRead, match="no row total"):
        slices.read_screener(
            "exch_amex",
            fake.fetch_page,
            parse_rows=lambda page: page.rows,
            row_key=lambda row: row["ticker"],
            total_of=lambda page: None,
            pause=lambda: None,
        )


def test_a_ticker_counted_in_two_split_slices_fails():
    """A ticker reclassified mid-read can satisfy two child slices while another goes missing."""
    rows = [_row(f"T{i:04d}") for i in range(1000)] + [
        _row(f"F{i:04d}", sector="financial") for i in range(1100)
    ]
    fake = _FakeFinviz(rows)
    fetch = fake.fetch_page

    def reclassifying(filters, order, first_row):
        page = fetch(filters, order, first_row)
        if filters.endswith("sec_financial") and order == "ticker" and first_row == 1:
            page.rows = [rows[0], *page.rows[1:]]  # T0000 shows up, F0000 does not
        return page

    fake.fetch_page = reclassifying

    with pytest.raises(slices.FinvizIncompleteRead, match="2099 of 2100"):
        _read(fake)


def test_a_slice_too_big_for_an_overlapping_two_ended_read_is_split():
    """At 2,000 rows each direction returns exactly 1,000, leaving no overlap page to
    absorb a listing inserted between the passes; split instead."""
    rows = [_row(f"T{i:04d}") for i in range(1000)] + [
        _row(f"F{i:04d}", sector="financial") for i in range(1000)
    ]
    fake = _FakeFinviz(rows)

    assert len(_read(fake)) == 2000
    assert any(",sec_" in filters for filters, _, _ in fake.requests)


def test_a_row_exactly_on_a_numeric_boundary_is_caught():
    """Finviz's u50/o50 both exclude $50.00 (a NASDAQ ETF at exactly $100 was missed by
    50to100 + o100 on 2026-10-05); a catcher band must pick such a row up."""
    rows = (
        [
            _row(f"L{i:04d}", sector="financial", price=20.0, avgvol=50.0 + 150 * (i % 2))
            for i in range(1500)
        ]
        + [
            _row(f"H{i:04d}", sector="financial", price=80.0, avgvol=50.0 + 150 * (i % 2))
            for i in range(600)
        ]
        + [_row("EXACT", sector="financial", price=50.0)]
    )
    fake = _FakeFinviz(rows)

    collected = {row["ticker"] for row in _read(fake)}

    assert "EXACT" in collected and len(collected) == 2101
    assert any(filters.endswith("sh_price_o40") for filters, _, _ in fake.requests)


def test_a_listing_added_mid_read_does_not_push_a_ticker_out_of_a_one_ended_read():
    """A new ticker inserted before page 2 shifts the rows; stopping at the advertised
    count would drop the original last ticker while the distinct count still matched."""
    rows = [_row(f"A{i:03d}") for i in range(0, 80, 2)]  # 40 rows: A000 .. A078
    fake = _FakeFinviz(rows)
    fetch = fake.fetch_page

    def listing_mid_read(filters, order, first_row):
        if first_row == 21 and not any(row["ticker"] == "A039" for row in fake.rows):
            # Sorts right after page 1 (A038): page 2 starts with it and A078 moves to row 41.
            fake.rows = [*fake.rows, _row("A039")]
        return fetch(filters, order, first_row)

    fake.fetch_page = listing_mid_read

    collected = {row["ticker"] for row in _read(fake)}

    assert {row["ticker"] for row in rows} <= collected


def test_an_empty_slice_costs_one_request():
    fake = _FakeFinviz([])

    assert _read(fake) == []
    assert fake.requests == [("exch_nyse", "ticker", 1)]


def _page(screener):
    return BeautifulSoup((FINVIZ_PAGES / f"screener_{screener}.html").read_text(), "lxml")


def _serve_pages(monkeypatch, pages=None):
    seen = []

    def fake_web_scrap(url, params=None):
        screener = url.rsplit("/", 1)[-1]
        seen.append((screener, params))
        return (pages or {}).get(screener) or _page(screener)

    monkeypatch.setattr(slices, "web_scrap", fake_web_scrap)
    monkeypatch.setattr(slices.time, "sleep", lambda seconds: None)
    return seen


def test_an_exchange_is_its_stocks_and_its_funds(monkeypatch):
    """#708: Finviz moved funds to their own screener and replaced the HTML table."""
    seen = _serve_pages(monkeypatch)

    rows = {row["Ticker"]: row for row in slices.read_exchange("NYSE")}

    assert seen == [
        ("stocks", {"v": 111, "f": "exch_nyse", "o": "ticker"}),
        ("etf", {"v": 111, "f": "exch_nyse", "o": "ticker"}),
    ]
    assert len(rows) == 4
    stock = rows["A"]
    assert stock["Company"] == "Agilent Technologies Inc"
    assert (stock["Sector"], stock["Industry"]) == ("Healthcare", "Diagnostics & Research")
    assert stock["Market Cap"].endswith("B")
    assert "No." not in stock and "Change" in stock
    # The fund screener has no sector or industry; the app recognises funds by them.
    fund = rows["AAAC"]
    assert (fund["Sector"], fund["Industry"], fund["Country"]) == (
        "Financial", "Exchange Traded Fund", "USA",
    )


def test_fundamental_views_read_stocks_only(monkeypatch):
    seen = _serve_pages(monkeypatch)

    slices.read_exchange("NYSE", view=121)

    assert [(screener, params["v"]) for screener, params in seen] == [("stocks", 121)]


def test_an_exchange_without_funds_is_an_incomplete_read(monkeypatch):
    """Reconciling it would deactivate every fund of the exchange."""
    empty = BeautifulSoup(
        '<script type="application/json" data-ssr-props="x">'
        '{"data": {"rows": [], "totalCount": 0}}</script>',
        "lxml",
    )
    _serve_pages(monkeypatch, {"etf": empty})

    with pytest.raises(slices.FinvizIncompleteRead, match="etf screener lists no rows"):
        slices.read_exchange("NYSE")


def test_a_page_that_is_not_a_screener_answer_is_an_incomplete_read(monkeypatch):
    _serve_pages(monkeypatch, {"stocks": BeautifulSoup("<p>Just a moment</p>", "lxml")})

    with pytest.raises(slices.FinvizIncompleteRead, match="no row total"):
        slices.read_exchange("NYSE")


def test_renamed_header_markup_is_an_incomplete_read(monkeypatch):
    """Rows reduced to their ticker would blank every name, sector and market cap."""
    html = (FINVIZ_PAGES / "screener_stocks.html").read_text()
    drifted = BeautifulSoup(html.replace("fv-table_header-label", "renamed"), "lxml")
    _serve_pages(monkeypatch, {"stocks": drifted})

    with pytest.raises(slices.FinvizIncompleteRead, match="columns"):
        slices.read_exchange("NYSE")


def test_an_overview_without_a_sector_column_is_an_incomplete_read(monkeypatch):
    page = _page("stocks")
    for cell in page.find_all(attrs={"data-column-id": "sector"}):
        cell.decompose()
    _serve_pages(monkeypatch, {"stocks": page})

    with pytest.raises(slices.FinvizIncompleteRead, match="Sector"):
        slices.read_exchange("NYSE")


def test_a_later_overview_page_without_a_sector_column_is_an_incomplete_read(monkeypatch):
    complete = {"Ticker": "A", "Company": "a", "Sector": "s", "Industry": "i", "Market Cap": "1B"}
    later = {key: value for key, value in complete.items() if key != "Sector"} | {"Ticker": "B"}
    monkeypatch.setattr(slices, "read_screener", lambda *args, **kwargs: [complete, later])

    with pytest.raises(slices.FinvizIncompleteRead, match="Sector"):
        slices.read_exchange("NYSE")


def _page_with_edited_rows(screener, edit):
    """The fixture page after ``edit`` changed its JSON rows; the grid stays as it was."""
    page = _page(screener)
    island = page.find("script", attrs={"data-ssr-props": True})
    props = json.loads(island.get_text())
    edit(props["data"]["rows"])
    island.string.replace_with(Script(json.dumps(props)))
    return page


@pytest.mark.parametrize("screener", ["stocks", "etf"])
@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (lambda rows: rows[0].pop("text"), "no readable ticker"),
        (lambda rows: rows[0].update(text=None), "no readable ticker"),
        (lambda rows: rows.insert(0, None), "no readable ticker"),
        (lambda rows: rows[0]["text"].pop("ticker"), "no readable ticker"),
        (lambda rows: rows[0]["text"].update(ticker=["A"]), "no readable ticker"),
        (lambda rows: rows.pop(0), "'A+' has no metadata"),
    ],
    ids=["no-text", "null-text", "null-row", "no-ticker", "list-ticker", "grid-row-only"],
)
def test_unreadable_row_metadata_is_an_incomplete_read(monkeypatch, screener, edit, problem):
    _serve_pages(monkeypatch, {screener: _page_with_edited_rows(screener, edit)})

    with pytest.raises(slices.FinvizIncompleteRead, match=problem):
        slices.read_exchange("NYSE")


@pytest.mark.parametrize("security_type", [None, "", "Interval Trust", 7])
def test_a_fund_of_an_unknown_type_is_still_a_fund(monkeypatch, caplog, security_type):
    """Without a fund industry the universe refresh would store it as a common stock."""
    page = _page_with_edited_rows(
        "etf", lambda rows: rows[0]["text"].update(securityType=security_type)
    )
    _serve_pages(monkeypatch, {"etf": page})

    fund = {row["Ticker"]: row for row in slices.read_exchange("NYSE")}["AAA"]

    assert (fund["Sector"], fund["Country"]) == ("Financial", "USA")
    assert is_fund_industry(fund["Industry"])
    assert "AAA" in caplog.text and repr(security_type) in caplog.text


def test_funds_of_an_unknown_type_are_reported_once_per_exchange(monkeypatch, caplog):
    """If Finviz renamed a type, one warning per page would be hundreds per build."""
    page = _page_with_edited_rows(
        "etf", lambda rows: [row["text"].update(securityType="ETF") for row in rows]
    )
    seen = _serve_pages(monkeypatch, {"etf": page})
    # Two-row pages count as full, so the reader pages on.
    monkeypatch.setattr(slices, "FINVIZ_PAGE_SIZE", 2)
    monkeypatch.setattr(slices, "FINVIZ_ROW_CAP", 6)

    slices.read_exchange("NYSE")

    assert [screener for screener, _ in seen].count("etf") > 1
    [warning] = caplog.messages
    assert "NYSE" in warning and "'ETF': 2" in warning and "AAA" in warning


def test_a_fund_without_a_security_type_is_still_a_fund(monkeypatch):
    page = _page_with_edited_rows("etf", lambda rows: rows[0]["text"].pop("securityType"))
    _serve_pages(monkeypatch, {"etf": page})

    fund = {row["Ticker"]: row for row in slices.read_exchange("NYSE")}["AAA"]

    assert is_fund_industry(fund["Industry"])


@pytest.mark.parametrize(
    ("page", "ticker"),
    [
        (_page("stocks"), "A"),
        (
            _page_with_edited_rows(
                "etf", lambda rows: rows[0]["text"].update(securityType="Stock")
            ),
            "AAA",
        ),
    ],
    ids=["stock-grid", "stock-type"],
)
def test_stocks_served_by_the_fund_screener_are_not_labelled_funds(monkeypatch, page, ticker):
    _serve_pages(monkeypatch, {"etf": page})

    with pytest.raises(slices.FinvizIncompleteRead, match=f"stock row '{ticker}'"):
        slices.read_exchange("NYSE")


@pytest.mark.parametrize("security_type", [None, "Interval Trust"])
def test_a_stock_of_an_unknown_type_keeps_its_own_industry(monkeypatch, caplog, security_type):
    page = _page_with_edited_rows(
        "stocks", lambda rows: rows[0]["text"].update(securityType=security_type)
    )
    _serve_pages(monkeypatch, {"stocks": page})

    stock = {row["Ticker"]: row for row in slices.read_exchange("NYSE")}["A"]

    assert (stock["Sector"], stock["Industry"]) == ("Healthcare", "Diagnostics & Research")
    assert not caplog.records


@pytest.mark.parametrize("boundary", [{"price": 50.0}, {"avgvol": 100.0}])
def test_a_fund_on_a_split_boundary_is_read_at_the_size_of_nyse(boundary):
    """Both presets around $50 or 100K shares leave out the exact value."""
    counts = {(20.0, 30.0): 1250, (20.0, 75.0): 350, (20.0, 300.0): 450, (20.0, 900.0): 360,
              (80.0, 75.0): 430, (80.0, 300.0): 345}
    rows = [
        _row(f"T{price:.0f}V{avgvol:.0f}N{i:04d}", price=price, avgvol=avgvol)
        for (price, avgvol), count in counts.items()
        for i in range(count)
    ] + [_row("EDGE", **{"price": 20.0, "avgvol": 30.0, **boundary})]

    collected = _read(_FakeFinviz(rows), dimensions=slices.FUND_SPLIT_DIMENSIONS)

    assert len(collected) == len(rows)


def test_funds_are_never_split_by_sector():
    """The ETF screener ignores sec_* and answers with every fund."""
    filters = [f for dimension in slices.FUND_SPLIT_DIMENSIONS for group in dimension for f in group]

    assert filters and not [f for f in filters if f.startswith("sec_")]
