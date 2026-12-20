from __future__ import annotations

import pytest

from app.services.kr_universe_ingestion_adapter import kr_universe_ingestion_adapter


def test_kr_adapter_canonicalizes_kospi_and_kosdaq_rows_with_metadata():
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [
            {
                "symbol": "005930",
                "name": "Samsung Electronics",
                "exchange": "KOSPI",
                "sector": "Information Technology",
                "industry": "Semiconductors",
                "market_cap": "530000000000000",
            },
            {
                "symbol": "091990",
                "name": "Celltrion Healthcare",
                "exchange": "KOSDAQ",
                "sector": "Health Care",
                "industry": "Biotechnology",
            },
        ],
        source_name="krx_official",
        snapshot_id="krx-2026-04-29",
        snapshot_as_of="2026-04-29",
        source_metadata={"row_counts": {"kospi": 1, "kosdaq": 1}},
    )

    assert result.rejected_rows == ()
    assert [row.symbol for row in result.canonical_rows] == ["005930.KS", "091990.KQ"]
    assert [row.exchange for row in result.canonical_rows] == ["KOSPI", "KOSDAQ"]
    assert result.canonical_rows[0].currency == "KRW"
    assert result.canonical_rows[0].timezone == "Asia/Seoul"
    assert result.canonical_rows[0].local_code == "005930"
    assert result.canonical_rows[0].source_metadata["row_counts"] == {"kospi": 1, "kosdaq": 1}


def test_kr_adapter_rejects_konex_and_non_operating_products():
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [
            {"symbol": "123456", "name": "Konex Co", "exchange": "KONEX"},
            {"symbol": "305720", "name": "KODEX ETF", "exchange": "KOSPI", "security_type": "ETF"},
            {"symbol": "ABC", "name": "Bad Code", "exchange": "KOSPI"},
        ],
        source_name="krx_official",
        snapshot_id="krx-2026-04-29",
    )

    assert result.canonical_rows == ()
    reasons = [row.reason for row in result.rejected_rows]
    assert any("Unsupported KR exchange" in reason for reason in reasons)
    assert any("non-operating product" in reason for reason in reasons)
    assert any("Invalid KR symbol" in reason for reason in reasons)


def test_kr_adapter_deduplicates_deterministically():
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [
            {"symbol": "005930", "name": "", "exchange": "KOSPI"},
            {"symbol": "005930.KS", "name": "Samsung Electronics", "exchange": "KOSPI"},
        ],
        source_name="krx_official",
        snapshot_id="krx-2026-04-29",
    )

    assert len(result.canonical_rows) == 1
    assert result.canonical_rows[0].symbol == "005930.KS"
    assert result.canonical_rows[0].name == "Samsung Electronics"


@pytest.mark.parametrize("exchange", ["KRX", "XKRX"])
def test_kr_adapter_preserves_kosdaq_suffix_when_exchange_is_generic(exchange):
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [
            {
                "symbol": "091990.KQ",
                "name": "Celltrion Healthcare",
                "exchange": exchange,
            },
        ],
        source_name="krx_official",
        snapshot_id="krx-2026-04-29",
    )

    assert result.rejected_rows == ()
    assert result.canonical_rows[0].symbol == "091990.KQ"
    assert result.canonical_rows[0].exchange == "KOSDAQ"


def test_kr_adapter_keeps_row_when_market_cap_is_unparseable():
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [
            {
                "symbol": "005930",
                "name": "Samsung Electronics",
                "exchange": "KOSPI",
                "market_cap": "TBD",
            },
        ],
        source_name="krx_official",
        snapshot_id="krx-2026-04-29",
    )

    assert result.rejected_rows == ()
    assert result.canonical_rows[0].symbol == "005930.KS"
    assert result.canonical_rows[0].market_cap is None


def test_kr_adapter_requires_approved_sources():
    with pytest.raises(ValueError, match="Unapproved KR source"):
        kr_universe_ingestion_adapter.canonicalize_rows(
            [{"symbol": "005930", "name": "Samsung Electronics", "exchange": "KOSPI"}],
            source_name="random_blog",
            snapshot_id="snapshot",
        )

    with pytest.raises(ValueError, match="Unapproved KR source"):
        kr_universe_ingestion_adapter.canonicalize_rows(
            [{"symbol": "005930", "name": "Samsung Electronics", "exchange": "KOSPI"}],
            source_name="krx_random_blog",
            snapshot_id="snapshot",
        )


def test_kr_adapter_rejects_undecorated_ticker_without_exchange():
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [{"symbol": "091990", "name": "Celltrion Healthcare"}],
        source_name="krx_official",
        snapshot_id="krx-2026-04-29",
    )

    assert result.canonical_rows == ()
    assert "KR exchange is required" in result.rejected_rows[0].reason


def test_kr_adapter_accepts_ordinary_shares_with_letters_in_their_code():
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [
            {"symbol": "0126Z0", "name": "삼성에피스홀딩스", "exchange": "KOSPI"},
            {"symbol": "0001A0.KQ", "name": "덕양에너젠"},
        ],
        source_name="krx_official",
        snapshot_id="krx-2026-12-19",
    )

    assert result.rejected_rows == ()
    assert [(row.symbol, row.local_code) for row in result.canonical_rows] == [
        ("0001A0.KQ", "0001A0"),
        ("0126Z0.KS", "0126Z0"),
    ]


@pytest.mark.parametrize(
    ("symbol", "name"),
    [
        pytest.param("0037T0", "KB제32호스팩", id="spac"),
        pytest.param("0044K0", "삼성스팩10호", id="spac-numbered-last"),
        pytest.param("0205H0", "에스케이증권제14호기업인수목적", id="spac-formal-name"),
        pytest.param("0030R0", "대신밸류리츠", id="reit"),
        pytest.param("0032R0", "대신밸류위탁관리부동산투자회사", id="reit-formal-name"),
        pytest.param("02826K", "삼성물산우B", id="preferred"),
        pytest.param("0220WL", "한화머시너리앤서비스홀딩스3우B", id="preferred-two-letters"),
    ],
)
def test_kr_adapter_excludes_lettered_products_without_blocking(symbol, name):
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [{"symbol": symbol, "name": name, "exchange": "KOSPI"}],
        source_name="krx_official",
        snapshot_id="krx-2026-12-19",
    )

    assert result.canonical_rows == ()
    assert [(row.source_symbol, row.strict) for row in result.rejected_rows] == [(symbol, False)]


@pytest.mark.parametrize(
    ("symbol", "name"),
    [
        pytest.param("0999A0", "메리츠금융지주", id="name-holds-the-reit-word"),
        pytest.param("0999B0", "아인스팩씨엔에스", id="name-holds-the-spac-word"),
        pytest.param("0001Q0", "Letter Q", id="letter-not-seen-yet"),
        pytest.param("012450", "Hanwha Aerospace", id="english-name-holds-spac"),
        pytest.param("005935", "삼성전자우", id="digit-preferred"),
        pytest.param("330590", "롯데리츠", id="digit-reit"),
    ],
)
def test_kr_adapter_keeps_rows_the_lettered_exclusion_does_not_cover(symbol, name):
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [{"symbol": symbol, "name": name, "exchange": "KOSPI"}],
        source_name="krx_official",
        snapshot_id="krx-2026-12-19",
    )

    assert [row.local_code for row in result.canonical_rows] == [symbol]


@pytest.mark.parametrize(
    "symbol", ["0001I0", "0001O0", "0001U0", "001A00", "A00010", "0001A", "0001A00", "0001-0"]
)
def test_kr_adapter_rejects_codes_krx_does_not_issue(symbol):
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [{"symbol": symbol, "name": "Bad Code", "exchange": "KOSDAQ"}],
        source_name="krx_official",
        snapshot_id="krx-2026-12-19",
    )

    assert result.canonical_rows == ()
    assert [row.strict for row in result.rejected_rows] == [True]
    assert "Invalid KR symbol" in result.rejected_rows[0].reason


def test_kr_adapter_reads_the_product_from_the_company_column_too():
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [
            {"symbol": "0037T0", "company": "KB제32호스팩", "exchange": "KOSDAQ"},
            {"symbol": "0044K0", "name": "Samsung No. 10", "company": "삼성스팩10호", "exchange": "KOSDAQ"},
            {"symbol": "069500", "company": "KODEX200ETF", "exchange": "KOSPI"},
        ],
        source_name="kr_manual_csv",
        snapshot_id="manual",
    )

    assert result.canonical_rows == ()


def test_kr_adapter_reports_a_malformed_code_even_on_an_excluded_product():
    result = kr_universe_ingestion_adapter.canonicalize_rows(
        [{"symbol": "BADCODE", "name": "KODEX 200 ETF", "exchange": "KOSPI"}],
        source_name="kr_manual_csv",
        snapshot_id="manual",
    )

    assert [row.strict for row in result.rejected_rows] == [True]
