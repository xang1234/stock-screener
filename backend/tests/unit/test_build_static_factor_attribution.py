from __future__ import annotations

import contextlib
import gzip
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.analysis.factor_attribution import FACTOR_MODELS
from app.domain.markets.registry import critical_price_symbols
from app.models.stock import StockPrice
from app.schemas.validation import FactorAttributionResponse
from app.scripts import build_static_factor_attribution, market_history
from app.scripts.build_static_factor_attribution import MissingBenchmark, write_factor_attribution
from app.scripts.factor_markets import FACTOR_MARKETS, KenFrench, LocalCapm
from app.services import factor_returns_service
from app.services.factor_returns_service import FACTOR_COLUMNS
from app.services.market_calendar_service import MarketCalendarService
from app.services.static_advertised_paths import validate_advertised_paths
from tests.unit.test_build_static_scoreboard import combine_one_market, write_artifact

AS_OF = date(2026, 10, 30)
NOW = datetime(2026, 10, 31, 2, 0, tzinfo=timezone.utc)
SYMBOLS = ("AAA", "BBB", "CCC")


@pytest.fixture(scope="module")
def calendar() -> MarketCalendarService:
    return MarketCalendarService()


@pytest.fixture
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    StockPrice.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture
def sessions(calendar) -> list[date]:
    return calendar.trading_days("US", date(2026, 7, 1), AS_OF)


@pytest.fixture
def factors(sessions, monkeypatch) -> pd.DataFrame:
    """The Ken French factors the US build downloads."""
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(0.0, 0.008, (len(sessions), len(FACTOR_COLUMNS))), columns=list(FACTOR_COLUMNS))
    frame["rf"] = 0.0001
    frame = frame.set_index(pd.DatetimeIndex(sessions))
    monkeypatch.setattr(factor_returns_service, "read_ken_french", lambda market: frame)
    return frame


def add_prices(db, sessions: list[date], factors: pd.DataFrame) -> None:
    """Closes that never move and adjusted closes that track the market, as after a dividend
    stream: only a fit on Adj Close sees any return."""
    rng = np.random.default_rng(11)
    for symbol in SYMBOLS:
        adjusted = 100 * np.cumprod(1 + factors["mkt_rf"].to_numpy() + 0.0001 + rng.normal(0.0, 0.002, len(sessions)))
        db.add_all(
            StockPrice(symbol=symbol, date=day, open=100.0, high=101.0, low=99.0, close=100.0, adj_close=float(value), volume=1000)
            for day, value in zip(sessions, adjusted)
        )
    db.flush()


@pytest.fixture(autouse=True)
def seed_dir(tmp_path, monkeypatch) -> Path:
    """No market has a seed unless a test writes one."""
    monkeypatch.setattr(market_history, "PICKS_SEED_DIR", tmp_path / "seeds")
    market_history.PICKS_SEED_DIR.mkdir()
    return market_history.PICKS_SEED_DIR


@pytest.fixture
def seed(seed_dir, sessions) -> list[str]:
    seeded = [day.isoformat() for day in sessions[:40]]
    path = seed_dir / "factor_picks_seed_us.jsonl"
    path.write_text(
        "".join(
            f'{market_history.picks_line({"as_of_date": day, "definition": "minervini-top10-v1", "origin": "replay", "symbols": list(SYMBOLS)})}\n'
            for day in seeded
        )
    )
    return seeded


def published(tmp_path: Path, days: list[date]) -> Path:
    path = tmp_path / market_history.PICKS_ASSET
    records = {
        day.isoformat(): {"as_of_date": day.isoformat(), "definition": "minervini-top10-v1", "origin": "archive", "symbols": list(SYMBOLS)}
        for day in days
    }
    path.write_bytes(market_history.picks_bytes(records))
    return path


def write(market_dir: Path, picks: Path | None, db, calendar, market: str = "US") -> dict:
    return write_factor_attribution(
        market=market, market_dir=market_dir, published_picks=picks, db=db, calendar=calendar, now=NOW
    )


def test_the_asset_fits_adjusted_closes_validates_and_survives_the_combine(
    tmp_path, db, calendar, sessions, factors, seed
) -> None:
    add_prices(db, sessions, factors)
    artifacts = tmp_path / "artifacts"
    market_dir = write_artifact(artifacts, as_of=AS_OF.isoformat())

    payload = write(market_dir, published(tmp_path, sessions[40:50]), db, calendar)

    assert (payload["schema_version"], payload["market"], payload["as_of_date"]) == (
        "static-factor-attribution-v2", "US", "2026-10-30"
    )
    assert payload["factors"] == {"kind": "ken_french"}
    assert (payload["picks_since"], payload["picks_through"], payload["replayed_through"]) == (
        seed[0], sessions[49].isoformat(), seed[-1]
    )
    assert [fit["model"] for fit in payload["horizons"]["20"]["fits"]] == list(FACTOR_MODELS)
    assert list(payload["horizons"]) == ["5", "20", "60"]
    for result in payload["horizons"].values():
        FactorAttributionResponse.model_validate(result)
    twenty = payload["horizons"]["20"]
    assert twenty["status"] == "ok"
    # Prices track the market one for one in Adj Close and never move in Close.
    assert twenty["fits"][0]["loadings"]["mkt_rf"] == pytest.approx(1.0, abs=0.1)
    # The card's chart draws each series over the fit days, and the picks grow with the market.
    assert len(twenty["growth"]["dates"]) == twenty["fit_days"]
    assert all(len(fit["expected"]) == twenty["fit_days"] for fit in twenty["fits"])
    assert twenty["growth"]["picks"][-1] == pytest.approx(twenty["growth"]["market"][-1], abs=0.03)
    # The archive's sessions after the seed are held too.
    assert payload["horizons"]["5"]["end"] > sessions[45].isoformat()
    written = (market_dir / "factor_attribution.json").read_text()
    assert json.loads(written) == payload
    entry = json.loads((market_dir / "manifest.market.json").read_text())["entry"]
    assert entry["assets"]["factor_attribution"] == {"path": "markets/us/factor_attribution.json"}
    validate_advertised_paths(market="US", entry=entry, market_dir=market_dir)

    result = combine_one_market(artifacts, tmp_path / "combined")

    assert result.warnings == ()
    assert result.manifest["markets"]["US"]["assets"]["factor_attribution"] == {"path": "markets/us/factor_attribution.json"}
    assert (tmp_path / "combined" / "markets" / "us" / "factor_attribution.json").read_text() == written


def test_with_no_published_list_the_seed_alone_is_fitted(tmp_path, db, calendar, sessions, factors, seed, capsys) -> None:
    add_prices(db, sessions, factors)
    market_dir = write_artifact(tmp_path / "artifacts", as_of=AS_OF.isoformat())

    payload = write(market_dir, None, db, calendar)

    assert "::warning::No published US factor picks; fitting the committed seed only." in capsys.readouterr().out
    assert (payload["picks_since"], payload["picks_through"]) == (seed[0], seed[-1])
    assert payload["horizons"]["5"]["end"] < sessions[50].isoformat()


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(None, id="never-downloaded"),
        pytest.param(b"", id="zero-bytes"),
        pytest.param(gzip.compress(b"", mtime=0), id="empty-list"),
        pytest.param(b"not gzip", id="not-gzip"),
    ],
)
def test_a_picks_list_that_is_missing_or_empty_fails_and_advertises_nothing(
    tmp_path, db, calendar, sessions, factors, seed, body
) -> None:
    add_prices(db, sessions, factors)
    market_dir = write_artifact(tmp_path / "artifacts", as_of=AS_OF.isoformat())
    manifest = (market_dir / "manifest.market.json").read_text()
    path = tmp_path / market_history.PICKS_ASSET
    if body is not None:
        path.write_bytes(body)

    with pytest.raises((OSError, market_history.LedgerCorrupt)):
        write(market_dir, path, db, calendar)

    assert (market_dir / "manifest.market.json").read_text() == manifest
    assert not (market_dir / "factor_attribution.json").exists()


def test_a_published_line_cannot_replace_a_seeded_session(tmp_path, db, calendar, sessions, factors, seed) -> None:
    add_prices(db, sessions, factors)
    market_dir = write_artifact(tmp_path / "artifacts", as_of=AS_OF.isoformat())
    path = tmp_path / market_history.PICKS_ASSET
    path.write_bytes(
        market_history.picks_bytes(
            {day: {"as_of_date": day, "definition": "minervini-top10-v1", "origin": "archive", "symbols": []} for day in seed}
        )
    )

    payload = write(market_dir, path, db, calendar)

    assert payload["horizons"]["20"]["status"] == "ok"


def advertise(market_dir: Path, descriptor: object) -> None:
    manifest_path = market_dir / "manifest.market.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["entry"]["assets"]["factor_attribution"] = descriptor
    manifest_path.write_text(json.dumps(manifest))


JP_FACTORS = {"kind": "local_market", "benchmark": "1306.T"}
GOOD_FIT = {
    "model": "capm",
    "alpha_daily": 0.0,
    "alpha_annualized_pct": 0.0,
    "alpha_t": 0.1,
    "loadings": {"mkt_rf": 1.0},
    "t_stats": {"mkt_rf": 9.0},
    "r_squared": 0.5,
    "n_days": 40,
    "hac_lags": 3,
}


TWO_DAYS = {"dates": ["2026-10-29", "2026-10-30"], "picks": [1.01, 1.02], "market": [1.0, 1.01]}


def every_fit(**fields) -> list[dict]:
    """One fit per model, each with ``fields`` over a loading and a t-stat for each of its factors."""
    return [
        {**GOOD_FIT, "model": model, "loadings": dict.fromkeys(names, 1.0), "t_stats": dict.fromkeys(names, 9.0), **fields}
        for model, names in FACTOR_MODELS.items()
    ]


def asset(**horizons) -> dict:
    return {
        "schema_version": "static-factor-attribution-v2",
        "market": "US",
        "as_of_date": "2026-10-30",
        "generated_at": "2026-10-31T02:00:00Z",
        "factors": {"kind": "ken_french"},
        "picks_since": "2026-07-01",
        "picks_through": "2026-10-30",
        "replayed_through": "2026-10-29",
        "horizons": {"5": {"status": "no_picks"}, "20": {"status": "no_picks"}, "60": {"status": "no_picks"}, **horizons},
    }


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        pytest.param("{truncated", "does not parse", id="truncated"),
        pytest.param(None, "advertised file is absent", id="absent"),
        pytest.param(json.dumps({**asset(), "schema_version": "static-scoreboard-v1"}), "is not a", id="other-schema"),
        pytest.param(json.dumps({**asset(), "market": "HK"}), "is not a", id="other-market"),
        pytest.param(json.dumps({**asset(), "horizons": {"5": {"status": "no_picks"}}}), "is not a", id="missing-horizon"),
        pytest.param(json.dumps(asset(**{"20": {"status": "invented"}})), "is not a", id="unknown-status"),
        pytest.param(json.dumps(asset(**{"20": {"status": "ok", "fits": []}})), "is not a", id="ok-without-fits"),
        pytest.param(json.dumps(asset(**{"20": {"status": "ok", "fits": [GOOD_FIT]}})), "is not a", id="ok-missing-models"),
        pytest.param(json.dumps(asset(**{"20": {"status": "no_picks", "avg_holdings": float("nan")}})), "is not a", id="nan"),
        pytest.param(json.dumps(asset(**{"20": {"status": "ok", "fits": every_fit(t_stats={})}})), "is not a", id="ok-without-t-stats"),
        pytest.param(json.dumps(asset(**{"20": {"status": "ok", "fits": every_fit(loadings={"mkt_rf": 1.0})}})), "is not a", id="ok-missing-loadings"),
        pytest.param(json.dumps({**asset(), "picks_through": 20261030}), "is not a", id="picks-through-not-a-date"),
        pytest.param(json.dumps({**asset(), "factors": JP_FACTORS}), "is not a", id="another-markets-factors"),
        pytest.param(json.dumps({key: value for key, value in asset().items() if key != "factors"}), "is not a", id="no-factors"),
        pytest.param(json.dumps({**asset(), "schema_version": "static-factor-attribution-v1"}), "is not a", id="v1"),
        pytest.param(
            json.dumps(asset(**{"20": {"status": "ok", "fits": every_fit(expected=[1.0, 1.0]), "growth": {**TWO_DAYS, "picks": [1.0]}}})),
            "is not a",
            id="growth-short-series",
        ),
        pytest.param(
            json.dumps(asset(**{"20": {"status": "ok", "fits": every_fit(expected=[]), "growth": {"dates": [], "picks": [], "market": []}}})),
            "is not a",
            id="growth-no-dates",
        ),
        pytest.param(
            json.dumps(asset(**{"20": {"status": "ok", "fits": every_fit(expected=[1.0]), "growth": TWO_DAYS}})),
            "is not a",
            id="expected-short-series",
        ),
    ],
)
def test_a_broken_asset_loses_its_entry_and_its_file_and_the_market_stays(tmp_path, content, reason) -> None:
    artifacts = tmp_path / "artifacts"
    market_dir = write_artifact(artifacts)
    advertise(market_dir, {"path": "markets/us/factor_attribution.json"})
    if content is not None:
        (market_dir / "factor_attribution.json").write_text(content)

    result = combine_one_market(artifacts, tmp_path / "combined")

    assert result.manifest["markets"]["US"]["assets"] == {}
    assert result.manifest.get("unavailable_markets", []) == []
    assert len(result.warnings) == 1
    assert result.warnings[0].startswith("US factor_attribution asset ignored: ")
    assert reason in result.warnings[0]
    assert not (tmp_path / "combined" / "markets" / "us" / "factor_attribution.json").exists()


@pytest.mark.parametrize(
    "fit",
    [
        pytest.param({"fits": every_fit()}, id="written-before-growth"),
        pytest.param({"fits": every_fit(expected=[1.0, 1.01]), "growth": TWO_DAYS}, id="with-growth"),
    ],
)
def test_an_ok_asset_with_each_model_and_each_of_its_factors_is_kept(tmp_path, fit) -> None:
    artifacts = tmp_path / "artifacts"
    market_dir = write_artifact(artifacts)
    advertise(market_dir, {"path": "markets/us/factor_attribution.json"})
    (market_dir / "factor_attribution.json").write_text(json.dumps(asset(**{"20": {"status": "ok", **fit}})))

    result = combine_one_market(artifacts, tmp_path / "combined")

    assert result.warnings == ()
    assert result.manifest["markets"]["US"]["assets"] == {"factor_attribution": {"path": "markets/us/factor_attribution.json"}}


@pytest.fixture
def jp_sessions(calendar) -> list[date]:
    return calendar.trading_days("JP", date(2026, 7, 1), date(2026, 11, 27))


def add_local_market(db, sessions: list[date], benchmark: str) -> None:
    """A benchmark and picks whose adjusted closes move with one market return, one for one,
    and whose closes never move: only a fit on the benchmark's Adj Close sees the market."""
    rng = np.random.default_rng(5)
    market = rng.normal(0.0, 0.01, len(sessions))
    adjusted = {benchmark: 3000 * np.cumprod(1 + market)}
    for symbol in SYMBOLS:
        adjusted[symbol] = 100 * np.cumprod(1 + market + 0.0001 + rng.normal(0.0, 0.002, len(sessions)))
    for symbol, values in adjusted.items():
        db.add_all(
            StockPrice(symbol=symbol, date=day, open=100.0, high=101.0, low=99.0, close=100.0, adj_close=float(value), volume=1000)
            for day, value in zip(sessions, values)
        )
    db.flush()


def no_ken_french(market):
    raise AssertionError("a local market never downloads Ken French")


def test_a_local_market_fits_capm_on_its_benchmark_validates_and_survives_the_combine(
    tmp_path, db, calendar, jp_sessions, monkeypatch
) -> None:
    monkeypatch.setattr(factor_returns_service, "read_ken_french", no_ken_french)
    add_local_market(db, jp_sessions, "1306.T")
    artifacts = tmp_path / "artifacts"
    as_of = jp_sessions[-1].isoformat()
    market_dir = write_artifact(artifacts, as_of=as_of, market="JP")

    payload = write(market_dir, published(tmp_path, jp_sessions[:60]), db, calendar, market="JP")

    assert (payload["schema_version"], payload["market"], payload["factors"]) == (
        "static-factor-attribution-v2", "JP", JP_FACTORS
    )
    assert (payload["picks_since"], payload["picks_through"], payload["replayed_through"]) == (
        jp_sessions[0].isoformat(), jp_sessions[59].isoformat(), None
    )
    twenty = payload["horizons"]["20"]
    assert twenty["status"] == "ok"
    assert [fit["model"] for fit in twenty["fits"]] == ["capm"]
    assert twenty["fits"][0]["loadings"]["mkt_rf"] == pytest.approx(1.0, abs=0.1)
    # The benchmark is as current as the picks, so no portfolio day waits for factor data.
    assert (twenty["factors_through"], twenty["days_after_factors"]) == (as_of, 0)
    entry = json.loads((market_dir / "manifest.market.json").read_text())["entry"]
    assert entry["assets"]["factor_attribution"] == {"path": "markets/jp/factor_attribution.json"}

    result = combine_one_market(artifacts, tmp_path / "combined", market="JP")

    assert result.warnings == ()
    assert result.manifest["markets"]["JP"]["assets"]["factor_attribution"] == {"path": "markets/jp/factor_attribution.json"}


def test_a_local_market_without_benchmark_prices_warns_and_advertises_nothing(
    tmp_path, db, calendar, jp_sessions, monkeypatch, capsys
) -> None:
    add_local_market(db, jp_sessions, "NOT-THE-BENCHMARK")
    market_dir = write_artifact(tmp_path / "artifacts", as_of=jp_sessions[-1].isoformat(), market="JP")
    manifest = (market_dir / "manifest.market.json").read_text()
    picks = published(tmp_path, jp_sessions[:60])

    with pytest.raises(MissingBenchmark, match="1306.T"):
        write(market_dir, picks, db, calendar, market="JP")
    monkeypatch.setattr(build_static_factor_attribution, "SessionLocal", lambda: contextlib.nullcontext(db))
    code = build_static_factor_attribution.main(["--market", "JP", "--market-dir", str(market_dir), "--picks", str(picks)])

    assert code == 1
    assert "::warning::1306.T has no adjusted closes in stock_prices" in capsys.readouterr().out
    assert (market_dir / "manifest.market.json").read_text() == manifest
    assert not (market_dir / "factor_attribution.json").exists()


def local_asset(**horizons) -> dict:
    return {**asset(**horizons), "market": "JP", "factors": JP_FACTORS}


@pytest.mark.parametrize(
    ("market", "content"),
    [
        pytest.param("JP", local_asset(**{"20": {"status": "ok", "fits": every_fit()}}), id="ken-french-models"),
        pytest.param("JP", {**local_asset(), "factors": {"kind": "ken_french"}}, id="ken-french-factors"),
        pytest.param("JP", {**local_asset(), "factors": {**JP_FACTORS, "benchmark": "2800.HK"}}, id="another-benchmark"),
        pytest.param("KR", {**local_asset(), "market": "KR"}, id="a-market-with-no-fit"),
    ],
)
def test_an_asset_must_fit_what_the_registry_names_for_its_market(tmp_path, market, content) -> None:
    artifacts = tmp_path / "artifacts"
    market_dir = write_artifact(artifacts, market=market)
    advertise(market_dir, {"path": f"markets/{market.lower()}/factor_attribution.json"})
    (market_dir / "factor_attribution.json").write_text(json.dumps(content))

    result = combine_one_market(artifacts, tmp_path / "combined", market=market)

    assert result.manifest["markets"][market]["assets"] == {}
    assert result.warnings[0].startswith(f"{market} factor_attribution asset ignored: ")


def test_a_local_market_asset_with_only_its_capm_fit_is_kept(tmp_path) -> None:
    artifacts = tmp_path / "artifacts"
    market_dir = write_artifact(artifacts, market="JP")
    advertise(market_dir, {"path": "markets/jp/factor_attribution.json"})
    (market_dir / "factor_attribution.json").write_text(json.dumps(local_asset(**{"20": {"status": "ok", "fits": [GOOD_FIT]}})))

    result = combine_one_market(artifacts, tmp_path / "combined", market="JP")

    assert result.warnings == ()
    assert result.manifest["markets"]["JP"]["assets"] == {"factor_attribution": {"path": "markets/jp/factor_attribution.json"}}


def test_ken_french_fits_every_model_and_each_benchmark_is_one_the_static_refresh_fetches() -> None:
    assert KenFrench.models == tuple(FACTOR_MODELS)
    local = {market: source for market, source in FACTOR_MARKETS.items() if isinstance(source, LocalCapm)}
    assert local
    for market, source in local.items():
        assert source.benchmark in critical_price_symbols(market)


@pytest.mark.parametrize(("market", "answer"), [("US", "true"), ("HK", "true"), ("KR", "false")])
def test_the_build_job_asks_the_registry_without_site_packages(market, answer) -> None:
    result = subprocess.run(
        [sys.executable, "-S", "-m", "app.scripts.factor_markets", market],
        cwd=Path(market_history.__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == f"{answer}\n"


def set_close(db, symbol: str, day: date, value: float | None) -> None:
    db.query(StockPrice).filter_by(symbol=symbol, date=day).update({"adj_close": value})
    db.flush()


@pytest.mark.parametrize("bad", [0.0, -5.0, float("inf")], ids=["zero", "negative", "infinite"])
def test_a_bad_benchmark_close_is_a_missing_bar_and_cannot_skew_the_fit(
    tmp_path, db, calendar, jp_sessions, bad
) -> None:
    add_local_market(db, jp_sessions, "1306.T")
    set_close(db, "1306.T", jp_sessions[50], bad)
    market_dir = write_artifact(tmp_path / "artifacts", as_of=jp_sessions[-1].isoformat(), market="JP")

    twenty = write(market_dir, published(tmp_path, jp_sessions[:60]), db, calendar, market="JP")["horizons"]["20"]

    assert twenty["status"] == "ok"
    assert twenty["fits"][0]["loadings"]["mkt_rf"] == pytest.approx(1.0, abs=0.1)
    # The bad bar's return and the next one's are left out of the fit.
    assert twenty["fit_days"] == twenty["n_days"] - 2


def test_a_split_the_provider_adjusts_twice_cannot_skew_the_fit(tmp_path, db, calendar, jp_sessions) -> None:
    # Yahoo's 1306.T history held two closes at a tenth of their level around its 10:1 split
    # (2026-03-30/31): a -90% day, then a +900% one.
    add_local_market(db, jp_sessions, "1306.T")
    for day in jp_sessions[50:52]:
        close = db.query(StockPrice).filter_by(symbol="1306.T", date=day).one().adj_close
        set_close(db, "1306.T", day, close / 10)
    market_dir = write_artifact(tmp_path / "artifacts", as_of=jp_sessions[-1].isoformat(), market="JP")

    twenty = write(market_dir, published(tmp_path, jp_sessions[:60]), db, calendar, market="JP")["horizons"]["20"]

    assert twenty["status"] == "ok"
    assert twenty["fits"][0]["loadings"]["mkt_rf"] == pytest.approx(1.0, abs=0.1)
    # The jump into the glitch and the one out of it are left out.
    assert twenty["fit_days"] == twenty["n_days"] - 2


def test_a_lagging_benchmark_reports_its_last_day_and_the_portfolio_days_after_it(
    tmp_path, db, calendar, jp_sessions
) -> None:
    add_local_market(db, jp_sessions, "1306.T")
    for day in jp_sessions[-5:]:
        db.query(StockPrice).filter_by(symbol="1306.T", date=day).delete()
    market_dir = write_artifact(tmp_path / "artifacts", as_of=jp_sessions[-1].isoformat(), market="JP")

    # Held 60 sessions from the first, then re-entered, so every one of the last five is held.
    sixty = write(market_dir, published(tmp_path, jp_sessions), db, calendar, market="JP")["horizons"]["60"]

    assert sixty["end"] == jp_sessions[-1].isoformat()
    assert (sixty["factors_through"], sixty["days_after_factors"]) == (jp_sessions[-6].isoformat(), 5)


def test_a_market_with_no_seed_and_no_published_list_writes_and_advertises_nothing(
    tmp_path, db, calendar, jp_sessions, monkeypatch, capsys
) -> None:
    add_local_market(db, jp_sessions, "1306.T")
    market_dir = write_artifact(tmp_path / "artifacts", as_of=jp_sessions[-1].isoformat(), market="JP")
    manifest = (market_dir / "manifest.market.json").read_text()
    monkeypatch.setattr(build_static_factor_attribution, "SessionLocal", lambda: contextlib.nullcontext(db))

    code = build_static_factor_attribution.main(["--market", "JP", "--market-dir", str(market_dir)])

    assert code == 1
    assert "::warning::JP has no published factor picks and no committed seed" in capsys.readouterr().out
    assert (market_dir / "manifest.market.json").read_text() == manifest
    assert not (market_dir / "factor_attribution.json").exists()


def test_replayed_picks_too_old_to_count_are_not_named(tmp_path, db, calendar, sessions, factors, seed_dir) -> None:
    add_prices(db, sessions, factors)
    (seed_dir / "factor_picks_seed_us.jsonl").write_text(
        "".join(
            f'{market_history.picks_line({"as_of_date": day.isoformat(), "definition": "minervini-top10-v1", "origin": "replay", "symbols": list(SYMBOLS)})}\n'
            for day in calendar.trading_days("US", date(2024, 6, 3), date(2024, 6, 28))
        )
    )
    market_dir = write_artifact(tmp_path / "artifacts", as_of=AS_OF.isoformat())

    payload = write(market_dir, published(tmp_path, sessions[40:50]), db, calendar)

    assert (payload["picks_since"], payload["replayed_through"]) == (sessions[40].isoformat(), None)
