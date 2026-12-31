"""Mainland China A-share data access helpers backed by no-key providers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
import importlib
import logging
import signal
import sys
import threading
import time
from typing import Any

import pandas as pd
import requests

from app.domain.markets.cn_symbols import (
    cn_a_share_exchange_for_symbol,
    has_cn_a_share_exchange_conflict,
    infer_cn_a_share_exchange_from_local_code,
    normalize_cn_local_code,
)

from ..config import settings
from .cn_universe_ingestion_adapter import infer_cn_sector
from .percentage_units import fraction_to_percentage_points
from .price_row_normalization import drop_non_finite_close_rows

logger = logging.getLogger(__name__)

_AKSHARE_OHLCV_FAILURE_THRESHOLD = 2
_AKSHARE_OHLCV_COOLDOWN_SECONDS = 300.0
_CN_LISTING_FETCH_ATTEMPTS = 3
_CN_LISTING_RETRY_BASE_DELAY_SECONDS = 5.0
# A failed listing fetch is remembered this long. Per-symbol fundamentals
# read the listing, so without it every CN symbol re-ran the failing fetch
# and its retries: about 65 s each on GitHub runners, where Eastmoney drops
# connections (#522).
_CN_LISTING_FAILURE_COOLDOWN_SECONDS = 900
_BAOSTOCK_LOGOUT_TIMEOUT_SECONDS = 5
_BAOSTOCK_TIMEOUT_THRESHOLD = 3
_BAOSTOCK_COOLDOWN_SECONDS = 300.0
_CN_INDEX_AKSHARE_SYMBOLS_BY_FETCHER = {
    "stock_zh_index_daily": {
        "000001.SS": "sh000001",  # Shanghai Composite
        "000300.SS": "sh000300",  # CSI 300
    },
    "stock_zh_index_daily_em": {
        "000001.SS": "sh000001",  # Shanghai Composite
        "000300.SS": "csi000300",  # CSI 300
    },
}
_CN_INDEX_AKSHARE_FETCHERS = tuple(_CN_INDEX_AKSHARE_SYMBOLS_BY_FETCHER)
_baostock_thread_skip_warned = False


class CnDependencyError(RuntimeError):
    """Raised when a CN market dependency is unavailable."""


class _LimitExpired(BaseException):
    """The alarm of ``_call_with_timeout``, which turns it into a ``Timeout``.

    Not an ``Exception``: BaoStock's socket code swallows those, and the fetch
    would go on with no alarm left and report "no data" (#945).
    """


def _normalize_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    raw = str(value).strip().replace(",", "")
    if not raw or raw == "-":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _first_numeric(row: Any, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        getter = getattr(row, "get", None)
        value = getter(key) if callable(getter) else None
        numeric = _normalize_float(value)
        if numeric is not None:
            return numeric
    return None


def _comparable_margins(net: float | None, gross: float | None) -> dict[str, float | None]:
    """Drop both margins when net exceeds 100 %.

    Both are divided by a revenue that then leaves out a financial group's main
    business (600061: net 6743 and gross 62, where Yahoo has 28.6 and 18.5).
    """
    if net is not None and net > 100:
        return {}
    return {"profit_margin": net, "gross_margin": gross}


def _as_yyyymmdd(value: date | str | None) -> str:
    if isinstance(value, date):
        return value.strftime("%Y%m%d")
    if isinstance(value, str) and value.strip():
        token = value.strip().replace("-", "")
        if len(token) == 8 and token.isdigit():
            return token
    return date.today().strftime("%Y%m%d")


def _as_date(value: date | str | None) -> date:
    if isinstance(value, date):
        return value
    token = str(value or "").strip().replace("-", "")
    if len(token) == 8 and token.isdigit():
        return date.fromisoformat(f"{token[:4]}-{token[4:6]}-{token[6:8]}")
    return date.today()


def _period_start_date(period: str, *, today: date | None = None) -> date:
    current = today or date.today()
    token = str(period or "2y").strip().lower()
    if token == "max":
        return current - timedelta(days=3650)
    if token.endswith("d") and token[:-1].isdigit():
        return current - timedelta(days=int(token[:-1]))
    if token.endswith("mo") and token[:-2].isdigit():
        return current - timedelta(days=int(token[:-2]) * 31)
    if token.endswith("y") and token[:-1].isdigit():
        return current - timedelta(days=int(token[:-1]) * 365)
    return current - timedelta(days=730)


def _board_for_code(local_code: str, exchange: str) -> str:
    if exchange == "SSE" and local_code.startswith("688"):
        return "SSE_STAR"
    if exchange == "SSE":
        return "SSE_MAIN"
    if exchange == "SZSE" and local_code.startswith(("300", "301")):
        return "SZSE_CHINEXT"
    if exchange == "SZSE":
        return "SZSE_MAIN"
    return "BSE"


def _suffix_for_exchange(exchange: str) -> str:
    if exchange == "SZSE":
        return ".SZ"
    if exchange == "BJSE":
        return ".BJ"
    return ".SS"


def _call_with_timeout(fetcher, *, timeout_seconds: int, operation_name: str):
    if timeout_seconds <= 0 or threading.current_thread() is not threading.main_thread():
        return fetcher()
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        return fetcher()

    running = True

    def _raise_timeout(signum, frame):
        del signum, frame
        if running:  # an alarm can still land after the fetch has ended
            raise _LimitExpired(f"{operation_name} timed out after {timeout_seconds}s")

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_delay, previous_interval = signal.getitimer(signal.ITIMER_REAL)
    started_at = time.monotonic()
    try:
        signal.signal(signal.SIGALRM, _raise_timeout)
        # An outer limit that ends sooner still holds.
        signal.setitimer(
            signal.ITIMER_REAL, min(timeout_seconds, previous_delay or timeout_seconds)
        )
        try:
            return fetcher()
        finally:
            running = False
    except (TimeoutError, _LimitExpired) as exc:
        raise requests.exceptions.Timeout(str(exc)) from exc
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_delay > 0 or previous_interval > 0:
            elapsed = time.monotonic() - started_at
            restored_delay = max(previous_delay - elapsed, 0.001)
            signal.setitimer(
                signal.ITIMER_REAL,
                restored_delay,
                previous_interval,
            )


def _baostock_logout(bs: Any) -> None:
    """Log out in a ``finally`` block, unless the fetch ran out of time.

    Its connection is dead then, and the next login opens a new one.
    """
    if isinstance(sys.exc_info()[1], _LimitExpired):
        return
    try:
        _call_with_timeout(
            bs.logout,
            timeout_seconds=_BAOSTOCK_LOGOUT_TIMEOUT_SECONDS,
            operation_name="CN BaoStock logout",
        )
    except Exception:  # pragma: no cover - defensive cleanup
        pass


def _call_listing_with_retries(
    fetcher,
    *,
    timeout_seconds: int,
    operation_name: str,
    attempts: int = _CN_LISTING_FETCH_ATTEMPTS,
    base_delay_seconds: float = _CN_LISTING_RETRY_BASE_DELAY_SECONDS,
):
    """Call a CN listing fetcher with timeout and retry transient request failures."""
    for attempt in range(1, max(1, int(attempts)) + 1):
        try:
            return _call_with_timeout(
                fetcher,
                timeout_seconds=timeout_seconds,
                operation_name=operation_name,
            )
        except requests.exceptions.Timeout:
            raise
        except requests.exceptions.RequestException as exc:
            if attempt >= attempts:
                raise
            delay = max(0.0, float(base_delay_seconds)) * attempt
            logger.warning(
                "%s failed on attempt %d/%d: %s; retrying in %.1fs",
                operation_name,
                attempt,
                attempts,
                exc,
                delay,
            )
            if delay:
                time.sleep(delay)


@dataclass(frozen=True)
class CnDailyPriceRow:
    date: str
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None
    value: float | None = None


class CnMarketDataService:
    """Fetch mainland A-share listings, prices, and core valuation fields."""

    def __init__(
        self,
        *,
        akshare_module: Any | None = None,
        baostock_module: Any | None = None,
        timeout_seconds: int | None = None,
        listing_timeout_seconds: int | None = None,
    ) -> None:
        self._akshare_module = akshare_module
        self._baostock_module = baostock_module
        self._timeout_seconds = int(
            timeout_seconds or settings.universe_source_timeout_seconds
        )
        if listing_timeout_seconds is not None:
            resolved_listing = listing_timeout_seconds
        elif timeout_seconds is not None:
            resolved_listing = timeout_seconds
        else:
            resolved_listing = settings.universe_source_timeout_for("CN")
        self._listing_timeout_seconds = int(resolved_listing)
        self._listing_rows_cache: list[dict[str, Any]] | None = None
        self._listing_failure: tuple[Exception, float] | None = None
        self._akshare_ohlcv_consecutive_failures = 0
        self._akshare_ohlcv_disabled_until = 0.0
        self._baostock_timeouts = 0
        self._baostock_disabled_until = 0.0
        self._baostock_session_open = False
        self._baostock_logged_in = False

    @property
    def _akshare(self):
        if self._akshare_module is None:
            try:
                self._akshare_module = importlib.import_module("akshare")
            except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
                raise CnDependencyError("akshare is required for China market data") from exc
        return self._akshare_module

    @property
    def _baostock(self):
        if self._baostock_module is None:
            try:
                self._baostock_module = importlib.import_module("baostock")
            except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
                raise CnDependencyError("baostock is required for China fallback market data") from exc
        return self._baostock_module

    def listing_rows(self, *, as_of: date | str | None = None) -> list[dict[str, Any]]:
        """Return A-share listing rows from AKShare, with BaoStock fallback.

        BaoStock fallback is restricted to transient AKShare failures only —
        deterministic errors (parser/schema/type bugs) propagate so they fail
        fast instead of being masked by a partial fallback. BaoStock does not
        cover the Beijing Stock Exchange, so the fallback path emits a
        prominent warning; callers that need full BJSE coverage should rely
        on the build script's seeded prior-week universe rescue when this
        path is taken.
        """
        del as_of  # CN listing sources return the current source snapshot.
        if self._listing_rows_cache is not None:
            return [dict(row) for row in self._listing_rows_cache]
        if self._listing_failure is not None:
            error, retry_at = self._listing_failure
            if time.monotonic() < retry_at:
                # Cleared, so re-raising does not grow its traceback per symbol.
                raise error.with_traceback(None)
            self._listing_failure = None
        try:
            rows = self._fetch_listing_rows()
        # Any failure, including AKShare's TypeError on an empty Eastmoney
        # payload: each one would otherwise cost every symbol the retries.
        except Exception as exc:
            self._listing_failure = (
                exc,
                time.monotonic() + _CN_LISTING_FAILURE_COOLDOWN_SECONDS,
            )
            raise
        self._listing_rows_cache = rows
        return [dict(row) for row in rows]

    def _fetch_listing_rows(self) -> list[dict[str, Any]]:

        rows: list[dict[str, Any]] = []
        akshare_error: Exception | None = None
        try:
            frame = self._listing_frame()
        except CnDependencyError:
            raise
        except (requests.exceptions.RequestException, OSError) as exc:
            akshare_error = exc
            frame = None
        if frame is not None and not frame.empty:
            rows = self._rows_from_listing_frame(frame)

        if not rows:
            try:
                baostock_rows = self._baostock_listing_rows()
            except CnDependencyError:
                if akshare_error is not None:
                    raise akshare_error
                baostock_rows = []
            except (requests.exceptions.RequestException, OSError) as exc:
                logger.warning("BaoStock CN listing fallback failed: %s", exc)
                if akshare_error is not None:
                    raise akshare_error from exc
                baostock_rows = []
            if baostock_rows:
                logger.warning(
                    "Using BaoStock CN listing fallback (%d rows). BaoStock "
                    "does not cover the Beijing Stock Exchange, so this "
                    "snapshot omits BJSE listings; downstream consumers "
                    "should treat it as partial.",
                    len(baostock_rows),
                )
                rows = baostock_rows
            elif akshare_error is not None:
                raise akshare_error
            else:
                raise CnDependencyError(
                    "CN listing sources returned no rows (AKShare and BaoStock both empty)"
                )
        return rows

    def _listing_frame(self) -> pd.DataFrame | None:
        spot_error: Exception | None = None
        try:
            frame = self._akshare_spot_frame()
            if frame is not None and not frame.empty:
                return frame
        except CnDependencyError:
            raise
        except Exception as exc:
            spot_error = exc
            logger.warning("AKShare CN spot listing fetch failed: %s", exc)

        fallback_fetcher = getattr(self._akshare, "stock_info_a_code_name", None)
        if callable(fallback_fetcher):
            try:
                frame = _call_listing_with_retries(
                    fallback_fetcher,
                    timeout_seconds=self._listing_timeout_seconds,
                    operation_name="CN A-share code-name fetch",
                )
                if frame is not None and not frame.empty:
                    logger.info("Using AKShare CN code-name listing fallback")
                    return frame
            except Exception as exc:
                logger.warning("AKShare CN code-name listing fallback failed: %s", exc)
                if spot_error is None:
                    raise

        if spot_error is not None:
            raise spot_error
        return None

    def _akshare_spot_frame(self) -> pd.DataFrame | None:
        frame = _call_listing_with_retries(
            self._akshare.stock_zh_a_spot_em,
            timeout_seconds=self._listing_timeout_seconds,
            operation_name="CN A-share listing fetch",
        )
        if frame is None or frame.empty:
            logger.warning("AKShare CN spot listing fetch returned no rows")
        return frame

    def _rows_from_listing_frame(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for raw in frame.to_dict("records"):
            local_code = normalize_cn_local_code(raw.get("代码") or raw.get("code") or raw.get("symbol"))
            exchange = infer_cn_a_share_exchange_from_local_code(local_code)
            if exchange is None:
                continue
            suffix = _suffix_for_exchange(exchange)
            latest_price = _first_numeric(raw, ("最新价", "price"))
            market_cap = _first_numeric(raw, ("总市值", "market_cap"))
            shares_outstanding = None
            if market_cap is not None and latest_price is not None and latest_price > 0:
                shares_outstanding = market_cap / latest_price
            industry = str(raw.get("所属行业") or raw.get("行业") or raw.get("industry") or "").strip()
            board = _board_for_code(local_code, exchange)
            sector = infer_cn_sector(raw.get("sector"), raw.get("industry_group"), industry, board=board)
            rows.append(
                {
                    "symbol": f"{local_code}{suffix}",
                    "local_code": local_code,
                    "name": str(raw.get("名称") or raw.get("name") or "").strip(),
                    "exchange": exchange,
                    "board": board,
                    "sector": sector,
                    "industry_group": industry,
                    "industry": industry,
                    "sub_industry": industry,
                    "market_cap": market_cap,
                    "float_market_cap": _first_numeric(raw, ("流通市值", "float_market_cap")),
                    "shares_outstanding": shares_outstanding,
                    "pe_ratio": _first_numeric(raw, ("市盈率-动态", "市盈率", "pe_ratio")),
                    "price_to_book": _first_numeric(raw, ("市净率", "price_to_book")),
                    "dividend_yield": _first_numeric(raw, ("股息率", "dividend_yield")),
                    "source_board": _board_for_code(local_code, exchange),
                }
            )
        return rows

    def core_fundamentals(
        self,
        local_code: str,
        *,
        as_of: date | str | None = None,
    ) -> dict[str, Any]:
        """Return latest AKShare/Eastmoney valuation fields for one A-share."""
        code = normalize_cn_local_code(local_code)
        fields: dict[str, Any] = {}
        for row in self.listing_rows(as_of=as_of):
            if row.get("local_code") != code:
                continue
            fields.update(
                {
                    "market_cap": row.get("market_cap"),
                    "shares_outstanding": row.get("shares_outstanding"),
                    "pe_ratio": row.get("pe_ratio"),
                    "price_to_book": row.get("price_to_book"),
                    "dividend_yield": row.get("dividend_yield"),
                    "sector": row.get("sector"),
                    "industry": row.get("industry"),
                }
            )
            break
        return {key: value for key, value in fields.items() if value not in (None, "")}

    def statement_fundamentals(
        self,
        local_code: str,
        *,
        as_of: date | str | None = None,
    ) -> dict[str, Any]:
        """Return statement ratios from AKShare (Sina), with BaoStock fallback.

        Reports count from January, so return on equity, return on assets and
        Sina's EPS are left out: they are not twelve-month figures.
        """
        code = normalize_cn_local_code(local_code)
        try:
            ak_fields = self._statement_fundamentals_from_akshare(code, as_of=as_of)
            if ak_fields:
                return ak_fields
        except CnDependencyError:
            raise
        except Exception as exc:  # pragma: no cover - network/API variability
            logger.warning("AKShare CN fundamentals fetch failed for %s: %s", code, exc)

        if infer_cn_a_share_exchange_from_local_code(code) in (None, "BJSE"):
            return {}  # BaoStock has none of these
        try:
            return self._call_baostock(
                lambda: self._statement_fundamentals_from_baostock(code, as_of=as_of),
                operation_name="CN BaoStock statement fundamentals fetch",
            )
        except CnDependencyError:
            raise
        except Exception as exc:  # pragma: no cover - network/API variability
            logger.warning("BaoStock CN fundamentals fetch failed for %s: %s", code, exc)
            return {}

    def _statement_fundamentals_from_akshare(
        self,
        local_code: str,
        *,
        as_of: date | str | None = None,
    ) -> dict[str, Any]:
        year = _as_date(as_of).year if as_of is not None else date.today().year
        fetcher = getattr(self._akshare, "stock_financial_analysis_indicator", None)
        if not callable(fetcher):
            return {}
        frame = _call_with_timeout(
            lambda: fetcher(symbol=local_code, start_year=str(max(1990, year - 2))),
            timeout_seconds=self._timeout_seconds,
            operation_name="CN statement fundamentals fetch",
        )
        if frame is None or frame.empty:
            return {}
        row = frame.iloc[-1]  # AKShare sorts by date, oldest first
        # Sina leaves 销售毛利率(%) blank and sends 0 for a missing cost ratio.
        cost_ratio = _first_numeric(row, ("主营业务成本率(%)",))
        # No debt/equity: 产权比率(%) counts most liabilities as debt, and is about 0
        # for banks and brokers (600030: 0.002, where Yahoo has 215.7).
        fields = {
            **_comparable_margins(
                net=_first_numeric(row, ("销售净利率(%)",)),
                gross=round(100 - cost_ratio, 4) if cost_ratio else None,
            ),
            "current_ratio": _first_numeric(row, ("流动比率",)),
            "quick_ratio": _first_numeric(row, ("速动比率",)),
        }
        return {key: value for key, value in fields.items() if value is not None}

    def _statement_fundamentals_from_baostock(
        self,
        local_code: str,
        *,
        as_of: date | str | None = None,
    ) -> dict[str, Any]:
        bs = self._baostock
        exchange = infer_cn_a_share_exchange_from_local_code(local_code)
        bs_prefix = "sh" if exchange == "SSE" else "sz"
        bs_code = f"{bs_prefix}.{local_code}"
        target_date = _as_date(as_of)
        year, quarter = target_date.year, (target_date.month - 1) // 3  # last ended quarter

        def first_row(query: Any) -> dict[str, Any]:
            if query.error_code != "0":
                raise RuntimeError(f"BaoStock error {query.error_code}")
            return dict(zip(query.fields, query.get_row_data())) if query.next() else {}

        login_result = bs.login()
        if getattr(login_result, "error_code", "0") != "0":
            return {}
        try:
            # A quarter has no row until the company files. In April, before the
            # annual and first-quarter deadline, the latest can be two quarters older.
            for _ in range(3):
                if quarter == 0:
                    year, quarter = year - 1, 4
                profit = first_row(bs.query_profit_data(code=bs_code, year=year, quarter=quarter))
                if profit:
                    break
                quarter -= 1
            else:
                return {}
            try:
                balance = first_row(bs.query_balance_data(code=bs_code, year=year, quarter=quarter))
            except Exception as exc:  # keep the profit fields
                logger.warning("BaoStock CN balance fetch failed for %s: %s", local_code, exc)
                balance = {}
            # BaoStock sends margins as fractions; AKShare above sends percentage points.
            fields = {
                "eps_current": _first_numeric(profit, ("epsTTM",)),
                **_comparable_margins(
                    net=fraction_to_percentage_points(_first_numeric(profit, ("npMargin",))),
                    gross=fraction_to_percentage_points(_first_numeric(profit, ("gpMargin",))),
                ),
                "current_ratio": _first_numeric(balance, ("currentRatio",)),
                "quick_ratio": _first_numeric(balance, ("quickRatio",)),
            }
            return {key: value for key, value in fields.items() if value is not None}
        finally:
            _baostock_logout(bs)

    def daily_ohlcv(
        self,
        symbol_or_local_code: str,
        *,
        start: date | str,
        end: date | str | None = None,
    ) -> list[CnDailyPriceRow]:
        """Return native CN OHLCV rows from AKShare, with BaoStock fallback."""
        if has_cn_a_share_exchange_conflict(symbol_or_local_code):
            logger.info(
                "Skipping CN A-share OHLCV for suffix-conflicting symbol %s",
                symbol_or_local_code,
            )
            return []
        code = normalize_cn_local_code(symbol_or_local_code)
        exchange = cn_a_share_exchange_for_symbol(symbol_or_local_code)
        has_baostock = exchange not in (None, "BJSE")
        # BaoStock is refused off the main thread, so nothing covers AKShare there.
        has_baostock_fallback = (
            has_baostock and threading.current_thread() is threading.main_thread()
        )
        start_token = _as_yyyymmdd(start)
        end_token = _as_yyyymmdd(end or date.today())
        if not has_baostock_fallback or self._should_try_akshare_ohlcv():
            try:
                frame = _call_with_timeout(
                    lambda: self._akshare.stock_zh_a_hist(
                        symbol=code,
                        period="daily",
                        start_date=start_token,
                        end_date=end_token,
                        adjust="",
                    ),
                    timeout_seconds=self._timeout_seconds,
                    operation_name=f"CN OHLCV fetch for {code}",
                )
                rows = self._daily_rows_from_akshare_frame(frame)
                if rows:
                    self._record_akshare_ohlcv_success()
                    return rows
            except CnDependencyError:
                raise
            except Exception as exc:  # pragma: no cover - network variability
                if has_baostock_fallback:
                    self._record_akshare_ohlcv_failure()
                logger.warning("AKShare CN OHLCV fetch failed for %s: %s", code, exc)

        if not has_baostock:
            return []
        return self._call_baostock(
            lambda: self._daily_ohlcv_from_baostock(code, start=start_token, end=end_token),
            operation_name=f"CN BaoStock OHLCV fetch for {code}",
        )

    def _should_try_akshare_ohlcv(self) -> bool:
        return time.monotonic() >= self._akshare_ohlcv_disabled_until

    def _record_akshare_ohlcv_success(self) -> None:
        self._akshare_ohlcv_consecutive_failures = 0
        self._akshare_ohlcv_disabled_until = 0.0

    def _record_akshare_ohlcv_failure(self) -> None:
        self._akshare_ohlcv_consecutive_failures += 1
        if self._akshare_ohlcv_consecutive_failures < _AKSHARE_OHLCV_FAILURE_THRESHOLD:
            return
        self._akshare_ohlcv_disabled_until = time.monotonic() + _AKSHARE_OHLCV_COOLDOWN_SECONDS
        logger.warning(
            "Temporarily disabling AKShare CN OHLCV after %d consecutive failures; using BaoStock fallback",
            self._akshare_ohlcv_consecutive_failures,
        )

    @staticmethod
    def _daily_rows_from_akshare_frame(frame: pd.DataFrame | None) -> list[CnDailyPriceRow]:
        if frame is None or frame.empty:
            return []
        result: list[CnDailyPriceRow] = []
        for _, row in frame.iterrows():
            result.append(
                CnDailyPriceRow(
                    date=str(row.get("日期") or row.get("date") or "")[:10],
                    open=_first_numeric(row, ("开盘", "open")),
                    high=_first_numeric(row, ("最高", "high")),
                    low=_first_numeric(row, ("最低", "low")),
                    close=_first_numeric(row, ("收盘", "close")),
                    volume=_first_numeric(row, ("成交量", "volume")),
                    value=_first_numeric(row, ("成交额", "amount")),
                )
            )
        return [row for row in result if row.date]

    def _baostock_listing_rows(self) -> list[dict[str, Any]]:
        """Fall back to BaoStock's all-stock query for the CN listing universe.

        Returns rows in the shape produced by ``_rows_from_listing_frame`` with
        ``None`` for fields BaoStock does not expose (market cap, P/E, etc.).
        BaoStock only covers SSE and SZSE; Beijing-listed codes are skipped.
        """
        bs = self._baostock

        def _fetch_rows() -> list[dict[str, Any]]:
            today = date.today().strftime("%Y-%m-%d")
            login_result = bs.login()
            if getattr(login_result, "error_code", "0") != "0":
                return []
            rows: list[dict[str, Any]] = []
            try:
                query = bs.query_all_stock(day=today)
                if getattr(query, "error_code", "0") != "0":
                    return []
                fields = list(getattr(query, "fields", []) or [])
                while query.next():
                    data = dict(zip(fields, query.get_row_data()))
                    code = str(data.get("code") or "").strip()
                    if not code:
                        continue
                    trade_status = str(data.get("tradeStatus") or "").strip()
                    if trade_status and trade_status != "1":
                        continue
                    raw_code = code.split(".", 1)[1] if "." in code else code
                    local_code = normalize_cn_local_code(raw_code)
                    exchange = infer_cn_a_share_exchange_from_local_code(local_code)
                    if exchange is None or exchange == "BJSE":
                        continue
                    suffix = _suffix_for_exchange(exchange)
                    board = _board_for_code(local_code, exchange)
                    rows.append(
                        {
                            "symbol": f"{local_code}{suffix}",
                            "local_code": local_code,
                            "name": str(data.get("code_name") or "").strip(),
                            "exchange": exchange,
                            "board": board,
                            "sector": infer_cn_sector(None, None, "", board=board),
                            "industry_group": "",
                            "industry": "",
                            "sub_industry": "",
                            "market_cap": None,
                            "float_market_cap": None,
                            "shares_outstanding": None,
                            "pe_ratio": None,
                            "price_to_book": None,
                            "dividend_yield": None,
                            "source_board": board,
                        }
                    )
            finally:
                _baostock_logout(bs)
            return rows

        return _call_with_timeout(
            _fetch_rows,
            timeout_seconds=self._listing_timeout_seconds,
            operation_name="CN A-share BaoStock listing fetch",
        )

    def _daily_ohlcv_from_baostock(
        self,
        local_code: str,
        *,
        start: str,
        end: str,
    ) -> list[CnDailyPriceRow]:
        exchange = infer_cn_a_share_exchange_from_local_code(local_code)
        if exchange is None or exchange == "BJSE":
            return []
        bs_prefix = "sh" if exchange == "SSE" else "sz"
        bs_code = f"{bs_prefix}.{local_code}"
        with self.baostock_session():
            for attempt in (1, 2):
                try:
                    rows = self._query_baostock_ohlcv(bs_code, start=start, end=end)
                except _LimitExpired:
                    self._baostock_logged_in = False
                    raise
                except Exception:
                    rows = None
                    if attempt == 2:
                        self._baostock_logged_in = False
                        raise
                if rows is not None:
                    return rows
                # The shared login may have expired, dropped, or been logged out
                # by another BaoStock caller: log in again once and retry.
                self._baostock_logged_in = False
            return []

    def _call_baostock(self, fetcher, *, operation_name: str):
        """Run one symbol's BaoStock fetch within its limit.

        A dead server would cost every symbol the full limit, so repeated
        timeouts make later symbols skip BaoStock for a while. Only data clears
        the count: BaoStock reports a refused connection as "no data".
        """
        # The limit needs SIGALRM, so a request thread has none. BaoStock also
        # keeps its socket in module globals, which threads would share.
        if threading.current_thread() is not threading.main_thread():
            global _baostock_thread_skip_warned
            if not _baostock_thread_skip_warned:
                _baostock_thread_skip_warned = True
                logger.warning(
                    "Skipping BaoStock: the CN fetch is off the main thread, where its "
                    "time limit cannot be enforced. Celery solo or prefork pools keep "
                    "the fallback."
                )
            raise requests.exceptions.Timeout(
                f"{operation_name} skipped: BaoStock needs the main thread"
            )
        if time.monotonic() < self._baostock_disabled_until:
            raise requests.exceptions.Timeout(
                f"{operation_name} skipped: BaoStock keeps timing out"
            )
        try:
            result = _call_with_timeout(
                fetcher,
                timeout_seconds=self._timeout_seconds,
                operation_name=operation_name,
            )
        except requests.exceptions.Timeout:
            self._baostock_timeouts += 1
            if self._baostock_timeouts >= _BAOSTOCK_TIMEOUT_THRESHOLD:
                self._baostock_disabled_until = time.monotonic() + _BAOSTOCK_COOLDOWN_SECONDS
                logger.warning(
                    "Skipping BaoStock for %.0fs after %d timeouts",
                    _BAOSTOCK_COOLDOWN_SECONDS,
                    self._baostock_timeouts,
                )
            raise
        if result:
            self._baostock_timeouts = 0
        return result

    @contextmanager
    def baostock_session(self):
        """Share one BaoStock login across the OHLCV fetches inside the block.

        Login is ~90% of a single-symbol BaoStock fetch, and CN falls back to
        BaoStock for every symbol when AKShare is unreachable (as it is from
        GitHub runners). Re-entrant: a standalone fetch opens and closes its
        own session; fetches inside an open block reuse it.
        """
        if self._baostock_session_open:
            yield
            return
        self._baostock_session_open = True
        try:
            yield
        finally:
            self._baostock_session_open = False
            if self._baostock_logged_in:
                self._baostock_logged_in = False
                _baostock_logout(self._baostock)

    def _query_baostock_ohlcv(
        self,
        bs_code: str,
        *,
        start: str,
        end: str,
    ) -> list[CnDailyPriceRow] | None:
        """Return rows, ``[]`` when login fails, or ``None`` when the query errors."""
        bs = self._baostock
        if not self._baostock_logged_in:
            login_result = bs.login()
            if getattr(login_result, "error_code", "0") != "0":
                return []
            self._baostock_logged_in = True
        query = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume,amount",
            start_date=f"{start[:4]}-{start[4:6]}-{start[6:8]}",
            end_date=f"{end[:4]}-{end[4:6]}-{end[6:8]}",
            frequency="d",
            adjustflag="3",
        )
        if getattr(query, "error_code", "0") != "0":
            return None
        rows: list[CnDailyPriceRow] = []
        while query.next():
            item = query.get_row_data()
            rows.append(
                CnDailyPriceRow(
                    date=item[0],
                    open=_normalize_float(item[1]),
                    high=_normalize_float(item[2]),
                    low=_normalize_float(item[3]),
                    close=_normalize_float(item[4]),
                    volume=_normalize_float(item[5]),
                    value=_normalize_float(item[6]),
                )
            )
        return rows

    def daily_ohlcv_dataframe(
        self,
        symbol_or_local_code: str,
        *,
        period: str = "2y",
        end: date | str | None = None,
    ) -> pd.DataFrame | None:
        """Return CN OHLCV as the canonical price-cache DataFrame shape."""
        end_date = _as_date(end)
        rows = self.daily_ohlcv(
            symbol_or_local_code,
            start=_period_start_date(period, today=end_date),
            end=end_date,
        )
        if not rows:
            return None

        return self._daily_frame_from_rows(rows)

    def index_ohlcv_dataframe(
        self,
        symbol: str,
        *,
        period: str = "2y",
        end: date | str | None = None,
        required_as_of_date: date | str | None = None,
    ) -> pd.DataFrame | None:
        """Return CN index OHLCV for benchmark symbols such as 000300.SS."""
        normalized_symbol = str(symbol).strip().upper()
        if not any(normalized_symbol in symbols for symbols in _CN_INDEX_AKSHARE_SYMBOLS_BY_FETCHER.values()):
            return None

        end_date = _as_date(end)
        start_date = _period_start_date(period, today=end_date)
        required_date = _as_date(required_as_of_date) if required_as_of_date is not None else None
        for fetcher_name in _CN_INDEX_AKSHARE_FETCHERS:
            akshare_symbol = _CN_INDEX_AKSHARE_SYMBOLS_BY_FETCHER[fetcher_name].get(normalized_symbol)
            if akshare_symbol is None:
                continue
            fetcher = getattr(self._akshare, fetcher_name, None)
            if not callable(fetcher):
                continue
            try:
                frame = _call_with_timeout(
                    lambda fetcher=fetcher: fetcher(symbol=akshare_symbol),
                    timeout_seconds=self._timeout_seconds,
                    operation_name=f"CN index OHLCV fetch for {akshare_symbol}",
                )
            except Exception as exc:  # pragma: no cover - network variability
                logger.warning(
                    "AKShare CN index OHLCV fetch failed for %s via %s: %s",
                    akshare_symbol,
                    fetcher_name,
                    exc,
                )
                continue

            result = self._daily_frame_from_rows(self._daily_rows_from_akshare_frame(frame))
            if result is None:
                continue
            date_index = pd.Series(result.index.date, index=result.index)
            result = result[(date_index >= start_date) & (date_index <= end_date)]
            result = drop_non_finite_close_rows(result)
            if not result.empty:
                if required_date is not None:
                    eligible_dates = [
                        row_date
                        for row_date in result.index.date
                        if row_date <= required_date
                    ]
                    if not eligible_dates or max(eligible_dates) != required_date:
                        logger.warning(
                            "AKShare CN index OHLCV fetch for %s via %s is stale for %s",
                            akshare_symbol,
                            fetcher_name,
                            required_date.isoformat(),
                        )
                        continue
                return result
        return None

    @staticmethod
    def _daily_frame_from_rows(rows: list[CnDailyPriceRow]) -> pd.DataFrame | None:
        if not rows:
            return None
        frame = pd.DataFrame(
            [
                {
                    "Date": row.date,
                    "Open": row.open,
                    "High": row.high,
                    "Low": row.low,
                    "Close": row.close,
                    "Adj Close": row.close,
                    "Volume": row.volume,
                }
                for row in rows
            ]
        )
        frame["Date"] = pd.to_datetime(frame["Date"])
        frame = frame.set_index("Date").sort_index()
        return frame[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
