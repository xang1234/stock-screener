from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd

from app.analysis.patterns.rs_line import blue_dot_series, compute_rs_line
from app.domain.feature_store.run_metadata import feature_run_market
from app.services.preset_screens import (
    PRESET_SCREENS,
    get_preset_chart_symbols,
)

logger = logging.getLogger(__name__)
CHART_BUNDLE_SCHEMA_VERSION = "static-charts-v1"
STATIC_CHART_LIMIT = 200
STATIC_CHART_PERIOD = "6mo"
STATIC_CHART_PERIOD_DAYS = 180
STATIC_CHART_LOOKUP_BATCH_SIZE = 250
STATIC_CHART_PRESET_TOP_N = 200
STATIC_CHART_TOP_N_GROUPS = 50
STATIC_DEFAULT_MARKET = "US"


@dataclass(frozen=True)
class StaticChartBundleConfig:
    chart_limit: int = STATIC_CHART_LIMIT
    lookup_batch_size: int = STATIC_CHART_LOOKUP_BATCH_SIZE
    preset_top_n: int = STATIC_CHART_PRESET_TOP_N
    top_group_count: int = STATIC_CHART_TOP_N_GROUPS
    period: str = STATIC_CHART_PERIOD
    period_days: int = STATIC_CHART_PERIOD_DAYS


class StaticChartBundleExporter:
    def __init__(
        self,
        *,
        price_cache,
        fundamentals_cache,
        benchmark_cache,
        json_writer,
        scan_row_serializer,
        config: StaticChartBundleConfig | None = None,
    ) -> None:
        self._price_cache = price_cache
        self._fundamentals_cache = fundamentals_cache
        self._benchmark_cache = benchmark_cache
        self._write_json = json_writer
        self._serialize_scan_row = scan_row_serializer
        self._config = config or StaticChartBundleConfig()

    def export(
        self,
        *,
        output_dir: Path,
        generated_at: str,
        run,
        rows: list[Any],
        serialized_rows: list[dict[str, Any]] | None = None,
        path_prefix: Path | None = None,
        groups_payload: dict[str, Any] | None = None,
        preset_screens: list[dict[str, Any]] | None = None,
        filings_context_by_symbol: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        normalized_prefix = Path() if path_prefix is None else Path(path_prefix)
        (output_dir / normalized_prefix / "charts").mkdir(parents=True, exist_ok=True)
        market = feature_run_market(run) or STATIC_DEFAULT_MARKET
        benchmark_symbol, benchmark_df = self._market_benchmark_history(
            market, period="2y"
        )
        entries: list[dict[str, Any]] = []
        skipped_symbols: list[str] = []
        row_by_symbol: dict[str, Any] = {}
        ordered_rows = list(rows)

        def item_symbol(item):
            if isinstance(item, dict):
                return item.get("symbol")
            return getattr(item, "symbol", None)

        def item_payload(item):
            if item is None:
                return None
            if isinstance(item, dict):
                return item
            return self._serialize_scan_row(item)

        def emit(symbol, *, rank, stock_data, price_df, fundamentals_value):
            bars = self._serialize_chart_bars(price_df)
            if not bars:
                skipped_symbols.append(symbol)
                return
            rs_line, blue_dots = self._serialize_rs_line(price_df, benchmark_df)
            rel_path = self._chart_payload_path(
                symbol, path_prefix=normalized_prefix
            )
            self._write_json(
                output_dir / rel_path,
                {
                    "schema_version": CHART_BUNDLE_SCHEMA_VERSION,
                    "generated_at": generated_at,
                    "as_of_date": run.as_of_date.isoformat(),
                    "symbol": symbol,
                    "rank": rank,
                    "period": self._config.period,
                    "bars": bars,
                    "rs_line": rs_line,
                    "blue_dots": blue_dots,
                    "benchmark_symbol": benchmark_symbol,
                    "stock_data": stock_data,
                    "fundamentals": fundamentals_value,
                    # "sec_events" / "short_interest" (see static_us_filings_context)
                    **(filings_context_by_symbol or {}).get(symbol, {}),
                },
            )
            entries.append(
                {"symbol": symbol, "rank": rank, "path": rel_path.as_posix()}
            )

        def expand(candidate_symbols, *, log_label):
            extra = sorted(
                candidate_symbols
                - {entry["symbol"] for entry in entries}
                - set(skipped_symbols)
            )
            if not extra:
                return
            before = len(entries)
            serialized_by_symbol = {
                row["symbol"]: row
                for row in (serialized_rows or [])
                if row.get("symbol")
            }
            for row in ordered_rows:
                symbol = item_symbol(row)
                if symbol and symbol not in row_by_symbol:
                    row_by_symbol[symbol] = row
            for offset in range(0, len(extra), self._config.lookup_batch_size):
                batch = extra[offset : offset + self._config.lookup_batch_size]
                price_data = self._price_cache.get_many_cached_only(batch, period="2y")
                fundamentals = self._fundamentals_cache.get_many_cached_only(batch)
                for symbol in batch:
                    resolved_row = row_by_symbol.get(symbol)
                    emit(
                        symbol,
                        rank=None,
                        stock_data=item_payload(resolved_row)
                        or serialized_by_symbol.get(symbol),
                        price_df=price_data.get(symbol),
                        fundamentals_value=fundamentals.get(symbol),
                    )
            logger.info(
                "%s added %d charts (%d extra symbols attempted)",
                log_label,
                len(entries) - before,
                len(extra),
            )

        if serialized_rows is not None:
            ordered_rows = list(serialized_rows)

        for start in range(0, len(ordered_rows), self._config.lookup_batch_size):
            if len(entries) >= self._config.chart_limit:
                break
            batch_rows = list(
                ordered_rows[start : start + self._config.lookup_batch_size]
            )
            symbols = [symbol for row in batch_rows if (symbol := item_symbol(row))]
            price_data = self._price_cache.get_many_cached_only(symbols, period="2y")
            fundamentals = self._fundamentals_cache.get_many_cached_only(symbols)
            for rank, row in enumerate(batch_rows, start=start + 1):
                if len(entries) >= self._config.chart_limit:
                    break
                symbol = item_symbol(row)
                if not symbol:
                    continue
                row_by_symbol[symbol] = row
                emit(
                    symbol,
                    rank=rank,
                    stock_data=item_payload(row),
                    price_df=price_data.get(symbol),
                    fundamentals_value=fundamentals.get(symbol),
                )

        if serialized_rows is not None:
            expand(
                get_preset_chart_symbols(
                    serialized_rows,
                    PRESET_SCREENS if preset_screens is None else preset_screens,
                    self._config.preset_top_n,
                ),
                log_label="Preset screen expansion",
            )
        group_symbols = self._top_group_symbols(
            groups_payload=groups_payload,
            top_n=self._config.top_group_count,
        )
        if group_symbols:
            expand(
                group_symbols,
                log_label=f"Top-{self._config.top_group_count} groups expansion",
            )

        index_path = normalized_prefix / "charts" / "index.json"
        self._write_json(
            output_dir / index_path,
            {
                "schema_version": CHART_BUNDLE_SCHEMA_VERSION,
                "generated_at": generated_at,
                "as_of_date": run.as_of_date.isoformat(),
                "limit": self._config.chart_limit,
                "symbols_total": len(entries),
                "skipped_symbols": skipped_symbols,
                "symbols": entries,
            },
        )
        return {
            "path": index_path.as_posix(),
            "limit": self._config.chart_limit,
            "symbols_total": len(entries),
            "available": bool(entries),
            "skipped_symbols": skipped_symbols,
            "entries": entries,
        }

    @staticmethod
    def _top_group_symbols(*, groups_payload, top_n: int) -> set[str]:
        if not groups_payload or not groups_payload.get("available"):
            return set()
        details = (groups_payload.get("payload") or {}).get("group_details") or {}
        return {
            stock["symbol"]
            for detail in details.values()
            if isinstance(detail, dict)
            and detail.get("current_rank") is not None
            and detail["current_rank"] <= top_n
            for stock in detail.get("stocks") or []
            if isinstance(stock, dict) and stock.get("symbol")
        }

    def _market_benchmark_history(self, market: str, *, period: str):
        for candidate in self._benchmark_cache.get_benchmark_candidates(market):
            history = self._price_cache.get_cached_only(candidate.upper(), period=period)
            if history is not None and not history.empty:
                return candidate, history
        return self._benchmark_cache.get_benchmark_symbol(market), pd.DataFrame()

    def _cutoff(self, index) -> datetime:
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(
            days=self._config.period_days
        )
        index_tz = getattr(index, "tz", None)
        if index_tz is not None:
            return cutoff.tz_convert(index_tz).to_pydatetime()
        return cutoff.tz_localize(None).to_pydatetime()

    def _serialize_rs_line(self, stock_data, benchmark_df):
        if (
            stock_data is None
            or getattr(stock_data, "empty", True)
            or benchmark_df is None
            or benchmark_df.empty
            or "Close" not in benchmark_df.columns
        ):
            return [], []
        line = compute_rs_line(
            stock_data["Close"], benchmark_df["Close"], normalize=True
        )
        blue = blue_dot_series(stock_data["Close"], benchmark_df["Close"])
        cutoff = self._cutoff(line.index)
        line = line[line.index >= cutoff].dropna()
        blue = blue[(blue.index >= cutoff) & blue]
        return (
            [
                {"time": ts.strftime("%Y-%m-%d"), "value": round(float(value), 4)}
                for ts, value in line.items()
            ],
            [ts.strftime("%Y-%m-%d") for ts in blue.index],
        )

    def _serialize_chart_bars(self, data):
        if data is None or getattr(data, "empty", True):
            return []
        filtered = data[data.index >= self._cutoff(data.index)]
        if filtered.empty:
            return []
        frame = filtered.reset_index()
        frame = frame.rename(columns={frame.columns[0]: "Date"})
        frame["Date"] = frame["Date"].dt.strftime("%Y-%m-%d")
        columns = ("Date", "Open", "High", "Low", "Close", "Volume")
        return [
            {
                "date": day,
                "open": round(float(open_), 2),
                "high": round(float(high), 2),
                "low": round(float(low), 2),
                "close": round(float(close), 2),
                "volume": int(volume),
            }
            for day, open_, high, low, close, volume in zip(
                *(frame[column].tolist() for column in columns)
            )
        ]

    @staticmethod
    def _chart_payload_path(symbol: str, *, path_prefix: Path | None = None) -> Path:
        prefix = Path() if path_prefix is None else Path(path_prefix)
        return prefix / "charts" / f"{quote(symbol, safe='')}.json"
