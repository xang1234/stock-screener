"""Characterization tests for static scan bundle export."""

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from app.services.static_scan_bundle_exporter import (
    StaticScanBundleExporter,
    StaticScanBundleRequest,
)


def test_bundle_preserves_compact_projection_and_manifest(tmp_path: Path):
    run = SimpleNamespace(
        id=42,
        as_of_date=date(2026, 8, 21),
        config_json={"materialization_versions": {"opportunity_state": 1}},
    )
    rows = [SimpleNamespace(symbol="NVDA")]
    publication = SimpleNamespace(
        snapshot=SimpleNamespace(
            formula_version="balanced-v1",
            as_of_date=date(2026, 8, 21),
        ),
        market_rs_run_id=9,
        universe_size=5000,
    )
    exporter = StaticScanBundleExporter(
        rs_identity_resolver=lambda *_args, **_kwargs: SimpleNamespace(
            publication=publication
        )
    )

    result = exporter.export_scan_bundle(
        StaticScanBundleRequest(
            output_dir=tmp_path,
            generated_at="2026-08-22T00:00:00Z",
            run=run,
            rows=rows,
            filter_options=SimpleNamespace(
                ibd_industries=(),
                gics_sectors=("Technology",),
                ratings=("Buy",),
            ),
            market="US",
            row_serializer=lambda row: {
                "symbol": row.symbol,
                "composite_score": 88.0,
                "volume": 200_000_000,
                "action_state": "setup_ready",
                "opportunity_state": {"score_pillars": {"trend_integrity": 20.0}},
            },
        )
    )

    chunk = json.loads((tmp_path / "scan/chunks/chunk-0001.json").read_text())
    row = chunk["rows"][0]
    assert row["action_state"] == "setup_ready"
    assert row["opportunity_state"]["score_pillars"]["trend_integrity"] == 20.0
    assert "setup_engine" not in row
    assert result.manifest["features"] == {"opportunity_state": True}
    assert result.manifest["rows_total"] == 1
    assert result.serialized_rows == (row,)


def test_bundle_ranks_fully_scored_rows_before_ipo_only_rows(tmp_path: Path):
    scores = {
        "IPO": (72.0, None, None),
        "BEST": (65.0, 65.0, 62.0),
        "CANSLIM": (60.0, None, 60.0),
    }
    publication = SimpleNamespace(
        snapshot=SimpleNamespace(formula_version="balanced-v1", as_of_date=date(2026, 8, 21)),
        market_rs_run_id=9,
        universe_size=5000,
    )
    exporter = StaticScanBundleExporter(
        rs_identity_resolver=lambda *_args, **_kwargs: SimpleNamespace(
            publication=publication
        )
    )

    result = exporter.export_scan_bundle(
        StaticScanBundleRequest(
            output_dir=tmp_path,
            generated_at="2026-08-22T00:00:00Z",
            run=SimpleNamespace(id=42, as_of_date=date(2026, 8, 21), config_json={}),
            rows=[SimpleNamespace(symbol=symbol) for symbol in scores],
            filter_options=SimpleNamespace(ibd_industries=(), gics_sectors=(), ratings=()),
            market="US",
            row_serializer=lambda row: {
                "symbol": row.symbol,
                "composite_score": scores[row.symbol][0],
                "minervini_score": scores[row.symbol][1],
                "canslim_score": scores[row.symbol][2],
                "volume": 200_000_000,
            },
        )
    )

    assert [row["symbol"] for row in result.serialized_rows] == ["BEST", "CANSLIM", "IPO"]
    assert [row["symbol"] for row in result.manifest["initial_rows"]] == [
        "BEST",
        "CANSLIM",
        "IPO",
    ]


def test_home_rows_keep_every_row_a_home_table_can_show(tmp_path: Path):
    """home_rows.json carries each market-cap threshold's top 20 under the
    default filters, plus every leader and survivor match, in bundle order."""

    def row(symbol, score, cap, **extra):
        return {
            "symbol": symbol,
            "composite_score": score,
            "minervini_score": 60.0,
            "canslim_score": 60.0,
            "volume": 200_000_000,
            "market_cap_usd": cap,
            **extra,
        }

    serialized = {
        "THIN": row("THIN", 99.0, 1e9, volume=1_000),  # fails minVolume
        **{f"R{i:02d}": row(f"R{i:02d}", 90.0 - i, 1e9) for i in range(1, 26)},
        "BIGCAP": row("BIGCAP", 50.0, 1e12),  # top 1 above a $1T threshold
        "SMALL": row("SMALL", 49.0, 5e8),  # 25 bigger rows rank above it
        # The browser reads market_cap for USD rows without market_cap_usd.
        "USDCAP": {**row("USDCAP", 48.0, None), "currency": "USD", "market_cap": 2e12},
        "LEADER": row("LEADER", 10.0, 2e8, ibd_group_rank=5, rs_rating=90),
        "SURV": row("SURV", 5.0, 2e8, correction_survivor=True),
    }
    publication = SimpleNamespace(
        snapshot=SimpleNamespace(formula_version="balanced-v1", as_of_date=date(2026, 8, 21)),
        market_rs_run_id=9,
        universe_size=5000,
    )
    exporter = StaticScanBundleExporter(
        rs_identity_resolver=lambda *_args, **_kwargs: SimpleNamespace(
            publication=publication
        )
    )

    exporter.export_scan_bundle(
        StaticScanBundleRequest(
            output_dir=tmp_path,
            generated_at="2026-08-22T00:00:00Z",
            run=SimpleNamespace(
                id=42,
                as_of_date=date(2026, 8, 21),
                config_json={"materialization_versions": {"opportunity_state": 1}},
            ),
            rows=[SimpleNamespace(symbol=symbol) for symbol in serialized],
            filter_options=SimpleNamespace(ibd_industries=(), gics_sectors=(), ratings=()),
            market="US",
            row_serializer=lambda r: dict(serialized[r.symbol]),
        )
    )

    home = json.loads((tmp_path / "scan/home_rows.json").read_text())
    assert [r["symbol"] for r in home["rows"]] == [
        *(f"R{i:02d}" for i in range(1, 21)),
        "BIGCAP",
        "USDCAP",
        "LEADER",
        "SURV",
    ]
    assert home["default_filters"] == {"minVolume": 100_000_000}
    assert [s["id"] for s in home["preset_screens"]] == [
        "correction_survivors",
        "leaders_in_leading_groups",
    ]


def test_home_rows_select_on_the_values_written_to_disk(tmp_path: Path):
    """A NaN cap is written as null, so it must not count as a cap here."""

    def row(symbol, score, cap):
        return {
            "symbol": symbol,
            "composite_score": score,
            "minervini_score": 60.0,
            "canslim_score": 60.0,
            "volume": 200_000_000,
            "market_cap_usd": cap,
        }

    serialized = {
        **{f"A{i:02d}": row(f"A{i:02d}", 90.0 - i, 1e6) for i in range(20)},
        "NAN0": row("NAN0", 70.5, float("nan")),
        **{f"B{i:02d}": row(f"B{i:02d}", 70.0 - i, 1e6) for i in range(20)},
        "GIANT": row("GIANT", 10.0, 2e12),  # top 1 above a $1T threshold
    }
    publication = SimpleNamespace(
        snapshot=SimpleNamespace(formula_version="balanced-v1", as_of_date=date(2026, 8, 21)),
        market_rs_run_id=9,
        universe_size=5000,
    )
    StaticScanBundleExporter(
        rs_identity_resolver=lambda *_args, **_kwargs: SimpleNamespace(
            publication=publication
        )
    ).export_scan_bundle(
        StaticScanBundleRequest(
            output_dir=tmp_path,
            generated_at="2026-08-22T00:00:00Z",
            run=SimpleNamespace(id=42, as_of_date=date(2026, 8, 21), config_json={}),
            rows=[SimpleNamespace(symbol=symbol) for symbol in serialized],
            filter_options=SimpleNamespace(ibd_industries=(), gics_sectors=(), ratings=()),
            market="US",
            row_serializer=lambda r: dict(serialized[r.symbol]),
        )
    )

    home = json.loads((tmp_path / "scan/home_rows.json").read_text())
    assert "GIANT" in [r["symbol"] for r in home["rows"]]
