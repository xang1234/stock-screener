import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
from app.services.static_artifact_combiner import (
    StaticArtifactCombiner,
    StaticArtifactDamagedError,
    StaticArtifactIncompatibleError,
    annotate_publication_lag,
)
from app.services.static_options_section import StaticOptionsSection
from app.services.static_site_errors import NoPublishedStaticMarketArtifact
from app.services.static_site_export_service import (
    STATIC_DEFAULT_MARKET,
    STATIC_MARKET_METADATA_FILENAME,
    STATIC_SITE_SCHEMA_VERSION,
    STATIC_SUPPORTED_MARKETS,
)


# An artifact built before the single-formula cutover.
STORED_LEGACY_FORMULA = "legacy-linear-v1"


def write_market_artifact(
    root: Path,
    *,
    market: str,
    formula: str,
    scan_formula: str | None = None,
    chunk_formula: str | None = None,
    breadth_revision: int | None = None,
    breadth_source_revision: str | None = None,
) -> Path:
    # actions/upload-artifact uploads the contents of the selected market
    # directory, so download-artifact restores manifest.market.json directly
    # beneath the artifact-name directory.
    market_dir = root / f"static-market-{market}"
    chunk_dir = market_dir / "scan" / "chunks"
    chunk_dir.mkdir(parents=True)
    chunk_path = f"markets/{market.lower()}/scan/chunks/chunk-0001.json"
    (chunk_dir / "chunk-0001.json").write_text(
        json.dumps(
            {
                "rs_formula_version": chunk_formula or formula,
                "rows": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (market_dir / "scan" / "manifest.json").write_text(
        json.dumps(
            {
                "rs_formula_version": scan_formula or formula,
                "chunks": [{"path": chunk_path, "count": 0}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    entry = {
        "market": market,
        "display_name": market,
        "as_of_date": "2026-04-10",
        "rs_formula_version": formula,
        "features": {
            "scan": True,
            "breadth": breadth_revision is not None,
            "groups": False,
            "charts": False,
        },
        "pages": {
            "scan": {"path": f"markets/{market.lower()}/scan/manifest.json"}
        },
        "assets": {},
    }
    (market_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-04-10T22:00:00Z",
                "market": market,
                "entry": entry,
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )
    if breadth_revision is not None:
        (market_dir / "breadth.json").write_text(
            json.dumps(
                {
                    "schema_version": STATIC_SITE_SCHEMA_VERSION,
                    "available": True,
                    "source_revision": (
                        breadth_source_revision
                        or f"2026-04-10|breadth-r{breadth_revision}"
                    ),
                    "payload": {
                        "current": {
                            "market": market,
                            "date": "2026-04-10",
                            "calculation_revision": breadth_revision,
                        }
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return root


def combiner() -> StaticArtifactCombiner:
    return StaticArtifactCombiner(
        schema_version=STATIC_SITE_SCHEMA_VERSION,
        supported_markets=STATIC_SUPPORTED_MARKETS,
        default_market=STATIC_DEFAULT_MARKET,
    )


def test_combiner_accepts_downloaded_market_artifact_layout(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
    )

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=None,
        output_dir=tmp_path / "out",
        required_markets=["US"],
        clean=True,
    )

    assert result.manifest["markets"]["US"]["rs_formula_version"] == (
        BALANCED_RS_FORMULA_VERSION
    )
    assert (
        tmp_path / "out" / "markets" / "us" / "scan" / "chunks" / "chunk-0001.json"
    ).is_file()


def test_combiner_rejects_wrong_formula_current_without_using_fallback(tmp_path):
    current = write_market_artifact(
        tmp_path / "current", market="US", formula=STORED_LEGACY_FORMULA
    )
    fallback = write_market_artifact(
        tmp_path / "fallback", market="US", formula=BALANCED_RS_FORMULA_VERSION
    )
    output = tmp_path / "out"
    output.mkdir()
    sentinel = output / "sentinel"
    sentinel.write_text("last-good", encoding="utf-8")
    with pytest.raises(StaticArtifactIncompatibleError, match="US current"):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=fallback,
            output_dir=output,
            required_markets=["US"],
            clean=True,
        )
    assert sentinel.read_text(encoding="utf-8") == "last-good"


def test_combiner_rejects_wrong_formula_fallback_and_says_why(tmp_path):
    fallback = write_market_artifact(
        tmp_path / "fallback", market="HK", formula=STORED_LEGACY_FORMULA
    )
    with pytest.raises(NoPublishedStaticMarketArtifact) as exc_info:
        combiner().combine(
            artifacts_dir=tmp_path / "empty-current",
            fallback_artifacts_dir=fallback,
            output_dir=tmp_path / "out",
            required_markets=["HK"],
            clean=True,
        )
    assert exc_info.value.markets == ("HK",)
    assert str(exc_info.value) == (
        "No published compatible static artifact is available for required "
        "Markets: HK. Rejected: HK fallback artifact uses incompatible RS "
        f"formula: Scan chunk chunk-0001.json={STORED_LEGACY_FORMULA!r}, "
        f"Scan manifest={STORED_LEGACY_FORMULA!r}, market entry={STORED_LEGACY_FORMULA!r}; "
        f"expected {BALANCED_RS_FORMULA_VERSION!r}."
    )


def test_combiner_omits_an_optional_market_whose_only_artifact_is_stale(tmp_path):
    (tmp_path / "empty").mkdir()
    selection = write_market_artifact(
        tmp_path / "selection", market="US", formula=BALANCED_RS_FORMULA_VERSION
    )
    write_market_artifact(selection, market="HK", formula=STORED_LEGACY_FORMULA)

    result = combiner().combine(
        artifacts_dir=tmp_path / "empty",
        fallback_artifacts_dir=selection,
        output_dir=tmp_path / "out",
        required_markets=["US"],
        optional_markets=["HK"],
        clean=True,
    )

    assert result.manifest["supported_markets"] == ["US"]
    assert "HK" in result.manifest["unavailable_markets"]
    assert result.warnings[0] == (
        "Ignored static market artifact: HK fallback artifact uses incompatible "
        f"RS formula: Scan chunk chunk-0001.json={STORED_LEGACY_FORMULA!r}, "
        f"Scan manifest={STORED_LEGACY_FORMULA!r}, market entry={STORED_LEGACY_FORMULA!r}; "
        f"expected {BALANCED_RS_FORMULA_VERSION!r}"
    )


def test_combiner_rejects_swapped_artifact_name_and_manifest_market(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="AU",
        formula=BALANCED_RS_FORMULA_VERSION,
    )
    artifact_dir = current / "static-market-AU"
    manifest_path = artifact_dir / STATIC_MARKET_METADATA_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["market"] = "US"
    manifest["entry"]["market"] = "US"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(RuntimeError, match="market 'US'; expected 'AU'"):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=None,
            output_dir=tmp_path / "out",
            required_markets=["AU"],
            clean=True,
        )


def test_combiner_omits_optional_market_without_current_or_fallback_artifact(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
    )

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=tmp_path / "empty-fallback",
        output_dir=tmp_path / "out",
        required_markets=["US", "CN"],
        optional_markets={"CN"},
        clean=True,
    )

    assert result.manifest["supported_markets"] == ["US"]
    assert "CN" not in result.manifest["markets"]
    assert not (tmp_path / "out" / "markets" / "cn").exists()
    assert any("CN was omitted" in warning for warning in result.manifest["warnings"])


def test_combiner_removes_stale_optional_market_directory_on_incremental_publish(
    tmp_path,
):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
    )
    output_dir = tmp_path / "out"
    stale_cn_scan_dir = output_dir / "markets" / "cn" / "scan"
    stale_cn_scan_dir.mkdir(parents=True)
    (stale_cn_scan_dir / "manifest.json").write_text("{}", encoding="utf-8")

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=tmp_path / "empty-fallback",
        output_dir=output_dir,
        required_markets=["US", "CN"],
        optional_markets={"CN"},
        clean=False,
    )

    assert result.manifest["supported_markets"] == ["US"]
    assert (output_dir / "markets" / "us").is_dir()
    assert not (output_dir / "markets" / "cn").exists()


def test_combiner_surfaces_stale_optional_market_cleanup_errors(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
    )
    output_dir = tmp_path / "out"
    stale_cn_path = output_dir / "markets" / "cn"
    stale_cn_path.parent.mkdir(parents=True)
    stale_cn_path.write_text("stale", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=tmp_path / "empty-fallback",
            output_dir=output_dir,
            required_markets=["US", "CN"],
            optional_markets={"CN"},
            clean=False,
        )

    assert stale_cn_path.is_file()
    assert not (output_dir / "markets" / "us").exists()


def test_combiner_validates_optional_market_formula_when_artifact_exists(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="CN",
        formula=STORED_LEGACY_FORMULA,
    )

    with pytest.raises(StaticArtifactIncompatibleError, match="CN current"):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=None,
            output_dir=tmp_path / "out",
            required_markets=["CN"],
            optional_markets={"CN"},
            clean=True,
        )


def test_combiner_rejects_wrong_scan_manifest_formula(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
        scan_formula=STORED_LEGACY_FORMULA,
    )

    with pytest.raises(
        StaticArtifactIncompatibleError,
        match="Scan manifest='legacy-linear-v1'",
    ):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=None,
            output_dir=tmp_path / "out",
            required_markets=["US"],
            clean=True,
        )


def test_combiner_rejects_wrong_scan_chunk_formula(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
        chunk_formula=STORED_LEGACY_FORMULA,
    )

    with pytest.raises(
        StaticArtifactIncompatibleError,
        match="Scan chunk chunk-0001.json='legacy-linear-v1'",
    ):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=None,
            output_dir=tmp_path / "out",
            required_markets=["US"],
            clean=True,
        )


def test_combiner_requires_every_required_market(tmp_path):
    current = write_market_artifact(
        tmp_path / "current", market="US", formula=BALANCED_RS_FORMULA_VERSION
    )
    with pytest.raises(NoPublishedStaticMarketArtifact) as exc_info:
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=None,
            output_dir=tmp_path / "out",
            required_markets=["US", "HK"],
            clean=True,
        )
    assert exc_info.value.markets == ("HK",)


def test_combiner_accepts_current_breadth_revision_three(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
        breadth_revision=3,
    )

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=None,
        output_dir=tmp_path / "out",
        required_markets=["US"],
        clean=True,
    )

    assert result.manifest["markets"]["US"]["features"]["breadth"] is True


def test_combiner_rejects_current_breadth_revision_two(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
        breadth_revision=2,
    )

    with pytest.raises(StaticArtifactIncompatibleError, match="breadth revision"):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=None,
            output_dir=tmp_path / "out",
            required_markets=["US"],
            clean=True,
        )


def test_combiner_filters_revision_two_breadth_fallback(tmp_path):
    fallback = write_market_artifact(
        tmp_path / "fallback",
        market="HK",
        formula=BALANCED_RS_FORMULA_VERSION,
        breadth_revision=2,
    )

    with pytest.raises(NoPublishedStaticMarketArtifact) as exc_info:
        combiner().combine(
            artifacts_dir=tmp_path / "empty-current",
            fallback_artifacts_dir=fallback,
            output_dir=tmp_path / "out",
            required_markets=["HK"],
            clean=True,
        )
    assert str(exc_info.value) == (
        "No published compatible static artifact is available for required "
        "Markets: HK. Rejected: HK fallback artifact uses incompatible breadth "
        "revision: revision=2, source_revision='2026-04-10|breadth-r2'; "
        "expected 3 and marker '|breadth-r3'."
    )


def test_combiner_rejects_revision_three_with_revision_two_source_marker(tmp_path):
    current = write_market_artifact(
        tmp_path / "current",
        market="US",
        formula=BALANCED_RS_FORMULA_VERSION,
        breadth_revision=3,
        breadth_source_revision="2026-04-10|breadth-r2",
    )

    with pytest.raises(StaticArtifactIncompatibleError, match="breadth revision"):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=None,
            output_dir=tmp_path / "out",
            required_markets=["US"],
            clean=True,
        )


def _rewrite_entry(root: Path, market: str, **changes) -> Path:
    path = root / f"static-market-{market}" / STATIC_MARKET_METADATA_FILENAME
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["entry"].update(changes)
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return path.parent


def _validate_assets(market_dir: Path) -> None:
    entry = json.loads(
        (market_dir / STATIC_MARKET_METADATA_FILENAME).read_text(encoding="utf-8")
    )["entry"]
    StaticArtifactCombiner._validate_advertised_assets(
        market="US", source_label="fallback", entry=entry, market_dir=market_dir
    )


@pytest.mark.parametrize(
    "pages, files, message",
    [
        ({"home": {"path": "markets/us/home.json"}}, {}, "absent.*home.json"),
        (
            {"home": {"path": "markets/us/home.json"}},
            {"home.json": "{not json"},
            "home.json.*parse",
        ),
        ({"home": {"path": "markets/us/../../escape.json"}}, {}, "escapes"),
    ],
)
def test_advertised_page_paths_must_exist_inside_root_and_parse(
    tmp_path: Path, pages, files, message
) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = _rewrite_entry(tmp_path, "US", pages=pages)
    # The escape target exists, so only the containment check can reject it.
    (tmp_path / "escape.json").write_text("{}", encoding="utf-8")
    for name, text in files.items():
        (market_dir / name).write_text(text, encoding="utf-8")

    with pytest.raises(StaticArtifactDamagedError, match=message):
        _validate_assets(market_dir)


def test_chart_index_symbol_paths_must_stay_inside_root(tmp_path: Path) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    (market_dir / "charts").mkdir()
    (market_dir / "charts" / "index.json").write_text(
        json.dumps({"symbols": [{"symbol": "X", "path": "markets/us/../../x.json"}]}),
        encoding="utf-8",
    )
    (tmp_path / "x.json").write_text("{}", encoding="utf-8")
    _rewrite_entry(
        tmp_path, "US", assets={"charts": {"path": "markets/us/charts/index.json"}}
    )

    with pytest.raises(StaticArtifactDamagedError, match="escapes"):
        _validate_assets(market_dir)


def test_chart_index_symbol_payload_must_exist(tmp_path: Path) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    (market_dir / "charts").mkdir()
    (market_dir / "charts" / "index.json").write_text(
        json.dumps({"symbols": [{"symbol": "X", "path": "markets/us/charts/X.json"}]}),
        encoding="utf-8",
    )
    _rewrite_entry(
        tmp_path, "US", assets={"charts": {"path": "markets/us/charts/index.json"}}
    )

    with pytest.raises(StaticArtifactDamagedError, match="X.json"):
        _validate_assets(market_dir)


def test_valid_advertised_pages_and_charts_pass(tmp_path: Path) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    (market_dir / "home.json").write_text("{}", encoding="utf-8")
    (market_dir / "charts").mkdir()
    (market_dir / "charts" / "X.json").write_text("{}", encoding="utf-8")
    (market_dir / "charts" / "index.json").write_text(
        json.dumps({"symbols": [{"symbol": "X", "path": "markets/us/charts/X.json"}]}),
        encoding="utf-8",
    )
    _rewrite_entry(
        tmp_path,
        "US",
        pages={
            "home": {"path": "markets/us/home.json"},
            "scan": {"path": "markets/us/scan/manifest.json"},
        },
        assets={"charts": {"path": "markets/us/charts/index.json"}},
    )

    _validate_assets(market_dir)


GROUPS_PAGE = {
    "groups": {
        "path": "markets/us/groups.json",
        "index_path": "markets/us/groups_index.json",
    }
}


def _write_groups_files(market_dir: Path, *, index: str | None, detail: str | None) -> None:
    """Legacy groups.json, the slim index and one detail file; None leaves a file out."""
    (market_dir / "groups.json").write_text(
        json.dumps({"payload": {"group_details": {"Semis": {}}}}), encoding="utf-8"
    )
    if index is not None:
        (market_dir / "groups_index.json").write_text(index, encoding="utf-8")
    details = market_dir / "groups" / "details"
    details.mkdir(parents=True, exist_ok=True)
    if detail is not None:
        (details / "semis.json").write_text(detail, encoding="utf-8")


INDEX = json.dumps(
    {"payload": {"group_detail_paths": {"Semis": "markets/us/groups/details/semis.json"}}}
)


@pytest.mark.parametrize(
    "index, detail, message",
    [
        (None, "{}", "absent.*groups_index.json"),
        ("{not json", "{}", "groups_index.json.*parse"),
        (json.dumps({"payload": {"group_detail_paths": []}}), "{}", "must map group_detail_paths"),
        (INDEX, None, "absent.*semis.json"),
        (INDEX, "{not json", "semis.json.*parse"),
    ],
)
def test_groups_index_and_its_detail_files_must_exist_and_parse(
    tmp_path: Path, index, detail, message
) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    _write_groups_files(market_dir, index=index, detail=detail)
    _rewrite_entry(tmp_path, "US", pages=GROUPS_PAGE)

    with pytest.raises(StaticArtifactDamagedError, match=message):
        _validate_assets(market_dir)


def test_valid_legacy_groups_file_index_and_details_pass(tmp_path: Path) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    _write_groups_files(market_dir, index=INDEX, detail="{}")
    _rewrite_entry(tmp_path, "US", pages=GROUPS_PAGE)

    _validate_assets(market_dir)
    # The legacy file is still checked: old MCP releases read it.
    (market_dir / "groups.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(StaticArtifactDamagedError, match="groups.json.*parse"):
        _validate_assets(market_dir)


def test_combined_manifest_lists_unavailable_markets_and_sources(tmp_path: Path) -> None:
    current = write_market_artifact(
        tmp_path / "current", market="US", formula=BALANCED_RS_FORMULA_VERSION
    )
    fallback = write_market_artifact(
        tmp_path / "fallback", market="HK", formula=BALANCED_RS_FORMULA_VERSION
    )
    output = tmp_path / "out"
    (output / "markets" / "in").mkdir(parents=True)  # stale tree from an older bundle

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=fallback,
        output_dir=output,
        required_markets=[],
        optional_markets=[m for m in STATIC_SUPPORTED_MARKETS if m != "US"],
        clean=False,
    )

    manifest = result.manifest
    assert manifest["supported_markets"] == ["US", "HK"]
    assert manifest["unavailable_markets"] == [
        m for m in STATIC_SUPPORTED_MARKETS if m not in {"US", "HK"}
    ]
    assert manifest["markets"]["US"]["publication"] == {
        "source": "current",
        "session_date": "2026-04-10",
    }
    assert manifest["markets"]["HK"]["publication"]["source"] == "fallback"
    assert not (output / "markets" / "in").exists()


class _Calendar:
    def __init__(self, last, sessions, broken=()):
        self.last, self.sessions, self.broken = last, sessions, set(broken)

    def last_completed_trading_day(self, market):
        if market in self.broken:
            raise RuntimeError("calendar coverage expired")
        return self.last

    def trading_days(self, market, start, end):
        return [d for d in self.sessions if start <= d <= end]

    def session_close(self, market, day):
        return datetime(day.year, day.month, day.day, 20, tzinfo=timezone.utc)


def test_publication_lag_marks_current_stale_and_unknown() -> None:
    sessions = [date(2026, 4, 9), date(2026, 4, 10), date(2026, 4, 13)]
    manifest = {
        "markets": {
            "US": {"publication": {"source": "current", "session_date": "2026-04-13"}},
            "HK": {"publication": {"source": "fallback", "session_date": "2026-04-09"}},
            "JP": {"publication": {"source": "fallback", "session_date": "2026-04-10"}},
            "KR": {"publication": {"source": "fallback", "session_date": None}},
        }
    }

    annotate_publication_lag(
        manifest, _Calendar(date(2026, 4, 13), sessions, broken={"JP"})
    )

    assert manifest["markets"]["US"]["publication"] == {
        "source": "current",
        "session_date": "2026-04-13",
        "session_lag": 0,
        "state": "current",
        "late_after": None,  # no later session in the calendar yet
    }
    assert manifest["markets"]["HK"]["publication"]["session_lag"] == 2
    assert manifest["markets"]["HK"]["publication"]["state"] == "stale"
    for market in ("JP", "KR"):
        assert manifest["markets"][market]["publication"]["session_lag"] is None
        assert manifest["markets"][market]["publication"]["state"] == "unknown"


def test_publication_late_after_is_the_next_session_close_plus_grace() -> None:
    # A page whose publishing stops must turn late on its own (#503): after the
    # next session closes and the grace passes, the served date is behind.
    sessions = [date(2026, 4, 9), date(2026, 4, 10), date(2026, 4, 13)]
    manifest = {
        "markets": {
            "US": {"publication": {"source": "current", "session_date": "2026-04-10"}},
            "KR": {"publication": {"source": "fallback", "session_date": None}},
        }
    }

    annotate_publication_lag(manifest, _Calendar(date(2026, 4, 10), sessions))

    # Next session after Fri Apr 10 is Mon Apr 13, closing 20:00 UTC.
    assert manifest["markets"]["US"]["publication"]["late_after"] == "2026-04-14T20:00:00Z"
    assert manifest["markets"]["KR"]["publication"]["late_after"] is None


def test_publication_late_after_searches_only_verified_calendar_coverage() -> None:
    # Near year end the 21-day search passes a market's verified coverage; the
    # deadline must still come from the sessions that are covered.
    from app.services.market_calendar_service import CalendarCoverageExpired

    class _CoveredCalendar(_Calendar):
        def trading_days(self, market, start, end):
            if end > date(2026, 12, 31):
                raise CalendarCoverageExpired(
                    market=market,
                    requested_date=end,
                    verified_through=date(2026, 12, 31),
                    source_url="",
                    operations_doc="",
                )
            return super().trading_days(market, start, end)

    sessions = [date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28)]
    manifest = {
        "markets": {
            "HK": {"publication": {"source": "current", "session_date": "2026-12-24"}},
        }
    }

    annotate_publication_lag(manifest, _CoveredCalendar(date(2026, 12, 24), sessions))

    assert manifest["markets"]["HK"]["publication"]["late_after"] == "2026-12-29T20:00:00Z"


def test_publication_lag_counts_a_session_newer_than_the_close_as_current() -> None:
    # A run during the session can serve today's partial bar; that is not
    # behind the last completed session.
    manifest = {
        "markets": {
            "US": {"publication": {"source": "current", "session_date": "2026-04-14"}}
        }
    }
    sessions = [date(2026, 4, 13), date(2026, 4, 14)]

    annotate_publication_lag(manifest, _Calendar(date(2026, 4, 13), sessions))

    assert manifest["markets"]["US"]["publication"]["session_lag"] == 0
    assert manifest["markets"]["US"]["publication"]["state"] == "current"


def test_root_level_options_descriptor_is_not_validated_as_a_market_file(
    tmp_path: Path,
) -> None:
    # The US export advertises the root-level options bundle, which ships as
    # its own artifact (static-options-US), never inside the market artifact.
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    entry = json.loads(
        (market_dir / STATIC_MARKET_METADATA_FILENAME).read_text(encoding="utf-8")
    )["entry"]
    StaticOptionsSection._advertise(entry)

    StaticArtifactCombiner._validate_advertised_assets(
        market="US", source_label="current", entry=entry, market_dir=market_dir
    )


def test_advertised_path_with_nul_byte_is_rejected_not_crashing(tmp_path: Path) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = _rewrite_entry(
        tmp_path, "US", pages={"home": {"path": "markets/us/ho\x00me.json"}}
    )

    with pytest.raises(StaticArtifactDamagedError, match="path is invalid"):
        _validate_assets(market_dir)


def test_damaged_current_artifact_falls_back_instead_of_aborting(tmp_path: Path) -> None:
    current = tmp_path / "current"
    write_market_artifact(current, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    write_market_artifact(current, market="HK", formula=BALANCED_RS_FORMULA_VERSION)
    _rewrite_entry(current, "HK", pages={"home": {"path": "markets/hk/home.json"}})
    fallback = write_market_artifact(
        tmp_path / "fallback", market="HK", formula=BALANCED_RS_FORMULA_VERSION
    )

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=fallback,
        output_dir=tmp_path / "out",
        required_markets=[],
        optional_markets=[m for m in STATIC_SUPPORTED_MARKETS if m != "US"],
        clean=True,
    )

    assert result.manifest["markets"]["HK"]["publication"]["source"] == "fallback"
    assert result.manifest["markets"]["US"]["publication"]["source"] == "current"
    assert any("HK" in w and "home.json" in w for w in result.warnings)


def test_current_artifact_missing_a_scan_chunk_falls_back(tmp_path: Path) -> None:
    current = tmp_path / "current"
    write_market_artifact(current, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    write_market_artifact(current, market="HK", formula=BALANCED_RS_FORMULA_VERSION)
    (current / "static-market-HK" / "scan" / "chunks" / "chunk-0001.json").unlink()
    fallback = write_market_artifact(
        tmp_path / "fallback", market="HK", formula=BALANCED_RS_FORMULA_VERSION
    )

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=fallback,
        output_dir=tmp_path / "out",
        required_markets=["US"],
        optional_markets=[m for m in STATIC_SUPPORTED_MARKETS if m != "US"],
        clean=True,
    )

    assert result.manifest["markets"]["HK"]["publication"]["source"] == "fallback"
    assert result.warnings[0] == (
        "Ignored static market artifact: HK current advertised file is absent: "
        "'markets/hk/scan/chunks/chunk-0001.json'"
    )


def test_fallback_with_an_unparseable_scan_chunk_is_rejected_with_its_reason(
    tmp_path: Path,
) -> None:
    fallback = write_market_artifact(
        tmp_path / "fallback", market="HK", formula=BALANCED_RS_FORMULA_VERSION
    )
    chunk = fallback / "static-market-HK" / "scan" / "chunks" / "chunk-0001.json"
    chunk.write_text("{", encoding="utf-8")

    with pytest.raises(NoPublishedStaticMarketArtifact) as exc_info:
        combiner().combine(
            artifacts_dir=tmp_path / "empty-current",
            fallback_artifacts_dir=fallback,
            output_dir=tmp_path / "out",
            required_markets=["HK"],
            clean=True,
        )

    assert str(exc_info.value) == (
        "No published compatible static artifact is available for required "
        "Markets: HK. Rejected: HK fallback advertised file "
        "'markets/hk/scan/chunks/chunk-0001.json' does not parse: Expecting "
        "property name enclosed in double quotes: line 1 column 2 (char 1)."
    )


_SCAN_CHUNKS_NOT_OBJECTS = (
    "HK fallback scan manifest 'markets/hk/scan/manifest.json' must list chunks "
    "as objects"
)


@pytest.mark.parametrize(
    "relative_path, payload, entry_changes, reason",
    [
        pytest.param(
            "scan/manifest.json",
            {"rs_formula_version": BALANCED_RS_FORMULA_VERSION, "chunks": 7},
            {},
            _SCAN_CHUNKS_NOT_OBJECTS,
            id="chunks-as-number",
        ),
        pytest.param(
            "scan/manifest.json",
            {
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "chunks": ["markets/hk/scan/chunks/chunk-0001.json"],
            },
            {},
            _SCAN_CHUNKS_NOT_OBJECTS,
            id="chunks-as-strings",
        ),
        pytest.param(
            "scan/manifest.json", [], {}, _SCAN_CHUNKS_NOT_OBJECTS, id="manifest-is-list"
        ),
        pytest.param(
            "scan/manifest.json",
            [],
            {"pages": {}},
            "HK fallback Scan manifest is not a JSON object",
            id="unadvertised-manifest-is-list",
        ),
        pytest.param(
            "scan/manifest.json",
            {"rs_formula_version": BALANCED_RS_FORMULA_VERSION, "chunks": ["x"]},
            {"pages": {}},
            "HK fallback Scan manifest must list chunks as objects",
            id="unadvertised-chunks-as-strings",
        ),
        pytest.param(
            "scan/chunks/chunk-0001.json",
            [],
            {},
            "HK fallback Scan chunk chunk-0001.json is not a JSON object",
            id="chunk-is-list",
        ),
        pytest.param(
            "groups.json", [], {}, "HK fallback groups.json is not a JSON object",
            id="groups-is-list",
        ),
        pytest.param(
            "groups_rrg.json",
            [],
            {},
            "HK fallback groups_rrg.json is not a JSON object",
            id="rrg-is-list",
        ),
        pytest.param(
            "breadth.json", [], {}, "HK fallback breadth.json is not a JSON object",
            id="breadth-is-list",
        ),
    ],
)
def test_fallback_with_a_malformed_payload_is_rejected_not_crashing(
    tmp_path: Path, relative_path, payload, entry_changes, reason
) -> None:
    fallback = write_market_artifact(
        tmp_path / "fallback",
        market="HK",
        formula=BALANCED_RS_FORMULA_VERSION,
        breadth_revision=3,
    )
    if entry_changes:
        _rewrite_entry(fallback, "HK", **entry_changes)
    (fallback / "static-market-HK" / relative_path).write_text(
        json.dumps(payload), encoding="utf-8"
    )

    with pytest.raises(NoPublishedStaticMarketArtifact) as exc_info:
        combiner().combine(
            artifacts_dir=tmp_path / "empty-current",
            fallback_artifacts_dir=fallback,
            output_dir=tmp_path / "out",
            required_markets=["HK"],
            clean=True,
        )

    assert str(exc_info.value) == (
        "No published compatible static artifact is available for required "
        f"Markets: HK. Rejected: {reason}."
    )


def test_damaged_required_current_without_fallback_names_the_defect(
    tmp_path: Path,
) -> None:
    current = write_market_artifact(
        tmp_path / "current", market="US", formula=BALANCED_RS_FORMULA_VERSION
    )
    _rewrite_entry(current, "US", pages={"home": {"path": "markets/us/home.json"}})

    with pytest.raises(NoPublishedStaticMarketArtifact, match="home.json"):
        combiner().combine(
            artifacts_dir=current,
            fallback_artifacts_dir=None,
            output_dir=tmp_path / "out",
            required_markets=["US"],
            clean=True,
        )


def test_market_root_relative_paths_are_still_validated(tmp_path: Path) -> None:
    # Older artifacts advertise paths relative to the market root.
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = _rewrite_entry(tmp_path, "US", pages={"home": {"path": "home.json"}})

    with pytest.raises(StaticArtifactDamagedError, match="absent.*home.json"):
        _validate_assets(market_dir)


def test_market_root_relative_chart_payloads_are_still_validated(tmp_path: Path) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    (market_dir / "charts").mkdir()
    (market_dir / "charts" / "index.json").write_text(
        json.dumps({"symbols": [{"symbol": "X", "path": "charts/X.json"}]}),
        encoding="utf-8",
    )
    _rewrite_entry(tmp_path, "US", assets={"charts": {"path": "charts/index.json"}})

    with pytest.raises(StaticArtifactDamagedError, match="X.json"):
        _validate_assets(market_dir)


def test_another_markets_path_is_rejected(tmp_path: Path) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = _rewrite_entry(
        tmp_path, "US", pages={"home": {"path": "markets/hk/home.json"}}
    )

    with pytest.raises(StaticArtifactDamagedError, match="another market"):
        _validate_assets(market_dir)


@pytest.mark.parametrize(
    "changes",
    [
        {"pages": {"scan": {}}},
        {"pages": {"scan": "markets/us/scan/manifest.json"}},
        {"pages": {"scan": {"path": "  "}}},
        {"assets": {"groups_rrg": 3}},
        {"assets": {"groups_rrg": {"path": ""}}},
        {"assets": {"charts": {}}},
        {"assets": {"groups_matrix": {"limit": 1}}},
    ],
)
def test_malformed_descriptors_are_rejected(tmp_path: Path, changes) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = _rewrite_entry(tmp_path, "US", **changes)

    with pytest.raises(StaticArtifactDamagedError, match="descriptor|empty path"):
        _validate_assets(market_dir)


@pytest.mark.parametrize("changes", [{"pages": []}, {"assets": None}, {"pages": "x"}])
def test_non_object_page_and_asset_sections_are_rejected(tmp_path: Path, changes) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = _rewrite_entry(tmp_path, "US", **changes)

    with pytest.raises(StaticArtifactDamagedError, match="must be an object"):
        _validate_assets(market_dir)


@pytest.mark.parametrize(
    "damage",
    [
        lambda path: path.write_text("{truncated", encoding="utf-8"),
        lambda path: path.write_text(
            json.dumps(
                {
                    "schema_version": STATIC_SITE_SCHEMA_VERSION,
                    "market": "HK",
                    "entry": [],
                }
            ),
            encoding="utf-8",
        ),
    ],
    ids=["truncated-manifest", "non-object-entry"],
)
def test_unreadable_current_manifest_falls_back(tmp_path: Path, damage) -> None:
    current = tmp_path / "current"
    write_market_artifact(current, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    write_market_artifact(current, market="HK", formula=BALANCED_RS_FORMULA_VERSION)
    damage(current / "static-market-HK" / STATIC_MARKET_METADATA_FILENAME)
    fallback = write_market_artifact(
        tmp_path / "fallback", market="HK", formula=BALANCED_RS_FORMULA_VERSION
    )

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=fallback,
        output_dir=tmp_path / "out",
        required_markets=[],
        optional_markets=[m for m in STATIC_SUPPORTED_MARKETS if m != "US"],
        clean=True,
    )

    assert result.manifest["markets"]["HK"]["publication"]["source"] == "fallback"
    assert any("Ignored static market artifact" in w and "HK" in w for w in result.warnings)


def _with_pathless_contributor_asset(root: Path) -> Path:
    # breadth_contributors advertises index_path and has its own validator.
    write_market_artifact(root, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    return _rewrite_entry(
        root,
        "US",
        assets={"breadth_contributors": {"index_path": "markets/us/x/index.json"}},
    )


def test_rejection_reason_leaves_the_artifact_metadata_unchanged(
    tmp_path: Path,
) -> None:
    market_dir = _with_pathless_contributor_asset(tmp_path)
    metadata = json.loads(
        (market_dir / STATIC_MARKET_METADATA_FILENAME).read_text(encoding="utf-8")
    )
    before = json.loads(json.dumps(metadata))

    reason = StaticArtifactCombiner.rejection_reason(
        market="US", source_label="fallback", metadata=metadata, market_dir=market_dir
    )

    assert reason is None
    assert metadata == before


def test_broken_breadth_contributor_asset_is_dropped_with_a_warning(
    tmp_path: Path,
) -> None:
    _with_pathless_contributor_asset(tmp_path / "current")

    result = combiner().combine(
        artifacts_dir=tmp_path / "current",
        fallback_artifacts_dir=None,
        output_dir=tmp_path / "out",
        required_markets=["US"],
        clean=True,
    )

    assert result.manifest["markets"]["US"]["assets"] == {}
    assert [w for w in result.warnings if "breadth contributor" in w] == [
        "US breadth contributor asset ignored: advertised index file is absent"
    ]


@pytest.mark.parametrize("chunk_text", [None, "{truncated"])
def test_scan_chunks_are_validated_without_a_formula_override(
    tmp_path: Path, chunk_text
) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    chunk = tmp_path / "static-market-US" / "scan" / "chunks" / "chunk-0001.json"
    if chunk_text is None:
        chunk.unlink()
    else:
        chunk.write_text(chunk_text, encoding="utf-8")

    with pytest.raises(StaticArtifactDamagedError, match="chunk-0001.json"):
        _validate_assets(tmp_path / "static-market-US")


def test_malformed_chart_payload_is_rejected(tmp_path: Path) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    (market_dir / "charts").mkdir()
    (market_dir / "charts" / "X.json").write_text("{truncated", encoding="utf-8")
    (market_dir / "charts" / "index.json").write_text(
        json.dumps({"symbols": [{"symbol": "X", "path": "markets/us/charts/X.json"}]}),
        encoding="utf-8",
    )
    _rewrite_entry(
        tmp_path, "US", assets={"charts": {"path": "markets/us/charts/index.json"}}
    )

    with pytest.raises(StaticArtifactDamagedError, match="X.json.*does not parse"):
        _validate_assets(market_dir)


@pytest.mark.parametrize("index", [{"symbols": 1}, [], {"symbols": [None]}])
def test_malformed_chart_index_is_rejected_not_crashing(tmp_path: Path, index) -> None:
    write_market_artifact(tmp_path, market="US", formula=BALANCED_RS_FORMULA_VERSION)
    market_dir = tmp_path / "static-market-US"
    (market_dir / "charts").mkdir()
    (market_dir / "charts" / "index.json").write_text(json.dumps(index), encoding="utf-8")
    _rewrite_entry(
        tmp_path, "US", assets={"charts": {"path": "markets/us/charts/index.json"}}
    )

    with pytest.raises(StaticArtifactDamagedError, match="chart index"):
        _validate_assets(market_dir)


def test_publisher_selection_does_not_warn_per_market_reuse(tmp_path: Path) -> None:
    # The publisher passes every stored artifact as a fallback with an empty
    # current directory; "reused because the current run produced no artifact"
    # would then fire for every market on every publish.
    (tmp_path / "empty").mkdir()
    selection = write_market_artifact(
        tmp_path / "selection", market="US", formula=BALANCED_RS_FORMULA_VERSION
    )
    write_market_artifact(selection, market="HK", formula=BALANCED_RS_FORMULA_VERSION)

    result = combiner().combine(
        artifacts_dir=tmp_path / "empty",
        fallback_artifacts_dir=selection,
        output_dir=tmp_path / "out",
        required_markets=["US"],
        optional_markets=[m for m in STATIC_SUPPORTED_MARKETS if m != "US"],
        clean=True,
    )

    assert result.manifest["supported_markets"] == ["US", "HK"]
    assert not any("reused from a previous" in w for w in result.warnings)


def test_current_run_gap_still_warns_about_reuse(tmp_path: Path) -> None:
    current = write_market_artifact(
        tmp_path / "current", market="US", formula=BALANCED_RS_FORMULA_VERSION
    )
    fallback = write_market_artifact(
        tmp_path / "fallback", market="HK", formula=BALANCED_RS_FORMULA_VERSION
    )

    result = combiner().combine(
        artifacts_dir=current,
        fallback_artifacts_dir=fallback,
        output_dir=tmp_path / "out",
        required_markets=[],
        optional_markets=[m for m in STATIC_SUPPORTED_MARKETS if m != "US"],
        clean=True,
    )

    assert any("HK reused from a previous" in w for w in result.warnings)
