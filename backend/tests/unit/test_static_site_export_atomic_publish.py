"""StaticSiteExportService.export() must never wipe or corrupt a published site."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.orm import sessionmaker

from app.services.static_cot_section import StaticCotSection
from app.services.static_options_section import StaticOptionsSection
from app.services.static_site_errors import NoPublishedStaticMarketArtifact
from app.services.static_site_export_service import StaticSiteExportService
from app.services.static_social_isolation import StaticSocialIsolationError


def _service(monkeypatch, *, has_run: bool = True, bundle=None) -> StaticSiteExportService:
    service = StaticSiteExportService(
        sessionmaker(),
        group_section_builder=object(),
        price_cache=object(),
        fundamentals_cache=object(),
        benchmark_cache=object(),
        options_section=StaticOptionsSection(enabled=False),
        cot_section=StaticCotSection(enabled=False),
    )

    def export_bundle(*, output_dir, market, **_):
        if bundle is not None:
            bundle(output_dir)
        else:
            service._write_json(output_dir / "markets" / market.lower() / "scan.json", {"rows": []})
        return {"as_of_date": "2026-12-04"}

    monkeypatch.setattr(
        service,
        "_resolve_static_feature_run",
        lambda db, *, market, feature_run_id=None: object() if has_run else None,
    )
    monkeypatch.setattr(service, "_get_latest_published_run", lambda db: None)
    monkeypatch.setattr(service, "_export_market_bundle", export_bundle)
    monkeypatch.setattr(service, "_write_market_metadata", lambda **_: None)
    monkeypatch.setattr(
        service,
        "_build_manifest",
        lambda **_: {"as_of_date": "2026-12-04", "markets": {}},
    )
    return service


def _published_site(tmp_path: Path) -> Path:
    site = tmp_path / "site"
    (site / "markets" / "hk").mkdir(parents=True)
    (site / "manifest.json").write_text('{"previous": true}', encoding="utf-8")
    (site / "markets" / "hk" / "scan.json").write_text('{"old": true}', encoding="utf-8")
    return site


def _snapshot(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _assert_no_temp_dirs(parent: Path) -> None:
    assert sorted(path.name for path in parent.iterdir()) == ["site"]


def test_no_published_run_leaves_existing_site_untouched(monkeypatch, tmp_path):
    site = _published_site(tmp_path)
    before = _snapshot(site)

    with pytest.raises(NoPublishedStaticMarketArtifact):
        _service(monkeypatch, has_run=False).export(site, clean=True, markets=("HK",))

    assert _snapshot(site) == before
    _assert_no_temp_dirs(tmp_path)


def test_market_bundle_failure_leaves_existing_site_untouched(monkeypatch, tmp_path):
    site = _published_site(tmp_path)
    before = _snapshot(site)

    def fail_midway(output_dir: Path) -> None:
        (output_dir / "markets" / "hk").mkdir(parents=True)
        (output_dir / "markets" / "hk" / "scan.json").write_text("{}", encoding="utf-8")
        raise RuntimeError("bundle export failed")

    with pytest.raises(RuntimeError, match="bundle export failed"):
        _service(monkeypatch, bundle=fail_midway).export(site, clean=True, markets=("HK",))

    assert _snapshot(site) == before
    _assert_no_temp_dirs(tmp_path)


def test_isolation_failure_leaves_existing_site_untouched(monkeypatch, tmp_path):
    site = _published_site(tmp_path)
    before = _snapshot(site)

    def leak_live_only_key(output_dir: Path) -> None:
        (output_dir / "markets" / "hk").mkdir(parents=True)
        (output_dir / "markets" / "hk" / "scan.json").write_text(
            json.dumps({"social_signal": True}), encoding="utf-8"
        )

    with pytest.raises(StaticSocialIsolationError):
        _service(monkeypatch, bundle=leak_live_only_key).export(
            site, clean=True, markets=("HK",)
        )

    assert _snapshot(site) == before
    _assert_no_temp_dirs(tmp_path)


def test_clean_export_replaces_stale_files(monkeypatch, tmp_path):
    site = _published_site(tmp_path)
    (site / "stale.json").write_text("{}", encoding="utf-8")

    result = _service(monkeypatch).export(site, clean=True, markets=("HK",))

    assert result.output_dir == site
    assert set(_snapshot(site)) == {"manifest.json", "markets/hk/scan.json"}
    assert json.loads((site / "markets" / "hk" / "scan.json").read_text()) == {"rows": []}
    _assert_no_temp_dirs(tmp_path)


def test_unclean_export_keeps_unrelated_files(monkeypatch, tmp_path):
    site = _published_site(tmp_path)
    (site / "unrelated.txt").write_text("keep", encoding="utf-8")

    _service(monkeypatch).export(site, clean=False, markets=("HK",))

    assert (site / "unrelated.txt").read_text(encoding="utf-8") == "keep"
    assert json.loads((site / "markets" / "hk" / "scan.json").read_text()) == {"rows": []}
    _assert_no_temp_dirs(tmp_path)
