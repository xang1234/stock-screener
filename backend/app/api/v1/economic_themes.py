"""Generation-scoped Economic Theme product reads."""

from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.domain.markets.registry import market_registry
from app.services.economic_theme_read_service import (
    EconomicThemeReader,
    EconomicThemeReadError,
    GenerationNotFound,
    ReaderSnapshotCoherenceError,
    ReaderSnapshotUnavailable,
    ServingGenerationUnavailable,
)
from app.services.theme_baskets import DEFAULT_DAYS as DEFAULT_MARKET_DAYS
from app.services.theme_baskets import MAX_DAYS as MAX_MARKET_DAYS
from app.services.theme_baskets import (
    ThemeBasketNotFound,
    ThemeBasketUnavailable,
    read_market_history,
)
from app.services.theme_briefing import DEFAULT_DAYS as DEFAULT_BRIEFING_DAYS
from app.services.theme_briefing import MAX_DAYS as MAX_BRIEFING_DAYS
from app.services.theme_briefing import ThemeBriefingUnavailable, read_briefing
from app.services.theme_history import (
    DEFAULT_DAYS,
    MAX_DAYS,
    MAX_GENERATIONS,
    ThemeHistoryInvalidCursor,
    ThemeHistoryNotFound,
    read_history,
)
from app.services.theme_market import (
    ScanIncompatible,
    ScanNotFound,
    read_theme_companies,
)
from app.services.theme_market_confirmation import read_theme_market_confirmation
from app.services.theme_research import read_theme_exposures, read_theme_research
from app.services.theme_rotation import ThemeRotationNotFound, read_rotation
from app.utils.datetime_utils import as_aware_utc

router = APIRouter()


def _market(value: str) -> str:
    market = value.strip().upper()
    if market not in market_registry.supported_market_codes():
        raise HTTPException(status_code=422, detail={"code": "unsupported_market"})
    return market


def _read_error(exc: EconomicThemeReadError) -> HTTPException:
    if isinstance(exc, GenerationNotFound):
        return HTTPException(status_code=404, detail={"code": str(exc)})
    if isinstance(exc, ServingGenerationUnavailable):
        return HTTPException(status_code=503, detail={"code": str(exc)})
    if isinstance(exc, (ReaderSnapshotUnavailable, ReaderSnapshotCoherenceError)):
        return HTTPException(status_code=409, detail={"code": str(exc)})
    return HTTPException(status_code=422, detail={"code": str(exc)})


def _cutoff(as_of: datetime | None) -> datetime:
    """A point-in-time read's UTC cutoff: now by default, never in the future."""

    now = datetime.now(timezone.utc)
    try:
        as_of = as_aware_utc(as_of) if as_of is not None else now
    except OverflowError:  # an offset pushed it past year 1 or 9999
        if as_of.year == 1:
            raise HTTPException(
                status_code=404, detail={"code": "economic_theme_history_not_found"}
            ) from None
        raise HTTPException(status_code=422, detail={"code": "as_of_in_future"}) from None
    if as_of > now:
        raise HTTPException(status_code=422, detail={"code": "as_of_in_future"})
    return as_of


@router.get("")
def list_economic_themes(
    db: Annotated[Session, Depends(get_db)],
    generation_id: Annotated[UUID | None, Query()] = None,
    interpretation_set_id: Annotated[UUID | None, Query()] = None,
    research: Annotated[bool, Query()] = False,
    market: Annotated[str | None, Query()] = None,
):
    if interpretation_set_id is not None:
        raise HTTPException(
            status_code=422,
            detail={"code": "generation_id_required_for_product_read"},
        )
    market = _market(market) if market is not None else settings.enabled_markets_list[0]
    try:
        if research:
            return read_theme_research(db, generation_id).list_view(market)
        return EconomicThemeReader(db).read_catalog(generation_id)
    except EconomicThemeReadError as exc:
        raise _read_error(exc) from exc


Symbol = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)
]


class ExposureLookup(BaseModel):
    symbols: list[Symbol] = Field(min_length=1, max_length=200)
    generation_id: UUID | None = None


@router.post("/exposures")
def lookup_economic_theme_exposures(
    body: ExposureLookup,
    db: Annotated[Session, Depends(get_db)],
):
    try:
        return read_theme_exposures(db, body.symbols, body.generation_id)
    except EconomicThemeReadError as exc:
        raise _read_error(exc) from exc


# Registered before "/{economic_theme_id}", which would otherwise claim "briefing" or "rotation".
@router.get("/briefing")
def get_economic_theme_briefing(
    db: Annotated[Session, Depends(get_db)],
    market: Annotated[str, Query()],
    days: Annotated[int, Query(ge=1, le=MAX_BRIEFING_DAYS)] = DEFAULT_BRIEFING_DAYS,
    as_of: Annotated[datetime | None, Query()] = None,
):
    market = _market(market)
    try:
        view = read_briefing(db, market=market, as_of=_cutoff(as_of), days=days)
    except ThemeBriefingUnavailable as exc:
        raise HTTPException(status_code=503, detail={"code": str(exc)}) from exc
    except EconomicThemeReadError as exc:
        raise _read_error(exc) from exc
    # Already JSON values; re-encoding a large batch would double its cost.
    return JSONResponse(view)


@router.get("/rotation")
def get_economic_theme_rotation(
    db: Annotated[Session, Depends(get_db)],
    market: Annotated[str, Query()],
    generation_id: Annotated[UUID | None, Query()] = None,
    as_of: Annotated[datetime | None, Query()] = None,
):
    market = _market(market)
    try:
        return read_rotation(
            db, market=market, as_of=_cutoff(as_of), generation_id=generation_id
        )
    except ThemeRotationNotFound as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc


@router.get("/{economic_theme_id}")
def get_economic_theme(
    economic_theme_id: UUID,
    db: Annotated[Session, Depends(get_db)],
    generation_id: Annotated[UUID | None, Query()] = None,
    research: Annotated[bool, Query()] = False,
):
    if research:
        try:
            view = read_theme_research(db, generation_id).detail_view(
                str(economic_theme_id)
            )
        except EconomicThemeReadError as exc:
            raise _read_error(exc) from exc
        if view is None:
            raise HTTPException(
                status_code=404, detail={"code": "economic_theme_not_found"}
            )
        return view
    try:
        payload = EconomicThemeReader(db).read_catalog(generation_id)
        # A merged theme's detail is its target's.
        wanted = EconomicThemeReader.canonical_theme_id(
            payload, str(economic_theme_id)
        )
    except EconomicThemeReadError as exc:
        raise _read_error(exc) from exc
    selected = next(
        (row for row in payload["themes"] if row["economic_theme_id"] == wanted),
        None,
    )
    if selected is None:
        raise HTTPException(
            status_code=404, detail={"code": "economic_theme_not_found"}
        )
    return {
        "generation_id": payload["generation_id"],
        "generation": payload["generation"],
        "taxonomy_version_id": payload["taxonomy_version_id"],
        "generation_input_manifest_hash": payload[
            "generation_input_manifest_hash"
        ],
        "theme": selected,
    }


@router.get("/{economic_theme_id}/history")
def get_economic_theme_history(
    economic_theme_id: UUID,
    db: Annotated[Session, Depends(get_db)],
    as_of: Annotated[datetime | None, Query()] = None,
    days: Annotated[int, Query(ge=1, le=MAX_DAYS)] = DEFAULT_DAYS,
    limit: Annotated[int, Query(ge=1, le=MAX_GENERATIONS)] = MAX_GENERATIONS,
    cursor: Annotated[str | None, Query()] = None,
):
    try:
        return read_history(
            db, economic_theme_id, as_of=_cutoff(as_of), days=days, limit=limit, cursor=cursor
        )
    except ThemeHistoryNotFound as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc
    except ThemeHistoryInvalidCursor as exc:
        raise HTTPException(status_code=422, detail={"code": str(exc)}) from exc


@router.get("/{economic_theme_id}/companies")
def get_economic_theme_companies(
    economic_theme_id: UUID,
    db: Annotated[Session, Depends(get_db)],
    market: Annotated[str, Query()],
    generation_id: Annotated[UUID | None, Query()] = None,
    scan_id: Annotated[str | None, Query()] = None,
):
    market = _market(market)
    try:
        view = read_theme_companies(
            db,
            str(economic_theme_id),
            market=market,
            generation_id=generation_id,
            scan_id=scan_id,
        )
    except EconomicThemeReadError as exc:
        raise _read_error(exc) from exc
    except ScanNotFound as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc
    except ScanIncompatible as exc:
        raise HTTPException(status_code=422, detail={"code": str(exc)}) from exc
    if view is None:
        raise HTTPException(
            status_code=404, detail={"code": "economic_theme_not_found"}
        )
    return view


@router.get("/{economic_theme_id}/market-confirmation")
def get_economic_theme_market_confirmation(
    economic_theme_id: UUID,
    db: Annotated[Session, Depends(get_db)],
    market: Annotated[str, Query()],
    generation_id: Annotated[UUID | None, Query()] = None,
    scan_id: Annotated[str | None, Query()] = None,
):
    market = _market(market)
    try:
        view = read_theme_market_confirmation(
            db,
            str(economic_theme_id),
            market=market,
            generation_id=generation_id,
            scan_id=scan_id,
        )
    except EconomicThemeReadError as exc:
        raise _read_error(exc) from exc
    except ScanNotFound as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc
    except ScanIncompatible as exc:
        raise HTTPException(status_code=422, detail={"code": str(exc)}) from exc
    if view is None:
        raise HTTPException(
            status_code=404, detail={"code": "economic_theme_not_found"}
        )
    return view


@router.get("/{economic_theme_id}/market-history")
def get_economic_theme_market_history(
    economic_theme_id: UUID,
    db: Annotated[Session, Depends(get_db)],
    market: Annotated[str, Query()],
    days: Annotated[int, Query(ge=1, le=MAX_MARKET_DAYS)] = DEFAULT_MARKET_DAYS,
    as_of: Annotated[datetime | None, Query()] = None,
    generation_id: Annotated[UUID | None, Query()] = None,
):
    market = _market(market)
    try:
        return read_market_history(
            db,
            economic_theme_id,
            market=market,
            as_of=_cutoff(as_of),
            days=days,
            generation_id=generation_id,
        )
    except ThemeBasketNotFound as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc
    except ThemeBasketUnavailable as exc:
        raise HTTPException(status_code=503, detail={"code": str(exc)}) from exc
