"""Validation loop API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ...database import get_db
from ...schemas.validation import (
    FactorAttributionResponse,
    ValidationOverviewResponse,
    ValidationSourceKind,
)
from ...services.benchmark_registry_service import benchmark_registry
from ...services.factor_attribution_service import (
    ATTRIBUTION_HORIZONS,
    factor_attribution,
)
from ...services.validation_service import ValidationService
from ...wiring.bootstrap import get_market_calendar_service, get_price_cache

router = APIRouter()


def _get_validation_service() -> ValidationService:
    return ValidationService()


@router.get("/overview", response_model=ValidationOverviewResponse)
def get_validation_overview(
    source_kind: ValidationSourceKind = Query(ValidationSourceKind.SCAN_PICK),
    lookback_days: int = Query(90, ge=30, le=365),
    market: str = Query("US"),
    db: Session = Depends(get_db),
    service: ValidationService = Depends(_get_validation_service),
):
    """Return deterministic validation metrics for one supported signal source."""

    normalized_market = market.strip().upper()
    supported = benchmark_registry.supported_markets()
    if normalized_market not in supported:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported market '{market}'. Expected one of: {', '.join(supported)}.",
        )
    return service.get_overview(
        db,
        source_kind=source_kind,
        lookback_days=lookback_days,
        market=normalized_market,
    )


@router.get("/factor-attribution", response_model=FactorAttributionResponse)
def get_factor_attribution(
    source_kind: ValidationSourceKind = Query(ValidationSourceKind.SCAN_PICK),
    market: str = Query("US"),
    horizon: int = Query(20),
    db: Session = Depends(get_db),
    calendar=Depends(get_market_calendar_service),
    price_cache=Depends(get_price_cache),
):
    """Fama-French attribution of every stored pick of one source at one horizon.

    Mid-session it reads cached prices through the last completed session only, so it never
    sees a partial bar or triggers a price fetch; factors come from the database.
    """
    if horizon not in ATTRIBUTION_HORIZONS:
        expected = ", ".join(map(str, ATTRIBUTION_HORIZONS))
        raise HTTPException(
            status_code=422, detail=f"Unsupported horizon {horizon}. Expected one of: {expected}."
        )
    return factor_attribution(
        db,
        calendar,
        price_cache,
        source_kind=source_kind,
        market=market.strip().upper(),
        horizon=horizon,
    )
