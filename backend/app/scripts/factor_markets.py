"""The markets the static site fits factor attribution for, and what each is regressed on.

Each market here gets a picks list in its market history Release, factor steps in its build
job and an asset its card reads. Stdlib only: market_history imports it in a job that
installs nothing.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from typing import ClassVar


@dataclass(frozen=True)
class KenFrench:
    """Ken French's daily Fama-French and momentum factors, every model."""

    kind: ClassVar[str] = "ken_french"
    # app.analysis.factor_attribution.FACTOR_MODELS, whose imports are not stdlib; a test keeps them equal.
    models: ClassVar[tuple[str, ...]] = ("capm", "ff3", "carhart4", "ff5_mom")


@dataclass(frozen=True)
class LocalCapm:
    """The local market's daily return with dividends: ``benchmark``'s adjusted close."""

    benchmark: str
    kind: ClassVar[str] = "local_market"
    models: ClassVar[tuple[str, ...]] = ("capm",)


FactorSource = KenFrench | LocalCapm

FACTOR_MARKETS: dict[str, FactorSource] = {
    "US": KenFrench(),
    "JP": LocalCapm(benchmark="1306.T"),
    "HK": LocalCapm(benchmark="2800.HK"),
}


def describe(source: FactorSource) -> dict[str, str]:
    """The asset's ``factors`` field, which the card's copy reads."""
    return {"kind": source.kind, **asdict(source)}


if __name__ == "__main__":
    # The market build job asks whether its market is fitted.
    print("true" if sys.argv[1] in FACTOR_MARKETS else "false")
