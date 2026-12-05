"""Environment switches for opt-in background features.

Free of Celery imports: Beat reads them while app.celery_app is still loading.
"""

import os


def _enabled(name: str) -> bool:
    return os.environ.get(name, "false").lower() in {"1", "true", "yes"}


def theme_development_tracking_enabled() -> bool:
    return _enabled("THEME_DEVELOPMENT_TRACKING_ENABLED")


def live_attachment_preparation_enabled() -> bool:
    return _enabled("LIVE_ATTACHMENT_PREPARATION_ENABLED")


def exposure_research_enabled() -> bool:
    """Read only EXPOSURE_RESEARCH_MODE so invalid optional research knobs
    never prevent Celery workers from importing app.celery_app."""
    mode = os.environ.get("EXPOSURE_RESEARCH_MODE", "disabled").strip().lower()
    return bool(mode) and mode != "disabled"
