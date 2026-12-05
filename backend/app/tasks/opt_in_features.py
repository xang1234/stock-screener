"""Environment switches for opt-in background features.

Free of Celery imports: Beat reads them while app.celery_app is still loading.
"""

import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class _ExposureResearchModeSetting(BaseSettings):
    """Read only EXPOSURE_RESEARCH_MODE with the same dotenv precedence as
    ExposureSettings, without validating unrelated optional EXPOSURE_* fields."""

    model_config = SettingsConfigDict(
        env_prefix="EXPOSURE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    research_mode: str = "disabled"


def _enabled(name: str) -> bool:
    return os.environ.get(name, "false").lower() in {"1", "true", "yes"}


def theme_development_tracking_enabled() -> bool:
    return _enabled("THEME_DEVELOPMENT_TRACKING_ENABLED")


def live_attachment_preparation_enabled() -> bool:
    return _enabled("LIVE_ATTACHMENT_PREPARATION_ENABLED")


def exposure_research_enabled() -> bool:
    mode = _ExposureResearchModeSetting().research_mode.strip().lower()
    return bool(mode) and mode != "disabled"
