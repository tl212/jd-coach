"""Profile loader for jd-coach.

reads ~/.config/jd-coach/profile.yml and validates it into a UserProfile.
if the file is absent or malformed, a default empty profile is returned so
the pipeline can still run without one configured.
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
from pydantic import ValidationError

from jd_coach.core.models import UserProfile

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_PATH = Path.home() / ".config" / "jd-coach" / "profile.yml"


def load_profile(path: Path | None = None) -> UserProfile:
    """Return a UserProfile loaded from *path* (or the default location).

    falls back to an empty UserProfile if the file does not exist,
    cannot be parsed as YAML, or fails schema validation.
    """
    profile_path = path or DEFAULT_PROFILE_PATH

    if not profile_path.exists():
        logger.debug("profile not found at %s — using defaults", profile_path)
        return UserProfile()

    try:
        raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        logger.warning("could not parse profile YAML (%s): %s", profile_path, exc)
        return UserProfile()

    if not isinstance(raw, dict):
        logger.warning("profile at %s is not a mapping — using defaults", profile_path)
        return UserProfile()

    try:
        return UserProfile.model_validate(raw)
    except ValidationError as exc:
        logger.warning("profile validation failed (%s): %s", profile_path, exc)
        return UserProfile()
