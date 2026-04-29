"""Smoke tests verifying the package is structured correctly."""

from __future__ import annotations


def test_package_imports() -> None:
    """The top-level package imports without error."""
    import jd_coach

    assert hasattr(jd_coach, "__version__")


def test_version_string_is_set() -> None:
    """Version is a non-empty string."""
    from jd_coach import __version__

    assert isinstance(__version__, str)
    assert len(__version__) > 0
