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


def test_cli_help_runs() -> None:
    """`jd-coach --help` exits cleanly via Typer's CliRunner."""
    from typer.testing import CliRunner

    from jd_coach.cli.main import app

    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "jd-coach" in result.stdout


def test_cli_version_command() -> None:
    """`jd-coach version` prints the package version."""
    from typer.testing import CliRunner

    from jd_coach import __version__
    from jd_coach.cli.main import app

    runner = CliRunner()
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout
