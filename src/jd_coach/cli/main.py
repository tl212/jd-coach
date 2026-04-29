"""Top-level Typer application for jd-coach."""

from __future__ import annotations

import typer
from rich.console import Console

from jd_coach import __version__

app = typer.Typer(
    name="jd-coach",
    help="CLI-first job description analyzer powered by LangGraph + Pydantic.",
    add_completion=False,
    no_args_is_help=True,
)

console = Console()


@app.command()
def version() -> None:
    """Print the installed jd-coach version."""
    console.print(f"jd-coach {__version__}")


@app.command()
def analyze(
    source: str = typer.Argument(
        ...,
        help="Path to a JD file, URL, or '-' to read from stdin.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit results as JSON instead of the rich CLI report.",
    ),
) -> None:
    """Analyze a job description against your profile (not yet implemented)."""
    console.print(
        f"[yellow]not yet implemented[/yellow] — would analyze: {source} (json={json_output})"
    )
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
