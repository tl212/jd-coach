"""Top-level Typer application for jd-coach."""

from __future__ import annotations

import json
import sys

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from jd_coach import __version__
from jd_coach.core.models import GraphState
from jd_coach.core.pipeline import build_graph
from jd_coach.core.profile import load_profile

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
        help="Path to a JD file or '-' to read from stdin.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit results as JSON instead of the rich CLI report.",
    ),
    profile_path: str = typer.Option(
        "",
        "--profile",
        help="Path to a profile YAML file (defaults to ~/.config/jd-coach/profile.yml).",
    ),
    provider: str = typer.Option(
        "none",
        "--provider",
        help="LLM provider: openai, anthropic, auto, or none (heuristics only).",
    ),
) -> None:
    """Analyze a job description against your profile."""
    # read raw JD text
    if source == "-":
        raw_jd = sys.stdin.read()
    else:
        path = typer.get_app_dir(source)  # resolves to the literal string for file paths
        try:
            raw_jd = open(source, encoding="utf-8").read()  # noqa: WPS515
        except OSError as exc:
            console.print(f"[red]error:[/red] could not read '{source}': {exc}")
            raise typer.Exit(code=1) from exc

    # load user profile
    from pathlib import Path
    profile = load_profile(Path(profile_path) if profile_path else None)

    # resolve LLM client (None means heuristic-only mode)
    llm_client = None
    if provider != "none":
        try:
            from jd_coach.core.llm import create_llm_client
            llm_client = create_llm_client(provider if provider != "auto" else None)
        except (RuntimeError, ValueError) as exc:
            console.print(f"[red]error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    # run the pipeline
    graph = build_graph()
    initial_state = GraphState(raw_jd=raw_jd, profile=profile, llm=llm_client)
    result: GraphState = GraphState.model_validate(graph.invoke(initial_state))

    scoring = result.scoring
    fields = result.jd_fields

    if json_output:
        output = {
            "role_type": fields.role_type.value,
            "title": fields.title,
            "company": fields.company,
            "match_score": scoring.match_score,
            "skill_gaps": [{"skill": g.skill, "matched": g.matched} for g in scoring.skill_gaps],
            "talking_points": scoring.talking_points,
            "flags": scoring.flags,
        }
        print(json.dumps(output, indent=2))
        return

    # rich terminal report
    score_color = "green" if scoring.match_score >= 70 else "yellow" if scoring.match_score >= 40 else "red"
    console.print()
    console.print(Panel(
        f"[bold]{fields.title or 'Unknown Role'}[/bold]  —  {fields.company or 'Unknown Company'}"
        f"\n[{score_color}]Match score: {scoring.match_score}/100[/{score_color}]"
        f"  |  Role type: {fields.role_type.value}",
        title="jd-coach analysis",
        expand=False,
    ))

    if scoring.skill_gaps:
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
        table.add_column("Skill")
        table.add_column("Match")
        for gap in scoring.skill_gaps:
            mark = "[green]✓[/green]" if gap.matched else "[red]✗[/red]"
            table.add_row(gap.skill, mark)
        console.print(table)

    if scoring.talking_points:
        console.print("[bold]Talking points[/bold]")
        for point in scoring.talking_points:
            console.print(f"  • {point}")

    if scoring.flags:
        console.print()
        console.print("[bold yellow]Flags[/bold yellow]")
        for flag in scoring.flags:
            console.print(f"  [yellow]![/yellow] {flag}")

    console.print()


if __name__ == "__main__":
    app()
