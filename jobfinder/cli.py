"""JobFinder CLI — AI-powered job search assistant."""

import asyncio
import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.prompt import Prompt, Confirm, IntPrompt
from rich.table import Table

from jobfinder.config import settings
from jobfinder.logging_config import setup_logging
from jobfinder.storage.database import Database
from jobfinder.storage.models import UserProfile
from jobfinder.orchestrator import Pipeline
from jobfinder.feedback.loop import FeedbackLoop
from jobfinder.display.renderer import (
    render_recommendations,
    render_scout_summary,
    render_profile,
    render_research_report,
    render_status,
    render_error,
)

log = logging.getLogger(__name__)
console = Console()
app = typer.Typer(
    name="jobfinder",
    help="AI-powered CLI job search assistant.",
    add_completion=False,
)
profile_app = typer.Typer(help="Manage your job search profile.")
app.add_typer(profile_app, name="profile")


@app.callback()
def main_callback(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
):
    """JobFinder — AI-powered job search assistant."""
    setup_logging(verbose=verbose)


@app.command()
def run(
    scout_only: bool = typer.Option(False, "--scout-only", help="Only run the scout (skip analyst + curator)"),
):
    """Run the job search pipeline."""
    db = Database(settings.db_path)
    pipeline = Pipeline(db)

    try:
        if scout_only:
            console.print("[bold cyan]Running Scout...[/bold cyan]")
            new_jobs = asyncio.run(pipeline.run_scout())
            source_counts = db.get_source_counts()
            render_scout_summary(total=db.get_job_count(), new=new_jobs, source_counts=source_counts)
        else:
            console.print("[bold cyan]Running full pipeline...[/bold cyan]")
            results = asyncio.run(pipeline.run_full())
            source_counts = db.get_source_counts()
            render_scout_summary(
                total=db.get_job_count(),
                new=results.get("scout_new_jobs", 0),
                source_counts=source_counts,
            )
            # Show recommendations if curator produced any
            if results.get("curator_recommendations", 0) > 0:
                recs = db.get_today_recommendations()
                render_recommendations(recs)
    except FileNotFoundError as e:
        render_error(str(e))
        raise typer.Exit(1)
    except Exception as e:
        render_error(f"Pipeline failed: {e}")
        log.exception("Pipeline error")
        raise typer.Exit(1)


@app.command()
def today():
    """Show today's job recommendations."""
    db = Database(settings.db_path)
    recs = db.get_today_recommendations()
    render_recommendations(recs)


@app.command()
def status():
    """Show system status and statistics."""
    db = Database(settings.db_path)

    # Basic stats
    render_status(
        job_count=db.get_job_count(),
        source_counts=db.get_source_counts(),
        feedback_count=db.get_feedback_count(),
        total_cost=db.get_total_cost(),
    )

    # Enhanced: cost breakdown
    cost_breakdown = db.get_cost_breakdown()
    if cost_breakdown:
        console.print("\n[bold]LLM Cost Breakdown:[/bold]")
        cost_table = Table()
        cost_table.add_column("Model")
        cost_table.add_column("Calls", justify="right")
        cost_table.add_column("Tokens (in/out)", justify="right")
        cost_table.add_column("Cost", justify="right")
        for row in cost_breakdown:
            cost_table.add_row(
                row["model"],
                str(row["calls"]),
                f"{row['total_prompt']}/{row['total_completion']}",
                f"${row['total_cost']:.4f}",
            )
        console.print(cost_table)

    # Last run time
    last_run = db.get_last_run_time()
    if last_run:
        console.print(f"\n[dim]Last job discovery: {last_run}[/dim]")


# ── Feedback ──────────────────────────────────────────────────────────

@app.command()
def feedback(
    job_id: int = typer.Argument(..., help="Database ID of the job"),
    signal: str = typer.Argument(..., help="Feedback signal: 'up' or 'down'"),
):
    """Record feedback on a job recommendation."""
    db = Database(settings.db_path)
    loop = FeedbackLoop(db)
    try:
        loop.record_feedback(job_id, signal)
        emoji = "👍" if signal == "up" else "👎"
        console.print(f"{emoji} Feedback recorded for job [bold]{job_id}[/bold]: {signal}")
    except ValueError as e:
        render_error(str(e))
        raise typer.Exit(1)


# ── Research ─────────────────────────────────────────────────────────

@app.command()
def research(
    company: str = typer.Argument(..., help="Company name to research"),
    role: str = typer.Option("Software Engineer", "--role", "-r", help="Target role"),
):
    """Research a company for job application preparation."""
    try:
        from jobfinder.agents.researcher import ResearcherAgent
    except ImportError:
        render_error("Research module requires extra dependencies: pip install -e '.[research]'")
        raise typer.Exit(1)

    db = Database(settings.db_path)
    researcher = ResearcherAgent(db)

    # Load profile for context-aware research if available
    profile = None
    if settings.profile_path.exists():
        data = json.loads(settings.profile_path.read_text(encoding="utf-8"))
        profile = UserProfile(**data)

    try:
        console.print(f"[bold cyan]Researching {company}...[/bold cyan]")
        report = asyncio.run(researcher.research_company(company, role, profile=profile))
        render_research_report(report)
    except Exception as e:
        render_error(f"Research failed: {e}")
        log.exception("Research error")
        raise typer.Exit(1)


# ── Digest & Watchlist ───────────────────────────────────────────────

@app.command()
def digest():
    """Show weekly summary digest."""
    db = Database(settings.db_path)
    stats = db.get_digest_stats()

    console.print("\n[bold cyan]📊 Weekly Digest[/bold cyan]\n")

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Jobs discovered this week", str(stats["jobs_this_week"]))
    table.add_row("Recommendations made", str(stats["recommendations_this_week"]))
    table.add_row("Feedback signals given", str(stats["feedback_this_week"]))
    table.add_row("Total LLM cost", f"${stats['total_cost']:.4f}")
    console.print(table)
    console.print()


watchlist_app = typer.Typer(help="Track companies of interest.")
app.add_typer(watchlist_app, name="watchlist")


@watchlist_app.command("add")
def watchlist_add(
    company: str = typer.Argument(..., help="Company name to track"),
):
    """Add a company to the watchlist."""
    db = Database(settings.db_path)
    db.add_to_watchlist(company)
    console.print(f"[green]✓ Added '{company}' to watchlist[/green]")


@watchlist_app.command("show")
def watchlist_show():
    """Show tracked companies."""
    db = Database(settings.db_path)
    watchlist = db.get_watchlist()

    if not watchlist:
        console.print("Watchlist is empty. Use 'jobfinder watchlist add <company>' to add companies.")

        # Show auto-detected frequent companies
        frequent = db.get_frequent_companies(min_count=3)
        if frequent:
            console.print("\n[bold]Auto-detected frequent companies:[/bold]")
            for company, count in frequent[:10]:
                console.print(f"  • {company} ({count} jobs)")
        return

    console.print("\n[bold cyan]📋 Company Watchlist[/bold cyan]\n")
    table = Table()
    table.add_column("Company", style="bold")
    table.add_column("Added", style="dim")
    table.add_column("Last Researched", style="dim")
    for entry in watchlist:
        table.add_row(
            entry["company"],
            entry["added_at"][:10] if entry["added_at"] else "—",
            entry["last_researched_at"][:10] if entry.get("last_researched_at") else "Never",
        )
    console.print(table)
    console.print()


# ── Profile subcommands ──────────────────────────────────────────────

@profile_app.command("setup")
def profile_setup():
    """Interactive profile creation wizard."""
    console.print("\n[bold cyan]🔍 JobFinder Profile Setup[/bold cyan]\n")

    # Desired roles
    roles_input = Prompt.ask(
        "What roles are you looking for? (comma-separated)",
        default="Software Engineer",
    )
    desired_roles = [r.strip() for r in roles_input.split(",") if r.strip()]

    # Skills
    skills_input = Prompt.ask(
        "What are your key skills? (comma-separated)",
        default="Python, JavaScript",
    )
    skills = [s.strip() for s in skills_input.split(",") if s.strip()]

    # Locations
    locations_input = Prompt.ask(
        "Preferred locations? (comma-separated, or 'remote')",
        default="Remote",
    )
    preferred_locations = [l.strip() for l in locations_input.split(",") if l.strip()]

    # Remote preference
    remote_preference = Prompt.ask(
        "Remote preference",
        choices=["remote_only", "hybrid", "onsite", "flexible"],
        default="flexible",
    )

    # Salary
    salary_str = Prompt.ask("Minimum salary (USD, or press Enter to skip)", default="")
    salary_minimum = float(salary_str) if salary_str else None

    # Experience
    exp_str = Prompt.ask("Years of experience (or press Enter to skip)", default="")
    experience_years = int(exp_str) if exp_str else None

    # Industries
    industries_input = Prompt.ask(
        "Preferred industries? (comma-separated, or Enter to skip)",
        default="",
    )
    industries = [i.strip() for i in industries_input.split(",") if i.strip()]

    # Company size
    company_size = Prompt.ask(
        "Company size preference",
        choices=["startup", "mid", "enterprise", ""],
        default="",
    )

    # Negative keywords
    neg_input = Prompt.ask(
        "Keywords to exclude? (comma-separated, or Enter to skip)",
        default="",
    )
    negative_keywords = [n.strip() for n in neg_input.split(",") if n.strip()]

    # Custom queries
    custom_input = Prompt.ask(
        "Custom search queries? (comma-separated, or Enter to skip)",
        default="",
    )
    custom_search_queries = [q.strip() for q in custom_input.split(",") if q.strip()]

    # Build and save profile
    profile = UserProfile(
        desired_roles=desired_roles,
        skills=skills,
        preferred_locations=preferred_locations,
        remote_preference=remote_preference,
        salary_minimum=salary_minimum,
        experience_years=experience_years,
        industries=industries,
        company_size_preference=company_size,
        negative_keywords=negative_keywords,
        custom_search_queries=custom_search_queries,
    )

    # Save to data/profile.json
    settings.profile_path.parent.mkdir(parents=True, exist_ok=True)
    settings.profile_path.write_text(
        profile.model_dump_json(indent=2), encoding="utf-8"
    )

    console.print(f"\n[bold green]✓ Profile saved to {settings.profile_path}[/bold green]\n")
    render_profile(profile)


@profile_app.command("show")
def profile_show():
    """Display the current profile."""
    if not settings.profile_path.exists():
        render_error("No profile found. Run 'jobfinder profile setup' first.")
        raise typer.Exit(1)

    data = json.loads(settings.profile_path.read_text(encoding="utf-8"))
    profile = UserProfile(**data)
    render_profile(profile)


@profile_app.command("edit")
def profile_edit():
    """Open profile JSON for manual editing (shows path)."""
    if not settings.profile_path.exists():
        render_error("No profile found. Run 'jobfinder profile setup' first.")
        raise typer.Exit(1)

    console.print(f"Edit your profile at: [bold]{settings.profile_path}[/bold]")
    console.print("Tip: After editing, run 'jobfinder profile show' to verify.")


if __name__ == "__main__":
    app()
