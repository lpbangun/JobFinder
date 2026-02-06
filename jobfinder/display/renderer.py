"""Rich-powered display functions for the JobFinder CLI."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown
from rich.text import Text

from jobfinder.storage.models import Job, ScoredJob, Recommendation, UserProfile, ResearchReport

console = Console()


def _format_salary(salary_min: float | None, salary_max: float | None) -> str:
    """Format a salary range for display, or return 'N/A' if not available."""
    if salary_min is not None and salary_max is not None:
        return f"${salary_min:,.0f} - ${salary_max:,.0f}"
    if salary_min is not None:
        return f"${salary_min:,.0f}+"
    if salary_max is not None:
        return f"Up to ${salary_max:,.0f}"
    return "N/A"


def _truncate(text: str, max_len: int) -> str:
    """Truncate a string to max_len characters, appending ellipsis if needed."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "\u2026"


def render_jobs_table(jobs: list[Job], title: str = "Jobs") -> None:
    """Display a table of jobs.

    Columns: #, Title, Company, Location, Salary, Source
    - # is row number starting at 1
    - Salary: show "salary_min - salary_max" formatted with $ and commas, or "N/A"
    - Truncate title to 40 chars, location to 20 chars
    - Use table.add_row() with alternating row styles (dim for even rows)
    - Print "No jobs found." if list is empty
    """
    if not jobs:
        console.print("[yellow]No jobs found.[/yellow]")
        return

    table = Table(title=title, show_lines=False, expand=True)
    table.add_column("#", justify="right", style="bold", width=4)
    table.add_column("Title", style="cyan", no_wrap=True)
    table.add_column("Company", style="magenta")
    table.add_column("Location", style="green")
    table.add_column("Salary", justify="right")
    table.add_column("Source", style="blue")

    for idx, job in enumerate(jobs, start=1):
        row_style = "dim" if idx % 2 == 0 else ""
        table.add_row(
            str(idx),
            _truncate(job.title, 40),
            job.company,
            _truncate(job.location, 20),
            _format_salary(job.salary_min, job.salary_max),
            job.source.value,
            style=row_style,
        )

    console.print(table)


def render_recommendations(recs: list[tuple[Recommendation, Job]]) -> None:
    """Display recommendations as Rich Panels.

    For each (rec, job):
    - Create a Panel with title = f"#{rec.rank} -- {job.title} at {job.company}"
    - Inside panel, show:
      - URL (if available)
      - Location
      - Salary range (if available)
      - Rationale (bold header)
      - Concerns (if any, in yellow)
      - Intro Pitch (if any, in italic)
    - Use border_style="green" for rank 1, "blue" for rank 2, "white" for others
    - Print "No recommendations yet. Run 'jobfinder run' first." if empty
    """
    if not recs:
        console.print("[yellow]No recommendations yet. Run 'jobfinder run' first.[/yellow]")
        return

    for rec, job in recs:
        # Determine border style based on rank
        if rec.rank == 1:
            border_style = "green"
        elif rec.rank == 2:
            border_style = "blue"
        else:
            border_style = "white"

        # Build panel body
        lines: list[str] = []

        if job.url:
            lines.append(f"[link={job.url}]{job.url}[/link]")

        if job.location:
            lines.append(f"[green]Location:[/green] {job.location}")

        salary = _format_salary(job.salary_min, job.salary_max)
        if salary != "N/A":
            lines.append(f"[green]Salary:[/green] {salary}")

        lines.append("")
        lines.append("[bold]Rationale[/bold]")
        lines.append(rec.rationale)

        if rec.concerns:
            lines.append("")
            lines.append("[yellow]Concerns[/yellow]")
            lines.append(f"[yellow]{rec.concerns}[/yellow]")

        if rec.intro_pitch:
            lines.append("")
            lines.append("[italic]Intro Pitch[/italic]")
            lines.append(f"[italic]{rec.intro_pitch}[/italic]")

        panel_title = f"#{rec.rank} \u2014 {job.title} at {job.company}"
        panel = Panel(
            "\n".join(lines),
            title=panel_title,
            border_style=border_style,
            expand=True,
            padding=(1, 2),
        )
        console.print(panel)


def render_scout_summary(total: int, new: int, source_counts: dict[str, int]) -> None:
    """Display scout run summary.

    Show a Panel with:
    - Total jobs found this run
    - New jobs added to database
    - Breakdown by source
    Use green color scheme.
    """
    lines: list[str] = []
    lines.append(f"[bold]Total jobs found this run:[/bold] {total}")
    lines.append(f"[bold]New jobs added to database:[/bold] {new}")
    lines.append("")
    lines.append("[bold]Breakdown by source:[/bold]")
    for source, count in sorted(source_counts.items()):
        lines.append(f"  {source}: {count}")

    panel = Panel(
        "\n".join(lines),
        title="Scout Summary",
        border_style="green",
        expand=False,
        padding=(1, 2),
    )
    console.print(panel)


def render_profile(profile: UserProfile) -> None:
    """Display the user profile in a nice Panel.

    Show all profile fields in a readable format:
    - Desired Roles (as comma-joined list)
    - Skills (as comma-joined list)
    - Preferred Locations
    - Remote Preference
    - Salary Minimum (formatted with $ and commas, or "Not set")
    - Experience Years
    - Industries
    - Company Size Preference
    - Negative Keywords
    - Custom Queries
    """
    lines: list[str] = []

    lines.append(f"[bold]Desired Roles:[/bold] {', '.join(profile.desired_roles) if profile.desired_roles else 'None'}")
    lines.append(f"[bold]Skills:[/bold] {', '.join(profile.skills) if profile.skills else 'None'}")
    lines.append(f"[bold]Preferred Locations:[/bold] {', '.join(profile.preferred_locations) if profile.preferred_locations else 'None'}")
    lines.append(f"[bold]Remote Preference:[/bold] {profile.remote_preference}")

    if profile.salary_minimum is not None:
        lines.append(f"[bold]Salary Minimum:[/bold] ${profile.salary_minimum:,.0f}")
    else:
        lines.append("[bold]Salary Minimum:[/bold] Not set")

    lines.append(f"[bold]Experience Years:[/bold] {profile.experience_years if profile.experience_years is not None else 'Not set'}")
    lines.append(f"[bold]Industries:[/bold] {', '.join(profile.industries) if profile.industries else 'None'}")
    lines.append(f"[bold]Company Size Preference:[/bold] {profile.company_size_preference or 'No preference'}")
    lines.append(f"[bold]Negative Keywords:[/bold] {', '.join(profile.negative_keywords) if profile.negative_keywords else 'None'}")
    lines.append(f"[bold]Custom Queries:[/bold] {', '.join(profile.custom_search_queries) if profile.custom_search_queries else 'None'}")

    panel = Panel(
        "\n".join(lines),
        title="User Profile",
        border_style="cyan",
        expand=False,
        padding=(1, 2),
    )
    console.print(panel)


def render_research_report(report: ResearchReport) -> None:
    """Display a research report using Rich Markdown rendering.

    - Panel with title = f"Research: {report.company}"
    - Body is Markdown(report.report_markdown)
    - Footer shows source URLs count and created_at
    """
    md = Markdown(report.report_markdown)

    source_count = len(report.source_urls)
    footer = f"{source_count} source{'s' if source_count != 1 else ''} | Generated {report.created_at:%Y-%m-%d %H:%M UTC}"

    panel = Panel(
        md,
        title=f"Research: {report.company}",
        subtitle=footer,
        border_style="blue",
        expand=True,
        padding=(1, 2),
    )
    console.print(panel)


def render_status(
    job_count: int,
    source_counts: dict[str, int],
    feedback_count: int,
    total_cost: float,
) -> None:
    """Display system status dashboard.

    Panel showing:
    - Total jobs in database
    - Source breakdown
    - Feedback signals recorded
    - Total LLM cost (formatted as $X.XXXX)
    Use a Table inside the panel for clean layout.
    """
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="bold")
    table.add_column("Value")

    table.add_row("Total Jobs", str(job_count))

    for source, count in sorted(source_counts.items()):
        table.add_row(f"  {source}", str(count))

    table.add_row("Feedback Signals", str(feedback_count))
    table.add_row("Total LLM Cost", f"${total_cost:.4f}")

    panel = Panel(
        table,
        title="JobFinder Status",
        border_style="cyan",
        expand=False,
        padding=(1, 2),
    )
    console.print(panel)


def render_error(message: str) -> None:
    """Display an error message in red."""
    console.print(f"[bold red]Error:[/bold red] {message}")
