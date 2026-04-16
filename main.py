"""
main.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    The command-line entry point for the AI Research Assistant.
    It initialises the graph, streams execution, displays real-time
    progress, and saves the final report to a markdown file.

KEY FEATURES:
    - graph.stream()  → real-time node-by-node progress in the terminal
    - Rich library    → formatted, colour-coded terminal output
    - Auto-save       → report saved as a timestamped .md file
    - Provider banner → shows which LLM provider is active at startup

USAGE:
    python main.py --topic "Your research topic"
    python main.py --topic "Quantum computing" --output my_report.md
    python main.py --topic "AI in healthcare" --no-save

LANGGRAPH STREAMING:
    research_graph.stream(initial_state) yields one dict per node:
      {"planner":    {"sub_questions": [...], ...}}
      {"researcher": {"research_findings": [...], ...}}
      {"summarizer": {"draft_report": "..."}}
      {"critic":     {"quality_score": 8, "final_report": "..."}}
    This lets us print progress as it happens, not just at the end.
════════════════════════════════════════════════════════════════════════════════
"""

import os
import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich import box

from graph import research_graph
from state import AgentState
from utils.llm import get_provider_info, ACTIVE_PROVIDER

load_dotenv()
console = Console()


def print_startup_banner(topic: str) -> None:
    """Prints a formatted startup panel to the terminal."""
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    table.add_column("Key",   style="bold dim")
    table.add_column("Value", style="cyan")
    table.add_row("Topic",       topic)
    table.add_row("LLM Provider", get_provider_info())
    table.add_row("LangSmith",   os.getenv("LANGCHAIN_PROJECT", "default"))
    table.add_row("Max Loops",   os.getenv("MAX_RESEARCH_LOOPS", "3"))
    table.add_row("Quality Bar", f"{os.getenv('QUALITY_THRESHOLD', '7')}/10")

    console.print(Panel(
        table,
        title="[bold]🔬 AI Research Assistant[/bold]",
        border_style="blue",
        padding=(1, 2),
    ))


def run_research(topic: str, output_path: str | None = None, save: bool = True) -> str:
    """
    Runs the full multi-agent research pipeline on the given topic.

    Args:
        topic:       Research topic to investigate.
        output_path: Optional explicit path for the output .md file.
        save:        Whether to save the report to disk at all.

    Returns:
        The final markdown report as a string.
    """
    print_startup_banner(topic)

    # ── Initial state ─────────────────────────────────────────────────────
    # This is the starting state passed into the graph.
    # LangGraph will read from and write to this as agents run.
    initial_state: AgentState = {
        "topic":              topic,
        "sub_questions":      [],
        "research_findings":  [],
        "draft_report":       "",
        "quality_score":      0,
        "critique_notes":     "",
        "loop_count":         0,
        "final_report":       None,
        "llm_provider_used":  ACTIVE_PROVIDER,
    }

    final_report = ""
    loop_scores  = []

    # ── Stream the graph ──────────────────────────────────────────────────
    # stream() yields after each node finishes.
    # We print progress in real time and capture the final report.
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("[cyan]Initialising...", total=None)

        for event in research_graph.stream(initial_state):
            node_name   = list(event.keys())[0]
            node_output = event[node_name]

            # ── Planner finished ──────────────────────────────────────────
            if node_name == "planner":
                qs = node_output.get("sub_questions", [])
                progress.update(task, description=f"[green]✓ Planner — {len(qs)} sub-questions")
                console.print(f"\n[bold blue]Planner[/bold blue] generated {len(qs)} sub-questions:")
                for i, q in enumerate(qs, 1):
                    console.print(f"  [dim]{i}.[/dim] {q}")

            # ── Researcher finished ───────────────────────────────────────
            elif node_name == "researcher":
                count = len(node_output.get("research_findings", []))
                loop  = node_output.get("loop_count", "?")
                progress.update(task, description=f"[green]✓ Researcher loop {loop} — {count} findings")
                console.print(f"\n[bold yellow]Researcher[/bold yellow] (loop {loop}) — {count} raw findings gathered.")

            # ── Summarizer finished ───────────────────────────────────────
            elif node_name == "summarizer":
                report  = node_output.get("draft_report", "")
                words   = len(report.split())
                progress.update(task, description=f"[green]✓ Summarizer — {words} word report")
                console.print(f"\n[bold green]Summarizer[/bold green] — {words}-word draft report written.")

            # ── Critic finished ───────────────────────────────────────────
            elif node_name == "critic":
                score  = node_output.get("quality_score", 0)
                notes  = node_output.get("critique_notes", "")
                approved = node_output.get("final_report") is not None
                loop_scores.append(score)

                icon   = "✓" if approved else "↺"
                color  = "green" if approved else "red"
                progress.update(
                    task,
                    description=f"[{color}]{icon} Critic — score {score}/10"
                )
                console.print(
                    f"\n[bold red]Critic[/bold red] {icon} "
                    f"Score: [bold]{score}/10[/bold]"
                )
                console.print(f"  [dim]{notes[:120]}...[/dim]")

                if approved:
                    final_report = node_output["final_report"]

    # ── Score summary ─────────────────────────────────────────────────────
    if loop_scores:
        console.print(
            f"\n[dim]Quality scores across loops: "
            f"{' → '.join(str(s) for s in loop_scores)}[/dim]"
        )

    # ── Display final report ──────────────────────────────────────────────
    if not final_report:
        console.print("\n[bold red]Pipeline ended without producing a final report.[/bold red]")
        return ""

    console.print("\n")
    console.print(Panel(
        Markdown(final_report),
        title="[bold]📄 Final Research Report[/bold]",
        border_style="green",
        padding=(1, 2),
    ))

    # ── Save to file ──────────────────────────────────────────────────────
    if save:
        if output_path:
            save_path = output_path
        else:
            ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_slug = topic[:40].lower().replace(" ", "_").replace("/", "-")
            save_path = f"report_{safe_slug}_{ts}.md"

        Path(save_path).write_text(final_report, encoding="utf-8")
        console.print(f"\n[green]Report saved →[/green] {save_path}")

    # ── LangSmith link ────────────────────────────────────────────────────
    project = os.getenv("LANGCHAIN_PROJECT", "default")
    console.print(
        f"\n[dim]View full traces: https://smith.langchain.com "
        f"→ project '{project}'[/dim]"
    )

    return final_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AI Research Assistant — Multi-Agent Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --topic 'Impact of LLMs on software engineering'\n"
            "  python main.py --topic 'Quantum computing' --output quantum.md\n"
            "  python main.py --topic 'CRISPR advances 2024' --no-save\n"
        ),
    )
    parser.add_argument("--topic",  "-t", required=True, help="Research topic")
    parser.add_argument("--output", "-o", default=None,  help="Output .md file path")
    parser.add_argument("--no-save", action="store_true", help="Skip saving report to disk")

    args = parser.parse_args()
    run_research(
        topic=args.topic,
        output_path=args.output,
        save=not args.no_save,
    )