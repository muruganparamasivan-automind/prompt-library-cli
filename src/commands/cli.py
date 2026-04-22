#!/usr/bin/env python3
"""
Prompt Library CLI
Version control, testing, and multi-model execution for LLM prompts.

Commands:
    add         Add a new prompt
    get         Get and display a prompt
    list        List all prompts
    run         Run a prompt against a model
    test        Run a prompt against a test suite
    compare     A/B test prompt variants
    edit        Edit a prompt in your editor
    delete      Delete a prompt
    versions    Show version history
    diff        Show diff between versions
    rollback    Roll back to a previous version
    export      Export prompts to JSON/YAML
    import      Import prompts from file
    stats       Show prompt statistics
    share       Share a prompt (copy to clipboard)
"""

import typer
import json
import os
import sys
import subprocess
import tempfile
from typing import Optional, List
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text
from rich import box
from rich.progress import Progress, SpinnerColumn, TextColumn

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.storage.store import PromptStore, Prompt
from src.runners.runner import ModelRunner, MODEL_CONFIGS
from src.evaluators.evaluator import PromptEvaluator
from src.utils.logger import get_logger

logger = get_logger("cli")
app = typer.Typer(name="prompts", help="🔧 Prompt Library CLI — version control for LLM prompts", add_completion=True)
console = Console()
store = PromptStore()


def _model_opt(default: str = "claude-opus-4-5") -> str:
    return typer.Option(default, "--model", "-m", help=f"Model to use. Options: {', '.join(list(MODEL_CONFIGS.keys())[:6])}...")


# ── Add / Edit ─────────────────────────────────────────────────────────────────
@app.command("add")
def add_prompt(
    name: str = typer.Argument(..., help="Prompt name"),
    content: Optional[str] = typer.Option(None, "--content", "-c", help="Prompt content"),
    system: str = typer.Option("", "--system", "-s", help="System prompt"),
    description: str = typer.Option("", "--desc", "-d", help="Description"),
    tags: str = typer.Option("", "--tags", "-t", help="Comma-separated tags"),
    category: str = typer.Option("general", "--category", help="Category"),
    models: str = typer.Option("", "--models", help="Compatible models (comma-separated)"),
    editor: bool = typer.Option(False, "--editor", "-e", help="Open in editor"),
):
    """Add a new prompt to the library."""
    if editor or not content:
        with tempfile.NamedTemporaryFile(suffix=".md", mode="w", delete=False) as f:
            f.write(f"# {name}\n\n")
            f.write("<!-- Write your prompt below. Use {{variable}} for placeholders. -->\n\n")
            if content:
                f.write(content)
            tmp_path = f.name
        subprocess.run([os.getenv("EDITOR", "nano"), tmp_path])
        with open(tmp_path) as f:
            lines = f.readlines()
        content = "".join(l for l in lines if not l.startswith("#") and not l.startswith("<!--"))
        content = content.strip()
        os.unlink(tmp_path)

    if not content or not content.strip():
        console.print("[red]Prompt content cannot be empty[/red]")
        raise typer.Exit(1)

    prompt = Prompt(
        name=name,
        content=content.strip(),
        system=system,
        description=description,
        tags=[t.strip() for t in tags.split(",") if t.strip()],
        category=category,
        models=[m.strip() for m in models.split(",") if m.strip()],
        author=os.getenv("USER", ""),
    )
    prompt = store.save(prompt)

    console.print(Panel(
        f"[green]✓[/green] Prompt saved!\n\n"
        f"[bold]ID:[/bold] {prompt.id}\n"
        f"[bold]Slug:[/bold] {prompt.slug}\n"
        f"[bold]Variables:[/bold] {', '.join(prompt.variables) or 'none'}\n"
        f"[bold]Tags:[/bold] {', '.join(prompt.tags) or 'none'}",
        title=f"[bold green]{prompt.name}[/bold green] v{prompt.version}",
        border_style="green",
    ))


@app.command("edit")
def edit_prompt(
    identifier: str = typer.Argument(..., help="Prompt ID or slug"),
    bump: str = typer.Option("patch", "--bump", "-b", help="Version bump: major|minor|patch"),
    note: str = typer.Option("", "--note", "-n", help="Change note"),
):
    """Edit a prompt in your default editor."""
    prompt = store.get(identifier)
    if not prompt:
        console.print(f"[red]Prompt not found: {identifier}[/red]")
        raise typer.Exit(1)

    with tempfile.NamedTemporaryFile(suffix=".md", mode="w", delete=False) as f:
        f.write(prompt.content)
        tmp_path = f.name

    subprocess.run([os.getenv("EDITOR", "nano"), tmp_path])

    with open(tmp_path) as f:
        new_content = f.read().strip()
    os.unlink(tmp_path)

    if new_content == prompt.content:
        console.print("[yellow]No changes made[/yellow]")
        return

    prompt.content = new_content
    prompt.version = prompt.bump_version(bump)
    store.save(prompt, change_note=note or f"Edited via CLI ({bump} bump)")
    console.print(f"[green]✓ Updated to v{prompt.version}[/green]")


# ── View ───────────────────────────────────────────────────────────────────────
@app.command("get")
def get_prompt(
    identifier: str = typer.Argument(..., help="Prompt ID or slug"),
    raw: bool = typer.Option(False, "--raw", help="Print raw content only"),
    show_system: bool = typer.Option(True, "--system/--no-system", help="Show system prompt"),
):
    """Display a prompt."""
    prompt = store.get(identifier)
    if not prompt:
        console.print(f"[red]Not found: {identifier}[/red]")
        raise typer.Exit(1)

    if raw:
        print(prompt.content)
        return

    console.print(Panel(
        Syntax(prompt.content, "markdown", theme="monokai", word_wrap=True),
        title=f"[bold]{prompt.name}[/bold] v{prompt.version} [{prompt.category}]",
        border_style="blue",
    ))
    if prompt.system and show_system:
        console.print(Panel(prompt.system, title="System Prompt", border_style="dim"))

    meta = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    meta.add_column(style="dim")
    meta.add_column()
    meta.add_row("ID", prompt.id)
    meta.add_row("Slug", prompt.slug)
    meta.add_row("Tags", ", ".join(prompt.tags) or "-")
    meta.add_row("Variables", ", ".join(f"[cyan]{{{{{v}}}}}[/cyan]" for v in prompt.variables) or "-")
    meta.add_row("Runs", str(prompt.run_count))
    meta.add_row("Avg Score", f"{prompt.avg_score:.1f}/10" if prompt.avg_score else "-")
    meta.add_row("Updated", prompt.updated_at[:19])
    console.print(meta)


@app.command("list")
def list_prompts(
    category: Optional[str] = typer.Option(None, "--category", "-c"),
    tag: Optional[str] = typer.Option(None, "--tag", "-t"),
    search: Optional[str] = typer.Option(None, "--search", "-s"),
    model: Optional[str] = typer.Option(None, "--model", "-m"),
    sort: str = typer.Option("updated_at", "--sort", help="Sort by: updated_at|run_count|avg_score|name"),
    limit: int = typer.Option(30, "--limit", "-n"),
):
    """List all prompts."""
    prompts = store.list(category=category, tag=tag, search=search, model=model, sort_by=sort, limit=limit)

    if not prompts:
        console.print("[yellow]No prompts found.[/yellow]")
        return

    table = Table(title=f"Prompt Library ({len(prompts)} prompts)", box=box.ROUNDED,
                  show_header=True, header_style="bold blue")
    table.add_column("Slug", style="cyan", no_wrap=True)
    table.add_column("Name")
    table.add_column("Version", justify="center")
    table.add_column("Category")
    table.add_column("Tags")
    table.add_column("Vars", justify="center")
    table.add_column("Runs", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Updated", style="dim")

    for p in prompts:
        score = f"{p.avg_score:.1f}" if p.avg_score else "-"
        table.add_row(
            p.slug, p.name[:40], p.version, p.category,
            ", ".join(p.tags[:3]) or "-",
            str(len(p.variables)) if p.variables else "0",
            str(p.run_count), score,
            p.updated_at[:10],
        )
    console.print(table)


# ── Run ────────────────────────────────────────────────────────────────────────
@app.command("run")
def run_prompt(
    identifier: str = typer.Argument(..., help="Prompt slug or ID"),
    model: str = _model_opt(),
    vars: Optional[str] = typer.Option(None, "--vars", "-v", help='Variables as JSON: \'{"key":"value"}\''),
    max_tokens: int = typer.Option(2048, "--max-tokens"),
    temperature: float = typer.Option(1.0, "--temp"),
    models: Optional[str] = typer.Option(None, "--models", help="Comma-separated models for parallel run"),
    no_save: bool = typer.Option(False, "--no-save", help="Don't save run to history"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Save output to file"),
):
    """Run a prompt against one or multiple models."""
    prompt = store.get(identifier)
    if not prompt:
        console.print(f"[red]Not found: {identifier}[/red]")
        raise typer.Exit(1)

    variables = json.loads(vars) if vars else {}

    # Check for missing required variables
    missing = [v for v in prompt.variables if v not in variables]
    if missing:
        console.print(f"[yellow]Missing variables:[/yellow] {', '.join(missing)}")
        for var in missing:
            variables[var] = typer.prompt(f"  Enter value for {{{{{var}}}}}")

    rendered_content, rendered_system = prompt.render(variables)
    runner = ModelRunner()

    if models:
        model_list = [m.strip() for m in models.split(",")]
        console.print(f"[blue]Running on {len(model_list)} models in parallel...[/blue]")
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as p:
            p.add_task("Executing...", total=None)
            results = runner.run_parallel(rendered_content, model_list, rendered_system, max_tokens, temperature)

        table = Table(title="Parallel Run Results", box=box.ROUNDED)
        table.add_column("Model")
        table.add_column("Response Preview")
        table.add_column("Tokens", justify="right")
        table.add_column("Latency", justify="right")
        table.add_column("Cost", justify="right")
        table.add_column("Status")

        for r in results:
            status = "[green]✓[/green]" if r.success else f"[red]✗ {r.error[:30]}[/red]"
            table.add_row(
                r.model,
                r.response[:80] + "..." if len(r.response) > 80 else r.response,
                f"{r.input_tokens + r.output_tokens:,}",
                f"{r.latency_ms}ms",
                f"${r.cost_usd:.6f}",
                status,
            )
        console.print(table)
    else:
        with Progress(SpinnerColumn(), TextColumn(f"Running on [cyan]{model}[/cyan]..."), console=console) as p:
            p.add_task("", total=None)
            result = runner.run(rendered_content, model, rendered_system, max_tokens, temperature)

        if result.success:
            console.print(Panel(result.response, title=f"[green]Response from {model}[/green]", border_style="green"))
            console.print(
                f"[dim]Tokens: {result.input_tokens + result.output_tokens:,} | "
                f"Latency: {result.latency_ms}ms | Cost: ${result.cost_usd:.6f}[/dim]"
            )
            if output:
                with open(output, "w") as f:
                    f.write(result.response)
                console.print(f"[dim]Saved to {output}[/dim]")
            if not no_save:
                store.record_run(
                    prompt.id, model, variables, rendered_content,
                    result.response, result.latency_ms,
                    result.input_tokens, result.output_tokens, result.cost_usd,
                )
        else:
            console.print(f"[red]Run failed: {result.error}[/red]")


# ── Test ───────────────────────────────────────────────────────────────────────
@app.command("test")
def test_prompt(
    identifier: str = typer.Argument(..., help="Prompt slug or ID"),
    test_file: str = typer.Argument(..., help="Path to test cases JSON file"),
    model: str = _model_opt(),
    judge: str = typer.Option("claude-haiku-4-5-20251001", "--judge", help="Judge model"),
    output: Optional[str] = typer.Option(None, "--output", "-o"),
):
    """Run a prompt against a test suite and get AI-powered evaluation."""
    prompt = store.get(identifier)
    if not prompt:
        console.print(f"[red]Not found: {identifier}[/red]")
        raise typer.Exit(1)

    with open(test_file) as f:
        test_cases = json.load(f)

    console.print(f"[blue]Running {len(test_cases)} test cases on {model}...[/blue]")
    evaluator = PromptEvaluator(judge_model=judge)

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as p:
        p.add_task(f"Testing {prompt.name}...", total=None)
        results = evaluator.run_test_suite(prompt.content, test_cases, model, prompt.system)

    # Display results
    pass_color = "green" if results["pass_rate"] >= 80 else ("yellow" if results["pass_rate"] >= 60 else "red")
    console.print(Panel(
        f"[{pass_color}]Pass rate: {results['pass_rate']}%[/{pass_color}]  "
        f"Avg score: {results['avg_score']:.1f}/10  "
        f"Cost: ${results['total_cost_usd']:.4f}  "
        f"Avg latency: {results['avg_latency_ms']}ms",
        title=f"Test Results: {prompt.name}",
    ))

    for r in results["results"]:
        icon = "[green]✓[/green]" if r["passed"] else "[red]✗[/red]"
        console.print(f"  {icon} {r['description'][:60]} — score: {r['score']:.1f}/10")
        if not r["passed"] and r["evaluation"].get("weaknesses"):
            for w in r["evaluation"]["weaknesses"][:2]:
                console.print(f"       [dim]→ {w}[/dim]")

    if output:
        with open(output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        console.print(f"\n[dim]Full results saved to {output}[/dim]")


# ── Compare ────────────────────────────────────────────────────────────────────
@app.command("compare")
def compare_prompts(
    identifiers: str = typer.Argument(..., help="Comma-separated prompt slugs to compare"),
    test_file: str = typer.Argument(..., help="Test cases JSON file"),
    model: str = _model_opt(),
):
    """A/B test multiple prompt variants against the same test suite."""
    slugs = [s.strip() for s in identifiers.split(",")]
    prompts_list = []
    for slug in slugs:
        p = store.get(slug)
        if p:
            prompts_list.append((p.name, p.content))
        else:
            console.print(f"[yellow]Warning: {slug} not found — skipping[/yellow]")

    if len(prompts_list) < 2:
        console.print("[red]Need at least 2 prompts to compare[/red]")
        raise typer.Exit(1)

    with open(test_file) as f:
        test_cases = json.load(f)

    evaluator = PromptEvaluator()
    results = evaluator.compare_prompts(prompts_list, test_cases, model)

    table = Table(title="Prompt Comparison", box=box.ROUNDED)
    table.add_column("Rank")
    table.add_column("Prompt")
    table.add_column("Avg Score", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Latency", justify="right")

    for i, r in enumerate(results["comparison"]):
        rank = "🥇" if i == 0 else ("🥈" if i == 1 else "🥉")
        table.add_row(rank, r["prompt_name"], f"{r['avg_score']:.1f}/10",
                      f"{r['pass_rate']}%", f"${r['total_cost_usd']:.4f}", f"{r['avg_latency_ms']}ms")
    console.print(table)
    console.print(f"\n[green bold]Winner:[/green bold] {results['winner']}")
    console.print(f"[dim]{results['recommendation']}[/dim]")


# ── Version Control ────────────────────────────────────────────────────────────
@app.command("versions")
def show_versions(identifier: str = typer.Argument(...)):
    """Show version history for a prompt."""
    versions = store.get_versions(identifier)
    if not versions:
        console.print("[yellow]No version history (prompt has never been updated)[/yellow]")
        return

    table = Table(title=f"Version History: {identifier}", box=box.ROUNDED)
    table.add_column("Version")
    table.add_column("Date")
    table.add_column("Change Note")
    table.add_column("Preview")

    for v in versions:
        table.add_row(v["version"], v["created_at"][:16], v.get("change_note", "-") or "-",
                      v["content"][:60] + "...")
    console.print(table)


@app.command("diff")
def show_diff(
    identifier: str = typer.Argument(...),
    version: Optional[str] = typer.Option(None, "--version", "-v", help="Compare current to this version"),
):
    """Show diff between prompt versions."""
    diff_text = store.diff(identifier, version1=version)
    if diff_text.startswith("---") or "@@" in diff_text:
        console.print(Syntax(diff_text, "diff", theme="monokai"))
    else:
        console.print(diff_text)


@app.command("rollback")
def rollback_prompt(
    identifier: str = typer.Argument(...),
    to_version: str = typer.Argument(..., help="Version to roll back to"),
):
    """Roll back a prompt to a previous version."""
    prompt = store.rollback(identifier, to_version)
    if prompt:
        console.print(f"[green]✓ Rolled back to v{to_version}[/green]")
    else:
        console.print(f"[red]Version {to_version} not found[/red]")


# ── Stats ──────────────────────────────────────────────────────────────────────
@app.command("stats")
def show_stats(identifier: str = typer.Argument(...)):
    """Show run statistics for a prompt."""
    prompt = store.get(identifier)
    if not prompt:
        console.print(f"[red]Not found: {identifier}[/red]")
        raise typer.Exit(1)

    stats = store.get_stats(prompt.id)
    runs = store.get_runs(prompt.id, limit=5)

    console.print(Panel(
        f"[bold]Runs:[/bold] {stats.get('runs', 0)}\n"
        f"[bold]Avg Score:[/bold] {stats.get('avg_score') or '-'}\n"
        f"[bold]Avg Latency:[/bold] {int(stats.get('avg_latency') or 0)}ms\n"
        f"[bold]Total Cost:[/bold] ${stats.get('total_cost') or 0:.4f}\n"
        f"[bold]Error Rate:[/bold] {stats.get('errors', 0)}/{stats.get('runs', 1)} ({int((stats.get('errors') or 0) / max(stats.get('runs') or 1, 1) * 100)}%)",
        title=f"Stats: {prompt.name}",
        border_style="blue",
    ))

    if runs:
        table = Table(title="Recent Runs", box=box.SIMPLE)
        table.add_column("Model")
        table.add_column("Score")
        table.add_column("Latency")
        table.add_column("Cost")
        table.add_column("Date")
        for r in runs:
            table.add_row(r["model"], str(r.get("score") or "-"),
                          f"{r['latency_ms']}ms", f"${r['cost_usd']:.6f}", r["run_at"][:16])
        console.print(table)


# ── Import / Export ────────────────────────────────────────────────────────────
@app.command("export")
def export_prompts(
    output: str = typer.Argument("prompts.json", help="Output file"),
    format: str = typer.Option("json", "--format", "-f", help="json|jsonl"),
):
    """Export all prompts to a file."""
    count = store.export_all(output, format)
    console.print(f"[green]✓ Exported {count} prompts to {output}[/green]")


@app.command("import")
def import_prompts(path: str = typer.Argument(..., help="File to import (JSON or JSONL)")):
    """Import prompts from a JSON or JSONL file."""
    count = store.import_file(path)
    console.print(f"[green]✓ Imported {count} prompts[/green]")


@app.command("delete")
def delete_prompt(
    identifier: str = typer.Argument(...),
    hard: bool = typer.Option(False, "--hard", help="Permanently delete (cannot undo)"),
    confirm: bool = typer.Option(False, "--yes", "-y"),
):
    """Delete a prompt (soft delete by default)."""
    if not confirm:
        typer.confirm(f"Delete '{identifier}'?", abort=True)
    store.delete(identifier, hard=hard)
    action = "permanently deleted" if hard else "deactivated"
    console.print(f"[green]✓ Prompt {action}[/green]")


@app.command("models")
def list_models():
    """List all supported models and their pricing."""
    table = Table(title="Supported Models", box=box.ROUNDED)
    table.add_column("Model")
    table.add_column("Provider")
    table.add_column("Input $/1M")
    table.add_column("Output $/1M")

    for model, cfg in MODEL_CONFIGS.items():
        table.add_row(model, cfg["provider"], f"${cfg['input_price']}", f"${cfg['output_price']}")
    console.print(table)


if __name__ == "__main__":
    app()
