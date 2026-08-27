from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.status import Status


class AgentConsole:
    def __init__(self, *, quiet: bool = False) -> None:
        self.console = Console()
        self.quiet = quiet
        self._status: Status | None = None

    def heading(self, text: str) -> None:
        if not self.quiet:
            self.console.print(Panel.fit(text, title="CraftAgent", border_style="cyan"))

    def model_text(self, text: str) -> None:
        if not self.quiet and text:
            self.console.print(text, end="")

    def tool_start(self, name: str, arguments: dict[str, Any]) -> None:
        if not self.quiet:
            rendered = escape(str(arguments))
            self.console.print(f"\n[cyan]→ {escape(name)}[/cyan] [dim]{rendered}[/dim]")

    def tool_end(self, name: str, ok: bool, summary: str) -> None:
        if not self.quiet:
            color = "green" if ok else "red"
            self.console.print(f"[{color}]← {escape(name)}:[/{color}] {escape(summary)}")

    def warning(self, text: str) -> None:
        if not self.quiet:
            self.console.print(f"[yellow]{escape(text)}[/yellow]")

    def error(self, text: str) -> None:
        self.console.print(f"[red]{escape(text)}[/red]")

    def final(self, text: str) -> None:
        self.console.print(Panel(text, title="Result", border_style="green"))
