"""
Automation MCP Server.

Handles approved output actions:
  - save_report  → writes markdown to workspace/reports/
  - create_ticket → writes JSON to workspace/tickets/

Uses FastMCP lifespan to create directories at startup (not at import time).
"""

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone

from fastmcp import FastMCP
from pydantic import BaseModel, Field
import config

REPORT_DIR = config.WORKSPACE_DIR / "reports"
TICKET_DIR = config.WORKSPACE_DIR / "tickets"


@asynccontextmanager
async def lifespan(server):
    """Create output directories once at server startup."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TICKET_DIR.mkdir(parents=True, exist_ok=True)
    yield


mcp = FastMCP("automation-server", lifespan=lifespan)
app = mcp.http_app()  # ASGI app: uvicorn mcp_servers.automation_server:app


def _safe_name(task_id: str) -> str:
    """Turn a task ID into a filename that cannot leave the workspace on any OS."""
    name = re.sub(r"[^\w.\- ]", "_", re.split(r"[/\\]", task_id)[-1]).strip(". ")
    if not name:
        raise ValueError(f"Task ID {task_id!r} cannot be used as a filename.")
    return name


def _create_unique(directory: Path, stem: str, suffix: str) -> Path:
    """Atomically create an empty file named stem[-N]suffix that did not exist."""
    n = 1
    while True:
        path = directory / f"{stem}{'' if n == 1 else f'-{n}'}{suffix}"
        try:
            path.touch(exist_ok=False)
            return path
        except FileExistsError:
            n += 1


# ── Response models ───────────────────────────────────────────

class SaveReportResult(BaseModel):
    success: bool
    path: str

class CreateTicketResult(BaseModel):
    success: bool
    ticket_id: str
    path: str


# ── Tools ─────────────────────────────────────────────────────

@mcp.tool()
def save_report(
    task_id: str = Field(description="Investigation task ID used as the filename"),
    report_markdown: str = Field(description="Full investigation report in Markdown format"),
) -> SaveReportResult:
    """Save a markdown investigation report to workspace/reports/<task_id>.md."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_name(task_id)
    path = REPORT_DIR / f"{safe_name}.md"

    # Backup if exists. A failed backup must stop the save, not lose the old report.
    if path.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        path.replace(_create_unique(REPORT_DIR, f"{safe_name}_backup_{timestamp}", ".md"))

    path.write_text(report_markdown, encoding="utf-8")
    return SaveReportResult(success=True, path=str(path))


@mcp.tool()
def create_ticket(
    title: str = Field(description="Short title for the engineering ticket"),
    body: str = Field(description="Full investigation summary or follow-up description"),
    metadata: dict = Field(default_factory=dict, description="Additional key/value metadata (task_id, next_steps, etc.)"),
) -> CreateTicketResult:
    """Create an engineering follow-up ticket and persist it to workspace/tickets/."""
    TICKET_DIR.mkdir(parents=True, exist_ok=True)
    path = _create_unique(TICKET_DIR, f"ENG-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}", ".json")
    ticket_id = path.stem
    payload = {
        "ticket_id": ticket_id,
        "title": title,
        "body": body,
        "metadata": metadata,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return CreateTicketResult(success=True, ticket_id=ticket_id, path=str(path))
