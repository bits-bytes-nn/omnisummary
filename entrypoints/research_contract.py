"""The deep-research CLI contract, without the agent: the arguments, the result shape every caller parses, the
exit codes and where a report is saved. Importing it pulls no agent framework, so the Runtime client
(`research_cli.py` without `--local`) runs on the base install."""

from __future__ import annotations

import argparse
import hashlib
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from application.research import THREADS
from shared.config import EDITION_ENV

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "reports"

EXIT_OK, EXIT_FAILED, EXIT_REJECTED = 0, 1, 2
# Writes the Threads thread through a publisher that posts nothing (adapters.threads.ThreadsPreview).
PREVIEW = "threads-preview"


class ArgumentError(ValueError):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # type: ignore[override]
        # argparse would print usage to stderr and exit 2 with nothing on stdout, breaking the
        # one-JSON-object contract; the caller gets a "rejected" result instead.
        raise ArgumentError(message)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    # No -h: argparse prints help to stdout and exits, which is not the one JSON object callers parse.
    parser = _Parser(description="OmniSummary deep research (prints one JSON object)", add_help=False)
    parser.add_argument("topic", help="The AI/ML topic or question to research")
    parser.add_argument(
        "--publish",
        choices=[THREADS, PREVIEW],
        default="",
        help="Also publish a thread to the public Threads account (never happens without this flag); "
        f"'{PREVIEW}' writes the thread and returns it in the JSON without posting anything",
    )
    parser.add_argument(
        "--edition",
        default="",
        help="Which edition's config to research with (config/<edition>.yaml), e.g. 'invest'; default the AI/ML one",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Where the Markdown report is saved (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args(argv)


def report_name(topic: str, timezone: str | None = None) -> str:
    """`<local time>-<topic hash>.md`: in the edition's timezone where a config is loaded, else this machine's."""
    now = datetime.now(ZoneInfo(timezone)) if timezone else datetime.now().astimezone()
    stamp = now.strftime("%Y-%m-%d-%H%M%S")
    return f"{stamp}-{hashlib.sha256(topic.encode('utf-8')).hexdigest()[:8]}.md"


def save_report(markdown: str, topic: str, output_dir: Path, timezone: str | None = None) -> Path:
    path = output_dir / report_name(topic, timezone)
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def empty_result(topic: str) -> dict[str, Any]:
    """The result shape every caller parses, before anything ran."""
    return {
        "status": "failed",
        "topic": topic,
        "title": "",
        "markdown_path": None,
        "markdown": "",
        "sources": [],
        "images": [],
        "threads": None,
        "model": "",
        "stop_reason": "",
        "usage": None,
        "warnings": [],
        "error": None,
    }


def rejected(error: str, topic: str = "") -> tuple[dict[str, Any], int]:
    result = empty_result(topic)
    result.update(status="rejected", error=error)
    return result, EXIT_REJECTED


def with_env_edition(argv: list[str]) -> list[str]:
    """`argv` with `--edition` taken from OMNISUMMARY_EDITION when the caller gave none. The Runtime has no such
    variable, so a client that only set it in its own environment silently read the AI/ML edition. Options end
    at a `--` separator: the flag goes before it, and an `--edition` after it is a positional, not a given flag."""
    edition = os.environ.get(EDITION_ENV, "").strip()
    end = argv.index("--") if "--" in argv else len(argv)
    given = any(a == "--edition" or a.startswith("--edition=") for a in argv[:end])
    return [*argv[:end], "--edition", edition, *argv[end:]] if edition and not given else list(argv)
