"""Whether the scheduled runs no error alarm sees still happen: the Threads token refresh (a disabled rule lets the
token die at day 60 without one failed invoke) and each edition's digest run (a weekly run that never starts emits
no error, and its EmptyDigest alarm reads missing data as not breaching). CloudWatch cannot say "nothing for N days"
past 7 days (period x evaluations is capped there, and a weekly cadence sits on that edge), so the AI/ML digest
Lambda, which runs every day, checks what each run leaves behind: the refresh's heartbeat object and the
edition's newest digest snapshot (docs/decisions.md, 2026-12-15).

A missing record counts as made on the day the check first looked for it: the first deploy, and an edition added
later, get the same grace as a run that just happened, and a record that never appears is reported once that
grace is over."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from application.ports import MemoryStore, StateStore
from domain.alerting import AlertState
from domain.models import HealthReport, SourceHealth, SourceStatus
from shared.naming import THREADS_REFRESH_HEARTBEAT

TOKEN_REFRESH_CHECK = "threads_token_refresh"


def digest_check(edition: str) -> str:
    return f"{edition or 'ai'}_digest_run"


class RunHealthState(BaseModel):
    alerts: AlertState = Field(default_factory=AlertState)
    # The day the check first looked for each record: a missing one counts as made then.
    watching: dict[str, date] = Field(default_factory=dict)


@dataclass(frozen=True)
class Expectation:
    name: str
    last: date | None
    max_age_days: int
    what: str


def judge(
    expectations: list[Expectation], state: RunHealthState, today: date, known: Collection[str]
) -> tuple[HealthReport, dict[str, date]]:
    """A STALE entry for each record older than its allowed age, an OK one otherwise, and the `watching` map to keep:
    every name in `known` (the checks that could not run this time keep theirs), each first seen today if new."""
    watching = {name: since for name, since in state.watching.items() if name in known}
    sources: list[SourceHealth] = []
    for expected in expectations:
        since = watching.setdefault(expected.name, today)
        age = (today - (expected.last or since)).days
        if age <= expected.max_age_days:
            sources.append(SourceHealth(name=expected.name, status=SourceStatus.OK))
            continue
        if expected.last:
            detail = f"last {expected.what} on {expected.last.isoformat()}, {age} days ago"
        else:
            detail = f"no {expected.what} in the last {age} days (the check began on {since.isoformat()})"
        detail += f" (allowed: {expected.max_age_days} days)"
        sources.append(SourceHealth(name=expected.name, status=SourceStatus.STALE, detail=detail))
    return HealthReport(sources=sources), watching


def last_token_refresh(store: StateStore, timezone: str) -> date | None:
    """The local date of the last successful token refresh (its heartbeat), or None when none was recorded. Raises
    StateReadError when the store could not be read."""
    data = store.read_json(THREADS_REFRESH_HEARTBEAT)
    stamp = data.get("refreshed_at") if isinstance(data, dict) else None
    try:
        return datetime.fromisoformat(str(stamp)).astimezone(ZoneInfo(timezone)).date() if stamp else None
    except ValueError:
        return None


def last_digest_run(memory: MemoryStore, today: date, max_age_days: int) -> date | None:
    """The newest date within `max_age_days` of today with a stored snapshot, or None. A run that ends with no stories
    stores no snapshot, so it reads as a run that did not happen (the EmptyDigest alarm names that case first). Raises MemoryReadError when a date could not be read.
    """
    for offset in range(max_age_days + 1):
        day = today - timedelta(days=offset)
        if memory.get_raw(day.isoformat()):
            return day
    return None
