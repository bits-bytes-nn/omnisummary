"""When a source-health report is worth an email. An unchanged failure repeated daily buried a new one that had
changed (docs/decisions.md, 2026-12-13). So an email goes out on a TRANSITION — a source newly unhealthy, a
different unhealthy status, a FAILED source failing for a different reason, or a recovery — and once more when the
failure outlives its first day: a one-day blip and an outage that needs a person looked the same, and a six-day
search outage sent one mail (2026-12-23). After that an unchanged failure is logged, with one reminder a week
listing what is still failing. Pure: the caller keeps the state between runs."""

from __future__ import annotations

from collections.abc import Collection
from datetime import date, timedelta

from pydantic import BaseModel, Field

from domain.models import HealthReport, SourceStatus

REMINDER_DAYS = 7


class SourceState(BaseModel):
    status: SourceStatus
    detail: str = ""
    since: date
    # Whether the second-day mail went out. True when absent, so a failure remembered from before is not mailed again.
    persisted: bool = True


class AlertState(BaseModel):
    sources: dict[str, SourceState] = Field(default_factory=dict)
    reminded: date | None = None


class AlertDecision(BaseModel):
    changed: list[str] = Field(default_factory=list)
    recovered: list[str] = Field(default_factory=list)
    persisting: list[str] = Field(default_factory=list)
    ongoing: list[str] = Field(default_factory=list)
    reminder: bool = False
    state: AlertState

    @property
    def email(self) -> bool:
        return bool(self.changed or self.recovered or self.persisting or self.reminder)


def unhealthy(report: HealthReport, watched_empty: list[str] | None) -> dict[str, tuple[SourceStatus, str]]:
    """The report's unhealthy sources: FAILED, STALE, DEGRADED, and EMPTY only for the sources config watches."""
    watched = set(watched_empty or [])
    return {
        s.name: (s.status, s.detail or "")
        for s in report.sources
        if s.status in (SourceStatus.FAILED, SourceStatus.STALE, SourceStatus.DEGRADED)
        or (s.status == SourceStatus.EMPTY and s.name in watched)
    }


def decide(
    previous: AlertState,
    report: HealthReport,
    today: date,
    watched_empty: list[str] | None = None,
    known: Collection[str] | None = None,
    remind: bool = True,
) -> AlertDecision:
    """Compare this run's report with the last one. Only the sources the report covers are judged: a report about
    one input (the availability lookups) says nothing about the collectors. A FAILED source's detail is its
    failure's reason, so a new reason counts as a change; STALE and DEGRADED details carry counts that move every
    day and do not. With `known`, a remembered source outside it (removed from config) is dropped silently. A report on
    one input passes `remind=False`: the weekly reminder belongs to the full report, which sees every source."""
    bad = unhealthy(report, watched_empty)
    sources = {name: s for name, s in previous.sources.items() if known is None or name in known}
    changed: list[str] = []
    recovered: list[str] = []
    persisting: list[str] = []
    for source in report.sources:
        name = source.name
        before = sources.get(name)
        if name in bad:
            status, detail = bad[name]
            same = before is not None and before.status == status
            if same and status == SourceStatus.FAILED and before is not None and before.detail != detail:
                same = False
            if not same:
                changed.append(name)
                sources[name] = SourceState(status=status, detail=detail, since=today, persisted=False)
            elif before is not None:
                second_day = not before.persisted and today > before.since
                if second_day:
                    persisting.append(name)
                sources[name] = before.model_copy(
                    update={"detail": detail, "persisted": before.persisted or second_day}
                )
        elif before is not None:
            recovered.append(name)
            del sources[name]
    ongoing = [name for name in sources if name not in changed]
    due = previous.reminded is None or today - previous.reminded >= timedelta(days=REMINDER_DAYS)
    event = bool(changed or recovered or persisting)
    # A failure still waiting for its second-run mail is not reminded of: the report that covers it sends that one.
    reminder = remind and any(sources[name].persisted for name in ongoing) and not event and due
    sent = event or reminder
    state = AlertState(sources=sources, reminded=today if sent else previous.reminded)
    return AlertDecision(
        changed=changed, recovered=recovered, persisting=persisting, ongoing=ongoing, reminder=reminder, state=state
    )
