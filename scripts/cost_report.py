#!/usr/bin/env python3
"""Spend per day, Lambda and stage, read back from the deployed Lambdas' usage log lines (`LLM usage`,
`Image usage`, `Search usage`). Read-only: one CloudWatch Logs Insights query per day of the window
(billed per GB scanned, cents for these log groups).

Cost Explorer cannot answer this: the editions share the tagged inference profiles, and the bill is per
model while several stages share one. Bedrock prices are the global-profile list price; Tavily is
reported in credits because a credit's price depends on the plan.

Usage: uv run python scripts/cost_report.py [--days 7] [--by stage|function]
"""

import argparse
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.aws import available_boto_profile
from shared import Config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
# The Lambdas every deployment has; each edition with a local config/<edition>.yaml adds its digest and visual pair
# (scripts/deploy.py builds them from the same files).
SHARED_FUNCTIONS = ("digest", "visual")


def functions(config_dir: Path = CONFIG_DIR) -> list[str]:
    editions = sorted(
        path.stem for path in config_dir.glob("*.yaml") if path.stem != "config" and not path.stem.endswith("-template")
    )
    return [*SHARED_FUNCTIONS, *(f"{e}-{kind}" for e in editions for kind in ("digest", "visual"))]


# Logs Insights' row cap: a longer window is queried in several pieces rather than silently cut.
ROW_LIMIT = 10000
# The Logs Insights patterns over the emitters' usage lines (adapters/bedrock.py, adapters/openai_images.py,
# adapters/research_backends.py); tests/test_cost_report.py runs them against the real lines.
USAGE_PATTERN = r'(?<s_kind>LLM|Image|Search) usage stage=(?<s_stage>[^ "]+)'
USD_PATTERN = r" usd=(?<s_usd>[0-9.]+)"
CREDITS_PATTERN = r" credits=(?<s_credits>[0-9.]+)"
QUERY = f"""
filter @message like /(LLM|Image|Search) usage stage=/
| parse @message /{USAGE_PATTERN}/
| parse @message /{USD_PATTERN}/
| parse @message /{CREDITS_PATTERN}/
| display @timestamp, @log, s_kind, s_stage, s_usd, s_credits
| limit {{limit}}
"""


Key = tuple[str, str]


def research_log_prefix(project_name: str, stage: str) -> str:
    """The research AgentCore Runtime's log groups (one per endpoint), named after the Runtime."""
    runtime_name = f"{project_name}_{stage}_research".replace("-", "_")  # the stack's agent_runtime_name
    return f"/aws/bedrock-agentcore/runtimes/{runtime_name}"


def groups_existing_by(created: dict[str, int], end_ms: int) -> list[str]:
    """The log groups created before `end_ms` (epoch ms): a younger group would fail the whole day's query."""
    return [name for name, created_ms in created.items() if created_ms < end_ms]


def tally(
    rows: list, *, prefix: str, tz: ZoneInfo, by: str, research_prefix: str = ""
) -> tuple[dict[Key, float], dict[Key, float], dict[Key, int]]:
    """(usd, Tavily credits, unpriced call count) per (local day, function or kind:stage) over the
    query's result rows."""
    usd: dict[Key, float] = defaultdict(float)
    credits: dict[Key, float] = defaultdict(float)
    unpriced: dict[Key, int] = defaultdict(int)
    for row in rows:
        f = {c["field"]: c["value"] for c in row}
        day = datetime.fromisoformat(f["@timestamp"].replace(" ", "T") + "+00:00").astimezone(tz).date().isoformat()
        function = "research" if research_prefix and research_prefix in f["@log"] else f["@log"].rsplit(prefix, 1)[-1]
        key = (day, function if by == "function" else f"{f['s_kind'].lower()}:{f['s_stage']}")
        if "s_credits" in f:
            credits[key] += float(f["s_credits"])
        elif "s_usd" in f:
            usd[key] += float(f["s_usd"])
        else:
            unpriced[key] += 1
    return usd, credits, unpriced


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--by", choices=("stage", "function"), default="function")
    args = parser.parse_args()

    import boto3

    config = Config.load()
    session = boto3.Session(profile_name=available_boto_profile(config.aws.profile), region_name=config.aws.region)
    logs = session.client("logs")
    prefix = f"/aws/lambda/{config.aws.project_name}-{config.aws.stage}-"
    tz = ZoneInfo(config.aws.timezone)
    # Local calendar days, today included up to now, so every printed day is one whole local day.
    today = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    # Group name -> creation time (ms): Logs Insights rejects a query whose range starts before a group existed
    # (MalformedQueryException), so each day queries only the groups that existed by then.
    existing = {
        g["logGroupName"]: g.get("creationTime", 0)
        for g in logs.describe_log_groups(logGroupNamePrefix=prefix)["logGroups"]
    }
    created = {prefix + name: existing[prefix + name] for name in functions() if prefix + name in existing}
    # The deep-research Runtime logs to its own group (not a Lambda); its runs are billed like the digest's.
    research_prefix = research_log_prefix(config.aws.project_name, config.aws.stage)
    created.update(
        {
            g["logGroupName"]: g.get("creationTime", 0)
            for g in logs.describe_log_groups(logGroupNamePrefix=research_prefix)["logGroups"]
            if g["logGroupName"].endswith("-DEFAULT")
        }
    )
    groups = list(created)
    if not groups:
        sys.exit(f"No log groups under {prefix}")
    rows: list = []
    for back in range(args.days):
        day_start = today - timedelta(days=back)
        day_end_ms = int((day_start + timedelta(days=1)).timestamp() * 1000)
        day_groups = groups_existing_by(created, day_end_ms)
        if not day_groups:
            continue
        query_id = logs.start_query(
            logGroupNames=day_groups,
            startTime=int(day_start.timestamp()),
            # endTime is inclusive: stop a second short of the next day's start.
            endTime=int((day_start + timedelta(days=1)).timestamp()) - 1,
            queryString=QUERY.format(limit=ROW_LIMIT),
        )["queryId"]
        while (result := logs.get_query_results(queryId=query_id))["status"] in ("Scheduled", "Running"):
            time.sleep(1)
        if result["status"] != "Complete":
            sys.exit(f"Logs Insights query ended {result['status']}")
        if len(result["results"]) >= ROW_LIMIT:
            sys.exit(f"{day_start:%Y-%m-%d} hit the {ROW_LIMIT}-row cap; totals would be low")
        rows += result["results"]

    usd, credits, unpriced = tally(rows, prefix=prefix, tz=tz, by=args.by, research_prefix=research_prefix)
    keys = sorted(set(usd) | set(credits) | set(unpriced))
    total: dict[str, float] = defaultdict(float)
    for day, name in keys:
        note = f"  ({unpriced[(day, name)]} unpriced calls)" if unpriced[(day, name)] else ""
        tavily = f"  tavily {credits[(day, name)]:.0f} credits" if credits[(day, name)] else ""
        print(f"{day}  {name:28} ${usd[(day, name)]:8.3f}{tavily}{note}")
        total[day] += usd[(day, name)]
    print()
    for day, amount in sorted(total.items()):
        print(f"{day}  {'total (Bedrock + OpenAI)':28} ${amount:8.3f}")
    print(f"\n{args.days} days: ${sum(total.values()):.2f}; Tavily {sum(credits.values()):.0f} credits")


if __name__ == "__main__":
    main()
