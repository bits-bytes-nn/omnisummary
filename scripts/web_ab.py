#!/usr/bin/env python3
"""Live A/B of the web-search redesign (`web_search.full_text` + `web_search.story_queries`). Posts nothing.

    OMNISUMMARY_EDITION=<edition> uv run python scripts/web_ab.py [--date YYYY-MM-DD] [--story-queries 4]
    OMNISUMMARY_EDITION=<edition> uv run python scripts/eval_harness.py judge digest webab-cand webab-base --repeats 2

Every other source is collected ONCE; the web search then runs twice on the same day: as configured (base) and with
the page text of each readable result plus story-derived queries (cand). Each arm is ranked and written by the real
pipeline in dry-run (no state written; evidence remarks off in both arms, which keeps the Tavily cost to the web
search itself). Both arms' harness cases share one context, the union of the two pools, so the judge reads every
source either editor saw. The day's numbers append to evals/webab[/<edition>].jsonl: web items at or above the pool
floor, web pool seats beyond the guaranteed slot, the web share of shipped stories, Tavily credits and LLM cost.

Ship criterion (owner, after a week of daily runs): web items at or above the floor rise and the judge ties or wins.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import importlib.util
import json
import logging
import re
import sys
from collections import defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.collectors.web_search import WebSearchCollector  # noqa: E402
from application.digest_pipeline import (  # noqa: E402
    editor_context,
    load_recent_history,
    resolve_digest_window,
    run_collectors_with_health,
)
from entrypoints import bootstrap  # noqa: E402
from shared import Config, SourceType, logger  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_CREDITS = re.compile(r"Search usage stage=\S+ operation=\S+ credits=([0-9.]+)")
_USD = re.compile(r"(?:LLM|Image) usage stage=\S+ .*usd=([0-9.]+)")
_WEB_SCORES = re.compile(r"Source 'web': (\d+) items, (\d+) above")


class _Meter(logging.Handler):
    """Tavily credits, LLM dollars and the ranker's per-source line, per phase of the run."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.phase = "setup"
        self.credits: dict[str, float] = defaultdict(float)
        self.usd: dict[str, float] = defaultdict(float)
        self.web_scored: dict[str, tuple[int, int]] = {}

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if m := _CREDITS.search(message):
            self.credits[self.phase] += float(m.group(1))
        if m := _USD.search(message):
            self.usd[self.phase] += float(m.group(1))
        if m := _WEB_SCORES.search(message):
            self.web_scored[self.phase] = (int(m.group(1)), int(m.group(2)))

    @contextmanager
    def at(self, phase: str):
        previous, self.phase = self.phase, phase
        try:
            yield
        finally:
            self.phase = previous


def _harness():
    spec = importlib.util.spec_from_file_location("eval_harness", ROOT / "scripts" / "eval_harness.py")
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["eval_harness"] = module  # its dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", help="digest date (default: today in the edition's timezone)")
    parser.add_argument("--story-queries", type=int, default=4, help="story-derived queries in the candidate arm")
    args = parser.parse_args()

    harness = _harness()  # before any paid call: a broken import must not waste a run
    config = Config.load()
    config.pipeline.evidence_remarks = False
    models = bootstrap.language_models(config)
    day, reference_time = resolve_digest_window(config, args.date)
    meter = _Meter()
    logger.addHandler(meter)

    others = [
        (name, c)
        for name, c in bootstrap.collectors(config, models, reference_time=reference_time)
        if name != "web_search"
    ]
    with meter.at("shared"):
        shared, _health = await run_collectors_with_health(config, others)
    base_cfg = config.collectors.web_search
    cand_cfg = base_cfg.model_copy(update={"full_text": True, "story_queries": args.story_queries})
    arms: dict[str, list] = {}
    for arm, cfg in (("base", base_cfg), ("cand", cand_cfg)):
        with meter.at(f"{arm}-web"):
            web = WebSearchCollector(cfg, models, domain=config.pipeline.domain, reference_time=reference_time)
            items = await web.collect()
            items += await web.follow_up(shared)
        arms[arm] = copy.deepcopy(shared) + items

    store = bootstrap.state_store(config)
    runs = {}
    for arm, items in arms.items():
        with meter.at(f"{arm}-rank"):
            runs[arm] = await bootstrap.digest_run(config, models, items, day, state_store=store, dry_run=True)

    pools = {arm: (run.ranked_items if run else []) for arm, run in runs.items()}
    union = harness.richest_by_url(
        [r for pool in pools.values() for r in pool], lambda r: r.item.url, lambda r: r.item.text
    )
    sources = "\n\n".join(
        f"[{r.item.title}] {r.item.url}\n{models.truncate_to_tokens(r.item.text, config.pipeline.item_text_max_tokens)}"
        for _, r in sorted(union.items())
    )
    history = load_recent_history(config, bootstrap.memory_store(config), day)
    ran = editor_context(history, [], config.pipeline)
    context = f"CANDIDATES:\n{sources}\n\nRECENT LEADS ON THIS THREADS ACCOUNT:\n" + "\n".join(ran.leads + ran.remarks)
    slot = config.pipeline.source_slots.get(SourceType.WEB.value, 0)
    # A re-run of a date appends a new row and overwrites the case files: the LAST row per date is the one the cases
    # hold, and run_at/commit say which run it was.
    row: dict = {
        "date": day.isoformat(),
        "edition": config.edition or "ai",
        "story_queries": args.story_queries,
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": harness._git("rev-parse", "--short", "HEAD").strip(),
    }
    for arm, run in runs.items():
        digest = run.digest if run else None
        content = digest.content if digest else None
        pool = pools[arm]
        web_urls = {r.item.url for r in pool if r.item.source_type == SourceType.WEB}
        shipped = list(content.items) if content else []
        scored, above = meter.web_scored.get(f"{arm}-rank", (0, 0))
        row[arm] = {
            "web_collected": sum(1 for it in arms[arm] if it.source_type == SourceType.WEB),
            "web_scored": scored,
            "web_at_or_above_floor": above,
            "web_pool_seats": len(web_urls),
            "web_pool_seats_beyond_slot": max(0, len(web_urls) - slot),
            "shipped": len(shipped),
            "web_shipped": sum(1 for it in shipped if it.url in web_urls),
            "tavily_credits": meter.credits[f"{arm}-web"],
            "llm_usd": round(meter.usd[f"{arm}-web"] + meter.usd[f"{arm}-rank"], 4),
        }
        out: dict = {
            "case": day.isoformat(),
            "context": context,
            "artifact": (
                harness._threads_view(content, config, day) if content else (digest.digest_text if digest else "")
            ),
            "evidence": {},
            "editor_content": None,
        }
        label = f"webab-{arm}"
        (harness._case_dir("digest", label) / f"{day.isoformat()}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1)
        )
        # Each arm's manifest records the web config that arm ran with, not the live (base) one.
        arm_config = config.model_copy(
            update={
                "collectors": config.collectors.model_copy(
                    update={"web_search": base_cfg if arm == "base" else cand_cfg}
                )
            }
        )
        harness.write_manifest("digest", label, arm_config, [day.isoformat()])
    row["shared_tavily_credits"] = meter.credits["shared"]
    row["shared_llm_usd"] = round(meter.usd["shared"], 4)
    log = ROOT / "evals" / "webab" / f"{config.edition or 'ai'}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
