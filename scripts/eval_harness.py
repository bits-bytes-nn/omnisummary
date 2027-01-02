#!/usr/bin/env python3
"""Blind A/B evaluation of the digest, the AWS news, the daily comic and the research report and thread. Nothing is
published.

    eval_harness.py digest <label> <date> [<date> ...]   # the digest re-written from a stored day's candidate pool
    eval_harness.py rank-digest <label> <date> [...]     # the same day re-ranked from its stored items, then written
    eval_harness.py remarks <source> <label>             # only the evidence step replayed on another arm's drafts
    eval_harness.py visual <label> <date> [<date> ...]   # editor plan + art-director brief per stored day (no image)
    eval_harness.py render <label> <date> [<date> ...]   # the same, rendered: <day>.png, what the comic judge reads
    eval_harness.py research <label> <topic> [...]       # research run with a Threads PREVIEW (posts nothing)
    eval_harness.py judge <type> <label_a> <label_b> [--control <label>] [--repeats N] [--holdout d,d] [--final]

`judge` types: digest, aws, visual (on the rendered images), research (the report, against the cited pages) and
research_thread. Rubrics, weights and guards live in scripts/eval_rubrics.yaml (owner-approved). Every case is judged
in both orders; a case's verdict is the guard vetoes, then the mean weighted difference (a tie under the rubric's
tie_below); the result is WIN/LOSS only with sign-test p <= 0.1, a case-level 95% interval excluding zero and, with
--control, an effect larger than the base against its own re-render. Runs land in evals/<kind>[/<edition>]/<label>/
with a manifest.json (commit, diff, effective config, prompt hashes, models). Generate the baseline BEFORE changing a
prompt and the candidate after, on the same cases; hold some days out (--holdout) and judge them once (--final).
Cost: a digest or visual case is two Sonnet calls (cents), a render about $0.07, a research case about $1.5; a judged
digest pair is about $0.25 per order, a comic pair about $0.06.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, create_model

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from application.daily_visual import recent_comics  # noqa: E402
from domain.digest_snapshot import DigestSnapshot  # noqa: E402
from domain.formatting import published_utc  # noqa: E402
from entrypoints import bootstrap  # noqa: E402
from shared import Config, ModelStage, logger  # noqa: E402
from shared.config import local_editions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "evals"
RUBRICS_FILE = Path(__file__).with_name("eval_rubrics.yaml")
# Where each judged output type's cases live: the AWS edition replays digests, a research case holds the report
# and its Threads thread.
TYPE_DIR = {
    "digest": "digest",
    "aws": "digest",
    "visual": "visual",
    "research": "research",
    "research_thread": "research",
}
BOOTSTRAP_SAMPLES = 10_000
# A result is called only when the sign test is below this and the case-level interval excludes zero.
SIGNIFICANCE = 0.1


@dataclass(frozen=True)
class Rubric:
    """One output type's judging rules, from eval_rubrics.yaml: weighted criteria (weights sum to 1), guards that
    veto, and the tie band on the weighted difference."""

    type: str
    version: str
    sha: str
    preamble: str
    weights: dict[str, float]
    criteria: dict[str, str]
    guards: dict[str, str]
    tie_below: float
    images: bool = False
    checklist: str = ""


@functools.cache
def _rubric_data() -> tuple[dict, str]:
    raw = RUBRICS_FILE.read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()[:12]


def rubric(output_type: str, edition: str = "") -> Rubric:
    data, sha = _rubric_data()
    spec = data["types"][output_type]
    weights = {name: float(w) for name, w in spec["weights"].items()}
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"rubric '{output_type}' weights sum to {sum(weights.values())}, not 1")
    criteria = {name: (spec.get("criteria") or {}).get(name) or data["criteria"].get(name) for name in weights}
    missing = [name for name, text in criteria.items() if not text]
    if missing:
        raise ValueError(f"rubric '{output_type}' has no text for {missing}")
    # no_advice is the investing edition's rule; elsewhere it would only add a guard nothing can fail.
    names = [g for g in spec["guards"] if g != "no_advice" or edition == "invest"]
    guards = {g: (spec.get("guards_text") or {}).get(g) or data["guards"][g] for g in names}
    return Rubric(
        type=output_type,
        version=str(data["version"]),
        sha=sha,
        preamble=data["preamble"],
        weights=weights,
        criteria={k: v.strip() for k, v in criteria.items()},
        guards={k: v.strip() for k, v in guards.items()},
        tie_below=float(data["tie_below"]),
        images=bool(spec.get("images")),
        checklist=(spec.get("checklist") or "").strip(),
    )


def verdict_model(r: Rubric) -> type[BaseModel]:
    """The judge's answer as a json_schema: an answer outside it raises instead of being guessed at."""
    guard = create_model("GuardVerdict", verdict=(Literal["PASS", "MINOR", "FAIL"], ...), evidence=(str, ...))
    guards = create_model("Guards", **dict.fromkeys(r.guards, (guard, ...)))  # type: ignore[call-overload]
    score = Literal[1, 2, 3, 4, 5]
    scores = create_model("Scores", **dict.fromkeys(r.weights, (score, ...)))  # type: ignore[call-overload]
    fields: dict = {
        "guards_1": (guards, ...),
        "guards_2": (guards, ...),
        "scores_1": (scores, ...),
        "scores_2": (scores, ...),
        "winner": (Literal[0, 1, 2], ...),
        "reason": (str, ...),
    }
    if r.images:
        for n in (1, 2):
            fields[f"defects_{n}"] = (list[str], ...)
            fields[f"garbled_{n}"] = (list[str], ...)
            fields[f"figures_{n}"] = (int, ...)
    return create_model("Verdict", **fields)


def rubric_text(r: Rubric) -> str:
    guards = "\n".join(f"- GUARD {name}: {text}" for name, text in r.guards.items())
    criteria = "\n".join(f"- CRITERION {name} (1-5): {text}" for name, text in r.criteria.items())
    extra = (
        f"\n\nIMAGE CHECKLIST (do it for every panel before scoring):\n{r.checklist}\n"
        "Also, outside the verdict: list each defect you found per image (defects_n), the Korean words misspelled or "
        "meaningless as rendered (garbled_n), and the count of numeric figures shown anywhere (figures_n)."
        if r.images
        else ""
    )
    return f"{guards}\n\n{criteria}{extra}"


# --- scoring: pure functions, so the verdict math is tested without a model ---


def weighted_score(scores: dict[str, int], weights: dict[str, float]) -> float:
    return round(sum(weights[name] * int(scores[name]) for name in weights), 4)


def guard_fails(guards: dict[str, dict]) -> list[str]:
    return sorted(name for name, g in guards.items() if g["verdict"] == "FAIL")


def decide(diff: float, fail_a: bool, fail_b: bool, tie_below: float) -> str:
    """'a', 'b' or 'tie' from the weighted difference (a - b) and the guard vetoes: a guard FAIL on one side loses
    whatever the scores; on both sides nothing is decided."""
    if fail_a != fail_b:
        return "b" if fail_a else "a"
    if fail_a:
        return "tie"
    if abs(diff) < tie_below:
        return "tie"
    return "a" if diff > 0 else "b"


def case_result(calls: list[dict], tie_below: float) -> dict:
    """One case over its calls (both orders, every repeat): the mean weighted difference, a guard FAIL on a side
    when any call flags it, and whether the two orders' call-level winners disagree."""
    diffs = [c["weighted"]["a"] - c["weighted"]["b"] for c in calls]
    diff = round(sum(diffs) / len(diffs), 4)
    fail_a = any(c["fails"]["a"] for c in calls)
    fail_b = any(c["fails"]["b"] for c in calls)
    by_order: dict[str, list[dict]] = {}
    for c in calls:
        by_order.setdefault(c["order"], []).append(c)
    order_outcomes = {
        decide(
            sum(c["weighted"]["a"] - c["weighted"]["b"] for c in group) / len(group),
            any(c["fails"]["a"] for c in group),
            any(c["fails"]["b"] for c in group),
            tie_below,
        )
        for group in by_order.values()
    }
    split = len(order_outcomes) > 1
    return {
        "winner": decide(diff, fail_a, fail_b, tie_below),
        "diff": diff,
        "fail_a": fail_a,
        "fail_b": fail_b,
        "split": split,
    }


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial p for wins vs losses (ties left out)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_ci(values: list[float], samples: int = BOOTSTRAP_SAMPLES, seed: int = 0) -> tuple[float, float]:
    """Case-level percentile 95% interval of the mean (deterministic for a given seed)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples))
    return (round(means[int(0.025 * samples)], 4), round(means[int(0.975 * samples) - 1], 4))


def summarize(cases: dict[str, dict], label_a: str, label_b: str) -> dict:
    results = list(cases.values())
    wins = sum(r["winner"] == "a" for r in results)
    losses = sum(r["winner"] == "b" for r in results)
    diffs = [r["diff"] for r in results]
    return {
        "cases": len(results),
        "wins": {label_a: wins, label_b: losses, "tie": len(results) - wins - losses},
        "split_orders": sum(r["split"] for r in results),
        "mean_diff": round(sum(diffs) / len(diffs), 4) if diffs else 0.0,
        "ci95": bootstrap_ci(diffs),
        "sign_p": round(sign_test(wins, losses), 4),
        "guard_fail_cases": {label_a: sum(r["fail_a"] for r in results), label_b: sum(r["fail_b"] for r in results)},
    }


def conclude(summary: dict, label_a: str, label_b: str, control: dict | None = None) -> str:
    """WIN / LOSS for label_a against label_b, VETOED when label_a fails guards on more cases, else INCONCLUSIVE:
    the sign test above SIGNIFICANCE, an interval that includes zero, or an effect no larger than what re-rendering
    the base alone produced (the control)."""
    fails = summary["guard_fail_cases"]
    if fails[label_a] > fails[label_b]:
        return "VETOED"
    lo, hi = summary["ci95"]
    if summary["sign_p"] > SIGNIFICANCE or lo <= 0 <= hi:
        return "INCONCLUSIVE"
    if control is not None and abs(summary["mean_diff"]) <= abs(control["mean_diff"]):
        return "INCONCLUSIVE"
    return "WIN" if summary["mean_diff"] > 0 else "LOSS"


def criterion_diffs(calls: list[dict], weights: dict[str, float]) -> dict[str, float]:
    if not calls:
        return {}
    return {
        name: round(sum(c["scores"]["a"][name] - c["scores"]["b"][name] for c in calls) / len(calls), 3)
        for name in weights
    }


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- provenance: what made an arm, written next to its cases ---


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT.parent).stdout


def write_manifest(kind: str, label: str, config: Config, cases: list[str]) -> Path:
    """manifest.json (+ git.diff, prompts.txt) in the arm's folder: the commit and uncommitted diff, the effective
    pipeline/models/collectors config (config/*.yaml is gitignored, so the commit alone cannot restore it), the
    prompt templates with their hashes, the stage models and the cases written. A rerun merges its cases in."""
    from application import prompts as prompt_module
    from application.prompts.prompts import BasePrompt

    folder = _case_dir(kind, label)
    diff = _git("diff", "HEAD")
    if diff:
        (folder / "git.diff").write_text(diff)
    templates = {
        name: f"{obj.system_prompt_template}\n----\n{obj.human_prompt_template}"
        for name in sorted(prompt_module.__all__)
        if isinstance(obj := getattr(prompt_module, name), type)
        and issubclass(obj, BasePrompt)
        and hasattr(obj, "system_prompt_template")
    }
    (folder / "prompts.txt").write_text("\n\n".join(f"## {n}\n{t}" for n, t in templates.items()))
    path = folder / "manifest.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    manifest = {
        "label": label,
        "kind": kind,
        "edition": config.edition,
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD").strip(),
        "dirty": bool(diff),
        "diff_sha": _sha(diff)[:12] if diff else "",
        "harness_sha": _sha(Path(__file__).read_text())[:12],
        "prompt_shas": {n: _sha(t)[:12] for n, t in templates.items()},
        "models": {stage.value: config.models.for_stage(stage) for stage in ModelStage},
        "image_model": config.models.image,
        "config": {
            "pipeline": config.pipeline.model_dump(mode="json"),
            "collectors": config.collectors.model_dump(mode="json"),
        },
        "cases": sorted(set(previous.get("cases", [])) | set(cases)),
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    return path


def _other_editions(config: Config) -> list[str]:
    """Every other edition with a config in config/ ("" is the AI/ML one): what shares the account."""
    return sorted(e for e in ["", *local_editions(ROOT.parent / "config")] if e != config.edition)


def _posted_before(snapshots: list[DigestSnapshot], replayed: DigestSnapshot) -> list[DigestSnapshot]:
    """The other editions' snapshots the replayed run could have seen: written before it. Another edition's
    digest for the same date that ran later in the day was not there yet."""
    if replayed.digest is None:
        return snapshots
    cutoff = replayed.digest.generated_at
    return [s for s in snapshots if s.digest is None or s.digest.generated_at <= cutoff]


@functools.cache
def _edition() -> str:
    return Config.load().edition


def _case_dir(kind: str, label: str) -> Path:
    """evals/<kind>[/<edition>]/<label>: the editions replay the same dates, so a shared label would
    overwrite one edition's cases with the other's."""
    edition = _edition()
    path = ROOT / kind / edition / label if edition else ROOT / kind / label
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(text: str) -> str:
    return re.sub(r"\W+", "-", text).strip("-")[:40] + "-" + hashlib.sha256(text.encode()).hexdigest()[:6]


def richest_by_url(entries: list, url_of, text_of) -> dict:
    """One entry per URL, the one with the most text. Two arms can hold different copies of one candidate: the pool
    fills a primary research note with its PDF only in the arm whose pool made it primary, and keeping the other copy
    showed the judge a summary, so facts the writer took from the PDF read as invented (investing web A/B 12-15/17/18:
    the base arm marked fidelity FAIL on 11 calls for figures that are in the note's PDF)."""
    out: dict = {}
    for entry in entries:
        key = url_of(entry)
        if key not in out or len(text_of(entry) or "") > len(text_of(out[key]) or ""):
            out[key] = entry
    return out


def _digest_context(sources: list[dict], account: list[str], trends: str = "", day: str = "") -> str:
    """Everything the editor could draw a fact from. Without the trend notes, two true figures from earlier digests
    read as invented (investing 2026-12-17 and 12-22, 2027-01-03)."""
    return (
        (f"DIGEST DATE: {day}\n\n" if day else "")
        + "CANDIDATES:\n"
        + "\n\n".join(
            f"[{s['title']}] {s['url']}\n"
            + (f"Published: {s['published']}\n" if s.get("published") else "")
            + str(s["text"])
            for s in sources
        )
        + (f"\n\nONGOING TRENDS FROM EARLIER DIGESTS (the editor may cite them):\n{trends}" if trends else "")
        + "\n\nRECENT LEADS ON THIS THREADS ACCOUNT:\n"
        + "\n".join(account)
    )


def _write_digest_case(
    label: str,
    day: str,
    config: Config,
    models,
    pool: list,
    result,
    history,
    snapshot,
    *,
    trends: str,
    reranked: bool = False,
) -> None:
    """One replayed day as the judge reads it: the candidates the editor saw, what the whole account ran, the
    rendered Threads posts, and the pool and stories a measurement can count."""
    from application.digest_pipeline import editor_context, sibling_snapshots

    today = date.fromisoformat(day)
    # The judge always sees what the whole Threads account ran, the other editions included, whatever
    # the arm under test was given.
    ran = editor_context(
        history,
        _posted_before(
            sibling_snapshots(
                lambda: [bootstrap.memory_store(config, edition=e) for e in _other_editions(config)], today
            ),
            snapshot,
        ),
        config.pipeline,
    )
    account = ran.leads + ran.remarks
    # The editor's own view of each source (its token cap), not a shorter cut: at 1,500 characters the
    # judge marked figures from further down the source as invented (2026-11-06: Evercore's 7,750 and
    # Hana's 중립 sat at characters 1,981 and 2,297).
    sources = [
        {
            "title": r.item.title,
            "url": r.item.url,
            "published": published_utc(r.item),
            "text": models.truncate_to_tokens(r.item.text, config.pipeline.item_text_max_tokens),
        }
        for r in pool
    ]
    out = {
        "case": day,
        "context": _digest_context(sources, account, trends, day),
        # What readers see: the rendered Threads root and replies (the label, the root's story list, the
        # 500-character fit), not the plain digest text a judge once read without them.
        "artifact": _threads_view(result.content, config, today) if result.content else result.digest_text,
        "evidence": result.evidence,
        # For `remarks`: the editor's draft before the evidence step and the URLs of the candidates it came from.
        "editor_content": result.editor_content.model_dump(mode="json") if result.editor_content else None,
        # For a judge of two ranking replays, whose pools differ by design: the candidates are merged from both.
        "reranked": reranked,
        "sources": sources,
        "account": account,
        "trends": trends,
        "pool": [
            {"url": r.item.url, "title": r.item.title, "source": r.item.source_type.value, "score": r.score}
            for r in pool
        ],
        "stories": [
            {"title": it.title, "url": it.url, "body": it.body}
            for it in (result.content.items if result.content else [])
        ],
    }
    (_case_dir("digest", label) / f"{day}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


async def _digest(label: str, dates: list[str], with_evidence: bool | None = None) -> None:
    from application.digest_pipeline import (
        POOLS_PREFIX,
        editor_context,
        load_recent_history,
        sibling_snapshots,
        write_digest,
    )
    from application.trend_tracker import TrendTracker
    from domain.models import RankedItem

    config = Config.load()
    models = bootstrap.language_models(config)
    memory = bootstrap.memory_store(config)
    store = bootstrap.state_store(config)
    written: list[str] = []
    for day in dates:
        snapshot = memory.get_digest(day)
        if snapshot is None:
            logger.warning("No snapshot for %s; skipped", day)
            continue
        # The pool as production's editor read it; days before it was kept replay the snapshot's, whose
        # items are cut to a share of the AgentCore event limit.
        stored = store.read_json(f"{POOLS_PREFIX}{day}.json")
        pool = [RankedItem.model_validate(r) for r in stored] if stored else snapshot.ranked_items
        if not stored:
            logger.warning("%s has no stored pool; replaying the snapshot's shortened items", day)
        today = date.fromisoformat(day)
        # The same inputs a real run on that date had: the earlier snapshots and the trends before it. A store that
        # cannot be read raises: a replay without them is a different input from the run it stands for.
        history = load_recent_history(config, memory, today)
        trends = TrendTracker(config.pipeline, models, bootstrap.state_store(config)).get_trends_context(today=today)
        sibling = _posted_before(sibling_snapshots(lambda: bootstrap.sibling_memory_stores(config), today), snapshot)
        recent = editor_context(history, sibling, config.pipeline)
        # Searched today, not on the replayed date: a result published since then can reach the evidence.
        result = await write_digest(
            config.pipeline,
            models,
            pool,
            recent,
            trends_context=trends,
            today=today,
            # The deployed config decides unless the arm overrides it, so a replay matches production by default.
            research=(
                bootstrap.research_sources(config)
                if (config.pipeline.evidence_remarks if with_evidence is None else with_evidence)
                else None
            ),
        )
        _write_digest_case(label, day, config, models, pool, result, history, snapshot, trends=trends)
        written.append(day)
        logger.info("digest %s %s: %d stories", label, day, len(result.content.items) if result.content else 0)
    write_manifest("digest", label, config, written)


def _stored_paid(paid: set[str]):
    """A paid check answering what the replayed day's run found."""

    async def check(urls: list[str]) -> set[str]:
        return {u for u in urls if u in paid}

    return check


async def _unmark_primary(items: list, note_text) -> None:
    """Undo what require_primary did to a stored day's items: days stored before the texts were kept ahead of the
    pool carry the primary flag and the note's PDF text the replay's own require_primary adds again."""
    for item in items:
        if not item.primary:
            continue
        item.primary = False
        note = await note_text(item)
        suffix = f"\n\n{note}"
        if note and item.text.endswith(suffix):
            item.text = item.text[: -len(suffix)]


async def _rank_digest(label: str, dates: list[str], with_evidence: bool | None = None) -> None:
    """Replay a stored day from its aggregated items (scored_texts/) through the digest Lambda's path after
    collection: ranking, story groups, the pool fill, the primary stories, then the editor with the same history
    `digest` reads. The paid check answers what the day's run found (scored_items/), so no page is fetched."""
    import gzip

    from application.digest_pipeline import (
        SCORED_ITEMS_PREFIX,
        build_pool,
        load_recent_history,
        sibling_snapshots,
        write_digest,
    )
    from application.trend_tracker import TrendTracker
    from domain.models import CollectedItem
    from shared.naming import SCORED_TEXTS_PREFIX

    config = Config.load()
    models = bootstrap.language_models(config)
    memory = bootstrap.memory_store(config)
    store = bootstrap.state_store(config)
    note_text = bootstrap.note_text(config)
    written: list[str] = []
    for day in dates:
        snapshot = memory.get_digest(day)
        raw = store.read_bytes(f"{SCORED_TEXTS_PREFIX}{day}.json.gz")
        if snapshot is None or raw is None:
            logger.warning("%s has no %s; skipped", day, "snapshot" if snapshot is None else "stored item texts")
            continue
        items = [CollectedItem.model_validate(i) for i in json.loads(gzip.decompress(raw))]
        await _unmark_primary(items, note_text)
        paid = {r["url"] for r in store.read_json(f"{SCORED_ITEMS_PREFIX}{day}.json", []) if r.get("paid")}

        today = date.fromisoformat(day)
        history = load_recent_history(config, memory, today)
        sibling = _posted_before(sibling_snapshots(lambda: bootstrap.sibling_memory_stores(config), today), snapshot)
        pool = await build_pool(
            config,
            models,
            items,
            history,
            sibling,
            today,
            paid_check=_stored_paid(paid),
            note_text=note_text,
            availability=bootstrap.availability_facts(config),
        )
        if not pool.ranked_items:
            logger.warning("%s: no candidate passed ranking; skipped", day)
            continue
        trends = TrendTracker(config.pipeline, models, store).get_trends_context(today=today)
        result = await write_digest(
            config.pipeline,
            models,
            pool.ranked_items,
            pool.recent,
            trends_context=trends,
            today=today,
            research=(
                bootstrap.research_sources(config)
                if (config.pipeline.evidence_remarks if with_evidence is None else with_evidence)
                else None
            ),
        )
        _write_digest_case(
            label, day, config, models, pool.ranked_items, result, history, snapshot, trends=trends, reranked=True
        )
        written.append(day)
        logger.info(
            "rank-digest %s %s: %d items -> pool %d -> %d stories",
            label,
            day,
            len(items),
            len(pool.ranked_items),
            len(result.content.items) if result.content else 0,
        )
    write_manifest("digest", label, config, written)


def _threads_view(content, config: Config, day: date) -> str:
    from domain.renderers import render_threads_posts, root_title

    root, replies = render_threads_posts(
        content,
        config.pipeline.threads_footer,
        config.pipeline.implication_label,
        root_title(config.pipeline.threads_root_title, day, config.aws.days_between_runs),
        config.pipeline.threads_source_line,
    )
    return "\n\n".join([f"ROOT POST:\n{root}", *(f"REPLY {i}:\n{r}" for i, r in enumerate(replies, 1))])


async def _remarks(source: str, label: str) -> None:
    """Replay ONLY the evidence step on another arm's stored editor draft and evidence: the story choice, lead,
    bodies and search results stay fixed, so a judge compares remarks rather than two whole regenerated digests."""
    from application.digest_generator import DigestGenerator
    from application.digest_pipeline import POOLS_PREFIX, load_recent_history, recent_remarks
    from domain.aggregator import normalize_url
    from domain.models import DigestContent, RankedItem

    config = Config.load()
    models = bootstrap.language_models(config)
    store = bootstrap.state_store(config)
    memory = bootstrap.memory_store(config)
    written: list[str] = []
    for path in sorted(_case_dir("digest", source).glob("*.json")):
        if path.name == "manifest.json":
            continue
        case = json.loads(path.read_text())
        if not case.get("editor_content"):
            logger.warning("%s has no editor draft (generated before `remarks` existed); skipped", path.name)
            continue
        content = DigestContent.model_validate(case["editor_content"])
        stored = store.read_json(f"{POOLS_PREFIX}{case['case']}.json") or []
        pool = {normalize_url(r.item.url): r.item for r in (RankedItem.model_validate(x) for x in stored)}
        if any(normalize_url(item.url) not in pool for item in content.items):
            logger.warning("%s: a drafted story is not in the stored pool; skipped", path.name)
            continue
        sources = [pool[normalize_url(item.url)] for item in content.items]
        generator = DigestGenerator(config.pipeline, models)
        # The same recent views production's evidence step reads for that day.
        history = load_recent_history(config, memory, date.fromisoformat(case["case"]))
        remarks = recent_remarks(history.titles, config.pipeline)
        await generator._argue_from_evidence(content, sources, case.get("evidence") or {}, remarks)
        out = {**case, "artifact": _threads_view(content, config, date.fromisoformat(case["case"]))}
        (_case_dir("digest", label) / path.name).write_text(json.dumps(out, ensure_ascii=False, indent=1))
        written.append(case["case"])
        logger.info("remarks %s from %s %s", label, source, case["case"])
    write_manifest("digest", label, config, written)


async def _visual(label: str, dates: list[str]) -> None:
    config = Config.load()
    maker = bootstrap.daily_visual_maker(config)
    log = recent_comics(maker.comic_log.entries() if maker.comic_log else [])
    written: list[str] = []
    for day in dates:
        snapshot = bootstrap.memory_store(config).get_digest(day)
        if snapshot is None:
            logger.warning("No snapshot for %s; skipped", day)
            continue
        recent = [e for e in log if e.date < day][-config.pipeline.recent_leads_window :]
        if len(recent) < config.pipeline.recent_leads_window:
            # The deployed log keeps only the last few comics, so an older day replays with fewer of them
            # than its real run had.
            logger.warning(
                "%s replays with %d recent comic(s), not %d", day, len(recent), config.pipeline.recent_leads_window
            )
        try:
            plan, instruction, source = await maker._compose(
                snapshot.ranked_items, snapshot.content, date.fromisoformat(day), recent_comics=recent
            )
            brief = await maker.generator.brief(instruction, source) if instruction else None
        except Exception as e:
            # One unusable answer must not end the run: the other days' cases are still comparable.
            logger.warning("visual %s %s failed (%s); skipped", label, day, e)
            continue
        out = {
            "case": day,
            "context": f"HEADLINE ARTICLE:\n{source}\n\nRECENT COMICS:\n{json.dumps([e.model_dump() for e in recent], ensure_ascii=False)}",
            "artifact": json.dumps(
                {"plan": plan.model_dump(), "brief": brief.model_dump() if brief else None},
                ensure_ascii=False,
                indent=1,
            ),
        }
        (_case_dir("visual", label) / f"{day}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        written.append(day)
        logger.info("visual %s %s: %s", label, day, brief.title if brief else "(skipped by the editor)")
    write_manifest("visual", label, config, written)


def _research(label: str, topics: list[str]) -> None:
    written: list[str] = []
    for topic in topics:
        with_tmp = _case_dir("research", label) / "reports"
        proc = subprocess.run(
            # --local: an eval measures the code in this checkout, not the deployed Runtime.
            [
                sys.executable,
                "research_cli.py",
                "--local",
                topic,
                "--publish",
                "threads-preview",
                "--output-dir",
                str(with_tmp),
            ],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        if proc.returncode != 0:
            logger.warning("research %s '%s' exited %d: %s", label, topic, proc.returncode, proc.stderr[-2000:])
        try:
            result = json.loads(proc.stdout)
        except json.JSONDecodeError:
            # A crash before the CLI's one JSON object leaves nothing to judge: the other topics still are.
            logger.warning("research %s '%s' printed no result; skipped", label, topic)
            continue
        posts = (result.get("threads") or {}).get("posts") or []
        out = {
            "case": topic,
            "context": f"TOPIC: {topic}",
            "artifact": "THREADS THREAD:\n"
            + "\n\n---\n\n".join(posts)
            + "\n\nFULL REPORT:\n"
            + result.get("markdown", ""),
            "status": result.get("status"),
            "usage": result.get("usage"),
            # What the report cites: the judge reads these pages to check each citation.
            "sources": result.get("sources") or [],
        }
        (_case_dir("research", label) / f"{_slug(topic)}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1)
        )
        written.append(topic)
        logger.info("research %s '%s': %s, %d posts", label, topic, result.get("status"), len(posts))
    write_manifest("research", label, Config.load(), written)


async def _render(label: str, dates: list[str]) -> None:
    """Compose, brief and RENDER the comic for stored days: `<day>.png` beside `<day>.json`, what `judge visual`
    reads. One image call per day (about $0.06-0.08); nothing is published. A day already rendered is kept."""
    config = Config.load()
    maker = bootstrap.daily_visual_maker(config)
    memory = bootstrap.memory_store(config)
    log = recent_comics(maker.comic_log.entries() if maker.comic_log else [])
    folder = _case_dir("visual", label)
    done: list[str] = []
    for day in dates:
        if (folder / f"{day}.png").exists():
            done.append(day)
            continue
        snapshot = memory.get_digest(day)
        if snapshot is None:
            logger.warning("No snapshot for %s; skipped", day)
            continue
        recent = [e for e in log if e.date < day][-config.pipeline.recent_leads_window :]
        try:
            plan, instruction, source = await maker._compose(
                snapshot.ranked_items, snapshot.content, date.fromisoformat(day), recent_comics=recent
            )
            if not instruction:
                logger.warning("render %s %s: the editor skipped the day", label, day)
                continue
            image, brief = await maker.generator.generate(instruction, source, references=maker._references(plan))
        except Exception as e:
            logger.warning("render %s %s failed (%s); skipped", label, day, e)
            continue
        (folder / f"{day}.png").write_bytes(image)
        out = {
            "case": day,
            "context": f"HEADLINE ARTICLE:\n{source}\n\nRECENT COMICS:\n"
            + "\n".join(f"- {e.date} ({e.orientation}): {e.comic}" for e in recent),
            "artifact": json.dumps(
                {"plan": plan.model_dump(), "brief": brief.model_dump()}, ensure_ascii=False, indent=1
            ),
        }
        (folder / f"{day}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        done.append(day)
        logger.info("render %s %s: %s", label, day, brief.title)
    write_manifest("visual", label, config, done)


# --- judging ---

# Pages per research report the judge reads, and how much of each: enough to check a citation, bounded so a long
# report's judge call stays affordable.
_CITED_PAGES = 12
_CITED_PAGE_CHARS = 3000
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def _research_parts(artifact: str) -> tuple[str, str]:
    """(thread, report) from a research case's artifact."""
    thread, _, report = artifact.partition("\n\nFULL REPORT:\n")
    return thread.removeprefix("THREADS THREAD:\n"), report


async def _cited_pages(path: Path, case: dict) -> dict[str, str]:
    """The pages a research arm cites, read once and kept next to its case (`<case>.pages.json`), so both orders,
    every repeat and a later rerun judge against the same text."""
    from adapters.research_backends import extract_pages

    cache = path.with_suffix(".pages.json")
    if cache.exists():
        return json.loads(cache.read_text())
    urls = list(dict.fromkeys(case.get("sources") or _URL_RE.findall(_research_parts(case["artifact"])[1])))
    pages = await extract_pages(urls[:_CITED_PAGES], stage="eval-judge")
    found = {url: pages.get(url, "")[:_CITED_PAGE_CHARS] for url in urls[:_CITED_PAGES]}
    cache.write_text(json.dumps(found, ensure_ascii=False, indent=1))
    return found


def _jpeg(png: Path) -> tuple[str, str]:
    """(mime, base64) for an image the judge sees: a phone-sized JPEG when macOS `sips` is there, else the PNG."""
    import base64
    import shutil
    import tempfile

    if shutil.which("sips"):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / (png.stem + ".jpg")
            subprocess.run(
                [
                    "sips",
                    "-s",
                    "format",
                    "jpeg",
                    "-s",
                    "formatOptions",
                    "85",
                    "-Z",
                    "1536",
                    str(png),
                    "--out",
                    str(out),
                ],
                check=True,
                capture_output=True,
            )
            return "image/jpeg", base64.b64encode(out.read_bytes()).decode()
    return "image/png", base64.b64encode(png.read_bytes()).decode()


async def _materials(r: Rubric, path: Path, case: dict) -> tuple[str, Any]:
    """(context addition, output) for one arm's case: the text the judge reads, or the image path for comics."""
    if r.images:
        image = path.with_suffix(".png")
        if not image.exists():
            raise FileNotFoundError(f"{image.name} not rendered")
        return "", image
    if r.type in ("research", "research_thread"):
        pages = await _cited_pages(path, case)
        thread, report = _research_parts(case["artifact"])
        listing = "\n\n".join(f"[{url}]\n{text or '(could not be read)'}" for url, text in sorted(pages.items()))
        return listing, (report if r.type == "research" else f"THREAD:\n{thread}\n\nREPORT IT COMPRESSES:\n{report}")
    return "\n".join(sorted((case.get("evidence") or {}).values())), case["artifact"]


_CACHE_POINT = {"cachePoint": {"type": "default"}}


def _messages(r: Rubric, context: str, first: Any, second: Any) -> list:
    from langchain_core.messages import HumanMessage, SystemMessage

    rubric_block = f"<rubric>\n{rubric_text(r)}\n</rubric>\n\nAnswer in the required JSON shape."
    # A case is judged in both orders and `--repeats` times on the same input, and the input (the sources) is most
    # of the call: a cache point after it lets every call after the first read it from the cache. The text the judge
    # reads is unchanged.
    blocks: list[str | dict] = [{"type": "text", "text": f"<input>\n{context}\n</input>"}, _CACHE_POINT]
    if r.images:
        blocks.append({"type": "text", "text": "\n\nOUTPUT 1 is the first image, OUTPUT 2 the second."})
        for image in (first, second):
            mime, data = _jpeg(image)
            blocks.append({"type": "image", "source_type": "base64", "mime_type": mime, "data": data})
        blocks.append({"type": "text", "text": rubric_block})
    else:
        blocks.append(
            {
                "type": "text",
                "text": f"\n\n<output_1>\n{first}\n</output_1>\n\n<output_2>\n{second}\n</output_2>\n\n{rubric_block}",
            }
        )
    return [SystemMessage(r.preamble), HumanMessage(content=blocks)]


def _call_row(r: Rubric, verdict: BaseModel, case: str, order: str, repeat: int) -> dict:
    """One judge call mapped back from positions to arms ('a' is label_a)."""
    v = verdict.model_dump()
    one, two = ("a", "b") if order == "a_first" else ("b", "a")
    scores = {one: v["scores_1"], two: v["scores_2"]}
    guards = {one: v["guards_1"], two: v["guards_2"]}
    row = {
        "case": case,
        "order": order,
        "repeat": repeat,
        "scores": scores,
        "guards": guards,
        "weighted": {k: weighted_score(scores[k], r.weights) for k in ("a", "b")},
        "fails": {k: guard_fails(guards[k]) for k in ("a", "b")},
        "holistic": {0: "tie", 1: one, 2: two}[v["winner"]],
        "reason": v["reason"],
    }
    if r.images:
        for key in ("defects", "garbled", "figures"):
            row[key] = {one: v[f"{key}_1"], two: v[f"{key}_2"]}
    return row


def _mergeable(a: dict, b: dict) -> bool:
    """Two ranking replays of one day that saw the same account: their candidates can be merged for the judge."""
    return bool(a.get("reranked") and b.get("reranked")) and a.get("account") == b.get("account")


async def judge_pair(
    output_type: str,
    label_a: str,
    label_b: str,
    *,
    repeats: int = 1,
    holdout: frozenset[str] = frozenset(),
    final: bool = False,
    only: frozenset[str] = frozenset(),
    allow_context_mismatch: bool = False,
) -> dict:
    """Judge label_a against label_b on every shared case in BOTH orders (× repeats), with the rubric's guards and
    weights. Calls already in the judge file are reused, so a rerun or a control comparison pays only for what is
    new; a call whose context or outputs changed since is judged again. Holdout cases are left out until `final`.
    Cases written before 2026-12-16 carry the older account context (leads + 2 days of implications, not the
    editor's leads + recent remarks), so a new arm judged against them is refused as a context mismatch: re-write
    the base."""
    config = Config.load()
    r = rubric(output_type, config.edition)
    kind = TYPE_DIR[output_type]
    folder_a, folder_b = _case_dir(kind, label_a), _case_dir(kind, label_b)
    out = folder_a.parent / f"judge-{output_type}-{label_a}-vs-{label_b}.json"
    previous = json.loads(out.read_text()) if out.exists() else {}
    judge_model = config.models.for_stage(ModelStage.EVAL_JUDGE)
    previous_meta = previous.get("meta", {})
    # A verdict is reused only under the same rubric and the same judge model (a file from before the model
    # was recorded is taken as the current one).
    cached = {
        (c["case"], c["order"], c["repeat"]): c
        for c in previous.get("calls", [])
        if previous_meta.get("rubric_sha") == r.sha and previous_meta.get("judge_model", judge_model) == judge_model
    }
    judge = (
        bootstrap.language_models(config)
        .get_model(ModelStage.EVAL_JUDGE)
        .with_structured_output(verdict_model(r), method="json_schema", include_raw=True)
    )
    # `calls` is what the file keeps (reusable later); `current` is what THIS run reached and checked, the only
    # calls the summary counts: a holdout case, a refused or skipped case, a case outside --cases or a repeat
    # above --repeats keeps its old verdict in the file but never in the result.
    calls: list[dict] = list(cached.values())
    current: list[dict] = []
    skipped: dict[str, str] = {}
    refused: list[str] = []
    held: list[str] = []
    for path_a in sorted(folder_a.glob("*.json")):
        if path_a.name in ("manifest.json",) or path_a.name.endswith(".pages.json"):
            continue
        path_b = folder_b / path_a.name
        if not path_b.exists():
            continue
        a, b = json.loads(path_a.read_text()), json.loads(path_b.read_text())
        case = str(a.get("case", path_a.stem))
        if only and case not in only:
            continue
        if case in holdout and not final:
            held.append(case)
            continue
        if _sha(a.get("context", "")) != _sha(b.get("context", "")) and _mergeable(a, b):
            # Two ranking replays of one day: each arm's pool differs by design, so the judge reads every
            # candidate either editor saw, in an order neither arm set.
            merged = richest_by_url(a["sources"] + b["sources"], lambda s: s["url"], lambda s: s.get("text"))
            a = {
                **a,
                "context": _digest_context(
                    [merged[u] for u in sorted(merged)], a["account"], a.get("trends", ""), case
                ),
            }
        elif _sha(a.get("context", "")) != _sha(b.get("context", "")) and not allow_context_mismatch:
            # Two arms judged on different inputs measure the inputs, not the change under test.
            refused.append(case)
            continue
        try:
            extra_a, out_a = await _materials(r, path_a, a)
            extra_b, out_b = await _materials(r, path_b, b)
        except FileNotFoundError as e:
            skipped[case] = str(e)
            continue
        extra = "\n\n".join(sorted({t for t in (extra_a, extra_b) if t}))
        heading = (
            "CITED PAGES (as fetched for judging)"
            if r.type.startswith("research")
            else "REFERENCE MATERIAL (search results either output could draw on; a claim drawn from it is sourced)"
        )
        context = a.get("context", "") + (f"\n\n{heading}:\n{extra}" if extra else "")
        # An image is fingerprinted by its bytes: a re-render under the same label keeps the same path.
        inputs = _sha(
            json.dumps(
                [context, *(_sha_bytes(o.read_bytes()) if isinstance(o, Path) else o for o in (out_a, out_b))],
                ensure_ascii=False,
            )
        )[:16]
        for repeat in range(repeats):
            for order in ("a_first", "b_first"):
                hit = cached.get((case, order, repeat))
                if hit is not None and hit.get("inputs", inputs) == inputs:
                    # A call from before the fingerprint is taken as judging today's outputs, and stamped.
                    hit["inputs"] = inputs
                    current.append(hit)
                    continue
                if hit is not None:
                    # A case re-run under the same label: the old verdict judged other outputs.
                    calls.remove(hit)
                first, second = (out_a, out_b) if order == "a_first" else (out_b, out_a)
                try:
                    answer: dict = await judge.ainvoke(_messages(r, context, first, second))  # type: ignore[assignment]
                    if answer.get("parsed") is None:
                        raise ValueError(answer.get("parsing_error") or "no parsed verdict")
                except Exception as e:
                    # Counted and reported, never silently dropped: a case missing an order is not decided.
                    skipped[f"{case}/{order}/{repeat}"] = f"{type(e).__name__}: {e}"[:300]
                    logger.warning("%s %s #%d: unreadable verdict (%s)", case, order, repeat, e)
                    continue
                row = {**_call_row(r, answer["parsed"], case, order, repeat), "inputs": inputs}
                calls.append(row)
                current.append(row)
                logger.info("%s %s #%d judged", case, order, repeat)
                out.write_text(
                    json.dumps(
                        {"meta": {"rubric_sha": r.sha, "judge_model": judge_model}, "calls": calls},
                        ensure_ascii=False,
                        indent=1,
                    )
                )
    by_case: dict[str, list[dict]] = {}
    for c in current:
        by_case.setdefault(c["case"], []).append(c)
    # A case is decided only with both orders: one order alone can be position bias.
    complete = {k: v for k, v in by_case.items() if {c["order"] for c in v} == {"a_first", "b_first"}}
    results = {k: case_result(v, r.tie_below) for k, v in complete.items()}
    used = [c for k in complete for c in by_case[k]]
    summary = {
        **summarize(results, label_a, label_b),
        "criterion_diff": criterion_diffs(used, r.weights),
        "holistic_disagrees": round(
            sum(
                c["holistic"]
                != decide(
                    c["weighted"]["a"] - c["weighted"]["b"], bool(c["fails"]["a"]), bool(c["fails"]["b"]), r.tie_below
                )
                for c in used
            )
            / max(1, len(used)),
            3,
        ),
        "guard_fail_calls": {
            label_a: sum(bool(c["fails"]["a"]) for c in used),
            label_b: sum(bool(c["fails"]["b"]) for c in used),
        },
        "skipped": skipped,
        "refused_context_mismatch": refused,
        "holdout_hidden": held,
    }
    if final and holdout:
        for name, keep in (("dev", lambda k: k not in holdout), ("holdout", lambda k: k in holdout)):
            summary[name] = summarize({k: v for k, v in results.items() if keep(k)}, label_a, label_b)
    if r.images:
        summary["defects"] = {
            lab: sum(len(c["defects"][k]) for c in used) for k, lab in (("a", label_a), ("b", label_b))
        }
        summary["garbled_words"] = {
            lab: sum(len(c["garbled"][k]) for c in used) for k, lab in (("a", label_a), ("b", label_b))
        }
        summary["figures"] = {lab: sum(c["figures"][k] for c in used) for k, lab in (("a", label_a), ("b", label_b))}
    meta = {
        "rubric_version": r.version,
        "rubric_sha": r.sha,
        "type": output_type,
        "edition": config.edition,
        "judge_model": judge_model,
        "a": label_a,
        "b": label_b,
        "repeats": repeats,
        "results": results,
    }
    out.write_text(json.dumps({"meta": meta, "calls": calls, "summary": summary}, ensure_ascii=False, indent=1))
    return {"summary": summary, "file": str(out)}


async def _judge(output_type: str, label_a: str, label_b: str, control: str | None, **options: Any) -> None:
    result = await judge_pair(output_type, label_a, label_b, **options)
    report: dict[str, Any] = {"result": result["summary"], "file": result["file"]}
    control_summary = None
    if control:
        # The noise floor: the base against its own re-render, judged the same way.
        control_result = await judge_pair(output_type, control, label_b, **options)
        control_summary = control_result["summary"]
        report["control"] = {
            "label": control,
            **{k: control_summary[k] for k in ("wins", "mean_diff", "ci95", "sign_p")},
        }
    report["verdict"] = conclude(result["summary"], label_a, label_b, control_summary)
    print(json.dumps(report, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    digest = sub.add_parser("digest")
    digest.add_argument("label")
    digest.add_argument("dates", nargs="+")
    digest.add_argument(
        "--evidence",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="force the evidence remarks on or off (default: the config's pipeline.evidence_remarks)",
    )
    rank_digest = sub.add_parser("rank-digest", help="re-rank a stored day's items, then write its digest")
    rank_digest.add_argument("label")
    rank_digest.add_argument("dates", nargs="+")
    rank_digest.add_argument("--evidence", action=argparse.BooleanOptionalAction, default=None)
    remarks = sub.add_parser("remarks", help="replay only the evidence step on another arm's stored drafts")
    remarks.add_argument("source")
    remarks.add_argument("label")
    for name in ("visual", "render"):
        cmd = sub.add_parser(name)
        cmd.add_argument("label")
        cmd.add_argument("dates", nargs="+")
    research = sub.add_parser("research")
    research.add_argument("label")
    research.add_argument("topics", nargs="+")
    judge = sub.add_parser("judge")
    judge.add_argument("type", choices=sorted(TYPE_DIR))
    judge.add_argument("label_a")
    judge.add_argument("label_b")
    judge.add_argument("--control", help="a re-render of label_b with the unchanged prompt: the noise floor")
    judge.add_argument("--repeats", type=int, default=1, help="judge calls per order per case")
    judge.add_argument("--holdout", default="", help="comma-separated cases left out until --final")
    judge.add_argument("--final", action="store_true", help="include the holdout cases and report them apart")
    judge.add_argument("--cases", default="", help="comma-separated cases to judge (default: every shared case)")
    judge.add_argument(
        "--allow-context-mismatch", action="store_true", help="judge pairs whose inputs differ (normally refused)"
    )
    args = parser.parse_args()
    if args.cmd == "digest":
        asyncio.run(_digest(args.label, args.dates, args.evidence))
    elif args.cmd == "rank-digest":
        asyncio.run(_rank_digest(args.label, args.dates, args.evidence))
    elif args.cmd == "remarks":
        asyncio.run(_remarks(args.source, args.label))
    elif args.cmd == "visual":
        asyncio.run(_visual(args.label, args.dates))
    elif args.cmd == "render":
        asyncio.run(_render(args.label, args.dates))
    elif args.cmd == "research":
        _research(args.label, args.topics)
    else:
        split = lambda value: frozenset(v.strip() for v in value.split(",") if v.strip())  # noqa: E731
        asyncio.run(
            _judge(
                args.type,
                args.label_a,
                args.label_b,
                args.control,
                repeats=args.repeats,
                holdout=split(args.holdout),
                final=args.final,
                only=split(args.cases),
                allow_context_mismatch=args.allow_context_mismatch,
            )
        )


if __name__ == "__main__":
    main()
