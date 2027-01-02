"""The blind judge's label bookkeeping: every recorded A/B verdict depends on it."""

import asyncio
import importlib.util
import json
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from shared.config import Config

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_harness.py"


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("eval_harness", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_harness"] = module
    spec.loader.exec_module(module)
    return module


class _FakeJudge:
    """Stands in for the judge model: `pick(first, second)` returns (score_1, score_2, fail_1, fail_2) from the two
    outputs as shown, so a test can prefer an artifact, a position, or veto one."""

    def __init__(self, pick, broken=frozenset()):
        self.pick = pick
        self.broken = broken
        self.calls = 0

    def with_structured_output(self, schema, method, include_raw):
        assert method == "json_schema" and include_raw
        self.schema = schema
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        content = messages[-1].content
        # The judge input is text blocks around a cache point; the fake reads the text the judge reads.
        text = (
            content
            if isinstance(content, str)
            else "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
        )
        first, second = (re.search(rf"<output_{n}>\n(.*?)\n</output_{n}>", text, re.S).group(1) for n in (1, 2))
        if any(b in first or b in second for b in self.broken):
            return {"parsed": None, "parsing_error": "bad json"}
        s1, s2, f1, f2 = self.pick(first, second)
        fields = self.schema.model_fields
        crit = list(fields["scores_1"].annotation.model_fields)
        guards = list(fields["guards_1"].annotation.model_fields)

        def guard_set(fail):
            return {g: {"verdict": "FAIL" if fail and g == "fidelity" else "PASS", "evidence": ""} for g in guards}

        payload = {
            "guards_1": guard_set(f1),
            "guards_2": guard_set(f2),
            "scores_1": dict.fromkeys(crit, s1),
            "scores_2": dict.fromkeys(crit, s2),
            "winner": 1 if s1 > s2 else 2 if s2 > s1 else 0,
            "reason": "r",
        }
        return {"parsed": self.schema.model_validate(payload)}


def _cases(harness, monkeypatch, tmp_path, judge, n=6, contexts=None):
    monkeypatch.setattr(harness, "ROOT", tmp_path)
    monkeypatch.setattr(harness, "_edition", lambda: "")
    monkeypatch.setattr(harness.Config, "load", classmethod(lambda cls, *a, **k: Config()))
    models = MagicMock()
    models.get_model.return_value = judge
    monkeypatch.setattr(harness.bootstrap, "language_models", lambda _config: models)
    names = [f"2026-11-{10 + k}" for k in range(n)]
    for label, artifact in (("base", "GOOD"), ("arm", "bad")):
        folder = tmp_path / "digest" / label
        folder.mkdir(parents=True)
        for name in names:
            context = (contexts or {}).get((label, name), "c")
            (folder / f"{name}.json").write_text(
                json.dumps({"case": name, "context": context, "artifact": f"{artifact} {name}"})
            )
    return names


def _judged(harness, *args, **kwargs):
    return asyncio.run(harness.judge_pair("digest", "base", "arm", *args, **kwargs))["summary"]


def _prefer_good(first, second):
    return (5, 1, False, False) if first.startswith("GOOD") else (1, 5, False, False)


def test_every_rubric_weighs_to_one_and_the_advice_guard_is_investing_only(harness):
    for kind in harness.TYPE_DIR:
        for edition in ("", "invest", "aws"):
            r = harness.rubric(kind, edition)
            assert abs(sum(r.weights.values()) - 1) < 1e-9 and all(r.criteria.values())
            assert ("no_advice" in r.guards) == (edition == "invest" and kind != "aws")
    assert "availability_accuracy" in harness.rubric("aws").guards and harness.rubric("visual").images


def test_the_weighted_score_veto_and_tie_band(harness):
    assert harness.weighted_score({"x": 5, "y": 1}, {"x": 0.75, "y": 0.25}) == 4.0
    assert harness.decide(0.5, fail_a=False, fail_b=False, tie_below=0.15) == "a"
    assert harness.decide(0.1, fail_a=False, fail_b=False, tie_below=0.15) == "tie"
    assert harness.decide(2.0, fail_a=True, fail_b=False, tie_below=0.15) == "b"
    assert harness.decide(-2.0, fail_a=True, fail_b=True, tie_below=0.15) == "tie"


def test_the_sign_test_and_the_bootstrap_interval(harness):
    assert harness.sign_test(8, 0) == pytest.approx(2 / 256)
    assert harness.sign_test(3, 3) == 1.0 and harness.sign_test(0, 0) == 1.0
    lo, hi = harness.bootstrap_ci([0.4, 0.5, 0.6, 0.5], samples=2000)
    assert lo <= 0.5 <= hi and harness.bootstrap_ci([0.4, 0.5, 0.6, 0.5], samples=2000) == (lo, hi)


def test_a_result_is_called_only_past_the_control_and_the_veto(harness):
    base = {"guard_fail_cases": {"c": 0, "b": 0}, "ci95": (0.2, 0.8), "sign_p": 0.03, "mean_diff": 0.5}
    assert harness.conclude(base, "c", "b") == "WIN"
    assert harness.conclude(base, "c", "b", {"mean_diff": -0.6}) == "INCONCLUSIVE"
    assert harness.conclude({**base, "sign_p": 0.2}, "c", "b") == "INCONCLUSIVE"
    assert harness.conclude({**base, "guard_fail_cases": {"c": 2, "b": 1}}, "c", "b") == "VETOED"
    assert harness.conclude({**base, "ci95": (-0.1, 0.8)}, "c", "b") == "INCONCLUSIVE"
    assert harness.conclude(base, "c", "b", {"mean_diff": 0.2}) == "WIN"
    assert harness.conclude({**base, "mean_diff": -0.5, "ci95": (-0.8, -0.2)}, "c", "b") == "LOSS"


def test_both_orders_are_judged_and_the_better_artifact_wins_wherever_it_sits(harness, monkeypatch, tmp_path):
    judge = _FakeJudge(_prefer_good)
    names = _cases(harness, monkeypatch, tmp_path, judge)
    summary = _judged(harness)
    assert judge.calls == 2 * len(names)
    assert summary["wins"] == {"base": len(names), "arm": 0, "tie": 0} and summary["split_orders"] == 0
    assert summary["mean_diff"] == 4.0 and summary["sign_p"] < 0.05
    calls = json.loads((tmp_path / "digest" / "judge-digest-base-vs-arm.json").read_text())["calls"]
    assert {(c["case"], c["order"]) for c in calls} == {(n, o) for n in names for o in ("a_first", "b_first")}


def test_a_judge_that_prefers_a_position_splits_every_case_into_a_tie(harness, monkeypatch, tmp_path):
    names = _cases(harness, monkeypatch, tmp_path, _FakeJudge(lambda first, second: (5, 1, False, False)))
    summary = _judged(harness)
    assert summary["wins"]["tie"] == len(names) and summary["split_orders"] == len(names)


def test_a_guard_fail_loses_whatever_the_scores(harness, monkeypatch, tmp_path):
    def veto_good(first, second):
        good_first = first.startswith("GOOD")
        return (5, 1, True, False) if good_first else (1, 5, False, True)

    names = _cases(harness, monkeypatch, tmp_path, _FakeJudge(veto_good))
    summary = _judged(harness)
    assert summary["wins"]["arm"] == len(names) and summary["guard_fail_cases"]["base"] == len(names)


def test_pairs_with_different_inputs_are_refused(harness, monkeypatch, tmp_path):
    names = _cases(harness, monkeypatch, tmp_path, _FakeJudge(_prefer_good), contexts={("arm", "2026-11-10"): "other"})
    summary = _judged(harness)
    assert summary["refused_context_mismatch"] == ["2026-11-10"] and summary["cases"] == len(names) - 1


def test_holdout_cases_stay_hidden_until_the_final_run(harness, monkeypatch, tmp_path):
    names = _cases(harness, monkeypatch, tmp_path, _FakeJudge(_prefer_good))
    holdout = frozenset(names[-2:])
    summary = _judged(harness, holdout=holdout)
    assert summary["cases"] == len(names) - 2 and sorted(summary["holdout_hidden"]) == sorted(holdout)
    final = _judged(harness, holdout=holdout, final=True)
    assert final["cases"] == len(names) and final["holdout"]["cases"] == 2 and final["dev"]["cases"] == len(names) - 2


def test_an_unreadable_verdict_is_counted_and_its_case_left_undecided(harness, monkeypatch, tmp_path):
    names = _cases(harness, monkeypatch, tmp_path, _FakeJudge(_prefer_good, broken={"2026-11-12"}))
    summary = _judged(harness)
    assert summary["cases"] == len(names) - 1
    assert {k.split("/")[0] for k in summary["skipped"]} == {"2026-11-12"} and len(summary["skipped"]) == 2


def test_a_rerun_reuses_the_calls_already_paid_for(harness, monkeypatch, tmp_path):
    judge = _FakeJudge(_prefer_good)
    names = _cases(harness, monkeypatch, tmp_path, judge)
    _judged(harness)
    _judged(harness, repeats=2)
    assert judge.calls == 2 * len(names) * 2


def test_a_case_rerun_under_the_same_label_is_judged_again(harness, monkeypatch, tmp_path):
    judge = _FakeJudge(_prefer_good)
    names = _cases(harness, monkeypatch, tmp_path, judge)
    _judged(harness)
    path = tmp_path / "digest" / "arm" / f"{names[0]}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "artifact": "GOOD rewritten"}))
    summary = _judged(harness)
    assert judge.calls == 2 * len(names) + 2 and summary["cases"] == len(names)


def test_a_digest_replay_takes_the_editors_path_and_shows_the_judge_the_editors_cut(harness, monkeypatch, tmp_path):
    from application import digest_pipeline
    from domain.models import CollectedItem, DigestResult, RankedItem
    from shared.constants import SourceType
    from tests.fakes import MemoryStateStore, snapshot

    config = Config()
    config.pipeline.item_text_max_tokens = 3000
    item = CollectedItem(source_type=SourceType.RSS, title="T", url="https://e.com/a", text="x" * 5000)
    store = MemoryStateStore()
    store.write_json(
        f"{digest_pipeline.POOLS_PREFIX}2026-11-10.json", [RankedItem(item=item, score=0.9).model_dump(mode="json")]
    )
    memory = MagicMock()
    memory.get_digest.return_value = snapshot(lead="어제의 리드.", items=[{"title": "Yesterday"}])
    memory.get_recent_digests_dated.return_value = []
    models = MagicMock()
    models.truncate_to_tokens = lambda text, tokens: text[:tokens]
    write = MagicMock(side_effect=lambda *a, **k: asyncio.sleep(0, DigestResult(digest_text="digest")))

    monkeypatch.setattr(harness, "ROOT", tmp_path)
    monkeypatch.setattr(harness, "_edition", lambda: config.edition)
    monkeypatch.setattr(harness.Config, "load", classmethod(lambda cls, *a, **k: config))
    monkeypatch.setattr(harness, "_other_editions", lambda _config: [])
    monkeypatch.setattr(harness.bootstrap, "language_models", lambda _config: models)
    monkeypatch.setattr(harness.bootstrap, "memory_store", lambda *_a, **_k: memory)
    monkeypatch.setattr(harness.bootstrap, "state_store", lambda _config: store)
    monkeypatch.setattr(harness.bootstrap, "sibling_memory_stores", lambda _config: [])
    monkeypatch.setattr(digest_pipeline, "write_digest", write)

    asyncio.run(harness._digest("arm", ["2026-11-10"]))

    args, kwargs = write.call_args
    assert args[2][0].item.url == "https://e.com/a"
    assert isinstance(args[3], digest_pipeline.EditorContext) and kwargs["today"].isoformat() == "2026-11-10"
    case = json.loads((tmp_path / "digest" / "arm" / "2026-11-10.json").read_text())
    assert "x" * 3000 in case["context"] and "x" * 3001 not in case["context"]
    assert case["artifact"] == "digest"


def test_a_ranking_replay_takes_the_lambdas_path_from_the_stored_items(harness, monkeypatch, tmp_path):
    import gzip

    from application import digest_pipeline
    from domain.models import CollectedItem, DigestResult, RankedItem
    from shared.constants import SourceType
    from shared.naming import SCORED_TEXTS_PREFIX
    from tests.fakes import MemoryStateStore, snapshot

    config = Config()
    items = [
        CollectedItem(source_type=SourceType.RSS, title="A", url="https://e.com/a", text="a"),
        CollectedItem(source_type=SourceType.RSS, title="B", url="https://e.com/b", text="b\n\nnote", primary=True),
    ]
    store = MemoryStateStore()
    store.write_bytes(
        f"{SCORED_TEXTS_PREFIX}2026-11-10.json.gz",
        gzip.compress(json.dumps([i.model_dump(mode="json") for i in items]).encode()),
    )
    store.write_json(
        f"{digest_pipeline.SCORED_ITEMS_PREFIX}2026-11-10.json",
        [{"url": "https://e.com/a", "paid": True}, {"url": "https://e.com/b", "paid": False}],
    )
    memory = MagicMock()
    memory.get_digest.return_value = snapshot(items=[{"title": "Today"}])
    memory.get_recent_digests_dated.return_value = []
    models = MagicMock()
    models.truncate_to_tokens = lambda text, tokens: text
    seen = {}

    async def build_pool(config, models, items, history, sibling, today, *, paid_check, note_text, availability):
        seen.update(items=items, paid=await paid_check(["https://e.com/a", "https://e.com/b"]))
        pool = [RankedItem(item=items[1], score=0.8)]
        return digest_pipeline.CandidatePool(MagicMock(), pool, digest_pipeline.EditorContext([], [], []), None)

    write = MagicMock(side_effect=lambda *a, **k: asyncio.sleep(0, DigestResult(digest_text="digest")))
    monkeypatch.setattr(harness, "ROOT", tmp_path)
    monkeypatch.setattr(harness, "_edition", lambda: config.edition)
    monkeypatch.setattr(harness.Config, "load", classmethod(lambda cls, *a, **k: config))
    monkeypatch.setattr(harness, "_other_editions", lambda _config: [])
    monkeypatch.setattr(harness.bootstrap, "language_models", lambda _config: models)
    monkeypatch.setattr(harness.bootstrap, "memory_store", lambda *_a, **_k: memory)
    monkeypatch.setattr(harness.bootstrap, "state_store", lambda _config: store)
    monkeypatch.setattr(harness.bootstrap, "sibling_memory_stores", lambda _config: [])
    monkeypatch.setattr(harness.bootstrap, "note_text", lambda _config: lambda _item: asyncio.sleep(0, "note"))
    monkeypatch.setattr(digest_pipeline, "build_pool", build_pool)
    monkeypatch.setattr(digest_pipeline, "write_digest", write)

    asyncio.run(harness._rank_digest("arm", ["2026-11-10", "2026-11-11"]))

    # The stored items, with what require_primary wrote into them undone, and the day's own paid verdicts.
    assert [(i.url, i.text, i.primary) for i in seen["items"]] == [
        ("https://e.com/a", "a", False),
        ("https://e.com/b", "b", False),
    ]
    assert seen["paid"] == {"https://e.com/a"}
    assert write.call_args.args[2][0].item.url == "https://e.com/b"
    folder = tmp_path / "digest" / "arm"
    case = json.loads((folder / "2026-11-10.json").read_text())
    assert case["reranked"] and case["pool"][0]["url"] == "https://e.com/b" and case["artifact"] == "digest"
    assert not (folder / "2026-11-11.json").exists()


def test_two_ranking_replays_are_judged_on_every_candidate_either_editor_saw(harness, monkeypatch, tmp_path):
    seen = []

    class _Recording(_FakeJudge):
        async def ainvoke(self, messages):
            content = messages[-1].content
            seen.append(content if isinstance(content, str) else "\n".join(b.get("text", "") for b in content))
            return await super().ainvoke(messages)

    names = _cases(harness, monkeypatch, tmp_path, _Recording(_prefer_good), n=1)
    for label, url in (("base", "https://e.com/a"), ("arm", "https://e.com/b")):
        path = tmp_path / "digest" / label / f"{names[0]}.json"
        case = json.loads(path.read_text())
        sources = [{"title": url[-1], "url": url, "text": f"text {url}"}]
        case.update(
            reranked=True, account=["lead"], sources=sources, context=harness._digest_context(sources, ["lead"])
        )
        path.write_text(json.dumps(case))
    summary = _judged(harness)
    assert summary["cases"] == 1 and not summary["refused_context_mismatch"]
    assert all("text https://e.com/a" in m and "text https://e.com/b" in m for m in seen)


def test_a_research_run_that_printed_nothing_is_skipped_and_the_rest_are_kept(harness, monkeypatch, tmp_path):
    import subprocess

    runs = iter(
        [
            subprocess.CompletedProcess([], 1, stdout="", stderr="Traceback: boom"),
            subprocess.CompletedProcess(
                [], 0, stdout=json.dumps({"status": "succeeded", "markdown": "# R"}), stderr=""
            ),
        ]
    )
    monkeypatch.setattr(harness, "ROOT", tmp_path)
    monkeypatch.setattr(harness, "_edition", lambda: "")
    monkeypatch.setattr(harness.subprocess, "run", lambda *a, **k: next(runs))
    monkeypatch.setattr(harness, "_git", lambda *a: "")
    harness._research("arm", ["crashed topic", "good topic"])
    cases = [
        json.loads(p.read_text()) for p in (tmp_path / "research" / "arm").glob("*.json") if p.name != "manifest.json"
    ]
    assert [c["case"] for c in cases] == ["good topic"] and cases[0]["status"] == "succeeded"
    manifest = json.loads((tmp_path / "research" / "arm" / "manifest.json").read_text())
    assert manifest["cases"] == ["good topic"] and manifest["models"]["eval-judge"] and manifest["prompt_shas"]


def test_the_judge_input_carries_a_cache_point_after_the_shared_sources():
    # Both orders and every repeat of a case send the same sources first: cached after the first call.
    from scripts import eval_harness as h

    r = h.rubric("digest")
    content = h._messages(r, "SOURCES", "A", "B")[-1].content
    assert content[0] == {"type": "text", "text": "<input>\nSOURCES\n</input>"}
    assert content[1] == {"cachePoint": {"type": "default"}}
    assert "<output_1>\nA\n</output_1>" in content[2]["text"]


def test_the_summary_counts_only_the_calls_this_run_checked(harness, monkeypatch, tmp_path):
    # Every call in the judge file used to enter the summary: a holdout case after a --final run, a case
    # refused since, a case outside --cases and a repeat above --repeats all kept counting with old verdicts.
    judge = _FakeJudge(_prefer_good)
    names = _cases(harness, monkeypatch, tmp_path, judge)
    holdout = frozenset(names[-2:])
    _judged(harness, holdout=holdout, final=True, repeats=2)
    dev = _judged(harness, holdout=holdout)
    assert dev["cases"] == len(names) - 2
    assert _judged(harness, only=frozenset(names[:1]))["cases"] == 1
    path = tmp_path / "digest" / "arm" / f"{names[0]}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "context": "other"}))
    refused = _judged(harness)
    assert refused["refused_context_mismatch"] == [names[0]] and refused["cases"] == len(names) - 1
    calls_before = judge.calls
    _judged(harness, repeats=1)
    assert judge.calls == calls_before
    saved = json.loads((tmp_path / "digest" / "judge-digest-base-vs-arm.json").read_text())
    assert len(saved["calls"]) == 2 * 2 * len(names)  # every paid call is kept for reuse


def test_a_new_judge_model_judges_again(harness, monkeypatch, tmp_path):
    judge = _FakeJudge(_prefer_good)
    names = _cases(harness, monkeypatch, tmp_path, judge)
    _judged(harness)
    path = tmp_path / "digest" / "judge-digest-base-vs-arm.json"
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({**saved, "meta": {**saved["meta"], "judge_model": "another.model"}}))
    _judged(harness)
    assert judge.calls == 2 * 2 * len(names)


def test_the_merged_context_keeps_the_copy_with_the_most_text(harness):
    # A primary research note carries its PDF only in the arm whose pool made it primary; the summary copy hid it.
    summary = {"url": "u", "text": "short"}
    with_pdf = {"url": "u", "text": "short + the PDF body with the figures"}
    for order in ([with_pdf, summary], [summary, with_pdf]):
        assert harness.richest_by_url(order, lambda s: s["url"], lambda s: s["text"]) == {"u": with_pdf}


def test_the_judge_context_carries_the_trend_notes_the_editor_saw(harness):
    # Without them, two true figures from earlier digests were vetoed as invented.
    context = harness._digest_context([{"title": "t", "url": "u", "text": "x"}], ["lead"], "- Trend: turnover fell")
    assert "turnover fell" in context
    assert "TRENDS" not in harness._digest_context([{"title": "t", "url": "u", "text": "x"}], ["lead"])
