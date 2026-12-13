import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import research_cli
from application.research import ResearchPorts, current_delivery_context
from entrypoints import research_contract, research_run
from shared.config import Config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _metrics() -> SimpleNamespace:
    return SimpleNamespace(
        accumulated_usage={"inputTokens": 1200, "outputTokens": 340, "cacheReadInputTokens": 800},
        tool_metrics={"web_search": SimpleNamespace(call_count=3)},
        cycle_count=4,
    )


class _Result:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.text = text
        self.stop_reason = stop_reason
        self.metrics = _metrics()

    def __str__(self) -> str:
        return self.text


def _run(
    argv,
    *,
    submit: str | None = "# 제목\n\n본문 https://real.example/a",
    final="done",
    stop="end_turn",
    raises=None,
    raises_after_submit=None,
    tavily_key="key",
):
    """Run the CLI with a fake agent. `submit` is what the agent hands to deliver_report("markdown");
    None means it answered without submitting. `raises_after_submit` fails the run after delivery."""
    captured: dict = {}

    def fake_create(*_):
        def call(prompt, **kwargs):
            captured["prompt"] = prompt
            captured["kwargs"] = kwargs
            if raises:
                raise raises
            delivery = current_delivery_context()
            captured["delivery"] = delivery
            delivery.seen_urls.add("real.example/a")
            if submit is not None:
                delivery.report = submit
                delivery.delivered_channels.add("markdown")
            if raises_after_submit:
                delivery.delivered_channels.add("threads")
                raise raises_after_submit
            return _Result(final, stop)

        return call

    with (
        patch.object(research_run, "create_research_agent", side_effect=fake_create) as create,
        patch.object(research_run, "resolve_secret", return_value=tavily_key),
        patch.object(research_run.bootstrap, "research_ports", return_value=ResearchPorts()),
    ):
        result, code = research_run.run(argv)
    captured["create"] = create
    return result, code, captured


class TestInputAndPublishing:
    @pytest.mark.parametrize("argv", [["주제", "--publish", "slack"], ["-h"], []])
    def test_invalid_arguments_are_a_whole_rejected_json_result(self, argv):
        # argparse used to print usage (or help, to stdout) and exit with no JSON at all.
        result, code = research_run.run(argv)
        assert code == research_contract.EXIT_REJECTED and result["status"] == "rejected"
        assert {"warnings", "threads", "markdown_path"} <= result.keys()

    def test_an_empty_topic_is_rejected_without_running_the_agent(self, tmp_path):
        result, code, cap = _run(["   ", "--output-dir", str(tmp_path)])
        assert code == research_contract.EXIT_REJECTED
        assert result["status"] == "rejected"
        cap["create"].assert_not_called()

    def test_nothing_is_published_without_the_flag(self, tmp_path):
        _, _, cap = _run(["주제", "--output-dir", str(tmp_path)])
        assert cap["delivery"].publish_threads is False
        assert "[DELIVERY] Threads publishing: NOT allowed." in cap["prompt"]

    def test_the_flag_travels_as_data(self, tmp_path):
        # The agent is TOLD whether it may publish; the tool enforces it from the context, so a topic
        # whose subject is Threads cannot publish on its own.
        _, _, cap = _run(["쓰레드 알고리즘 변화", "--publish", "threads", "--output-dir", str(tmp_path)])
        assert cap["delivery"].publish_threads is True
        assert cap["prompt"].startswith("쓰레드 알고리즘 변화")
        assert "[DELIVERY] Threads publishing: ALLOWED." in cap["prompt"]


class TestResult:
    def test_a_submitted_report_is_saved_and_described(self, tmp_path):
        result, code, _ = _run(["주제", "--output-dir", str(tmp_path)])
        assert code == research_contract.EXIT_OK
        assert result["status"] == "succeeded"
        assert result["title"] == "제목"
        assert Path(result["markdown_path"]).read_text(encoding="utf-8") == result["markdown"]
        assert Path(result["markdown_path"]).parent == tmp_path
        assert result["sources"] == ["https://real.example/a"]
        assert result["threads"] is None
        assert result["warnings"] == []
        assert result["usage"]["input_tokens"] == 1200
        assert result["usage"]["tool_calls"] == {"web_search": 3}

    def test_an_unsubmitted_answer_is_used_and_flagged(self, tmp_path):
        result, code, _ = _run(
            ["주제", "--output-dir", str(tmp_path)],
            submit=None,
            final="# 답\n\n근거 https://real.example/a 와 https://invented.example/x",
        )
        # The citation guard never saw it, so an invented URL fails the run; the text is still returned.
        assert code == research_contract.EXIT_FAILED
        assert result["markdown"].startswith("# 답")
        assert any("unchecked" in w for w in result["warnings"])
        assert "https://invented.example/x" in result["error"]
        assert "https://real.example/a" not in result["error"]

    def test_an_unsubmitted_answer_citing_only_seen_urls_still_succeeds(self, tmp_path):
        result, code, _ = _run(
            ["주제", "--output-dir", str(tmp_path)], submit=None, final="# 답\n\n근거 https://real.example/a"
        )
        assert code == research_contract.EXIT_OK
        assert any("unchecked" in w for w in result["warnings"])

    def test_a_budget_stop_is_a_warning(self, tmp_path):
        result, code, _ = _run(["주제", "--output-dir", str(tmp_path)], stop="limit_turns")
        assert code == research_contract.EXIT_OK
        assert any("budget cap" in w for w in result["warnings"])

    def test_a_deadline_stop_after_the_report_is_a_warning(self, tmp_path):
        result, code, captured = _run(["주제", "--output-dir", str(tmp_path)], stop="cancelled")
        assert code == research_contract.EXIT_OK
        assert any("deadline" in w for w in result["warnings"])
        assert captured["kwargs"]["cancel_signal"] is not None

    def test_a_deadline_stop_before_the_report_fails(self, tmp_path):
        result, code, _ = _run(["주제", "--output-dir", str(tmp_path)], submit=None, stop="cancelled")
        assert code == research_contract.EXIT_FAILED
        assert "deadline before submitting a report" in result["error"]

    def test_an_agent_error_fails_with_the_error(self, tmp_path):
        result, code, _ = _run(["주제", "--output-dir", str(tmp_path)], raises=RuntimeError("bedrock down"))
        assert code == research_contract.EXIT_FAILED
        assert result["status"] == "failed"
        assert "bedrock down" in result["error"]

    def test_a_failure_after_publishing_still_reports_the_thread_and_the_report(self, tmp_path):
        # A thread that went out before the failure is live: a caller that can't see it re-runs.
        result, code, _ = _run(
            ["주제", "--publish", "threads", "--output-dir", str(tmp_path)],
            raises_after_submit=RuntimeError("throttled"),
        )
        assert code == research_contract.EXIT_FAILED
        assert "throttled" in result["error"]
        assert result["threads"]["published"] is True
        assert Path(result["markdown_path"]).exists()

    def test_a_budget_stop_without_a_submitted_report_fails_but_keeps_the_fragment(self, tmp_path):
        result, code, _ = _run(
            ["주제", "--output-dir", str(tmp_path)], submit=None, final="이제 검색하겠습니다", stop="limit_turns"
        )
        assert code == research_contract.EXIT_FAILED
        assert "budget cap" in result["error"]
        assert result["markdown"] == "이제 검색하겠습니다"

    def test_a_missing_tavily_key_fails_before_the_agent_runs(self, tmp_path):
        result, code, captured = _run(["주제", "--output-dir", str(tmp_path)], tavily_key="")
        assert code == research_contract.EXIT_FAILED
        assert "TAVILY_API_KEY" in result["error"]
        assert not captured["create"].called

    def test_no_report_at_all_fails(self, tmp_path):
        result, code, _ = _run(["주제", "--output-dir", str(tmp_path)], submit=None, final="   ")
        assert code == research_contract.EXIT_FAILED
        assert result["markdown_path"] is None

    def test_a_requested_publish_that_did_not_land_fails_but_keeps_the_report(self, tmp_path):
        result, code, _ = _run(["주제", "--publish", "threads", "--output-dir", str(tmp_path)])
        assert code == research_contract.EXIT_FAILED
        assert result["threads"]["published"] is False
        assert Path(result["markdown_path"]).exists()

    def test_main_prints_exactly_one_json_object(self, tmp_path, capsys):
        with patch.object(research_cli, "run", return_value=({"status": "succeeded"}, 0)):
            with pytest.raises(SystemExit) as exc:
                research_cli.main()
        assert exc.value.code == 0
        assert json.loads(capsys.readouterr().out) == {"status": "succeeded"}


class TestEveryInvocationIsBudgeted:
    """A loop that never converges is unbounded in both cost and wall time, so every invocation of the
    agent carries the shared limits."""

    def test_the_cli_passes_the_shared_limits(self, tmp_path):
        from adapters.research_agent import research_run_limits

        _, _, cap = _run(["주제", "--output-dir", str(tmp_path)])
        assert cap["kwargs"]["limits"] == research_run_limits(Config.load())

    def test_every_agent_invocation_carries_limits(self):
        # Source-level (over the AST, so a docstring mentioning a bare call doesn't count): an
        # unbounded invocation is not an error the SDK reports, it just runs until it converges.
        tree = ast.parse((REPO_ROOT / "entrypoints" / "research_run.py").read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "agent"
        ]
        assert calls
        for call in calls:
            assert "limits" in {kw.arg for kw in call.keywords}, f"line {call.lineno} invokes the agent without limits"


def test_the_run_reaches_out_only_through_the_ports_the_bootstrap_built(tmp_path):
    ports = ResearchPorts()
    seen = []

    def agent(*_args, **_kwargs):
        seen.append(current_delivery_context().ports)
        return _Result("done")

    with patch.object(research_run.bootstrap, "research_ports", return_value=ports):
        with patch.object(research_run, "resolve_secret", return_value="key"):
            with patch.object(research_run, "create_research_agent") as create:
                create.return_value.side_effect = agent
                research_run.run(["주제", "--output-dir", str(tmp_path)])
    assert seen == [ports]


def test_ports_that_cannot_be_built_still_answer_with_json(tmp_path):
    # A shell AWS_PROFILE naming a missing profile made the session raise before any JSON was printed.
    with patch.object(research_run.bootstrap, "research_ports", side_effect=RuntimeError("ProfileNotFound")):
        with patch.object(research_run, "resolve_secret", return_value="key"):
            result, code = research_run.run(["주제", "--output-dir", str(tmp_path)])
    assert code == research_contract.EXIT_FAILED and "ProfileNotFound" in result["error"]


def test_the_run_carries_the_config_the_cli_loaded(tmp_path):
    _, _, cap = _run(["주제", "--output-dir", str(tmp_path)])
    assert cap["delivery"].config is cap["create"].call_args.args[0]


def test_a_threads_preview_returns_the_thread_and_posts_nothing(tmp_path):
    import asyncio

    from adapters.threads import ThreadsPreview
    from application import research

    seen = {}

    def agent(*_args, **_kwargs):
        delivery = current_delivery_context()
        seen["threads"] = delivery.ports.threads
        delivery.seen_urls.add("real.example/a")
        asyncio.run(research.deliver_report("# 제목\n\n본문 https://real.example/a"))
        asyncio.run(research.deliver_report("소제목\n\n본문이다.\nhttps://real.example/a", "threads"))
        return _Result("done")

    with patch.object(research_run.bootstrap, "research_ports", return_value=ResearchPorts()):
        with patch.object(research_run, "resolve_secret", return_value="key"):
            with patch.object(research_run, "create_research_agent") as create:
                create.return_value.side_effect = agent
                result, code = research_run.run(["주제", "--publish", "threads-preview", "--output-dir", str(tmp_path)])
    assert isinstance(seen["threads"], ThreadsPreview)  # the run never held a real publisher
    assert code == research_contract.EXIT_OK
    assert result["threads"]["preview"] is True
    assert result["threads"]["posts"] == ["소제목\n\n본문이다.\nhttps://real.example/a"]
