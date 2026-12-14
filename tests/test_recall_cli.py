import sys
from unittest.mock import MagicMock, patch

import pytest

from domain.digest_snapshot import DigestSnapshot
from domain.models import Trend, TrendEvidence, TrendMemory
from entrypoints import recall_run as recall_cli


def _snapshot() -> dict:
    return {
        "ranked_items": [],
        "digest_result": {
            "digest_text": "",
            "ranked_items": [],
            "content": {
                "lead": "리드.",
                "items": [{"title": "스토리", "url": "http://e.com/1", "body": "본문.", "implication": "함의."}],
            },
        },
    }


class TestDigest:
    def test_a_stored_day_returns_its_lead_and_stories(self):
        store = MagicMock()
        store.get_digest.return_value = DigestSnapshot.from_dict(_snapshot())
        with patch.object(recall_cli.bootstrap, "memory_store", return_value=store):
            result, code = recall_cli.run(["digest", "2026-10-11"])
        assert code == recall_cli.EXIT_OK and result["found"] is True
        assert result["stories"][0] == {
            "title": "스토리",
            "url": "http://e.com/1",
            "body": "본문.",
            "implication": "함의.",
            "evidence": "",
            "evidence_url": "",
        }
        store.get_digest.assert_called_once_with("2026-10-11")

    def test_a_story_that_must_not_link_comes_back_without_its_url(self):
        # Broker research from Naver: the post names the broker and never links the Naver page.
        data = _snapshot()
        data["digest_result"]["content"]["items"][0].update(url="https://stock.naver.com/research/1", show_link=False)
        store = MagicMock()
        store.get_digest.return_value = DigestSnapshot.from_dict(data)
        with patch.object(recall_cli.bootstrap, "memory_store", return_value=store):
            result, _ = recall_cli.run(["digest", "2026-11-06"])
        assert result["stories"][0]["url"] == ""

    def test_an_unstored_day_succeeds_with_nothing_found(self):
        store = MagicMock()
        store.get_digest.return_value = None
        with patch.object(recall_cli.bootstrap, "memory_store", return_value=store):
            result, code = recall_cli.run(["digest", "2026-10-11"])
        assert code == recall_cli.EXIT_OK and result["found"] is False

    def test_an_unreadable_store_fails_instead_of_reading_as_empty(self):
        with patch.object(recall_cli.bootstrap, "memory_store", side_effect=RuntimeError("denied")):
            result, code = recall_cli.run(["digest", "2026-10-11"])
        assert code == recall_cli.EXIT_FAILED and "denied" in result["error"]

    def test_a_bad_date_is_rejected(self):
        result, code = recall_cli.run(["digest", "2026-13-01"])
        assert code == recall_cli.EXIT_REJECTED and result["status"] == "rejected"


class TestTrends:
    def test_trends_come_back_strongest_first(self):
        memory = TrendMemory(
            trends=[
                Trend(id="old", title="Old", evidence=[TrendEvidence(date="2026-01-01", summary="s")]),
                Trend(id="new", title="New", evidence=[TrendEvidence(date="2026-10-10", summary="s")]),
                Trend(id="none", title="No Evidence"),
            ]
        )
        store = MagicMock()
        store.read.return_value = memory.model_dump_json()
        with patch.object(recall_cli.bootstrap, "state_store", return_value=store):
            result, code = recall_cli.run(["trends"])
        assert code == recall_cli.EXIT_OK
        assert [t["title"] for t in result["trends"]] == ["New", "Old"]
        assert result["trends"][0]["latest"] == "s"


class TestBadArgumentsAreRejectedAsJson:
    # Plain argparse exited 2 with an empty stdout (usage on stderr), and -h printed help to stdout.
    @pytest.mark.parametrize("argv", [[], ["bogus"], ["trends", "extra"], ["-h"], ["digest", "2026-10-26", "x"]])
    def test_bad_arguments_come_back_rejected(self, argv, capsys):
        result, code = recall_cli.run(argv)
        assert (result["status"], code) == ("rejected", recall_cli.EXIT_REJECTED)
        assert result["error"]
        assert capsys.readouterr().out == ""


def test_the_cli_reads_through_the_runtime_by_default_and_in_process_with_local(monkeypatch, capsys):
    import recall_cli as cli

    calls = []
    monkeypatch.setattr(
        cli, "invoke_research_runtime", lambda payload: (calls.append(payload) or ({"status": "succeeded"}, 0))
    )
    monkeypatch.setattr(sys, "argv", ["recall_cli.py", "trends", "--edition", "invest"])
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 0 and calls == [{"action": "recall", "argv": ["trends", "--edition", "invest"]}]


def test_the_runtime_serves_the_recall_action(monkeypatch):
    from entrypoints import research_runtime

    monkeypatch.setattr(research_runtime.recall_run, "run", lambda argv: ({"status": "succeeded", "argv": argv}, 0))
    assert research_runtime.invoke({"action": "recall", "argv": ["digest", "2026-12-12"]}) == {
        "result": {"status": "succeeded", "argv": ["digest", "2026-12-12"]},
        "exit_code": 0,
    }


@pytest.mark.parametrize("failure", ["timeout", "refused"])
def test_a_connection_that_never_opened_says_nothing_was_sent(monkeypatch, failure):
    import httpx

    from adapters import agentcore_runtime

    for name in ("RUNTIME_ARN", "TOKEN_URL", "CLIENT_ID", "CLIENT_SECRET", "SCOPE"):
        monkeypatch.setenv(f"OMNISUMMARY_RESEARCH_{name}", "arn:aws:bedrock-agentcore:r:1:runtime/x")
    monkeypatch.setattr(agentcore_runtime, "_token", lambda settings: "t")

    def refuse(*args, **kwargs):
        raise httpx.ConnectTimeout("timed out") if failure == "timeout" else httpx.ConnectError("connection refused")

    monkeypatch.setattr(agentcore_runtime.httpx, "post", refuse)
    with pytest.raises(agentcore_runtime.RuntimeClientError) as error:
        agentcore_runtime.invoke_research_runtime({"topic": "t"})
    assert not isinstance(error.value, agentcore_runtime.RuntimeRunUnknownError)
    assert "nothing was sent" in str(error.value)
