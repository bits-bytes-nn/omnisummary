import io
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

import research_cli
from adapters import agentcore_runtime
from adapters.agentcore_runtime import RuntimeClientError, invocation_url, invoke_research_runtime
from entrypoints import research_contract, research_run, research_runtime

ARN = "arn:aws:bedrock-agentcore:ap-northeast-2:123456789012:runtime/omnisummary_dev_research-AbCdE"


def _settings(monkeypatch):
    for name, value in (
        (agentcore_runtime.RUNTIME_ARN_ENV, ARN),
        (agentcore_runtime.TOKEN_URL_ENV, "https://auth.example/oauth2/token"),
        (agentcore_runtime.CLIENT_ID_ENV, "client"),
        (agentcore_runtime.CLIENT_SECRET_ENV, "secret-value"),
        (agentcore_runtime.SCOPE_ENV, "omnisummary-research/invoke"),
    ):
        monkeypatch.setenv(name, value)


class _Response:
    def __init__(self, status: int, body, headers=None) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = json.dumps(body) if not isinstance(body, str) else body

    def json(self):
        if isinstance(self._body, str):
            raise ValueError("not json")
        return self._body


def test_the_invocation_url_carries_the_encoded_arn_in_its_region():
    url = invocation_url(ARN)
    assert url.startswith("https://bedrock-agentcore.ap-northeast-2.amazonaws.com/runtimes/arn%3Aaws%3A")
    assert url.endswith("/invocations")


def test_a_run_takes_a_token_then_invokes_with_it(monkeypatch):
    _settings(monkeypatch)
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/oauth2/token"):
            assert kwargs["data"]["grant_type"] == "client_credentials"
            assert kwargs["auth"] == ("client", "secret-value")
            return _Response(200, {"access_token": "tok"})
        assert kwargs["headers"]["Authorization"] == "Bearer tok"
        assert len(kwargs["headers"]["X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"]) >= 33
        assert kwargs["params"] == {"qualifier": "DEFAULT"}
        return _Response(200, {"result": {"status": "succeeded"}, "exit_code": 0})

    with patch.object(httpx, "post", side_effect=post):
        result, code = invoke_research_runtime({"topic": "t", "publish": "", "edition": ""})
    assert (result, code) == ({"status": "succeeded"}, 0)
    assert len(calls) == 2


def test_a_missing_setting_names_what_to_configure(monkeypatch):
    with pytest.raises(RuntimeClientError, match="OMNISUMMARY_RESEARCH_RUNTIME_ARN"):
        invoke_research_runtime({"topic": "t"})


@pytest.mark.parametrize(
    "token, invoke, match",
    [
        (_Response(400, {"error": "invalid_client"}), None, "token request answered 400"),
        (
            _Response(200, {"access_token": "tok"}),
            _Response(424, "", {"X-Amzn-Bedrock-AgentCore-Runtime-Error": "RuntimeClientError"}),
            "424 RuntimeClientError",
        ),
        (_Response(200, {"access_token": "tok"}), _Response(200, "<html>"), "without a result"),
    ],
)
def test_a_failed_call_is_a_client_error_without_the_secret(monkeypatch, token, invoke, match):
    _settings(monkeypatch)
    with patch.object(httpx, "post", side_effect=[token, invoke] if invoke else [token]):
        with pytest.raises(RuntimeClientError, match=match) as exc:
            invoke_research_runtime({"topic": "t"})
    assert "secret-value" not in str(exc.value)


def test_settings_that_are_not_what_they_should_be_are_named(monkeypatch):
    _settings(monkeypatch)
    with patch.object(httpx, "post", return_value=_Response(200, "<html>login</html>")):
        with pytest.raises(RuntimeClientError, match=agentcore_runtime.TOKEN_URL_ENV):
            invoke_research_runtime({"topic": "t"})
    with pytest.raises(RuntimeClientError, match=agentcore_runtime.RUNTIME_ARN_ENV):
        invocation_url("omnisummary-research")


def test_an_unreadable_answer_leaves_the_run_unknown(monkeypatch):
    from adapters.agentcore_runtime import RuntimeRunUnknownError

    _settings(monkeypatch)
    with patch.object(httpx, "post", side_effect=[_Response(200, {"access_token": "tok"}), _Response(200, "<html>")]):
        with pytest.raises(RuntimeRunUnknownError):
            invoke_research_runtime({"topic": "t"})


@pytest.mark.parametrize("status", [502, 424, 408])
def test_an_answer_that_can_come_after_the_run_started_leaves_the_run_unknown(monkeypatch, status):
    """AgentCore answers 424 when the agent stalls or dies mid-run, after it may have posted."""
    from adapters.agentcore_runtime import RuntimeRunUnknownError

    _settings(monkeypatch)
    token = _Response(200, {"access_token": "tok"})
    with patch.object(httpx, "post", side_effect=[token, _Response(status, "")]):
        with pytest.raises(RuntimeRunUnknownError):
            invoke_research_runtime({"topic": "t"})


@pytest.mark.parametrize("status", [400, 403, 429])
def test_a_request_level_refusal_did_not_run(monkeypatch, status):
    from adapters.agentcore_runtime import RuntimeRunUnknownError

    _settings(monkeypatch)
    token = _Response(200, {"access_token": "tok"})
    with patch.object(httpx, "post", side_effect=[token, _Response(status, "")]):
        with pytest.raises(RuntimeClientError) as exc:
            invoke_research_runtime({"topic": "t"})
    assert not isinstance(exc.value, RuntimeRunUnknownError)


def test_the_cli_runs_on_the_runtime_by_default_and_saves_the_report(monkeypatch, tmp_path):
    seen = {}

    def remote(payload):
        seen.update(payload)
        return {
            "status": "succeeded",
            "topic": payload["topic"],
            "markdown": "# 제목\n\n본문",
            "markdown_path": None,
        }, 0

    with patch.object(research_cli, "invoke_research_runtime", side_effect=remote):
        result, code = research_cli.run(["주제", "--edition", "invest", "--output-dir", str(tmp_path)])
    assert code == 0 and seen == {"topic": "주제", "publish": "", "edition": "invest"}
    assert Path(result["markdown_path"]).read_text(encoding="utf-8") == "# 제목\n\n본문"


def test_an_unreachable_runtime_still_answers_one_json_object(tmp_path):
    with patch.object(research_cli, "invoke_research_runtime", side_effect=RuntimeClientError("not configured: X")):
        result, code = research_cli.run(["주제", "--output-dir", str(tmp_path)])
    assert code == research_contract.EXIT_FAILED and "not configured" in result["error"]


def test_rejected_input_is_rejected_before_any_call(tmp_path):
    with patch.object(research_cli, "invoke_research_runtime") as remote:
        result, code = research_cli.run(["  ", "--output-dir", str(tmp_path)])
    remote.assert_not_called()
    assert code == research_contract.EXIT_REJECTED and result["status"] == "rejected"


def test_local_runs_the_agent_in_this_process(tmp_path):
    with patch.object(research_run, "run", return_value=({"status": "succeeded"}, 0)) as local:
        with patch.object(research_cli, "invoke_research_runtime") as remote:
            research_cli.run(["--local", "주제", "--output-dir", str(tmp_path)])
    remote.assert_not_called()
    assert local.call_args.args[0] == ["주제", "--output-dir", str(tmp_path)]


def test_the_runtime_passes_the_request_as_the_cli_arguments(tmp_path):
    argv = research_runtime._argv({"topic": "-topic", "publish": "threads", "edition": "invest"}, tmp_path)
    assert argv == ["--output-dir", str(tmp_path), "--publish", "threads", "--edition", "invest", "--", "-topic"]
    assert research_contract.parse_args(argv).topic == "-topic"


def test_the_runtime_keeps_the_report_and_returns_it_inline():
    kept = {}

    class _Store:
        def write(self, key, content):
            kept[key] = content

    done = (
        {"status": "succeeded", "topic": "주제", "markdown": "# t", "markdown_path": "/tmp/x.md", "warnings": []},
        0,
    )
    with patch.object(research_run, "run", return_value=done):
        with patch.object(research_runtime.bootstrap, "state_store", return_value=_Store()):
            answer = research_runtime.invoke({"topic": "주제"})
    assert answer["exit_code"] == 0 and answer["result"]["markdown"] == "# t"
    assert answer["result"]["markdown_path"] is None
    [(key, content)] = kept.items()
    assert key.startswith("research/") and key.endswith(".md") and content == "# t"


def _call(method: str, path: str, body: bytes = b"") -> tuple[int, dict]:
    """One request through the handler, without a socket (tests have no network)."""
    handler = research_runtime._Handler.__new__(research_runtime._Handler)
    handler.path, handler.rfile, handler.wfile = path, io.BytesIO(body), io.BytesIO()
    handler.headers = {"Content-Length": str(len(body))}
    sent = {}
    handler.send_response = lambda status: sent.update(status=status)
    handler.send_header = lambda *_: None
    handler.end_headers = lambda: None
    getattr(handler, f"do_{method}")()
    return sent["status"], json.loads(handler.wfile.getvalue())


def test_the_runtime_serves_ping_and_invocations():
    assert _call("GET", "/ping") == (200, {"status": "Healthy"})
    with patch.object(research_runtime, "invoke", return_value={"result": {"status": "succeeded"}, "exit_code": 0}):
        assert _call("POST", "/invocations", json.dumps({"topic": "t"}).encode()) == (
            200,
            {"result": {"status": "succeeded"}, "exit_code": 0},
        )
    status, body = _call("POST", "/invocations", b"[1]")
    assert status == 200 and body["result"]["status"] == "rejected"
    assert _call("GET", "/other")[0] == 404


def test_ping_is_busy_while_a_run_is_in_flight():
    seen = []

    def invoke(_payload):
        seen.append(_call("GET", "/ping")[1]["status"])
        return {"result": {"status": "succeeded"}, "exit_code": 0}

    with patch.object(research_runtime, "invoke", side_effect=invoke):
        _call("POST", "/invocations", b'{"topic": "t"}')
    assert seen == ["HealthyBusy"] and _call("GET", "/ping")[1] == {"status": "Healthy"}


def test_the_runtime_client_needs_no_agent_framework():
    """research_cli.py without --local runs on the base install: the agent framework is the research extra."""
    import subprocess
    import sys

    probe = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('strands', 'strands_tools'):\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import research_cli\n"
    )
    root = Path(__file__).resolve().parent.parent
    done = subprocess.run([sys.executable, "-c", probe], cwd=root, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


def test_the_run_is_stopped_at_its_deadline():
    """The SDK's limits bound turns and tokens, never time: the run is cancelled at the wall-clock deadline."""
    import threading
    import time

    def agent(prompt, limits=None, cancel_signal: threading.Event | None = None):
        assert cancel_signal is not None and cancel_signal.wait(5), "the deadline never cancelled the run"
        return type("R", (), {"stop_reason": research_run.CANCELLED})()

    started = time.monotonic()
    result = research_run._run_until_deadline(agent, "topic", research_run.Config(), time.monotonic() + 0.2)
    assert result.stop_reason == "cancelled"
    assert time.monotonic() - started < 3


def test_the_client_waits_past_the_server_deadline_and_under_the_quota():
    from shared.config import AgentConfig

    assert AgentConfig().research_max_seconds < agentcore_runtime._INVOKE_TIMEOUT_SEC < 15 * 60


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("closed")])
def test_a_sent_call_without_an_answer_is_a_run_of_unknown_outcome(monkeypatch, error):
    _settings(monkeypatch)
    with patch.object(httpx, "post", side_effect=[_Response(200, {"access_token": "tok"}), error]):
        with pytest.raises(agentcore_runtime.RuntimeRunUnknownError):
            invoke_research_runtime({"topic": "t"})


@pytest.mark.parametrize("publish, warned", [("", False), ("threads", True)])
def test_an_unanswered_run_says_it_may_still_finish_and_post(tmp_path, publish, warned):
    argv = ["topic", "--output-dir", str(tmp_path)] + (["--publish", publish] if publish else [])
    with patch.object(
        research_cli, "invoke_research_runtime", side_effect=agentcore_runtime.RuntimeRunUnknownError("ReadTimeout")
    ):
        result, code = research_cli.run(argv)
    assert code == 1 and result["status"] == "failed"
    assert "may still be finishing" in result["error"] and "digest_state/research/" in result["error"]
    assert ("do NOT re-run" in result["error"]) is warned


def test_a_non_http_request_logs_one_short_warning_without_its_bytes(caplog, monkeypatch):
    import logging

    monkeypatch.setattr(research_runtime, "_non_http_logged", False)
    caplog.set_level(logging.INFO)
    for port in (5000, 5001):  # a handler per connection, as ThreadingHTTPServer builds them
        handler = research_runtime._Handler.__new__(research_runtime._Handler)
        handler.client_address = ("10.0.0.1", port)
        handler.requestline = "\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03garbage"
        handler.log_message("code %d, message %s", 400, "Bad request version ('\x16\x03')")
        handler.log_message('"%s" %s %s', handler.requestline, "400", "-")
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert "\x16" not in caplog.text
    caplog.clear()
    handler = research_runtime._Handler.__new__(research_runtime._Handler)
    handler.client_address = ("10.0.0.1", 5000)
    handler.requestline = "POST /invocations HTTP/1.1"
    handler.log_message('"%s" %s %s', handler.requestline, "200", "-")
    assert [r.levelno for r in caplog.records] == [logging.INFO]


def test_the_one_run_model_switch_is_reported_as_ignored_on_the_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNISUMMARY_MODELS", "openai.gpt-6.2-sol")
    with patch.object(research_cli, "invoke_research_runtime", return_value=({"markdown": "", "warnings": []}, 0)):
        result, _ = research_cli.run(["주제", "--output-dir", str(tmp_path)])
    assert any("OMNISUMMARY_MODELS is ignored" in w for w in result["warnings"])
