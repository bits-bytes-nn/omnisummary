from collections import Counter
from unittest.mock import MagicMock, patch

import httpx

from adapters import research_backends
from application.evidence import gather_evidence
from domain.models import CollectedItem
from shared import SourceType
from shared.config import AgentConfig, PipelineConfig
from tests.fakes import FakeSources, StructuredLambda


async def test_a_failed_evidence_search_is_a_warning_with_backend_and_status():
    """OpenAlex answered keyless calls 429 for days, and the evidence step read that as "nothing found"."""
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    models = MagicMock()
    models.truncate_to_tokens.side_effect = lambda text, max_tokens: text
    models.get_model.return_value = StructuredLambda(
        RunnableLambda(lambda _p: AIMessage(content='{"queries": [{"index": 1, "web": "w", "papers": "p"}]}'))
    )
    sources = FakeSources(search="- R\n  URL: https://e.com/r")

    async def failing_papers(query):
        sources.failures["OpenAlex 429"] += 1
        return "Search failed: paper search returned status 429."

    sources.paper_search.side_effect = failing_papers
    item = CollectedItem(item_id="a", source_type=SourceType.RSS, title="T", url="https://s.com/a", text="b")
    with patch("application.evidence.logger.warning") as warn:
        await gather_evidence(PipelineConfig(), models, sources, [item])
    assert any(call.args[1:] == ("OpenAlex 429 x1",) for call in warn.call_args_list)


async def test_openalex_counts_its_status_and_never_logs_the_key(monkeypatch):
    monkeypatch.setenv(research_backends.OPENALEX_KEY_ENV, "secret-key-value")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(429, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        research_backends.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    failures: Counter[str] = Counter()
    config = AgentConfig(search_max_retries=2, search_retry_backoff_sec=0)
    with patch("adapters.research_backends.logger.warning") as warn:
        out = await research_backends.paper_search("q", agent_config=config, failures=failures)
    assert out.startswith("Search failed")
    assert failures == Counter({"OpenAlex 429": 1}) and len(seen) == 2
    assert seen[0].url.params["api_key"] == "secret-key-value"
    assert all("secret-key-value" not in str(call) for call in warn.call_args_list)


async def test_the_openalex_key_comes_from_ssm_when_the_env_has_none(monkeypatch):
    """The Lambdas carry no OPENALEX_API_KEY variable: the key is read from its SSM parameter, once per process."""
    calls = []

    def fake_resolve(env_var, suffix, **kwargs):
        calls.append((env_var, suffix))
        return "from-ssm"

    monkeypatch.setattr(research_backends, "resolve_secret", fake_resolve)
    assert await research_backends._openalex_key() == "from-ssm"
    assert await research_backends._openalex_key() == "from-ssm"
    assert calls == [("OPENALEX_API_KEY", "openalex-api-key")]


async def test_a_failed_key_read_is_retried_on_the_next_search(monkeypatch):
    """resolve_secret answers "" when SSM fails; keeping that sent the warm container's later searches keyless."""
    answers = iter(["", "from-ssm"])
    monkeypatch.setattr(research_backends, "resolve_secret", lambda env_var, suffix, **kwargs: next(answers))
    assert await research_backends._openalex_key() == ""
    assert await research_backends._openalex_key() == "from-ssm"
