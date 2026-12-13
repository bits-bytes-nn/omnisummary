"""Availability facts: AWS's regional catalog, the region's Bedrock model list and documentation, added to each
candidate before the editor writes. Recorded MCP answers (tests/fixtures/aws_knowledge_mcp.json); no network."""

import json
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from langchain_core.runnables import RunnableLambda

from adapters import aws_knowledge
from adapters.aws_knowledge import AwsKnowledgeAvailability
from application.availability import add_availability_facts
from application.ports import BedrockModel, Catalog, DocChunk, InferenceProfile
from domain.models import AvailabilityMatch, AvailabilityMatches, CollectedItem, RankedItem, SourceStatus
from shared.config import AvailabilityConfig, AWSConfig
from shared.constants import SourceType

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "aws_knowledge_mcp.json").read_text(encoding="utf-8"))
CONFIG = AvailabilityConfig(region="ap-northeast-2", region_name="Asia Pacific (Seoul)", language="Korean")
TODAY = date(2026, 12, 18)


def _adapter(monkeypatch, answer) -> tuple[AwsKnowledgeAvailability, list[dict]]:
    seen: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return answer(body)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        aws_knowledge.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handle), **kw)
    )
    return AwsKnowledgeAvailability(CONFIG, AWSConfig()), seen


class TestAwsKnowledgeAdapter:
    async def test_the_catalog_is_read_page_by_page_with_launch_dates(self, monkeypatch):
        pages = iter(FIXTURE["catalog_pages"])
        adapter, seen = _adapter(monkeypatch, lambda body: httpx.Response(200, json=next(pages)))
        catalog = await adapter.catalog()
        assert catalog.complete
        assert catalog.products["Quick Agents"] == "isNotExpandingIn"
        assert catalog.products["Amazon Bedrock"] == "isAvailableIn"
        assert catalog.products["direct query for Security Lake"] == "isPlannedIn (2027 Q1)"
        assert [call["params"]["arguments"].get("next_token") for call in seen] == [None, "TOKEN-2"]
        assert seen[0]["params"] == {
            "name": "aws___get_regional_availability",
            "arguments": {"resource_type": "product", "regions": ["ap-northeast-2"]},
        }

    async def test_a_catalog_cut_at_the_page_cap_says_it_is_incomplete(self, monkeypatch):
        monkeypatch.setattr(aws_knowledge, "_CATALOG_MAX_PAGES", 1)
        adapter, _ = _adapter(monkeypatch, lambda body: httpx.Response(200, json=FIXTURE["catalog_pages"][0]))
        catalog = await adapter.catalog()
        assert not catalog.complete and "Quick Agents" in catalog.products

    async def test_an_event_stream_answer_is_read_too(self, monkeypatch):
        page = FIXTURE["catalog_pages"][1]
        adapter, _ = _adapter(
            monkeypatch, lambda body: httpx.Response(200, text=f"event: message\ndata: {json.dumps(page)}\n\n")
        )
        assert "AWS Quick" in (await adapter.catalog()).products

    async def test_a_tool_error_fails_the_lookup(self, monkeypatch):
        error = {"jsonrpc": "2.0", "id": 1, "result": {"isError": True, "content": [{"type": "text", "text": "bad"}]}}
        adapter, _ = _adapter(monkeypatch, lambda body: httpx.Response(200, json=error))
        with pytest.raises(RuntimeError, match="answered an error"):
            await adapter.catalog()

    async def test_documentation_chunks_keep_title_url_and_text(self, monkeypatch):
        adapter, seen = _adapter(monkeypatch, lambda body: httpx.Response(200, json=FIXTURE["search"]))
        chunks = await adapter.search_documentation("Amazon Bedrock OpenAI supported languages", 2)
        assert [c.url for c in chunks] == [
            "https://aws.amazon.com/blogs/aws/get-started-with-openai-gpt-5-5-gpt-5-4-models-and-codex-on-amazon-bedrock/",
            "https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-openai.html",
        ]
        assert chunks[0].title and chunks[0].text
        assert seen[0]["params"]["arguments"] == {
            "search_phrase": "Amazon Bedrock OpenAI supported languages",
            "limit": 2,
        }

    def test_bedrock_models_include_those_reached_only_through_a_profile(self):
        # Shapes as ListFoundationModels / ListInferenceProfiles answered in ap-northeast-2 on 2026-12-13.
        client = MagicMock()
        client.list_foundation_models.return_value = {
            "modelSummaries": [
                {"modelId": "openai.gpt-6.2-astra", "modelName": "GPT-6.2 Astra"},
                {
                    "modelId": "anthropic.claude-sonnet-5",
                    "modelName": "Claude Sonnet 5",
                    "inferenceTypesSupported": ["ON_DEMAND", "INFERENCE_PROFILE"],
                },
            ]
        }

        def profile(profile_id, name, model_id):
            return {
                "inferenceProfileId": profile_id,
                "inferenceProfileName": name,
                "description": f"Routes requests to {name}",
                "models": [
                    {"modelArn": f"arn:aws:bedrock:::foundation-model/{model_id}"},
                    {"modelArn": f"arn:aws:bedrock:ap-northeast-2::foundation-model/{model_id}"},
                ],
            }

        client.get_paginator.return_value.paginate.return_value = [
            {
                "inferenceProfileSummaries": [
                    profile("global.openai.gpt-6.2-astra", "Global GPT-6.2 Astra", "openai.gpt-6.2-astra"),
                    profile("apac.openai.gpt-6.2-astra", "APAC GPT-6.2 Astra", "openai.gpt-6.2-astra"),
                    profile("global.zai.glm-5.4", "Global Z.AI GLM 5.4", "zai.glm-5.4"),
                ]
            }
        ]
        session = MagicMock()
        session.client.return_value = client
        with patch("adapters.aws.boto3.Session", return_value=session):
            models = AwsKnowledgeAvailability(CONFIG, AWSConfig())._bedrock_models()
        assert models["openai.gpt-6.2-astra"] == BedrockModel(
            "GPT-6.2 Astra",
            False,
            (
                InferenceProfile("global.openai.gpt-6.2-astra", "Routes requests to Global GPT-6.2 Astra"),
                InferenceProfile("apac.openai.gpt-6.2-astra", "Routes requests to APAC GPT-6.2 Astra"),
            ),
        )
        assert models["anthropic.claude-sonnet-5"] == BedrockModel("Claude Sonnet 5", True, ())
        assert models["zai.glm-5.4"] == BedrockModel(
            "Global Z.AI GLM 5.4",
            False,
            (InferenceProfile("global.zai.glm-5.4", "Routes requests to Global Z.AI GLM 5.4"),),
        )
        session.client.assert_called_once_with("bedrock", region_name="ap-northeast-2")


class _Facts:
    catalog_source = "CATALOG"
    models_source = "MODELS"
    status_legend = "LEGEND"

    def __init__(self, *, catalog=None, models=None, docs=None, fail=(), complete=True):
        products = {"AWS Quick": "isAvailableIn", "Quick Agents": "isNotExpandingIn", "Amazon Bedrock": "isAvailableIn"}
        self._catalog = Catalog(products if catalog is None else catalog, complete)
        self._models = (
            {
                "openai.gpt-6.2-astra": BedrockModel(
                    "GPT-6.2 Astra",
                    False,
                    (InferenceProfile("global.openai.gpt-6.2-astra", "Routes requests globally"),),
                ),
                "anthropic.claude-sonnet-5": BedrockModel("Claude Sonnet 5", True, ()),
            }
            if models is None
            else models
        )
        self._docs = (
            [
                DocChunk(
                    "OpenAI models on Amazon Bedrock", "https://docs.aws.amazon.com/x", "Languages: English, Korean."
                )
            ]
            if docs is None
            else docs
        )
        self.fail = set(fail)
        self.queries: list[str] = []

    async def catalog(self):
        if "catalog" in self.fail:
            raise RuntimeError("catalog down")
        return self._catalog

    async def bedrock_models(self):
        if "models" in self.fail:
            raise RuntimeError("bedrock down")
        return self._models

    async def search_documentation(self, query, limit):
        if "docs" in self.fail:
            raise RuntimeError("search down")
        self.queries.append(query)
        return self._docs[:limit]


def _models(*matches: AvailabilityMatch, seen: list | None = None) -> MagicMock:
    def answer(prompt):
        if seen is not None:
            seen.append(prompt)
        return AvailabilityMatches(matches=list(matches))

    models = MagicMock()
    models.get_model.return_value.with_structured_output.return_value = RunnableLambda(answer)
    return models


def _pool(*titles: str) -> list[RankedItem]:
    return [
        RankedItem(
            item=CollectedItem(
                source_type=SourceType.ANNOUNCEMENT, title=t, url=f"https://aws/{i}", text="Today, AWS announces it."
            ),
            score=0.8,
        )
        for i, t in enumerate(titles)
    ]


def _facts_of(ranked: RankedItem) -> str:
    return ranked.item.text.split("AVAILABILITY FACTS", 1)[1]


class TestAddAvailabilityFacts:
    async def test_exact_names_get_their_status_and_invented_ones_are_dropped(self):
        pool = _pool("AWS Quick agents")
        models = _models(
            AvailabilityMatch(index=1, title="AWS Quick agents", catalog_names=["Quick Agents", "Quick Agent Studio"])
        )
        health = await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        text = pool[0].item.text
        assert text.startswith(
            "Today, AWS announces it.\n\nAVAILABILITY FACTS for Asia Pacific (Seoul) (ap-northeast-2) and Korean, "
            "looked up 2026-12-18"
        )
        assert '- CATALOG: "Quick Agents" isNotExpandingIn' in text
        assert "Quick Agent Studio" not in text  # not in the catalog: no membership, no fact
        assert health.status is SourceStatus.OK

    async def test_a_parent_service_is_reported_as_the_parent_not_as_the_feature(self):
        # A us-east-only Bedrock feature must not read as offered in Seoul because Bedrock is.
        pool = _pool("Bedrock adds a feature")
        models = _models(
            AvailabilityMatch(index=1, title="Bedrock adds a feature", parent_catalog_names=["Amazon Bedrock"])
        )
        await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        facts = _facts_of(pool[0])
        assert "the announced service or feature has no entry of its own, so its own status there is unknown" in facts
        assert "\"Amazon Bedrock\" isAvailableIn (the parent's status, not the announced feature's)" in facts
        assert '- CATALOG: "Amazon Bedrock" isAvailableIn\n' not in facts

    async def test_an_announcement_shipping_in_all_parent_regions_is_offered_where_the_parent_is(self):
        # Owner's call 2026-12-13: "available in all Regions where Amazon SES is offered" + SES in Seoul = offered.
        pool = _pool("SES adds autonomous replies")
        models = _models(
            AvailabilityMatch(
                index=1,
                title="SES adds autonomous replies",
                parent_catalog_names=["Amazon Bedrock"],
                all_regions_of="Amazon Bedrock",
            )
        )
        await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        facts = _facts_of(pool[0])
        assert 'the announced feature is offered in ap-northeast-2 (announcement: all "Amazon Bedrock" Regions' in facts
        assert "its own status there is unknown" not in facts

    async def test_an_announcement_shipping_in_all_commercial_regions_is_offered_in_a_commercial_region(self):
        # "Available in all commercial AWS Regions": Seoul is a commercial Region, so the feature is offered there.
        pool = _pool("New console")
        models = _models(
            AvailabilityMatch(
                index=1, title="New console", parent_catalog_names=["Amazon Bedrock"], all_commercial_regions=True
            )
        )
        await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        facts = _facts_of(pool[0])
        assert "the announced feature is offered in ap-northeast-2 (announcement: all commercial AWS Regions)" in facts
        assert "its own status there is unknown" not in facts

    async def test_an_answer_naming_another_candidate_is_dropped(self):
        pool = _pool("First launch", "Second launch")
        models = _models(
            AvailabilityMatch(index=1, title="Second launch", catalog_names=["AWS Quick"]),
            AvailabilityMatch(index=2, title="Second launch", catalog_names=["Quick Agents"]),
        )
        await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        assert "AWS Quick" not in _facts_of(pool[0])
        assert '"Quick Agents" isNotExpandingIn' in _facts_of(pool[1])

    async def test_a_repeated_index_keeps_the_first_answer(self):
        pool = _pool("Launch")
        models = _models(
            AvailabilityMatch(index=1, title="Launch", catalog_names=["AWS Quick"]),
            AvailabilityMatch(index=1, title="Launch", catalog_names=["Quick Agents"]),
        )
        await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        assert '"AWS Quick"' in _facts_of(pool[0]) and "Quick Agents" not in _facts_of(pool[0])

    async def test_a_listed_model_carries_its_profiles_and_an_unlisted_one_says_so(self):
        pool = _pool("GPT-6.2 Astra on Bedrock", "GPT-6.3 Astra on Bedrock")
        models = _models(
            AvailabilityMatch(
                index=1,
                title="GPT-6.2 Astra on Bedrock",
                announces_bedrock_model=True,
                bedrock_model_ids=["openai.gpt-6.2-astra"],
            ),
            AvailabilityMatch(
                index=2,
                title="GPT-6.3 Astra on Bedrock",
                announces_bedrock_model=True,
                bedrock_model_ids=["openai.gpt-6.3-astra"],
            ),
        )
        await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        assert (
            "- MODELS: openai.gpt-6.2-astra (GPT-6.2 Astra) is NOT invocable in ap-northeast-2 on demand; it is "
            "reachable from ap-northeast-2 only through the cross-Region inference profiles "
            "global.openai.gpt-6.2-astra (Routes requests globally)"
        ) in _facts_of(pool[0])
        assert "- MODELS: the announced model is not listed" in _facts_of(pool[1])
        assert "gpt-6.3" not in _facts_of(pool[1])

    async def test_a_language_query_keeps_only_pages_about_the_product(self):
        facts = _Facts(
            docs=[
                DocChunk("OpenAI models on Amazon Bedrock", "https://docs.aws.amazon.com/b", "Languages: Korean."),
                DocChunk("Language analyzers", "https://docs.opensearch.org/a", "Arabic, Armenian"),
            ]
        )
        pool = _pool("A model")
        models = _models(
            AvailabilityMatch(index=1, title="A model", docs_query="OpenAI languages", docs_product="Amazon Bedrock")
        )
        await add_availability_facts(CONFIG, models, facts, pool, TODAY)
        text = _facts_of(pool[0])
        assert facts.queries == ["OpenAI languages"]
        assert '- AWS documentation search for Korean support ("OpenAI languages"):' in text
        assert '  page "OpenAI models on Amazon Bedrock" (https://docs.aws.amazon.com/b): Languages: Korean.' in text
        assert "opensearch" not in text

    async def test_no_page_about_the_product_says_so(self):
        pool = _pool("A model")
        models = _models(
            AvailabilityMatch(index=1, title="A model", docs_query="SES languages", docs_product="Amazon SES")
        )
        await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        assert "  no documentation page about Amazon SES was found" in _facts_of(pool[0])

    async def test_a_lookup_that_could_not_be_read_says_so_and_degrades_the_step(self):
        pool = _pool("GPT on Bedrock")
        models = _models(
            AvailabilityMatch(
                index=1,
                title="GPT on Bedrock",
                announces_bedrock_model=True,
                bedrock_model_ids=["openai.gpt-6.2-astra"],
                docs_query="q",
                docs_product="Amazon Bedrock",
            )
        )
        health = await add_availability_facts(CONFIG, models, _Facts(fail={"catalog", "docs"}), pool, TODAY)
        facts = _facts_of(pool[0])
        assert "- CATALOG: could not be read this run" in facts
        assert "no entry" not in facts
        assert "openai.gpt-6.2-astra (GPT-6.2 Astra) is NOT invocable" in facts
        assert "  could not be read this run" in facts
        assert health.status is SourceStatus.DEGRADED
        assert "regional catalog could not be read this run" in health.detail
        assert "documentation search for candidate 1 could not be read this run" in health.detail

    async def test_a_partly_read_catalog_never_says_there_is_no_entry(self):
        pool = _pool("Launch")
        health = await add_availability_facts(
            CONFIG, _models(AvailabilityMatch(index=1, title="Launch")), _Facts(complete=False), pool, TODAY
        )
        assert "has no entry in the part of the catalog read" in _facts_of(pool[0])
        assert health.status is SourceStatus.DEGRADED and "partly read" in health.detail

    async def test_the_matcher_sees_titles_the_catalog_and_the_models(self):
        seen: list = []
        await add_availability_facts(CONFIG, _models(seen=seen), _Facts(), _pool("x"), TODAY)
        human = seen[0].messages[1].content
        assert "[1] TITLE: x" in human
        assert "AWS Quick\nAmazon Bedrock\nQuick Agents" in human
        assert "openai.gpt-6.2-astra — GPT-6.2 Astra" in human

    async def test_a_failed_lookup_leaves_the_candidates_untouched_and_degrades(self):
        pool = _pool("x")
        health = await add_availability_facts(CONFIG, _models(), _Facts(fail={"catalog", "models"}), pool, TODAY)
        assert pool[0].item.text == "Today, AWS announces it."
        assert health.status is SourceStatus.DEGRADED and health.detail.startswith("no facts this run")

    async def test_a_failed_matcher_leaves_the_candidates_untouched(self):
        def fail(_):
            raise RuntimeError("bedrock")

        models = MagicMock()
        models.get_model.return_value.with_structured_output.return_value = RunnableLambda(fail)
        pool = _pool("x")
        health = await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        assert pool[0].item.text == "Today, AWS announces it."
        assert health.status is SourceStatus.DEGRADED


class TestRoutingAndScope:
    async def test_an_on_demand_model_is_invocable_in_the_region(self):
        pool = _pool("Sonnet 5 on Bedrock")
        models = _models(
            AvailabilityMatch(
                index=1,
                title="Sonnet 5 on Bedrock",
                announces_bedrock_model=True,
                bedrock_model_ids=["anthropic.claude-sonnet-5"],
            )
        )
        await add_availability_facts(CONFIG, models, _Facts(), pool, TODAY)
        assert (
            "- MODELS: anthropic.claude-sonnet-5 (Claude Sonnet 5) is invocable in ap-northeast-2 on demand (in-Region)"
        ) in _facts_of(pool[0])

    async def test_a_named_feature_keeps_only_pages_about_that_feature(self):
        facts = _Facts(
            docs=[
                DocChunk("GPT-5.5 on Amazon Bedrock", "https://aws.amazon.com/a", "Processing stays in the Region."),
                DocChunk("GPT-6.3 Astra on Amazon Bedrock", "https://docs.aws.amazon.com/b", "Languages: Korean."),
            ]
        )
        pool = _pool("A model")
        models = _models(
            AvailabilityMatch(
                index=1,
                title="A model",
                docs_query="GPT-6.3 Astra languages",
                docs_product="Amazon Bedrock",
                docs_feature="GPT-6.3 Astra",
            )
        )
        await add_availability_facts(CONFIG, models, facts, pool, TODAY)
        text = _facts_of(pool[0])
        assert "GPT-6.3 Astra on Amazon Bedrock" in text and "GPT-5.5" not in text

    async def test_the_legend_comes_from_the_provider(self):
        pool = _pool("Launch")
        await add_availability_facts(CONFIG, _models(AvailabilityMatch(index=1, title="Launch")), _Facts(), pool, TODAY)
        assert "(LEGEND):" in _facts_of(pool[0])

    async def test_language_searches_run_at_most_four_at_a_time(self):
        import asyncio

        active = peak = 0

        class Slow(_Facts):
            async def search_documentation(self, query, limit):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.01)
                active -= 1
                return []

        titles = [f"Launch {n}" for n in range(9)]
        pool = _pool(*titles)
        models = _models(
            *(
                AvailabilityMatch(index=n + 1, title=t, docs_query=f"q{n}", docs_product="AWS Quick")
                for n, t in enumerate(titles)
            )
        )
        await add_availability_facts(CONFIG, models, Slow(), pool, TODAY)
        assert peak == 4


class TestMcpRetries:
    async def test_a_429_is_retried_and_a_later_answer_is_used(self, monkeypatch):
        monkeypatch.setattr(aws_knowledge, "_BACKOFF_SEC", 0.0)
        answers = iter([httpx.Response(429), httpx.Response(200, json=FIXTURE["catalog_pages"][1])])
        adapter, seen = _adapter(monkeypatch, lambda body: next(answers))
        assert "AWS Quick" in (await adapter.catalog()).products
        assert len(seen) == 2

    async def test_a_4xx_other_than_429_is_not_retried(self, monkeypatch):
        adapter, seen = _adapter(monkeypatch, lambda body: httpx.Response(400))
        with pytest.raises(httpx.HTTPStatusError):
            await adapter.catalog()
        assert len(seen) == 1
