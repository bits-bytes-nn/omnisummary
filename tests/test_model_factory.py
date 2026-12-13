import copy
import json
from unittest.mock import MagicMock, patch

import pytest

from adapters.bedrock import BedrockLanguageModelFactory
from shared.config import AWSConfig, ModelsConfig
from shared.models import (
    BUILTIN_MODELS,
    CLAUDE_HAIKU_5_5,
    CLAUDE_OPUS_5_5,
    CLAUDE_SONNET_4_6,
    CLAUDE_SONNET_5_5,
    GPT_6_1_SOL,
    GPT_6_1_TERRA,
    OPUS_5_5_PRICE,
    SONNET_5_5_PRICE,
    ModelStage,
)


def _factory(client=None, models: ModelsConfig | None = None):
    with patch("adapters.bedrock.boto3.Session") as session:
        session.return_value.client.return_value = client or MagicMock()
        session.return_value.region_name = "us-west-2"
        session.return_value.profile_name = None
        return BedrockLanguageModelFactory(aws=AWSConfig(), models=models or ModelsConfig(), region_name="us-west-2")


class TestCountTokens:
    def test_always_counts_with_supported_base_model_id(self):
        # CountTokens only works on some base models; we always count with the supported Sonnet
        # base id (shared tokenizer), never the caller's model, and strip any cross-region prefix.
        client = MagicMock()
        client.count_tokens.return_value = {"inputTokens": 42}
        f = _factory(client)
        assert f.count_tokens("some text") == 42
        assert client.count_tokens.call_args.kwargs["modelId"] == CLAUDE_SONNET_4_6

    def test_falls_back_to_char_estimate_on_api_error(self):
        client = MagicMock()
        client.count_tokens.side_effect = RuntimeError("throttled")
        f = _factory(client)
        assert f.count_tokens("x" * 40) == 40  # one token per character: Korean counts about that

    def test_truncate_to_tokens_fits_in_a_few_calls(self):
        client = MagicMock()
        # token count ≈ chars/5 for this fake, so a 1000-char text over a 20-token budget truncates
        client.count_tokens.side_effect = lambda modelId, input: {
            "inputTokens": len(input["converse"]["messages"][0]["content"][0]["text"]) // 5
        }
        f = _factory(client)
        out = f.truncate_to_tokens("가 " * 500, 20)
        assert len(out) < 1000
        assert f.count_tokens(out) <= 20
        assert client.count_tokens.call_count <= 4  # the whole text, a cut or two; was ~11 for this text

    def test_truncate_lands_under_when_tokens_are_denser_at_the_start(self):
        client = MagicMock()

        def count(modelId, input):
            text = input["converse"]["messages"][0]["content"][0]["text"]
            return {"inputTokens": len(text[:200]) + len(text[200:]) // 8}

        client.count_tokens.side_effect = count
        f = _factory(client)
        out = f.truncate_to_tokens("가 " * 2000, 150)
        assert f.count_tokens(out) <= 150

    def test_truncate_returns_text_when_within_budget(self):
        client = MagicMock()
        client.count_tokens.return_value = {"inputTokens": 5}
        f = _factory(client)
        assert f.truncate_to_tokens("short", 100) == "short"

    def test_count_tokens_memoizes_identical_text(self):
        # The same text is counted many times (prompt building across stages, truncate's binary
        # search); repeat calls must hit the instance cache, not re-bill the Bedrock API.
        client = MagicMock()
        client.count_tokens.return_value = {"inputTokens": 7}
        f = _factory(client)
        assert f.count_tokens("repeated") == 7
        assert f.count_tokens("repeated") == 7
        assert client.count_tokens.call_count == 1  # second call served from cache

    def test_count_tokens_degrades_after_first_failure(self):
        # After CountTokens fails once, the rest of the run must use the char estimate WITHOUT
        # hammering the failing API — otherwise truncate's binary search amplifies one blip into
        # a storm of failing round-trips.
        client = MagicMock()
        client.count_tokens.side_effect = RuntimeError("throttled")
        f = _factory(client)
        assert f.count_tokens("a" * 40) == 40  # first: tries API, fails, estimates
        assert f.count_tokens("b" * 80) == 80  # second: short-circuits to estimate
        assert f.count_tokens("c" * 12) == 12
        assert client.count_tokens.call_count == 1  # API called only once, then degraded


NO_FORCED_TOOL_CHOICE = [
    CLAUDE_OPUS_5_5,
    CLAUDE_SONNET_5_5,
]
PROFILE_ARN = "arn:aws:bedrock:us-west-2:1:application-inference-profile/abc"


class TestRequestGating:
    """What the factory sends per model. The flags were verified against Converse (temperature and
    forced tool_choice return ValidationException where the registry says so), so these pin the
    request shape rather than restating the table."""

    @pytest.mark.parametrize("model", [m for m in BUILTIN_MODELS if m != CLAUDE_SONNET_4_6])
    def test_temperature_is_never_sent(self, model):
        cfg = _factory()._build_model_config(BUILTIN_MODELS[model], f"global.{model}", temperature=0.7)
        assert "temperature" not in cfg

    def test_the_counting_model_still_takes_temperature(self):
        info = BUILTIN_MODELS[CLAUDE_SONNET_4_6]
        cfg = _factory()._build_model_config(info, "anthropic.claude-sonnet-4-6")
        assert cfg["temperature"] == BedrockLanguageModelFactory.DEFAULT_TEMPERATURE
        assert "model_kwargs" not in cfg

    @pytest.mark.parametrize("resolved", ["global", "arn"])
    @pytest.mark.parametrize("model", NO_FORCED_TOOL_CHOICE, ids=str)
    def test_tool_choice_is_limited_to_auto_for_any_resolved_id(self, model, resolved):
        resolved_id = PROFILE_ARN if resolved == "arn" else f"global.{model}"
        cfg = _factory()._build_model_config(BUILTIN_MODELS[model], resolved_id)
        assert cfg["supports_tool_choice_values"] == ("auto",)

    @pytest.mark.parametrize("resolved", ["global", "arn"])
    @pytest.mark.parametrize(
        "model",
        [CLAUDE_SONNET_4_6, CLAUDE_HAIKU_5_5, GPT_6_1_SOL],
        ids=str,
    )
    def test_models_that_accept_forced_tool_choice_say_so_for_any_resolved_id(self, model, resolved):
        # langchain-aws infers () for an ARN and for every GPT id: structured output then went unforced
        # and GPT answered in prose, which parsed as None.
        resolved_id = PROFILE_ARN if resolved == "arn" else f"global.{model}"
        cfg = _factory()._build_model_config(BUILTIN_MODELS[model], resolved_id)
        assert cfg["supports_tool_choice_values"] == ("auto", "any", "tool")

    @pytest.mark.parametrize("model", [CLAUDE_OPUS_5_5, CLAUDE_HAIKU_5_5])
    def test_a_medium_default_effort_is_pinned_to_high(self, model):
        cfg = _factory()._build_model_config(BUILTIN_MODELS[model], f"global.{model}")
        assert cfg["additional_model_request_fields"] == {"output_config": {"effort": "high"}}

    @pytest.mark.parametrize("model", [GPT_6_1_SOL, GPT_6_1_TERRA])
    def test_gpt_effort_goes_in_its_own_field(self, model):
        # GPT rejects output_config ("Unknown parameter: 'output_config'").
        cfg = _factory()._build_model_config(BUILTIN_MODELS[model], f"global.{model}")
        assert cfg["additional_model_request_fields"] == {"reasoning": {"effort": "high"}}

    @pytest.mark.parametrize("model", [CLAUDE_SONNET_4_6, CLAUDE_SONNET_5_5])
    def test_a_high_default_effort_sends_nothing(self, model):
        cfg = _factory()._build_model_config(BUILTIN_MODELS[model], f"global.{model}")
        assert "additional_model_request_fields" not in cfg


class TestStructuredOutputRequest:
    """application/visual_generator.py builds the brief with with_structured_output, which forces the schema tool
    whenever langchain-aws believes the model allows it. Drives the real ChatBedrockConverse against a
    mocked Converse client and asserts on the request that would go over the wire."""

    TOOL_USE_RESPONSE = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "t1",
                            "name": "VisualBrief",
                            "input": {"title": "T", "prompt": "P", "orientation": "square"},
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }

    def _converse_request(self, model: str, resolved: str) -> dict:
        from adapters.bedrock import BedrockCrossRegionModelHelper as H
        from domain.models import VisualBrief

        client = MagicMock()
        # A fresh copy per call: the response parser pops keys off the dict it is given.
        client.converse.side_effect = lambda **_: copy.deepcopy(self.TOOL_USE_RESPONSE)
        f = _factory(client, ModelsConfig(stages={ModelStage.VISUAL_SYNOPSIS: model}))
        with patch.object(H, "get_cross_region_model_id", return_value=resolved):
            with patch("boto3.client", return_value=MagicMock()):
                llm = f.get_model(ModelStage.VISUAL_SYNOPSIS)
        brief = llm.with_structured_output(VisualBrief).invoke("draw it")
        assert isinstance(brief, VisualBrief)
        return client.converse.call_args.kwargs

    @pytest.mark.parametrize("resolved", ["global", "arn"])
    @pytest.mark.parametrize("model", NO_FORCED_TOOL_CHOICE, ids=str)
    def test_no_forced_tool_choice_and_no_sampling_params(self, model, resolved):
        request = self._converse_request(model, PROFILE_ARN if resolved == "arn" else f"global.{model}")
        assert "toolChoice" not in request["toolConfig"]
        assert [t["toolSpec"]["name"] for t in request["toolConfig"]["tools"]] == ["VisualBrief"]
        assert "temperature" not in request["inferenceConfig"]
        assert request.get("additionalModelRequestFields") == (BUILTIN_MODELS[model].request_fields() or None)

    @pytest.mark.parametrize("resolved", ["global", "arn"])
    @pytest.mark.parametrize("model", [CLAUDE_SONNET_4_6, GPT_6_1_SOL])
    def test_a_model_that_accepts_forced_tool_choice_gets_it(self, model, resolved):
        request = self._converse_request(model, PROFILE_ARN if resolved == "arn" else f"global.{model}")
        assert request["toolConfig"]["toolChoice"] == {"tool": {"name": "VisualBrief"}}


class TestModelClassConstructorSurface:
    """Every other test here asserts on the config DICT, so a langchain-aws upgrade that renamed or
    dropped a kwarg still passed the whole suite — nothing ever fed the dict to the real class. Both
    ChatBedrockConverse sets pydantic extra="forbid", so actually constructing it
    is what turns a silent framework break into a red build. No network: the boto client is a mock."""

    CASES = [(model, {}) for model in BUILTIN_MODELS]

    def test_every_built_config_constructs_the_model_class(self):
        from langchain_aws import ChatBedrockConverse

        f = _factory()
        # conftest's hermetic_env blocks boto3.client outright; the class builds one in a validator,
        # so opt in with a mock. Still no network — nothing is invoked.
        with patch("boto3.client", return_value=MagicMock()):
            for model, kwargs in self.CASES:
                info = BUILTIN_MODELS[model]
                cfg = f._build_model_config(info, model, stage="ranking", **kwargs)
                ChatBedrockConverse(**cfg)  # raises on an unknown/renamed kwarg

    def test_the_application_profile_arn_config_constructs(self):
        # The ARN path adds `provider`, which only exists on the converse class — and it is the path
        # that only runs in a deployed account, so a break here would surface in production first.
        from langchain_aws import ChatBedrockConverse

        f = _factory()
        info = BUILTIN_MODELS[CLAUDE_SONNET_4_6]
        cfg = f._build_model_config(
            info, "arn:aws:bedrock:us-west-2:1:application-inference-profile/abc", stage="digest"
        )
        with patch("boto3.client", return_value=MagicMock()):
            ChatBedrockConverse(**cfg)


class TestTokenUsageAttribution:
    """Cost Explorer bills per MODEL, and several pipeline stages share one model — so a token total
    could not be traced to the stage that spent it. Every model carries a usage logger tagged with
    its stage; telemetry must never be able to fail a generation."""

    def test_stage_tagged_usage_logger_is_attached(self):
        from adapters.bedrock import _TokenUsageLogger

        f = _factory()
        info = BUILTIN_MODELS[CLAUDE_SONNET_4_6]
        cfg = f._build_model_config(info, "global.anthropic.claude-sonnet-4-6", stage="ranking")
        loggers = [c for c in cfg["callbacks"] if isinstance(c, _TokenUsageLogger)]
        assert [h.stage for h in loggers] == ["ranking"]
        assert loggers[0].model_id == "global.anthropic.claude-sonnet-4-6"

    def test_untagged_call_is_labelled_rather_than_dropped(self):
        from adapters.bedrock import _TokenUsageLogger

        f = _factory()
        info = BUILTIN_MODELS[CLAUDE_SONNET_4_6]
        cfg = f._build_model_config(info, "global.anthropic.claude-sonnet-4-6")
        assert [c.stage for c in cfg["callbacks"] if isinstance(c, _TokenUsageLogger)] == ["unattributed"]

    def test_a_caller_supplied_callback_is_kept(self):
        from adapters.bedrock import _TokenUsageLogger

        mine = MagicMock()
        f = _factory()
        info = BUILTIN_MODELS[CLAUDE_SONNET_4_6]
        cfg = f._build_model_config(info, "global.anthropic.claude-sonnet-4-6", callbacks=[mine], stage="digest")
        assert mine in cfg["callbacks"]
        assert any(isinstance(c, _TokenUsageLogger) for c in cfg["callbacks"])

    def test_a_response_without_usage_metadata_is_survivable(self):
        from adapters.bedrock import _TokenUsageLogger

        handler = _TokenUsageLogger("digest", "global.anthropic.claude-sonnet-4-6")
        handler.on_llm_end(MagicMock(generations=[], llm_output=None))  # must not raise
        handler.on_llm_end(object())  # not even the expected shape

    def test_usage_is_priced_with_cache_traffic_at_its_own_rate(self, monkeypatch, capsys):
        from adapters import bedrock

        logged = []
        monkeypatch.setattr(bedrock.logger, "info", lambda msg, *a: logged.append(msg % a))
        monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "fn")
        handler = bedrock._TokenUsageLogger("ranking", "anthropic.claude-opus-5-5", OPUS_5_5_PRICE)
        message = MagicMock(
            usage_metadata={
                "input_tokens": 1_000_000,
                "output_tokens": 100_000,
                "input_token_details": {"cache_read": 400_000, "cache_creation": 100_000},
            }
        )
        handler.on_llm_end(MagicMock(generations=[[MagicMock(message=message)]]))
        # 500k uncached x $4 + 400k read x $0.20 + 100k write x $5 + 100k out x $20
        assert logged == [
            "LLM usage stage=ranking model=anthropic.claude-opus-5-5 input=1000000 output=100000 "
            "cache_read=400000 cache_write=100000 usd=4.5800"
        ]
        record = json.loads(capsys.readouterr().out)
        assert record["LLMCostUSD"] == pytest.approx(4.58)
        assert record["spend_stage"] == "ranking"

    def test_cache_writes_reported_per_ttl_are_still_priced_as_writes(self, monkeypatch):
        from adapters import bedrock

        logged = []
        monkeypatch.setattr(bedrock.logger, "info", lambda msg, *a: logged.append(msg % a))
        handler = bedrock._TokenUsageLogger("digest", "anthropic.claude-sonnet-5-5", SONNET_5_5_PRICE)
        details = {"cache_read": 0, "cache_creation": 0, "ephemeral_5m_input_tokens": 1_000_000}
        message = MagicMock(
            usage_metadata={"input_tokens": 1_000_000, "output_tokens": 0, "input_token_details": details}
        )
        handler.on_llm_end(MagicMock(generations=[[MagicMock(message=message)]]))
        assert logged[0].endswith("cache_write=1000000 usd=2.5000")

    def test_spend_is_not_printed_outside_lambda(self, monkeypatch, capsys):
        from adapters.metrics import emit_spend

        monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
        emit_spend("llm", "fact-check", "m", 0.1, {})
        assert capsys.readouterr().out == ""

    def test_every_stage_model_is_priced(self):
        # A stage on an unpriced model logs tokens with no dollar figure, and the report undercounts.
        # CountTokens is free and logs no usage.
        models = ModelsConfig()
        stages = [stage for stage in ModelStage if stage is not ModelStage.TOKEN_COUNT]
        assert all(models.info(models.for_stage(stage)).price for stage in stages)


class TestApplicationProfileResolution:
    """On-demand Bedrock has no taggable resource, so token spend is unattributable in a shared
    account. The resolver prefers this project's tagged APPLICATION inference profile — and because
    resolution happens in one place, both the LangChain factory and the Strands research agent get
    it. It must degrade silently: cost reporting may never stop a generation."""

    def test_profile_name_is_deterministic_and_slugged(self):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        name = H.application_profile_name(CLAUDE_OPUS_5_5, "omnisummary", "dev")
        assert name == "omnisummary-dev-anthropic-claude-opus-5-5"
        # dots and colons in a model id are not valid in a profile name
        name = H.application_profile_name(CLAUDE_OPUS_5_5, "omnisummary", "prod")
        assert name.startswith("omnisummary-prod-") and "." not in name and ":" not in name

    def test_the_resolver_looks_up_the_name_the_script_creates(self, monkeypatch):
        # put_inference_profiles names profiles from config; the Lambda resolver from the env CDK
        # sets from the same config. A prod Lambda must look for the prod-named profile.
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        monkeypatch.setenv("PROJECT_NAME", "omnisummary")
        monkeypatch.setenv("STAGE", "prod")
        wanted = H.application_profile_name(CLAUDE_OPUS_5_5, "omnisummary", "prod")
        client = MagicMock()
        client.get_paginator.return_value.paginate.return_value = [
            {"inferenceProfileSummaries": [{"inferenceProfileName": wanted, "inferenceProfileArn": "arn:prod"}]}
        ]
        session = MagicMock()
        session.client.return_value = client
        assert H._application_profile_arn(session, CLAUDE_OPUS_5_5, "us-west-2", "fb", AWSConfig()) == "arn:prod"

    def test_a_local_run_bills_to_the_injected_configs_local_profile(self, monkeypatch):
        # The project and stage come from the config the composition root hands in, not a second,
        # edition-less Config.load() inside the adapter.
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        monkeypatch.delenv("PROJECT_NAME", raising=False)
        monkeypatch.delenv("STAGE", raising=False)
        wanted = H.application_profile_name(CLAUDE_OPUS_5_5, "other", "prod-local")
        client = MagicMock()
        client.get_paginator.return_value.paginate.return_value = [
            {"inferenceProfileSummaries": [{"inferenceProfileName": wanted, "inferenceProfileArn": "arn:local"}]}
        ]
        session = MagicMock()
        session.client.return_value = client
        aws = AWSConfig(project_name="other", stage="prod")
        assert H._application_profile_arn(session, CLAUDE_OPUS_5_5, "us-west-2", "fb", aws) == "arn:local"

    def test_matching_profile_is_preferred(self, monkeypatch):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        monkeypatch.setenv("PROJECT_NAME", "omnisummary")
        monkeypatch.setenv("STAGE", "dev")
        arn = "arn:aws:bedrock:us-west-2:1:application-inference-profile/abc"
        client = MagicMock()
        client.get_paginator.return_value.paginate.return_value = [
            {
                "inferenceProfileSummaries": [
                    {"inferenceProfileName": "someone-elses", "inferenceProfileArn": "arn:other"},
                    {"inferenceProfileName": "omnisummary-dev-anthropic-claude-opus-5-5", "inferenceProfileArn": arn},
                ]
            }
        ]
        session = MagicMock()
        session.client.return_value = client
        got = H._application_profile_arn(session, CLAUDE_OPUS_5_5, "us-west-2", "fallback-id", AWSConfig())
        assert got == arn

    def test_absent_profile_keeps_the_system_defined_id(self, monkeypatch):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        monkeypatch.setenv("PROJECT_NAME", "omnisummary")
        client = MagicMock()
        client.get_paginator.return_value.paginate.return_value = [{"inferenceProfileSummaries": []}]
        session = MagicMock()
        session.client.return_value = client
        assert (
            H._application_profile_arn(session, CLAUDE_SONNET_4_6, "us-west-2", "global.anthropic.x", AWSConfig())
            == "global.anthropic.x"
        )

    def test_a_failed_lookup_keeps_the_system_defined_id_and_is_not_cached(self, monkeypatch):
        # Cached, one throttled lookup pinned a warm container to an id Converse may refuse.
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        monkeypatch.setattr(H, "_resolution_cache", {})
        monkeypatch.setattr(H, "_resolve", staticmethod(lambda *a: "global.anthropic.x"))
        session = MagicMock()
        session.client.side_effect = RuntimeError("ThrottlingException")
        model = CLAUDE_SONNET_4_6
        assert H.get_cross_region_model_id(session, model, "us-west-2", AWSConfig()) == "global.anthropic.x"
        assert H._resolution_cache == {}

    def test_an_arn_model_id_names_its_provider(self):
        # ChatBedrockConverse refuses an ARN without a provider ("Model provider should be supplied
        # when passing a model ARN as model_id"), which is exactly what a profile ARN is.
        f = _factory()
        info = BUILTIN_MODELS[CLAUDE_SONNET_4_6]
        cfg = f._build_model_config(info, "arn:aws:bedrock:us-west-2:1:application-inference-profile/abc")
        assert cfg["provider"] == "anthropic"
        assert "provider" not in f._build_model_config(info, "global.anthropic.claude-sonnet-4-6")
        gpt = BUILTIN_MODELS[GPT_6_1_SOL]
        assert f._build_model_config(gpt, PROFILE_ARN)["provider"] == "openai"


def _resolution_client(*available: str) -> MagicMock:
    """A bedrock control-plane client whose SYSTEM_DEFINED profiles are exactly `available`, and
    which has no APPLICATION profile (so resolution stops at the system-defined id)."""
    client = MagicMock()
    client.list_inference_profiles.return_value = {
        "inferenceProfileSummaries": [{"inferenceProfileId": profile_id} for profile_id in available]
    }
    client.get_paginator.return_value.paginate.return_value = [{"inferenceProfileSummaries": []}]
    return client


def _session(client: MagicMock) -> MagicMock:
    session = MagicMock()
    session.client.return_value = client
    return session


class TestCrossRegionResolution:
    """Which model id every stage actually bills against. The global/regional/standard ladder and its
    broad except decide that, and nothing exercised them: get_model is mocked in every consumer test.
    A ladder that silently always returned the standard id would look identical in the logs."""

    MODEL = CLAUDE_SONNET_4_6

    def test_a_global_profile_wins(self):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        client = _resolution_client(f"global.{self.MODEL}", f"us.{self.MODEL}")
        assert (
            H.get_cross_region_model_id(_session(client), self.MODEL, "us-west-2", AWSConfig())
            == f"global.{self.MODEL}"
        )

    def test_the_regional_profile_is_the_second_choice(self):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        client = _resolution_client(f"us.{self.MODEL}")
        assert H.get_cross_region_model_id(_session(client), self.MODEL, "us-west-2", AWSConfig()) == f"us.{self.MODEL}"

    def test_asia_pacific_regions_use_the_apac_prefix(self):
        # ap-northeast-2's profiles are named apac.*, not ap.* — the one region family whose prefix
        # is not the first two characters of its name.
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        client = _resolution_client(f"apac.{self.MODEL}")
        assert (
            H.get_cross_region_model_id(_session(client), self.MODEL, "ap-northeast-2", AWSConfig())
            == f"apac.{self.MODEL}"
        )

    def test_other_regions_use_their_two_letter_prefix(self):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        client = _resolution_client(f"eu.{self.MODEL}")
        assert H.get_cross_region_model_id(_session(client), self.MODEL, "eu-west-1", AWSConfig()) == f"eu.{self.MODEL}"

    def test_no_cross_region_profile_falls_back_to_the_standard_id(self):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        client = _resolution_client()
        assert H.get_cross_region_model_id(_session(client), self.MODEL, "us-west-2", AWSConfig()) == self.MODEL

    def test_a_denied_listing_falls_back_to_the_standard_id(self):
        # ListInferenceProfiles is denied / throttled: the digest must still run against the plain
        # model id rather than fail at model construction.
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        client = MagicMock()
        client.list_inference_profiles.side_effect = RuntimeError("AccessDenied")
        client.get_paginator.return_value.paginate.return_value = [{"inferenceProfileSummaries": []}]
        assert H.get_cross_region_model_id(_session(client), self.MODEL, "us-west-2", AWSConfig()) == self.MODEL

    def test_resolution_is_cached_per_model_and_region(self):
        # ranker/digest/trend/refine each build a model; without the cache every build pays the
        # round-trip (and re-risks the AccessDenied path).
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        client = _resolution_client(f"global.{self.MODEL}")
        session = _session(client)
        H.get_cross_region_model_id(session, self.MODEL, "us-west-2", AWSConfig())
        H.get_cross_region_model_id(session, self.MODEL, "us-west-2", AWSConfig())
        assert client.list_inference_profiles.call_count == 1
        H.get_cross_region_model_id(session, self.MODEL, "eu-west-1", AWSConfig())  # a different region is not cached
        assert client.list_inference_profiles.call_count > 1


class TestGetModel:
    """The public entry point every stage calls. Consumer tests all mock it, so nothing asserted
    which model class it builds or that the resolved id reaches the model."""

    @staticmethod
    def _built(stage: ModelStage, resolved: str, models: ModelsConfig | None = None, **kwargs):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        f = _factory(models=models)
        with patch.object(H, "get_cross_region_model_id", return_value=resolved):
            with patch("boto3.client", return_value=MagicMock()):
                return f.get_model(stage, **kwargs)

    def test_a_cross_region_id_builds_the_converse_class_with_that_id(self):
        from langchain_aws import ChatBedrockConverse

        resolved = f"global.{CLAUDE_SONNET_5_5}"
        model = self._built(ModelStage.DIGEST, resolved)
        assert isinstance(model, ChatBedrockConverse)
        assert model.model_id == resolved

    def test_the_stage_reaches_the_usage_logger(self):
        # The bill is per MODEL and several stages share one, so the stage tag is the only way a
        # token total is attributable at all.
        from adapters.bedrock import _TokenUsageLogger

        model = self._built(ModelStage.RANKING, "global.anthropic.claude-sonnet-5-5")
        loggers = [c for c in (model.callbacks or []) if isinstance(c, _TokenUsageLogger)]
        assert [c.stage for c in loggers] == ["ranking"]

    def test_the_stage_resolves_to_its_configured_model(self):
        from adapters.bedrock import BedrockCrossRegionModelHelper as H

        f = _factory(models=ModelsConfig(stages={ModelStage.RANKING: CLAUDE_OPUS_5_5}))
        with patch.object(H, "get_cross_region_model_id", return_value="resolved") as resolve:
            with patch("boto3.client", return_value=MagicMock()):
                f.get_model(ModelStage.RANKING)
                f.get_model(ModelStage.DIGEST)
        assert [c.args[1] for c in resolve.call_args_list] == [CLAUDE_OPUS_5_5, CLAUDE_SONNET_5_5]
        assert f.model_id(ModelStage.RANKING) == CLAUDE_OPUS_5_5

    def test_a_model_added_in_config_is_built_with_its_flags_and_price(self, monkeypatch, capsys):
        new = "anthropic.claude-new"
        models = ModelsConfig(
            stages={ModelStage.DIGEST: new},
            registry={
                new: {
                    "provider": "anthropic",
                    "max_output_tokens": 32000,
                    "supports_forced_tool_choice": False,
                    "effort": "high",
                    "price": {"input": 1.0, "output": 2.0, "cache_read": 0.1, "cache_write": 1.25},
                }
            },
        )
        model = self._built(ModelStage.DIGEST, f"global.{new}", models)
        assert model.max_tokens == 32000
        assert model.supports_tool_choice_values == ("auto",)
        assert model.additional_model_request_fields == {"output_config": {"effort": "high"}}
        from adapters.bedrock import _TokenUsageLogger

        usage_logger = next(c for c in model.callbacks if isinstance(c, _TokenUsageLogger))
        assert (usage_logger.stage, usage_logger.model_id, usage_logger.price) == (
            "digest",
            new,
            models.info(new).price,
        )


def test_a_failed_cross_region_lookup_is_not_cached(monkeypatch):
    from adapters.bedrock import BedrockCrossRegionModelHelper as H

    monkeypatch.setattr(H, "_resolution_cache", {})
    monkeypatch.setattr(H, "_application_profile_arn", staticmethod(lambda session, model, region, resolved: resolved))
    session = MagicMock()
    session.client.side_effect = RuntimeError("ThrottlingException")
    model = CLAUDE_SONNET_4_6
    assert H.get_cross_region_model_id(session, model, "us-west-2", AWSConfig()) == model
    assert H._resolution_cache == {}


@pytest.mark.parametrize(
    ("env", "expected_stage"), [({}, "dev-local"), ({"PROJECT_NAME": "omnisummary", "STAGE": "dev"}, "dev")]
)
def test_a_local_run_bills_to_its_own_application_profiles(monkeypatch, env, expected_stage):
    # Research, eval and judge runs were billed to the Lambdas' profiles, so 90% of a month's spend
    # read as production's.
    from adapters.bedrock import BedrockCrossRegionModelHelper as H

    monkeypatch.delenv("PROJECT_NAME", raising=False)
    monkeypatch.delenv("STAGE", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    seen: list[str] = []
    session = MagicMock()
    paginator = session.client.return_value.get_paginator.return_value
    paginator.paginate.side_effect = lambda **_: [{"inferenceProfileSummaries": []}]
    model = CLAUDE_SONNET_5_5
    with patch.object(H, "application_profile_name", side_effect=lambda m, p, s: seen.append(s) or "x"):
        H._application_profile_arn(session, model, "us-west-2", "fallback", AWSConfig())
    assert seen == [expected_stage]


def test_a_count_tokens_throttle_is_retried_once_before_counting_characters(monkeypatch):
    from botocore.exceptions import ClientError

    import adapters.bedrock as bedrock

    monkeypatch.setattr(bedrock.time, "sleep", lambda _s: None)
    f = _factory()
    throttle = ClientError({"Error": {"Code": "ThrottlingException"}}, "CountTokens")
    f._client = MagicMock()
    f._client.count_tokens.side_effect = [throttle, {"inputTokens": 7}]
    assert f.count_tokens("hello") == 7
    assert not f.__dict__.get("_count_tokens_degraded")
