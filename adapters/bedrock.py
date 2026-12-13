"""Amazon Bedrock as the LanguageModels port: per-stage model builds from `config.models` (flags from
shared.models), cross-region and application inference-profile resolution, and CountTokens."""

import hashlib
import os
import re
import time
from typing import Any, ClassVar

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from langchain_aws import ChatBedrockConverse
from langchain_core.callbacks import BaseCallbackHandler

from adapters.metrics import emit_spend
from shared.config import AWSConfig, ModelsConfig
from shared.logger import logger
from shared.models import LanguageModelInfo, ModelStage, TokenPrice


class _TokenUsageLogger(BaseCallbackHandler):
    """Log the token usage of every LLM call, tagged with the pipeline stage that made it.

    Cost Explorer bills per MODEL, not per stage, and several stages share one model (Sonnet 5.5 runs
    the digest, grounding, visual editor and art director, trends, query refinement, story groups and
    comment replies), so the per-stage line (with its list-price `usd`) is what attributes the spend.
    Best-effort by construction: a callback must never fail a generation, so every read is defensive."""

    def __init__(self, stage: str, model_id: str, price: TokenPrice | None = None) -> None:
        self.stage = stage
        self.model_id = model_id
        self.price = price

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            usage: dict[str, Any] = {}
            for generations in getattr(response, "generations", []) or []:
                for generation in generations or []:
                    message = getattr(generation, "message", None)
                    meta = getattr(message, "usage_metadata", None)
                    if meta:
                        usage = dict(meta)
            if not usage:
                usage = (getattr(response, "llm_output", None) or {}).get("usage", {}) or {}
            if not usage:
                return
            details = usage.get("input_token_details") or {}
            tokens = {
                "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
                "cache_read": int(details.get("cache_read") or 0),
                # With Bedrock's cacheDetails, langchain-aws reports the writes per TTL and cache_creation as 0.
                "cache_write": int(
                    details.get("cache_creation")
                    or (details.get("ephemeral_5m_input_tokens") or 0) + (details.get("ephemeral_1h_input_tokens") or 0)
                ),
            }
            usd = self.price.usd(**tokens) if self.price else None
            logger.info(
                "LLM usage stage=%s model=%s input=%d output=%d cache_read=%d cache_write=%d usd=%s",
                self.stage,
                self.model_id,
                *tokens.values(),
                f"{usd:.4f}" if usd is not None else "unpriced",
            )
            emit_spend("llm", self.stage, self.model_id, usd, tokens)
        except Exception:  # pragma: no cover - telemetry must never break a generation
            logger.debug("Could not read LLM usage metadata", exc_info=True)


class _LookupFailed(Exception):
    """A model-id lookup that could not run: the caller uses `fallback` for this call and does not cache it."""

    def __init__(self, fallback: str) -> None:
        super().__init__(fallback)
        self.fallback = fallback


class BedrockCrossRegionModelHelper:
    # Resolution is identical for a given (model_id, region) within a process, but each
    # call hits list_inference_profiles. Cache it so ranker/digest/trend/refine model
    # builds don't each pay the round-trip (and don't each risk the AccessDenied path).
    _resolution_cache: ClassVar[dict[tuple[str, str, str], str]] = {}

    @staticmethod
    def get_cross_region_model_id(
        boto_session: boto3.Session,
        model_id: str,
        region_name: str,
        aws: AWSConfig,
    ) -> str:
        cache_key = (model_id, region_name, BedrockCrossRegionModelHelper._profile_name(model_id, aws))
        cached = BedrockCrossRegionModelHelper._resolution_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            resolved = BedrockCrossRegionModelHelper._resolve(boto_session, model_id, region_name)
            # Prefer this project's APPLICATION inference profile when one exists: it is the only way
            # on-demand Bedrock token spend gets attributed to a cost-allocation tag (there is no
            # taggable resource behind InvokeModel otherwise), and this account bills several workloads
            # against the same models. Resolution goes through here, so BOTH the LangChain factory and
            # the Strands research agent pick it up. Absent → today's system-defined id, unchanged.
            resolved = BedrockCrossRegionModelHelper._application_profile_arn(
                boto_session, model_id, region_name, resolved, aws
            )
        except _LookupFailed as e:
            # A throttled or denied lookup is not an answer: cached, it pinned a warm container to the fallback.
            return e.fallback
        BedrockCrossRegionModelHelper._resolution_cache[cache_key] = resolved
        return resolved

    @staticmethod
    def application_profile_name(model_id: str, project: str, stage: str) -> str:
        """Deterministic name for a project/stage's application inference profile for a model.
        Shared by the resolver (project/stage from the env CDK sets on the Lambdas) and
        scripts/put_inference_profiles.py (from the config it tags with), so neither can drift."""
        slug = re.sub(r"[^A-Za-z0-9]+", "-", model_id).strip("-")
        return f"{project}-{stage}-{slug}"

    @staticmethod
    def _profile_name(model_id: str, aws: AWSConfig) -> str:
        """The application profile this process bills to. The Lambdas carry PROJECT_NAME/STAGE; a local
        run (research, evals, judges) bills to its own `<stage>-local` profiles, so its spend is not read
        as production's."""
        return BedrockCrossRegionModelHelper.application_profile_name(
            model_id, os.getenv("PROJECT_NAME") or aws.project_name, os.getenv("STAGE") or f"{aws.stage}-local"
        )

    @staticmethod
    def _application_profile_arn(
        boto_session: boto3.Session,
        model_id: str,
        region_name: str,
        fallback: str,
        aws: AWSConfig,
    ) -> str:
        """The ARN of this project's application inference profile for the model, or `fallback`.

        Best-effort by design: cost attribution must never be able to stop a generation, so a
        missing profile, a denied ListInferenceProfiles or any unexpected error keeps the
        system-defined id the caller would have used anyway."""
        wanted = BedrockCrossRegionModelHelper._profile_name(model_id, aws)
        try:
            client = boto_session.client("bedrock", region_name=region_name)
            paginator = client.get_paginator("list_inference_profiles")
            for page in paginator.paginate(typeEquals="APPLICATION"):
                for summary in page.get("inferenceProfileSummaries", []):
                    if summary.get("inferenceProfileName") == wanted:
                        arn = summary["inferenceProfileArn"]
                        logger.debug("Using application inference profile '%s' (%s)", wanted, arn)
                        return arn
        except Exception as e:
            logger.debug("Could not look up application inference profile '%s': %s", wanted, e)
            raise _LookupFailed(fallback) from e
        logger.debug("No application inference profile named '%s'; using '%s'", wanted, fallback)
        return fallback

    @staticmethod
    def _resolve(
        boto_session: boto3.Session,
        model_id: str,
        region_name: str,
    ) -> str:
        try:
            bedrock_client = boto_session.client("bedrock", region_name=region_name)
            global_model_id = BedrockCrossRegionModelHelper._build_cross_region_model_id(
                model_id, region_name, is_global=True
            )
            if BedrockCrossRegionModelHelper._is_cross_region_model_available(bedrock_client, global_model_id):
                logger.debug("Using global cross-region model: '%s'", global_model_id)
                return global_model_id
            regional_model_id = BedrockCrossRegionModelHelper._build_cross_region_model_id(
                model_id, region_name, is_global=False
            )
            if BedrockCrossRegionModelHelper._is_cross_region_model_available(bedrock_client, regional_model_id):
                logger.debug("Using regional cross-region model: '%s'", regional_model_id)
                return regional_model_id
            logger.debug(
                "Cross-region models not available, using standard model: '%s'",
                model_id,
            )
            return model_id
        except Exception as e:
            logger.warning(
                "Failed to resolve cross-region model for '%s': %s. Falling back to standard model.",
                model_id,
                e,
            )
            raise _LookupFailed(model_id) from e

    @staticmethod
    def _build_cross_region_model_id(model_id: str, region_name: str, is_global: bool = False) -> str:
        if is_global:
            return f"global.{model_id}"
        prefix = "apac" if region_name.startswith("ap-") else region_name[:2]
        return f"{prefix}.{model_id}"

    @staticmethod
    def _is_cross_region_model_available(bedrock_client: Any, cross_region_id: str) -> bool:
        try:
            response = bedrock_client.list_inference_profiles(maxResults=1000, typeEquals="SYSTEM_DEFINED")
            available_profiles = {
                profile["inferenceProfileId"] for profile in response.get("inferenceProfileSummaries", [])
            }
            return cross_region_id in available_profiles
        except Exception as e:
            raise RuntimeError(f"Failed to check cross-region model availability: {e}") from e


_TRUNCATE_PASSES = 4


_COUNT_TOKENS_BACKOFF_SEC = 2.0


class BedrockLanguageModelFactory:
    DEFAULT_TEMPERATURE: ClassVar[float] = 0.0
    BOTO_READ_TIMEOUT: ClassVar[int] = 300
    BOTO_CONNECT_TIMEOUT: ClassVar[int] = 60
    BOTO_MAX_ATTEMPTS: ClassVar[int] = 3
    MAX_POOL_CONNECTIONS: ClassVar[int] = 50

    def __init__(
        self,
        *,
        aws: AWSConfig,
        models: ModelsConfig,
        boto_session: boto3.Session | None = None,
        region_name: str | None = None,
    ) -> None:
        self.aws = aws
        self.models = models
        self.boto_session = boto_session or boto3.Session()
        self.region_name = region_name or self.boto_session.region_name
        boto_config = BotoConfig(
            read_timeout=self.BOTO_READ_TIMEOUT,
            connect_timeout=self.BOTO_CONNECT_TIMEOUT,
            retries={"max_attempts": self.BOTO_MAX_ATTEMPTS, "mode": "adaptive"},
            max_pool_connections=self.MAX_POOL_CONNECTIONS,
        )
        self._client = self.boto_session.client("bedrock-runtime", region_name=self.region_name, config=boto_config)
        logger.debug("Initialized %s for region: '%s'", self.__class__.__name__, self.region_name)

    def model_id(self, stage: ModelStage) -> str:
        return self.models.for_stage(stage)

    def count_tokens(self, text: str) -> int:
        """Authoritative token count via the Bedrock CountTokens API (not a local heuristic).

        Only Sonnet 4.6 exposes CountTokens on bedrock-runtime (the 5.5 models answer 'doesn't support
        counting tokens'), so every count uses the token-count stage's model (Sonnet 4.6). Its tokenizer is not the 5.5 models':
        measured 2026-11-08, Korean 600 characters 705 vs 687 actual Sonnet 5.5 input tokens, English 1,440
        characters 345 vs 588 — a budget in these counts lets English text run about 1.7x long. Falls back
        to one token per character on error.
        Results are memoized on the factory instance keyed by a text hash: prompt-building counts
        the same item text across ranker/digest/grounding stages, and truncate_to_tokens binary-
        searches many overlapping prefixes — each an identical repeat call otherwise billed anew."""
        # Once CountTokens has failed this run, stop calling it: the estimate is deterministic, so
        # a transient throttle/region error otherwise turns truncate_to_tokens' ~log2(n)-call binary
        # search — repeated per oversized item across ranker/digest/grounding — into a self-inflicted
        # storm of failing round-trips + warnings. Degrade to the char estimate for the rest of the run:
        # one token per character, as long as the measured counts for Korean, longer for English.
        if self.__dict__.get("_count_tokens_degraded"):
            return len(text)
        cache = self.__dict__.setdefault("_token_count_cache", {})
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cached = cache.get(key)
        if cached is not None:
            return cached
        request = {
            "modelId": self.model_id(ModelStage.TOKEN_COUNT),
            "input": {"converse": {"messages": [{"role": "user", "content": [{"text": text}]}]}},
        }
        try:
            try:
                resp = self._client.count_tokens(**request)
            except ClientError as e:
                # One throttle used to switch the whole run to the character count, which cuts English to
                # about 40% of its token budget (11-18). A throttle gets one backoff before that.
                if e.response.get("Error", {}).get("Code") != "ThrottlingException":
                    raise
                time.sleep(_COUNT_TOKENS_BACKOFF_SEC)
                resp = self._client.count_tokens(**request)
            result = int(resp["inputTokens"])
        except Exception as e:
            logger.warning("Bedrock count_tokens failed (%s); counting characters for the rest of the run", e)
            self.__dict__["_count_tokens_degraded"] = True
            return len(text)
        cache[key] = result
        return result

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to <= max_tokens, measured by the Bedrock CountTokens API, which counts but
        cannot decode token boundaries. The cut is proportional to the measured count and re-measured
        until it fits, a few calls per text: the binary search it replaces made ~17 calls for a 50k-char
        page, and with the investing ranker capping 150-170 items a run that was thousands of calls,
        throttled CountTokens and pushed the first ranking response past four minutes. Cuts on a
        whitespace boundary near the found point so words aren't split."""
        total = self.count_tokens(text) if text else 0
        if total <= max_tokens:
            return text
        cut = len(text) * max_tokens // total
        if cut <= 0:
            # A budget below one character's worth: nothing fits, and counting "" is an API error.
            return ""
        for _ in range(_TRUNCATE_PASSES):
            counted = self.count_tokens(text[:cut])
            if counted <= max_tokens:
                break
            # Over by the same ratio again, with a little slack so the next pass lands under.
            cut = cut * max_tokens * 95 // (counted * 100)
            if cut <= 0:
                return ""
        else:
            # Token density far from uniform: bisect below the last cut (rare; still bounded by log2).
            lo, hi, cut = 1, cut, 0
            while lo <= hi:
                mid = (lo + hi) // 2
                if self.count_tokens(text[:mid]) <= max_tokens:
                    cut, lo = mid, mid + 1
                else:
                    hi = mid - 1
        space = text.rfind(" ", 0, cut)
        truncated = text[: space if space > cut // 2 else cut].rstrip()
        logger.info("Text truncated to <=%d tokens (%d chars)", max_tokens, len(truncated))
        return truncated

    def get_model(self, stage: ModelStage, **kwargs: Any) -> ChatBedrockConverse:
        """Build the chat model config assigns to `stage`. The stage also tags every usage log line: the
        bill is per MODEL, and several stages share one model, so without it a token total cannot be
        traced to the call that spent it."""
        model_id = self.model_id(stage)
        model_info = self.models.info(model_id)
        resolved_model_id = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            self.boto_session, model_id, self.region_name or "", self.aws
        )
        model_config = self._build_model_config(
            model_info, resolved_model_id, stage=stage.value, registry_id=model_id, **kwargs
        )
        model = ChatBedrockConverse(**model_config)
        logger.debug("Created language model: '%s'", resolved_model_id)
        return model

    def _build_model_config(
        self, model_info: LanguageModelInfo, resolved_model_id: str, **kwargs: Any
    ) -> dict[str, Any]:
        final_max_tokens = self._validate_max_tokens(kwargs.get("max_tokens"), model_info)
        config = self._build_base_config(resolved_model_id, model_info.provider, **kwargs)
        # Telemetry sits with the rest of the config, not bolted on afterwards. The base config
        # takes `callbacks` from kwargs, which is None when the caller passed none, so build the list.
        config["callbacks"] = [
            *(config.get("callbacks") or []),
            # The registry id, not the resolved ARN: an application-profile ARN names no model in the logs.
            _TokenUsageLogger(
                str(kwargs.get("stage") or "unattributed"),
                str(kwargs.get("registry_id") or resolved_model_id),
                model_info.price,
            ),
        ]
        config["max_tokens"] = final_max_tokens
        if model_info.supports_temperature:
            config["temperature"] = kwargs.get("temperature", self.DEFAULT_TEMPERATURE)
        # Stated, never inferred: langchain-aws guesses from the id, and its guess is wrong for an
        # opaque application-profile ARN and for every GPT id. "auto" only makes with_structured_output
        # bind the schema tool without forcing it.
        config["supports_tool_choice_values"] = (
            ("auto", "any", "tool") if model_info.supports_forced_tool_choice else ("auto",)
        )
        if model_info.effort:
            config["additional_model_request_fields"] = model_info.request_fields()
        if model_info.provider != "anthropic":
            # Every call here is a non-streaming ainvoke; stated, langchain-aws stops warning on every
            # GPT model build that it has not verified the provider's streaming.
            config["disable_streaming"] = True
        return config

    def _build_base_config(self, resolved_model_id: str, provider: str, **kwargs: Any) -> dict[str, Any]:
        config: dict[str, Any] = {
            "model_id": resolved_model_id,
            "region_name": self.region_name,
            "client": self._client,
            "callbacks": kwargs.get("callbacks"),
        }
        # An application-inference-profile ARN carries no model family in its id, so
        # ChatBedrockConverse refuses it ("Model provider should be supplied when passing a model ARN
        # as model_id"). The registry knows the provider, so name it.
        if resolved_model_id.startswith("arn:"):
            config["provider"] = provider
        if self.boto_session.profile_name and self.boto_session.profile_name != "default":
            config["credentials_profile_name"] = self.boto_session.profile_name
        return config

    @staticmethod
    def _validate_max_tokens(max_tokens: int | None, model_info: LanguageModelInfo) -> int:
        final_max_tokens = max_tokens or model_info.max_output_tokens
        if final_max_tokens > model_info.max_output_tokens:
            logger.warning(
                "Requested max_tokens (%d) exceeds model's maximum (%d). Adjusting.",
                final_max_tokens,
                model_info.max_output_tokens,
            )
            return model_info.max_output_tokens
        return final_max_tokens
