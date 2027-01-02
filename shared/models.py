"""The language-model vocabulary the config and the factory share: the stages that call a model, the
built-in registry of verified model flags and prices, and the code-owned stage defaults. Which model a
stage runs on is the operator's choice in config (`models:`); this module only holds what is true of a
model id, independent of where it is used."""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class ModelStage(str, Enum):
    """Every call site that builds a model. The values are the `stage=` names in the usage log lines
    (scripts/cost_report.py groups spend by them), so renaming one splits its cost history."""

    RANKING = "ranking"
    STORY_GROUPS = "story-groups"
    DIGEST = "digest"
    GROUNDING = "grounding"
    EVIDENCE_QUERIES = "evidence-queries"
    EVIDENCE_IMPLICATION = "evidence-implication"
    AVAILABILITY = "availability"
    TRENDS = "trends"
    QUERY_REFINE = "query-refine"
    VISUAL_EDITOR = "visual-editor"
    VISUAL_SYNOPSIS = "visual-synopsis"
    RESEARCH = "research"
    RESEARCH_FACT_CHECK = "research-fact-check"
    EVAL_JUDGE = "eval-judge"
    TOKEN_COUNT = "token-count"


CLAUDE_SONNET_4_6 = "anthropic.claude-sonnet-4-6"
CLAUDE_HAIKU_5_5 = "anthropic.claude-haiku-5-5"
CLAUDE_SONNET_5_5 = "anthropic.claude-sonnet-5-5"
CLAUDE_OPUS_5_5 = "anthropic.claude-opus-5-5"
CLAUDE_SONNET_5_6 = "anthropic.claude-sonnet-5-6"
CLAUDE_OPUS_5_6 = "anthropic.claude-opus-5-6"
GPT_6_1_TERRA = "openai.gpt-6.1-terra"
GPT_6_1_SOL = "openai.gpt-6.1-sol"
GPT_6_2_SOL = "openai.gpt-6.2-sol"
GPT_6_2_ASTRA = "openai.gpt-6.2-astra"

DEFAULT_MODEL = CLAUDE_SONNET_5_5

# Stages whose default is not `models.default`. Research and the eval judge need the strongest model;
# CountTokens is exposed only by Sonnet 4.6 on bedrock-runtime (the 5.5 models answer "doesn't support
# counting tokens"), and the Claude family shares its tokenizer closely enough for a truncation budget.
STAGE_DEFAULTS: dict[ModelStage, str] = {
    ModelStage.RESEARCH: CLAUDE_OPUS_5_5,
    ModelStage.EVAL_JUDGE: CLAUDE_OPUS_5_5,
    ModelStage.TOKEN_COUNT: CLAUDE_SONNET_4_6,
}


class TokenPrice(BaseModel):
    """USD per million tokens. Bedrock bills an uncached input token, a cache read and a cache write
    at different rates, so a cost from `input_tokens` alone overstates a cached call."""

    model_config = ConfigDict(extra="forbid")

    input: float
    output: float
    cache_read: float
    cache_write: float

    def usd(self, *, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
        # langchain-aws reports input_tokens as uncached + cache read + cache write.
        uncached = max(input_tokens - cache_read - cache_write, 0)
        total = (
            uncached * self.input
            + output_tokens * self.output
            + cache_read * self.cache_read
            + cache_write * self.cache_write
        )
        return total / 1_000_000


# Bedrock Standard tier through a GLOBAL cross-region profile (what the resolver picks first; the
# application profiles copy it), which is Anthropic's list price; a geographic profile costs 10% more.
# Checked 2026-11-03. Cache writes are the 5-minute rate (1.25x input); Sonnet 5.5's cache read is $0.10
# since Bedrock halved it on 2026-10-07 (5% of input, where Opus 5.5's is $0.20).
OPUS_5_5_PRICE = TokenPrice(input=4.0, output=20.0, cache_read=0.20, cache_write=5.0)
SONNET_5_5_PRICE = TokenPrice(input=2.0, output=10.0, cache_read=0.10, cache_write=2.5)
# The 5.6 models cost the same (AWS Price List, global standard tier, checked 2027-01-02).
OPUS_5_6_PRICE = TokenPrice(input=4.0, output=20.0, cache_read=0.20, cache_write=5.0)
SONNET_5_6_PRICE = TokenPrice(input=2.0, output=10.0, cache_read=0.10, cache_write=2.5)


class LanguageModelInfo(BaseModel):
    """What the factory acts on, hand-verified against Converse (re-establishing it costs real
    invocations, so it is written down here). A model added in config (`models.registry`) states the
    same flags, verified the same way:

    - No call sets a temperature (every model but Sonnet 4.6 rejects one) and none forces a tool: the Opus and
      Sonnet 5.5 and 5.6 models reject tool_choice "any"/"tool", and schema-shaped answers use json_schema.
    - Opus 5.5 and Haiku 5.5 default to effort "medium" where every other model defaults to "high";
      `effort` pins it so swapping a stage's model does not silently lower its reasoning depth.
    - Opus 5.6 and Sonnet 5.6 (checked 2027-01-02) also reject `thinking.type=disabled`; both pin "high". Opus 5.6 needs the account's Bedrock data-retention mode to allow it.
    - Fable 5.1 and 5.2 are not registered: Bedrock rejects them under an account's default data-retention
      mode ("data retention mode 'default' is not available for this model"; 5.2 checked 2026-12-17).
    - GPT-6.3 Astra is not registered: its flags could not be checked, the account's tokens-per-minute
      quota for it is 0 (every call ThrottlingException, 2026-12-17).
    - GPT-6.2 Sol and Astra (checked 2026-12-17) behave like GPT-6.1 on every flag below.
    - The GPT models run on the same Converse API through their global profiles. They take effort as `reasoning.effort` (they
      reject `output_config`) and default to a lower effort than "high". They reject a Converse
      `cachePoint`; their prompt caching is implicit."""

    model_config = ConfigDict(extra="forbid")

    # Stated, never defaulted: a config-added model that omitted it was built with Claude-only request fields.
    provider: Literal["anthropic", "openai"]
    max_output_tokens: int
    # Bedrock CountTokens answers only for Sonnet 4.6 (the 5.5 and 5.6 models answer "doesn't support counting tokens").
    supports_count_tokens: bool = False
    effort: str | None = None
    # None for a model no pipeline stage runs on: its calls log tokens and no dollar figure.
    price: TokenPrice | None = None

    def request_fields(self) -> dict[str, Any]:
        """The provider-specific Converse `additionalModelRequestFields` that pin the effort."""
        if not self.effort:
            return {}
        if self.provider == "openai":
            return {"reasoning": {"effort": self.effort}}
        return {"output_config": {"effort": self.effort}}


# 64000, not the 128K ceiling: every pipeline call is a non-streaming ainvoke, and a higher cap would
# only raise the HTTP-timeout risk with no caller needing that much output.
BUILTIN_MODELS: dict[str, LanguageModelInfo] = {
    CLAUDE_SONNET_4_6: LanguageModelInfo(provider="anthropic", max_output_tokens=64000, supports_count_tokens=True),
    CLAUDE_HAIKU_5_5: LanguageModelInfo(provider="anthropic", max_output_tokens=64000, effort="high"),
    CLAUDE_SONNET_5_5: LanguageModelInfo(provider="anthropic", max_output_tokens=64000, price=SONNET_5_5_PRICE),
    CLAUDE_OPUS_5_5: LanguageModelInfo(
        provider="anthropic",
        max_output_tokens=64000,
        effort="high",
        price=OPUS_5_5_PRICE,
    ),
    CLAUDE_SONNET_5_6: LanguageModelInfo(
        provider="anthropic",
        max_output_tokens=64000,
        effort="high",
        price=SONNET_5_6_PRICE,
    ),
    CLAUDE_OPUS_5_6: LanguageModelInfo(
        provider="anthropic",
        max_output_tokens=64000,
        effort="high",
        price=OPUS_5_6_PRICE,
    ),
    GPT_6_1_TERRA: LanguageModelInfo(provider="openai", max_output_tokens=64000, effort="high"),
    GPT_6_1_SOL: LanguageModelInfo(provider="openai", max_output_tokens=64000, effort="high"),
    GPT_6_2_SOL: LanguageModelInfo(provider="openai", max_output_tokens=64000, effort="high"),
    GPT_6_2_ASTRA: LanguageModelInfo(provider="openai", max_output_tokens=64000, effort="high"),
}
