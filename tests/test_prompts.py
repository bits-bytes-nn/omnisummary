import re

import pytest

from application.prompts import (
    VISUAL_NARRATOR_NOTE,
    VISUAL_NARRATOR_OFFER,
    DigestPrompt,
    GroundingCheckPrompt,
    RankingPrompt,
    TrendClassifyPrompt,
    VisualEditorPrompt,
)
from shared.config import PipelineConfig
from shared.utils import parse_json_from_llm_output

# Dummy inputs for every prompt's declared template variables, so we can actually render them.
_INPUTS = {
    RankingPrompt: {
        "items_text": "x",
        "digest_date": "2026-12-14",
        "scoring_rubric": "s",
        "criteria": "c",
        "audience": "a",
        "recent_titles": "r",
    },
    DigestPrompt: {
        "items_text": "x",
        "digest_date": "2026-12-14",
        "body_guidance": PipelineConfig().digest_body_guidance,
        "trends_context": "t",
        "language_rules": "l",
        "audience": "a",
        "voice_guidance": "v",
        "target_count": 5,
        "recent_leads": "r",
        "recent_titles": "t",
        "recent_remarks": "",
        "prose_budget_rule": " title, body and implication together must stay under 380 characters.",
        "implication_guidance": PipelineConfig().digest_implication_guidance,
        "lead_guidance": PipelineConfig().digest_lead_guidance.replace("{lead_budget}", "470"),
        "criteria": "1. c",
        "selection_guidance": "",
    },
    TrendClassifyPrompt: {"existing_trends": "e", "todays_digest": "d", "domain": "AI/ML"},
    GroundingCheckPrompt: {"digest_text": "d", "sources": "s", "domain": "AI/ML", "digest_date": "2026-12-14"},
    VisualEditorPrompt: {
        "audience": "a",
        "headline": "h",
        "recent_comics": "c",
        "on_image_language": "ko",
        "domain_rules": "",
        "claim_guidance": "",
        # The measured arms ran with the narrator on (an edition with a mascot).
        "narrator_offer": VISUAL_NARRATOR_OFFER,
        "narrator_note": VISUAL_NARRATOR_NOTE,
    },
}


def _render(prompt) -> str:
    return "\n".join(m.content for m in prompt.get_prompt().format_messages(**_INPUTS[prompt]))


class TestPromptJsonExamplesAreValid:
    @pytest.mark.parametrize(
        "prompt",
        [RankingPrompt, DigestPrompt, TrendClassifyPrompt, GroundingCheckPrompt, VisualEditorPrompt],
    )
    def test_json_example_block_parses(self, prompt):
        # Regression for the quadruple-brace bug: LangChain f-string templates render `{{`→`{`, so
        # a JSON example must use double braces to render as single-brace VALID JSON shown to the
        # model. Quadruple braces render as `{{`/`}}` — invalid JSON the model may mirror, causing
        # unparseable output (empty rankings / 0-item digest). Assert the rendered example parses.
        rendered = _render(prompt)
        assert "{{" not in rendered and "}}" not in rendered  # no doubled braces reach the model
        m = re.search(r"```json\s*(.+?)```", rendered, re.DOTALL)
        assert m, f"{prompt.__name__} has no ```json example block"
        parse_json_from_llm_output(m.group(1))  # raises if the example is not valid JSON


class TestDigestLeadSpec:
    """The lead IS the Threads root — the one line most feed readers ever see. 40 consecutive roots
    opened with the same fixed countdown sentence, and the top-viewed posts were the ones naming a
    concrete event, so the lead's first sentence must name the day's story."""

    def test_items_are_still_requested_before_the_lead(self):
        # Load-bearing key ORDER: asking for the stories first is what stopped the lead from
        # re-narrating the headline (word overlap 0.21-0.41 → 0.03-0.21). Never reorder.
        rendered = _render(DigestPrompt)
        assert rendered.index('"items"') < rendered.index('"lead"')


class TestItemSpecStaysShort:
    """Both item fields were specified by menu, and a menu invites the safest option.

    10 of 20 shipped implications were 'IF X, THEN maybe Y' conditional-modal hedges (~다면/~라면 +
    ~수 있다) — the safest of the six shapes the prompt offered. 17 of 20 bodies were exactly three
    sentences with the same '핵심은...' middle beat, because the spec asked for '2-3'. Read as a
    thread, five items scanned as one template refilled. The remedy is a SHORTER spec, which is the
    only kind of prompt change this repo allows."""

    def test_the_prose_budget_still_reaches_the_body_spec(self):
        # The item budget is code-derived (_item_prose_budget); the rewrite must not drop the slot it
        # is interpolated into, or every item silently loses its Threads length guidance.
        assert _INPUTS[DigestPrompt]["prose_budget_rule"].strip() in _render(DigestPrompt)


class TestRankingCostShape:
    """The ranker scores every collected item (~100/day) but only the ~8 that survive selection reach
    the digest editor, so anything it emits per item is paid for ~12x over and mostly discarded — at
    Opus output rates ($25/Mtok) that was the second-largest line in the Bedrock bill."""

    def test_score_is_requested_before_reasoning(self):
        # Load-bearing for the change above: with `score` emitted FIRST, the justification is
        # post-hoc and cannot act as chain-of-thought, so shortening it cannot move a score. If the
        # keys are ever reordered so reasoning precedes score, shortening it becomes a quality risk.
        rendered = _render(RankingPrompt)
        assert rendered.index('"score"') < rendered.index('"reasoning"')


def test_the_default_digest_prompt_is_the_measured_friendly_arm():
    """The code defaults render the friendly-voice arm measured 2026-12-13 (e1213d-cand2: AI 16:6, investing
    12:10; docs/decisions.md). A prompt change must change this pin on purpose, after a blind eval."""
    import hashlib

    rendered = _render(DigestPrompt)
    assert hashlib.sha256(rendered.encode()).hexdigest() == (
        "1a01523edde91892adca62cbb0ee505fdc84fd87aaf715df8622a97a8646c00a"
    )
    assert "to a smart friend outside the field, using the room its PROSE BUDGET leaves: the context" in rendered
    assert "what to watch" not in rendered


def test_the_investing_body_guidance_is_the_measured_arm():
    from pathlib import Path

    from shared import Config

    template = Path(__file__).resolve().parent.parent / "config" / "invest-template.yaml"
    guidance = Config.from_yaml(str(template)).pipeline.digest_body_guidance
    assert guidance == (
        ": the context they need (who this is, what problem it is about), what happened, carried by the two or "
        "three figures that matter said in words they could repeat, and why it matters."
    )
    rendered = "\n".join(
        m.content
        for m in DigestPrompt.get_prompt().format_messages(**{**_INPUTS[DigestPrompt], "body_guidance": guidance})
    )
    assert "outside the field: the context they need" in rendered and "PROSE BUDGET leaves" not in rendered


def test_the_default_comic_editor_prompt_is_the_measured_parody_arm():
    """The comic editor renders the humor-through-parody arm measured 2026-12-13 (e1213c-c3: investing 17:5 against
    an 8:14 control, AI 12:10; docs/decisions.md). A prompt change must change this pin on purpose."""
    import hashlib

    rendered = _render(VisualEditorPrompt)
    assert hashlib.sha256(rendered.encode()).hexdigest() == (
        "82564109852edef6c46cef3b304f00e376d89411d542dc17706205caf2685a0a"
    )


def test_the_investing_claim_guidance_is_the_measured_arm():
    from pathlib import Path

    from shared import Config

    template = Path(__file__).resolve().parent.parent / "config" / "invest-template.yaml"
    guidance = Config.from_yaml(str(template)).pipeline.visual_claim_guidance
    assert guidance == ", and a forecast or a claim is drawn as someone saying it, not as the event"
    rendered = "\n".join(
        m.content
        for m in VisualEditorPrompt.get_prompt().format_messages(
            **{**_INPUTS[VisualEditorPrompt], "claim_guidance": guidance}
        )
    )
    assert (
        "as it would in real life, and a forecast or a claim is drawn as someone saying it, not as the event."
        in rendered
    )


def test_an_edition_without_a_mascot_is_not_offered_the_narrator():
    from application.daily_visual import visual_editor_vars
    from shared.config import PipelineConfig

    rendered = "\n".join(
        m.content
        for m in VisualEditorPrompt.get_prompt().format_messages(
            **visual_editor_vars(PipelineConfig(), headline="h", recent_comics="c")
        )
    )
    assert "narrator" not in rendered
