"""Every edition's rendered prompts, from its tracked template, pinned by sha256. An edition knob or a shared
prompt text that moves another edition's prompt by accident fails here; the weekly AWS edition's digest prompt is
its own wording and must not follow changes to the daily editions' defaults (owner's call 2026-12-13)."""

import hashlib
from pathlib import Path

import pytest

from application.prompts import DigestPrompt, EvidenceImplicationPrompt, VisualEditorPrompt
from shared import Config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

# Renders after the 2026-12-13 friendly-voice (e1213d-cand2) and comic-parody (e1213c-c3) arms shipped to the AI
# and investing editions. The AWS digest hash equals its render on main a5562fd: those changes did not touch it.
PINS = {
    "config-template.yaml": {
        "digest": "42c91b64d5e89b8ed3aab2a922a6fa1974fc3f91ba6991ecef3cd8519ee5afc9",
        "visual": "f21731042347f56e48681763ec9c47f2fe2d9a689e354b2f827dcd60eb4893eb",
    },
    "invest-template.yaml": {
        "digest": "c28823ea118d94e69417b1340b0c39c019b89ad66f444830e654b70e696493b5",
        "visual": "531073105c36f0082942eefb87cf0a783f698600fb3def6a5b9dde91c6a78308",
    },
    "aws-template.yaml": {
        "digest": "c7895083a6114bff1cdd9bcc41f3cc7eb79ce21835a0d036ee7c68bc10b53418",
    },
}
EVIDENCE_PIN = "4aa88b9723b6a6797ce334b8da3c3ddb67c16f81a6fec5ff434387e421c4c184"


def _sha(messages) -> str:
    return hashlib.sha256("\n".join(m.content for m in messages).encode()).hexdigest()


def _renders(template: str) -> dict[str, str]:
    p = Config.from_yaml(str(CONFIG_DIR / template)).pipeline
    digest = DigestPrompt.get_prompt().format_messages(
        items_text="x",
        body_guidance=p.digest_body_guidance,
        trends_context="t",
        language_rules="l",
        audience=p.digest_audience_description,
        voice_guidance="\n".join(filter(None, (p.digest_voice_guidance, p.domain_rules.strip()))),
        target_count=p.top_n,
        recent_leads="r",
        recent_titles="t",
        prose_budget_rule=" b",
        implication_guidance=p.digest_implication_guidance,
        lead_guidance=p.digest_lead_guidance.replace("{lead_budget}", "470"),
        criteria="1. c",
        selection_guidance="",
    )
    visual = VisualEditorPrompt.get_prompt().format_messages(
        headline="h",
        recent_comics="c",
        audience=p.visual_audience_description,
        on_image_language=p.visual_on_image_language,
        domain_rules="",
        claim_guidance=p.visual_claim_guidance,
    )
    return {"digest": _sha(digest), "visual": _sha(visual)}


@pytest.mark.parametrize("template", sorted(PINS))
def test_each_edition_renders_its_pinned_prompts(template):
    renders = _renders(template)
    assert {kind: renders[kind] for kind in PINS[template]} == PINS[template]


def test_the_evidence_prompt_is_the_measured_friendly_view():
    prompt = EvidenceImplicationPrompt.get_prompt()
    rendered = prompt.format_messages(**dict.fromkeys(EvidenceImplicationPrompt.input_variables, "x"))
    assert _sha(rendered) == EVIDENCE_PIN
    assert "a view a reader could disagree with" not in "\n".join(m.content for m in rendered)
