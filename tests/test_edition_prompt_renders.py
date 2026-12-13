"""Every edition's rendered prompts, from its tracked template, pinned by sha256. An edition knob or a shared
prompt text that moves another edition's prompt by accident fails here; the weekly AWS edition's digest prompt is
its own wording and must not follow changes to the daily editions' defaults (owner's call 2026-12-13). Only the
tracked templates are covered: an operator's gitignored config/<edition>.yaml is not, so a live edit must be
mirrored in its template."""

import hashlib
from pathlib import Path

import pytest

from application.daily_visual import visual_editor_vars
from application.digest_generator import digest_prompt_vars
from application.prompts import DigestPrompt, EvidenceImplicationPrompt, VisualEditorPrompt
from shared import Config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

# Renders after the 2026-12-13 friendly-voice (e1213d-cand2) and comic-parody (e1213c-c3) arms shipped to the AI
# and investing editions, built by the production builders since loop 3 (so they now include each edition's ranking
# criteria, selection guidance, language rules and the comic's domain rules; no prompt text changed with that).
PINS = {
    "config-template.yaml": {
        "digest": "cdeb6922418e85fd84bf3f02f6b40900ef95d7464643e7ada3a5684a5707ce9d",
        "visual": "f21731042347f56e48681763ec9c47f2fe2d9a689e354b2f827dcd60eb4893eb",
    },
    "invest-template.yaml": {
        "digest": "1d47bb667bde15d037111e740f5148ac8a1315f7f16be4f5ea743a5e4e8e0796",
        "visual": "35106ee90a09fe0e1ac970b266f3f3f890c87101c9d9c5d30892e279193dca7a",
    },
    # AWS: the owner's 2026-12-14 wording (상용 리전 glossary, a week-summary lead, Korean only for language features).
    "aws-template.yaml": {
        "digest": "d17368bfe3b0fe183547d0db7103b62b23b16fcbf56de5b8e3c4c302afd85b17",
    },
}
EVIDENCE_PIN = "4aa88b9723b6a6797ce334b8da3c3ddb67c16f81a6fec5ff434387e421c4c184"


def _sha(messages) -> str:
    return hashlib.sha256("\n".join(m.content for m in messages).encode()).hexdigest()


def _renders(template: str) -> dict[str, str]:
    """The prompts through the same builders production calls; only the day's parts are fixed placeholders, so
    every edition field (criteria, selection guidance, the comic's domain rules) is inside the pin."""
    p = Config.from_yaml(str(CONFIG_DIR / template)).pipeline
    digest = DigestPrompt.get_prompt().format_messages(
        **digest_prompt_vars(
            p,
            items_text="x",
            trends_context="t",
            target_count=p.top_n,
            recent_leads="r",
            recent_titles="t",
            lead_budget=470,
        )
    )
    visual = VisualEditorPrompt.get_prompt().format_messages(**visual_editor_vars(p, headline="h", recent_comics="c"))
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
