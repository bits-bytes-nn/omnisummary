"""Every edition's rendered prompts, from its tracked template, pinned by sha256. An edition knob or a shared
prompt text that moves another edition's prompt by accident fails here; the weekly AWS edition's digest prompt is
its own wording and must not follow changes to the daily editions' defaults (owner's call 2026-12-13). Only the
tracked templates are covered: an operator's gitignored config/<edition>.yaml is not, so a live edit must be
mirrored in its template."""

import hashlib
from datetime import date
from pathlib import Path

import pytest

from adapters.research_agent import research_system_prompt, research_tools_for
from application.daily_visual import art_director_instruction, visual_editor_vars
from application.digest_generator import digest_prompt_vars
from application.prompts import DigestPrompt, EvidenceImplicationPrompt, VisualEditorPrompt
from application.visual_generator import image_prompt
from shared import Config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

# The research system prompt, the art director's instruction (with and without the narrator) and the image prompt with the reference sheet joined the pins when the
# narrator's persona moved from code into the templates (2026-12-14); their renders were checked byte-identical to
# main ba42383 first.
# Renders after the 2026-12-13 friendly-voice (e1213d-cand2) and comic-parody (e1213c-c3) arms shipped to the AI
# and investing editions, built by the production builders since loop 3 (so they now include each edition's ranking
# criteria, selection guidance, language rules and the comic's domain rules; no prompt text changed with that).
PINS = {
    "config-template.yaml": {
        "digest": "919111b7c234a0d775304dab9a2ab8809e9427176e70151c7aa54aecaf8592fc",
        "visual": "f21731042347f56e48681763ec9c47f2fe2d9a689e354b2f827dcd60eb4893eb",
        "research": "7c2249480c692ab870dda7bdbc9652c1baa80d347e711f0c27dd0da953b76518",
        "art_director": "c009c699310f00328d70c1dc2c8cac678645a1a62046dc337943f1fe58da62db",
        "reference_note": "4fe83c59136e36f48a6e761f98da2eab19d770566a0f118e10a16cfd9ec3eae6",
        "art_director_no_narrator": "afde1d5d2ba7c728ed126f2e7d7d40d447688f5a97c35cb5153f3fbbf0d19cc6",
    },
    "invest-template.yaml": {
        "digest": "097005876b34a1465ef8fc5ba6d14b62f539b1c5b8407508c93761ccc04ccbb9",
        "visual": "35106ee90a09fe0e1ac970b266f3f3f890c87101c9d9c5d30892e279193dca7a",
        "research": "d59ea87338ffd84995c72a0b2c8ddbc02a2dbe200c0e3d461f781373d82d53e2",
        "art_director": "c009c699310f00328d70c1dc2c8cac678645a1a62046dc337943f1fe58da62db",
        "reference_note": "4fe83c59136e36f48a6e761f98da2eab19d770566a0f118e10a16cfd9ec3eae6",
        "art_director_no_narrator": "afde1d5d2ba7c728ed126f2e7d7d40d447688f5a97c35cb5153f3fbbf0d19cc6",
    },
    # AWS: the owner's 2026-12-14 wording (상용 리전 glossary, a week-summary lead, Korean only for language features).
    "aws-template.yaml": {
        "digest": "d09e635b3f41e1d37d88f898f2d4a38f74557ff20ab9067a4a928f03dcc8b3e9",
        "research": "87f58a99735bce0381783fbdda799f4112640cf84284d5f00a73d571807e0ab6",
        "art_director_no_narrator": "afde1d5d2ba7c728ed126f2e7d7d40d447688f5a97c35cb5153f3fbbf0d19cc6",
    },
}
EVIDENCE_PIN = "50c5dae82a42410ab259dcaaa43ebead5adab6712379940c27f3eeeb1541d671"


def _sha(messages) -> str:
    return hashlib.sha256("\n".join(m.content for m in messages).encode()).hexdigest()


def _renders(template: str) -> dict[str, str]:
    """The prompts through the same builders production calls; only the day's parts are fixed placeholders, so
    every edition field (criteria, selection guidance, the comic's domain rules) is inside the pin."""
    p = Config.from_yaml(str(CONFIG_DIR / template)).pipeline
    digest = DigestPrompt.get_prompt().format_messages(
        **digest_prompt_vars(
            p,
            today=date(2026, 12, 14),
            items_text="x",
            trends_context="t",
            target_count=p.top_n,
            recent_leads="r",
            recent_titles="t",
            lead_budget=470,
        )
    )
    visual = VisualEditorPrompt.get_prompt().format_messages(**visual_editor_vars(p, headline="h", recent_comics="c"))
    config = Config.from_yaml(str(CONFIG_DIR / template))
    research = research_system_prompt(config, research_tools_for(config), today=date(2026, 12, 14))
    comic = p.visual_character_enabled and p.enable_comic
    art_director = art_director_instruction(p, "s", comic)
    return {
        "digest": _sha(digest),
        "visual": _sha(visual),
        "research": hashlib.sha256(research.encode()).hexdigest(),
        "art_director": hashlib.sha256(art_director.encode()).hexdigest(),
        "reference_note": (
            hashlib.sha256(image_prompt(p.visual_character_reference_note, "p", True).encode()).hexdigest()
            if comic
            else ""
        ),
        "art_director_no_narrator": hashlib.sha256(art_director_instruction(p, "s", False).encode()).hexdigest(),
    }


@pytest.mark.parametrize("template", sorted(PINS))
def test_each_edition_renders_its_pinned_prompts(template):
    renders = _renders(template)
    assert {kind: renders[kind] for kind in PINS[template]} == PINS[template]


def test_the_evidence_prompt_is_the_measured_friendly_view():
    prompt = EvidenceImplicationPrompt.get_prompt()
    rendered = prompt.format_messages(**dict.fromkeys(prompt.input_variables, "x"))
    assert _sha(rendered) == EVIDENCE_PIN
    assert "a view a reader could disagree with" not in "\n".join(m.content for m in rendered)
