"""The shared prompt text moved out of shared/config.py into application/prompts/rules.py (2026-12-13) with every
byte kept: a change to any of it is a prompt change, which a blind both-order eval must win first (AGENTS.md).
Update a digest here only together with that eval's result."""

import hashlib

import pytest

import application.prompts as prompts

# sha256 of each text as main fec7974 defined it in shared/config.py; VISUAL_GUARDRAILS and
# VISUAL_MODERATION_SOFTENING since 2026-12-14 (the real-person rule moved into the always-on guardrails);
# VISUAL_GUARDRAILS again on 2026-12-15 (no private person named on the image, owner's call) and 2027-01-03 (real
# people only as reported). The comic's aesthetic and the narrator's sheet are edition config now, pinned per template in
# tests/test_edition_prompt_renders.py.
_PINNED = {
    # The recent-remarks blocks the editor and the evidence step read (2026-12-16, judged with #134).
    "RECENT_REMARKS_HEADING": "439f9633b667032125ca28ea4b3a8b7b09744fb55b25e49b3e64110c42061d70",
    "RECENT_VIEWS_HEADING": "5ffa9782f2d3a46d1cd01fc5d6f10d7bccc3c3c41417dab4386847b1460fdd6c",
    "KOREAN_STYLE_RULES": "e95c94297f0d1f5f805f8c1a879059eddcbe3649963cdbc11ef2a4d92eb02036",
    "DIGEST_LANGUAGE_RULES": "beaa0b956bef4b336b7818fbd74dabfeaba89ef0ec5f20766985f1aca653bf6d",
    "VISUAL_STYLE_GUIDANCE": "8bfc2d13c5cf36c234672160fbc0f711c2c4b7d77eda6f2d5c1e447d3ebc3577",
    "VISUAL_GUARDRAILS": "d5829db14cf23342b730cafb37d0aad2052d08100fcc1dfbda56bf3dcb21aa75",
    "VISUAL_MODERATION_SOFTENING": "e0f16804363b62ef4d462c63fa0838c0e711cabf5ce8d447115d3014bee10281",
}


@pytest.mark.parametrize("name", sorted(_PINNED))
def test_the_shared_prompt_text_is_unchanged(name):
    assert hashlib.sha256(getattr(prompts, name).encode()).hexdigest() == _PINNED[name]
