"""The shared prompt text moved out of shared/config.py into application/prompts/rules.py (2026-12-13) with every
byte kept: a change to any of it is a prompt change, which a blind both-order eval must win first (CLAUDE.md).
Update a digest here only together with that eval's result."""

import hashlib

import pytest

import application.prompts as prompts

# sha256 of each text as main fec7974 defined it in shared/config.py; VISUAL_GUARDRAILS and
# VISUAL_MODERATION_SOFTENING since 2026-12-14 (the real-person rule moved into the always-on guardrails).
_PINNED = {
    "KOREAN_STYLE_RULES": "e95c94297f0d1f5f805f8c1a879059eddcbe3649963cdbc11ef2a4d92eb02036",
    "DIGEST_LANGUAGE_RULES": "beaa0b956bef4b336b7818fbd74dabfeaba89ef0ec5f20766985f1aca653bf6d",
    "VISUAL_STYLE_GUIDANCE": "8bfc2d13c5cf36c234672160fbc0f711c2c4b7d77eda6f2d5c1e447d3ebc3577",
    "VISUAL_STYLE_AESTHETIC": "015840589acd8fe44d94c348b677829d5fdaf1f5917e0efa1ba150d55c74518c",
    "VISUAL_GUARDRAILS": "852935da017e2573ebcc5edcada0affd3cd5a470bc431be58af804e0b5f2246c",
    "VISUAL_MODERATION_SOFTENING": "e0f16804363b62ef4d462c63fa0838c0e711cabf5ce8d447115d3014bee10281",
    "VISUAL_CHARACTER_SHEET": "4499ef02e55586e59837b06d144333458bd977d1fcbcf041cbb913cec8ac2862",
}


@pytest.mark.parametrize("name", sorted(_PINNED))
def test_the_shared_prompt_text_is_unchanged(name):
    assert hashlib.sha256(getattr(prompts, name).encode()).hexdigest() == _PINNED[name]
