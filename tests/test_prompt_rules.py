"""The shared prompt text moved out of shared/config.py into application/prompts/rules.py (2026-12-13) with every
byte kept: a change to any of it is a prompt change, which a blind both-order eval must win first (CLAUDE.md).
Update a digest here only together with that eval's result."""

import hashlib

import pytest

import application.prompts as prompts

# sha256 of each text as main fec7974 defined it in shared/config.py.
_PINNED = {
    "KOREAN_PROSE_RULES": "f42a5b4c3823d190c7a28e857de1e3bed7f6d2aee037a3802f68a4edd489f997",
    "KOREAN_STYLE_RULES": "e95c94297f0d1f5f805f8c1a879059eddcbe3649963cdbc11ef2a4d92eb02036",
    "DIGEST_LANGUAGE_RULES": "beaa0b956bef4b336b7818fbd74dabfeaba89ef0ec5f20766985f1aca653bf6d",
    "VISUAL_STYLE_GUIDANCE": "8bfc2d13c5cf36c234672160fbc0f711c2c4b7d77eda6f2d5c1e447d3ebc3577",
    "VISUAL_STYLE_AESTHETIC": "015840589acd8fe44d94c348b677829d5fdaf1f5917e0efa1ba150d55c74518c",
    "VISUAL_GUARDRAILS": "c093330f47e9e3c38698b73a18b696c11afeb58b2cfebb938b234a849b74ce21",
    "VISUAL_MODERATION_SOFTENING": "ca913cf09cf2680a7ff7c9611bf7aed5ecb67d0b4382721b6038c11d26cf7625",
    "VISUAL_CHARACTER_SHEET": "4499ef02e55586e59837b06d144333458bd977d1fcbcf041cbb913cec8ac2862",
}


@pytest.mark.parametrize("name", sorted(_PINNED))
def test_the_shared_prompt_text_is_unchanged(name):
    assert hashlib.sha256(getattr(prompts, name).encode()).hexdigest() == _PINNED[name]
