#!/usr/bin/env python3
"""The models this checkout can run, and which one each stage of an edition runs on. Calls nothing.

    uv run python scripts/models.py                      # the AI/ML edition (OMNISUMMARY_EDITION picks another)
    OMNISUMMARY_MODELS="openai.gpt-6.2-sol" uv run python scripts/models.py   # what that override would run

Any built-in id below can go in `models.default` / `models.stages.<stage>` of a config file, or in
OMNISUMMARY_MODELS for one run ("<id>" sets the default; "default=<id> ranking=<id> image=<id>" sets several).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.config import Config  # noqa: E402
from shared.models import BUILTIN_MODELS  # noqa: E402


def main() -> None:
    config = Config.load()
    registered = {**BUILTIN_MODELS, **config.models.registry}
    in_use = config.models.in_use()
    print("Registered models (Bedrock Converse):")
    for model_id, info in sorted(registered.items()):
        price = f"${info.price.input:g}/${info.price.output:g} per M in/out" if info.price else "no price set"
        mark = "*" if model_id in in_use else " "
        print(f" {mark} {model_id:<32} {info.provider:<9} effort={info.effort or 'default':<7} {price}")
    print(f"\nEdition '{config.edition or 'ai'}' stages (* above = in use):")
    for model_id, stages in in_use.items():
        print(f"   {model_id:<32} {', '.join(s.value for s in stages)}")
    print(f"   {config.models.image:<32} comic image (OpenAI Images API)")


if __name__ == "__main__":
    main()
