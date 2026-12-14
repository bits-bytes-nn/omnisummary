"""The image's own check, run inside a built image by CI and by scripts/release.sh (one definition, so the two
cannot drift): every Lambda handler imports with no network or credentials, and the baked config loads as a
deployable one. `python -m entrypoints.image_check`; OMNISUMMARY_EDITION picks the edition."""

import os
import sys
from pathlib import Path

import entrypoints.digest_handler  # noqa: F401
import entrypoints.threads_refresh_handler  # noqa: F401
import entrypoints.visual_handler  # noqa: F401
from shared import Config
from shared.config import EDITION_ENV, local_editions


def main() -> None:
    """`--all` checks the AI/ML edition and every local edition in one run (release.sh, CI); otherwise the one
    OMNISUMMARY_EDITION names."""
    if "--all" in sys.argv[1:]:
        for edition in ["", *local_editions()]:
            check(edition)
    else:
        check(os.environ.get(EDITION_ENV, "").strip())


def check(expected: str) -> None:
    config = Config.load(expected or None)
    problems = [
        # A wrong file baked under the edition's name (or a missing one) would deploy the wrong edition.
        f"loaded edition '{config.edition}', expected '{expected}'" if config.edition != expected else "",
        # The AI edition's config carries trend searches and the code default is empty, so this fails exactly when
        # an AI image resolved to bare code defaults (a missing COPY, a config it cannot validate). Another edition
        # resolving to the defaults already fails the edition check above, and may run without web search.
        (
            "the image resolved to bare code defaults"
            if not config.edition and not config.collectors.web_search.trend_searches
            else ""
        ),
        (
            "character reference sheet missing"
            if config.pipeline.enable_comic
            and config.pipeline.visual_character_enabled
            and not Path(config.pipeline.visual_character_reference).is_file()
            else ""
        ),
        # Every edition beside the AI one posts to the same account under its own rules (its footer, where it
        # needs one, is its own config's: the investing disclaimer is pinned by tests/test_image_check.py).
        (
            f"edition '{config.edition}' has no domain rules"
            if config.edition and not config.pipeline.domain_rules
            else ""
        ),
    ]
    # SystemExit, not assert: `python -O` strips asserts, and the check must fail the build either way.
    if failed := [p for p in problems if p]:
        raise SystemExit("image check failed: " + "; ".join(failed))
    print(
        "image OK:",
        config.edition or "ai",
        config.aws.region,
        config.aws.digest_cron_hour,
        config.aws.digest_cron_minute,
    )


if __name__ == "__main__":
    main()
