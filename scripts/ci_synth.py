#!/usr/bin/env python3
"""Offline CDK synth for CI: uses a dummy account so no AWS credentials are required."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aws_cdk import App, Environment

from infrastructure.application_stack import OmniSummaryApplicationStack
from infrastructure.foundation_stack import OmniSummaryFoundationStack
from infrastructure.research_stack import OmniSummaryResearchStack
from shared import Config

# Synth the TRACKED template, not Config.load(): config/config.yaml is gitignored, so in CI
# Config.load() silently fell back to bare code defaults — synthesizing a stack nobody deploys
# while a real template regression (a key CFN chokes on, a bad region) went unnoticed. The
# template is also what a new deployment copies, so this is the config worth proving synthesizable.
CONFIG_TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "config-template.yaml"


def main() -> None:
    config = Config.from_yaml(str(CONFIG_TEMPLATE))
    # The tracked edition templates, as deploy.py pairs them with the template: the investing Lambdas,
    # alarms and IAM scope are then synthesized through the pinned CLI too.
    editions = tuple(
        edition
        for path in sorted(CONFIG_TEMPLATE.parent.glob("*-template.yaml"))
        if path != CONFIG_TEMPLATE
        if (edition := Config.from_yaml(str(path))).edition
    )
    # Env-agnostic (no concrete account), so synth runs fully offline while still exercising the
    # CLI↔aws-cdk-lib schema handshake — the exact break a bare in-process app.synth() misses.
    env = Environment(region=config.aws.region)
    app = App()

    foundation = OmniSummaryFoundationStack(
        app,
        f"{config.aws.project_name}-{config.aws.stage}-foundation",
        config=config,
        alert_email=os.getenv("ALERT_EMAIL", "ci@example.com"),
        editions=tuple(edition.edition for edition in editions),
        edition_prefixes=tuple(edition.aws.s3_prefix for edition in editions),
        availability_editions=tuple(edition.edition for edition in editions if edition.pipeline.availability),
        env=env,
    )
    # Pass the SAME arg set as deploy.py (incl. a sha256 image ref) so the synthesized resource
    # graph MATCHES production — the `sha256:`-prefix image-pin branch (the exact deploy mechanism)
    # is then exercised in CI, not only on a real deploy. No secrets: the stack takes none, and the
    # SSM parameters it creates hold a placeholder (scripts/put_secrets.py writes the real values).
    OmniSummaryApplicationStack(
        app,
        f"{config.aws.project_name}-{config.aws.stage}-application",
        config=config,
        foundation=foundation,
        digest_image_ref=os.getenv("DIGEST_IMAGE_REF", "sha256:" + "0" * 64),
        editions=editions,
        env=env,
    )
    OmniSummaryResearchStack(
        app,
        f"{config.aws.project_name}-{config.aws.stage}-research",
        config=config,
        foundation=foundation,
        research_image_ref=os.getenv("RESEARCH_IMAGE_REF", "sha256:" + "1" * 64),
        env=env,
    )
    app.synth()
    print(f"CDK synth succeeded (offline CI mode, editions: {', '.join(e.edition for e in editions) or 'none'})")


if __name__ == "__main__":
    main()
