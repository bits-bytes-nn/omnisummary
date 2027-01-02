"""Create this project's Bedrock APPLICATION inference profiles, tagged for cost allocation.

On-demand Bedrock has no taggable resource behind InvokeModel, so its token spend cannot be
attributed to a cost-allocation tag — in a shared account (this one bills several workloads against
the same Claude models) the Bedrock line is a single unattributable total. An application inference
profile IS taggable, and invoking through its ARN attributes the usage to those tags.

Not CloudFormation: the profiles must live in `aws.bedrock_region` (us-west-2) while the stacks
deploy to `aws.region` (ap-northeast-2), and a second regional stack plus its bootstrap is
disproportionate for a reporting concern. Same reasoning as scripts/put_secrets.py.

    uv run python scripts/put_inference_profiles.py [--dry-run] [--delete]

Idempotent: an existing profile with the expected name is left alone. The runtime looks profiles up
by that name and falls back to the system-defined inference profile when none exists, so running
this is optional — it only changes how the usage is BILLED, never whether a call works.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"

from adapters.aws import operator_session as aws_session  # noqa: E402
from adapters.bedrock import BedrockCrossRegionModelHelper  # noqa: E402
from shared import Config  # noqa: E402
from shared.config import local_editions  # noqa: E402
from shared.models import ModelStage  # noqa: E402


def _configured_models(configs: list[Config]) -> dict[str, str]:
    """Every model these editions invoke, with the stages that select it. A profile is only worth
    creating for models actually in use, and the editions share one account and one set of profiles.
    The token-count stage is left out: CountTokens takes the base model id, never a profile."""
    wanted: dict[str, list[str]] = {}
    for config in configs:
        edition = config.edition or "ai"
        for model, stages in config.models.in_use().items():
            names = [stage.value for stage in stages if stage is not ModelStage.TOKEN_COUNT]
            if names:
                wanted.setdefault(model, []).append(f"{edition}: {', '.join(names)}")
    return {model: "; ".join(settings) for model, settings in wanted.items()}


def _edition_configs(config_dir: Path) -> list[Config]:
    """The AI config plus every edition with its own `config/<edition>.yaml` (the editions share one AWS
    stage, so one profile per model covers them all)."""
    editions = local_editions(config_dir)
    return [Config.load(""), *(Config.load(edition) for edition in editions)]


def _copy_from_arn(source: str, model: str, region: str, account: Callable[[], str]) -> str:
    """The `copyFrom` ARN for what the resolver returned: an ARN as is, a system-defined profile id
    (`global.`/`us.`/`apac.` + model id), or the bare model id it falls back to, which is a
    foundation model and has no account in its ARN."""
    if source.startswith("arn:"):
        return source
    if source == model:
        return f"arn:aws:bedrock:{region}::foundation-model/{source}"
    return f"arn:aws:bedrock:{region}:{account()}:inference-profile/{source}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    parser.add_argument("--delete", action="store_true", help="delete this project's profiles instead")
    args = parser.parse_args()

    if not CONFIG_PATH.exists():
        raise SystemExit(f"{CONFIG_PATH} is missing: the profiles would be named after the template's project/stage")
    config = Config.load()
    region = config.aws.bedrock_region
    session = aws_session(config.aws, region)
    client = session.client("bedrock", region_name=region)

    existing: dict[str, str] = {}
    paginator = client.get_paginator("list_inference_profiles")
    for page in paginator.paginate(typeEquals="APPLICATION"):
        for summary in page.get("inferenceProfileSummaries", []):
            existing[summary["inferenceProfileName"]] = summary["inferenceProfileArn"]

    if args.delete:
        # By name, not by the models configured now: a retired model's profiles are this project's too.
        ours = BedrockCrossRegionModelHelper.application_profile_name("", config.aws.project_name, config.aws.stage)
        for name, arn in sorted(existing.items()):
            if not name.startswith(ours):
                continue
            if not args.dry_run:
                client.delete_inference_profile(inferenceProfileIdentifier=arn)
            print(f"  {'would delete' if args.dry_run else 'deleted'}: {name}")
        return 0

    models = _configured_models(_edition_configs(CONFIG_PATH.parent))
    print(f"region {region} | {len(models)} configured model(s) | {len(existing)} existing application profile(s)\n")

    # One set for the Lambdas (the stage) and one for local runs (`<stage>-local`, what the resolver picks
    # outside AWS), so research, eval and judge spend is told apart from production by its Stage tag.
    stages = (config.aws.stage, f"{config.aws.stage}-local")
    for (model, settings), stage in ((m, st) for m in sorted(models.items(), key=lambda kv: kv[0]) for st in stages):
        # Named from the config it tags with, not the PROJECT_NAME/STAGE env (unset locally, so a
        # prod config used to create dev-named profiles the prod Lambdas never found).
        name = BedrockCrossRegionModelHelper.application_profile_name(model, config.aws.project_name, stage)
        if name in existing:
            print(f"  exists  : {name}  ({settings})")
            continue
        # copyFrom takes the SYSTEM-DEFINED cross-region profile the runtime would otherwise use, so
        # the application profile inherits the same routing rather than pinning one region.
        source = BedrockCrossRegionModelHelper._resolve(session, model, region)
        source_arn = _copy_from_arn(
            source, model, region, lambda: session.client("sts").get_caller_identity()["Account"]
        )
        if args.dry_run:
            print(f"  would create: {name}  from {source}  ({settings})")
            continue
        created = client.create_inference_profile(
            inferenceProfileName=name,
            modelSource={"copyFrom": source_arn},
            tags=[
                {"key": "Project", "value": config.aws.project_name},
                {"key": "Stage", "value": stage},
            ],
        )
        print(f"  created : {name}  -> {created['inferenceProfileArn']}  ({settings})")

    if not args.dry_run:
        print(
            "\nActivate the `Project` cost allocation tag in Billing for these to show up in Cost "
            "Explorer (up to 24h, not retroactive)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
