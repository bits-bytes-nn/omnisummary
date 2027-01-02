import importlib.util
import sys
from pathlib import Path

import pytest

from shared.config import Config, ModelsConfig
from shared.models import (
    CLAUDE_OPUS_5_5,
    CLAUDE_SONNET_4_6,
    DEFAULT_MODEL,
    GPT_6_1_SOL,
    GPT_6_1_TERRA,
    STAGE_DEFAULTS,
    ModelStage,
)

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "put_inference_profiles.py"
_REGION = "us-west-2"
_ACCOUNT = "123456789012"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("put_inference_profiles", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["put_inference_profiles"] = module
    spec.loader.exec_module(module)
    return module


def _no_account() -> str:
    raise AssertionError("a foundation-model ARN has no account and must not look one up")


class TestCopyFromArn:
    @pytest.mark.parametrize("model", [GPT_6_1_SOL, GPT_6_1_TERRA])
    def test_a_bare_model_id_becomes_a_foundation_model_arn(self, script, model):
        # The resolver falls back to the bare id when no system-defined profile exists; an
        # inference-profile ARN around a bare id names nothing and CreateInferenceProfile rejects it.
        arn = script._copy_from_arn(model, model, _REGION, _no_account)
        assert arn == f"arn:aws:bedrock:{_REGION}::foundation-model/{model}"

    @pytest.mark.parametrize("prefix", ["global", "us"])
    def test_a_system_defined_profile_id_becomes_an_inference_profile_arn(self, script, prefix):
        model = GPT_6_1_SOL
        arn = script._copy_from_arn(f"{prefix}.{model}", model, _REGION, lambda: _ACCOUNT)
        assert arn == f"arn:aws:bedrock:{_REGION}:{_ACCOUNT}:inference-profile/{prefix}.{model}"

    def test_an_arn_is_passed_through(self, script):
        model = GPT_6_1_TERRA
        source = f"arn:aws:bedrock:{_REGION}:{_ACCOUNT}:inference-profile/global.{model}"
        assert script._copy_from_arn(source, model, _REGION, _no_account) == source


class TestConfiguredModels:
    def test_both_editions_models_are_listed_with_their_stages(self, script):
        ai = Config(models=ModelsConfig(stages={"ranking": CLAUDE_OPUS_5_5}))
        invest = Config(edition="invest", models=ModelsConfig(stages={"digest": GPT_6_1_SOL}))
        models = script._configured_models([ai, invest])
        research = STAGE_DEFAULTS[ModelStage.RESEARCH]
        assert set(models) == {CLAUDE_OPUS_5_5, DEFAULT_MODEL, research, GPT_6_1_SOL}
        assert models[CLAUDE_OPUS_5_5] == "ai: ranking"
        assert "research, eval-judge" in models[research]
        assert models[GPT_6_1_SOL] == "invest: digest"

    def test_the_token_count_model_gets_no_profile(self, script):
        assert CLAUDE_SONNET_4_6 not in script._configured_models([Config()])

    def test_every_edition_file_is_loaded_and_templates_are_not(self, script, tmp_path, monkeypatch):
        for name in ("config.yaml", "invest.yaml", "config-template.yaml", "invest-template.yaml"):
            (tmp_path / name).write_text("")
        loaded: list[str] = []
        monkeypatch.setattr(script.Config, "load", lambda edition=None: loaded.append(edition) or Config())
        assert len(script._edition_configs(tmp_path)) == 2
        assert loaded == ["", "invest"]


class TestMain:
    """--delete removes AWS resources; --dry-run must touch none."""

    @pytest.fixture
    def run(self, script, monkeypatch):
        from unittest.mock import MagicMock, patch

        from adapters.bedrock import BedrockCrossRegionModelHelper

        config = Config()
        config.aws.project_name, config.aws.stage = "omnisummary", "dev"
        monkeypatch.setattr(script, "CONFIG_PATH", _SCRIPT)
        live = BedrockCrossRegionModelHelper.application_profile_name(
            config.models.for_stage(ModelStage.DIGEST), config.aws.project_name, config.aws.stage
        )
        client = MagicMock()
        client.get_paginator.return_value.paginate.return_value = [
            {
                "inferenceProfileSummaries": [
                    {"inferenceProfileName": live, "inferenceProfileArn": "arn:live"},
                    # A model no stage uses any more is still this project's; another project's is not.
                    {"inferenceProfileName": "omnisummary-dev-local-old-model", "inferenceProfileArn": "arn:retired"},
                    {"inferenceProfileName": "other-dev-old-model", "inferenceProfileArn": "arn:other"},
                ]
            }
        ]
        client.create_inference_profile.return_value = {"inferenceProfileArn": "arn:new"}
        session = MagicMock(client=MagicMock(return_value=client))

        def _run(*argv):
            with patch.object(script.Config, "load", return_value=config):
                with patch("adapters.aws.boto3.Session", return_value=session):
                    with patch.object(BedrockCrossRegionModelHelper, "_resolve", return_value="global.model"):
                        with patch.object(sys, "argv", ["put_inference_profiles.py", *argv]):
                            assert script.main() == 0
            return client

        return _run

    def test_delete_removes_every_profile_of_this_project_and_no_other(self, run):
        client = run("--delete")
        deleted = {c.kwargs["inferenceProfileIdentifier"] for c in client.delete_inference_profile.call_args_list}
        assert deleted == {"arn:live", "arn:retired"}
        client.create_inference_profile.assert_not_called()

    def test_delete_dry_run_deletes_nothing(self, run):
        client = run("--delete", "--dry-run")
        client.delete_inference_profile.assert_not_called()
        client.create_inference_profile.assert_not_called()

    def test_dry_run_creates_nothing(self, run):
        client = run("--dry-run")
        client.create_inference_profile.assert_not_called()
        client.delete_inference_profile.assert_not_called()

    def test_a_run_creates_the_missing_profiles_tagged_with_their_stage(self, run):
        client = run()
        stages = {
            next(t["value"] for t in c.kwargs["tags"] if t["key"] == "Stage")
            for c in client.create_inference_profile.call_args_list
        }
        assert stages == {"dev", "dev-local"}
