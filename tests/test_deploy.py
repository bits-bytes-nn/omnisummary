import importlib.util
import os
import shutil
import sys
from pathlib import Path

import pytest

if shutil.which("node") is None and not os.environ.get("CI"):
    # scripts/deploy.py imports aws_cdk, which runs Node; CI always has it, so there a missing one fails.
    pytest.skip("the deploy script tests need Node.js, which aws_cdk runs", allow_module_level=True)

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "deploy.py"
_CONFIG = Path(__file__).resolve().parent.parent / "config" / "config-template.yaml"


@pytest.fixture
def deploy(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("deploy_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_script"] = module
    spec.loader.exec_module(module)
    real_app = module.App
    monkeypatch.setattr(module, "CONFIG_PATH", _CONFIG)
    monkeypatch.setattr(module, "load_dotenv", lambda *_: None)
    monkeypatch.setenv("ALERT_EMAIL", "ops@example.com")
    monkeypatch.setenv("CDK_DEFAULT_ACCOUNT", "123456789012")
    monkeypatch.setattr(module, "App", lambda: real_app(outdir=str(tmp_path)))
    return module


def _stacks(tmp_path) -> set[str]:
    return {p.name.removesuffix(".template.json") for p in tmp_path.glob("*.template.json")}


class TestDigestImageRef:
    def test_without_a_pin_the_deploy_refuses(self, deploy, monkeypatch, tmp_path):
        # Unpinned, every Lambda would reference :latest and a deploy that changed anything else on a
        # function moved it to whatever image was pushed last. Synthesizing the foundation alone instead
        # dropped the exports the live application stack imports, so an update failed.
        monkeypatch.delenv("DIGEST_IMAGE_REF", raising=False)
        monkeypatch.delenv("FOUNDATION_ONLY", raising=False)
        with pytest.raises(SystemExit, match="DIGEST_IMAGE_REF is unset"):
            deploy.main()
        # describe-images --output text prints "None" when the tag is missing.
        monkeypatch.setenv("DIGEST_IMAGE_REF", "None")
        with pytest.raises(SystemExit, match="not a sha256 digest"):
            deploy.main()

    def test_foundation_only_synthesizes_the_foundation_for_a_fresh_account(self, deploy, monkeypatch, tmp_path):
        monkeypatch.delenv("DIGEST_IMAGE_REF", raising=False)
        monkeypatch.setenv("FOUNDATION_ONLY", "1")
        deploy.main()
        assert _stacks(tmp_path) == {"omnisummary-dev-foundation"}

    def test_pushed_digests_synthesize_every_stack_pinned_to_them(self, deploy, monkeypatch, tmp_path):
        digest, research = "sha256:" + "ab" * 32, "sha256:" + "cd" * 32
        monkeypatch.setenv("DIGEST_IMAGE_REF", digest)
        monkeypatch.setenv("RESEARCH_IMAGE_REF", research)
        monkeypatch.delenv("FOUNDATION_ONLY", raising=False)
        deploy.main()
        assert _stacks(tmp_path) == {
            "omnisummary-dev-foundation",
            "omnisummary-dev-application",
            "omnisummary-dev-research",
        }
        assert digest in (tmp_path / "omnisummary-dev-application.template.json").read_text()
        assert research in (tmp_path / "omnisummary-dev-research.template.json").read_text()

    def test_an_unpinned_research_image_refuses(self, deploy, monkeypatch):
        monkeypatch.setenv("DIGEST_IMAGE_REF", "sha256:" + "ab" * 32)
        monkeypatch.delenv("RESEARCH_IMAGE_REF", raising=False)
        monkeypatch.delenv("FOUNDATION_ONLY", raising=False)
        with pytest.raises(SystemExit, match="RESEARCH_IMAGE_REF"):
            deploy.main()


class TestRefusals:
    """Each refusal stops a deploy that would break the live account silently; deleting any of them used
    to leave the suite green."""

    def test_a_missing_config_yaml_refuses_rather_than_shipping_the_template(self, deploy, monkeypatch, tmp_path):
        monkeypatch.setattr(deploy, "CONFIG_PATH", tmp_path / "config.yaml")
        with pytest.raises(SystemExit, match="is missing"):
            deploy.main()

    def test_without_the_alert_email_the_deploy_refuses(self, deploy, monkeypatch):
        # 10-22: a deploy without it removed the SNS subscription, and alerts reached nobody.
        monkeypatch.delenv("ALERT_EMAIL", raising=False)
        with pytest.raises(SystemExit, match="ALERT_EMAIL is unset"):
            deploy.main()

    def test_without_the_cdk_account_the_deploy_refuses(self, deploy, monkeypatch):
        monkeypatch.delenv("CDK_DEFAULT_ACCOUNT", raising=False)
        with pytest.raises(SystemExit, match="CDK_DEFAULT_ACCOUNT is unset"):
            deploy.main()

    def test_an_edition_on_another_bucket_or_prefix_refuses(self, deploy, monkeypatch, tmp_path):
        import shutil

        config_dir = tmp_path / "config"
        config_dir.mkdir()
        shutil.copy(_CONFIG, config_dir / "config-template.yaml")
        invest = (_CONFIG.parent / "invest-template.yaml").read_text()
        (config_dir / "invest-template.yaml").write_text(
            invest.replace('s3_prefix: "invest"', 's3_prefix: "digest_state"')
        )
        monkeypatch.setattr(deploy, "CONFIG_PATH", config_dir / "config-template.yaml")
        with pytest.raises(SystemExit, match="is not its own prefix"):
            deploy.main()
