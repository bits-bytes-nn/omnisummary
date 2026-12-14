import json
import os
import shutil
from pathlib import Path

import pytest

if shutil.which("node") is None and not os.environ.get("CI"):
    # CI always has Node, so there a missing one fails instead of skipping.
    pytest.skip("the CDK stack tests need Node.js, which aws_cdk runs", allow_module_level=True)

from aws_cdk import App, Environment
from aws_cdk.assertions import Match, Template

from infrastructure.foundation_stack import OmniSummaryFoundationStack
from infrastructure.research_stack import OmniSummaryResearchStack
from shared import Config

CONFIG_TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "config-template.yaml"
DIGEST = "sha256:" + "a" * 64


@pytest.fixture(scope="module")
def research():
    config = Config.from_yaml(str(CONFIG_TEMPLATE))
    env = Environment(account="123456789012", region=config.aws.region)
    app = App()
    foundation = OmniSummaryFoundationStack(app, "fnd", config=config, alert_email="alerts@example.com", env=env)
    stack = OmniSummaryResearchStack(
        app, "research", config=config, foundation=foundation, research_image_ref=DIGEST, env=env
    )
    return Template.from_stack(stack), config


def test_the_runtime_takes_only_tokens_from_its_own_app_client(research):
    template, _ = research
    [runtime] = template.find_resources("AWS::BedrockAgentCore::Runtime").values()
    authorizer = runtime["Properties"]["AuthorizerConfiguration"]["CustomJWTAuthorizer"]
    assert len(authorizer["AllowedClients"]) == 1
    assert "openid-configuration" in json.dumps(authorizer["DiscoveryUrl"])
    [client_id] = template.find_resources("AWS::Cognito::UserPoolClient")
    assert authorizer["AllowedClients"][0] == {"Ref": client_id}


def test_the_app_client_is_machine_to_machine_with_a_secret(research):
    template, _ = research
    template.has_resource_properties(
        "AWS::Cognito::UserPoolClient",
        {"GenerateSecret": True, "AllowedOAuthFlows": ["client_credentials"], "AllowedOAuthFlowsUserPoolClient": True},
    )
    template.has_resource_properties(
        "AWS::Cognito::UserPool", {"AdminCreateUserConfig": {"AllowAdminCreateUserOnly": True}}
    )


def test_the_runtime_runs_the_pinned_image(research):
    template, _ = research
    [runtime] = template.find_resources("AWS::BedrockAgentCore::Runtime").values()
    uri = json.dumps(runtime["Properties"]["AgentRuntimeArtifact"]["ContainerConfiguration"]["ContainerUri"])
    assert DIGEST in uri and ":latest" not in uri
    assert runtime["Properties"]["ProtocolConfiguration"] == "HTTP"


def _statements(template: Template) -> list[dict]:
    # The runtime role's policy only: LogRetention brings its own Lambda role and policy.
    [policy] = [
        p for name, p in template.find_resources("AWS::IAM::Policy").items() if name.startswith("ResearchRuntimeRole")
    ]
    return policy["Properties"]["PolicyDocument"]["Statement"]


def test_the_runtime_role_writes_only_reports_and_hosted_images(research):
    template, _ = research
    writes = [s for s in _statements(template) if "s3:PutObject" in json.dumps(s["Action"])]
    [write] = writes
    text = json.dumps(write["Resource"])
    assert "digest_state/research/*" in text and "threads/*" in text
    assert not any("s3:DeleteObject" in json.dumps(s["Action"]) for s in _statements(template))


def test_the_runtime_role_reads_memory_and_never_writes_it(research):
    template, _ = research
    actions = json.dumps([s["Action"] for s in _statements(template)])
    assert "bedrock-agentcore:ListEvents" in actions and "bedrock-agentcore:CreateEvent" not in actions


def test_the_runtime_role_is_assumable_only_by_agentcore_in_this_account(research):
    template, _ = research
    template.has_resource_properties(
        "AWS::IAM::Role",
        {
            "AssumeRolePolicyDocument": {
                "Statement": [
                    Match.object_like(
                        {
                            "Principal": {"Service": "bedrock-agentcore.amazonaws.com"},
                            "Condition": {"StringEquals": {"aws:SourceAccount": Match.any_value()}},
                        }
                    )
                ]
            }
        },
    )


def test_the_outputs_are_what_the_client_needs(research):
    template, _ = research
    outputs = template.to_json()["Outputs"]
    assert {"ResearchRuntimeArn", "ResearchTokenUrl", "ResearchClientId", "ResearchScope"} <= set(outputs)
    assert "Secret" not in json.dumps(outputs)


def test_the_runtime_log_group_is_not_created_by_the_stack(research):
    """The Runtime creates its own log group on creation; a LogGroup resource collided with it on the first deploy
    (2026-12-13), so the stack only sets its retention."""
    template, _ = research
    assert template.find_resources("AWS::Logs::LogGroup") == {}
    assert template.find_resources("Custom::LogRetention")


def test_the_runtime_role_reads_only_the_research_secrets(research):
    from shared.constants import RESEARCH_SECRETS

    template, _ = research
    [ssm] = [s for s in _statements(template) if s["Action"] == "ssm:GetParameter"]
    names = sorted(json.dumps(r).rsplit("/", 1)[-1].split('"')[0] for r in ssm["Resource"])
    assert names == sorted(RESEARCH_SECRETS)
