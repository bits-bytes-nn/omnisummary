"""The deep-research agent on Amazon Bedrock AgentCore Runtime, reachable WITHOUT AWS credentials: a Cognito
app client (OAuth 2.0 client credentials) issues the bearer token the Runtime's JWT authorizer checks. The
caller (research_cli.py, the OpenClaw skill on Discord) holds only that client's id and secret."""

from __future__ import annotations

from aws_cdk import Aws, CfnOutput, Duration, RemovalPolicy, Stack, Tags
from aws_cdk import aws_cognito as cognito
from aws_cdk import aws_iam as iam
from aws_cdk import aws_logs as logs
from aws_cdk.aws_bedrockagentcore import CfnRuntime
from constructs import Construct

from infrastructure.foundation_refs import FoundationRefs
from infrastructure.foundation_stack import OmniSummaryFoundationStack
from shared import Config
from shared.constants import RESEARCH_SECRETS

RESOURCE_SERVER = "omnisummary-research"
SCOPE = "invoke"


class OmniSummaryResearchStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: Config,
        foundation: OmniSummaryFoundationStack,
        research_image_ref: str,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        project_name, stage = config.aws.project_name, config.aws.stage
        Tags.of(self).add("Project", project_name)
        Tags.of(self).add("Stage", stage)
        # Not on the SSM parameters: a tag change is a property change, and on a secret placeholder that
        # re-puts the placeholder over the live value (tests/test_infrastructure.py pins their tags).
        Tags.of(self).add("ManagedBy", "CDK", exclude_resource_types=["AWS::SSM::Parameter"])
        # Deploy order only; the foundation's resources come through `refs`, never through an export.
        self.add_stack_dependency(foundation)
        refs = FoundationRefs(self, "Foundation", config=config)

        # Machine-to-machine only: nobody signs up or signs in, the one app client takes a token with its secret.
        pool = cognito.UserPool(
            self,
            "ResearchUserPool",
            user_pool_name=f"{project_name}-{stage}-research",
            self_sign_up_enabled=False,
            removal_policy=RemovalPolicy.DESTROY,
        )
        domain = pool.add_domain(
            "ResearchTokenDomain",
            cognito_domain=cognito.CognitoDomainOptions(
                domain_prefix=f"{project_name}-{stage}-research-{Aws.ACCOUNT_ID}"
            ),
        )
        invoke_scope = cognito.ResourceServerScope(scope_name=SCOPE, scope_description="Run a deep research")
        server = pool.add_resource_server("ResearchResourceServer", identifier=RESOURCE_SERVER, scopes=[invoke_scope])
        client = pool.add_client(
            "ResearchClient",
            user_pool_client_name=f"{project_name}-{stage}-research-caller",
            generate_secret=True,
            o_auth=cognito.OAuthSettings(
                flows=cognito.OAuthFlows(client_credentials=True),
                scopes=[cognito.OAuthScope.resource_server(server, invoke_scope)],
            ),
            access_token_validity=Duration.minutes(60),
        )

        role = iam.Role(
            self,
            "ResearchRuntimeRole",
            assumed_by=iam.ServicePrincipal(
                "bedrock-agentcore.amazonaws.com",
                conditions={"StringEquals": {"aws:SourceAccount": Aws.ACCOUNT_ID}},
            ),
        )
        refs.ecr_repo.grant_pull(role)
        log_group = f"arn:aws:logs:{Aws.REGION}:{Aws.ACCOUNT_ID}:log-group:/aws/bedrock-agentcore/runtimes/*"
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
                resources=[log_group, f"{log_group}:*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                # The research agent streams (Strands); the fact check and CountTokens call the rest.
                actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream", "bedrock:CountTokens"],
                resources=[
                    "arn:aws:bedrock:*::foundation-model/*",
                    f"arn:aws:bedrock:*:{Aws.ACCOUNT_ID}:inference-profile/*",
                    f"arn:aws:bedrock:*:{Aws.ACCOUNT_ID}:application-inference-profile/*",
                ],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock:GetInferenceProfile", "bedrock:ListInferenceProfiles"], resources=["*"]
            )
        )
        # Only the keys a research run reads (Tavily, OpenAlex, the Threads token and user id); the OpenAI and
        # YouTube keys under the same path are the digest's.
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    f"arn:aws:ssm:{Aws.REGION}:{Aws.ACCOUNT_ID}:parameter/{project_name}/{stage}/{name}"
                    for name in RESEARCH_SECRETS
                ],
            )
        )
        # Reads every edition's state (trends, recall); writes only its reports and the images a
        # published thread hosts.
        prefix = config.aws.s3_prefix.strip("/")
        root = f"{prefix}/" if prefix else ""
        bucket = refs.state_bucket
        role.add_to_policy(
            iam.PolicyStatement(actions=["s3:GetObject"], resources=[bucket.arn_for_objects(f"{root}*")])
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:PutObject"],
                resources=[
                    bucket.arn_for_objects(f"{root}*digest_state/research/*"),
                    bucket.arn_for_objects(f"{root}*threads/*"),
                ],
            )
        )
        role.add_to_policy(iam.PolicyStatement(actions=["s3:ListBucket"], resources=[bucket.bucket_arn]))
        # recall_digest reads the digest snapshots; it never writes them.
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock-agentcore:ListEvents"],
                resources=[refs.memory_arn, f"{refs.memory_arn}/*"],
            )
        )

        runtime = CfnRuntime(
            self,
            "ResearchRuntime",
            # Letters, digits and underscores only.
            agent_runtime_name=f"{project_name}_{stage}_research".replace("-", "_"),
            description="OmniSummary deep research (research_cli.py)",
            role_arn=role.role_arn,
            agent_runtime_artifact=CfnRuntime.AgentRuntimeArtifactProperty(
                container_configuration=CfnRuntime.ContainerConfigurationProperty(
                    container_uri=f"{refs.ecr_repo.repository_uri}@{research_image_ref}"
                )
            ),
            network_configuration=CfnRuntime.NetworkConfigurationProperty(network_mode="PUBLIC"),
            protocol_configuration="HTTP",
            authorizer_configuration=CfnRuntime.AuthorizerConfigurationProperty(
                custom_jwt_authorizer=CfnRuntime.CustomJWTAuthorizerConfigurationProperty(
                    discovery_url=(
                        f"https://cognito-idp.{Aws.REGION}.amazonaws.com/{pool.user_pool_id}"
                        "/.well-known/openid-configuration"
                    ),
                    allowed_clients=[client.user_pool_client_id],
                )
            ),
            environment_variables={
                "PROJECT_NAME": project_name,
                "STAGE": stage,
                # No S3_PREFIX: each request's edition config gives its own prefix (adapters.aws.state_location).
                "STATE_BUCKET": bucket.bucket_name,
                "MEMORY_ID": refs.memory_id,
            },
        )
        runtime.node.add_dependency(role)
        # The Runtime creates its own log group (per endpoint) when it is created, so a LogGroup resource here
        # collided with it ("already exists", first deploy 2026-12-13). LogRetention sets a month on the existing
        # group instead of keeping its logs forever.
        logs.LogRetention(
            self,
            "ResearchRuntimeLogRetention",
            log_group_name=f"/aws/bedrock-agentcore/runtimes/{runtime.attr_agent_runtime_id}-DEFAULT",
            retention=logs.RetentionDays.ONE_MONTH,
        )

        CfnOutput(self, "ResearchRuntimeArn", value=runtime.attr_agent_runtime_arn)
        CfnOutput(self, "ResearchTokenUrl", value=f"{domain.base_url()}/oauth2/token")
        CfnOutput(self, "ResearchClientId", value=client.user_pool_client_id)
        CfnOutput(self, "ResearchUserPoolId", value=pool.user_pool_id)
        CfnOutput(self, "ResearchScope", value=f"{RESOURCE_SERVER}/{SCOPE}")
