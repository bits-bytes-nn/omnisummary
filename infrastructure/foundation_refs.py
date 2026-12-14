"""The foundation stack's resources as seen from another stack: found by name, or read from the parameters the
foundation publishes (generated role ARNs, the memory id), never through a CloudFormation export. An export
pins its producer: while another stack imports it, the foundation can neither change nor drop it, which is how
removing the comment-reply role once needed a hand-ordered two-stack deploy."""

from __future__ import annotations

from aws_cdk import Stack
from aws_cdk import aws_ecr as ecr
from aws_cdk import aws_iam as iam
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sqs as sqs
from aws_cdk import aws_ssm as ssm
from constructs import Construct

from shared import Config
from shared.naming import (
    MEMORY_ID_KEY,
    TOKEN_REFRESH_ROLE_KEY,
    alerts_topic_name,
    async_dlq_name,
    ecr_repository_name,
    edition_role_key,
    infra_parameter_name,
    state_bucket_name,
)


class FoundationRefs(Construct):
    def __init__(self, scope: Construct, construct_id: str, *, config: Config) -> None:
        super().__init__(scope, construct_id)
        stack = Stack.of(self)
        self._project, self._stage = config.aws.project_name, config.aws.stage
        project, stage = self._project, self._stage
        self._roles: dict[str, iam.IRole] = {}
        self._parameters: dict[str, str] = {}

        self.state_bucket = s3.Bucket.from_bucket_name(
            self,
            "StateBucket",
            state_bucket_name(
                config.aws.state_bucket_name, project, stage, Stack.of(self).account, Stack.of(self).region
            ),
        )
        self.ecr_repo = ecr.Repository.from_repository_name(self, "AgentEcrRepo", ecr_repository_name(project, stage))
        self.alerts_topic = sns.Topic.from_topic_arn(
            self,
            "AlertsTopic",
            f"arn:{stack.partition}:sns:{stack.region}:{stack.account}:{alerts_topic_name(project, stage)}",
        )
        self.async_dlq = sqs.Queue.from_queue_arn(
            self,
            "AsyncInvokeDLQ",
            f"arn:{stack.partition}:sqs:{stack.region}:{stack.account}:{async_dlq_name(project, stage)}",
        )

    def _parameter(self, key: str) -> str:
        # Read only when a stack uses it: an unused deploy-time parameter is template noise (cfn-lint W2001).
        if key not in self._parameters:
            self._parameters[key] = ssm.StringParameter.value_for_string_parameter(
                self, infra_parameter_name(self._project, self._stage, key)
            )
        return self._parameters[key]

    def _role(self, key: str, construct: str) -> iam.IRole:
        if key not in self._roles:
            # Immutable: the foundation owns the role's policies; a grant made here would be silently dropped
            # rather than land in another stack.
            self._roles[key] = iam.Role.from_role_arn(self, construct, self._parameter(key), mutable=False)
        return self._roles[key]

    def edition_role(self, edition: str) -> iam.IRole:
        """The pipeline role of an edition ("" is the AI/ML edition)."""
        return self._role(edition_role_key(edition), f"{edition.capitalize()}LambdaRole")

    @property
    def token_refresh_role(self) -> iam.IRole:
        return self._role(TOKEN_REFRESH_ROLE_KEY, "TokenRefreshRole")

    @property
    def memory_id(self) -> str:
        return self._parameter(MEMORY_ID_KEY)

    @property
    def memory_arn(self) -> str:
        stack = Stack.of(self)
        return f"arn:{stack.partition}:bedrock-agentcore:{stack.region}:{stack.account}:memory/{self.memory_id}"
