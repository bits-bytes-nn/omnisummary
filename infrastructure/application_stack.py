from __future__ import annotations

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack, Tags
from aws_cdk import aws_cloudwatch as cloudwatch
from aws_cdk import aws_cloudwatch_actions as cw_actions
from aws_cdk import aws_events as events
from aws_cdk import aws_events_targets as targets
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_lambda_destinations as destinations
from aws_cdk import aws_logs as logs
from aws_cdk import aws_sqs as sqs
from aws_cdk import aws_ssm as ssm
from constructs import Construct

from infrastructure.tagging import tag_managed_by_cdk
from shared import Config
from shared.config import EDITION_ENV
from shared.constants import DIGEST_ITEMS_METRIC, METRIC_NAMESPACE, SSM_PLACEHOLDER, SSM_SECRET_ENV_VARS
from shared.naming import metric_dimensions

from .foundation_refs import FoundationRefs
from .foundation_stack import OmniSummaryFoundationStack


class OmniSummaryApplicationStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: Config,
        foundation: OmniSummaryFoundationStack,
        digest_image_ref: str = "",
        editions: tuple[Config, ...] = (),
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        project_name = config.aws.project_name
        stage = config.aws.stage

        Tags.of(self).add("Project", project_name)
        Tags.of(self).add("Stage", stage)
        tag_managed_by_cdk(self)
        # Deploy order only: every resource of the foundation is reached through `refs` (by name or a published
        # parameter), never through the stack object, so no export ties the two stacks together.
        self.add_stack_dependency(foundation)
        refs = FoundationRefs(self, "Foundation", config=config)

        # Paths are stack-managed, values never are: a template value would sit in plaintext in cdk.out,
        # the staging bucket and GetTemplate. Each starts as SSM_PLACEHOLDER; scripts/put_secrets.py
        # writes the SecureString. NEVER change a property here (not even a Description): CloudFormation
        # would re-put the placeholder over the live secret. tests/test_infrastructure.py pins this.
        for name in SSM_SECRET_ENV_VARS:
            ssm.StringParameter(
                self,
                f"Ssm-{name}",
                parameter_name=f"/{project_name}/{stage}/{name}",
                string_value=SSM_PLACEHOLDER,
            )

        # Pin to the pushed image digest when provided (DIGEST_IMAGE_REF). A bare
        # ":latest" tag string never changes in the template, so CloudFormation would
        # not redeploy the function after a new push; a digest forces the update.
        digest_tag_or_digest = (digest_image_ref or "latest").lstrip("@")

        # DLQ for failed async Lambda invokes (defined in foundation, with the per-edition pipeline roles,
        # so the on_failure send grant stays intra-stack). With retry_attempts=0, a failed run lands
        # here for inspection/replay instead of auto-retrying. The visual handler also carries a
        # per-date Threads idempotency marker (ThreadsPostLedger), so even a retry after a
        # POST-publish timeout won't double-post; retry_attempts=0 keeps that belt-and-suspenders.
        async_dlq = refs.async_dlq

        digest_lambda, visual_lambda = self._digest_edition(config, refs, async_dlq, digest_tag_or_digest)
        edition_lambdas = [
            self._digest_edition(edition_config, refs, async_dlq, digest_tag_or_digest) for edition_config in editions
        ]

        # Threads long-lived tokens expire after 60 days; refresh on a schedule well
        # inside that window so the self-posting token never lapses. Same image (carries
        # shared + httpx); writes the renewed token back to SSM.
        threads_refresh_lambda = lambda_.DockerImageFunction(
            self,
            "ThreadsRefreshLambda",
            function_name=f"{project_name}-{stage}-threads-refresh",
            code=lambda_.DockerImageCode.from_ecr(
                refs.ecr_repo,
                tag_or_digest=digest_tag_or_digest,
                cmd=["entrypoints.threads_refresh_handler.handler"],
            ),
            timeout=Duration.minutes(1),
            memory_size=256,
            role=refs.token_refresh_role,
            # The handler re-raises on failure so the Errors alarm fires; without an explicit
            # value Lambda would retry the async (EventBridge) invoke twice, re-calling the
            # Threads refresh endpoint. One attempt + the alarm is what we want.
            retry_attempts=0,
            log_group=self._log_group("ThreadsRefreshLambdaLogGroup", f"{project_name}-{stage}-threads-refresh"),
            # The heartbeat after each refresh goes under the AI/ML edition's digest_state (application.run_health).
            environment={
                "PROJECT_NAME": project_name,
                "STAGE": stage,
                "STATE_BUCKET": refs.state_bucket.bucket_name,
                "S3_PREFIX": self._state_prefix(config),
            },
        )
        events.Rule(
            self,
            "ThreadsTokenRefreshRule",
            rule_name=f"{project_name}-{stage}-threads-refresh",
            schedule=events.Schedule.rate(Duration.days(config.aws.threads_token_refresh_days)),
            targets=[targets.LambdaFunction(threads_refresh_lambda)],
        )

        # Alarm on ALL Lambdas. Created here so every Lambda already exists.
        self._add_alarms(
            {
                "Digest": digest_lambda,
                "Visual": visual_lambda,
                "ThreadsRefresh": threads_refresh_lambda,
                **{
                    f"{edition_config.edition.capitalize()}{kind}": fn
                    for edition_config, pair in zip(editions, edition_lambdas, strict=True)
                    for kind, fn in zip(("Digest", "Visual"), pair, strict=True)
                },
            },
            refs,
            async_dlq,
            project_name=project_name,
            stage=stage,
            editions={
                edition_config.edition: edition_config.aws.days_between_runs for edition_config in (config, *editions)
            },
        )

        CfnOutput(self, "StateBucket", value=refs.state_bucket.bucket_name)

    def _digest_edition(
        self,
        config: Config,
        refs: FoundationRefs,
        async_dlq: sqs.IQueue,
        digest_tag_or_digest: str,
    ) -> tuple[lambda_.Function, lambda_.Function]:
        """One edition's digest and visual Lambdas and its daily rule. The AI/ML edition (edition "")
        keeps the construct ids and function names it was first deployed with; another edition prefixes
        both (InvestDigestPipelineLambda, omnisummary-dev-invest-digest) and tells its functions which
        config to load (OMNISUMMARY_EDITION), with its own state prefix."""
        project_name, stage, edition = config.aws.project_name, config.aws.stage, config.edition
        ids = edition.capitalize()
        names = f"{project_name}-{stage}-{edition}" if edition else f"{project_name}-{stage}"
        edition_env = {EDITION_ENV: edition} if edition else {}
        state_prefix = self._state_prefix(config)

        # Daily-visual Lambda: invoked asynchronously by the digest Lambda so its
        # LLM editor + art director + gpt-image work (~2-4 min) stays off the digest's
        # critical path. Same image, loads ranked items from AgentCore Memory.
        visual_lambda = lambda_.DockerImageFunction(
            self,
            f"{ids}DailyVisualLambda",
            function_name=f"{names}-visual",
            code=lambda_.DockerImageCode.from_ecr(
                refs.ecr_repo,
                tag_or_digest=digest_tag_or_digest,
                cmd=["entrypoints.visual_handler.handler"],
            ),
            # gpt-image render + Threads root post + reply-indexing retries (an IMAGE
            # root isn't addressable as a reply target for several MINUTES) can exceed 10 min; 15
            # (the Lambda max) gives the flat reply chain room to finish so comments aren't cut off.
            timeout=Duration.minutes(15),
            memory_size=512,
            role=refs.edition_role(config.edition),
            # No auto-retry: the ThreadsPostLedger idempotency marker already blocks a re-post,
            # and retry_attempts=0 avoids re-running the costly gpt-image render on failure.
            # Failures go to the DLQ for manual replay instead.
            retry_attempts=0,
            # One run at a time: the post ledger is a read-modify-write, so a duplicate async delivery
            # of the same event running alongside could pass its check and post the day twice. A
            # throttled async event waits in Lambda's queue and then finds the date marked.
            reserved_concurrent_executions=1,
            on_failure=destinations.SqsDestination(async_dlq),
            log_group=self._log_group(f"{ids}DailyVisualLambdaLogGroup", f"{names}-visual"),
            environment={
                "PROJECT_NAME": project_name,
                "STAGE": stage,
                **edition_env,
                "MEMORY_ID": refs.memory_id,
                # The visual Lambda is the Threads publish path, so it — not the digest Lambda —
                # is what knows whether the post actually landed. It notifies on a partial reply
                # chain / failed delivery; without this the notice is a silent no-op.
                "ALERT_SNS_TOPIC_ARN": refs.alerts_topic.topic_arn,
                # The visual maker keeps the Threads post ledger and hosts the image in the state
                # bucket; without these it falls through to the config-profile branch and crashes on
                # the configured aws.profile, which doesn't exist in Lambda.
                "STATE_BUCKET": refs.state_bucket.bucket_name,
                "S3_PREFIX": state_prefix,
            },
        )

        digest_lambda = lambda_.DockerImageFunction(
            self,
            f"{ids}DigestPipelineLambda",
            function_name=f"{names}-digest",
            code=lambda_.DockerImageCode.from_ecr(
                refs.ecr_repo,
                tag_or_digest=digest_tag_or_digest,
                cmd=["entrypoints.digest_handler.handler"],
            ),
            timeout=Duration.minutes(15),
            memory_size=1024,
            role=refs.edition_role(config.edition),
            # No auto-retry on the daily cron invoke: the pipeline is not idempotent (a retry
            # re-posts the digest). A failure goes to the DLQ for inspection/manual replay.
            retry_attempts=0,
            on_failure=destinations.SqsDestination(async_dlq),
            log_group=self._log_group(f"{ids}DigestPipelineLambdaLogGroup", f"{names}-digest"),
            environment={
                "STATE_BUCKET": refs.state_bucket.bucket_name,
                "S3_PREFIX": state_prefix,
                "PROJECT_NAME": project_name,
                "STAGE": stage,
                **edition_env,
                "ALERT_SNS_TOPIC_ARN": refs.alerts_topic.topic_arn,
                "MEMORY_ID": refs.memory_id,
                "VISUAL_FUNCTION_NAME": visual_lambda.function_name,
            },
        )

        # Named by its schedule: the daily rules keep their names (a rename replaces the live rule), a rule on
        # named days carries them ("-digest-fri").
        weekday = config.aws.digest_cron_weekday
        daily = weekday == "*"
        events.Rule(
            self,
            f"{ids}DailyDigestRule" if daily else f"{ids}DigestRule",
            rule_name=f"{names}-daily-digest" if daily else f"{names}-digest-{weekday.lower()}",
            schedule=events.Schedule.cron(
                hour=config.aws.digest_cron_hour,
                minute=config.aws.digest_cron_minute,
                **({} if daily else {"week_day": weekday}),
            ),
            targets=[targets.LambdaFunction(digest_lambda)],
        )
        return digest_lambda, visual_lambda

    @staticmethod
    def _state_prefix(config: Config) -> str:
        return f"{config.aws.s3_prefix}/digest_state" if config.aws.s3_prefix else "digest_state"

    def _add_alarms(
        self,
        lambdas: dict[str, lambda_.Function],
        refs: FoundationRefs,
        async_dlq: sqs.IQueue,
        *,
        project_name: str,
        stage: str,
        editions: dict[str, int] | None = None,
    ) -> None:
        # The EMF-backed metrics below are published with these dimensions (adapters/metrics.py), so
        # the alarm MUST carry the same map: an undimensioned alarm reads every deployment's
        # datapoints as one series, which made a dev run of 5 items keep prod's empty-digest alarm
        # green on a day prod shipped nothing.
        alarm_action = cw_actions.SnsAction(refs.alerts_topic)
        for name, fn in lambdas.items():
            # Crashes (raised exceptions) — Errors metric.
            errors = fn.metric_errors(period=Duration.minutes(5)).create_alarm(
                self,
                f"{name}ErrorsAlarm",
                threshold=1,
                evaluation_periods=1,
                treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
            )
            errors.add_alarm_action(alarm_action)
            # Also alarm when max Duration nears the configured timeout (90%): an early warning that a
            # run is close to the visual-Lambda "ran out of time mid Threads post" case.
            timeout_ms = fn.timeout.to_milliseconds() if fn.timeout else 0
            if timeout_ms:
                duration = fn.metric_duration(period=Duration.minutes(5), statistic="Maximum").create_alarm(
                    self,
                    f"{name}TimeoutAlarm",
                    threshold=timeout_ms * 0.9,
                    evaluation_periods=1,
                    treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
                )
                duration.add_alarm_action(alarm_action)

        # A daily edition: the EMF metric lands once a run, so a 24h window with missing-data=BREACHING catches both
        # an empty digest and a skipped run. A weekly edition: missing data is NOT breaching (its six quiet days,
        # and the days before its first run, are not failures; a breaching window sat in ALARM from the deploy on
        # 2026-12-13 until the first datapoint), and any 0 among its days alarms (datapoints_to_alarm=1). A weekly run
        # that never starts (a disabled rule) raises none of these alarms: CloudWatch caps period * evaluations at 7
        # days. The AI/ML digest Lambda's run-health check reports it instead (application/run_health.py).
        # One per edition, each on its own dimension map, so one edition's run cannot keep another's green.
        for edition, days in (editions or {"": 1}).items():
            empty_digest = cloudwatch.Metric(
                namespace=METRIC_NAMESPACE,
                metric_name=DIGEST_ITEMS_METRIC,
                dimensions_map=metric_dimensions(project_name, stage, edition),
                period=Duration.hours(24),
                statistic="Maximum",
            ).create_alarm(
                self,
                f"{edition.capitalize()}EmptyDigestAlarm",
                threshold=1,
                comparison_operator=cloudwatch.ComparisonOperator.LESS_THAN_THRESHOLD,
                evaluation_periods=days,
                datapoints_to_alarm=1 if days > 1 else None,
                treat_missing_data=(
                    cloudwatch.TreatMissingData.NOT_BREACHING if days > 1 else cloudwatch.TreatMissingData.BREACHING
                ),
            )
            empty_digest.add_alarm_action(alarm_action)

        # Any message in the async DLQ means a digest/visual run failed (retries are off) and is
        # waiting for inspection/replay — alarm so it doesn't sit unnoticed.
        dlq_alarm = async_dlq.metric_approximate_number_of_messages_visible(period=Duration.minutes(5)).create_alarm(
            self,
            "AsyncDLQAlarm",
            threshold=1,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
            evaluation_periods=1,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )
        dlq_alarm.add_alarm_action(alarm_action)

    def _log_group(self, construct_id: str, function_name: str) -> logs.LogGroup:
        """A function's log group, DECLARED, instead of the deprecated `log_retention=` prop.

        That prop does not set a property — it renders a `Custom::LogRetention` Lambda per function,
        each with its own execution role holding `logs:PutRetentionPolicy` AND
        `logs:DeleteRetentionPolicy` on Resource `"*"`. Four extra Lambdas, four extra roles, and a
        wildcard permission that can silently shorten or drop the retention of ANY log group in a
        shared account, all to set one property CloudWatch exposes on the group itself. Declaring the
        group also brings it inside the template-wide wildcard-resource and retention assertions.

        CloudFormation will not adopt a log group Lambda already created implicitly for an existing
        function; such a group has to be deleted (or imported) before the deploy that declares it.
        """
        return logs.LogGroup(
            self,
            construct_id,
            log_group_name=f"/aws/lambda/{function_name}",
            retention=logs.RetentionDays.ONE_MONTH,
            removal_policy=RemovalPolicy.DESTROY,
        )
