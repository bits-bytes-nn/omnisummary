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

from infrastructure.application_stack import OmniSummaryApplicationStack
from infrastructure.foundation_stack import OmniSummaryFoundationStack
from shared import Config
from shared.constants import DIGEST_ITEMS_METRIC, METRIC_NAMESPACE, SSM_PLACEHOLDER, SSM_SECRET_ENV_VARS
from shared.naming import STATE_DIR, THREADS_REFRESH_HEARTBEAT, metric_dimensions

# The TRACKED config, matching what scripts/ci_synth.py synths: config/config.yaml is gitignored,
# so asserting against Config.load() checked a different stack locally than in CI (where it fell
# back to bare code defaults).
CONFIG_TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "config-template.yaml"

# CloudWatch rejects PutMetricAlarm when Period * EvaluationPeriods exceeds 7 days (periods of an hour or more);
# a weekly edition's empty-digest alarm sits right on that edge (one 7-day period).
_CLOUDWATCH_MAX_ALARM_WINDOW_SEC = 604800
# The share of a function's configured Timeout its Duration alarm fires at (application_stack's 0.9):
# Errors also counts a timeout; this one catches a run that finished within 10% of its timeout.
_TIMEOUT_ALARM_THRESHOLD_RATIO = 0.9


@pytest.fixture(scope="module")
def templates():
    config = Config.from_yaml(str(CONFIG_TEMPLATE))
    config.aws.state_bucket_name = ""  # force CDK-created bucket to assert hardening
    env = Environment(account="123456789012", region=config.aws.region)
    app = App()
    foundation = OmniSummaryFoundationStack(app, "fnd", config=config, alert_email="alerts@example.com", env=env)
    application = OmniSummaryApplicationStack(
        app,
        "app",
        config=config,
        foundation=foundation,
        env=env,
    )
    return Template.from_stack(foundation), Template.from_stack(application)


class TestNoSecretsInTheTemplate:
    """A CloudFormation template is not a secret store: it is written to cdk.out, uploaded to the
    CDK staging bucket, and returned verbatim by cloudformation:GetTemplate. The stack used to pass
    the real Tavily/OpenAI/YouTube keys, the Threads access token and the X session cookies straight
    into it. Only placeholders and ARNs may appear."""

    def test_every_ssm_parameter_holds_only_the_placeholder(self, templates):
        # The secrets live in the application stack; the foundation's parameters are its published infra
        # references (role ARNs, the memory id), checked in TestFoundationRefsWithoutExports.
        _, application = templates
        for logical_id, resource in application.find_resources("AWS::SSM::Parameter").items():
            assert resource["Properties"]["Value"] == SSM_PLACEHOLDER, logical_id

    def test_all_expected_secret_parameters_exist(self, templates):
        _, application = templates
        names = {
            resource["Properties"]["Name"].rsplit("/", 1)[-1]
            for resource in application.find_resources("AWS::SSM::Parameter").values()
        }
        # Equality, not a subset: a stack-created secret parameter that scripts/put_secrets.py does
        # not know about would stay a plaintext String placeholder forever, and nothing else would
        # ever notice — the "these are SecureStrings" claim has to cover every one of them.
        assert names == set(SSM_SECRET_ENV_VARS)

    def test_secret_parameter_properties_are_pinned(self, templates):
        # put_secrets.py owns these parameters' VALUES out-of-band (it deletes the placeholder String
        # and re-creates it as a SecureString). CloudFormation only leaves that alone while the
        # resource's template properties are unchanged — so ANY new/renamed property here would make
        # the next deploy write the placeholder back over the live secret. Pin the property set so
        # such an edit fails here instead of in production.
        _, application = templates
        for template in (application,):
            for logical_id, resource in template.find_resources("AWS::SSM::Parameter").items():
                assert set(resource["Properties"]) == {"Name", "Type", "Value", "Tags"}, logical_id
                assert resource["Properties"]["Type"] == "String", logical_id
                # Tags render from the stack-wide Tags.of(...).add onto every one of these, so a new or
                # changed stack tag is a property change on each secret. Pinned to the deployed values.
                assert resource["Properties"]["Tags"] == {"Project": "omnisummary", "Stage": "dev"}, logical_id

    def test_secret_parameter_names_and_logical_ids_are_pinned(self, templates):
        # A changed Name or logical ID is a REPLACEMENT: CloudFormation creates a new parameter holding
        # the placeholder and deletes the live SecureString. Pinned to the deployed stack (2026-10-31).
        _, application = templates
        deployed = {
            "Ssmtavilyapikey0660F80C": "/omnisummary/dev/tavily-api-key",
            "SsmopenaiapikeyDE714F3D": "/omnisummary/dev/openai-api-key",
            "Ssmyoutubeapikey075309A5": "/omnisummary/dev/youtube-api-key",
            "Ssmthreadsaccesstoken0591E7DF": "/omnisummary/dev/threads-access-token",
            "Ssmthreadsuserid67A268F6": "/omnisummary/dev/threads-user-id",
            # Added 2026-12-13; the five above are unchanged.
            "Ssmopenalexapikey4BDA7513": "/omnisummary/dev/openalex-api-key",
        }
        params = application.find_resources("AWS::SSM::Parameter")
        assert {logical_id: r["Properties"]["Name"] for logical_id, r in params.items()} == deployed


class TestFoundationStack:
    def test_sns_topic_created(self, templates):
        foundation, _ = templates
        foundation.resource_count_is("AWS::SNS::Topic", 1)

    def test_email_subscription(self, templates):
        foundation, _ = templates
        foundation.has_resource_properties(
            "AWS::SNS::Subscription",
            {"Protocol": "email", "Endpoint": "alerts@example.com"},
        )

    def test_an_unnamed_state_bucket_carries_the_account_and_region(self, templates):
        # Bucket names are global: the bare <project>-<stage>-state of the template is someone else's bucket.
        foundation, application = templates
        region = Config.from_yaml(str(CONFIG_TEMPLATE)).aws.region
        name = f"omnisummary-dev-state-123456789012-{region}"
        foundation.has_resource_properties("AWS::S3::Bucket", {"BucketName": name})
        assert name in json.dumps(application.to_json())

    def test_a_named_state_bucket_is_created_and_kept_not_imported(self):
        # A pre-existing shared bucket carried none of the protections below and could be written by any
        # other role in the account; the stack owns the bucket it names.
        config = Config.from_yaml(str(CONFIG_TEMPLATE))
        config.aws.state_bucket_name = "omnisummary-test-state"
        foundation = Template.from_stack(
            OmniSummaryFoundationStack(
                App(), "fnd-named", config=config, env=Environment(account="123456789012", region=config.aws.region)
            )
        )
        foundation.has_resource(
            "AWS::S3::Bucket",
            {
                "Properties": Match.object_like(
                    {
                        "BucketName": "omnisummary-test-state",
                        "VersioningConfiguration": {"Status": "Enabled"},
                        "LifecycleConfiguration": Match.any_value(),
                    }
                ),
                "DeletionPolicy": "Retain",
                "UpdateReplacePolicy": "Retain",
            },
        )

    def test_the_item_texts_kept_for_ranking_replays_expire_after_a_month(self, templates):
        foundation, _ = templates
        [bucket] = foundation.find_resources("AWS::S3::Bucket").values()
        rules = bucket["Properties"]["LifecycleConfiguration"]["Rules"]
        texts = [r for r in rules if r.get("Prefix", "").endswith("digest_state/scored_texts/")]
        assert texts and all(r["ExpirationInDays"] == 30 for r in texts)

    def test_s3_bucket_encrypted_and_versioned(self, templates):
        foundation, _ = templates
        foundation.has_resource_properties(
            "AWS::S3::Bucket",
            {
                "VersioningConfiguration": {"Status": "Enabled"},
                "BucketEncryption": Match.any_value(),
                "PublicAccessBlockConfiguration": Match.any_value(),
            },
        )

    def test_no_broad_managed_policies(self, templates):
        foundation, _ = templates
        rendered = str(foundation.find_resources("AWS::IAM::Role"))
        assert "AmazonSSMReadOnlyAccess" not in rendered
        assert "AmazonBedrockFullAccess" not in rendered
        assert "CloudWatchLogsFullAccess" not in rendered

    def test_each_role_holds_only_what_its_lambda_calls(self, templates):
        # The token-refresh Lambda writes the token and nothing else; the pipeline roles never write it.
        foundation, _ = templates
        policies = foundation.find_resources("AWS::IAM::Policy")

        def actions_of(role_fragment: str) -> set[str]:
            found: set[str] = set()
            for policy in policies.values():
                roles = str(policy["Properties"].get("Roles"))
                if role_fragment in roles:
                    for statement in policy["Properties"]["PolicyDocument"]["Statement"]:
                        acts = statement["Action"]
                        found |= {acts} if isinstance(acts, str) else set(acts)
            return found

        refresh, pipeline = actions_of("TokenRefreshRole"), actions_of("LambdaRole")
        assert refresh and pipeline
        forbidden = {
            "lambda:InvokeFunction",
            "bedrock-agentcore:CreateEvent",
            "bedrock-agentcore:ListEvents",
            "sns:Publish",
            "sqs:SendMessage",
            "s3:PutObject",
            "bedrock:InvokeModel",
        }
        assert "ssm:PutParameter" in refresh
        assert not refresh & forbidden - {"s3:PutObject"}
        assert "ssm:PutParameter" not in pipeline and "lambda:InvokeFunction" in pipeline

    def test_the_refresh_role_writes_only_its_heartbeat(self, templates):
        foundation, application = templates
        writes = [
            statement["Resource"]
            for policy in foundation.find_resources("AWS::IAM::Policy").values()
            if "TokenRefreshRole" in str(policy["Properties"].get("Roles"))
            for statement in policy["Properties"]["PolicyDocument"]["Statement"]
            if "s3:" in json.dumps(statement["Action"])
        ]
        assert len(writes) == 1
        assert json.dumps(writes[0]).endswith(f'/{STATE_DIR}{THREADS_REFRESH_HEARTBEAT}"]]}}')
        [refresh] = [
            fn
            for fn in application.find_resources("AWS::Lambda::Function").values()
            if "threads-refresh" in json.dumps(fn["Properties"].get("FunctionName"))
        ]
        env = refresh["Properties"]["Environment"]["Variables"]
        assert {"STATE_BUCKET", "S3_PREFIX"} <= set(env) and env["S3_PREFIX"].endswith("digest_state")

    def test_no_role_is_left_for_the_removed_comment_replies(self, templates):
        foundation, _ = templates
        assert not [k for k in foundation.find_resources("AWS::IAM::Role") if k.startswith("CommentReply")]

    def test_scoped_logs_policy(self, templates):
        foundation, _ = templates
        rendered = str(foundation.find_resources("AWS::IAM::Policy"))
        assert "logs:CreateLogStream" in rendered
        assert "logs:PutLogEvents" in rendered

    def test_scoped_ssm_policy(self, templates):
        foundation, _ = templates
        rendered = str(foundation.find_resources("AWS::IAM::Policy"))
        assert "ssm:GetParameter" in rendered
        assert "bedrock:InvokeModel" in rendered
        assert "bedrock:ListInferenceProfiles" in rendered
        # Only an edition with pipeline.availability lists its region's Bedrock models; the daily ones do not.
        assert "bedrock:ListFoundationModels" not in rendered

    def test_sensitive_actions_not_wildcard_resource(self, templates):
        # BOTH templates: inspecting only the foundation's roles missed the four Custom::LogRetention
        # providers the deprecated `log_retention=` prop rendered into the APPLICATION stack, each
        # with logs:PutRetentionPolicy + logs:DeleteRetentionPolicy on Resource "*" — an
        # audit-trail-tampering primitive in a shared account.
        sensitive = (
            "ssm:GetParameter",
            "logs:PutLogEvents",
            "logs:PutRetentionPolicy",
            "logs:DeleteRetentionPolicy",
            "bedrock-agentcore:CreateEvent",
        )
        for template in templates:
            for policy in template.find_resources("AWS::IAM::Policy").values():
                for stmt in policy["Properties"]["PolicyDocument"]["Statement"]:
                    actions = stmt.get("Action", [])
                    actions = [actions] if isinstance(actions, str) else actions
                    if any(any(s in a for s in sensitive) for a in actions):
                        assert stmt.get("Resource") != "*", f"sensitive action scoped to *: {actions}"

    def test_no_log_retention_custom_resource(self, templates):
        # `log_retention=` is deprecated and does not set a property: it renders one Lambda + role per
        # function purely to call PutRetentionPolicy. Declaring the LogGroup deletes all of it.
        for template in templates:
            template.resource_count_is("Custom::LogRetention", 0)

    def test_every_log_group_has_a_retention(self, templates):
        # Assert over BOTH templates so the next log producer cannot reintroduce an unbounded group.
        for template in templates:
            for logical_id, group in template.find_resources("AWS::Logs::LogGroup").items():
                assert group["Properties"].get("RetentionInDays"), f"{logical_id} retains logs forever"

    def test_ssm_resource_scoped_to_project_path(self, templates):
        foundation, _ = templates
        rendered = str(foundation.find_resources("AWS::IAM::Policy"))
        # the scoped SSM ARN must reference the /{project}/{stage}/ parameter path
        assert "parameter/omnisummary/dev/" in rendered

    def test_agentcore_memory_resource(self, templates):
        foundation, _ = templates
        foundation.resource_count_is("AWS::BedrockAgentCore::Memory", 1)

    def test_agentcore_memory_survives_a_stack_delete_or_replacement(self, templates):
        # stage dev is the live deployment: the memory holds 90 days of digest snapshots.
        foundation, _ = templates
        for logical_id, memory in foundation.find_resources("AWS::BedrockAgentCore::Memory").items():
            assert memory.get("DeletionPolicy") == "Retain", logical_id
            assert memory.get("UpdateReplacePolicy") == "Retain", logical_id

    def test_memory_data_plane_permissions(self, templates):
        foundation, _ = templates
        rendered = str(foundation.find_resources("AWS::IAM::Policy"))
        assert "bedrock-agentcore:CreateEvent" in rendered
        # Recall is gone (trends live in trends.json); RetrieveMemoryRecords removed.
        assert "bedrock-agentcore:RetrieveMemoryRecords" not in rendered

    def test_memory_data_plane_scoped_to_this_stacks_memory(self, templates):
        # memory/* handed both roles the event history of every AgentCore memory in the account,
        # although this stack's own memory ARN is in scope where the statement is built.
        foundation, _ = templates
        memory_logical_id = next(iter(foundation.find_resources("AWS::BedrockAgentCore::Memory")))
        for props in foundation.find_resources("AWS::IAM::Policy").values():
            for statement in props["Properties"]["PolicyDocument"]["Statement"]:
                action = statement.get("Action")
                actions = [action] if isinstance(action, str) else action
                if "bedrock-agentcore:CreateEvent" not in actions:
                    continue
                rendered_resource = json.dumps(statement["Resource"])
                assert ":memory/*" not in rendered_resource
                assert memory_logical_id in rendered_resource


class TestNoPrivilegedNoOpBuildProject:
    def test_no_codebuild_project_is_created(self, templates):
        # The stack used to create a privileged CodeBuild project (docker-in-docker) with ecr
        # grant_push and NO source, so its `docker build .` ran in an empty directory. Nothing in the
        # repo referenced it and the README's resource table omitted it, yet docs/design.md advertised
        # it as a capability — a privileged no-op is strictly worse than no build project.
        foundation, application = templates
        for template in (foundation, application):
            template.resource_count_is("AWS::CodeBuild::Project", 0)


class TestApplicationStack:
    def test_cloudwatch_alarms(self, templates):
        _, app = templates
        # 3 lambdas (digest, visual, threads-refresh) × (errors + timeout) + empty-digest + async-DLQ = 8
        app.resource_count_is("AWS::CloudWatch::Alarm", 8)
        # the symptomless-failure alarms specifically exist (count alone wouldn't catch a swap)
        app.has_resource_properties("AWS::CloudWatch::Alarm", {"MetricName": "DigestItemsPublished"})
        app.has_resource_properties("AWS::CloudWatch::Alarm", {"MetricName": "ApproximateNumberOfMessagesVisible"})

    def test_every_alarm_notifies_the_alerts_topic(self, templates):
        # The only alarm assertions were a resource COUNT and three MetricName checks — nothing said
        # an alarm actually notifies anyone. An alarm with no AlarmActions is a dashboard widget:
        # it goes red and no one is told, which is indistinguishable from having no alarm at all.
        _, app = templates
        alarms = app.find_resources("AWS::CloudWatch::Alarm")
        assert alarms
        for logical_id, alarm in alarms.items():
            actions = alarm["Properties"].get("AlarmActions") or []
            assert actions, f"{logical_id} has no AlarmActions"
            # The topic by its name (the foundation's alerts topic), never an export.
            assert all(":omnisummary-dev-alerts" in json.dumps(action) for action in actions), logical_id

    def test_no_alarm_exceeds_cloudwatchs_evaluation_window(self, templates):
        # CloudWatch rejects PutMetricAlarm when Period * EvaluationPeriods exceeds its limit. Nothing checked it, so the
        # template synthesized clean and was rejected at deploy — the worst place to find out.
        _, app = templates
        for logical_id, alarm in app.find_resources("AWS::CloudWatch::Alarm").items():
            props = alarm["Properties"]
            window = int(props["Period"]) * int(props["EvaluationPeriods"])
            # 7 days only for periods of an hour or more; a shorter period is still held to one day.
            limit = _CLOUDWATCH_MAX_ALARM_WINDOW_SEC if int(props["Period"]) >= 3600 else 86400
            assert window <= limit, f"{logical_id} evaluates {window}s"

    def test_each_timeout_alarm_tracks_its_own_functions_timeout(self, templates):
        # A timeout alarm whose threshold drifts from the function's configured Timeout either fires
        # on healthy runs or never fires at all. Read BOTH numbers out of the template so a Duration
        # change on one Lambda cannot silently leave its alarm behind.
        _, app = templates
        functions = app.find_resources("AWS::Lambda::Function")
        timeout_alarms = {
            logical_id: alarm
            for logical_id, alarm in app.find_resources("AWS::CloudWatch::Alarm").items()
            if alarm["Properties"].get("MetricName") == "Duration"
        }
        assert timeout_alarms
        for logical_id, alarm in timeout_alarms.items():
            dimensions = {d["Name"]: d["Value"] for d in alarm["Properties"]["Dimensions"]}
            # The dimension is a Ref to the function resource, so the alarm and the Timeout it must
            # track are read out of the SAME template rather than from a literal repeated in the test.
            function_ref = dimensions["FunctionName"]["Ref"]
            timeout_sec = functions[function_ref]["Properties"]["Timeout"]
            assert alarm["Properties"]["Threshold"] == pytest.approx(
                timeout_sec * 1000 * _TIMEOUT_ALARM_THRESHOLD_RATIO
            ), logical_id

    def test_emf_alarms_read_this_deployments_datapoints_only(self, templates):
        # The EMF records are dimensioned by project/stage (adapters/metrics.py). An undimensioned
        # alarm aggregates every deployment into one series: a dev run of 5 items kept prod's
        # Maximum<1 empty-digest alarm green on a day prod shipped nothing.
        _, app = templates
        expected = [{"Name": name, "Value": value} for name, value in metric_dimensions("omnisummary", "dev").items()]
        assert expected, "the dimension map must not be empty"
        for metric_name in ("DigestItemsPublished",):
            app.has_resource_properties(
                "AWS::CloudWatch::Alarm",
                {"Namespace": METRIC_NAMESPACE, "MetricName": metric_name, "Dimensions": expected},
            )

    def test_the_visual_lambda_runs_one_at_a_time(self, templates):
        # The post ledger is a read-modify-write: a duplicate async delivery running alongside the first
        # could pass its check and post the day twice.
        _, app = templates
        fn = next(
            r["Properties"]
            for r in app.find_resources("AWS::Lambda::Function").values()
            if r["Properties"].get("FunctionName") == "omnisummary-dev-visual"
        )
        assert fn["ReservedConcurrentExecutions"] == 1

    def test_digest_lambda_has_alert_topic_env(self, templates):
        _, app = templates
        funcs = app.find_resources("AWS::Lambda::Function")
        has_env = any(
            "ALERT_SNS_TOPIC_ARN" in v["Properties"].get("Environment", {}).get("Variables", {}) for v in funcs.values()
        )
        assert has_env

    def test_every_lambda_disables_async_retries(self, templates):
        # The handlers re-raise so Errors alarms / the DLQ fire; retries must stay off on ALL of
        # them (a retried digest re-posts, a retried refresh re-calls the Threads endpoint).
        _, app = templates
        configs = app.find_resources("AWS::Lambda::EventInvokeConfig")
        assert len(configs) == 3  # digest, visual, threads-refresh
        assert all(v["Properties"]["MaximumRetryAttempts"] == 0 for v in configs.values())


class TestLeastPrivilegeGrants:
    """The pipeline role held s3:* on the WHOLE bucket (which can be a pre-existing shared one) and
    lambda:InvokeFunction on every {project}-{stage}-* function. Both are scoped down."""

    @pytest.fixture(scope="class")
    @classmethod
    def prefixed_foundation(cls):
        config = Config.from_yaml(str(CONFIG_TEMPLATE))
        config.aws.state_bucket_name = ""
        config.aws.s3_prefix = "omnisummary"
        app = App()
        stack = OmniSummaryFoundationStack(
            app,
            "fnd-prefixed",
            config=config,
            env=Environment(account="123456789012", region=config.aws.region),
        )
        return Template.from_stack(stack)

    @staticmethod
    def _statements(template):
        for policy in template.find_resources("AWS::IAM::Policy").values():
            yield from policy["Properties"]["PolicyDocument"]["Statement"]

    def test_object_access_is_scoped_to_the_project_prefix(self, prefixed_foundation):
        object_arns = [
            json.dumps(r)
            for stmt in self._statements(prefixed_foundation)
            for a in (stmt["Action"] if isinstance(stmt["Action"], list) else [stmt["Action"]])
            if a.startswith("s3:GetObject") or a.startswith("s3:PutObject")
            for r in (stmt["Resource"] if isinstance(stmt["Resource"], list) else [stmt["Resource"]])
        ]
        keyspaces = [arn for arn in object_arns if "/*" in arn]
        assert keyspaces, "expected S3 object grants"
        # Every object key space must carry the project prefix — state_store's digest_state, the
        # collectors' park files and the daily visual's Threads images all live under it. A bare
        # "<bucket>/*" would be the whole (possibly shared, pre-existing) bucket.
        assert all('"/omnisummary/*"' in arn for arn in keyspaces), keyspaces

    def test_only_get_put_and_list_and_nothing_deletes(self, prefixed_foundation):
        s3 = [
            s
            for s in self._statements(prefixed_foundation)
            if json.dumps(s["Action"]).startswith('"s3:')
            or any(a.startswith("s3:") for a in (s["Action"] if isinstance(s["Action"], list) else []))
        ]
        actions = {a for s in s3 for a in (s["Action"] if isinstance(s["Action"], list) else [s["Action"]])}
        assert actions == {"s3:GetObject", "s3:PutObject", "s3:ListBucket"}

    def test_invoke_function_is_scoped_to_the_visual_function(self, templates):
        foundation, _ = templates
        invoke_resources = [
            stmt["Resource"]
            for stmt in self._statements(foundation)
            if "lambda:InvokeFunction" in (stmt["Action"] if isinstance(stmt["Action"], list) else [stmt["Action"]])
        ]
        rendered = json.dumps(invoke_resources)
        assert "function:omnisummary-dev-visual" in rendered
        assert "function:omnisummary-dev-*" not in rendered

    def test_visual_lambda_can_publish_the_delivery_alert(self, templates):
        # The visual Lambda is the Threads publish path, so it is what notices a partial reply
        # chain; without the topic ARN in its env the notice is a silent no-op.
        _, app = templates
        funcs = app.find_resources("AWS::Lambda::Function")
        visual = next(v for v in funcs.values() if v["Properties"].get("FunctionName") == "omnisummary-dev-visual")
        assert "ALERT_SNS_TOPIC_ARN" in visual["Properties"]["Environment"]["Variables"]


class TestBedrockCostAttributionPermissions:
    """The model resolver prefers this project's APPLICATION inference profile so on-demand token
    spend carries the Project cost-allocation tag (there is no taggable resource behind InvokeModel
    otherwise). That ARN is a DIFFERENT resource type from the system-defined inference profiles, so
    omitting it makes every Bedrock call AccessDenied the moment a profile exists — the whole digest."""

    def test_invoke_covers_application_inference_profiles(self, templates):
        foundation, _ = templates
        for policy in foundation.find_resources("AWS::IAM::Policy").values():
            for statement in policy["Properties"]["PolicyDocument"]["Statement"]:
                actions = statement.get("Action", [])
                actions = [actions] if isinstance(actions, str) else actions
                if "bedrock:InvokeModel" not in actions:
                    continue
                rendered = json.dumps(statement.get("Resource", []))
                assert "application-inference-profile/*" in rendered
                assert "inference-profile/*" in rendered  # system-defined ones still work
                return
        raise AssertionError("no statement granting bedrock:InvokeModel was found")


# A pushed image digest, as `export DIGEST_IMAGE_REF=sha256:...` supplies it.
_PUSHED_DIGEST = "sha256:" + "ab" * 32


@pytest.fixture(scope="module")
def pinned_template():
    """The stack as a real deploy renders it: the image ref pinned to a pushed digest.

    The default fixture passes NO refs, so every assertion in this file runs against the `latest`
    rendering and the pinned branch never renders at all — while pinning is what makes a deploy
    take effect. CloudFormation only updates a Lambda whose template properties CHANGED, so a
    constant tag string means the function silently keeps running last week's image; that is a
    recorded deploy-only failure mode, invisible to a test that never asks for a pin."""
    config = Config.from_yaml(str(CONFIG_TEMPLATE))
    env = Environment(account="123456789012", region=config.aws.region)
    app = App()
    foundation = OmniSummaryFoundationStack(app, "fnd-pinned", config=config, alert_email="a@example.com", env=env)
    application = OmniSummaryApplicationStack(
        app,
        "app-pinned",
        config=config,
        foundation=foundation,
        digest_image_ref=_PUSHED_DIGEST,
        env=env,
    )
    return Template.from_stack(application)


class TestThePushedImageDigestReachesEveryFunction:
    """Four Lambdas share one image, and each takes the pin separately. A refactor that drops it on
    one of them ships with CI green unless the digest rendering is asserted per function."""

    @staticmethod
    def _image_uris(template):
        funcs = template.find_resources("AWS::Lambda::Function")
        return {
            logical_id: json.dumps(func["Properties"]["Code"]["ImageUri"])
            for logical_id, func in funcs.items()
            if "ImageUri" in func["Properties"]["Code"]
        }

    def test_every_lambda_image_uri_carries_the_digest(self, pinned_template):
        image_uris = self._image_uris(pinned_template)
        # digest + visual + threads-refresh: each takes the pin separately.
        assert len(image_uris) == 3, image_uris
        for logical_id, uri in image_uris.items():
            assert f"@{_PUSHED_DIGEST}" in uri, logical_id
            assert ":latest" not in uri, logical_id

    def test_the_unpinned_stack_falls_back_to_the_latest_tag(self, templates):
        _, app = templates
        image_uris = self._image_uris(app)
        assert len(image_uris) == 3, image_uris
        for logical_id, uri in image_uris.items():
            assert ":latest" in uri, logical_id


def test_every_lambda_command_names_a_callable_handler(templates):
    # The image command is a string the code never sees: a typo, or a handler moved without it,
    # only fails at the Lambda's first cold start.
    import importlib

    _, application = templates
    commands = [
        r["Properties"]["ImageConfig"]["Command"][0]
        for r in application.find_resources("AWS::Lambda::Function").values()
        if "ImageConfig" in r["Properties"]
    ]
    assert len(commands) == 3
    for command in commands:
        module, _, attr = command.rpartition(".")
        assert callable(getattr(importlib.import_module(module), attr)), command


class TestAnotherEdition:
    """A second edition gets its own digest and visual Lambdas, rule and empty-digest alarm, while the
    AI/ML edition's resources keep their logical ids and names (a rename would replace live functions)."""

    @pytest.fixture(scope="class")
    @classmethod
    def edition_templates(cls):
        config = Config.from_yaml(str(CONFIG_TEMPLATE))
        invest = Config.from_yaml(str(CONFIG_TEMPLATE.parent / "invest-template.yaml"))
        env = Environment(account="123456789012", region=config.aws.region)
        app = App()
        foundation = OmniSummaryFoundationStack(app, "fnd", config=config, editions=("invest",), env=env)
        application = OmniSummaryApplicationStack(
            app, "app", config=config, foundation=foundation, editions=(invest,), env=env
        )
        return Template.from_stack(foundation), Template.from_stack(application), invest

    def test_its_lambdas_rule_and_alarm(self, edition_templates):
        foundation, application, invest = edition_templates
        functions = application.find_resources("AWS::Lambda::Function")
        names = {f["Properties"]["FunctionName"] for f in functions.values()}
        prefix = f"{invest.aws.project_name}-{invest.aws.stage}"
        assert {f"{prefix}-digest", f"{prefix}-visual", f"{prefix}-invest-digest", f"{prefix}-invest-visual"} <= names
        assert {"DigestPipelineLambda", "DailyVisualLambda"} <= {k[:-8] for k in functions}  # logical ids kept
        invest_digest = next(
            f for f in functions.values() if f["Properties"]["FunctionName"] == f"{prefix}-invest-digest"
        )
        variables = invest_digest["Properties"]["Environment"]["Variables"]
        assert variables["OMNISUMMARY_EDITION"] == "invest"
        assert variables["S3_PREFIX"] == f"{invest.aws.s3_prefix}/digest_state"
        rules = application.find_resources("AWS::Events::Rule")
        schedules = {r["Properties"]["Name"]: r["Properties"]["ScheduleExpression"] for r in rules.values()}
        assert schedules[f"{prefix}-invest-daily-digest"].startswith(
            f"cron({invest.aws.digest_cron_minute} {invest.aws.digest_cron_hour} "
        )
        alarms = [a["Properties"] for a in application.find_resources("AWS::CloudWatch::Alarm").values()]
        empty = [a for a in alarms if a.get("MetricName") == DIGEST_ITEMS_METRIC]
        assert {"Edition", "invest"} <= {v for a in empty for d in a["Dimensions"] for v in d.values()}
        assert len(empty) == 2
        assert f"function:{prefix}-invest-visual" in str(foundation.find_resources("AWS::IAM::Policy"))


class TestAWeeklyEdition:
    """A weekly edition's digest runs on its day, and its empty-digest alarm waits out the quiet days."""

    @pytest.fixture(scope="class")
    @classmethod
    def weekly(cls):
        config = Config.from_yaml(str(CONFIG_TEMPLATE))
        weekly = Config.from_yaml(str(CONFIG_TEMPLATE.parent / "aws-template.yaml"))
        env = Environment(account="123456789012", region=config.aws.region)
        app = App()
        foundation = OmniSummaryFoundationStack(
            app,
            "fnd",
            config=config,
            editions=(weekly.edition,),
            availability_editions=(weekly.edition,),
            env=env,
        )
        application = OmniSummaryApplicationStack(
            app, "app", config=config, foundation=foundation, editions=(weekly,), env=env
        )
        return Template.from_stack(application), weekly, Template.from_stack(foundation)

    def test_its_digest_runs_on_its_day(self, weekly):
        application, edition, _ = weekly
        prefix = f"{edition.aws.project_name}-{edition.aws.stage}"
        rules = application.find_resources("AWS::Events::Rule")
        schedules = {r["Properties"]["Name"]: r["Properties"]["ScheduleExpression"] for r in rules.values()}
        assert schedules[f"{prefix}-{edition.edition}-digest-fri"] == "cron(0 4 ? * FRI *)"
        assert schedules[f"{prefix}-daily-digest"] == "cron(0 10 * * ? *)"

    def test_its_empty_digest_alarm_spans_the_week_and_the_daily_one_a_day(self, weekly):
        application, edition, _ = weekly
        alarms = [a["Properties"] for a in application.find_resources("AWS::CloudWatch::Alarm").values()]
        empty = {
            next((d["Value"] for d in a["Dimensions"] if d["Name"] == "Edition"), ""): a
            for a in alarms
            if a.get("MetricName") == DIGEST_ITEMS_METRIC
        }
        weekly_alarm = empty[edition.edition]
        daily = next(a for key, a in empty.items() if key != edition.edition)
        # One window per run interval, missing data breaching: an empty run and a run that never started both alarm.
        assert (weekly_alarm["Period"], weekly_alarm["EvaluationPeriods"]) == (604_800, 1)
        assert (daily["Period"], daily["EvaluationPeriods"]) == (86_400, 1)
        for alarm in (weekly_alarm, daily):
            assert alarm["TreatMissingData"] == "breaching" and "DatapointsToAlarm" not in alarm

    def test_only_its_role_may_list_the_regions_bedrock_models(self, weekly):
        _, edition, foundation = weekly
        granted = [
            policy["Properties"]["Roles"]
            for policy in foundation.find_resources("AWS::IAM::Policy").values()
            if "bedrock:ListFoundationModels" in str(policy["Properties"]["PolicyDocument"])
        ]
        assert len(granted) == 1 and edition.edition.capitalize() in str(granted[0])


class TestEditionsDoNotReachEachOther:
    """One edition's Lambdas cannot rewrite the other's ledgers and park files or fire its publish Lambda."""

    @pytest.fixture(scope="class")
    @classmethod
    def foundation(cls):
        config = Config.from_yaml(str(CONFIG_TEMPLATE)).model_copy(deep=True)
        config.aws.s3_prefix = "omnisummary"
        env = Environment(account="123456789012", region=config.aws.region)
        stack = OmniSummaryFoundationStack(
            App(), "fnd", config=config, editions=("invest",), edition_prefixes=("omnisummary/invest",), env=env
        )
        return Template.from_stack(stack)

    @staticmethod
    def _statements(template, role_fragment):
        out = []
        for policy in template.find_resources("AWS::IAM::Policy").values():
            roles = str(policy["Properties"].get("Roles"))
            if role_fragment in roles and ("Invest" in role_fragment) == ("InvestLambdaRole" in roles):
                out += policy["Properties"]["PolicyDocument"]["Statement"]
        return out

    def test_the_ai_role_is_denied_the_investing_prefix_and_invokes_only_its_visual(self, foundation):
        ai = self._statements(foundation, "LambdaRole")
        rendered = str(ai)
        assert any(s.get("Effect") == "Deny" and "omnisummary/invest/*" in str(s["Resource"]) for s in ai)
        assert "function:omnisummary-dev-visual" in rendered and "invest-visual" not in rendered

    def test_the_investing_role_reaches_only_its_prefix_and_its_visual(self, foundation):
        inv = self._statements(foundation, "InvestLambdaRole")
        rendered = str(inv)
        objects = [
            str(s["Resource"])
            for s in inv
            if "s3:PutObject" in str(s["Action"]) and s.get("Effect", "Allow") == "Allow"
        ]
        assert objects and all("omnisummary/invest/*" in r for r in objects)
        assert "invest-visual" in rendered and "bedrock-agentcore:CreateEvent" in rendered


def test_the_investing_lambdas_run_on_the_investing_role():
    config = Config.from_yaml(str(CONFIG_TEMPLATE))
    invest = Config.from_yaml(str(CONFIG_TEMPLATE.parent / "invest-template.yaml"))
    env = Environment(account="123456789012", region=config.aws.region)
    app = App()
    foundation = OmniSummaryFoundationStack(app, "fnd", config=config, editions=("invest",), env=env)
    application = Template.from_stack(
        OmniSummaryApplicationStack(app, "app", config=config, foundation=foundation, editions=(invest,), env=env)
    )
    roles = {
        f["Properties"]["FunctionName"]: str(f["Properties"]["Role"])
        for f in application.find_resources("AWS::Lambda::Function").values()
    }
    prefix = f"{invest.aws.project_name}-{invest.aws.stage}"
    # Each function's role is read from the foundation's published parameter for its own edition.
    for name in (f"{prefix}-invest-digest", f"{prefix}-invest-visual"):
        assert "infraroleinvest" in roles[name], roles[name]
    for name in (f"{prefix}-digest", f"{prefix}-visual"):
        assert "infraroleai" in roles[name], roles[name]


def test_a_monthly_budget_guards_the_projects_tagged_spend():
    config = Config.from_yaml(str(CONFIG_TEMPLATE))
    config.aws.monthly_budget_usd = 300
    foundation = Template.from_stack(
        OmniSummaryFoundationStack(
            App(),
            "fnd-budget",
            config=config,
            alert_email="alerts@example.com",
            env=Environment(account="123456789012", region=config.aws.region),
        )
    )
    foundation.has_resource_properties(
        "AWS::Budgets::Budget",
        {"Budget": Match.object_like({"CostFilters": {"TagKeyValue": [f"user:Project${config.aws.project_name}"]}})},
    )
    foundation.resource_count_is("AWS::CE::AnomalyMonitor", 1)
    foundation.resource_count_is("AWS::CE::AnomalySubscription", 1)
    # ResourceTags on these is replace-on-change: a new tag re-creates a fixed-name monitor, the name clashes and
    # the stack rolls back (2026-12-14), so the stack-wide ManagedBy tag skips them.
    for kind in ("AWS::CE::AnomalyMonitor", "AWS::CE::AnomalySubscription"):
        for resource in foundation.find_resources(kind).values():
            assert "ManagedBy" not in json.dumps(resource["Properties"]), kind


def test_no_budget_is_created_without_an_amount():
    config = Config.from_yaml(str(CONFIG_TEMPLATE))
    foundation = Template.from_stack(
        OmniSummaryFoundationStack(
            App(),
            "fnd-nobudget",
            config=config,
            alert_email="a@example.com",
            env=Environment(account="123456789012", region=config.aws.region),
        )
    )
    foundation.resource_count_is("AWS::Budgets::Budget", 0)


def test_the_sync_user_gets_put_object_on_the_state_prefix_only():
    # Managed by hand, the sync user's grant still pointed at the old bucket after the state moved.
    config = Config.from_yaml(str(CONFIG_TEMPLATE))
    config.aws.s3_sync_user = "sync-user"
    config.aws.s3_prefix = "omnisummary"
    foundation = Template.from_stack(
        OmniSummaryFoundationStack(
            App(), "fnd-sync", config=config, env=Environment(account="123456789012", region=config.aws.region)
        )
    )
    bucket_id = next(iter(foundation.find_resources("AWS::S3::Bucket")))
    foundation.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "Users": ["sync-user"],
            "PolicyDocument": {
                "Statement": [
                    {
                        "Action": "s3:PutObject",
                        "Effect": "Allow",
                        # Only the park files: a key that could write the post ledger could make a day post again.
                        "Resource": [
                            {"Fn::Join": ["", [{"Fn::GetAtt": [bucket_id, "Arn"]}, "/omnisummary/rsshub_items.json"]]},
                            {
                                "Fn::Join": [
                                    "",
                                    [{"Fn::GetAtt": [bucket_id, "Arn"]}, "/omnisummary/youtube_items.json"],
                                ]
                            },
                        ],
                    }
                ],
                "Version": "2012-10-17",
            },
        },
    )


class TestFoundationRefsWithoutExports:
    """The application and research stacks reach the foundation by name and by its published parameters, never
    through an export: an export in use pins its producer (removing the comment-reply role once needed a
    hand-ordered two-stack deploy)."""

    @pytest.fixture(scope="class")
    @classmethod
    def stacks(cls):
        from infrastructure.research_stack import OmniSummaryResearchStack

        config = Config.from_yaml(str(CONFIG_TEMPLATE))
        invest = Config.from_yaml(str(CONFIG_TEMPLATE.parent / "invest-template.yaml"))
        env = Environment(account="123456789012", region=config.aws.region)
        app = App()
        foundation = OmniSummaryFoundationStack(app, "fnd", config=config, editions=("invest",), env=env)
        application = OmniSummaryApplicationStack(
            app, "app", config=config, foundation=foundation, editions=(invest,), env=env
        )
        research = OmniSummaryResearchStack(
            app, "research", config=config, foundation=foundation, research_image_ref="sha256:" + "1" * 64, env=env
        )
        return foundation, application, research

    def test_foundation_exports_nothing(self, stacks):
        foundation, _, _ = stacks
        outputs = Template.from_stack(foundation).to_json().get("Outputs", {})
        assert not [name for name, output in outputs.items() if "Export" in output]

    def test_no_stack_imports_a_foundation_value(self, stacks):
        _, application, research = stacks
        for stack in (application, research):
            assert "Fn::ImportValue" not in json.dumps(Template.from_stack(stack).to_json()), stack.stack_name

    def test_consumers_still_deploy_after_the_foundation(self, stacks):
        foundation, application, research = stacks
        assert foundation in application.dependencies and foundation in research.dependencies

    def test_the_foundation_publishes_what_the_consumers_read(self, stacks):
        foundation, _, _ = stacks
        names = {
            r["Properties"]["Name"]
            for r in Template.from_stack(foundation).find_resources("AWS::SSM::Parameter").values()
        }
        assert names == {
            "/omnisummary/dev/infra/role/ai",
            "/omnisummary/dev/infra/role/invest",
            "/omnisummary/dev/infra/role/token-refresh",
            "/omnisummary/dev/infra/memory-id",
        }

    def test_the_consumer_grants_stay_in_the_foundation(self, stacks):
        # The Lambdas' image pull and DLQ send were added to foundation resources through cross-stack objects;
        # with immutable imported handles they would vanish unless the foundation grants them itself.
        foundation, _, _ = stacks
        template = Template.from_stack(foundation)
        repo = next(iter(template.find_resources("AWS::ECR::Repository").values()))
        statements = repo["Properties"]["RepositoryPolicyText"]["Statement"]
        [pull] = [s for s in statements if s["Principal"] == {"Service": "lambda.amazonaws.com"}]
        # Without the account condition any account's Lambda service could pull the image (confused deputy).
        source = pull["Condition"]["ArnLike"]["aws:SourceArn"]
        assert source == f"arn:aws:lambda:{foundation.region}:{foundation.account}:function:*"
        for policy in template.find_resources("AWS::IAM::Policy").values():
            roles = json.dumps(policy["Properties"]["Roles"])
            if "TokenRefresh" in roles:
                continue
            actions = [
                a for s in policy["Properties"]["PolicyDocument"]["Statement"] for a in json.dumps(s["Action"]).split()
            ]
            assert any("sqs:SendMessage" in a for a in actions), roles

    def test_every_stack_tags_its_resources_managed_by_cdk(self, stacks):
        """OPS-1 asks for Project, Stage and ManagedBy on every resource; the SSM parameters keep their pinned tags."""
        for stack in stacks:
            template = Template.from_stack(stack).to_json()
            tagged = [
                r
                for r in template["Resources"].values()
                if r["Type"] in ("AWS::Lambda::Function", "AWS::S3::Bucket", "AWS::SNS::Topic", "AWS::IAM::Role")
                and "Tags" in r.get("Properties", {})
            ]
            assert tagged, stack.stack_name
            for resource in tagged:
                assert {"Key": "ManagedBy", "Value": "CDK"} in resource["Properties"]["Tags"], resource["Type"]
