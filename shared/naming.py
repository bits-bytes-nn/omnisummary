"""Names the code and the CDK stacks must agree on, kept in one place so the two cannot drift."""


def digest_memory_name(project_name: str, stage: str) -> str:
    """The AgentCore Memory name the foundation stack creates; its id is this name plus a suffix."""
    return f"{project_name}_{stage}_digest_state".replace("-", "_")


def metric_dimensions(project: str, stage: str, edition: str = "") -> dict[str, str]:
    """The dimension map every EMF record carries, and the SAME map the CDK alarms are built with.

    Undimensioned records from different deployments collapse into one datapoint: a dev run of 5
    items made prod's Maximum<1 empty-digest alarm green on a day prod shipped nothing, and a dev
    agent failure paged on prod's error alarm. One function owns the dimension NAMES so the alarm
    can never read a different datapoint than the code publishes.

    An empty value is dropped rather than emitted: CloudWatch rejects a record with an empty
    dimension value outright, which would lose the metric instead of mis-filing it. So the AI/ML
    edition (edition "") keeps exactly the map its alarms were built with, and another edition adds one."""
    pairs = (("Project", project), ("Stage", stage), ("Edition", edition))
    return {name: value for name, value in pairs if value}


def ecr_repository_name(project_name: str, stage: str) -> str:
    """The image repository the foundation stack creates; the other stacks find it by this name."""
    return f"{project_name}-{stage}-agent"


def alerts_topic_name(project_name: str, stage: str) -> str:
    return f"{project_name}-{stage}-alerts"


def async_dlq_name(project_name: str, stage: str) -> str:
    return f"{project_name}-{stage}-async-dlq"


def infra_parameter_name(project_name: str, stage: str, key: str) -> str:
    """Where the foundation stack publishes a value the other stacks need but cannot derive from a name (a
    generated role ARN, the memory id). Read at deploy time instead of a CloudFormation export, which pins
    the producer: an export in use cannot change or go."""
    return f"/{project_name}/{stage}/infra/{key}"


def edition_role_key(edition: str) -> str:
    """The infra-parameter key of an edition's pipeline role ("" is the AI/ML edition)."""
    return f"role/{edition or 'ai'}"


TOKEN_REFRESH_ROLE_KEY = "role/token-refresh"
MEMORY_ID_KEY = "memory-id"


def state_bucket_name(configured: str, project_name: str, stage: str, account: str, region: str) -> str:
    """The state bucket the foundation stack creates and owns: the configured name, else
    <project>-<stage>-state-<account>-<region>. Bucket names are global, so the default carries the account and
    Region: a bare <project>-<stage>-state is already someone else's bucket for anyone who keeps the template's
    project name."""
    return configured or f"{project_name}-{stage}-state-{account}-{region}"


# Where the visual Lambda stages a comic for Threads to fetch, under each edition's state prefix. Threads copies
# the image when it publishes and the presigned URL lives 15 minutes, so the stack expires these objects.
THREADS_IMAGE_PREFIX = "threads/"


# The aggregated items of each run with their text (gzipped JSON), under each edition's digest_state: ranking is
# most of the spend and could not be replayed offline (scored_items keeps no text). Kept 30 days by the stack.
STATE_DIR = "digest_state/"
SCORED_TEXTS_PREFIX = "scored_texts/"
SCORED_TEXTS_DAYS = 30


# The park files the local sync writes and the X/YouTube collectors read, one per source, under each edition's
# s3_prefix; the sync user's write grant is scoped to exactly these.
RSSHUB_PARK_FILE = "rsshub_items.json"
YOUTUBE_PARK_FILE = "youtube_items.json"
PARK_FILES = (RSSHUB_PARK_FILE, YOUTUBE_PARK_FILE)

# The account's reader counts per post, one file per day the AI/ML digest Lambda read them (digest_state/).
THREADS_INSIGHTS_PREFIX = "threads_insights/"
# The ids of each day's posts (root, replies, standalone replies), one file per post date, every publish appended.
THREADS_POSTS_PREFIX = "threads_posts/"


# The token refresh Lambda's heartbeat under the AI/ML edition's digest_state, written after each successful refresh
# and read by the AI/ML digest Lambda's run-health check; the refresh role may write this one key and nothing else.
THREADS_REFRESH_HEARTBEAT = "threads_token_refreshed.json"
