from enum import Enum
from typing import Literal, get_args


class SourceType(str, Enum):
    # A vendor's own release notes (adapters/collectors/aws_whats_new.py): one origin per product.
    ANNOUNCEMENT = "announcement"
    HACKER_NEWS = "hacker_news"
    # Broker research notes (adapters/collectors/naver_research.py): their own pool seat and one origin per broker.
    RESEARCH = "research"
    # Not collected any more (2027-01-03); stored digests up to 2026-11-17 hold such items, and AgentCore Memory keeps
    # them 90 days. Remove it, with its descriptor, after 2027-02-15.
    REDDIT = "reddit"
    RSS = "rss"
    WEB = "web"
    X = "x"
    YOUTUBE = "youtube"


class LocalPaths(str, Enum):
    DIGEST_STATE_DIR = "digest_state"
    LOGS_DIR = "logs"
    LOGS_FILE = "logs.txt"


DOMAIN_TO_SOURCE: dict[str, SourceType] = {
    "x.com": SourceType.X,
    "twitter.com": SourceType.X,
}

# Platform hosts (after domain.aggregator.normalize_url): their pages are the platform's, not a publisher's
# that could be paid or bot-checked, so the per-page access check skips them (docs/design.md, 수집 원칙).
PLATFORM_HOSTS: frozenset[str] = frozenset({"x.com", "reddit.com", "youtube.com"})

# User-Agent for every server-side fetch of a third-party page or feed. ONE definition: several
# hosts answer a bare library UA with 403/429, and the feed fetch
# and the OG-image fetch used to carry their own literal — which drifted.
BROWSER_USER_AGENT: str = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# Port the local RSSHub container listens on (the collector's base URL).
# Single source of truth so config and infrastructure can't drift.
RSSHUB_PORT: int = 1200

# State-store key for the cross-day trends artifact, read by both the digest pipeline
# (TrendTracker) and the research agent (recall_trends). A shared-core artifact, so its key
# lives in the core rather than in either consuming workload.
TRENDS_KEY: str = "trends.json"

# State-store key for the last source-health state the digest Lambda alerted on (domain.alerting).
ALERT_STATE_KEY: str = "alert_state.json"

# State-store key for the AI/ML digest Lambda's run-health check: its alert state and the day it began watching each
# record (application/run_health.py). Apart from alert_state.json, whose source report would forget these names.
RUN_HEALTH_STATE_KEY: str = "run_health_state.json"

# SSM parameter name (under /{PROJECT_NAME}/{STAGE}/) -> the environment variable holding its
# value locally. The CDK stack creates each parameter holding SSM_PLACEHOLDER so no secret ever
# enters a CloudFormation template; scripts/put_secrets.py writes the real values as SecureStrings.
# One mapping, used by both, so a renamed parameter can't drift between them.
# The Threads secrets' SSM suffixes, shared by the readers, the token refresh and the stack's IAM grants.
THREADS_TOKEN_SECRET = "threads-access-token"
THREADS_USER_SECRET = "threads-user-id"
SSM_SECRET_ENV_VARS: dict[str, str] = {
    "tavily-api-key": "TAVILY_API_KEY",
    "openai-api-key": "OPENAI_API_KEY",
    "youtube-api-key": "YOUTUBE_API_KEY",
    # Optional: keyless OpenAlex calls share a small daily budget per IP and answer 429 past it.
    "openalex-api-key": "OPENALEX_API_KEY",
    THREADS_TOKEN_SECRET: "THREADS_ACCESS_TOKEN",
    THREADS_USER_SECRET: "THREADS_USER_ID",
}

# The SSM secrets a deep-research run reads (web and paper search, and its Threads account): the research
# Runtime's role may read these and no other secret.
RESEARCH_SECRETS: tuple[str, ...] = ("tavily-api-key", "openalex-api-key", THREADS_TOKEN_SECRET, THREADS_USER_SECRET)

# Value the stack writes instead of a real secret. resolve_secret() treats it as "unset" so a
# deploy whose put_secrets step was skipped degrades to the normal missing-credential path
# (logged, feature skipped) rather than sending the literal placeholder to an API as a token.
SSM_PLACEHOLDER: str = "PLACEHOLDER-run-scripts/put_secrets.py"

# The collector names the pipeline knows: the keys of entrypoints/bootstrap.py's collector registry, the
# per-source fields of CollectorsConfig, and the vocabulary `collectors.alert_on_empty` is validated
# against. ONE definition, because a typo'd alert_on_empty entry never matches a source name — the
# dark source it was meant to watch simply stays dark, with no signal anywhere.
COLLECTOR_NAMES: tuple[str, ...] = (
    "aws_whats_new",
    "hacker_news",
    "naver_research",
    "rss",
    "rsshub",
    "web_search",
    "youtube",
)

# CloudWatch namespace every EMF record and every metric-backed alarm uses. ONE definition: the
# emitting code and the CDK alarm must agree, and a drifting literal makes an alarm watch a
# namespace nothing writes to (which reads as "no data", i.e. permanently green).
METRIC_NAMESPACE: str = "OmniSummary"
# The digest Lambda's daily story-count metric; the stack's zero-stories alarm reads the same name.
DIGEST_ITEMS_METRIC = "DigestItemsPublished"

# Project name assumed when PROJECT_NAME is unset (local runs, un-wired stages). Alerts and metrics
# are both attributed per project/stage, so both need the same fallback.
DEFAULT_PROJECT_NAME: str = "omnisummary"

# Threads caps each post at 500 characters, and one item's post is assembled as
# title / source line / prose / URL joined by blank lines. Both live HERE because three layers
# depend on them and used to carry their own literal: the renderer that fits a post to the cap, the
# publisher that truncates to it, and the prose budget the digest editor is told about.
THREADS_MAX_POST_CHARS: int = 500
THREADS_POST_SEPARATOR: str = "\n\n"


# Aspect ratios a visual brief may choose. ONE definition: VisualBrief.orientation is typed with it
# and pipeline.image_sizes is validated to map exactly these keys, so renaming an image_sizes key
# now fails config load instead of silently making every brief coerce to the default orientation.
VisualOrientation = Literal["tall", "portrait", "square", "landscape"]
VISUAL_ORIENTATIONS: tuple[str, ...] = get_args(VisualOrientation)

# The digest runs once a day (the EventBridge cron). One skipped local park sync is one period behind.
DIGEST_PERIOD_HOURS = 24
