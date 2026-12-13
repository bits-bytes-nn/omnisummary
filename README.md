<div align="center">

# OmniSummary

**A daily AI/ML digest in Korean, posted to Threads with a comic of the headline, plus a deep-research CLI that writes cited reports.**

Runs on AWS · Amazon Bedrock (Claude, GPT) · Bedrock AgentCore Memory

[![CI](https://github.com/bits-bytes-nn/omnisummary/actions/workflows/ci.yml/badge.svg)](https://github.com/bits-bytes-nn/omnisummary/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![AWS CDK](https://img.shields.io/badge/IaC-AWS%20CDK-orange)
![Bedrock](https://img.shields.io/badge/LLM-Amazon%20Bedrock-green)

[한국어 README](./README.ko.md) · [Operations guide (Korean)](./docs/operations.md) · [Design doc](./docs/design.md)

![OmniSummary architecture](docs/diagrams/architecture.png)

</div>

## What it does

- **Daily digest (AWS, scheduled).** Collects AI news from RSS/Substack, Reddit, YouTube, X and web search, scores every item, and lets an editor model pick the five best stories. It writes a Korean digest, draws the headline as a Korean comic, and posts one Threads thread: the comic, the lead and the other titles in the root, then one reply per story.
- **Deep research (Amazon Bedrock AgentCore Runtime).** Give it a topic and an agent reads the web, papers and community discussion, then writes a cited Korean report in the digest's voice. The agent runs on AgentCore Runtime with Claude Opus 5.5 on Amazon Bedrock; `research_cli.py` is a client that takes a token with Cognito client credentials, so the caller needs no AWS credentials or SSO. It prints one JSON object and posts to Threads only with `--publish threads`.

![How the digest works](docs/diagrams/concept-pipeline.png)

## Quick start

You need Python 3.12+ with [uv](https://docs.astral.sh/uv/) and AWS credentials that reach Bedrock in `aws.bedrock_region` (default `us-west-2`). Docker is only for X and for deploying.

```bash
git clone <repo-url> && cd omnisummary
uv sync --extra dev
cp config/config-template.yaml config/config.yaml
cp .env.template .env      # set TAVILY_API_KEY

uv run python main.py --dry-run --sources web_search   # prints a digest; saves and posts nothing
```

Web search is the only source that works out of the box. Turn on the rest one at a time:

| To get | Set |
|--------|-----|
| RSS, Reddit, YouTube | Feeds, subreddits and channels in `config.yaml` (`YOUTUBE_API_KEY` optional) |
| X posts, YouTube transcripts | The [local sync](#local-sync-for-x-and-youtube) (both block datacenter IPs) |
| The daily comic | `OPENAI_API_KEY` |
| Threads posting | `THREADS_ACCESS_TOKEN`, `THREADS_USER_ID`, `pipeline.enable_threads_post: true` |

## Usage

```bash
# Digest
uv run python main.py --dry-run --sources rss reddit   # print only
uv run python main.py                                  # save, draw and post (when enabled)

# Deep research on AgentCore Runtime: one JSON object on stdout, the report under reports/ (needs the five
# OMNISUMMARY_RESEARCH_* values in .env). --local runs it in this process on the local AWS profile (needs the
# research extra: `uv sync --extra research --inexact`, which `--extra dev` includes)
uv run python research_cli.py "<topic>"
uv run python research_cli.py "<topic>" --publish threads           # or threads-preview: no post
uv run python research_cli.py "<topic>" --edition invest            # markets, stocks, crypto

# What the digest already published (free, read-only)
uv run python recall_cli.py digest 2026-10-26
uv run python recall_cli.py trends
```

| `main.py` flag | Effect |
|----------------|--------|
| `--sources ...` | Collect only from `rss reddit youtube web_search rsshub naver_research aws_whats_new` (`rsshub` is X; `naver_research` is the investing edition's Korean broker research; `aws_whats_new` the weekly AWS edition's announcements) |
| `--dry-run` | Print the digest; save and post nothing |
| `--top-n 5` | Number of stories |
| `--date 2026-03-28` | Digest date (default: today in `aws.timezone`) |
| `--pin-url <url> [...]` | Force these URLs into the stories |
| `--force-republish` | Post again for a date that already went out |

`main.py` exits 1 when it collected nothing, produced no digest, or the post did not fully land.

> **A full local run writes to production.** The snapshot goes to the deployed AgentCore Memory. Set `aws.state_bucket_name` to the stack's bucket so local runs share its ledgers; without it they can't see what production posted, and a day may go out twice.

## Configuration

Everything that isn't a secret lives in `config/config.yaml`. Every section rejects unknown keys, so drop a key from your file when the code drops it. [design.md §3](docs/design.md#3-설정) describes every field.

### Editions

One codebase runs more than one edition. The investing edition (stocks, macro, crypto and Korean real estate) runs at 07:00 KST, the AI/ML one at 19:00 KST, and the weekly AWS AI/ML edition on Fridays at 13:00 KST. To run it, `cp config/invest-template.yaml config/invest.yaml` and set `OMNISUMMARY_EDITION=invest` (the CLIs take `--edition invest`). It posts to the same Threads account but keeps its own S3 prefix (`omnisummary/invest`) and its own Lambdas. The weekly AWS edition (`cp config/aws-template.yaml config/aws.yaml`, `OMNISUMMARY_EDITION=aws`) reads only AWS What's New, filters the AI/ML launches by AWS's own tags, adds each candidate's Seoul-Region status and Korean-language support from AWS's own catalog, Bedrock model list and documentation before the editor writes, and posts text only; it needs no local sync.

### Models

Every LLM stage runs on Bedrock through the Converse API. The config's `models:` section picks the model per stage: `models.default` for every stage not listed, `models.stages.<stage>` to override one (stage names in `shared/models.py`), `models.registry` to add a model the built-ins lack with its verified flags and price, and `models.image` for the comic. An unregistered id fails at config load. [design.md §6](docs/design.md#모델-팩토리) has the reasons and measurements.

| Stage | Default |
|-------|---------|
| Ranking (`ranking`) | Sonnet 5.5 (the AI edition's config sets Opus 5.5) |
| Every other pipeline stage, research fact check | Sonnet 5.5 (`models.default`) |
| Deep research (`research`), eval judge (`eval-judge`) | Opus 5.5 |
| CountTokens (`token-count`) | Sonnet 4.6 |
| Comic image (`models.image`) | `gpt-image-2.5-sunburst` |

### Secrets

Locally in `.env`; on AWS in SSM Parameter Store. Only Tavily is required; a missing key skips its feature with a log line.

| Variable | Turns on |
|----------|----------|
| `TAVILY_API_KEY` | Web search and the research CLI's searches |
| `YOUTUBE_API_KEY` | The YouTube Data API (channel RSS otherwise) |
| `OPENAI_API_KEY` | The daily comic |
| `THREADS_ACCESS_TOKEN`, `THREADS_USER_ID` | Threads posting (refreshed weekly on AWS) |
| `ALERT_EMAIL` | Email alerts; required to deploy |
| `S3_SYNC_ACCESS_KEY_ID`, `S3_SYNC_SECRET_ACCESS_KEY` | Optional keys for an unattended local sync |
| `OPENALEX_API_KEY` | OpenAlex paper search with the project's own quota (keyless calls share a small daily budget per IP and answer 429) |
| `OMNISUMMARY_RESEARCH_RUNTIME_ARN`, `_TOKEN_URL`, `_CLIENT_ID`, `_SCOPE`, `_CLIENT_SECRET` | `research_cli.py` and `recall_cli.py` through the research Runtime, written after a deploy (docs/operations.md) |

### X through RSSHub

X is read through a local [RSSHub](https://docs.rsshub.app/) container with the `auth_token` and `ct0` cookies of a logged-in x.com session. Without them the feeds come back empty.

```bash
docker run -d --name rsshub --restart unless-stopped -p 1200:1200 \
  -e NODE_ENV=production -e CACHE_TYPE=memory \
  -e TWITTER_AUTH_TOKEN='<auth_token>' -e TWITTER_CT0='<ct0>' \
  diygod/rsshub:latest
```

## How the digest is made

1. **Collect.** Collectors run in parallel and report their health (`OK`, `EMPTY`, `FAILED`, `STALE`, `DEGRADED`). X and YouTube transcripts are collected locally and parked in S3 for the Lambda.
2. **Deduplicate** by normalized URL and title, keeping the better copy.
3. **Rank.** The ranking model scores each item and drops promos and thin posts. The candidate pool holds `top_n + digest_candidate_buffer` items, at most `max_per_origin` per channel, author or site.
4. **Write.** The editor picks the `top_n` strongest stories and writes a lead plus a title, body and takeaway for each. A separate step then searches the theory, research, past cases and data each story touches and rewrites its closing remark from them (`pipeline.evidence_remarks`). A grounding pass checks every claim against the sources and that evidence.
5. **Track trends.** After the write (and not on a dry run), the model sorts the day's stories into trends; dates and lifecycle are plain Python in `trends.json`.
6. **Render.** Code, not the prompt, lays out the posts within Threads' 500-character limit.
7. **Draw and post.** A separate Lambda draws the headline as a Korean comic and posts the thread. A failed render still ships the text.

[design.md](docs/design.md) explains each step and why it is shaped that way.

## Deep research

The deep-research agent runs on Amazon Bedrock AgentCore Runtime (the `omnisummary-dev-research` stack, an ARM64 container built from the Dockerfile's `research` target). `research_cli.py` takes a token with the Cognito app client's client credentials, calls the Runtime over HTTPS through its JWT authorizer and prints the same JSON; `--local` runs the same run in this process on the local AWS profile (development and evals). The agent is a Strands agent with eight tools: `web_search`, `community_search` (Reddit, X, HN, Substack), `search_papers` (OpenAlex), `read_url`, `recall_trends`, `recall_digest`, `attach_image` and `deliver_report`. The investing edition adds three: `market_quote`, `analyst_ratings` and `search_reports`.

Before a thread goes public, `deliver_report` checks that every cited URL came from a tool call, that a separate model finds each claim supported by its source, that the thread fits Threads' limits, and that its image comes from a cited page. A failed check sends the thread back to be rewritten.

The OpenClaw skill (`~/Projects/agent-config/skills/omnisummary-research/SKILL.md`) relays the JSON, whose main fields are `status`, `title`, `markdown`, `markdown_path`, `sources`, `threads`, `usage` and `error`. Both CLIs exit `0` on success, `1` on failure and `2` on rejected input; logs go to stderr.

## Operations

[docs/operations.md](docs/operations.md) (Korean) is the operator's guide: the daily schedule, what each alert means, how to re-post a failed day from its stored snapshot, and what never to do.

## Deploying to AWS

### First deploy

You need `config/config.yaml`, `ALERT_EMAIL` in `.env`, and `<region>` set to your `aws.region`. Use the repo's pinned CDK CLI (`npx cdk`), not a global `cdk`. The foundation stack goes first because it owns the ECR repository.

```bash
npm install
# Steps 1-3 (CDK, aws, docker login) use the shell's profile; step 4's scripts read aws.profile.
# Point both at the same account: <profile> is your aws.profile.
export AWS_PROFILE=<profile>

# 1. Bootstrap and the foundation stack (no image exists yet)
export FOUNDATION_ONLY=1
npx cdk bootstrap -a "uv run python scripts/deploy.py"
npx cdk deploy '*-foundation' -a "uv run python scripts/deploy.py"
unset FOUNDATION_ONLY   # never set it once the application stack exists

# 2. Build and push the image
ECR_URI="$(aws sts get-caller-identity --query Account --output text).dkr.ecr.<region>.amazonaws.com/omnisummary-<stage>-agent"
aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin "${ECR_URI%%/*}"
docker build --platform linux/amd64 --provenance=false --target lambda -t "${ECR_URI}:latest" . && docker push "${ECR_URI}:latest"
docker buildx build --platform linux/arm64 --provenance=false --target research -t "${ECR_URI}:research-latest" --push .

# 3. Deploy, pinned to the image's sha256 digest
export DIGEST_IMAGE_REF=$(aws ecr describe-images --region <region> --repository-name omnisummary-<stage>-agent \
  --image-ids imageTag=latest --query 'imageDetails[0].imageDigest' --output text)
export RESEARCH_IMAGE_REF=$(aws ecr describe-images --region <region> --repository-name omnisummary-<stage>-agent \
  --image-ids imageTag=research-latest --query 'imageDetails[0].imageDigest' --output text)
npx cdk deploy --all -a "uv run python scripts/deploy.py"

# 4. Secrets and cost attribution
uv run python scripts/put_secrets.py              # --verify for a read-only check
uv run python scripts/put_inference_profiles.py   # again after changing a stage's model
```

### Later deploys

```bash
scripts/release.sh
```

It builds, pushes and deploys the pushed, CI-green HEAD of `main`, and refuses a dirty tree, an unpushed HEAD or a red CI run. It takes the account from `aws.profile` in the config, not from the shell's `AWS_PROFILE`.

### What gets created

| Resource | Purpose |
|----------|---------|
| Lambda: digest (one per edition: AI/ML, investing, weekly AWS) | Collects, ranks and writes (daily, or weekly for AWS; `aws.digest_cron_hour` in UTC) |
| Lambda: visual (one per edition) | Draws the comic (not for the text-only AWS edition) and posts to Threads; the only publish path |
| Lambda: token refresh | Renews the Threads token weekly |
| AgentCore Memory | One digest snapshot per date |
| S3, SSM, SQS, SNS, CloudWatch, ECR | State, secrets, dead-letter queue, alerts and alarms, the image |

Every Lambda runs with `retry_attempts=0`, because Threads has no idempotency key and a retry could post twice. Spend is attributed by tagged inference profiles and a `usd=` log line per call; `uv run python scripts/cost_report.py --days 7 [--by stage]` totals it.

> **Never add or change template properties on the SSM secret parameters.** CloudFormation would write the placeholder back over the live secret.

### Local sync for X and YouTube

X and YouTube transcripts block datacenter IPs, so sync them from your machine shortly before the digest runs. Set `collectors.rsshub.enabled: true` and its `accounts` for X, and `aws.s3_sync_user` when cron uses the `S3_SYNC_*` keys.

```bash
# crontab, in the machine's local time: 30 minutes before the 19:00 KST digest
30 18 * * * AWS_PROFILE=<profile> /path/to/omnisummary/scripts/sync_all_to_s3.sh >> /path/to/omnisummary/logs/sync.log 2>&1
# The investing edition (07:00 KST run)
30 6 * * * OMNISUMMARY_EDITION=invest AWS_PROFILE=<profile> /path/to/omnisummary/scripts/sync_all_to_s3.sh >> /path/to/omnisummary/logs/sync.log 2>&1
```

A park file older than `park_max_age_hours` (12h) reports `STALE`, so a stopped cron can't look healthy.

## Development

```bash
uv run python -m pytest tests/      # hermetic: no network, AWS or real secrets
uv run pre-commit run --all-files   # ruff, black, file checks, uv lock --check
uv run mypy .
uv run lint-imports                 # ports-and-adapters dependency direction
npx cdk synth -a "uv run python scripts/ci_synth.py"
```

Regenerate the lockfile with `uvx --from uv==0.6.14 uv lock`, the uv version CI and the Dockerfile pin.

The code follows ports and adapters. Dependencies point inward only, and CI checks it:

```
entrypoints/    Lambda handlers; bootstrap.py builds the adapters
adapters/       Bedrock, Threads, OpenAI images, S3 and AgentCore stores, collectors, research agent
application/    Use cases, ports (ports.py), prompts
domain/         Models, URL dedup, Threads post rendering, the digest snapshot
shared/         Config, constants, logger, pure helpers
infrastructure/ CDK stacks
scripts/        Deploy, secrets, sync, samplers
```

## License

[MIT License](LICENSE)
