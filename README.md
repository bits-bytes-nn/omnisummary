<div align="center">

# OmniSummary

**A daily AI/ML digest in Korean, posted to Threads with a comic of the headline, plus a deep-research CLI that writes cited reports.**

Runs on AWS · Amazon Bedrock (Claude, GPT) · Bedrock AgentCore Memory and Runtime

[![CI](https://github.com/bits-bytes-nn/omnisummary/actions/workflows/ci.yml/badge.svg)](https://github.com/bits-bytes-nn/omnisummary/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![AWS CDK](https://img.shields.io/badge/IaC-AWS%20CDK-orange)
![Bedrock](https://img.shields.io/badge/LLM-Amazon%20Bedrock-green)

[한국어 README](./README.ko.md) · [Operations guide (Korean)](./docs/operations.md) · [Design doc](./docs/design.md)

![OmniSummary architecture](docs/diagrams/architecture.png)

</div>

## What it does

OmniSummary collects AI/ML news from RSS and Substack, Reddit, YouTube, X and web search, scores every item with a model on Amazon Bedrock, and has an editor model pick the five strongest stories and write a Korean digest. On AWS it runs on a schedule, draws the headline as a Korean comic and posts one Threads thread: the comic, the lead and the other titles in the root, then one reply per story. The same codebase runs more editions from their own config files (an investing edition and a weekly AWS AI/ML edition ship as templates). Beside the digest, a deep-research agent on Bedrock AgentCore Runtime turns a topic into a cited Korean report, and two JSON command-line tools let any script or agent run research or read back what the digest published.

## Prerequisites

| Need | For |
|------|-----|
| Python 3.12 (`.python-version`; `requires-python >=3.12`) and [uv](https://docs.astral.sh/uv/) | Everything |
| An AWS account with Amazon Bedrock model access to Claude Sonnet 5.5, Claude Opus 5.5 and Claude Sonnet 4.6 in `aws.bedrock_region` (default `us-west-2`) | Every model call, including a dry run |
| A [Tavily](https://tavily.com/) API key | Web search and the research agent's searches (the only required key) |
| An OpenAI API key | The daily comic (`gpt-image-2.5-sunburst`); optional |
| A YouTube Data API key | YouTube metadata and transcripts; optional (channel RSS otherwise) |
| A Threads app with a long-lived access token and the user ID | Posting; optional until you turn posting on (see below) |
| Docker with buildx, Node.js 22 or 24 LTS (for the pinned `npx cdk`; CI uses 22, a newer version prints a jsii warning), the AWS CLI and the GitHub CLI (`gh`) | Deploying |
| Node.js (same versions) | The full test suite: without it the CDK stack tests skip locally; in CI (`CI` set) they fail instead |
| A local [RSSHub](https://docs.rsshub.app/) container and a logged-in x.com session | X posts; optional |

Threads credentials come from a Meta Threads app: create the app, grant it the Threads publishing permissions, and get a long-lived access token and the account's user ID ([Threads API documentation](https://developers.facebook.com/docs/threads)).

## Quick start

```bash
git clone https://github.com/bits-bytes-nn/omnisummary.git && cd omnisummary
uv sync --extra dev
cp config/config-template.yaml config/config.yaml
cp .env.template .env      # set TAVILY_API_KEY

uv run python main.py --dry-run --sources web_search   # prints a digest; saves and posts nothing
```

AWS credentials come from `aws.profile` in the config when it names a profile on your machine, otherwise from the environment. Web search is the only source that works out of the box. Turn on the rest one at a time:

| To get | Set |
|--------|-----|
| RSS, Reddit, YouTube | `collectors.rss.feeds`, `collectors.reddit.subreddits`, `collectors.youtube.channels` in `config.yaml` |
| X posts, YouTube transcripts | The [local sync](#local-sync-for-x-and-youtube) (both block datacenter IPs) |
| The daily comic | `OPENAI_API_KEY` |
| Threads posting | `THREADS_ACCESS_TOKEN`, `THREADS_USER_ID`, `pipeline.enable_threads_post: true` |

| `main.py` flag | Effect |
|----------------|--------|
| `--sources ...` | Collect only from `rss reddit youtube web_search rsshub naver_research aws_whats_new` (`rsshub` is X; `naver_research` is the investing edition's Korean broker research; `aws_whats_new` the weekly AWS edition's announcements) |
| `--dry-run` | Print the digest; save and post nothing |
| `--top-n 5` | Number of stories |
| `--date YYYY-MM-DD` | Digest date (default: today in `aws.timezone`) |
| `--pin-url <url> [...]` | Force these URLs into the stories |
| `--force-republish` | Post again for a date that already went out |

`main.py` exits 1 when it collected nothing, produced no digest, or the post did not fully land.

> **A full local run (no `--dry-run`) writes where production does once you have deployed.** It finds the stack's AgentCore Memory by name and saves its snapshot there, and it posts inline when posting is on. Set `aws.state_bucket_name` to the stack's bucket so local runs share its ledgers; without it they can't see what production posted, and a day may go out twice. Before the first deploy, with `aws.profile` set, a full run fails at the end when it saves the snapshot (no Memory exists yet), after the paid steps; use `--dry-run` until you have deployed.

## Configuration

Everything that isn't a secret lives in `config/<edition>.yaml`. Every section rejects unknown keys, so drop a key from your file when the code drops it. [design.md §3](docs/design.md#3-설정) (Korean) describes every field.

### Editions

Each edition is one config file copied from its template under `config/`, and `OMNISUMMARY_EDITION` selects it (unset means the AI/ML edition):

| Edition | File | Template | Schedule in the template |
|---------|------|----------|--------------------------|
| AI/ML | `config/config.yaml` | `config-template.yaml` | Daily 19:00 KST |
| Investing (stocks, macro, crypto, Korean real estate) | `config/invest.yaml` | `invest-template.yaml` | Daily 07:00 KST |
| Weekly AWS AI/ML launches, text only | `config/aws.yaml` | `aws-template.yaml` | Fridays 13:00 KST |

```bash
cp config/invest-template.yaml config/invest.yaml
OMNISUMMARY_EDITION=invest uv run python main.py --dry-run
```

When you deploy the investing edition too, add `"invest"` to `pipeline.sibling_editions` in `config.yaml` (the template ships `[]`; the investing template already lists `""`, the AI/ML edition), so each editor sees the other's recent stories and the account does not repeat one. `research_cli.py` and `recall_cli.py` take `--edition invest` as well (`main.py` reads `OMNISUMMARY_EDITION`). Every edition posts to the same Threads account but keeps its own S3 prefix (`aws.s3_prefix`, under the AI/ML edition's), its own Lambdas and alarms. Schedules are `aws.digest_cron_hour`, `digest_cron_minute` and `digest_cron_weekday` in UTC. The weekly AWS edition reads only AWS What's New, adds each launch's Seoul-Region status and Korean-language support from AWS's own lists before the editor writes, and needs no local sync. All config files of one deployment must share `aws.project_name`, `stage`, `region` and `state_bucket_name`; `scripts/deploy.py` refuses a mismatch.

### Models

Every LLM stage runs on Bedrock through the Converse API. The `models:` section picks the model per stage: `models.default` for every stage not listed, `models.stages.<stage>` to override one (stage names in `shared/models.py`), `models.registry` to add a model the built-ins lack with its flags and price, and `models.image` for the comic. An unregistered id fails at config load. Built in: Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Sonnet 4.6 (token counting) and GPT-6.1 Sol/Terra, GPT-6.2 Sol/Astra. `uv run python scripts/models.py` lists them and what each stage of an edition runs on; to try another model for one local run without editing the config, set `OMNISUMMARY_MODELS` (`"openai.gpt-6.2-sol"` sets the default; `"default=<id> ranking=<id> image=<id>"` sets several), e.g. `OMNISUMMARY_MODELS=openai.gpt-6.2-sol uv run python main.py --dry-run`. [design.md §6](docs/design.md#모델-팩토리) has the reasons and measurements.

| Stage | Default |
|-------|---------|
| Ranking (`ranking`) | Sonnet 5.5 (the AI/ML template sets Opus 5.5) |
| Every other pipeline stage, research fact check | Sonnet 5.5 (`models.default`) |
| Deep research (`research`), eval judge (`eval-judge`) | Opus 5.5 |
| CountTokens (`token-count`) | Sonnet 4.6 |
| Comic image (`models.image`) | `gpt-image-2.5-sunburst` (OpenAI API) |

### Persona

The narrator's voice, the countdown line, the topic tag and the comic's mascot are config, not code. The code defaults are neutral: no narrator voice, no countdown, no topic tag, no mascot and no extra research voice notes. The tracked templates carry the original account's persona as a worked example; replace it with your own or turn it off.

| Key | Code default | In the templates |
|-----|--------------|------------------|
| `pipeline.digest_voice_guidance` | Empty (no persona) | AI/ML and investing: the original account's narrator (a friendly technologist who expects AGI soon and asks who captures its upside), an example a fork should replace; AWS: its own plain-news voice. The research agent writes in this voice too |
| `pipeline.countdown_date`, `countdown_template`, `countdown_after` | Empty (off). A date needs `countdown_template` | AI/ML: "AGI 등장까지 {days}일 남았다." to 2027-12-31; investing: its own; AWS: off |
| `pipeline.threads_topic_tag` | Empty (no tag) | `AI`, `투자`, `AWS` |
| `pipeline.visual_character_enabled`, `visual_character_reference`, `visual_character_brief`, `visual_character_reference_note` | Off. Turning it on needs a reference sheet and a brief | The mascot: the sheet `assets/persona.jpg`, the description appended to the art director's brief, and the note prepended to the image prompt when the sheet rides along |
| `pipeline.visual_style_aesthetic` | A clean Korean webtoon style with rules for physically plausible staging | Not set (code default) |
| `agent.research_voice_notes` | Empty | One note on how much wit a long report carries (clear it too if you clear the voice: notes need a persona) |

The comic editor is offered the narrator as a cast member only when `visual_character_enabled` is on; otherwise its prompt never mentions one (an edition without a mascot got a stranger whenever a synopsis said "the narrator"). `entrypoints/image_check.py` checks the sheet file only when both `pipeline.enable_comic` and `visual_character_enabled` are on. The templates' rendered prompts are sha-pinned in `tests/test_edition_prompt_renders.py`, so a template edit there shows up as a test failure to update on purpose.

### Secrets

Locally in `.env` (copied from `.env.template`); on AWS in SSM Parameter Store as SecureStrings, written by `scripts/put_secrets.py` after a deploy. Off AWS a key missing from `.env` is read from SSM with `aws.profile`, or without a profile in `aws.region` (not the shell's `AWS_REGION`). Only Tavily is required; a missing optional key skips its feature with a log line.

| Variable | Turns on |
|----------|----------|
| `TAVILY_API_KEY` | Web search and the research agent's searches |
| `YOUTUBE_API_KEY` | The YouTube Data API (channel RSS otherwise) |
| `OPENAI_API_KEY` | The daily comic |
| `THREADS_ACCESS_TOKEN`, `THREADS_USER_ID` | Threads posting (refreshed weekly on AWS) |
| `OPENALEX_API_KEY` | OpenAlex paper search with its own quota (keyless calls share a small daily budget per IP and answer 429) |
| `ALERT_EMAIL` | Email alerts; required to deploy |
| `S3_SYNC_ACCESS_KEY_ID`, `S3_SYNC_SECRET_ACCESS_KEY` | Optional IAM user keys for an unattended local sync |
| `OMNISUMMARY_RESEARCH_RUNTIME_ARN`, `_TOKEN_URL`, `_CLIENT_ID`, `_SCOPE`, `_CLIENT_SECRET` | `research_cli.py` and `recall_cli.py` through the research Runtime, filled in after a deploy ([below](#deep-research-and-recall-clis)) |

### X through RSSHub

X is read through a local RSSHub container with the `auth_token` and `ct0` cookies of a logged-in x.com session. Without them the feeds come back empty. Then set `collectors.rsshub.enabled: true` and its `accounts`.

```bash
docker run -d --name rsshub --restart unless-stopped -p 1200:1200 \
  -e NODE_ENV=production -e CACHE_TYPE=memory \
  -e TWITTER_AUTH_TOKEN='<auth_token>' -e TWITTER_CT0='<ct0>' \
  diygod/rsshub:latest
```

## How the digest is made

![How the digest works](docs/diagrams/concept-pipeline.png)

1. **Collect.** Collectors run in parallel and report their health (`OK`, `EMPTY`, `FAILED`, `STALE`, `DEGRADED`). X and YouTube transcripts are collected locally and parked in S3 for the Lambda.
2. **Deduplicate** by normalized URL and title, keeping the better copy.
3. **Rank.** The ranking model scores each item and drops promos and thin posts. The candidate pool holds `top_n + digest_candidate_buffer` items, at most `max_per_origin` per channel, author or site.
4. **Write.** The editor picks the `top_n` strongest stories and writes a lead plus a title, body and takeaway for each. With `pipeline.evidence_remarks`, a separate step searches the theory, research, past cases and data each story touches and rewrites its takeaway from them. A grounding pass checks the claims against the sources.
5. **Track trends.** After the write (not on a dry run), the model sorts the day's stories into cross-day trends kept in `trends.json`.
6. **Render.** Code, not the prompt, lays out the posts within Threads' 500-character limit.
7. **Draw and post.** On AWS a separate Lambda draws the headline as a Korean comic and posts the thread; a failed render still ships the text.

[design.md](docs/design.md) explains each step and why it is shaped that way.

## Deep research and recall CLIs

Two command-line tools print exactly one JSON object on stdout, so a shell script, a cron job or an AI agent's tool can call them and parse the result. Every log line goes to stderr. Neither prints usage text: `--help` is an unknown flag and comes back as a `rejected` result; the commands below are the whole interface.

By default both call the deep-research AgentCore Runtime over HTTPS with an OAuth client-credentials token from the stack's Cognito app client, so the caller needs the five `OMNISUMMARY_RESEARCH_*` values in `.env` and no AWS credentials. `--local` runs the same code in-process on your AWS credentials instead (the research path then needs the `research` extra, which `--extra dev` includes).

```bash
uv run python research_cli.py "<topic>"                        # research; publishes nothing
uv run python research_cli.py "<topic>" --edition invest       # markets, stocks, crypto
uv run python research_cli.py "<topic>" --publish threads-preview   # write the thread, post nothing
uv run python research_cli.py "<topic>" --publish threads      # also post a Threads thread
uv run python recall_cli.py digest 2026-10-26                  # that day's lead and stories (no model call)
uv run python recall_cli.py trends                             # tracked trends, strongest first (no model call)
```

| Exit code | Meaning |
|-----------|---------|
| `0` | Succeeded (`recall_cli.py` also when nothing is stored: `found: false`) |
| `1` | Failed; `error` says why. Without the `OMNISUMMARY_RESEARCH_*` settings every call that is not `--local` exits 1, except a `research_cli.py` input error |
| `2` | Input rejected; `status: "rejected"`. `research_cli.py` checks its arguments (unknown flag, empty topic) before calling the Runtime; `recall_cli.py` passes them through, so its argument errors (unknown flag, bad date) come back from the Runtime or a `--local` run |

`--edition` defaults to `OMNISUMMARY_EDITION`. `research_cli.py` also takes `--output-dir` (where the Markdown copy is saved; default `reports/`). A Runtime run's copy is stamped in your machine's local time zone, a `--local` run's in `aws.timezone`.

**`research_cli.py` result**

| Field | Content |
|-------|---------|
| `status` | `succeeded`, `failed` or `rejected` |
| `topic`, `title` | The topic as given and the report's title |
| `markdown`, `markdown_path` | The report (Korean Markdown with inline citations) and the local copy's path |
| `sources` | Every URL the report cites |
| `images` | Images attached from cited pages (`image_url`, `source_url`, `content_type`) |
| `threads` | `null` unless `--publish` was given; otherwise `published`, `partial`, `posts_delivered`, `posts_rendered`, `dropped`, `trimmed` (a preview adds `preview`, `posts`, `with_image`) |
| `model`, `stop_reason` | The research model id and why the agent loop ended |
| `usage` | Tokens, `usd`, agent `cycles`, `tool_calls` per tool, `refused_hosts` |
| `warnings`, `error` | Non-fatal notes; the failure reason or `null` |

**`recall_cli.py` result:** `status`, `kind` (`digest` or `trends`), `error`; for `digest` also `date`, `found`, `lead` and `stories` (`title`, `url`, `body`, `implication`, `evidence`, `evidence_url`); for `trends` a `trends` list (`title`, `first_seen`, `last_seen`, `latest`). Recall makes no model call.

**Publishing rules.** Nothing is posted without `--publish threads`. Before a thread goes public, the agent's `deliver_report` tool checks that every cited URL came from a tool call, that a separate model finds each claim supported by its source, and that the thread fits Threads' limits; a failed check sends it back to be rewritten. A run stops at `agent.research_max_seconds` (780 s by default, under the Runtime's 15-minute synchronous limit) and only starts a thread with enough time left to finish it.

> **Never re-run a `--publish threads` call that got no answer.** When the Runtime times out, drops the connection or answers 424, 408 or 5xx, the run may still be finishing and may still post. The `error` says so and names where the report will land in the state bucket. Check the Threads account first; re-running, or running it with `--local`, posts the thread twice. A recall call is safe to repeat.

The agent is a [Strands](https://strandsagents.com/) agent on Claude Opus 5.5 with `web_search`, `community_search` (Reddit, X, HN, Substack), `search_papers` (OpenAlex), `read_url`, `recall_trends`, `recall_digest`, `attach_image` and `deliver_report`; the investing edition adds `market_quote`, `analyst_ratings` and `search_reports`.

## Deploying to AWS

Three CDK stacks, named `<project_name>-<stage>-foundation`, `-application` and `-research` from `aws.project_name` and `aws.stage`, deploy to `aws.region` (default `ap-northeast-2`). Each `config/<edition>.yaml` beside `config.yaml` (templates excluded) adds an edition with its own Lambdas.

### First deploy

You need `config/config.yaml` and `ALERT_EMAIL` in `.env`. The image bakes in `config/*.yaml`, so a later config edit takes effect only after a redeploy. Decide `aws.state_bucket_name` before the first deploy and never change it afterwards (writing in the name the stack already uses, its output `StateBucket`, is not a change). Empty means `<project_name>-<stage>-state-<account-id>-<region>`, unique per account and Region; set the name explicitly anyway if you use the local X/YouTube sync, which needs it. Use the repo's pinned CDK CLI (`npx cdk`), not a global `cdk`. The foundation stack goes first because it owns the ECR repository.

```bash
npm ci
# Steps 1-3 (CDK, aws, docker login) use the shell's profile; step 4's scripts read aws.profile.
# Point both at the same account: <profile> is your aws.profile, <region> your aws.region.
export AWS_PROFILE=<profile>

# 1. Bootstrap and the foundation stack (no image exists yet)
export FOUNDATION_ONLY=1
npx cdk bootstrap -a "uv run python scripts/deploy.py"
npx cdk deploy '*-foundation' -a "uv run python scripts/deploy.py"
unset FOUNDATION_ONLY   # never set it once the application stack exists

# 2. Build and push both images (Lambda: amd64; research Runtime: arm64)
REPO=<project_name>-<stage>-agent
ECR_URI="<account-id>.dkr.ecr.<region>.amazonaws.com/${REPO}"
aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin "${ECR_URI%%/*}"
docker build --platform linux/amd64 --provenance=false --target lambda -t "${ECR_URI}:latest" .
# The import and config check release.sh runs on every image before the push
docker run --rm --network none --entrypoint python "${ECR_URI}:latest" -m entrypoints.image_check --all
docker push "${ECR_URI}:latest"
docker buildx build --platform linux/arm64 --provenance=false --load --target research -t "${ECR_URI}:research-latest" .
docker run --rm --network none --platform linux/arm64 --entrypoint python "${ECR_URI}:research-latest" -c \
  "import entrypoints.research_runtime; from shared import Config; from shared.config import local_editions; [Config.load(e) for e in (None, *local_editions())]"
docker push "${ECR_URI}:research-latest"

# 3. Deploy every stack, pinned to the images' sha256 digests
export DIGEST_IMAGE_REF=$(aws ecr describe-images --region <region> --repository-name "$REPO" \
  --image-ids imageTag=latest --query 'imageDetails[0].imageDigest' --output text)
export RESEARCH_IMAGE_REF=$(aws ecr describe-images --region <region> --repository-name "$REPO" \
  --image-ids imageTag=research-latest --query 'imageDetails[0].imageDigest' --output text)
npx cdk deploy --all -a "uv run python scripts/deploy.py"

# 4. Secrets and cost attribution
uv run python scripts/put_secrets.py              # --dry-run or --verify for a read-only check
uv run python scripts/put_inference_profiles.py   # optional; again after changing a stage's model
```

Confirm the SNS subscription email AWS sends to `ALERT_EMAIL`; until you do, no alert arrives. Then fill in the research client's `.env` values from the research stack's outputs: `ResearchRuntimeArn`, `ResearchTokenUrl`, `ResearchClientId` and `ResearchScope`, plus the Cognito app client's secret, read with `aws cognito-idp describe-user-pool-client` (user pool `ResearchUserPoolId`) and written straight into `.env` without printing it. [docs/operations.md](docs/operations.md) has the exact commands; a short `research_cli.py "<topic>"` ending in `"status": "succeeded"` confirms it.

### Later deploys

```bash
scripts/release.sh
```

It builds, checks, pushes and deploys the pushed, CI-green HEAD of `main`, and refuses a dirty tree, a HEAD that is not `origin/main` or a commit whose GitHub Actions `CI` run did not succeed (it asks `gh run list -R [HOST/]OWNER/REPO` for the clone's `origin`, keeping a GitHub Enterprise host, so it works from a fork, which needs GitHub Actions enabled). It takes the account and region from `aws.profile` and `aws.region` in the config, not from the shell's `AWS_PROFILE`, and stops when `aws.profile` is empty.

Upgrading a deployment that ran an older version: pin the old state bucket name and copy the persona keys into your configs first ([operations.md](docs/operations.md#이전-버전에서-올릴-때만-상태-버킷-이름-고정), Korean).

### What gets created

| Resource | Purpose |
|----------|---------|
| Lambda: digest (one per edition) | Collects, ranks and writes on the edition's EventBridge schedule |
| Lambda: visual (one per edition) | Draws the comic (not for a text-only edition) and posts to Threads; the only publish path on AWS |
| Lambda: token refresh | Renews the Threads token weekly |
| AgentCore Memory | One digest snapshot per date |
| AgentCore Runtime, Cognito user pool and app client | The deep-research agent and its client-credentials login |
| S3, SSM Parameter Store, SQS, SNS, CloudWatch, ECR | State, secrets, dead-letter queue, email alerts and alarms, the images |
| AWS Budgets, Cost Anomaly Detection | Only when `aws.monthly_budget_usd` is above 0 |

Every Lambda runs with `retry_attempts=0`, because Threads has no idempotency key and a retry could post twice. Spend is logged as a `usd=` line per call; `uv run python scripts/cost_report.py --days 7 [--by stage]` totals it from the deployed logs.

> **Never add or change template properties on the SSM secret parameters.** CloudFormation would write the placeholder back over the live secret.

### Running your own copy

- **Bedrock model access.** Enable every model your `models:` section uses in `aws.bedrock_region`.
- **Region.** AgentCore Memory and Runtime must be available in `aws.region`; check the [AWS services by Region](https://aws.amazon.com/about-aws/global-infrastructure/regional-product-services/) list and the Bedrock AgentCore documentation.
- **Budget.** Activate the `Project` cost-allocation tag in the Billing console, or the budget and anomaly monitor filtered on it see $0.
- **Sync user.** `aws.s3_sync_user` must name an IAM user that already exists: create it and its access keys before the deploy if you use the `S3_SYNC_*` keys.
- **arm64 image.** Building the research image on an amd64 Linux host needs QEMU and binfmt emulation (`docker run --privileged --rm tonistiigi/binfmt --install arm64`); Docker Desktop has it.
- **CI on a fork.** The arm64 job runs on GitHub's hosted `ubuntu-24.04-arm` runners, which may be unavailable on a private repository; without a green `CI` run `scripts/release.sh` refuses to deploy. `gitleaks-action` may need a `GITLEAKS_LICENSE` secret in an organization repository.
- **Editions you deploy.** `scripts/deploy.py` deploys every local `config/<edition>.yaml` (besides `config.yaml` and the templates) that sets `edition` as its own scheduled edition with its own Lambdas. Remove a trial copy before you deploy.
- **Language.** The output is Korean by design: the prompts, style rules and renderers are written for Korean readers, and other languages are out of scope.
- **User-Agent.** Server-side fetches of third-party pages and feeds send the browser string `BROWSER_USER_AGENT` in `shared/constants.py`; an operator can change it there.
- **Source policy.** The investing template collects X with your own logged-in session cookies, Reddit, and Korean press whose robots.txt or terms may restrict automated or AI use (the AI/ML template leaves its X, Reddit and feed lists empty for you to fill). That was the original operator's call ([design.md, 수집 원칙](docs/design.md#수집-원칙), Korean), not a requirement of the code. Review it for your account and jurisdiction and drop the sources you don't accept.

## Local sync for X and YouTube

X (through RSSHub) and YouTube transcripts block datacenter IPs, so a machine on a residential connection collects them and parks them in the state bucket shortly before each digest run. `scripts/sync_all_to_s3.sh` runs both syncs and starts the RSSHub container if `collectors.rsshub.base_url` does not answer (container name `RSSHUB_CONTAINER`, default `rsshub`). It needs `aws.state_bucket_name` set, and writes with the `S3_SYNC_*` keys when present (set `aws.s3_sync_user` to that IAM user so the stack grants it access), otherwise with `aws.profile`, or the ambient credentials (such as `AWS_PROFILE`) when that is empty.

```bash
mkdir -p /path/to/omnisummary/logs
crontab -e
# These times assume the machine runs in Asia/Seoul; convert them otherwise
# 30 minutes before the 19:00 KST AI/ML digest
30 18 * * * AWS_PROFILE=<profile> /path/to/omnisummary/scripts/sync_all_to_s3.sh >> /path/to/omnisummary/logs/sync.log 2>&1
# The investing edition (07:00 KST run)
30 6 * * * OMNISUMMARY_EDITION=invest AWS_PROFILE=<profile> /path/to/omnisummary/scripts/sync_all_to_s3.sh >> /path/to/omnisummary/logs/sync.log 2>&1
```

One source is `uv run python scripts/sync_to_s3.py rsshub` (or `youtube`). A park file older than `park_max_age_hours` (12 by default) reports `STALE`, so a stopped cron can't look healthy.

## Development

```bash
uv sync --extra dev                 # pytest, mypy, pre-commit, import-linter, CDK library, the research extra
uv run python -m pytest tests/      # hermetic: no network, AWS or real secrets
uv run lint-imports                 # ports-and-adapters dependency direction
uv run pre-commit install           # ruff (lint + format), file checks, gitleaks, uv lock --check on every commit
uv run pre-commit run --all-files
uv run mypy .
npx cdk synth -a "uv run python scripts/ci_synth.py"
```

Regenerate the lockfile with `uvx --from uv==0.13.15 uv lock`. CI and the Dockerfile pin uv 0.13.15; a newer uv rewrites the lock's revision, and 0.13.15's `uv lock --check` then fails.

The code follows ports and adapters. Dependencies point inward only, and CI checks it:

```
entrypoints/    Lambda handlers and CLI runs; bootstrap.py builds the adapters
adapters/       Bedrock, Threads, OpenAI images, S3 and AgentCore stores, collectors, research agent
application/    Use cases, ports (ports.py), prompts
domain/         Models, URL dedup, Threads post rendering, the digest snapshot
shared/         Config, constants, logger, pure helpers
infrastructure/ CDK stacks
scripts/        Deploy, secrets, sync, cost report, samplers, eval harness
```

## Documentation

- [docs/operations.md](docs/operations.md) (Korean): the operator's guide; the daily schedule, what each alert means, re-posting a failed day from its stored snapshot, deploys and rollbacks, and what never to do.
- [docs/design.md](docs/design.md) (Korean): the line-by-line design reference.
- [docs/decisions.md](docs/decisions.md) (Korean): measured decisions and the experiments behind them.

## License

[MIT License](LICENSE)
