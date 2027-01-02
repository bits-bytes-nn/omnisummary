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

- **Digest.** Collects AI/ML news from RSS and Substack, Hacker News, YouTube, X and web search. A model on Amazon Bedrock scores every item, and an editor model picks the five strongest stories and writes a Korean digest.
- **Threads post.** On AWS it runs on a schedule, draws the headline as a Korean comic and posts one thread: the comic, the lead and the other titles in the root, then one reply per story.
- **Editions.** The same code runs more editions from their own config files. An investing edition and a weekly AWS AI/ML edition ship as templates.
- **Deep research.** An agent on Bedrock AgentCore Runtime turns a topic into a cited Korean report.
- **CLIs.** Two JSON command-line tools let any script or agent run research or read back what the digest published.

## Prerequisites

| Need | For |
|------|-----|
| Python 3.12 and [uv](https://docs.astral.sh/uv/) | Everything |
| An AWS account with Bedrock access to Claude Sonnet 5.6, Opus 5.6 and Sonnet 4.6 in `aws.bedrock_region` (default `us-west-2`) | Every model call, a dry run included. Opus 5.6 also needs the data-retention setting below |
| A [Tavily](https://tavily.com/) API key | Web search and the research agent (the only required key) |
| An OpenAI API key | The daily comic (optional) |
| A YouTube Data API key | YouTube metadata and transcripts (optional; channel RSS otherwise) |
| A Threads app: a long-lived access token and the user ID | Posting (optional until you turn it on) |
| Docker with buildx, Node.js 22 or 24 LTS, the AWS CLI, the GitHub CLI (`gh`) | Deploying |
| A local [RSSHub](https://docs.rsshub.app/) container and a logged-in x.com session | X posts (optional) |

- Opus 5.6 (AI ranking and deep research in the template) answers only in an account that lets AWS retain and review its inputs and outputs: `aws bedrock put-account-data-retention --mode aws_review --region us-west-2` ([Bedrock data retention](https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html)). If you don't want that, set `models.stages.ranking` and `models.stages.research` to `anthropic.claude-sonnet-5-6`.
- Node.js also runs the CDK stack tests. Without it they skip locally; in CI (`CI` set) they fail.
- CI uses Node 22. A newer version prints a jsii warning.
- Threads credentials: create a Meta Threads app, grant it the publishing permissions, then get a long-lived token and the account's user ID ([Threads API documentation](https://developers.facebook.com/docs/threads)).

## Quick start

```bash
git clone https://github.com/bits-bytes-nn/omnisummary.git && cd omnisummary
uv sync --extra dev
cp config/config-template.yaml config/config.yaml
cp .env.template .env      # set TAVILY_API_KEY

uv run python main.py --dry-run --sources web_search   # prints a digest; saves and posts nothing
```

AWS credentials come from `aws.profile` when it names a profile on your machine, otherwise from the environment.

Only web search and Hacker News work out of the box. Turn on the rest one at a time:

| To get | Set |
|--------|-----|
| RSS, YouTube | `collectors.rss.feeds`, `collectors.youtube.channels` |
| X posts, YouTube transcripts | The [local sync](#local-sync-for-x-and-youtube) (both block datacenter IPs) |
| The daily comic | `OPENAI_API_KEY` |
| Threads posting | `THREADS_ACCESS_TOKEN`, `THREADS_USER_ID`, `pipeline.enable_threads_post: true` |

| `main.py` flag | Effect |
|----------------|--------|
| `--sources ...` | Collect only from these (see below) |
| `--dry-run` | Print the digest; save and post nothing |
| `--top-n 5` | Number of stories |
| `--date YYYY-MM-DD` | Digest date (default: today in `aws.timezone`) |
| `--pin-url <url> [...]` | Force these URLs into the stories |
| `--force-republish` | Post again for a date that already went out |

- Source names: `rss`, `hacker_news`, `youtube`, `web_search`, `rsshub` (X), `naver_research` (the investing edition's Korean broker research), `aws_whats_new` (the AWS edition's announcements).
- `main.py` exits 1 when it collected nothing, produced no digest, or the post did not fully land.

> **Once you have deployed, a full local run (no `--dry-run`) writes where production does.**
> - It saves its snapshot to the stack's AgentCore Memory and posts inline when posting is on.
> - Set `aws.state_bucket_name` to the stack's bucket, or local runs can't see what production posted and a day may go out twice.
> - Before the first deploy, a full run with `aws.profile` set stops at the start: there is no Memory yet. Use `--dry-run` until you deploy.

## Configuration

Everything that isn't a secret lives in `config/<edition>.yaml`.

- Every section rejects unknown keys. When the code drops a key, drop it from your file too.
- [design.md §3](docs/design.md#3-설정) (Korean) describes every field.

### Editions

Each edition is one config file copied from its template. `OMNISUMMARY_EDITION` selects it; unset means the AI/ML edition.

| Edition | File | Template | Schedule in the template |
|---------|------|----------|--------------------------|
| AI/ML | `config/config.yaml` | `config-template.yaml` | Daily 19:00 KST |
| Investing (stocks, macro, crypto, Korean real estate) | `config/invest.yaml` | `invest-template.yaml` | Daily 07:00 KST |
| Weekly AWS AI/ML launches, text only | `config/aws.yaml` | `aws-template.yaml` | Fridays 13:00 KST |

```bash
cp config/invest-template.yaml config/invest.yaml
OMNISUMMARY_EDITION=invest uv run python main.py --dry-run
```

- **Shared account, separate everything else.** Every edition posts to the same Threads account. Each keeps its own S3 prefix (`aws.s3_prefix`, under the AI/ML edition's), Lambdas and alarms.
- **Avoid repeats across editions.** When you also deploy the investing edition, add `"invest"` to `pipeline.sibling_editions` in `config.yaml`. The template ships `[]`; the investing template already lists `""` (the AI/ML edition). Each editor then sees the other's recent stories.
- **Schedule.** `aws.digest_cron_hour`, `digest_cron_minute` and `digest_cron_weekday`, in UTC.
- **AWS edition.** Reads only AWS What's New and needs no local sync. Before the editor writes, it adds each launch's Seoul-Region status and Korean-language support from AWS's own lists.
- **Other tools.** `research_cli.py` and `recall_cli.py` take `--edition invest`; `main.py` reads `OMNISUMMARY_EDITION`.
- **One deployment, one setting.** All config files of a deployment must share `aws.project_name`, `stage`, `region` and `state_bucket_name`. `scripts/deploy.py` refuses a mismatch.

### Models

Every LLM stage runs on Bedrock through the Converse API. The `models:` section picks the model per stage:

| Key | Sets |
|-----|------|
| `models.default` | Every stage not listed |
| `models.stages.<stage>` | One stage (stage names in `shared/models.py`) |
| `models.registry` | A model the built-ins lack, with its flags and price |
| `models.image` | The comic |

- **Built in:** Claude Opus 5.6, Sonnet 5.6, Opus 5.5, Sonnet 5.5, Haiku 5.5, Sonnet 4.6 (token counting), GPT-6.1 Sol/Terra and GPT-6.2 Sol/Astra.
- **Validation:** an unregistered id fails at config load.
- **See what runs:** `uv run python scripts/models.py` lists the models and each stage's model for an edition.
- **Try a model for one local run** without editing the config: set `OMNISUMMARY_MODELS`.
  - `"openai.gpt-6.2-sol"` sets the default.
  - `"default=<id> ranking=<id> image=<id>"` sets several.
  - Example: `OMNISUMMARY_MODELS=openai.gpt-6.2-sol uv run python main.py --dry-run`
- [design.md §6](docs/design.md#모델-팩토리) has the reasons and measurements.

| Stage | Default |
|-------|---------|
| Ranking (`ranking`) | Sonnet 5.6 (the AI/ML template sets Opus 5.6) |
| Every other pipeline stage, research fact check | Sonnet 5.6 |
| Deep research (`research`), eval judge (`eval-judge`) | Opus 5.6 |
| CountTokens (`token-count`) | Sonnet 4.6 |
| Comic image (`models.image`) | `gpt-image-2.5-sunburst` (OpenAI API) |

### Persona

The narrator's voice, the countdown line, the topic tag and the comic's mascot are config, not code.

- **Code defaults are neutral:** no voice, no countdown, no topic tag, no mascot, no research voice notes.
- **The templates** carry the original account's persona as a worked example. Replace it with your own or turn it off.

| Key | Code default | In the templates |
|-----|--------------|------------------|
| `pipeline.digest_voice_guidance` | Empty (no persona) | AI/ML and investing: the original account's narrator. AWS: plain news |
| `pipeline.countdown_date`, `countdown_template`, `countdown_after` | Off | AI/ML: "AGI 등장까지 {days}일 남았다." to 2027-12-31. Investing: its own. AWS: off |
| `pipeline.threads_topic_tag` | Empty | `AI`, `투자`, `AWS` |
| `pipeline.visual_character_enabled`, `_reference`, `_brief`, `_reference_note` | Off | The mascot sheet `assets/persona.jpg` with its description and note |
| `pipeline.visual_style_aesthetic` | A clean Korean webtoon style | Not set |
| `agent.research_voice_notes` | Empty | One note on how much wit a long report carries |

- **The voice.** The original narrator is a friendly technologist who expects AGI soon and asks who captures its upside. A fork should write its own. The research agent writes in this voice too.
- **Countdown.** A `countdown_date` needs a `countdown_template`.
- **Mascot.** Turning it on needs a reference sheet and a brief.
  - The brief is appended to the art director's brief. The note is prepended to the image prompt when the sheet rides along.
  - The comic editor is offered the narrator as a cast member only when the mascot is on. Otherwise the prompt never mentions one: an edition without a mascot got a stranger whenever a synopsis said "the narrator".
  - `entrypoints/image_check.py` checks the sheet file only when both `pipeline.enable_comic` and `visual_character_enabled` are on.
- **Research notes** need a persona. Clear them if you clear the voice.
- **Pinned prompts.** `tests/test_edition_prompt_renders.py` sha-pins each template's rendered prompts. A template edit shows up as a test failure; update the pin on purpose.

### Secrets

| Where | How |
|-------|-----|
| Locally | `.env`, copied from `.env.template` |
| On AWS | SSM Parameter Store SecureStrings, written by `scripts/put_secrets.py` after a deploy |

- Off AWS, a key missing from `.env` is read from SSM with `aws.profile`. Without a profile it is read in `aws.region`, not the shell's `AWS_REGION`.
- Only Tavily is required. A missing optional key skips its feature with a log line.

| Variable | Turns on |
|----------|----------|
| `TAVILY_API_KEY` | Web search and the research agent's searches |
| `YOUTUBE_API_KEY` | The YouTube Data API (channel RSS otherwise) |
| `OPENAI_API_KEY` | The daily comic |
| `THREADS_ACCESS_TOKEN`, `THREADS_USER_ID` | Threads posting (refreshed weekly on AWS) |
| `OPENALEX_API_KEY` | OpenAlex paper search with its own quota (keyless calls share a small per-IP budget and answer 429) |
| `ALERT_EMAIL` | Email alerts; required to deploy |
| `S3_SYNC_ACCESS_KEY_ID`, `S3_SYNC_SECRET_ACCESS_KEY` | IAM user keys for an unattended local sync (optional) |
| `OMNISUMMARY_RESEARCH_RUNTIME_ARN`, `_TOKEN_URL`, `_CLIENT_ID`, `_SCOPE`, `_CLIENT_SECRET` | The CLIs through the research Runtime; filled in after a deploy ([below](#deep-research-and-recall-clis)) |

### X through RSSHub

X is read through a local RSSHub container with the `auth_token` and `ct0` cookies of a logged-in x.com session. Without them the feeds come back empty.

```bash
docker run -d --name rsshub --restart unless-stopped -p 1200:1200 \
  -e NODE_ENV=production -e CACHE_TYPE=memory \
  -e TWITTER_AUTH_TOKEN='<auth_token>' -e TWITTER_CT0='<ct0>' \
  diygod/rsshub:latest
```

Then set `collectors.rsshub.enabled: true` and its `accounts`.

## How the digest is made

![How the digest works](docs/diagrams/concept-pipeline.png)

1. **Collect.** Collectors run in parallel and report their health (`OK`, `EMPTY`, `FAILED`, `STALE`, `DEGRADED`). X and YouTube transcripts are collected locally and parked in S3 for the Lambda.
2. **Deduplicate** by normalized URL and title, keeping the better copy.
3. **Rank.** The ranking model scores each item and drops promos and thin posts. The candidate pool holds `top_n + digest_candidate_buffer` items, at most `max_per_origin` per channel, author or site.
4. **Write.** The editor picks the `top_n` strongest stories and writes a lead plus a title, body and takeaway for each.
   - With `pipeline.evidence_remarks`, a separate step searches the theory, research, past cases and data each story touches, and rewrites its takeaway from them.
   - A grounding pass checks the claims against the sources.
5. **Track trends.** After the write (not on a dry run), the model sorts the day's stories into cross-day trends in `trends.json`.
6. **Render.** Code, not the prompt, lays out the posts within Threads' 500-character limit.
7. **Draw and post.** On AWS a separate Lambda draws the headline as a Korean comic and posts the thread. A failed render still ships the text.

[design.md](docs/design.md) explains each step and why it is shaped that way.

## Deep research and recall CLIs

Both tools print exactly one JSON object on stdout, so a shell script, a cron job or an agent's tool can parse the result.

- Every log line goes to stderr.
- There is no usage text: `--help` is an unknown flag and comes back `rejected`. The commands below are the whole interface.
- **Default path:** they call the research AgentCore Runtime over HTTPS with an OAuth client-credentials token from the stack's Cognito app client. The caller needs only the five `OMNISUMMARY_RESEARCH_*` values in `.env`, no AWS credentials.
- **`--local`** runs the same code in-process on your AWS credentials. Research then needs the `research` extra (`--extra dev` includes it).

```bash
uv run python research_cli.py "<topic>"                        # research; publishes nothing
uv run python research_cli.py "<topic>" --edition invest       # markets, stocks, crypto
uv run python research_cli.py "<topic>" --publish threads-preview   # write the thread, post nothing
uv run python research_cli.py "<topic>" --publish threads      # also post a Threads thread
uv run python recall_cli.py digest 2026-10-26                  # that day's lead and stories (no model call)
uv run python recall_cli.py trends                             # tracked trends, strongest first (no model call)
```

- `--edition` defaults to `OMNISUMMARY_EDITION`.
- `research_cli.py --output-dir` sets where the Markdown copy is saved (default `reports/`). A Runtime run's copy is stamped in your machine's time zone, a `--local` run's in `aws.timezone`.

| Exit code | Meaning |
|-----------|---------|
| `0` | Succeeded (`recall_cli.py` also when nothing is stored: `found: false`) |
| `1` | Failed; `error` says why |
| `2` | Input rejected; `status: "rejected"` |

- Without the `OMNISUMMARY_RESEARCH_*` settings, every call that is not `--local` exits 1, except a `research_cli.py` input error.
- `research_cli.py` checks its arguments (unknown flag, empty topic) before calling the Runtime. `recall_cli.py` passes them through, so its argument errors (unknown flag, bad date) come back from the Runtime or the `--local` run.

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

**`recall_cli.py` result**

| Field | Content |
|-------|---------|
| `status`, `kind`, `error` | Always; `kind` is `digest` or `trends` |
| `date`, `found`, `lead`, `stories` | `digest` only; each story has `title`, `url`, `body`, `implication`, `evidence`, `evidence_url` |
| `trends` | `trends` only; each has `title`, `first_seen`, `last_seen`, `latest` |

**Publishing rules**

- Nothing is posted without `--publish threads`.
- Before a thread goes public, the agent's `deliver_report` tool checks three things, and a failed check sends the thread back to be rewritten:
  - every cited URL came from a tool call;
  - a separate model finds no claim that its source contradicts or leaves unsupported (if that check itself fails, the thread goes out with a warning in the log);
  - the thread fits Threads' limits.
- A run stops at `agent.research_max_seconds` (780 s by default, under the Runtime's 15-minute synchronous limit). It starts a thread only with enough time left to finish it.

> **Never re-run a `--publish threads` call that got no answer.**
> - When the Runtime times out, drops the connection or answers 424, 408 or 5xx, the run may still be finishing and may still post.
> - The `error` says so and names where the report will land in the state bucket.
> - Check the Threads account first. Re-running it, or running it with `--local`, posts the thread twice.
> - A recall call is safe to repeat.

**The agent** is a [Strands](https://strandsagents.com/) agent on Claude Opus 5.6.
- Tools: `web_search`, `community_search` (Reddit, X, HN, Substack), `search_papers` (OpenAlex), `read_url`, `recall_trends`, `recall_digest`, `attach_image`, `deliver_report`.
- The investing edition adds `market_quote`, `analyst_ratings` and `search_reports`.

## Deploying to AWS

- Three CDK stacks: `<project_name>-<stage>-foundation`, `-application` and `-research`, named from `aws.project_name` and `aws.stage`, in `aws.region` (default `ap-northeast-2`).
- Each `config/<edition>.yaml` beside `config.yaml` (templates excluded) adds an edition with its own Lambdas.

### First deploy

Before you start:

- You need `config/config.yaml` and `ALERT_EMAIL` in `.env`.
- The image bakes in `config/*.yaml`. A later config edit takes effect only after a redeploy.
- **Decide `aws.state_bucket_name` now and never change it.**
  - Empty means `<project_name>-<stage>-state-<account-id>-<region>`, unique per account and Region.
  - Set it explicitly anyway if you use the local X/YouTube sync, which needs the name.
  - Writing in the name the stack already uses (its `StateBucket` output) is not a change.
- Use the repo's pinned CDK CLI (`npx cdk`), not a global `cdk`.
- The foundation stack goes first: it owns the ECR repository.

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

After the deploy:

1. Confirm the SNS subscription email AWS sends to `ALERT_EMAIL`. Until you do, no alert arrives.
2. Fill in the research client's `.env` values from the research stack's outputs: `ResearchRuntimeArn`, `ResearchTokenUrl`, `ResearchClientId`, `ResearchScope`.
3. Read the Cognito app client's secret with `aws cognito-idp describe-user-pool-client` (user pool `ResearchUserPoolId`) and write it straight into `.env` without printing it.
4. Run a short `research_cli.py "<topic>"`. `"status": "succeeded"` confirms it.

[docs/operations.md](docs/operations.md) has the exact commands.

### Later deploys

```bash
scripts/release.sh
```

It builds, checks, pushes and deploys the pushed, CI-green HEAD of `main`.

- It refuses a dirty tree, a HEAD that is not `origin/main`, or a commit whose GitHub Actions `CI` run did not succeed.
- It asks `gh run list -R [HOST/]OWNER/REPO` about the clone's `origin`, keeping a GitHub Enterprise host, so it works from a fork (with GitHub Actions enabled).
- It takes the account and region from `aws.profile` and `aws.region`, not the shell's `AWS_PROFILE`, and stops when `aws.profile` is empty.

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

- Every Lambda runs with `retry_attempts=0`: Threads has no idempotency key, so a retry could post twice.
- Spend is logged as one `usd=` line per call. `uv run python scripts/cost_report.py --days 7 [--by stage]` totals it from the deployed logs.

> **Never add or change template properties on the SSM secret parameters.** CloudFormation would write the placeholder back over the live secret.

### Running your own copy

- **Bedrock model access.** Enable every model your `models:` section uses in `aws.bedrock_region`.
- **Region.** AgentCore Memory and Runtime must be available in `aws.region`. Check [AWS services by Region](https://aws.amazon.com/about-aws/global-infrastructure/regional-product-services/) and the Bedrock AgentCore documentation.
- **Budget.** Activate the `Project` cost-allocation tag in the Billing console. Otherwise the budget and anomaly monitor filtered on it see $0.
- **Sync user.** `aws.s3_sync_user` must name an existing IAM user. Create it and its access keys before the deploy if you use the `S3_SYNC_*` keys.
- **arm64 image.** On an amd64 Linux host the research image needs QEMU and binfmt (`docker run --privileged --rm tonistiigi/binfmt --install arm64`). Docker Desktop has it.
- **CI on a fork.**
  - The arm64 job runs on GitHub's hosted `ubuntu-24.04-arm` runners, which may be unavailable on a private repository. Without a green `CI` run, `scripts/release.sh` refuses to deploy.
  - `gitleaks-action` may need a `GITLEAKS_LICENSE` secret in an organization repository.
- **Editions you deploy.** `scripts/deploy.py` deploys every local `config/<edition>.yaml` that sets `edition` (besides `config.yaml` and the templates) as its own scheduled edition. Remove a trial copy before you deploy.
- **Language.** The output is Korean by design. The prompts, style rules and renderers are written for Korean readers; other languages are out of scope.
- **User-Agent.** Server-side fetches send the browser string `BROWSER_USER_AGENT` from `shared/constants.py`. Change it there.
- **Source policy.**
  - The investing template collects X with your own session cookies and Korean press whose robots.txt or terms may restrict automated or AI use. The AI/ML template leaves its X and feed lists empty for you to fill.
  - That was the original operator's call ([design.md, 수집 원칙](docs/design.md#수집-원칙), Korean), not a requirement of the code. Review it for your account and jurisdiction, and drop the sources you don't accept.

## Local sync for X and YouTube

X (through RSSHub) and YouTube transcripts block datacenter IPs. A machine on a residential connection collects them shortly before each digest run and parks them in the state bucket.

- `scripts/sync_all_to_s3.sh` runs both syncs. If `collectors.rsshub.base_url` does not answer, it starts the RSSHub container (name `RSSHUB_CONTAINER`, default `rsshub`).
- It needs `aws.state_bucket_name` set.
- **Credentials, in order:**
  1. the `S3_SYNC_*` keys (set `aws.s3_sync_user` to that IAM user so the stack grants it access);
  2. `aws.profile`;
  3. the ambient credentials, such as `AWS_PROFILE`.

```bash
mkdir -p /path/to/omnisummary/logs
crontab -e
# These times assume the machine runs in Asia/Seoul; convert them otherwise
# 30 minutes before the 19:00 KST AI/ML digest
30 18 * * * AWS_PROFILE=<profile> /path/to/omnisummary/scripts/sync_all_to_s3.sh >> /path/to/omnisummary/logs/sync.log 2>&1
# The investing edition (07:00 KST run)
30 6 * * * OMNISUMMARY_EDITION=invest AWS_PROFILE=<profile> /path/to/omnisummary/scripts/sync_all_to_s3.sh >> /path/to/omnisummary/logs/sync.log 2>&1
```

- One source: `uv run python scripts/sync_to_s3.py rsshub` (or `youtube`).
- A park file older than `park_max_age_hours` (12 by default) reports `STALE`, so a stopped cron can't look healthy.

## Development

```bash
make install       # dev dependencies, plus the pre-commit hooks
make -j check      # what CI checks: lock file, ruff, mypy, import contracts, tests with coverage (no network, AWS or secrets)
make e2e           # only the whole-day test: every edition through the real handlers, with a fake network and models
make lock          # after editing dependencies in pyproject.toml
make synth         # offline CDK synth (needs `npm ci` once)
```

CI and the Dockerfile pin uv 0.13.15 and `make lock` uses that version: another one can rewrite the lock's revision, and CI then rejects it.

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

- [docs/operations.md](docs/operations.md) (Korean): the operator's guide. The daily schedule, what each alert means, re-posting a failed day from its stored snapshot, deploys and rollbacks, and what never to do.
- [docs/design.md](docs/design.md) (Korean): the line-by-line design reference.
- [docs/decisions.md](docs/decisions.md) (Korean): measured decisions and the experiments behind them.

## License

[MIT License](LICENSE)
