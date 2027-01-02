# OmniSummary Development Guidelines

## Project Overview
Proactive AI/ML digests on Threads: collectors (RSS, YouTube, X via RSSHub, Tavily web search; Hacker News for the AI edition; Naver 증권 broker research for investing; AWS What's New for the weekly AWS edition) feed a scored candidate pool, the editor LLM picks the strongest stories and writes a Korean digest, and it is published to Threads (the daily editions with a Korean comic of the headline). A deep-research agent on Amazon Bedrock AgentCore Runtime, called through `research_cli.py` (a JSON CLI any agent tool, script or terminal can wrap; Cognito client credentials, no AWS credentials on the caller), returns a persona-voiced, cited Markdown report as JSON on stdout and publishes only with `--publish threads`; `recall_cli.py` reads back past digests and trends with no model call.

## Architecture
```
[EventBridge Cron] → [Digest Lambda (Docker)]
  → Collectors (RSS, YouTube, WebSearch, X/S3; HackerNews for AI; NaverResearch for investing; AWS What's New for the weekly AWS edition)
  → Aggregator (URL + title dedup)
  → Ranker (Claude Opus 5.6 for AI, Sonnet 5.6 for investing; parallel batches) → candidate pool (top_n + buffer; source slots shape the POOL)
  → DigestGenerator (Claude Sonnet 5.6 picks the strongest top_n and writes DigestContent)
  → Evidence remarks (pipeline.evidence_remarks: per shipped story a Tavily + OpenAlex search for theory,
    research, past cases and data; a separate Sonnet step rewrites only the implication from it; grounding checks it)
  → TrendTracker (structured trends.json from the written stories; skipped on --dry-run)
  → AgentCore Memory (digest snapshot) → Daily Visual Lambda (async)
       → Korean comic, form picked per story (gpt-image-2.5-sunburst) + Threads root/reply chain

[Agent tool / script / terminal] → research_cli.py, recall_cli.py (Cognito client-credentials token, HTTPS; --local runs in-process)
  → [AgentCore Runtime, Dockerfile target research] → Deep Research Strands Agent, Claude Opus 5.6 (web_search, community_search, search_papers,
    read_url, recall_trends, recall_digest, attach_image, deliver_report; investing adds market_quote, analyst_ratings, search_reports)
  → JSON on stdout + reports/*.md; Threads only with --publish threads
```

## Development Principles
- **Simplicity first**: most straightforward approach wins
- **Async by default**: all I/O uses async/await
- **Pydantic models** at module boundaries
- **LCEL chains** for LLM (prompt | llm | parser)
- **%-formatting** for logger: `logger.info("Processing %s", value)`
- **uv** for packages, update pyproject.toml for deps
- **No comments** in code unless absolutely necessary
- **Prompts in English**, digest output in Korean
- **All error/system messages in English**

## Key Commands
```bash
uv run python main.py --dry-run --sources web_search   # Prints the digest; persists and publishes nothing
uv run python main.py                          # Full pipeline + comic + Threads (per config)
uv run python main.py --pin-url "<url>" [...] --force-republish  # Force URL(s) in; re-collects and writes a NEW digest (only when nothing for that date is live)
# A failed day is re-posted from its STORED snapshot by invoking the visual Lambda with
# {"digest_date": "YYYY-MM-DD"} (+ "force_republish": true only after checking nothing is live); the
# Threads Delivery alert carries that exact command. docs/operations.md is the operator runbook.
# main.py exits 1 when nothing was collected, no digest was produced, or the post did not fully land.
uv run python research_cli.py "<topic>"  # Deep research on the AgentCore Runtime (needs OMNISUMMARY_RESEARCH_* in .env): one JSON object on stdout, nothing published
uv run --extra research python research_cli.py --local "<topic>"  # The same run in this process on the local AWS profile (dev, evals)
uv run python research_cli.py "<topic>" --publish threads   # ...and publish a Threads thread
uv run python recall_cli.py digest 2026-10-11  # Free, read-only: that day's lead + stories (JSON); `recall_cli.py trends` for trends
uv run python scripts/sample_visual_brief.py 2026-10-17 /tmp/vis [--render]  # A stored day's comic plan + brief (+ image); publishes nothing
uv run python scripts/cost_report.py --days 7 [--by stage]  # Spend per day and Lambda/stage from the deployed logs (read-only)
./scripts/sync_all_to_s3.sh                     # Local → S3: X/RSSHub + YouTube (starts the rsshub container if down)
uv run python scripts/sync_to_s3.py rsshub      # One source
uv sync --extra dev                             # once — the dev extra carries pytest, mypy, pre-commit, CDK
uv run python -m pytest tests/ -v               # Tests (no Node.js: the CDK stack tests skip locally, fail in CI)
uv run lint-imports                             # Ports-and-adapters dependency direction
uv run pre-commit install                       # once — ruff (lint + format), lint-imports, file checks, gitleaks, uv lock --check before commit

scripts/release.sh                              # Deploy the pushed, CI-green HEAD of main (docs/operations.md §배포)
uv run python scripts/put_secrets.py            # Write the SSM secrets after a stack creates their placeholders
uv run python scripts/put_inference_profiles.py # Tagged Bedrock profiles for cost attribution, again after a stage model changes
# Lockfile: regenerate with `uvx --from uv==0.13.15 uv lock` (CI and the Dockerfile pin uv 0.13.15; a newer
# uv rewrites the lock revision and 0.13.15's `uv lock --check` then fails).
```

## Editions
One codebase, one config file per edition (`config/<edition>.yaml`, gitignored; `config/<edition>-template.yaml` tracked;
`OMNISUMMARY_EDITION=<edition>` selects it; research CLI `--edition`). Each edition has its own S3 prefix, AgentCore
sessions, digest/visual Lambdas, EMF `Edition` dimension and empty-digest alarm; all post to the same Threads account.
Edition knobs: `pipeline.domain`, `ranking_criteria`, `domain_rules`, `threads_footer` (code-owned, never trimmed),
`implication_label` ("내 생각: ", code-owned), `countdown_*`, `digest_body_guidance`.
Persona is opt-in config, not code: every persona knob is neutral in code (`digest_voice_guidance` "" = no persona,
no countdown, `threads_topic_tag` "", no mascot: `visual_character_enabled` False, `visual_character_reference`/
`visual_character_brief` "", no `agent.research_voice_notes`; `visual_style_aesthetic` and
`visual_character_reference_note` carry generic defaults). The tracked templates carry the original account's values
(the narrator voice verbatim in the AI and invest templates, the aws template its own plain-news voice; AGI countdown,
"AI" tag, the `assets/persona.jpg` mascot with its brief and note, the research voice note). The comic editor is offered
"the narrator" only when `visual_character_enabled` is on (`VISUAL_NARRATOR_OFFER`/`VISUAL_NARRATOR_NOTE` in
`application/prompts/rules.py`, filled by `visual_editor_vars`). Validators: a `countdown_date` needs
`countdown_template`; an enabled character needs a reference and a brief. The AI template ships `sibling_editions: []`
(add "invest" when deploying that edition).
- AI/ML (`config/config.yaml`): daily 19:00 KST. Gotcha: the root post's countdown ("AGI 등장까지 N일", set in the template) is code-computed.
- Investing (`invest`): daily 07:00 KST (local sync 06:30). Broker notes come from `collectors.naver_research` and
  the post names the broker but never links the Naver page (`DigestItem.show_link`). Gotcha: two of the five are the
  pool's best research note or X post (`pipeline.primary_quota`, the original operator's exception); no buy/sell calls or own targets.
- AWS AI/ML (`aws`): weekly, Fridays 13:00 KST, text only (`pipeline.enable_comic: false`), from `collectors.aws_whats_new`. Plain news by the original operator's call (2026-12-13): a dated "AWS AI/ML 새소식" root title (`threads_root_title`), at most 5 stories, no narrator view, closing line, footer or evidence remarks; the Seoul-Region fact is woven into each body, Korean support only for a feature that handles language (`domain_rules`), and the lead sums up the week.
  Gotcha: `pipeline.availability` adds Seoul-Region and Korean-language facts from AWS's own lists before the editor
  writes (application/availability.py); a Bedrock model reached only through a cross-Region profile is not "offered in Seoul".
Sources: technical access controls are never circumvented (paywall, bot check, 403/429, someone else's login wall; not
via a UA swap or Tavily extraction either); robots.txt/ToS are the original operator's documented call: Korean press and X
are used, Telegram is not (docs/design.md, 수집 원칙). consensus.hankyung.com and nhqv.com are not collected.

## Project Structure
Ports and adapters (hexagonal). Dependencies point inward only, checked in CI by `uv run lint-imports`
(`[tool.importlinter]` in pyproject): entrypoints → adapters → application → domain → shared.
- `entrypoints/` - `bootstrap.py` (the composition root: builds every adapter and hands it to the use cases) + the three Lambda handlers (digest, daily visual, Threads token refresh), `invocation.py` (payload and deadline helpers), `image_check.py` (the built image's import and config check, run by CI and release.sh)
- `adapters/` - the port implementations: `bedrock.py` (LLM factory + model registry), `aws.py` (sessions, SSM secrets), `state_store.py`, `memory.py` (AgentCore digest snapshots), `alerts.py` (SNS), `metrics.py` (EMF), `threads.py` (Threads API + `ThreadsGateway`), `openai_images.py`, `research_backends.py` (Tavily + OpenAlex + `WebResearchSources`), `og_image.py`, `collectors/` (RSS, RSSHub, YouTube, WebSearch, HackerNews, NaverResearch, AWSWhatsNew + the S3 park loader), `research_agent.py` + `research_tools.py` (Strands; the tools only carry the spec the model reads), `aws_knowledge.py` (AWS Knowledge MCP + Bedrock lists for availability facts)
- `application/` - `ports.py` + the use cases: `digest_pipeline.py` (collect/rank/write, `persist_digest`, `publish_inline`), ranker, digest_generator, trend_tracker, daily_visual + visual_generator, digest_publisher, `research.py` (citation guard, fact check, delivery), `history.py` (dedup ledger, rolling logs, Threads ledger), `evidence.py` (evidence searches), `availability.py` (region and language facts for an AWS-launch edition), `run_health.py` (the daily check that scheduled runs still happen: token refresh heartbeat, each edition's latest snapshot; the same AI/ML run then saves the account's reader counts to `threads_insights/<date>.json`, and every publish appends its post ids to `threads_posts/<date>.json`), `prompts/` (the prompt classes, and `rules.py`: the Korean rules and comic text no edition sets)
- `domain/` - models, aggregator (URL normalization + dedup), formatting, renderers (Threads posts), digest_snapshot (`DigestSnapshot` value object)
- `shared/` - the kernel: config, constants, models (stage names, built-in model flags and prices), logger, naming (names CDK and code share), utils (retry, LLM-JSON parsing)
- `research_cli.py`, `recall_cli.py`, `main.py` - CLIs; they get their adapters from `entrypoints/bootstrap.py`. `research_cli.py` calls the research Runtime (`adapters/agentcore_runtime.py`) unless `--local`; the run itself is `entrypoints/research_run.py`, served on the Runtime by `entrypoints/research_runtime.py`
- `infrastructure/` - CDK stacks (foundation + application + research: the AgentCore Runtime, its Cognito app client and role)
- `scripts/` - release.sh, deploy, put_secrets, put_inference_profiles, ci_synth, sync_to_s3 + sync_all_to_s3.sh, sample_digest, sample_visual_brief, cost_report, models, eval_harness
- Tests hand the core fakes (`tests/fakes.py`: FakeThreads, FakeRenderer, FakeSources, MemoryStateStore) instead of patching clients. A new outside dependency goes behind a port in `application/ports.py`, an adapter, and one line in `bootstrap.py`.

## Config
- `config/config.yaml` - main config (gitignored; `config/config-template.yaml` is the tracked one)
- `.env` - secrets (TAVILY_API_KEY, OPENAI_API_KEY, YOUTUBE_API_KEY, THREADS_*, etc.)
- AWS secrets in SSM Parameter Store; off AWS a profile-less SSM read goes to `aws.region`, not the shell's `AWS_REGION`
- An empty `aws.state_bucket_name` means `<project>-<stage>-state-<account>-<region>` (`shared/naming.py`, pinned by
  `tests/test_infrastructure.py`); the local X/YouTube sync needs the name set explicitly. Only when upgrading from the
  older code (a first deployment skips this): a deployment that ran with it empty there used `<project>-<stage>-state`;
  pin that name in every edition's config before upgrading, or the stack creates a new empty bucket and the Lambdas
  lose the Threads ledger and dedup history (docs/operations.md)

## LLM
- AWS Bedrock Claude (and GPT, see below) via langchain-aws ChatBedrockConverse. Only `langchain-core` + `langchain-aws`
  are dependencies — **do NOT add the top-level `langchain` umbrella package**; nothing imports it and
  it drags in advisory-carrying packages this code never reaches.
- Models per stage come from config `models:` (`default`, per-stage `stages` keyed by `shared.models.ModelStage`,
  `registry` for a model the built-ins in `shared/models.py` lack, `image`); use cases call `get_model(ModelStage.X)`
  and never name a model. An unregistered id fails at config load. The table with reasons is docs/design.md §6
  (`#모델-팩토리`); the measurements are in docs/decisions.md. Ranking: Opus 5.6 in the AI edition's config (Sonnet
  under-filled the AI pool), Sonnet 5.6 for investing; every other pipeline stage Sonnet 5.6 (`DEFAULT_MODEL`);
  deep research and the eval judge Opus 5.6 and CountTokens Sonnet 4.6 by code default (the 5.5 and 5.6 models don't expose
  CountTokens, and its tokenizer counts English about 1.7x short).
  Built-ins include GPT-6.2 Sol/Astra (verified 2026-12-17); Opus 5.6 and Fable 5.x answer only while the
  account's Bedrock data-retention mode in the model region allows it (`aws_review` since 2026-12-27). Fable 5.x and
  GPT-6.3 Astra (0 TPM quota) are not registered. `OMNISUMMARY_MODELS` overrides models for one run
  (validated like the file); `scripts/models.py` lists models and each stage's model.
  Schema-shaped answers use json_schema constrained output (an answer outside the schema raises
  OutputParserException; the ranker turns that into [] so the batch is split, not re-sent). The research fact
  check is logged as `stage=research-fact-check` and is NOT in the research CLI's `usage` JSON.
- Model flags (temperature, forced tool choice, effort, CountTokens, provider) are verified against Converse and live
  in `shared/models.py` with the reasons; GPT-6.1 Sol/Terra are registered but lost the blind digest comparison
  (docs/design.md §6, docs/decisions.md).
- The digest LLM writes prose only and NO markup; `domain/renderers.py` emits the Threads posts. The root is the lead
  plus the other stories' titles (code-owned): the story replies get only 2-5% of the root's views.
- Voice (AI and investing, the original operator's call 2026-12-13): a friendly narrator who explains before judging and still takes a
  stance; comics are funny through parody and memes, one idea, few words. Dropping the stance lost the insight
  (docs/decisions.md). Every template's rendered prompts are sha-pinned in `tests/test_edition_prompt_renders.py`: digest,
  visual editor, research system prompt (`research_system_prompt`), art-director instruction (`art_director_instruction`)
  and the reference note.
- Image: `models.image` (`gpt-image-2.5-sunburst`), quality xhigh, one render, shipped as drawn; the comic's rules and
  their measurements are docs/design.md §5.6. Do not add or change comic rules without `scripts/eval_harness.py`
  judged both orders, on images, against a re-render control.
- Every `get_model(ModelStage.X)` call logs `LLM usage stage=... model=... input=... output=... usd=...`:
  the bill is per MODEL and several stages share one. Prices live in `LanguageModelInfo.price` (global-profile
  list price); renders log `Image usage ... usd=`, Tavily `Search usage ... credits=`; in Lambda each also emits an EMF
  `LLMCostUSD`/`ImageCostUSD`/`TavilyCredits` datapoint. The research CLI reports `usage` (with `usd`) in its JSON.

## Gotchas
- **A research run is bounded in wall time, not only tokens** (`agent.research_max_seconds`, 13 min, under the Runtime's
  15-min sync quota); a Threads thread starts only with THREADS_PUBLISH_BUDGET_SEC left. A client that got no answer
  says the run may still finish and post: never re-run or `--local` a `--publish threads` call after that.
- **DigestPrompt's JSON key order is load-bearing**: it asks for `items` FIRST and `lead` LAST so the
  lead comments on stories already written (measured overlap with the headline reply: 0.21-0.41 →
  0.03-0.21). The headline is always `items[0]`. **Do NOT reorder the requested
  keys to match `DigestContent`'s field order.**
- On AWS the visual Lambda is the ONLY publish path (a local `main.py` run publishes inline): it loads the snapshot for the date the digest Lambda passed it, and both Lambdas
  re-raise on failure (retry_attempts=0, so a re-raise cannot duplicate a post).
- Prompt changes must SIMPLIFY or restructure AND win a blind both-order judge on stored days
  (`scripts/eval_harness.py`) — iteratively adding rules to these prompts has a documented history of
  making the output worse, and simplifications lose too (2026-11-07: the implication spec 3-9, the comic
  frame clause 10-12 on images). One original-operator exception: `pipeline.evidence_remarks` is on for the investing
  edition too, where it lost 4-8 (docs/decisions.md 2026-11-21).
- **Do NOT regex-check the editor's Korean.** A `shared/prose_lint.py` existed for one release and was
  deleted whole: over the stored corpus it found ONE true positive among its firings, and its remedy, a
  byte-identical re-ask, only re-rolled the dice (docs/decisions.md, 2026-10). Prose rules belong in
  `KOREAN_STYLE_RULES` (`application/prompts/rules.py`), which the prompt reads. `_verify_grounding` is NOT a precedent: it
  checks containment in the source text, not grammar.
- **Quality-first selection**: source slots and `max_per_origin` shape the candidate POOL; the editor
  picks what ships. There is no per-collector cap past the slot (a cap of 2 kept 0.72-0.80 items out of
  the pool while 0.60 ones got in on 9/16 days); the ranker sees recent digest titles so a story back
  under a new URL scores as a rehash. Do not re-add a per-source guarantee on the shipped stories (the one exception is the original operator's
  investing `primary_quota`, measured 12-2 with the notes' full text) or an alert on the
  shipped source mix (it fired on 14/30 runs, nobody could act, and it buried the X outage alert).
- **config.yaml is gitignored and every config model is `extra="forbid"`**: a key deleted from the code
  but left in the operator's `config.yaml` makes `Config.load()` fail. Remove both together.
- **Local runs read the deployed AgentCore Memory**: without `MEMORY_ID` (set on the Lambdas and the research Runtime)
  `create_memory_store` finds the stack's memory by name (`digest_memory_name`, shared with CDK) in
  `config.aws.region`, so a local run sees the same snapshots production writes. The lookup AND the
  `bedrock-agentcore` read client share ONE session on `available_boto_profile(config.aws.profile)` +
  `config.aws.region`: a local shell may inherit `AWS_PROFILE`/`AWS_REGION` for another account or the
  model region, and a read client on them found the memory by name, then answered "Memory not found".
  Pass `--profile`/`--region` to the AWS CLI.
- **`LOG_LEVEL=DEBUG` in `.env` must never reach botocore**: its DEBUG logs the request headers that
  carry the session token. The research CLI pins third-party loggers to WARNING; keep it that way.
- **Never add or change template properties on the SSM secret parameters** (not even a Description):
  CloudFormation would re-put the placeholder over the live secret. `tests/test_infrastructure.py` pins it.
- The Strands `CacheConfig` must use `strategy="anthropic"`, not `"auto"`: an application-profile ARN
  contains neither "claude" nor "anthropic", so `"auto"` silently drops every cache point.
- **The blind judge (`scripts/eval_harness.py judge`) must see the source the editor saw.** At 1,500 characters
  per item it marked real figures from further down as invented and flipped three verdicts (2026-11-06:
  the prompt bundle 3-8 → 14-8). It judges with the original-operator-approved rubric in `scripts/eval_rubrics.yaml` (weighted
  criteria, vetoing guards), always in both orders; a result needs sign-test p ≤ 0.1, a case-level interval excluding
  zero and, with `--control`, an effect beyond the base's own re-render. Comics are judged on images (`render`).
- X dies silently when the local `rsshub` container is stopped (`--restart unless-stopped` does not
  restart an explicitly stopped container; X was dark 54 days in 2026-08/10). `sync_all_to_s3.sh`
  starts it; a STALE rsshub alert means check the container and the X cookies.
