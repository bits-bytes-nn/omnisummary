<div align="center">

# OmniSummary

**AI/ML 소식을 한국어 다이제스트와 헤드라인 만화로 Threads에 매일 올리고, 출처를 단 리포트를 쓰는 딥 리서치 CLI를 함께 제공한다.**

AWS · Amazon Bedrock(Claude, GPT) · Bedrock AgentCore Memory와 Runtime

[![CI](https://github.com/bits-bytes-nn/omnisummary/actions/workflows/ci.yml/badge.svg)](https://github.com/bits-bytes-nn/omnisummary/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![AWS CDK](https://img.shields.io/badge/IaC-AWS%20CDK-orange)
![Bedrock](https://img.shields.io/badge/LLM-Amazon%20Bedrock-green)

[English README](./README.md) · [운영 가이드](./docs/operations.md) · [설계 문서](./docs/design.md)

![OmniSummary 아키텍처](docs/diagrams/architecture.png)

</div>

## 하는 일

- **다이제스트.** RSS와 Substack, Hacker News, YouTube, X, 웹 검색에서 AI/ML 소식을 모은다. Amazon Bedrock의 모델이 하나하나 채점하고, 에디터 모델이 가장 좋은 기사 다섯 개를 골라 한국어 다이제스트를 쓴다.
- **Threads 게시.** AWS에서 정해진 시각에 돌며 헤드라인을 한국어 만화로 그리고 스레드 하나로 올린다. 첫 글에는 만화와 리드, 나머지 기사 제목이 들어가고 기사마다 답글이 하나씩 달린다.
- **판.** 같은 코드가 설정 파일만 바꿔 다른 판도 돌린다. 투자판과 주간 AWS AI/ML판의 템플릿이 들어 있다.
- **딥 리서치.** Bedrock AgentCore Runtime의 에이전트가 주제 하나를 출처를 단 한국어 리포트로 정리한다.
- **CLI.** JSON을 출력하는 명령줄 도구 두 개로 어떤 스크립트나 에이전트든 리서치를 돌리거나 다이제스트가 게시한 내용을 다시 읽을 수 있다.

## 준비물

| 필요한 것 | 쓰는 곳 |
|-----------|---------|
| Python 3.12와 [uv](https://docs.astral.sh/uv/) | 전부 |
| `aws.bedrock_region`(기본 `us-west-2`)에서 Claude Sonnet 5.6, Opus 5.6, Sonnet 4.6 접근이 열린 AWS 계정 | 모든 모델 호출(dry run 포함). Opus 5.6은 아래 데이터 보존 설정도 필요하다 |
| [Tavily](https://tavily.com/) API 키 | 웹 검색과 리서치 에이전트(유일한 필수 키) |
| OpenAI API 키 | 데일리 만화(선택) |
| YouTube Data API 키 | YouTube 메타데이터와 자막(선택. 없으면 채널 RSS) |
| Threads 앱의 장기 액세스 토큰과 사용자 ID | 게시(게시를 켜기 전까지는 선택) |
| buildx가 있는 Docker, Node.js 22 또는 24 LTS, AWS CLI, GitHub CLI(`gh`) | 배포 |
| 로컬 [RSSHub](https://docs.rsshub.app/) 컨테이너와 로그인한 x.com 세션 | X 게시물(선택) |

- Opus 5.6(템플릿의 AI판 랭킹과 딥 리서치)은 AWS가 입력과 출력을 보존하고 검토하도록 허용한 계정에서만 답한다. `aws bedrock put-account-data-retention --mode aws_review --region us-west-2`로 켠다([Bedrock 데이터 보존](https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html)). 원하지 않으면 `models.stages.ranking`과 `models.stages.research`를 `anthropic.claude-sonnet-5-6`으로 둔다.
- Node.js는 CDK 스택 테스트에도 쓴다. 없으면 로컬에서는 이 테스트를 건너뛰고, CI(`CI` 환경 변수가 있을 때)에서는 실패한다.
- CI는 Node 22를 쓴다. 더 새 버전은 jsii 경고를 출력한다.
- Threads 자격 증명: Meta의 Threads 앱을 만들어 게시 권한을 주고, 장기 액세스 토큰과 계정의 사용자 ID를 받는다([Threads API 문서](https://developers.facebook.com/docs/threads)).

## 빠른 시작

```bash
git clone https://github.com/bits-bytes-nn/omnisummary.git && cd omnisummary
uv sync --extra dev
cp config/config-template.yaml config/config.yaml
cp .env.template .env      # TAVILY_API_KEY를 채운다

uv run python main.py --dry-run --sources web_search   # 다이제스트를 출력만 하고 저장도 게시도 하지 않는다
```

AWS 자격 증명은 설정의 `aws.profile`이 이 컴퓨터에 있는 프로필이면 그것을, 아니면 환경의 자격 증명을 쓴다.

처음부터 동작하는 소스는 웹 검색과 Hacker News다. 나머지는 하나씩 켠다.

| 원하는 것 | 설정 |
|-----------|------|
| RSS, YouTube | `collectors.rss.feeds`, `collectors.youtube.channels` |
| X 게시물, YouTube 자막 | [로컬 동기화](#x와-youtube의-로컬-동기화)(둘 다 데이터센터 IP를 막는다) |
| 데일리 만화 | `OPENAI_API_KEY` |
| Threads 게시 | `THREADS_ACCESS_TOKEN`, `THREADS_USER_ID`, `pipeline.enable_threads_post: true` |

| `main.py` 플래그 | 효과 |
|------------------|------|
| `--sources ...` | 고른 소스만 수집(아래 참고) |
| `--dry-run` | 다이제스트를 출력만 하고 저장도 게시도 하지 않는다 |
| `--top-n 5` | 기사 수 |
| `--date YYYY-MM-DD` | 다이제스트 날짜(기본값은 `aws.timezone` 기준 오늘) |
| `--pin-url <url> [...]` | 이 URL을 반드시 기사에 넣는다 |
| `--force-republish` | 이미 게시한 날짜를 다시 게시한다 |

- 소스 이름: `rss`, `hacker_news`, `youtube`, `web_search`, `rsshub`(X), `naver_research`(투자판의 국내 증권사 리포트), `aws_whats_new`(주간 AWS판의 출시 소식).
- `main.py`는 아무것도 수집하지 못했거나, 다이제스트가 나오지 않았거나, 게시가 다 끝나지 않았으면 1로 끝난다.

> **배포한 뒤에는 로컬 전체 실행(`--dry-run` 없이)이 운영과 같은 곳에 쓴다.**
> - 스택의 AgentCore Memory에 스냅샷을 저장하고, 게시가 켜져 있으면 바로 게시한다.
> - `aws.state_bucket_name`을 스택의 버킷으로 맞춘다. 그러지 않으면 로컬 실행이 운영의 게시 기록을 보지 못해 같은 날이 두 번 나갈 수 있다.
> - 첫 배포 전에 `aws.profile`을 둔 채 전체 실행을 하면 시작하자마자 멈춘다. 아직 Memory가 없기 때문이다. 배포 전에는 `--dry-run`으로 돌린다.

## 설정

비밀값이 아닌 설정은 모두 `config/<판>.yaml`에 둔다.

- 모든 섹션이 모르는 키를 거부한다. 코드에서 없어진 키는 설정 파일에서도 지운다.
- 모든 필드 설명은 [design.md §3](docs/design.md#3-설정)에 있다.

### 판

판마다 템플릿을 복사한 설정 파일이 하나씩 있다. `OMNISUMMARY_EDITION`으로 고르고, 비워 두면 AI/ML판이다.

| 판 | 파일 | 템플릿 | 템플릿의 일정 |
|----|------|--------|---------------|
| AI/ML | `config/config.yaml` | `config-template.yaml` | 매일 19:00 KST |
| 투자(주식, 거시, 가상자산, 국내 부동산) | `config/invest.yaml` | `invest-template.yaml` | 매일 07:00 KST |
| 주간 AWS AI/ML 출시 소식(글만) | `config/aws.yaml` | `aws-template.yaml` | 금요일 13:00 KST |

```bash
cp config/invest-template.yaml config/invest.yaml
OMNISUMMARY_EDITION=invest uv run python main.py --dry-run
```

- **계정은 같고 나머지는 따로.** 모든 판이 같은 Threads 계정에 올린다. S3 접두사(`aws.s3_prefix`, AI/ML판 접두사 아래), Lambda, 알람은 판마다 따로 쓴다.
- **판끼리 같은 기사 막기.** 투자판도 배포하면 `config.yaml`의 `pipeline.sibling_editions`에 `"invest"`를 넣는다. 템플릿은 `[]`이고, 투자판 템플릿에는 AI/ML판을 뜻하는 `""`가 이미 있다. 그러면 두 판의 에디터가 서로의 최근 기사를 본다.
- **일정.** UTC 기준 `aws.digest_cron_hour`, `digest_cron_minute`, `digest_cron_weekday`.
- **주간 AWS판.** AWS What's New만 읽고 로컬 동기화가 필요 없다. 에디터가 쓰기 전에 AWS가 공개한 목록으로 출시마다 서울 리전 제공 여부와 한국어 지원을 붙인다.
- **다른 도구.** `research_cli.py`와 `recall_cli.py`는 `--edition invest`를 받고, `main.py`는 `OMNISUMMARY_EDITION`을 읽는다.
- **한 배포는 같은 기본값.** 한 배포의 설정 파일은 모두 `aws.project_name`, `stage`, `region`, `state_bucket_name`이 같아야 한다. 다르면 `scripts/deploy.py`가 거부한다.

### 모델

모든 LLM 단계는 Bedrock의 Converse API로 돈다. 단계별 모델은 `models:` 절에서 고른다.

| 키 | 정하는 것 |
|----|-----------|
| `models.default` | 따로 적지 않은 모든 단계 |
| `models.stages.<단계>` | 한 단계(단계 이름은 `shared/models.py`) |
| `models.registry` | 내장 목록에 없는 모델(플래그와 가격 포함) |
| `models.image` | 만화 이미지 |

- **내장 모델:** Claude Opus 5.6, Sonnet 5.6, Opus 5.5, Sonnet 5.5, Haiku 5.5, Sonnet 4.6(토큰 수 세기), GPT-6.1 Sol/Terra, GPT-6.2 Sol/Astra.
- **검증:** 등록되지 않은 ID는 설정을 읽을 때 거부된다.
- **지금 쓰는 모델 보기:** `uv run python scripts/models.py`가 모델 목록과 그 판의 단계별 모델을 보여 준다.
- **로컬 실행 한 번만 다른 모델로** 돌리려면 설정 파일을 고치지 않고 `OMNISUMMARY_MODELS`를 쓴다.
  - `"openai.gpt-6.2-sol"`은 기본 모델을 바꾼다.
  - `"default=<id> ranking=<id> image=<id>"`는 여러 개를 바꾼다.
  - 예: `OMNISUMMARY_MODELS=openai.gpt-6.2-sol uv run python main.py --dry-run`
- 근거와 측정값은 [design.md §6](docs/design.md#모델-팩토리)에 있다.

| 단계 | 기본값 |
|------|--------|
| 랭킹(`ranking`) | Sonnet 5.6(AI/ML 템플릿은 Opus 5.6) |
| 나머지 파이프라인 단계, 리서치 사실 확인 | Sonnet 5.6 |
| 딥 리서치(`research`), 평가 판정(`eval-judge`) | Opus 5.6 |
| CountTokens(`token-count`) | Sonnet 4.6 |
| 만화 이미지(`models.image`) | `gpt-image-2.5-sunburst`(OpenAI API) |

### 페르소나

화자의 말투, 카운트다운 문장, 토픽 태그, 만화의 마스코트는 코드가 아니라 설정이다.

- **코드 기본값은 중립이다.** 말투, 카운트다운, 토픽 태그, 마스코트, 리서치용 말투 지침이 모두 없다.
- **템플릿**에는 원래 계정의 페르소나가 예시로 들어 있다. 자기 것으로 바꾸거나 끈다.

| 키 | 코드 기본값 | 템플릿 |
|----|-------------|--------|
| `pipeline.digest_voice_guidance` | 비어 있음(페르소나 없음) | AI/ML판과 투자판은 원래 계정의 화자, AWS판은 담백한 뉴스체 |
| `pipeline.countdown_date`, `countdown_template`, `countdown_after` | 끔 | AI/ML판은 2027-12-31까지 "AGI 등장까지 {days}일 남았다.", 투자판은 자체 문구, AWS판은 끔 |
| `pipeline.threads_topic_tag` | 비어 있음 | `AI`, `투자`, `AWS` |
| `pipeline.visual_character_enabled`, `_reference`, `_brief`, `_reference_note` | 끔 | 마스코트 기준 시트 `assets/persona.jpg`와 그 설명, 안내 |
| `pipeline.visual_style_aesthetic` | 깔끔한 한국 웹툰체 | 설정하지 않음 |
| `agent.research_voice_notes` | 비어 있음 | 긴 리포트에 위트를 얼마나 넣을지에 대한 지침 하나 |

- **말투.** 원래 화자는 AGI가 곧 온다고 믿으면서 그 이익을 누가 가져가는지 묻는 친근한 기술자다. 포크하면 직접 쓴다. 리서치 에이전트도 이 말투로 쓴다.
- **카운트다운.** `countdown_date`를 넣으면 `countdown_template`도 있어야 한다.
- **마스코트.** 켜려면 기준 시트와 설명이 있어야 한다.
  - 설명은 아트 디렉터 브리프 뒤에 붙고, 안내는 시트를 함께 보낼 때 이미지 프롬프트 앞에 붙는다.
  - 마스코트가 켜져 있을 때만 만화 편집기가 화자를 배역으로 제안받는다. 꺼져 있으면 프롬프트에 화자가 아예 나오지 않는다. 마스코트가 없는 판에서 시놉시스에 "the narrator"가 나오면 낯선 인물이 그려졌기 때문이다.
  - `entrypoints/image_check.py`는 `pipeline.enable_comic`과 `visual_character_enabled`가 모두 켜져 있을 때만 시트 파일을 확인한다.
- **리서치 지침**은 페르소나가 있어야 쓰인다. 말투를 비우면 함께 비운다.
- **고정된 프롬프트.** `tests/test_edition_prompt_renders.py`가 템플릿마다 렌더한 프롬프트를 sha로 고정한다. 템플릿을 고치면 테스트가 실패하니, 의도한 변경이면 값을 갱신한다.

### 비밀값

| 어디 | 방법 |
|------|------|
| 로컬 | `.env`(`.env.template`을 복사) |
| AWS | SSM Parameter Store의 SecureString. 배포 뒤 `scripts/put_secrets.py`가 쓴다 |

- AWS 밖에서 `.env`에 없는 키는 SSM에서 읽는다. `aws.profile`이 있으면 그 프로필로, 없으면 셸의 `AWS_REGION`이 아니라 `aws.region`에서 읽는다.
- 꼭 필요한 것은 Tavily뿐이다. 선택 키가 없으면 그 기능은 로그 한 줄을 남기고 건너뛴다.

| 변수 | 켜는 기능 |
|------|-----------|
| `TAVILY_API_KEY` | 웹 검색과 리서치 에이전트의 검색 |
| `YOUTUBE_API_KEY` | YouTube Data API(없으면 채널 RSS) |
| `OPENAI_API_KEY` | 데일리 만화 |
| `THREADS_ACCESS_TOKEN`, `THREADS_USER_ID` | Threads 게시(AWS에서는 매주 갱신) |
| `OPENALEX_API_KEY` | 자체 한도로 OpenAlex 논문 검색(키 없이 부르면 IP당 작은 공용 한도라 429가 난다) |
| `ALERT_EMAIL` | 이메일 알림. 배포에 필요하다 |
| `S3_SYNC_ACCESS_KEY_ID`, `S3_SYNC_SECRET_ACCESS_KEY` | 무인 로컬 동기화용 IAM 사용자 키(선택) |
| `OMNISUMMARY_RESEARCH_RUNTIME_ARN`, `_TOKEN_URL`, `_CLIENT_ID`, `_SCOPE`, `_CLIENT_SECRET` | CLI를 리서치 Runtime으로 부를 때. 배포 뒤에 채운다([아래](#딥-리서치와-리콜-cli)) |

### RSSHub로 X 읽기

X는 로컬 RSSHub 컨테이너로 읽는다. 로그인한 x.com 세션의 `auth_token`과 `ct0` 쿠키가 필요하고, 없으면 피드가 빈 채로 돌아온다.

```bash
docker run -d --name rsshub --restart unless-stopped -p 1200:1200 \
  -e NODE_ENV=production -e CACHE_TYPE=memory \
  -e TWITTER_AUTH_TOKEN='<auth_token>' -e TWITTER_CT0='<ct0>' \
  diygod/rsshub:latest
```

그다음 `collectors.rsshub.enabled: true`와 `accounts`를 설정한다.

## 다이제스트가 만들어지는 과정

![다이제스트 동작 방식](docs/diagrams/concept-pipeline.png)

1. **수집.** 수집기가 동시에 돌고 상태(`OK`, `EMPTY`, `FAILED`, `STALE`, `DEGRADED`)를 보고한다. X와 YouTube 자막은 로컬에서 모아 S3에 올려 두고 Lambda가 읽는다.
2. **중복 제거.** 정규화한 URL과 제목으로 맞추고 더 나은 쪽을 남긴다.
3. **랭킹.** 랭킹 모델이 채점하고 홍보성 글과 빈약한 글을 거른다. 후보 풀은 `top_n + digest_candidate_buffer`개이고, 채널, 작성자, 사이트마다 `max_per_origin`개까지만 받는다.
4. **작성.** 에디터가 가장 좋은 기사 `top_n`개를 골라 리드와 기사별 제목, 본문, 시사점을 쓴다.
   - `pipeline.evidence_remarks`를 켜면 별도 단계가 기사마다 관련된 이론, 연구, 과거 사례와 데이터를 검색해 시사점을 다시 쓴다.
   - 그라운딩 단계가 주장을 원문과 대조한다.
5. **트렌드 추적.** 작성이 끝난 뒤(dry run에서는 건너뛴다) 모델이 그날 기사를 여러 날에 걸친 트렌드로 묶어 `trends.json`에 남긴다.
6. **렌더링.** 게시물 형태는 프롬프트가 아니라 코드가 정하고, Threads의 500자 한도를 지킨다.
7. **만화와 게시.** AWS에서는 별도 Lambda가 헤드라인을 한국어 만화로 그리고 스레드를 올린다. 만화가 실패해도 글은 나간다.

단계별 상세와 설계 이유는 [design.md](docs/design.md)에 있다.

## 딥 리서치와 리콜 CLI

두 도구는 stdout에 JSON 객체를 정확히 하나만 출력한다. 셸 스크립트, cron 작업, AI 에이전트의 도구 어디서든 결과를 파싱할 수 있다.

- 로그는 모두 stderr로 나간다.
- 사용법 안내는 없다. `--help`는 모르는 플래그라 `rejected`로 돌아온다. 아래 명령이 쓸 수 있는 전부다.
- **기본 경로:** 스택의 Cognito 앱 클라이언트에서 OAuth 클라이언트 자격 증명 토큰을 받아 리서치 AgentCore Runtime을 HTTPS로 부른다. 호출하는 쪽에는 `.env`의 `OMNISUMMARY_RESEARCH_*` 다섯 값만 있으면 되고 AWS 자격 증명은 필요 없다.
- **`--local`**은 같은 코드를 이 프로세스에서 내 AWS 자격 증명으로 돌린다. 이때 리서치에는 `research` extra가 필요하다(`--extra dev`에 들어 있다).

```bash
uv run python research_cli.py "<주제>"                        # 리서치만, 게시하지 않는다
uv run python research_cli.py "<주제>" --edition invest       # 시장, 주식, 가상자산
uv run python research_cli.py "<주제>" --publish threads-preview   # 스레드를 쓰기만 하고 올리지 않는다
uv run python research_cli.py "<주제>" --publish threads      # Threads 스레드도 올린다
uv run python recall_cli.py digest 2026-10-26                 # 그날의 리드와 기사(모델 호출 없음)
uv run python recall_cli.py trends                            # 추적 중인 트렌드, 강한 순(모델 호출 없음)
```

- `--edition`의 기본값은 `OMNISUMMARY_EDITION`이다.
- `research_cli.py --output-dir`은 Markdown 사본을 저장할 곳이다(기본 `reports/`). 사본 파일 이름의 시각은 Runtime 실행이면 이 컴퓨터의 시간대, `--local` 실행이면 `aws.timezone` 기준이다.

| 종료 코드 | 뜻 |
|-----------|----|
| `0` | 성공(`recall_cli.py`는 저장된 것이 없을 때도 `0`, `found: false`) |
| `1` | 실패. `error`에 이유가 있다 |
| `2` | 입력 거부. `status: "rejected"` |

- `OMNISUMMARY_RESEARCH_*` 설정이 없으면 `--local`이 아닌 호출은 모두 1로 끝난다. `research_cli.py`의 입력 오류만 예외다.
- `research_cli.py`는 Runtime을 부르기 전에 인자(모르는 플래그, 빈 주제)를 검사한다. `recall_cli.py`는 인자를 그대로 넘기므로 인자 오류(모르는 플래그, 잘못된 날짜)는 Runtime이나 `--local` 실행이 알려 준다.

**`research_cli.py` 결과**

| 필드 | 내용 |
|------|------|
| `status` | `succeeded`, `failed`, `rejected` 중 하나 |
| `topic`, `title` | 받은 주제와 리포트 제목 |
| `markdown`, `markdown_path` | 리포트(본문에 출처를 단 한국어 Markdown)와 로컬 사본 경로 |
| `sources` | 리포트가 인용한 모든 URL |
| `images` | 인용한 페이지에서 붙인 이미지(`image_url`, `source_url`, `content_type`) |
| `threads` | `--publish`가 없으면 `null`. 있으면 `published`, `partial`, `posts_delivered`, `posts_rendered`, `dropped`, `trimmed`(미리보기는 `preview`, `posts`, `with_image`가 더 붙는다) |
| `model`, `stop_reason` | 리서치 모델 ID와 에이전트 루프가 끝난 이유 |
| `usage` | 토큰 수, `usd`, 에이전트 `cycles`, 도구별 `tool_calls`, `refused_hosts` |
| `warnings`, `error` | 치명적이지 않은 알림, 실패 이유(없으면 `null`) |

**`recall_cli.py` 결과**

| 필드 | 내용 |
|------|------|
| `status`, `kind`, `error` | 항상. `kind`는 `digest` 또는 `trends` |
| `date`, `found`, `lead`, `stories` | `digest`만. 기사마다 `title`, `url`, `body`, `implication`, `evidence`, `evidence_url` |
| `trends` | `trends`만. 항목마다 `title`, `first_seen`, `last_seen`, `latest` |

**게시 규칙**

- `--publish threads` 없이는 아무것도 올리지 않는다.
- 스레드를 공개하기 전에 에이전트의 `deliver_report` 도구가 세 가지를 검사한다. 하나라도 걸리면 고쳐 쓰도록 돌려보낸다.
  - 인용한 URL이 모두 도구 호출 결과에서 나왔는가
  - 별도 모델이 보기에 출처와 어긋나거나 출처가 뒷받침하지 않는 주장이 없는가(이 검사 자체가 실패하면 로그에 경고를 남기고 게시한다)
  - Threads 한도 안에 드는가
- 실행 한 번은 `agent.research_max_seconds`(기본 780초, Runtime의 동기 요청 한도 15분보다 짧다)에서 멈춘다. 스레드는 끝까지 올릴 시간이 남아 있을 때만 게시를 시작한다.

> **답을 받지 못한 `--publish threads` 호출은 절대 다시 돌리지 않는다.**
> - Runtime이 시간 초과로 끝나거나, 연결이 끊기거나, 424·408·5xx로 답하면 실행이 아직 끝나는 중이라 스레드가 올라갈 수 있다.
> - `error`가 그렇게 알리고 리포트가 남을 상태 버킷 위치를 알려 준다.
> - Threads 계정을 먼저 확인한다. 다시 돌리거나 `--local`로 돌리면 같은 스레드가 두 번 올라간다.
> - 리콜 호출은 다시 해도 안전하다.

**에이전트**는 Claude Opus 5.6으로 도는 [Strands](https://strandsagents.com/) 에이전트다.
- 도구: `web_search`, `community_search`(Reddit, X, HN, Substack), `search_papers`(OpenAlex), `read_url`, `recall_trends`, `recall_digest`, `attach_image`, `deliver_report`.
- 투자판은 `market_quote`, `analyst_ratings`, `search_reports`를 더 쓴다.

## AWS 배포

- CDK 스택 세 개(`<project_name>-<stage>-foundation`, `-application`, `-research`)를 `aws.region`(기본 `ap-northeast-2`)에 배포한다. 이름은 `aws.project_name`과 `aws.stage`에서 온다.
- `config.yaml` 옆의 `config/<판>.yaml`(템플릿 제외)마다 그 판의 Lambda가 따로 생긴다.

### 첫 배포

시작하기 전에:

- `config/config.yaml`과 `.env`의 `ALERT_EMAIL`이 필요하다.
- 이미지에 `config/*.yaml`이 그대로 들어간다. 나중에 설정을 고치면 다시 배포해야 반영된다.
- **`aws.state_bucket_name`은 지금 정하고 이후로 바꾸지 않는다.**
  - 비워 두면 계정과 리전마다 겹치지 않는 `<project_name>-<stage>-state-<account-id>-<region>`이 된다.
  - 로컬 X/YouTube 동기화를 쓰면 이름이 필요하니 그래도 직접 적는다.
  - 스택이 이미 쓰는 이름(출력 `StateBucket`)을 적어 넣는 것은 바꾸는 것이 아니다.
- CDK는 전역 `cdk`가 아니라 저장소가 고정한 CLI(`npx cdk`)를 쓴다.
- ECR 저장소를 foundation 스택이 갖고 있으므로 이 스택을 먼저 배포한다.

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

배포한 뒤에:

1. AWS가 `ALERT_EMAIL`로 보내는 SNS 구독 확인 메일을 승인한다. 승인하기 전에는 알림이 오지 않는다.
2. 리서치 스택의 출력 `ResearchRuntimeArn`, `ResearchTokenUrl`, `ResearchClientId`, `ResearchScope`로 리서치 클라이언트의 `.env` 값을 채운다.
3. Cognito 앱 클라이언트 시크릿은 `aws cognito-idp describe-user-pool-client`(사용자 풀은 `ResearchUserPoolId`)로 읽어, 화면에 출력하지 말고 `.env`에 바로 쓴다.
4. 짧은 주제로 `research_cli.py "<주제>"`를 돌린다. `"status": "succeeded"`가 나오면 끝이다.

정확한 명령은 [docs/operations.md](docs/operations.md)에 있다.

### 이후 배포

```bash
scripts/release.sh
```

푸시해서 CI를 통과한 `main`의 HEAD를 빌드, 검사, 푸시, 배포한다.

- 작업 트리가 깨끗하지 않거나, HEAD가 `origin/main`이 아니거나, 그 커밋의 GitHub Actions `CI` 실행이 성공하지 않았으면 거부한다.
- 클론의 `origin`을 `gh run list -R [HOST/]OWNER/REPO`로 확인하고 GitHub Enterprise 호스트도 그대로 쓰므로, 포크에서도 동작한다(GitHub Actions를 켜 둔다).
- 계정과 리전은 셸의 `AWS_PROFILE`이 아니라 설정의 `aws.profile`과 `aws.region`에서 가져오고, `aws.profile`이 비어 있으면 멈춘다.

이전 버전으로 운영하던 배포를 올릴 때는 먼저 옛 상태 버킷 이름을 고정하고 페르소나 키를 운영 설정으로 옮긴다([operations.md](docs/operations.md#이전-버전에서-올릴-때만-상태-버킷-이름-고정)).

### 만들어지는 리소스

| 리소스 | 용도 |
|--------|------|
| Lambda: 다이제스트(판마다) | 판의 EventBridge 일정에 따라 수집, 랭킹, 작성 |
| Lambda: 비주얼(판마다) | 만화를 그리고(글만 올리는 판은 제외) Threads에 게시. AWS에서 유일한 게시 경로 |
| Lambda: 토큰 갱신 | Threads 토큰을 매주 갱신 |
| AgentCore Memory | 날짜마다 다이제스트 스냅샷 하나 |
| AgentCore Runtime, Cognito 사용자 풀과 앱 클라이언트 | 딥 리서치 에이전트와 클라이언트 자격 증명 로그인 |
| S3, SSM Parameter Store, SQS, SNS, CloudWatch, ECR | 상태, 비밀값, 실패 대기열, 이메일 알림과 알람, 이미지 |
| AWS Budgets, Cost Anomaly Detection | `aws.monthly_budget_usd`가 0보다 클 때만 |

- 모든 Lambda는 `retry_attempts=0`으로 돈다. Threads에는 멱등성 키가 없어 재시도하면 두 번 게시될 수 있다.
- 비용은 호출마다 `usd=` 로그 한 줄로 남는다. `uv run python scripts/cost_report.py --days 7 [--by stage]`가 배포된 로그에서 합산한다.

> **SSM 비밀값 파라미터의 템플릿 속성은 추가하거나 바꾸지 않는다.** CloudFormation이 실제 비밀값 위에 자리표시자를 다시 써 버린다.

### 직접 운영할 때 확인할 것

- **Bedrock 모델 접근.** `models:`에 적은 모델을 모두 `aws.bedrock_region`에서 쓸 수 있게 해 둔다.
- **리전.** `aws.region`에서 AgentCore Memory와 Runtime을 쓸 수 있어야 한다. [리전별 AWS 서비스](https://aws.amazon.com/about-aws/global-infrastructure/regional-product-services/) 목록과 Bedrock AgentCore 문서로 확인한다.
- **예산.** Billing 콘솔에서 `Project` 비용 할당 태그를 활성화한다. 그러지 않으면 이 태그로 거르는 예산과 이상 탐지가 $0만 본다.
- **동기화 사용자.** `aws.s3_sync_user`는 이미 있는 IAM 사용자여야 한다. `S3_SYNC_*` 키를 쓴다면 배포 전에 사용자와 액세스 키를 먼저 만든다.
- **arm64 이미지.** amd64 Linux 호스트에서 리서치 이미지를 빌드하려면 QEMU와 binfmt가 필요하다(`docker run --privileged --rm tonistiigi/binfmt --install arm64`). Docker Desktop에는 들어 있다.
- **포크의 CI.**
  - arm64 작업은 GitHub이 호스팅하는 `ubuntu-24.04-arm` 러너에서 돈다. 비공개 저장소에서는 못 쓸 수 있고, `CI`가 성공하지 않으면 `scripts/release.sh`가 배포를 거부한다.
  - 조직 저장소에서는 `gitleaks-action`에 `GITLEAKS_LICENSE` 시크릿이 필요할 수 있다.
- **배포되는 판.** `scripts/deploy.py`는 로컬의 `config/<판>.yaml` 가운데 `edition`을 적은 파일(`config.yaml`과 템플릿 제외)을 모두 자체 일정의 판으로 배포한다. 시험용 사본은 배포 전에 지운다.
- **언어.** 출력은 의도적으로 한국어다. 프롬프트, 문체 규칙, 렌더러가 한국어 독자에 맞춰져 있고 다른 언어는 범위 밖이다.
- **User-Agent.** 서버에서 외부 페이지와 피드를 가져올 때 `shared/constants.py`의 `BROWSER_USER_AGENT`를 보낸다. 그곳에서 바꿀 수 있다.
- **수집 정책.**
  - 투자판 템플릿은 본인의 로그인 세션 쿠키로 X를 읽고, robots.txt나 이용약관이 자동 수집이나 AI 활용을 제한할 수 있는 국내 언론도 수집한다. AI/ML판 템플릿은 X와 피드 목록을 비워 두었다.
  - 이는 원래 운영자의 판단이지 코드가 요구하는 조건이 아니다([design.md의 수집 원칙](docs/design.md#수집-원칙)). 자신의 계정과 관할 법령에 비추어 검토하고, 받아들이지 않는 소스는 뺀다.

## X와 YouTube의 로컬 동기화

X(RSSHub 경유)와 YouTube 자막은 데이터센터 IP를 막는다. 그래서 가정용 회선의 컴퓨터가 다이제스트 실행 직전에 모아 상태 버킷에 올려 둔다.

- `scripts/sync_all_to_s3.sh`가 두 동기화를 돌린다. `collectors.rsshub.base_url`이 응답하지 않으면 RSSHub 컨테이너(이름은 `RSSHUB_CONTAINER`, 기본 `rsshub`)를 띄운다.
- `aws.state_bucket_name`이 설정돼 있어야 한다.
- **자격 증명은 이 순서로 쓴다.**
  1. `S3_SYNC_*` 키(스택이 권한을 주도록 `aws.s3_sync_user`에 그 IAM 사용자 이름을 넣는다)
  2. `aws.profile`
  3. `AWS_PROFILE` 같은 환경의 자격 증명

```bash
mkdir -p /path/to/omnisummary/logs
crontab -e
# These times assume the machine runs in Asia/Seoul; convert them otherwise
# 30 minutes before the 19:00 KST AI/ML digest
30 18 * * * AWS_PROFILE=<profile> /path/to/omnisummary/scripts/sync_all_to_s3.sh >> /path/to/omnisummary/logs/sync.log 2>&1
# The investing edition (07:00 KST run)
30 6 * * * OMNISUMMARY_EDITION=invest AWS_PROFILE=<profile> /path/to/omnisummary/scripts/sync_all_to_s3.sh >> /path/to/omnisummary/logs/sync.log 2>&1
```

- 소스 하나만: `uv run python scripts/sync_to_s3.py rsshub`(또는 `youtube`).
- 올려 둔 파일이 `park_max_age_hours`(기본 12)보다 오래되면 `STALE`로 보고한다. cron이 멈췄는데 정상으로 보이는 일은 없다.

## 개발

```bash
make install       # 개발 의존성과 pre-commit 훅
make -j check      # CI가 보는 검사: 잠금 파일, ruff, mypy, 의존 방향, 커버리지 테스트(네트워크·AWS·비밀값 없이)
make e2e           # 하루 전체 테스트만: 판마다 실제 핸들러를 가짜 네트워크와 모델로 돌린다
make lock          # pyproject.toml의 의존성을 고친 뒤
make synth         # 오프라인 CDK synth(처음 한 번 `npm ci`)
```

CI와 Dockerfile이 uv 0.13.15를 고정하고 `make lock`도 그 버전을 쓴다. 다른 버전의 uv로 만들면 잠금 파일의 revision이 바뀌어 CI가 거부할 수 있다.

코드는 포트와 어댑터 구조다. 의존성은 안쪽으로만 향하고 CI가 이를 검사한다.

```
entrypoints/    Lambda handlers and CLI runs; bootstrap.py builds the adapters
adapters/       Bedrock, Threads, OpenAI images, S3 and AgentCore stores, collectors, research agent
application/    Use cases, ports (ports.py), prompts
domain/         Models, URL dedup, Threads post rendering, the digest snapshot
shared/         Config, constants, logger, pure helpers
infrastructure/ CDK stacks
scripts/        Deploy, secrets, sync, cost report, samplers, eval harness
```

## 문서

- [docs/operations.md](docs/operations.md): 운영 가이드. 하루 일정, 알림마다 뜻, 실패한 날을 저장된 스냅샷으로 다시 올리는 방법, 배포와 되돌리기, 하지 말 것.
- [docs/design.md](docs/design.md): 줄 단위 설계 레퍼런스.
- [docs/decisions.md](docs/decisions.md): 측정으로 내린 결정과 그 실험.

## 라이선스

[MIT License](LICENSE)
