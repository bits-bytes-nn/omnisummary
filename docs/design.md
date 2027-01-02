# OmniSummary — 설계 문서

> OmniSummary의 현재 구조와 규칙, 그리고 규칙마다 한 줄 이유를 담는 레퍼런스다.
>
> - 설치와 배포는 [README](../README.ko.md), 장애 대응과 배포 절차는 [운영 문서](operations.md)에 있다.
> - 규칙의 근거가 된 측정(비교한 안, 점수, 반영하지 않은 안)은 날짜와 함께 [결정 기록](decisions.md)에 있고, 코드 변경 이력은 git에 있다.
>
> 단순한 코드가 기본값인 곳에서 복잡한 쪽을 골랐다면 이유를 함께 적었다. 이유 없이 코드만 보면 과한 장치로 읽혀 선의로
> 되돌리기 쉽다.
>
> 이 문서의 용어는 다음과 같다.
>
> - "운영자"는 배포를 운영하는 사람이다.
> - "운영자 결정"은 측정이 아니라 이 저장소의 원래 운영자가 자기 배포를 위해 내린 판단이고, 포크해 운영하는 사람은 다르게 정할 수 있다.
> - "템플릿"은 추적되는 `config/<판>-template.yaml`, "원래 운영 배포"는 원래 운영자의 gitignore된 설정이다.

## 목차

| 절 | 내용 |
|----|------|
| [1. 개요](#1-개요) | 두 개의 실행 경로와 전체 흐름 |
| [2. 저장소 구조](#2-저장소-구조) | 포트와 어댑터 계층, 디렉터리별 책임, 경계 검사 |
| [3. 설정](#3-설정) | 판(edition), `config.yaml` 전체 필드와 시크릿 |
| [수집 원칙](#수집-원칙) | 접근 통제, 페이지별 유료 확인, 정책 신호 |
| [4. 수집기](#4-수집기) | 일곱 소스, S3 park 파일, 실패 신호 |
| [5. 파이프라인](#5-파이프라인) | 집계에서 랭킹, 다이제스트, 렌더링, 비주얼, Threads까지 |
| [6. LLM 팩토리](#6-llm-팩토리-adaptersbedrockpy) | 모델 구성, 비용 귀속, 토큰 카운트, 프롬프트 캐싱 |
| [7. 메모리](#7-메모리-세-개의-분리된-저장소) | 트렌드, 다이제스트 스냅샷, cross-day dedup |
| [8. 헬스 체크와 알림](#8-헬스-체크와-알림) | 소스 분류, SNS 알림, 메트릭 |
| [9. 딥 리서치 에이전트](#9-딥-리서치-에이전트) | Strands 에이전트, 도구 8개(투자판 11개), AgentCore Runtime과 클라이언트 CLI |
| [10. 시각화 생성기](#10-시각화-생성기) | 자유형 시놉시스에서 이미지까지 |
| [11. 인프라](#11-인프라cdk) | CDK 세 스택(foundation, application, research) |
| [12. 관측성](#12-관측성) | 로깅과 알람 |
| [13. 테스트와 CI/CD](#13-테스트와-cicd) | 게이트, 그리고 그 게이트가 잡는 것 |
| [14. 주요 명령어](#14-주요-명령어) | 로컬과 배포 커맨드 |
| [결정 기록](decisions.md) | 날짜별 측정과 결정, 반영하지 않은 안 |

## 1. 개요

OmniSummary는 능동형(proactive) 다이제스트 시스템이다. 물어봐야 답하는 도구가 아니라 정해진 시각에 스스로 읽을 거리를
만들어 Threads에 올린다. 그래서 설계의 상당 부분이 아무도 보고 있지 않을 때 조용히 실패하지 않는 데 쓰인다.

같은 코드가 여러 판(edition)을 돌린다. AI/ML 일간판, 투자 일간판, 주간 AWS AI/ML판이다([§3](#3-설정)).

실행 경로는 서로 독립된 두 개다.

**스케줄 다이제스트.** EventBridge 크론이 판의 다이제스트 Lambda를 깨운다.

- 소스(RSS, Reddit, YouTube, 웹 검색, X. 투자판은 네이버 증권 리서치, 주간 AWS판은 AWS What's New)에서 콘텐츠를 모아 중복을 제거한다.
- LLM이 후보 풀을 고른 다음 에디터 LLM이 한국어 다이제스트를 구조화된 `DigestContent`로 쓴다.
- 그날의 스냅샷은 Bedrock AgentCore Memory에, 나머지 상태는 S3에 두고, 소스 헬스는 SNS 이메일로 알린다.
- 게시는 **데일리 비주얼 Lambda**가 한다. Threads 게시물은 만화 이미지 root와 스토리 reply 체인이 한 세트라서, 이미지를 만든 쪽이
  텍스트까지 함께 보낸다.

**딥 리서치.** Strands 에이전트가 Bedrock AgentCore Runtime에서 돈다.

- `research_cli.py`는 Cognito 클라이언트 자격증명으로 그 Runtime을 부르는 얇은 클라이언트다(`--local`은 같은 실행을 그 프로세스에서 한다).
- 자유형 토픽에 대해 웹과 논문과 커뮤니티를 조사한 출처 표기 한국어 리포트를 JSON 한 개로 stdout에 낸다.
- 터미널에서 직접 부르거나, 에이전트 도구나 스킬이 이 JSON CLI를 감싸 부른다([§9.1](#91-cli-계약-research_clipy과-호출-방식)).
- Threads 게시는 `--publish threads`를 줄 때만 한다.
- 다이제스트와 분리된 독립 리서치라 다이제스트가 다룬 항목에 묶이지 않는다.
- `recall_cli.py`는 그날 다이제스트가 다룬 것과 추적 중인 트렌드를 모델 호출 없이 되읽고, 이 읽기도 같은 Runtime을 거친다.

```
[EventBridge 크론] → [다이제스트 Lambda (Docker)]
   → 수집기 (RSS, Reddit, YouTube, WebSearch, X via RSSHub/S3; 투자판 NaverResearch, 주간 AWS판 AWS What's New)
   → 집계기 (URL + 제목 중복 제거)
   → 랭커 (AI판 Claude Opus 5.5, 그 밖은 Sonnet 5.5, 소스 슬롯과 origin 상한으로 후보 풀 구성)
   → 다이제스트 생성기 (Claude Sonnet 5.5, 후보 풀에서 가장 강한 top_n개를 골라 한국어 DigestContent 작성)
   → 근거 시사점 (evidence_remarks: 기사마다 Tavily + OpenAlex로 이론·연구·사례·데이터를 찾아 implication만 다시 쓰고, 그라운딩이 함께 검사)
   → 트렌드 트래커 (작성된 기사로 구조화 trends.json 갱신, dry run에서는 건너뜀)
   → AgentCore Memory (다이제스트 스냅샷)
   → 데일리 비주얼 Lambda 비동기 트리거
        └→ 한글 만화 (gpt-image-2.5-sunburst) + Threads root/reply 체인 게시 (enable_threads_post)
   → 소스 상태가 바뀔 때만 SNS 알림(FAILED, STALE, DEGRADED, alert_on_empty 소스의 EMPTY가 새로 생기거나 회복될 때, 주 1회 미해결 요약)

[에이전트 도구 / 터미널] → research_cli.py · recall_cli.py (Cognito 클라이언트 자격증명 토큰, HTTPS; --local은 이 프로세스에서)
   → [AgentCore Runtime, Dockerfile target research] → Strands 딥 리서치 에이전트 (Claude Opus 5.5)
   → 도구: web_search, community_search, search_papers, read_url, recall_trends, recall_digest,
     attach_image, deliver_report (투자판은 market_quote, analyst_ratings, search_reports 추가)
   → Markdown 리포트를 JSON으로 stdout에 반환, --publish threads일 때만 Threads 게시
```

파이프라인 개념도(수집에서 랭킹, 다이제스트, 전달까지):

![How the digest works](diagrams/concept-pipeline.png)

아키텍처(스케줄 다이제스트와 딥 리서치, 두 경로):

![AWS architecture](diagrams/architecture.png)

## 2. 저장소 구조

코드는 포트와 어댑터(헥사고날) 구조다. 의존은 안쪽으로만 향한다.

```
entrypoints  →  adapters  →  application  →  domain  →  shared
(조립, 진입)    (외부 시스템)   (유스케이스, 포트)  (순수 규칙)   (설정, 상수, 로거)
```

| 경로 | 책임 |
|------|------|
| `entrypoints/` | 조립 지점 `bootstrap.py`와 Lambda 핸들러 세 개, 배포 환경을 아는 코드, 리서치 진입점 |
| `adapters/` | 포트 구현 |
| `application/` | 포트 정의(`ports.py`)와 유스케이스 |
| `domain/` | 외부 의존이 없는 규칙 |
| `shared/` | 공통 커널 |
| `main.py` | 다이제스트 로컬 CLI. 어댑터는 `bootstrap`에서 받고, 저장한 뒤 `publish_inline`으로 그 자리에서 게시한다 |
| `research_cli.py` | 딥 리서치 클라이언트. AgentCore Runtime을 `.env`의 클라이언트 자격증명으로 부르고(`--local`은 이 프로세스에서 실행) JSON 한 개를 stdout에 쓴다 |
| `recall_cli.py` | 다이제스트 메모리 조회 CLI(`digest [DATE]`, `trends`). 모델 호출 없는 무료 읽기 전용이고 JSON 한 개를 쓴다 |
| `infrastructure/` | CDK `foundation_stack`, `application_stack`, `research_stack`(AgentCore Runtime, Cognito 앱 클라이언트, 역할), 다른 스택이 기반 스택 리소스를 찾는 `foundation_refs.py`, 스택 태그(`tagging.py`) |
| `scripts/` | 배포, 동기화, 샘플 생성, 비용 조회, 평가 스크립트 |

- `entrypoints/`
  - 조립 지점 `bootstrap.py`는 어댑터를 만들어 유스케이스에 넘긴다. 언어 모델, 상태 저장소, AgentCore Memory, 수집기 레지스트리,
    Threads, 이미지 렌더러, 리서치 포트다.
  - Lambda 핸들러는 `digest_handler`, 다이제스트 Lambda가 비동기로 부르는 `visual_handler`, `threads_refresh_handler`다.
  - 알림 문구와 재게시 명령처럼 배포 환경을 아는 코드도 여기 있다.
  - `invocation.py`는 이벤트 페이로드와 남은 실행 시간(`remaining_deadline`)을 읽는다.
  - `image_check.py`는 빌드한 이미지에서 핸들러 import와 설정 검사를 한다(CI와 `release.sh`가 같은 것을 돌린다).
  - 리서치 쪽은 CLI 계약(`research_contract.py`: 인자, 결과 모양, 종료 코드), 실행(`research_run.py`), Runtime 컨테이너 서버
    (`research_runtime.py`), 되읽기(`recall_run.py`)다.
- `adapters/`
  - Bedrock(`bedrock.py`: 단계별 모델을 만드는 팩토리, 모델 플래그는 `shared/models.py`)
  - AWS 세션과 SSM 비밀값(`aws.py`), S3·로컬 상태 저장소(`state_store.py`), AgentCore Memory(`memory.py`), SNS 알림(`alerts.py`),
    EMF 메트릭(`metrics.py`)
  - Threads API와 `ThreadsGateway`(`threads.py`), OpenAI 이미지(`openai_images.py`), Tavily·OpenAlex(`research_backends.py`)와 OG 이미지(`og_image.py`)
  - AWS Knowledge MCP와 Bedrock 목록으로 리전 제공 현황을 읽는 `aws_knowledge.py`, 리서치 Runtime 클라이언트(`agentcore_runtime.py`)
  - 수집기(`collectors/`: `BaseCollector`, 공유 park 파일 로더, RSS·Reddit·RSSHub·YouTube·WebSearch·NaverResearch·AWSWhatsNew)
  - Strands 리서치 에이전트(`research_agent.py`)와 그 도구(`research_tools.py`). 도구 파일에는 모델이 읽는 시그니처와 docstring만 있고
    규칙은 `application/research.py`에 있다.
- `application/`
  - 포트 정의(`ports.py`)는 `LanguageModels`, `ImageRenderer`, `ThreadsPublisher`, `StateStore`, `MemoryStore`, `ContentSource`,
    `ResearchSources`, `AvailabilityFacts`다.
  - 다이제스트 흐름(`digest_pipeline.py`: `run_collectors_with_health`, `run_pipeline`, `persist_digest`, `publish_inline`, `already_published`,
    `resolve_digest_window`)
  - `ContentRanker`, `DigestGenerator`, `TrendTracker`, `DailyVisualMaker`와 `VisualGenerator`, `DigestPublisher`
  - 리서치 실행 규칙(`research.py`: 인용 검사, 사실 확인, 전달), 원장(`history.py`), 근거 시사점 검색(`evidence.py`), 리전·언어 제공
    사실(`availability.py`), 예약 실행 감시(`run_health.py`)
  - 프롬프트(`prompts/`): 프롬프트 클래스와, 판마다 다르지 않은 공유 문구 `rules.py`의 `KOREAN_STYLE_RULES`·`DIGEST_LANGUAGE_RULES`·만화
    화풍과 가드레일·화자 시트
- `domain/`: 모델(`models.py`), URL 정규화와 중복 제거(`aggregator.py`), 포맷(`formatting.py`), Threads 게시물 렌더링(`renderers.py`),
  알림을 보낼지 정하는 상태 전이(`alerting.py`), 다이제스트 스냅샷(`digest_snapshot.py`의 값 객체 `DigestSnapshot`)
- `shared/`: config(판마다 정하는 값), constants, 모델 단계와 내장 모델 플래그·가격(`models.py`), logger, CDK와 코드가 함께 쓰는 이름
  (`naming.py`), 순수 헬퍼(`utils.py`: 재시도, LLM JSON 파싱)
- `recall_cli.py`
  - 종료 코드는 0/1/2다. `failed`는 저장소를 못 읽었다는 뜻, `found: false`는 저장된 것이 없다는 뜻이다.
  - 잘못된 인자도 `status: "rejected"` JSON과 종료 코드 2로 돌려준다. argparse 기본 동작은 stdout을 비운 채 stderr에 사용법을 찍어
    JSON 한 개라는 계약을 깨기 때문이고, 같은 이유로 `-h`가 없다.
- `scripts/`
  - `release.sh`(배포, [운영 문서](operations.md#배포)), `deploy.py`, `put_secrets.py`, `put_inference_profiles.py`, `ci_synth.py`
  - `sync_to_s3.py <rsshub|youtube>`, `sync_all_to_s3.sh`(두 소스를 차례로 sync한다)
  - `sample_digest.py <out_path> [cache_path]`: `run_pipeline(dry_run=True)`로 오늘 실행과 같은 프롬프트를 만들어 다이제스트를 파일로
    쓴다. 게시하지 않는다.
  - `sample_visual_brief.py <날짜> <out_dir> [--render] [--recent-comics FILE]`: 저장된 스냅샷으로 그날 만화의 플랜과 브리프를 쓰고,
    `--render`면 그린다. 게시하지 않는다.
  - `cost_report.py`: 배포된 로그로 일별·단계별 비용, 읽기 전용
  - `eval_harness.py`: 저장된 날로 블라인드 양순서 판정
  - `web_ab.py`: 웹 검색 knob의 라이브 A/B, 게시하지 않는다

**경계는 CI가 검사한다.** `uv run lint-imports`가 pyproject의 `[tool.importlinter]` 계약 세 개를 본다.

- 계층은 위 순서로만 import할 수 있다.
- `application`·`domain`·`shared`는 외부 시스템의 클라이언트(boto3, botocore, httpx, openai, strands, tavily, feedparser, bs4,
  langchain_aws, youtube_transcript_api)를 직접이든 다른 모듈을 거쳐서든 import하지 않는다.
- `domain`과 `shared`는 LangChain도 모른다.
- `application`은 LCEL 체인을 쓰므로 `langchain_core`만 허용한다(프롬프트와 파서, `BaseChatModel` 타입).

**테스트는 가짜 구현을 넘긴다.**

- 유스케이스가 어댑터를 생성자나 인자로 받으니, 테스트는 실제 클라이언트를 patch하지 않고 `tests/fakes.py`의 `FakeThreads`,
  `FakeRenderer`, `FakeSources`, `MemoryStateStore`를 넘긴다.
- 리서치 실행은 `DeliveryContext.ports`(`ResearchPorts`)가 비어 있으면 아무 데도 닿지 않는다.
- conftest는 그래도 남는 경로를 막는다(`boto3.Session`, `boto3.client`, SSM 클라이언트, Threads 회신 확인, 누출되는 환경 변수, 그리고
  모든 소켓 연결과 이름 해석).

**바뀌는 곳은 bootstrap 한 곳이다.**

- 저장소나 게시처, 모델 공급자를 바꾸면 `entrypoints/bootstrap.py`와 새 어댑터만 고친다.
- 새 외부 의존은 `application/ports.py`의 포트, 어댑터, `bootstrap.py` 한 줄로 들어온다. 유스케이스는 포트만 안다.
- 로컬 실행과 Lambda의 차이(인라인 게시와 visual Lambda 호출)도 진입점이 가른다. `run_pipeline`은 자기가 어디서 도는지 묻지 않는다.

## 3. 설정

`Config.load()`가 `config/config.yaml`을 읽어 `shared/config.py`의 Pydantic 모델로 만든다.

**판(edition).** 판이 갖는 것은 설정 파일 하나다.

- `OMNISUMMARY_EDITION=invest`(리서치 CLI는 `--edition invest`)이면 `config/invest.yaml`을 읽고, 그 파일의 `edition` 값이 다르면 거부한다.
- 판마다 다른 것은 다음과 같다.
  - 분야(`pipeline.domain`, 프롬프트가 "AI/ML" 대신 읽는다)
  - 독자 설명
  - 랭킹 기준(`pipeline.ranking_criteria`)
  - 판의 규칙(`pipeline.domain_rules`, 리서치 프롬프트와 에디터의 목소리 지침이 함께 읽고 AI/ML판은 비어 있다)
  - 소스
  - 고지 문구(`pipeline.threads_footer`, 코드가 첫 글과 리서치 마지막 게시물에 붙이고 자르지 않는다)
  - 상태 위치
- 상태는 판마다 따로 둔다.
  - S3는 그 판의 `aws.s3_prefix` 아래에 쓴다. AI판 접두사 아래의 하위 접두사여야 하고 `deploy.py`가 확인한다.
  - AgentCore 세션은 `digest-<판>-<날짜>`에 쓴다.
  - AI/ML판은 자기 `aws.s3_prefix`와 판 이름 없는 `digest-<날짜>` 세션을 쓴다.
- `scripts/deploy.py`는 `edition`을 선언한 로컬 `config/<판>.yaml`마다 다이제스트와 비주얼 Lambda 한 쌍(`<project>-<stage>-<판>-digest`/`-visual`),
  규칙, 빈 다이제스트 알람을 만든다. 판이 없으면 합성된 템플릿은 판 도입 전과 같다.
- EMF 레코드에는 기본판이 아닐 때 `Edition` 차원이 붙어 판끼리 알람을 가리지 않는다.
- 모든 판은 같은 Threads 계정에 올라간다.

**투자판**(`config/invest-template.yaml`)은 07:00 KST(22:00 UTC)에 돌고, 수집 창은 직전 아침 실행까지 닿도록 42시간(48 - 7)이다.

- 리서치 에이전트는 다음 도구를 더 갖는다. 시세는 인용 가능한 출처로 기록되어 사실 확인이 숫자를 대조한다.
  - `market_quote`: Yahoo 차트 종가, 기간별 고점과 저점, 국내·미국 주식, 지수, 환율, 가상화폐
  - `analyst_ratings`: Yahoo의 애널리스트 컨센서스와 최근 90일 증권사별 의견·목표가 변경, 날짜 포함. 국내 종목은 컨센서스만
  - `search_reports`: robots.txt가 수집을 허용하는 운용사·리서치·뉴스 도메인
- `domain_rules`에 따라 특정 종목의 매수·매도 판단과 자체 목표가를 쓰지 않고, 애널리스트 의견은 누구의 것인지 날짜와 함께 밝힌다.
- 국내 증권사 리포트는 네이버 증권 리서치 수집기로 들어온다([§4.4](#44-네이버-증권-리서치-naver_researchpy)). 한경 컨센서스와 NH
  리서치는 수집하지 않는다([결정 기록](decisions.md#2026-11-0111-07-네이버-증권-리서치)).
- 소스는 다음과 같다. 정확한 목록은 템플릿이 정본이다.
  - 네이버 증권 리서치, 국내 통신사와 매체의 섹션 피드, 중앙은행 보도자료와 연설, 가상자산 매체
  - 국내 부동산(섹션 피드와 매체를 좁힌 웹 검색), 본문을 피드에 싣는 실명 경제학자·분석가의 블로그
  - Reddit, X 계정(Reuters와 WSJ는 X로만 들어온다), YouTube 채널
  - 국내 시장·미국 시장·국내 부동산·가상자산·IB 리서치 웹 검색 묶음
- 미국 투자의견 변경을 담은 공개 피드는 없어 국내 매체의 해외주식 섹션과 리서치 도구 `analyst_ratings`가 대신하고, 공매도 잔고는
  로그인 없는 출처가 없다. 넣고 뺀 소스와 이유는 [결정 기록](decisions.md#2026-11-0111-02-투자판-소스-구성과-재검토)에 있다.
- 랭킹 기준은 시장 신호(가격·수급·포지션·실적·금리·환율이 숫자와 함께 움직이고 그것이 돈의 방향에 대해 말하는 것)와 분석(이름 있는
  애널리스트·전략가·투자자의 근거 있는 견해)을 앞에 두고, 가격에 대한 해석이 없는 일반 경제·정책·기업 뉴스를 낮게 둔다. 여러 보유
  종목에 걸치는 거시·정책 뉴스를 우대하면 후보 풀이 경제 신문처럼 된다([결정 기록](decisions.md#2026-11-02-투자판-랭킹-기준-재작성)).

**주간 AWS AI/ML판**(`config/aws-template.yaml`)은 금요일 13:00 KST(04:00 UTC, `digest_cron_weekday: FRI`)에 돌고, 수집 창은
지난 금요일 실행까지 닿도록 180시간(24 × 7 + 24 - 13 = 179, 여유 한 시간)이다. AWS What's New만 읽고
([§4.4a](#44a-aws-whats-new-aws_whats_newpy)) 만화는 그리지 않는다(`pipeline.enable_comic: false`). 글은 단순한 뉴스 전달이다
(운영자 결정, [결정 기록](decisions.md#2026-12-13-aws-판은-단순-뉴스로-운영자-결정)).

- 첫 글 맨 위에 "☁️ AWS AI/ML 새소식 (12/12~12/18)" 같은 제목(`threads_root_title`)이 붙는다.
- 리드는 그 주 출시 전체를 요약하는 한 문장이며 어떤 스토리의 본문도 되풀이하지 않는다(`digest_lead_guidance`).
- 출처 줄 "(AWS What's New)"는 모든 스토리에서 같아 붙이지 않는다(`threads_source_line: false`).
- 해석, 추측, 화자의 의견은 쓰지 않고(`digest_voice_guidance`, `domain_rules`), 끝문장은 없다(`implication_label: ""`).
- 한 주 최대 5건(`top_n`)이고, 카운트다운과 근거 시사점, 고지 문구가 없다.
- 서울 리전 제공 여부와 한국어 지원은 에디터가 쓰기 전에 붙는다(`pipeline.availability`, 아래).

**제공 현황 사실(`pipeline.availability`, `application/availability.py`).** 후보마다 AWS 자신의 목록에서 리전 제공 현황과 언어
지원 사실을 찾아 'AVAILABILITY FACTS' 블록으로 후보 본문 끝에 붙인다.

- 출처는 세 가지다. Tavily 문서 검색을 쓰지 않는 이유는 [결정 기록](decisions.md#2026-12-13-주간-aws-aiml-판)에 있다.
  - 공개 AWS Knowledge MCP 서버(`knowledge-mcp.global.api.aws`, 인증 없음)의 리전 카탈로그 상태(isAvailableIn, isPlannedIn과 출시 분기,
    isBeingPlannedIn, isNotExpandingIn)
  - 그 리전 Bedrock의 ListFoundationModels와 ListInferenceProfiles
  - 문서 검색 상위 두 조각
- 모델 호출 한 번(`availability` 단계)이 후보마다 발표 대상을 AWS 목록의 이름으로 짚는다. 같은 번호의 답이 둘이면 첫 답만 쓴다. 짚는
  것은 다음과 같다.
  - 후보 제목(그대로 되받아 다른 후보에 붙은 답은 버린다)
  - 발표 대상 자체의 리전 카탈로그 항목, 그것이 속한 상위 서비스 항목(따로 둔다)
  - 그 리전 Bedrock 모델 id
  - 언어 지원 문서 검색어와 그 제품이 문서 제목에 쓰이는 이름
- 코드는 목록에 정확히 있는 이름과 id만 남긴다(포함 여부만 보고 비슷한 이름은 받지 않는다).
  - 상위 서비스의 상태는 '상위 서비스의 상태이지 발표된 기능의 상태가 아니다'로 적고, 기능 자체의 항목이 없으면 그 상태는 모른다고 적는다.
  - 문서 조각은 제목에 그 기능(또는 모델)의 이름, 매칭이 기능 이름을 내지 않았으면 제품 이름이 그대로 든 것만 남긴다.
- Bedrock 모델 목록에는 ListFoundationModels에 없고 교차 리전 추론 프로파일로만 닿는 모델도 프로파일의 모델 ARN으로 넣는다.
  - 모델마다 그 리전에서 바로(온디맨드, 리전 안에서) 호출되는지, 교차 리전 프로파일로만 닿는지를 프로파일의 경로 설명과 함께 적는다.
  - 프로파일로만 닿는 모델은 요청이 그 프로파일이 보내는 리전에서 처리되므로 "서울에서 제공"이 아니다.
- 제공 여부는 문서가 아니라 카탈로그와 Bedrock 목록에서만 읽는다. 문서 표는 체크 표시 칸이 빠진다.
- 실패 처리는 다음과 같다.
  - 리전 카탈로그 호출은 429·5xx·연결 오류에 세 번까지 다시 시도하고, 문서 검색은 한 번에 넷까지만 보낸다.
  - 조회가 실패하거나 카탈로그를 끝까지 읽지 못하면 '없다'가 아니라 '이번 실행에서 읽지 못했다'로 적고, 그 단계는 Source Health 알림의
    `availability` 소스로 DEGRADED가 된다.
  - 조회 하나가 실패하면 다른 것만 쓰고, 둘 다 실패하거나 모델 호출이 실패하면 후보는 사실 없이 남는다(로그만, 다이제스트는 실패하지 않는다).
- 에디터는 그 블록을 라벨 없이 본문에 녹여 쓰고(보통 본문의 마지막 문장) 답이 없으면 확인되지 않았다고 쓴다.
  - 한국어 지원은 발표된 기능이 텍스트·음성·문서처럼 사람의 언어를 다룰 때만 쓰고, 그 밖의 기능에서는 언어를 말하지 않는다.
  - "commercial Regions"는 "상용 리전"으로 옮긴다(`domain_rules`의 용어 줄).
  - 그라운딩은 같은 블록과 대조한다.
- 이 단계를 쓰는 판의 Lambda 역할만 `bedrock:ListFoundationModels`를 받는다([§11](#foundation_stack)).

**실리는 것은 랭킹 기준이 정한다.** 에디터는 풀의 점수 상위를 거의 그대로 내보내므로 판의 목표는 랭킹 기준(`pipeline.ranking_criteria`)에
쓴다.

- 코드 기본값은 엔지니어 중심 기준("엔지니어가 일하는 방식을 바꾸는가")이다.
- AI판 템플릿은 연구 중요성, 전문가의 분석과 인사이트, 업계의 결과(무엇을 만들고 사고 투자하고 규제하는지) 순으로 둔다
  ([결정 기록](decisions.md#2026-11-22-ai판-랭킹-기준-연구와-인사이트를-앞에)).
- 투자판은 "돈이 어디로 가는지에 대한 근거 있는 해석"을 앞에 두고, 가격 보도는 움직임의 크기가 아니라 설명하는 것으로 점수를 받는다.
- 새로움 기준은 이미 다룬 이야기라도 전문가가 다이제스트에 없던 추론이나 데이터를 더하면 새 것으로 본다
  ([결정 기록](decisions.md#2026-11-23-ai판-새로움-기준-전문가의-새-추론은-재탕이-아니다운영자-예외)).
- 에디터도 "가장 강한" 이야기를 같은 기준(`{criteria}`)으로 고른다.
- 조용한 날에는 매체·이야기 상한을 실릴 `top_n`만큼만 풀고 버퍼를 채우려 풀지 않는다. 버퍼까지 채우면 대량 발행처가 조용한 날의 풀을
  차지했다([결정 기록](decisions.md#2026-11-03-큐레이션-재검토-실리는-것은-랭킹-기준이-정한다)).

**1차 출처를 우대한다.** 랭킹 기준의 출처 항목은 "애널리스트·전략가·투자자 본인의 리포트·글·공시가 그것을 전하는 기사보다 높다"이다.

- 투자판에만 `pipeline.selection_guidance`가 있다. 에디터가 기사 묶음을 한 세트로 보고, 비슷하면 분석가·하우스·투자자가 시장을 읽은
  글을 사건 보도보다 먼저, 그다음 빠진 이야기를 더하게 한다.
- 비우면 프롬프트가 그대로다. AI판에서는 블라인드 비교에서 졌다.
- 투자판은 원문 두 건도 반드시 싣는다([§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)).
- 근거는 [결정 기록](decisions.md#2026-11-03-1차-출처-우대와-투자판-선택-지침)에 있다.

수집 원칙(접근 통제, 유료 확인, 정책 신호, 소스를 빼는 기준)은 모든 판 공통이고 [수집 원칙](#수집-원칙)에 있다.

**템플릿만 추적된다.** `config/config.yaml`과 `config/<판>.yaml`은 gitignore 대상이고 `config/*-template.yaml`만 추적된다.

- 그래서 CI synth와 인프라 테스트는 `Config.load()`에 기대지 않고 템플릿을 명시적으로 로드한다.
- `config.yaml`이 없으면 `Config.load()`는 경고와 함께 템플릿으로 폴백하고, 둘 다 없을 때만 실패한다.
- AWS 안에서는 폴백하지 않고 실패한다. 템플릿의 자리표시 소스로 거의 모으지 못한 채 얇은 다이제스트를 게시하게 되기 때문이고, 그래서
  이미지는 `config.yaml`이 있는 체크아웃에서 빌드한다.
- 그 폴백으로 synth해서는 운영자가 실제로 배포하는 설정을 증명하지 못한다. 같은 이유로 config 불변식 테스트(모델 레지스트리 동기화,
  코드 기본값과 배포 설정의 일치, orientation 어휘, 전달 토글의 명시성)는 `config/*.yaml` **전체**를 parametrize한다.
- 한 파일에만 걸린 검사는 그 파일이 있는 체크아웃에서만 돈다.

**값의 우선순위와 `extra="forbid"`.** `config.yaml`이 Pydantic 필드 기본값을 재정의한다.

- 단계별 모델의 코드 기본값은 템플릿과 같게 맞춘다([§6](#모델-팩토리) 표).
- 아래 표기는 코드 기본값이며, 템플릿이나 원래 운영 배포가 다르게 두는 값(`item_text_max_tokens`, `max_videos_per_channel` 등)은 따로 적는다.
- 모든 설정 모델은 `extra="forbid"`라서, 코드에서 지운 키가 gitignore된 `config.yaml`에 남아 있으면 `Config.load()`가 실패한다. 필드를
  지우는 변경은 운영자의 `config.yaml`도 함께 고쳐야 한다.

**한 실행은 한 Config를 쓴다.** `Config.load(edition)`은 호출마다 YAML을 다시 읽고 전체를 재검증한다.

- 판을 넘기지 않으면 `OMNISUMMARY_EDITION`을 따르고, CLI의 `--edition`은 환경 변수를 고치지 않고 이 인자로 넘긴다.
- 실행의 Config는 진입점이 한 번 읽어 어댑터에 넘긴다. 리서치 백엔드(`WebResearchSources`), og:image, 고정 URL 수집도 이 Config에서
  한도를 받으므로 한 실행이 두 설정을 읽는 일이 없다.
- `lru_cache(maxsize=1)`로 감싼 `get_config()`는 판과 무관한 `aws` 값만 읽는 `adapters/aws.py`와 `adapters/bedrock.py`, 평가 하네스에 남아 있다.
- 테스트에서는 conftest의 autouse 픽스처가 매 테스트 전후로 캐시를 비운다.

### 3.1 `collectors.*`

각 수집기는 `BaseCollectorConfig`를 상속하고 그 위에 자기 필드를 더한다. 실행마다 바뀌는 값(기준 시각 `reference_time`)은 config에
두지 않고 `bootstrap.collectors`가 수집기 생성자로 넘긴다. config에 두면 실행이 공유 config 객체를 고쳐 써야 한다.

| 그룹 | 필드 | 설명 |
|------|------|------|
| 공통(상속) | `enabled`, `lookback_hours`(기본 30), `request_timeout`, `max_retries`, `retry_backoff_sec`, `park_max_age_hours`(기본 12), `error_rate_threshold`(기본 50.0), `empty_rate_threshold`(기본 없음=비활성) | 활성화 여부, 조회 윈도, 타임아웃, 재시도, S3 park 파일의 나이 예산, DEGRADED 판정 두 갈래 |
| `rss` | `feeds`, `max_concurrency`(기본 5) | RSS 피드 URL 목록과 동시 fetch 상한 |
| `reddit` | `subreddits`, `sort`, `limit` | 서브레딧, 정렬, 서브레딧당 개수 |
| `youtube` | `channels`, `max_videos_per_channel`, `resolve_timeout`, `transcript_timeout`, `transcript_language`, `max_concurrency`, `park_required` | 채널, 영상 수, 자막 관련 설정, 동시 채널 상한, AWS에서 park 파일 부재를 DEGRADED로 볼지([§4.2](#42-s3-park-파일-로더)) |
| `web_search` | `trend_searches`, `max_results_per_query`, `max_refine_queries`, `refine_rules`, `exclude_domains`, `max_concurrency`, `full_text`, `story_queries`, `story_query_rules` | Tavily 검색과 정제 쿼리의 규칙(판마다 다르다) |
| `rsshub` | `base_url`, `accounts`, `max_concurrency` | X 계정(로컬 컨테이너 또는 S3)과 동시 fetch 상한 |
| `aws_whats_new` | `include_tags`, `max_pages`(기본 10, 쪽당 100건), `page_delay_sec` | AWS What's New 공지 중 태그가 맞는 것([§4.4a](#44a-aws-whats-new-aws_whats_newpy)). 기본은 꺼짐이고 주간 AWS판이 켠다 |
| `naver_research` | `categories`(코드 기본 company·industry·invest·economy, 투자판은 debenture를 더한다), `max_pages`(기본 10, 쪽당 50건), `page_delay_sec` | 네이버 증권 리서치의 국내 증권사 리포트([§4.4](#44-네이버-증권-리서치-naver_researchpy)). 기본은 꺼짐이고 투자판이 켠다 |

- 공통(상속)
  - `park_max_age_hours`: 넘기면 항목은 쓰되 헬스를 STALE로 보고한다.
  - `error_rate_threshold`, `empty_rate_threshold`: DEGRADED 판정의 두 갈래로, 입력(피드·계정·채널·쿼리) 실패율과 입력 빈 응답률이다.
    어느 하나만 걸려도 DEGRADED이고 보고만 할 뿐 항목은 그대로 전달한다.
- `web_search`
  - 정제 모델은 `models.stages.query-refine`이다. 정제가 묻는 분야는 `pipeline.domain`을 그대로 쓴다.
  - `full_text`는 페이지 확인을 통과한 결과의 페이지 본문을 붙인다(Tavily extract, 5페이지당 1크레딧).
  - `story_queries`는 다른 소스가 모인 뒤 그 제목에서 그날 주요 사건의 원문·분석을 찾는 쿼리를 그만큼 만든다(`StoryQueryPrompt`).
  - 코드 기본값은 둘 다 꺼짐이고, 켤지는 `scripts/web_ab.py` A/B로 정한다
    ([결정 기록](decisions.md#2026-12-13-웹-검색-재설계-본문으로-랭킹-그날-사건에서-쿼리-ai판-반영)).

**`lookback_hours`는 하루가 아니라 직전 실행까지 닿아야 한다.** cutoff는 다이제스트 날짜의 **끝** 자정에 앵커되는데
(`resolve_digest_window`, [§4.9](#49-동시-실행과-헬스)) cron은 그 자정보다 몇 시간 앞서 수집한다.

- 24로 두면 19:00 KST에 수집이 끝난 뒤 발행된 글은 그날 실행에는 아직 없고 다음 실행의 cutoff보다는 이미 과거라서, 매일 다섯 시간이
  어느 다이제스트에도 실리지 않는다.
- 최소값은 `24 × 실행 간격(일) + 24 - 실행 시각(로컬)`이다(매일 도는 판은 `48 - 실행 시각`, 금요일 13:00 주간판은 179).
  `Config._lookback_reaches_the_previous_run`이 켜진 수집기에 대해 config 로드에서 검증한다(크론 시각이 숫자 하나가 아니면 건너뛴다).
- 같은 이유로 URL 장부의 보존 기간(`published_url_ttl_days`)은 실행 간격보다 길어야 한다(`_url_ledger_outlives_the_gap_between_runs`).
- 넓혀도 같은 기사가 두 번 나가지 않는다. cross-day 중복은 윈도가 아니라 URL 동일성(`PublishedUrlLedger` + 최근 AgentCore 스냅샷)으로
  배제된다.
- 그리고 이 폭이 park 파일의 'stale beats empty' 계약을 실제로 성립시킨다. 24에서는 STALE 파일의 날짜 있는 항목이 전부 cutoff보다
  앞이라 소스가 STALE을 항목 0개로 보고한다.

이 값은 `BaseCollectorConfig`에 `Field(default=30, ge=1)`로 **한 번만** 선언된다.

- 하위 모델이 `lookback_hours: int = 72`로 다시 선언하면 그 재선언이 FieldInfo를 통째로 갈아치워 `ge=1`까지 지우고, 그 소스만 음수
  윈도를 받아들인다.
- 더 넓은 윈도가 필요한 소스는 YAML에 쓴다. 템플릿은 첫 소스에 정의한 YAML 앵커(`&lookback_hours`)를 다른 소스가 alias한다.

**`error_rate_threshold`는 공통 노브다.** RSSHub 전용이 아니라 `BaseCollectorConfig`에 있어 RSS와 YouTube와 web_search도 같은
임계로 DEGRADED를 보고한다. 같은 뜻의 숫자를 두 벌 만들지 않는다.

**`empty_rate_threshold`는 실패율이 못 보는 모양을 잡는다.** 입력 전부가 HTTP 200에 entries 0으로 답하는 경우다(만료된 RSSHub 쿠키,
페이월 200, 아무것도 없는 플레이리스트).

- 이때 실패율은 0이고, 항목을 낸 입력이 하나만 있어도 소스는 OK로 읽힌다.
- 소스마다 성격이 달라서(RSS 블로그는 하루 글이 없는 게 정상이고, X 계정 40개가 모두 조용한 건 세션이 깨진 것이다) 기본값은 비활성이고
  config.yaml에서 소스별로 켠다.

DEGRADED 사유는 덮어쓰지 않고 이어 붙인다. park 파일이 없다는 사유가 뒤에 온 채널 실패 사유에 지워지지 않게 하려는 것이다.
reddit은 서브레딧 전체를 요청 한 번으로 받으니([§4.5](#45-reddit-redditpy)) 실패가 소스 단위로만 일어난다.

**`collectors.alert_on_empty`(기본 `[]`)는 EMPTY가 사건인 소스의 이름 목록이다**(예: `["rss", "web_search"]`).

- 어두워진 소스는 예외도, stale park 파일도, 실패율도 남기지 않아 다른 어떤 신호에도 걸리지 않는다.
- 그렇다고 빈 소스면 무조건 알리면 reddit이나 X처럼 조용한 날이 정상인 소스가 매일 페이징하고, 사람은 곧 알림을 무시한다. 그래서
  명시적 opt-in 목록이고, 비어 있으면 EMPTY로는 알리지 않는다.
- 이름은 `shared/constants.py`의 `COLLECTOR_NAMES`(= `entrypoints/bootstrap.py`의 수집기 레지스트리 키)로 config 로드에서 검증한다.
  오타 난 이름은 어떤 소스와도 맞지 않아 감시하려던 소스가 어두운 채로 남기 때문이다.
- 같은 이유로 `pipeline.source_slots`의 키는 `SourceType` 값이어야 한다. 랭커는 `item.source_type.value`로 매칭하니 오타 난 키는 그
  소스의 슬롯을 조용히 없앤다.

### 3.2 `pipeline`

| 영역 | 필드 | 설명 |
|------|------|------|
| 분야와 판 규칙 | `domain`(기본 "AI/ML"), `domain_rules`(기본 ""), `threads_footer`(기본 "") | 프롬프트가 읽는 분야 이름, 판의 규칙, 고지 문구 |
| 끝문장 라벨 | `implication_label`(코드 기본 "", AI·투자판 템플릿 `"내 생각: "`, 주간 AWS판은 끝문장이 없어 빈 값) | Threads 게시물에서 각 스토리의 끝문장 앞에 코드가 붙이는 라벨 |
| 그라운딩 | `enable_grounding_check`(기본 on) | 산문의 구체적 주장을 실린 스토리의 원문과 대조해 근거 없는 부분만 고친다([§5.4](#54-다이제스트-생성기-digest_generatorpy)) |
| 근거 시사점 | `evidence_remarks`(코드 기본 off, 두 일간판 템플릿 on), `evidence_remark_chars`(기본 80) | 실린 스토리마다 근거를 검색해 implication을 다시 쓰는 단계와, 에디터가 남겨 두는 자리 |
| 제공 현황 | `availability`(기본 없음=끔): `region`, `region_name`, `language` | 에디터가 쓰기 전에 후보마다 그 리전의 AWS 제공 현황과 언어 지원 사실을 붙인다(주간 AWS판, [§3](#3-설정)) |
| 다이제스트 재질의 | `digest_max_retries`(기본 3), `digest_retry_backoff_sec`(기본 5) | 에디터의 JSON이 깨졌을 때 다시 묻는 횟수와 간격 |
| 랭킹 | `ranking_criteria`, `ranking_scoring_rubric`, `ranking_batch_size`(기본 40), `ranking_max_concurrency`(기본 4), `ranking_max_retries`(기본 3), `ranking_retry_backoff_sec`(기본 5), `item_text_max_tokens`(기본 10000), `ranking_text_max_chars`(기본 없음, 투자판 1500), `ranking_alert_min_coverage`(기본 0.8) | 채점 기준과 루브릭, 배치와 재시도, 입력 상한, 랭킹 헬스 알림 임계 |
| 후보 풀 | `top_n`(기본 5), `min_score`(기본 0.6), `digest_candidate_buffer`(기본 7), `source_slots`(소스마다 1), `max_per_origin`(기본 1) | 에디터에게 넘기는 후보 풀의 크기와 구성 |
| 선택 지침과 원문 보장 | `selection_guidance`(기본 ""), `primary_quota`(기본 0), `primary_source_types`(기본 []) | 투자판만 쓴다. 에디터가 기사 묶음을 한 세트로 보게 하는 지침, 그리고 반드시 실을 원문 수와 그 소스 유형([§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)) |
| 중복 | `published_url_ttl_days`(기본 6, 최소 2), `recent_leads_window`(기본 5), `sibling_editions`(기본 []) | cross-day dedup 원장 TTL, 최근 lead와 최근 만화의 윈도, 함께 볼 같은 계정의 다른 판 |
| 트렌드 | `trend_retention_days`(기본 30), `trend_max_evidence`(기본 5), `trend_max_active_trends`(기본 10), `trend_momentum_half_life_days`(기본 7), `trend_context_notes`(기본 on, AI판 템플릿 off) | 보존 기간, 증거와 active 캡, momentum 반감기, 에디터의 트렌드 맥락에 최신 근거 메모를 넣을지([§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)) |
| 전달 | `enable_threads_post`(코드 기본과 템플릿 off, 원래 운영 배포 on), `threads_topic_tag`(기본 비어 있음=태그 없음, 템플릿은 `AI`·`투자`·`AWS`) | Threads 게시 on/off와 root 게시물의 토픽 태그 |
| 카운트다운 | `countdown_date`, `countdown_template`, `countdown_after`(모두 기본 비어 있음=끔) | 다이제스트 lead 맨 앞에 코드가 붙이는 선택 인트로 |
| 첫 글 제목, 리드·끝문장 스펙 | `threads_root_title`(기본 ""; `{start}`·`{end}`는 실행이 다루는 첫날과 마지막 날, M/D), `digest_lead_guidance`, `digest_implication_guidance` | 리드와 마무리 한 문장이 무엇을 말할지. 기본값은 AI·투자판이 쓰는 문구이고 주간 AWS판만 다른 값을 둔다 |
| 출처 줄 | `threads_source_line`(기본 true) | 각 스토리 제목 뒤의 출처 줄("(매체)"). 모든 스토리가 한 발행처에서 오는 주간 AWS판은 false |
| 만화 | `enable_comic`(기본 on) | 끄면 비주얼 Lambda가 만화 없이 글만 올리고 TEXT-ONLY 알림을 보내지 않는다(주간 AWS판) |
| 시각화 | `image_sizes`, `visual_image_quality`(기본 `xhigh`), `visual_editor_source_max_tokens`, `visual_synopsis_source_max_tokens`(각 기본 2000), `visual_image_timeout_sec`(기본 300)과 `visual_image_max_retries`(기본 0), `visual_style_aesthetic` | 이미지 품질과 크기, 입력 상한, 이미지 HTTP 호출 상한, 만화 화풍 |
| 화자 캐릭터 | `visual_character_enabled`(기본 off), `visual_character_reference`, `visual_character_brief`(기본 비어 있음), `visual_character_reference_note`(일반적인 기본 문구) | 만화에 다시 나오는 화자 마스코트 |
| 프롬프트 주입 | `digest_voice_guidance`, `digest_body_guidance`, `ranking_audience_description`, `digest_audience_description`, `visual_audience_description`, `visual_on_image_language`, `visual_claim_guidance` | 판마다 다를 수 있는 대상 독자, 톤, 본문이 다룰 것. 아래 설명 참고 |

**표의 보충 설명.**

- 분야와 판 규칙
  - `domain_rules`는 리서치 프롬프트와 에디터의 목소리 지침이 읽는다.
  - `threads_footer`는 첫 글과 리서치 마지막 게시물에 코드가 붙이고, 자르지 않는다.
- `implication_label`: 저장되는 콘텐츠에는 없고 렌더러만 붙인다. 길이는 에디터의 글자 예산(`threads_item_overhead_chars`)에서 뺀다.
- `evidence_remarks`: 실린 스토리마다 이론·연구·사례·데이터를 검색해 implication을 그 근거로 다시 쓴다. `evidence_remark_chars`는 에디터가
  게시물마다 남겨 두는 자리다. 질의 작성기는 게시될 제목과 본문을 읽는다(앞 500토큰까지, [§5.4](#54-다이제스트-생성기-digest_generatorpy)).
- `availability`: 모델은 `models.default`이고, `models.stages.availability`로 바꿀 수 있다.
- 랭킹
  - `ranking_batch_size`는 병렬 배치, `ranking_max_concurrency`는 Bedrock fan-out 상한, `ranking_max_retries`·`ranking_retry_backoff_sec`는 배치 재시도다.
  - `item_text_max_tokens`는 항목 본문 상한이다.
  - `ranking_text_max_chars`는 CountTokens 없이 글자 수로 자르는 랭킹 입력 상한이다([§6](#토큰-카운트)).
  - `ranking_alert_min_coverage`는 랭킹 헬스 알림 임계다([§8](#알림)).
- 후보 풀: 에디터에게 넘기는 후보는 `top_n + digest_candidate_buffer`개이고, 소스 슬롯과 origin 상한은 이 풀을 채우는 데만 쓴다. 실제로
  나가는 `top_n`개는 에디터가 고른다([§5.2](#52-랭커-rankerpy)).
- 중복
  - `published_url_ttl_days`가 최소 2인 것은 날짜만 있는 웹 결과가 이틀 연속 윈도에 들어가고([§4.8](#48-websearch-web_searchpy)) 두 번째
    게시를 원장이 막기 때문이다.
  - `recent_leads_window`는 반복 방지용 최근 lead와 최근 만화의 윈도다([§5.6](#56-데일리-비주얼-daily_visualpy)). 이 판 자신의 맺음말은
    최근 `recent_leads_window`개 스냅샷에서 따로 모아 에디터와 근거 단계에 블록 하나로 준다.
  - `sibling_editions`는 반복 방지 입력에 함께 넣을 같은 계정의 다른 판이다([§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)).
    AI 템플릿도 `[]`이고 투자판을 함께 배포하면 `"invest"`를 넣는다. 투자 템플릿은 AI판을 뜻하는 `[""]`이다.
  - 랭커와 에디터가 보는 최근 기사 제목의 일수(`RECENT_TITLE_DAYS`=14)와, 다른 판의 lead와 함께 보여 주는 그 판 implication의 최근
    다이제스트 수(`RECENT_IMPLICATION_SNAPSHOTS`=2)는 `application/digest_pipeline.py`의 상수다.
- 전달: `enable_threads_post`가 켜지면 데일리 비주얼 Lambda가 게시한다. 토픽 태그는 root 게시물에만 붙는다
  ([§5.8](#58-threads-전달-adaptersthreadspy-enable_threads_post)).
- 카운트다운
  - 날짜를 넣으면 `countdown_template`이 있어야 설정이 로드된다.
  - 템플릿에는 원래 계정의 예시가 있다. AI판은 "AGI 등장까지 N일 남았다", 투자판은 "보편적 고소득 시대까지 N일 남았다", 주간 AWS판은
    끈다([§5.7](#57-카운트다운-인트로-domainformattingpy-countdown_intro)).
- 시각화
  - `visual_image_quality`는 품질 등급이다. 이미지 모델은 `models.image`가 정한다.
  - `image_sizes`는 orientation에서 size로 가는 딕셔너리다. 키는 `VisualOrientation` 어휘로 고정이고 값만 튜닝한다.
  - `visual_editor_source_max_tokens`, `visual_synopsis_source_max_tokens`는 입력 상한이다.
  - `visual_image_timeout_sec`, `visual_image_max_retries`는 이미지 HTTP 호출 상한이다. SDK 기본값 600초씩 2회는 비주얼 Lambda의 15분
    예산을 넘길 수 있어 config로 고정했다.
  - `visual_style_aesthetic`은 만화 화풍이다. 기본값은 깔끔한 한국 웹툰체와 물리적 연출 규칙이다([§5.6](#56-데일리-비주얼-daily_visualpy)).
- 화자 캐릭터
  - 켜면 기준 시트 이미지 경로와 아트 디렉터 브리프에 붙일 설명이 모두 있어야 설정이 로드된다.
  - 안내 문구는 시트를 입력 이미지로 보낼 때 이미지 프롬프트 앞에 붙는다.
  - AI·투자 템플릿은 원래 계정의 마스코트(`assets/persona.jpg`와 그 설명, 안내 문구)를 예시로 켠다([§5.6](#56-데일리-비주얼-daily_visualpy)).

**프롬프트 주입 필드.**

- `digest_voice_guidance`의 코드 기본값은 빈 문자열이라 페르소나 없이 쓴다.
  - 원래 계정의 화자(AGI가 곧 온다고 믿으며 그 이익을 누가 가져가는지 묻는 기술자)는 AI·투자 템플릿(`config/config-template.yaml`,
    `config/invest-template.yaml`)에 예시로 그대로 들어 있고, 주간 AWS 템플릿은 자체의 담백한 뉴스체를 둔다.
  - 포크한 운영자는 자기 화자로 바꾸거나 비운다. 리서치 에이전트도 이 값을 읽는다([§9](#9-딥-리서치-에이전트)).
  - 예시 화자는 친근하고 쉬운 설명형이고, 먼저 설명하고 근거와 함께 생각을 밝히되 비꼬거나 깎아내리지 않는다(운영자 결정,
    [결정 기록](decisions.md#2026-12-13-친근한-문체2차안-두-판-모두-운영자-결정)).
- `digest_body_guidance`는 본문이 다룰 것이다. 투자판만 "두세 개의 수치를 말로"를 더한다
  ([결정 기록](decisions.md#2026-12-13-투자판-독자-한-사람-184)).
- `visual_claim_guidance`는 만화에서 예상·주장을 말하는 장면으로 그리게 한다. 투자판만 쓴다
  ([결정 기록](decisions.md#2026-12-13-예상주장은-말하는-장면으로는-투자판에만)).
- `visual_on_image_language`는 "short, natural Korean"이다. 이미지 안의 말풍선과 라벨을 짧은 한국어로 쓴다([§5.6](#56-데일리-비주얼-daily_visualpy)).
- 어느 판도 바꾸지 않는 공유 문구는 설정이 아니라 `application/prompts/rules.py`의 상수다.
  - 한국어 규칙과 번역 용어집, 만화 연출 지침 `VISUAL_STYLE_GUIDANCE`, 가드레일, 모더레이션 완화 문구가 여기에 속한다.
  - 바꾸면 프롬프트 변경이라 블라인드 판정을 거친다([§5.6](#56-데일리-비주얼-daily_visualpy)).
  - 페르소나에 속하는 것(화자의 말투, 카운트다운, 토픽 태그, 마스코트, 화풍, 리서치 말투 지침)은 설정이다.
- 템플릿으로 렌더한 프롬프트는 `tests/test_edition_prompt_renders.py`가 해시로 고정한다.
  - 다이제스트와 만화 편집기 프롬프트
  - 리서치 시스템 프롬프트(`adapters/research_agent.py`의 `research_system_prompt`)
  - 아트 디렉터 instruction(`application/daily_visual.py`의 `art_director_instruction`)
  - 기준 시트 안내 문구

### 3.3 `agent`

딥 리서치 에이전트 설정이다. 값은 두 종류로 나뉜다.

- `research_target_words`는 시스템 프롬프트에 보간되어 에이전트가 가이던스로 따르는 값이다(그래도 바꾸면 실제 동작이 바뀐다).
- 나머지는 코드가 강제한다.
  - `research_max_turns`, `research_max_total_tokens`, `research_max_output_tokens`는 실행을 멈추는 Strands `Limits`이다.
  - `research_max_seconds`는 벽시계 상한이다.
  - `research_content_cap_chars`, `research_max_staged_images`, `og_image_timeout_sec`, `og_image_max_bytes`는 도구가 적용하는 하드 캡이다.
- `research_max_threads_posts`는 둘 다다. 프롬프트가 그 게시물 수 안에서 서사를 짜라고 알리고, 렌더러가 넘치는 게시물을 잘라낸다.

에이전트 모델은 이 절이 아니라 `models.stages.research`(코드 기본 Opus 5.5, [§6](#모델-팩토리))가 정한다.

| 필드 | 설명 |
|------|------|
| `market_quotes` | 켜면 `market_quote`(주식·지수·환율·가상자산 시세)와 `analyst_ratings`(컨센서스와 날짜별 의견·목표가 변경) 도구가 생긴다. 투자판이 켠다 |
| `report_search_domains` | 애널리스트·전략 리포트 발행처 목록. 비어 있지 않으면 `search_reports` 도구가 생긴다 |
| `research_max_turns`(기본 40), `research_max_total_tokens`(기본 200만), `research_max_output_tokens`(기본 10만) | 툴 루프의 하드 상한(`strands.types.agent.Limits`로 실행마다 전달한다) |
| `research_max_seconds` | 실행 전체(Threads 게시 포함)의 벽시계 상한, 기본 780초 |
| `research_target_words` | Markdown 리포트의 목표 분량(단어) 가이던스(기본 1500) |
| `research_voice_notes` | 긴 리포트에 맞춘 페르소나의 추가 말투 지침 목록(기본 비어 있음) |
| `research_max_threads_posts` | Threads 게시물(root와 reply) 총수 하드 캡(기본 10) |
| `research_content_cap_chars` | `read_url` 한 페이지의 추출 텍스트 상한(기본 50000) |
| `research_max_staged_images` | 한 리서치 실행이 stage할 수 있는 OG 이미지 수 캡(기본 4, invoke당 메모리 bound) |
| `og_image_timeout_sec`(기본 10), `og_image_max_bytes`(기본 8MB) | OG 이미지 fetch 타임아웃과 최대 바이트(스트리밍 중 초과하면 중단한다) |
| `community_search_domains` | `community_search`의 도메인 허용 목록(reddit, x, HN, substack 등) |
| `search_result_limit`, `search_content_preview_chars`, `search_request_timeout`, `search_max_retries`, `search_retry_backoff_sec` | 검색 결과 수, 미리보기, 타임아웃, 재시도 |
| `search_paper_max_authors`, `search_paper_abstract_max_chars` | OpenAlex 논문 결과 포맷 |

- `research_max_turns`, `research_max_total_tokens`, `research_max_output_tokens`: SDK가 매 턴 경계에서 검사하고 `stop_reason="limit_*"`으로
  멈춘다. 사이클마다 대화 전체를 다시 보내므로, 이 값들이 없으면 비용에 상한이 없다.
- `research_max_seconds`: AgentCore Runtime의 동기 요청 15분 할당량 안에 끝나게 한다. 스레드는 `THREADS_PUBLISH_BUDGET_SEC`가 남아 있을
  때만 시작한다([§9](#9-딥-리서치-에이전트)).
- `research_voice_notes`: 항목마다 시스템 프롬프트 `<voice>`의 일반 지침 뒤에 글머리표 하나로 붙는다. 템플릿은 원래 계정의 위트 비중
  지침 하나를 둔다.
- `research_max_threads_posts`: 긴 리포트가 공개 게시물 수십 개로 퍼지지 않게 코드가 트림한다. 이 값이 Threads 리포트의 산문 예산을
  정한다([§9의 `<delivery>`](#system_prompt_template)).

### 3.4 `aws`

| 필드 | 설명 |
|------|------|
| `region`(기본 `ap-northeast-2`), `bedrock_region`(기본 `us-west-2`), `profile`, `project_name`, `stage` | 리소스 리전과 모델 호출 리전, 로컬 실행의 프로파일, 프로젝트와 스테이지 |
| `timezone` | 다이제스트 날짜의 기준 TZ(기본 `Asia/Seoul`) |
| `digest_cron_hour` / `digest_cron_minute` | EventBridge 크론(UTC 기준) |
| `digest_cron_weekday` | 크론의 요일(UTC 기준). `*`(기본)는 매일, `FRI`는 주 1회다 |
| `threads_token_refresh_days` | Threads 장기 토큰(60일 만료, 발급 하루 뒤부터 갱신 가능)의 갱신 주기(기본 7일, 59 이하) |
| `state_bucket_name`, `s3_prefix` | 상태 버킷과 키 접두사 |
| `s3_sync_user` | 로컬 동기화용 IAM 사용자 |
| `monthly_budget_usd` | `Project` 태그 기준 월 예산과 비용 이상 탐지 |

- `digest_cron_hour` / `digest_cron_minute`: 주간 판은 분을 0에 가깝게 둔다. 빈 다이제스트 알람의 7일 창은 실행의 데이터 지점이 예정
  시각 다음 정시 전에 들어와야 거짓으로 울리지 않는다(실행이 15분 걸리면 44분까지).
- `digest_cron_weekday`
  - `*`나 요일 하나(이름 또는 번호)만 받고, 목록·범위와 `?`, `L`, `#`은 config 로드에서 거부한다.
  - 매일 도는 판의 규칙 이름은 `-daily-digest`이고 요일을 정한 판은 `-digest-fri`처럼 요일이 붙는다.
  - 여기서 나오는 실행 간격(`days_between_runs`, 매일 1, 주간 7)이 다음을 정한다.
    - 수집 창의 최소 길이(`24 × 간격 + 24 - 실행 시각`)
    - URL 장부 보존 기간(간격보다 길어야 한다)
    - 빈 다이제스트 알람의 평가 기간
- `threads_token_refresh_days`: 주기가 길면 한 번 실패했을 때 다음 시도 전에 토큰이 만료된다. 마지막 갱신이 이 주기 + 2일보다 오래되면
  Run Health 알림이 간다([§8](#알림)).
- `state_bucket_name`, `s3_prefix`
  - 상태 버킷을 비우면 계정과 리전마다 겹치지 않는 `<project>-<stage>-state-<account>-<region>`이다(`shared/naming.py`의 `state_bucket_name`).
  - 첫 배포 뒤에는 바꾸지 않는다.
  - 로컬 X/YouTube 동기화는 이름을 직접 읽으므로 그때는 명시한다.
  - 다른 판의 설정은 AI판과 같은 `state_bucket_name`을 써야 한다(`deploy.py`가 확인한다).
- `s3_sync_user`: 설정하면 스택이 `<s3_prefix>/*`에 대한 PutObject만 준다. 스택은 사용자를 만들지 않으므로 이미 있는 사용자여야 한다.
- `monthly_budget_usd`
  - 월 예산은 실제 80%, 예측 100%에서 알린다. 비용 이상 탐지는 하루치 예산 이상의 이상이면 알린다.
  - 0이거나 `ALERT_EMAIL`이 없으면 만들지 않는다.
  - Billing에서 `Project` 비용 할당 태그를 활성화해야 예산이 $0이 아닌 실제 지출을 본다.

### 3.5 시크릿과 환경 변수

| 변수 | 출처 | 용도 |
|------|------|------|
| `TAVILY_API_KEY` | `.env` → SSM | 웹, 커뮤니티, 뉴스 검색과 페이지 추출(아래 단서 참고) |
| `OPENAI_API_KEY` | `.env` → SSM | gpt-image 이미지 생성 |
| `THREADS_ACCESS_TOKEN` | `.env` → SSM | Threads 게시(장기 토큰) |
| `THREADS_USER_ID` | `.env` → SSM | Threads 게시 대상 사용자 ID |
| `YOUTUBE_API_KEY` | `.env` → SSM | YouTube Data API |
| `OPENALEX_API_KEY` | `.env` → SSM(선택) | OpenAlex 논문 검색. 없으면 IP당 하루 공용 예산을 나눠 쓰고 넘으면 429다 |
| `ALERT_EMAIL` | `.env` → 배포 시 SNS 구독 | 알림 이메일 |
| `OMNISUMMARY_RESEARCH_RUNTIME_ARN`, `_TOKEN_URL`, `_CLIENT_ID`, `_CLIENT_SECRET`, `_SCOPE` | `.env`(리서치 호출자) | `research_cli.py`·`recall_cli.py`가 Runtime을 부를 때 쓰는 클라이언트 자격증명([§9](#9-딥-리서치-에이전트)). `--local`에는 필요 없다 |
| `S3_SYNC_ACCESS_KEY_ID`, `S3_SYNC_SECRET_ACCESS_KEY` | `.env`(선택) | 로컬 park sync가 `aws.s3_sync_user`로 올릴 때의 키. 없으면 설정된 프로필로 올린다 |
| `MEMORY_ID`, `STATE_BUCKET`, `S3_PREFIX`, `ALERT_SNS_TOPIC_ARN`, `VISUAL_FUNCTION_NAME`, `PROJECT_NAME`, `STAGE` | CDK 주입(AWS) | 런타임 리소스 식별자 |

- `THREADS_ACCESS_TOKEN`: `threads_token_refresh_days`마다 자동 갱신해 SSM에 재기록한다. 갱신되는 것은 SSM 사본뿐이라 로컬 게시는
  `.env`에서 이 키를 빼고 SSM을 읽는 편이 안전하다.
- `ALERT_EMAIL`: `deploy.py`는 이것 없이 배포하지 않는다. 없이 배포하면 CloudFormation이 구독을 지워 모든 알림이 아무에게도 가지 않는다.

시크릿은 로컬에서는 `.env`, AWS에서는 SSM Parameter Store의 `/{project}/{stage}/{name}` 경로에서 온다.

- SSM 이름과 환경 변수의 대응은 `shared/constants.py`의 `SSM_SECRET_ENV_VARS` 하나다.
- AWS 밖에서 SSM을 읽을 때는 설정된 프로필(`aws.profile`)이 있으면 그 프로필과 `aws.region`을, 프로필이 없으면 기본 자격 증명과
  `aws.region`을 쓴다. 셸이 다른 계정의 `AWS_PROFILE`이나 모델 리전의 `AWS_REGION`을 물려받으면 이름으로 찾던 파라미터가
  ParameterNotFound가 되기 때문이다.
- AWS 안(Lambda, Runtime)에서는 기본 자격 증명과 자기 리전을 쓴다.

**`TAVILY_API_KEY`는 읽기 실패와 부재를 구분한다.** web_search 수집기와 리서치 실행이 이 키를 `resolve_secret(strict=True)`로 해석한다
(리서치는 키를 읽지 못하면 exit 1로 끝난다).

- 둘을 같이 `[]`로 떨어뜨리면 그날 웹 소스 전체가 경고 한 줄과 함께 사라진다.
- 읽기 실패(거부나 스로틀)는 raise해서 헬스를 FAILED로, 그리고 알림으로 잇고, 파라미터가 정말 없을 때만 `""`로 조용히 스킵한다.
- `adapters/research_backends.py` 백엔드와 에이전트 경로는 빈 문자열 degrade 계약을 그대로 쓴다. 그쪽은 기능 하나가 비활성인 것이고,
  수집기 쪽은 그날 다이제스트의 소스 하나가 빠지는 것이다.

**`.env`의 시크릿은 CDK 스택을 통과하지 않는다.** CloudFormation 템플릿은 SecureString을 담을 수 없어서, 값을 스택에 넘기면
`cdk.out/*.template.json`과 CDK 스테이징 버킷, `cloudformation:GetTemplate` 응답에 평문으로 남는다.

- 그래서 스택은 파라미터 경로만 `SSM_PLACEHOLDER` 값으로 만들고, 실제 값은 `scripts/put_secrets.py`가 SecureString으로 기록한다.
- 재배포가 값을 되돌리지 않는데, CloudFormation은 템플릿 속성이 바뀐 리소스만 갱신하고 플레이스홀더는 변하지 않기 때문이다(그래서
  이 파라미터의 템플릿 속성은 건드리지 않는다, [§11](#application_stack)).

스크립트의 안전장치는 둘이다.

1. 이미 SecureString인 파라미터는 건너뛴다. Threads 토큰은 갱신 Lambda가 제자리에서 회전시키니, 로컬 `.env` 사본을 다시 쓰면 만료된
   토큰으로 되돌아간다(`--force`로만 덮어쓴다).
2. 비어 있는 환경 변수로 기존 값을 지우지 않는다.

여기에 `resolve_secret`이 플레이스홀더를 미설정으로 취급하니, put_secrets를 건너뛴 배포는 플레이스홀더를 API 토큰으로 보내는 대신
정상적인 '자격증명 없음' 경로로 degrade한다. Lambda와 로컬 CLI는 env를 먼저 보고 그다음 SSM을 본다. String 파라미터를 다루는 규칙은
[§11](#application_stack)에 있다.

X 세션 쿠키는 SSM에 두지 않는다. 로컬 RSSHub Docker 컨테이너(`localhost:RSSHUB_PORT`, 기본 `1200`)만 쓰고, AWS의 다이제스트는 로컬
sync가 올린 S3 park 파일에서 X 항목을 읽는다.

## 수집 원칙

모든 판 공통이다. 일반 독자처럼 공개 페이지를 읽고 요약과 출처 링크만 내보내며 모델을 학습시키지 않는다. 모든 서버 측 요청은 일반
브라우저 UA(`BROWSER_USER_AGENT`)로 보낸다(운영자 결정, [결정 기록](decisions.md#2026-11-01-서버-측-요청은-일반-브라우저-ua로)).

- **기술적 접근 통제는 우회하지 않는다.** 유료벽, 봇 확인 페이지, 401·403·429, 남의 로그인 벽이 걸린 곳은 쓰지 않는다. 막힌 뒤 UA를
  바꿔 다시 시도하거나, 본문 추출 서비스(Tavily extract 포함)를 거쳐 가져오지도 않는다.
- **웹 검색 수집 결과, 리서치의 `read_url`, `--pin-url`로 고정한 페이지는 페이지마다 확인한다**(`adapters.research_backends.access_controlled`).
  - 일반 UA로 한 번 GET해서 401·403·429를 받거나 페이지가 스스로 유료라고 밝히면 읽지 않고 항목을 뺀다.
  - 유료 선언은 schema.org `isAccessibleForFree: false`를 JSON-LD와 microdata에서 구조적으로 읽고, URL이 없거나 이 페이지를 가리키는 자기
    항목만 본다. 같은 페이지의 다른 기사 카드나 본문 문자열은 세지 않는다(`declares_paid`).
  - 연결 자체가 안 되는 페이지는 통제가 아니라 장애이므로 통과시킨다.
  - YouTube 고정은 Data API로 읽어 해당하지 않는다.
- **RSS 글은 랭킹 뒤 유료 선언만 확인하고, 403으로 빼지 않는다.**
  - 수집 때는 확인하지 않는다. 요약 보충 페이지가 한 번에 수백 개라 한 호스트에 요청을 두 배로 몰면 그 호스트의 WAF가 수집 IP를 막고
    피드까지 403이 된다.
  - 랭킹 점수가 나온 뒤 기준을 넘은 상위 RSS 글만(풀 크기의 3배 안, 호스트당 동시 2개) 확인해서 스스로 유료라고 밝히면 풀을 짜기 전에
    뺀다(`ContentRanker`의 `paid_check`). 그래야 그 글이 차지했을 피드 자리와 같은 이야기 자리가 무료 글로 넘어간다.
  - 401·403·429로 빼지 않는 것은 글이 발행사 피드가 준 것이고, Lambda IP에는 Wikipedia·GitHub도 403을 주므로 그 응답이 독자가 보는 것을
    말해 주지 않기 때문이다.
  - 무료 글과 유료 글이 섞인 뉴스레터 피드도 피드째 빼지 않는다([결정 기록](decisions.md#2026-11-03-페이지별-접근-확인-rss는-랭킹-뒤-유료-표시만)).
- **X, Reddit, YouTube 링크는 플랫폼 페이지라 확인하지 않는다**(`PLATFORM_HOSTS`).
- **근거 시사점의 검색 결과는 페이지를 열지 않는다.**
  - Tavily 검색 결과의 짧은 요약(결과당 300자)과 OpenAlex 초록만 쓰고 페이지 본문은 읽지 않으므로 페이지마다 확인하지 않는다(리서치
    `web_search`와 같다).
  - 로그인 벽 도메인과 텔레그램은 `exclude_domains`로 검색에서 뺀다.
  - 이 범위를 바꾸는 것은 운영자 결정이다.
- **스스로 밝히지 않는 유료 호스트는 `exclude_domains`에 남는다.**
  - 대상은 마크업으로 유료를 밝히지 않는 호스트(네이버 프리미엄 콘텐츠)와 콘텐츠 팜이다.
  - 검색 결과에 검색 서비스가 봇 확인을 넘어 가져온 본문이 실리는 유료벽 호스트(Bloomberg, FT, WSJ, Barron's, MarketWatch, Seeking Alpha,
    Investing.com, CoinDesk, The Block, 한국경제)도 남긴다([결정 기록](decisions.md#2026-11-02-유료벽-호스트를-웹-검색에서-제외)).
  - 기사 페이지가 봇 확인이나 유료벽인데 피드 요약이 짧아 본문 추출이 그 페이지를 가져오게 되는 피드는 우회에 해당해 쓰지 않는다.
- **robots.txt와 이용약관은 정책 신호이고, 운영자가 판단해 여기에 적는다.**
  - 다음은 수집량이 적고 원문 링크를 남기는 조건으로 쓴다. robots.txt가 AI 크롤러를 막은 국내 언론(연합뉴스, 조선비즈 등)과 기사 하단의
    "AI 학습 및 활용 금지" 문구, robots.txt와 약관이 수집을 제한하는 X(운영자 계정 세션의 RSSHub)와 Reddit이다.
  - 텔레그램은 약관 외에 사칭 채널 문제가 있어 쓰지 않는다.
  - 약관이 AI 수집을 금지하는 네이버 블로그·카페도 쓰지 않는다.
- **네이버 증권 리서치는 게시글에 증권사 이름만 밝히고 네이버 페이지 링크는 걸지 않는다**([§4.4](#44-네이버-증권-리서치-naver_researchpy)).
  원문 보장(`primary_quota`, [§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy))으로 실리는 리서치 노트는 상세 API가 알려 주는 첨부
  PDF(stock.pstatic.net, 로그인 없이 공개)의 본문을 읽는다.
- **소스는 문제가 있을 때만 뺀다(운영자 결정).**
  - 조용하거나 실린 기사가 적은 것은 문제가 아니다.
  - 문제는 위의 접근 통제·유료벽, 죽은 피드나 계정, 순수한 잡음·홍보·이해상충이다.
  - 후보 풀의 낭비는 랭킹, 슬롯, `max_per_origin`이 다룬다([결정 기록](decisions.md#2026-11-05-소스는-문제가-있을-때만-뺀다)).

결정의 근거, 넣고 뺀 소스와 그 이유는 [결정 기록](decisions.md#수집과-소스)에 있다.

## 4. 수집기

### 4.1 공통 계약

모든 수집기는 `BaseCollector.collect() -> list[CollectedItem]`을 구현하고
`in_collection_window(published_at, lookback_hours, reference_time)`(`adapters/collectors/base.py`)으로 시간 범위를 거른다.

- 윈도는 `[reference_time - lookback_hours, reference_time]`이고 **양끝이 닫혀 있다**.
- 라이브 경로와 park 경로가 이 한 정의를 쓰므로, `--date`로 과거 날짜를 다시 돌려도 어느 소스도 **오늘** 항목을 싣지 않는다.
- `published_at`이 없는 항목은 윈도 **안**으로 본다. 날짜가 없다는 것이 범위 밖이라는 증거는 아니고, 그것으로 떨어뜨리면 메타데이터
  결손 때문에 소스가 조용히 줄어든다.

### 4.2 S3 park 파일 로더

X와 YouTube는 데이터센터(Lambda) IP에서 차단된다. 그래서 로컬 sync 스크립트가 거주용 IP로 항목을 수집해 S3에 미리 적재하고, AWS에서는
수집기가 라이브 fetch 대신 이 파일을 읽는다.

- `adapters/collectors/base.py`의 `load_items_from_s3(filename, max_age_hours)`가 담당한다. 두 수집기가 같은 로더를 공유하니 park 계약이
  소스마다 갈라지지 않는다.
- S3 키는 `S3_PREFIX`의 부모 디렉터리에 파일명을 붙인다(trends.json은 `S3_PREFIX` 자체, 곧 `<prefix>/digest_state/` 아래에 있다).

**결과는 명시적 모델이다.** 로더는 `ParkedItems(outcome, items, detail, meta)`를 돌려준다. park 파일의 나이가 데이터와 함께 흐르게
하려는 것이고, 그래서 모듈 전역이나 threadlocal에 staleness 플래그를 두지 않는다.

- `outcome`은 넷 중 하나다.
  - `absent`: 버킷이 설정되지 않았거나 객체가 없는 경우
  - `fresh`와 `stale`: 이름 그대로
  - `error`: 읽지 못한 경우
- 호출자는 파생 프로퍼티로 분기한다. `usable`이면 park 항목을 쓰고(fresh와 stale), `degraded`면 헬스를 STALE로 올린다(stale과 error).
- 수집기는 결과를 `self.park_status`에 남기고 `run_collectors_with_health`가 그것을 읽는다.

**park 항목도 라이브 경로와 같은 수집 윈도를 통과한다.** `parked_items_in_window`가 `in_collection_window`를 그대로 적용한다.

- 파일 항목을 그대로 넘기면 STALE이지만 쓸 수 있는 파일이 `park_max_age + lookback`만큼 오래된 항목까지 랭킹에 흘려보내고, 실행의 기준
  시각(`--date`, `reference_time`)이 어디에도 적용되지 않는다.
- 윈도 밖으로 떨어진 개수는 INFO로 남긴다. 직전 실행 전에 동기화된 항목이라 매일 생기는 정상 값이고, 멈춘 sync는 STALE(파일 나이)이 잡는다.
- 이 필터는 `lookback_hours`가 이전 실행까지 닿는다는 전제(§3.1)에 기댄다. 전제가 깨지면 sync 시각과 다음 cutoff 사이의 슬라이스가
  어느 park 파일에도 없으면서 다음 실행에서는 이미 과거가 된다.

**sync를 하루 거르면 읽기 윈도를 직전 sync까지 넓힌다.** 하루를 거르면 다이제스트는 그 전날 파일을 STALE로 읽고, 다음 sync의
`lookback_hours`는 그 파일 이후까지 닿지 않아 그 사이 항목이 사라진다. 그래서 두 가지를 한다.

- sync 스크립트는 `lookback_hours + DIGEST_PERIOD_HOURS`(24) 윈도로 수집해 적재한다. Lambda가 읽는 윈도보다 하루 넓어 sync 하루
  건너뜀까지 되짚을 수 있다. 신선도 기준(`park_max_age_hours`)과는 따로 둔다. 한 값으로 쓰면 낮에 한 번 더 돈 sync가 다음 날 정기
  sync의 실패를 가린다([결정 기록](decisions.md#장애에서-나온-규칙)). 반복 게시는 윈도가 아니라 cross-day 원장이 막는다.
- sync는 **직전 다이제스트가 읽은** 정상 sync의 시작 시각을 `meta.previous_sync_at`으로 남긴다. 로컬 파일
  (`digest_state/last_park_sync_<source>.txt`)에 정상 sync의 시작과 업로드 시각을 최근 14개까지 적어 두고, 설정의 다이제스트 스케줄
  (`aws.digest_cron_hour`/`minute`, UTC)로 마지막 실행 시각을 계산해, 그보다 먼저 **업로드를 마친** 가장 최근 것을 고른다. 되짚는 지점은
  그 sync의 시작 시각이다. 크론 시각이 숫자가 아니면(`*/6` 등) 가장 최근 정상 sync를 쓴다.
  - 업로드 시각으로 고르는 것은 다이제스트 시각에 걸쳐 돈 sync(18:58 시작, 19:03 업로드)를 읽힌 것으로 잘못 보지 않기 위해서다.
  - 가장 최근 sync를 그대로 쓰지 않는다. 다이제스트 뒤에 늦게 돈 sync의 파일은 어떤 다이제스트도 읽기 전에 다음 sync가 덮어써서, 그
    앞 하루가 사라진다.
  - 되짚는 지점이 끝난 시각이 아니라 시작 시각인 것은, 수집하는 동안 올라온 글이 두 파일 어디에도 없을 수 있어서다.
  - 실패율이나 빈 응답률이 임계값을 넘은 degraded sync(만료된 X 쿠키는 빈 피드로 답한다)는 정상 sync로 치지 않는다. 입력 하나의 실패는
    센다. 그렇지 않으면 정지된 계정 하나가 되짚기를 영영 끈다.
  - 기록을 S3가 아니라 로컬에 두는 것은, sync용 IAM 사용자가 park 파일을 PUT만 할 수 있어서다.

리더는 `park_read_lookback_hours`로 이 값을 읽는다.

- 기준 시각에서 그 시점까지가 `lookback_hours`보다 길면 윈도를 그만큼 넓힌다.
- 상한은 sync가 적재한 폭인 `lookback + DIGEST_PERIOD_HOURS`다. 이틀 연속으로 건너뛰면 그 앞은 잃는다.
- RSSHub와 YouTube가 이 함수를 쓰고, 값이 없거나 읽을 수 없으면 원래 `lookback_hours`를 쓴다.

**`meta`는 sync가 어떻게 됐는지의 기록이다(선택).**

- RSSHub sync는 `accounts_total`, `accounts_failed`, `accounts_empty`를 적는다.
- 수집기는 그것을 되읽어 라이브 경로와 **같은** 임계(`error_rate_threshold`, `empty_rate_threshold`)로 판정한 뒤 `degraded_detail`을 세워
  헬스를 DEGRADED로 만든다.
- 파일의 신선도만으로는 40개 계정 중 3개만 모은 sync를, 또는 모든 계정이 200에 entries 0으로 답한 sync를 건강한 sync와 구분할 수 없다.

**신선도 봉투.** sync 스크립트는 `{generated_at, items, meta?}` 봉투(`dump_items_envelope`)로 적재한다.

- `meta`는 비어 있으면 쓰지 않아 구버전 리더와 바이트 호환이다.
- 로더는 봉투와 레거시 bare-list를 모두 읽는다.
- `generated_at`이 `park_max_age_hours`(수집기별 config, 기본 12시간이고 호출자가 항상 넘긴다. 정상 파일은 다이제스트 시점에 30분쯤
  지났다)보다 오래되면 항목은 그대로 반환하면서 `stale`로 표시한다.
- 오래된 게 빈 것보다 낫다는 판단이고, 대신 로컬 cron이 조용히 멈춘 사고가 정상 실행처럼 보이지 않고 헬스 STALE과 SNS 알림으로 드러난다.

**park 파일이 그 소스의 주 경로면 부재도 DEGRADED다(`park_required`).** `absent`는 설계상 `ParkedItems.degraded`에서 빠져 있다. 로컬에서는
'라이브로 수집하라'는 정상 신호이기 때문이다.

- 그런데 AWS의 youtube는 다르다. 자막은 데이터센터 IP로 못 받으니 park 파일이 자막을 실어 오는 유일한 경로인데, 라이브 수집은
  메타데이터만으로 항목을 계속 만든다.
- 그대로 두면 S3_PREFIX 오타나 삭제된 오브젝트나 한 번도 돌지 않은 sync가 항목을 내놓고 OK로 보고하면서 자막을 전부 조용히 버린다.
- `park_required`가 켜진 소스는 **AWS에서** 부재를 DEGRADED로 올리고 detail에 S3 키를 담는다(`flag_missing_park`).
- 로컬에서는 라이브 수집이 바로 그 파일을 쓰는 경로라서 검사하지 않는다.
- 여기도 보고만 하고 항목은 그대로 전달한다.

**빈 park 파일에는 두 가지 의미가 있다.**

- 항목이 0건이면서 나이 예산을 넘긴 봉투는 부재(`absent`)로 취급해 라이브 수집으로 폴백한다. 그쪽에서 전면 장애면 FAILED로 알림이
  간다. 멈춘 sync가 남긴 빈 파일을 '오늘은 조용했다'로 읽으면 안 되기 때문이다.
- 반대로 신선한 0건 봉투는 정말 조용한 sync 날이니 그대로 반환해 거짓 FAILED 알림을 만들지 않는다.

**읽기 오류는 분류하고, raise하지 않는다.**

- 손상된 JSON, 검증 실패, 예기치 않은 S3 오류(AccessDenied, 스로틀 등), 그리고 자격증명 부재나 연결·읽기 타임아웃 같은 `BotoCoreError`는
  모두 `error`로 분류해 경고 로그를 남기고 헬스를 STALE로 올린다.
- 조용한 `absent`는 `NoSuchKey`와 `NoSuchBucket`, 404뿐이다.
- 분류는 로그 레벨과 보고 상태만 바꾸며, 어떤 S3 실패도 raise하지 않고 항상 라이브 수집으로 폴백한다.
- `ClientError`만 잡으면 `NoCredentialsError`와 `ReadTimeoutError`가 수집기를 뚫고 나가 소스 전체를 실패시킨다. 권한 오류를 파일 없음과
  같은 info 로그로 묻는 것도 같은 종류의 실수다.

**sync 스크립트는 빈 봉투도 올린다.** `scripts/sync_to_s3.py <rsshub|youtube>`는 항목이 0건이어도 봉투를 항상 업로드한다. `generated_at`
스탬프가 sync가 돌았다는 유일한 증거이기 때문이다. 단 `collect()`가 정상 반환한 경우뿐이고, 수집기 예외는 그대로 전파되어 직전의 좋은 park
파일을 덮어쓰지 않는다.

**sync는 로컬 크론이 돌린다.** 다이제스트 실행 전에(예: 30분 전) `scripts/sync_all_to_s3.sh`가 두 소스를 차례로 sync하고, 한쪽 실패가 다른 쪽을
멈추지 않는다.

- X는 로컬 RSSHub 컨테이너가 떠 있어야 수집되는데, 명시적으로 멈춘 컨테이너는 `--restart unless-stopped`로도 다시 뜨지 않는다.
- 그래서 스크립트가 `collectors.rsshub.base_url`(읽지 못하면 `http://localhost:1200`) 응답이 없으면 `docker start "$RSSHUB_CONTAINER"`(기본 `rsshub`)를
  실행하고 2초 간격으로 30번까지 응답을 기다린다.
- 자격 증명은 `.env`의 `S3_SYNC_*` 키, 없으면 설정의 `aws.profile`, 그것도 비면 환경의 기본 자격 증명이다.
- 컨테이너가 멈춘 채 크론만 돌면 X park 파일은 계속 STALE이 되고, park 항목은 수집 윈도 밖이라 소스가 0건을 낸다
  ([결정 기록](decisions.md#장애에서-나온-규칙)). STALE rsshub 알림은 컨테이너와 X 쿠키를 확인하라는 뜻이다.

### 4.3 RSS (`rss.py`)

`config.collectors.rss.feeds`의 피드를 읽고 `feed_url`과 `feed_title`을 메타데이터로 남긴다. fetch와 파싱과 엔트리 루프는 모두
`adapters/collectors/base.py`의 공용 헬퍼가 소유한다(`fetch_feed`, `fetch_feed_with_retry`, `parse_feed_entries`). RSS와 Reddit, RSSHub의 엔트리
루프는 글자 그대로 같으므로, 사본을 셋 두면 한쪽을 고칠 때 나머지 둘이 조용히 뒤처진다.

**피드 구성은 1차 출처를 먼저 둔다.**

- AI판 원래 운영 배포는 연구소와 플랫폼의 자체 피드(템플릿의 피드 목록은 비어 있다)와 1차 분석 뉴스레터를 둔다.
- 웹 검색이 찾는 재가공 기사보다 연구소의 원문이 낫고, 그 원문이 후보 풀에 없으면 랭커가 고를 수도 없다.
- 조용한 피드는 빼지 않는다([수집 원칙](#수집-원칙)).
- Tavily의 X 프로필 쿼리처럼 결과가 대부분 프로필 페이지인 검색도 두지 않는다. X는 RSSHub가 공급한다.

**피드가 윈도보다 짧으면 경고한다.** 피드는 최근 N개만 싣는다.

- 가장 오래된 엔트리마저 수집 윈도 안이면 그보다 앞선 윈도 안의 글은 처음부터 오지 않았다(GeekNews 20개가 약 11시간, 블록미디어 10개가
  약 5시간으로 30·42시간 윈도를 못 채웠다).
- 실행마다 그런 피드를 엔트리 수와 덮은 시간과 함께 WARNING 한 줄로 남긴다(`capped_before_window`). 알림은 아니다.
- 더 자주 읽을지는 호스트별 요청 원칙을 보고 운영자가 정한다.

**본문은 httpx로 받아서 feedparser에 넘긴다.**

- `feedparser.parse(url)`은 타임아웃 없는 urllib으로 직접 가져오니 매달린 호스트를 끊을 수 없다. 코루틴 안의 httpx 타임아웃은 진짜로 취소된다.
- 대신 feedparser에 넘기는 `BytesIO`에는 URL도 헤더도 없어서, 응답 헤더와 최종 응답 URL을 담은 `content-location`을 `response_headers`로
  함께 넘긴다. 앞의 것이 HTTP charset을, 뒤의 것이 상대 엔트리 링크를 풀 기준 URL을 준다.

**본문의 HTML은 수집 시점에 벗긴다.** `parse_feed_entries`가 `<`를 포함한 본문을 BeautifulSoup `get_text(" ", strip=True)`로 텍스트로 바꾼다.

- Substack 같은 본문은 대부분이 마크업이라 그대로 두면 `item_text_max_tokens` 절단이 산문 대신 태그를 남기고, 중복 쌍에서 마크업이 많은
  쪽이 "더 긴" 본문으로 살아남는다.
- 링크를 `item.text`에서 읽는 코드는 없다.
- 제목의 HTML 엔티티도 여기서 푼다(`unescape_html`). 풀지 않으면 `&amp;quot;` 같은 문자열이 랭커와 에디터 프롬프트에 그대로 들어간다.

**자정 스탬프는 날짜다.** 시각이 자기 시간대 기준 정확히 00:00:00인 피드 날짜는 시각 없는 날짜로 보고 그날 23:59:59로 읽는다
(`parse_feed_published_date`). 웹 검색과 리서치의 날짜만 있는 값과 같은 규칙이다([§4.8](#48-websearch-web_searchpy)). 자정 UTC로 읽으면 그 글은
다음 날 실행의 윈도보다 앞이고 전날 실행보다 뒤라서 어느 다이제스트에도 실리지 않는다.

**본문이 짧은 피드 글은 페이지 본문으로 채운다.** 요약이나 한 줄 설명만 싣는 피드의 글은 랭커가 제목만 보고 점수를 매기고, 본문 없이 출고되면
그라운딩이 출처에 없는 주장을 모두 지워 한 문장만 남는다([결정 기록](decisions.md#장애에서-나온-규칙)). 그래서 랭킹 전에 Tavily extract
(`adapters.research_backends.extract_pages`, 요청당 20개)로 페이지 본문을 받아 더 길 때만 쓴다.

- 대상은 피드 문구(`content`나 `summary`)가 500자(`THIN_SUMMARY_MAX_CHARS`) 미만인 엔트리다. `content` 없이 `summary`에 글 전체를 싣는 피드의
  깨끗한 본문을 내비게이션과 푸터가 섞인 페이지 텍스트로 바꾸지 않기 위해서다.
- `content`를 잘라 싣는 피드도 채운다. 잘렸는지는 엔트리가 아니라 **피드 단위**로 본다.
  - 그 실행에서 피드 엔트리들의 `content` 텍스트 길이(마크업 제외) 중앙값이 500자 미만인 피드만 잘린 피드다.
  - 본문 전체를 싣는 피드의 짧은 속보는 원래 짧은 글이라 기사마다 페이지를 받지 않는다
    ([결정 기록](decisions.md#2026-12-13-rss-본문-보강의-잘린-본문-판정은-피드-단위로)).
- 잘린 `content`는 뉴스레터 피드가 유료 글의 미리보기를 싣는 모양이기도 하다.
  - 그래서 잘린 피드의 글은 추출하기 전에 랭커와 같은 유료 확인(`access_controlled(refusals=False)`)을 먼저 거치고, 유료라고 밝힌 페이지는
    추출하지 않는다.
  - 요약만 있는 글은 확인하지 않는다(한 실행에 한국 언론 호스트 몇 곳에 수백 건이라 WAF를 건드린다).
- 읽기 실패나 더 짧은 페이지는 피드 문구를 그대로 둔다. 요약만 싣는 피드가 많은 판(투자판)에서는 이 단계가 Tavily 크레딧의 대부분을 쓰고,
  크레딧 한도에 걸린 날에는 채우지 못한 채 제목만으로 랭킹한다.
- 페이지 본문은 피드 요약을 **대신하지 않고 뒤에 붙는다.** 뉴스 페이지는 메뉴와 다른 기사 제목으로 시작해서, 앞 1,500자(`ranking_text_max_chars`)만
  읽는 랭커가 남의 헤드라인으로 점수를 매긴다. 발행사가 쓴 리드가 맨 앞에 남는다
  ([결정 기록](decisions.md#2026-11-03-페이지-본문은-피드-요약-뒤에-붙인다)).
- 실행마다 채운 수, 잘린 `content` 수, 그중 유료로 빠진 수와 호스트별 페이지 확인 수를 로그에 남긴다.

**fan-out 상한(`max_concurrency`, 기본 5).** 한 번에 도는 fetch 수를 묶어 수집기의 최악 wall time을 계산 가능하게 둔다. 세마포어는 `collect()`
안에서, 다시 말해 실행 중인 루프에서 만든다(임포트나 `__init__`이 아니다). RSSHub와 같은 패턴이다.

**일시적 실패만 재시도한다.**

- 타임아웃과 전송 계층 실패, 일시적 상태 코드(429와 5xx)는 `fetch_feed_with_retry`가 `retry_async`로 `max_retries`(기본 3)까지 재시도하고,
  매 시도가 자기 `request_timeout`을 온전히 갖는다. 재시도가 없으면 한 번의 blip이 그 피드의 하루치 항목을 가져간다.
- backoff는 URL을 시드로 한 지터를 얹은 선형이다. 지터가 없으면 동시에 재시도하는 수십 개 피드가 상류가 레이트리밋한 바로 그 버스트로
  다시 뭉친다.
- 403이나 404, 파싱 불가 본문은 재시도해도 결론이 바뀌지 않으니 첫 응답에서 실패시킨다.

분류는 `adapters/collectors/base.py`의 `feed_status_failure(description, status)`와 `feed_parse_failure(description, bozo_exception)` 한 쌍이
소유하고 RSS와 Reddit, RSSHub가 함께 쓴다.

- 상태 코드는 `RETRIABLE_STATUS_CODES`(429와 5xx)로 판정한다.
- httpx의 `TimeoutException`과 나머지 `HTTPError`(DNS, reset, TLS)는 transient로 올리고, 진짜 malformed 문서만 영구 실패다.
- 이 구분이 없으면 DNS 한 번의 흔들림이 영구 파싱 실패로 분류되어 그 피드의 하루를 날린다.

**최악 wall time.** 피드당 `max_retries * request_timeout + 선형 backoff`이므로 기본값에서 `3*30s + (5s+10s)` = 105초다.

- 피드는 `max_concurrency`개씩 도니 수집기 전체는 `ceil(feeds / max_concurrency) * 105s`다.
- 이 곱은 다이제스트 Lambda의 15분 예산 안에 넉넉히 들어가야 하고, 넘칠 만큼 피드가 늘면 `max_concurrency`를 올린다.

**실패 신호.** 죽은 피드(HTTP 4xx/5xx, entries 없는 bozo)와 재시도를 소진한 타임아웃은 빈 결과가 아니라 예외로 올린다.
`gather_collector_results(raise_if_all_failed=True)`가 전 피드 실패일 때만 이를 승격시키니, 일부 피드 장애는 로깅 후 건너뛰고 전면 장애만 FAILED로
알린다.

### 4.4 네이버 증권 리서치 (`naver_research.py`)

stock.naver.com 리서치 페이지가 쓰는 공개 JSON(`/api/stockSecurity/researches/v2/{category}?index&size&startDate&endDate`)을 읽는다.

- 증권사 기업·산업·투자전략·경제(·채권) 리포트마다 증권사, (산업은) 애널리스트, (기업은) 종목, 투자의견, 목표주가, 날짜와 요약 본문이
  붙어 있어 본문 추출이 필요 없다.
- 평일 기업 리포트가 많아 투자판 후보 풀의 중심이 된다.

수집 규칙은 다음과 같다.

- **같은 종목·같은 날 기업 리포트는 한 건으로 묶는다.**
  - 증권사별 투자의견과 목표주가, 그 범위를 나열한다. 묶지 않으면 한 종목의 리포트들이 각자 랭킹 자리를 하나씩 차지한다.
  - 대표 URL은 nid가 가장 작은(먼저 나온) 리포트의 것이라, 그 리포트만 보고 먼저 실린 이야기를 URL 장부가 다음 날에도 알아본다.
  - 증권사 수는 서로 다른 증권사로 세고, 출처 키는 첫 증권사다.
- **날짜.** 요청 날짜는 실행 윈도의 서울 날짜이고, 리포트는 날짜만 있으니 그날의 끝(23:59:59)으로 찍어 아침 실행 윈도가 전날 리포트를 자르지
  않게 한다(내보내지 않은 반복은 괜찮고, 내보낸 것은 URL 장부가 막는다).
- **출처는 증권사마다 하나다**(`feed_url = naver-research:<증권사>`). `max_per_origin`이 한 증권사가 풀을 차지하지 못하게 한다.
- **링크는 걸지 않는다.**
  - 게시글의 출처 줄은 "<증권사> 리서치"이고 네이버 페이지 링크는 붙이지 않는다(항상 `CollectedItem.show_link=False` →
    `DigestItem.show_link`, Threads 렌더러와 저장용 `digest_text`가 URL을 뺀다).
  - 같은 URL이 다른 소스로 들어와 살아남아도 숨김은 유지된다.
  - `stock.naver.com`과 `finance.naver.com`은 웹 검색과 리서치 도구의 `read_url`에서도 제외한다.
  - robots.txt가 네이버 검색 봇 외에는 막고 네이버 약관이 AI 수집을 제한한다는 점은 운영자 판단으로 받아들였고([수집 원칙](#수집-원칙)),
    그 대신 링크를 걸지 않는다.
- **원문 보장 노트는 PDF 본문을 읽는다.** `pipeline.primary_quota`로 고른 노트는 상세 API(`/researches/v2/<분류>/<nid>`)가 알려 주는 첨부
  PDF(`attachUrl`, stock.pstatic.net)의 본문을 읽어 붙인다(`note_text`). 거부나 실패는 우회하지 않고 요약만 남긴다
  ([§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)의 '투자판은 원문 두 건을 싣는다').

### 4.4a AWS What's New (`aws_whats_new.py`)

주간 AWS AI/ML판의 유일한 소스다. aws.amazon.com/new 페이지가 쓰는 공개 JSON(`/api/dirs/items/search?item.directoryId=whats-new-v2`, 최신순, 한 쪽
100건)을 수집 창의 시작을 지날 때까지 넘겨 읽는다. 공지마다 제목(`headline`), 본문 HTML(`postBody`), 경로(`headlineUrl`), 게시 시각
(`postDateTime`), 태그(`tags[].id`)가 있다.

- `collectors.aws_whats_new.include_tags`에 적은 태그(AI 분류 `marketing-marchitecture#artificial-intelligence`와 Bedrock, SageMaker 같은 제품 태그)
  중 하나라도 붙은 공지만 남긴다. 키워드 추측이 아니라 AWS가 붙인 분류다.
- 쪽 경계에서 같은 공지가 두 번 나올 수 있어 URL로 한 번만 남긴다.
- 날짜를 읽을 수 없는 응답은 형식이 바뀐 것이라 소스를 실패로 본다.
- 출처 유형은 `ANNOUNCEMENT`이고, 모든 공지가 한 발행처의 것이라 출처 키는 첫 제품 태그다(제품이 없으면 공지마다 따로). 그래서 `max_per_origin`이
  한 서비스가 풀을 차지하지 못하게 한다. 출처 줄은 "AWS What's New"다.

### 4.5 Reddit (`reddit.py`)

공개 `.rss` 피드를 쓴다. Reddit이 셀프서비스 OAuth 앱 생성을 동결했고(Responsible Builder Policy) `.json` API는 데이터센터 IP를 차단했지만
`.rss` 피드는 열려 있다. 그래서 자격증명도 앱 등록도 필요 없고, Lambda에서도 직접 요청한다(프록시 경로는 없다).

**서브레딧 전부를 요청 한 번으로 받는다.** `https://www.reddit.com/r/A+B/{sort}/.rss?limit=…`다.

- 서브레딧을 하나씩 요청하면 두 번째 요청부터 429를 받아 수집을 자주 놓친다.
- 다중 서브레딧 피드는 하루치 전체를 돌려주며, 각 엔트리는 링크의 `/r/<sub>/comments/`(없으면 category 태그)로 서브레딧을 되찾는다.
- `limit`은 서브레딧당 상한이고 피드 순서(업스트림 랭킹)대로 그만큼만 남긴다.
- 요청은 늘 피드 최대치(100)로 보낸다. `limit × 서브레딧 수`로 보내면 붐비는 서브레딧이 자리를 채워 조용한 서브레딧이 상한에서 잘린다.
- 429는 재시도 가능한 오류로 분류되어 지터가 붙은 선형 백오프로 다시 시도한다.

**top 정렬은 `t=day`다.** Reddit의 창은 fetch 시각 기준이고 실행은 하루 간격이다. 더 넓은 창(`t=week`)은 지난주에 뜬 글이 오늘 글을 밀어내는
다른 랭킹이고, 실제 윈도는 `in_collection_window`가 어차피 다시 거른다.

**헬스.** 요청이 하나라서 실패는 소스 단위다. 재시도를 소진하면 예외가 올라가 FAILED가 된다. 피드에 한 건도 없는 서브레딧은 빈 입력으로 세고
`empty_rate_threshold`로 판정한다.

**트레이드오프.** RSS에는 `score`나 `num_comments` 같은 engagement 값이 없어서, Reddit 항목의 랭킹은 LLM의 품질 판단에 더 의존한다.

### 4.6 RSSHub (`rsshub.py`)

로컬 RSSHub 컨테이너로 X 피드를 읽고, S3에 사전 동기화된 스냅샷(`rsshub_items.json`, `scripts/sync_to_s3.py rsshub`가 적재한다)이 있으면 공유
`load_items_from_s3`로 그것을 쓴다. AWS에서는 RSSHub를 돌리지 않으니, park 파일을 쓸 수 없으면 라이브 수집을 시도하지 않고 원인("X park file
unusable, check the local sync")과 함께 FAILED가 된다.

계정별 fetch도 RSS와 같은 `fetch_feed_with_retry`를 쓴다.

- 매 시도가 자기 `request_timeout`을 갖고, 타임아웃은 빈 결과가 아니라 실패로 집계한다.
- RSSHub 자신의 HTTP 상태도 분류한다(429와 5xx는 재시도, 그 밖의 4xx와 파싱 불가 본문은 즉시 실패).
- 계정이 가장 많은 소스라 시도가 한 번뿐이면 blip 몇 개만으로 `error_rate_threshold`까지 밀린다.

계정은 X 사용자 이름 목록이다(`accounts: ["karpathy", ...]`).

- 다른 플랫폼 라우트는 쓰지 않으니 degraded 힌트는 늘 X 쿠키 만료를 가리킨다.
- 계정이 40개를 넘으니 `collect()` 안에서 `asyncio.Semaphore(max_concurrency)`로 상류에 대한 버스트를 막는다.

**헬스.** 실패한 계정과 빈 계정을 따로 세고 `error_rate_threshold`를 갖는다. 서비스 도달성(`_check_reachable`)은 OK인데 모든 계정이 실패하면
RuntimeError로 올려 FAILED로 알린다. 조용한 날과 구분하기 위함이다. 일부 실패는 허용한다.

### 4.7 YouTube (`youtube.py`)

AWS에서는 `scripts/sync_to_s3.py youtube`가 거주용 IP로 자막까지 수집해 적재한 `youtube_items.json`을 공유 `load_items_from_s3`로 먼저 읽는다.
없으면 `YOUTUBE_API_KEY`로 라이브 수집하고, 키도 없으면 채널 RSS로 폴백한다.

- **정규 영상 목록을 읽는다.** 채널의 `UULF…` 재생목록(정규 영상만, Shorts 제외)을 먼저 읽고, 그 목록이 없는 채널(`404 playlistNotFound`)만
  전체 업로드 `UU…`로 폴백한다. 전체 업로드 목록에서는 짧은 Short가 그 채널의 자리를 가져간다.
- **API 키 해석은 루프 밖에서 한 번만 한다.**
  - `collect()`가 park 파일을 확인한 뒤 `asyncio.to_thread`로 `resolve_secret`을 한 번 호출하고 결과를 `self.api_key`에 둔다.
  - lazy 프로퍼티로 두면 채널 fan-out 안에서 블로킹 SSM 호출이 이벤트 루프 스레드에서 돈다.
  - park 파일로 단축되는 경로는 SSM을 건드리지 않는다.
- **채널 ID 해석.** Data API의 `forHandle` 룩업으로 @handle을 canonical UC id로 해석한다(Lambda IP에서도 동작한다). 워치 페이지 HTML 스크레이프는
  데이터센터 IP에서 차단되니, API가 해석에 실패할 때만(예: @handle이 없는 URL) 폴백으로 쓴다.
- **자막 언어 폴백.**
  - 설정 언어(`transcript_language`)를 먼저 시도하고, 없으면 영상에 있는 아무 자막으로 폴백한다. 'en' 트랙이 없다는 이유만으로 본문이
    비면 안 된다.
  - 라이브(데이터센터 IP) fetch는 자막이 막혀 본문이 description으로 떨어지니 park 파일을 선호한다.
- **실패 신호.** API 거부(쿼터 소진, 키 폐기 등 non-200), 깨진 JSON, 채널 ID 해석 실패는 빈 결과가 아니라 예외다. 채널 하나의 실패는 허용하고,
  모든 채널이 실패할 때만 FAILED로 승격한다.
- **RSS 폴백도 공용 피드 경로를 탄다**(`fetch_feed_with_retry` + `parse_feed_entries(limit=_CHANNEL_FETCH_DEPTH)`). video id는 `yt_videoid`(없으면
  watch 링크)에서 읽어 item id로 쓰고, 읽히지 않는 항목은 버린다. 자막 조회와 canonical watch URL이 모두 그 id에서 나오기 때문이다.
- **헬스 임계는 수집기 config가 소유한다.** `record_run_health`와 `flag_degraded_park`는 임계를 인자로 받지 않고 `self.config`의
  `error_rate_threshold`와 `empty_rate_threshold`를 읽는다. 호출 지점이 임계를 빠뜨려 config 값이 무시되는 모양 자체가 없다.
- **다양성.** `max_videos_per_channel`(코드 기본값과 템플릿 3, AI판 원래 운영 배포 1)로 고빈도 채널이 후보 풀을 독점하지 못하게 한다.

### 4.8 WebSearch (`web_search.py`)

LLM 쿼리 정제(`RefineQueryPrompt`)를 곁들인 Tavily 검색이다.

- 트렌드 검색 묶음(`trend_searches`, AI판 템플릿은 `frontier_models`와 `industry`)마다 broad 쿼리를 돌린다.
- 정제 프롬프트가 그 결과 제목이 아직 다루지 않은 지난 하루의 주요 소식을 찾는 쿼리를 만든다.
- 정제 프롬프트는 오늘 날짜(`reference_time` 기준)를 받는다. 받은 기사를 보완하거나 고유명사를 쓰라는 지시는 받은 제목을 되풀이하거나 철
  지난 연도를 박았다([결정 기록](decisions.md#2026-10-11-웹-검색-쿼리-정제-프롬프트)).

`exclude_domains`(웹 검색 config에 하나)는 broad와 정제 검색 모두에 Tavily의 `exclude_domains`로 넘어간다.

- 정제 쿼리는 어떤 트렌드 검색에도 속하지 않아서 트렌드별 필드로는 그 검색에 닿지 않기 때문이다.
- 콘텐츠 팜과 원문을 AI로 다시 쓴 사이트를 여기에 둔다. 재작성본은 본문이 더 길어 원문을 이기고 실린다.
- 결과가 채용 공고와 포럼 글뿐인 쿼리는 두지 않고, 연구 소식은 연구소 블로그 피드, 연구자 글과 논문 리뷰, 연구자 X 계정이 덮는다
  ([결정 기록](decisions.md#2026-11-02-ai판-소스-재검토)).

**날짜 파싱.** `_parse_date`는 tz 없는 ISO 문자열을 UTC로 정규화한다. naive datetime을 tz-aware cutoff와 비교하면 TypeError가 나고, 그 예외는
결과를 조용히 드롭한다.

- 날짜만 있는 값(`2026-07-10`)은 **다이제스트 시간대(`aws.timezone`) 기준 그날 23:59:59**로 읽는다.
  - 그 순간은 그날 윈도(그날 다음 자정에서 끝난다)와 다음 날 윈도 양쪽에 들어가므로, 그날 실행 뒤에 발행된 결과도 다음 실행에서 실리고
    재수록은 URL 원장이 막는다.
  - 00:00으로 읽으면 다음 날 윈도보다 앞이 되어 어느 실행에도 실리지 않고, 23:59:59 UTC로 읽으면 그날 윈도 밖이라 당일 뉴스가 하루 늦게 실린다.
- RFC 2822 폴백에서 `-0000`처럼 시간대가 없는 값은 호스트 로컬 시간이 아니라 UTC로 읽는다.

**쿼리 재시도는 결과가 바뀔 수 있는 실패만 대상으로 한다.** 타임아웃(`asyncio`와 Tavily 양쪽)과 전송 계층 오류(`httpx.HTTPError`)다.

- 폐기된 키나 401, 사용량 초과는 판정이라 첫 응답에서 끝낸다.
- `retry_on`을 `(Exception,)`으로 두면 그런 판정에도 쿼리마다 세 번씩 시도해 시간을 태우고, 헬스가 DEGRADED를 보고하는 시점이 그만큼 늦어진다.
- RSS와 YouTube의 재시도 조건이 좁은 것도 같은 이유다.

### 4.9 동시 실행과 헬스

`gather_collector_results(tasks, labels, raise_if_all_failed=False)`가 작업을 동시 실행하고 작업별 예외를 로깅한 뒤 건너뛴다.

- 반환값이 평탄한 리스트가 아니라 `CollectorRunResult(items, total, failed, empty)`인 것이 핵심이다. 몇 개의 입력이 응답했는지가 항목과 함께
  흘러야 40개 피드 중 2개만 답한 실행을 건강한 실행과 구분할 수 있다.
- `raise_if_all_failed=True`면 모든 작업이 실패했을 때만 RuntimeError를 올려 소스가 EMPTY가 아니라 FAILED로 분류되게 한다. 부분 실패는
  그대로 허용한다.
  - RSS와 YouTube, web_search가 쓴다. Reddit은 요청이 하나라 그 실패가 곧 소스 실패다.

`BaseCollector.record_run_health(total, failed, empty, what, hint)`와 `flag_degraded_park(parked, ...)`는 임계 중 하나라도 걸리면 `degraded_detail`을
세운다.

- 같은 카운트를 `run_meta`(park-meta 키)에 남겨 sync 스크립트가 항목과 함께 park하게 한다.
- 모든 수집기가 이 한 구현을 쓴다. 소스별 사본을 두면 한 소스만 반쪽 상태를 보고하고 나머지는 침묵한다.
- 이 메서드들은 보고만 하고 어떤 항목도 거르지 않는다.

`application.digest_pipeline.run_collectors_with_health(config, sources)`는 진입점이 `bootstrap.collectors`로 만든 (이름, 수집기) 쌍을 동시에 돌리고
`HealthReport`([§8](#8-헬스-체크와-알림))를 반환한다.

**수집 윈도는 순수 함수가 소유한다.** `application.digest_pipeline.resolve_digest_window(config, date_arg)`가 다이제스트 날짜와 reference time을
함께 돌려준다.

- reference time은 `config.aws.timezone` 기준으로 다이제스트 날짜 **다음날** 자정이고, 모든 수집기의 `lookback_hours`가 거기서부터 거슬러 센다.
- 그래서 19:00 KST 실행도 그날 전체를 보고, `--date`로 지난 날을 재실행하면 지금 끝나는 윈도가 아니라 그날이 가졌던 윈도를 본다.
- CLI와 다이제스트 Lambda가 이 한 함수를 공유한다. 사본이 갈라지면 두 경로가 서로 다른 다이제스트를 만든다.
- 이 앵커가 `lookback_hours`의 하한을 정한다([§3.1](#31-collectors)).

## 5. 파이프라인

### 5.1 집계기 (`aggregator.py`)

URL로 먼저, 그다음 정규화된 제목으로 중복을 제거한다.

- 제목 정규화(`normalize_title`)는 앞머리의 `RT 이름:`을 떼므로 셀프 리트윗이 원문과 겹친다. 겹치면 본문이 접두어만큼 긴 리트윗이 아니라 원문을 남긴다.
- RSSHub가 긴 X 제목을 잘라 리트윗과 원문의 제목이 달라진 경우는 여기서 합치지 않는다.
- 같은 사건의 두 항목은 에디터가 하나만 남긴다([§5.4](#54-다이제스트-생성기-digest_generatorpy)).

**URL 정규화.** 모듈 레벨 `normalize_url`이 같은 기사가 https 기준으로 일치하게 만든다. cross-day 원장도 같은 정규형을 쓴다.

- scheme과 host case, trailing slash, 추적 파라미터(`utm_*`, `fbclid`, `ref` 등), fragment를 접는다.
- 경로의 비ASCII 퍼센트 인코딩(한글 슬러그)을 푼다.
- `%2F`, `%3F`, `%23` 같은 예약 문자는 풀지 않는다. 풀면 다른 경로가 합쳐지고 두 번 정규화한 결과가 달라진다.

공유 링크 호스트도 접는다.

- `twitter.com`과 `mobile.twitter.com`은 `x.com`, `old.reddit.com`은 `reddit.com`, `m.youtube.com`은 `youtube.com`이 된다.
- `youtu.be/ID`, `youtube.com/shorts/ID`, `youtube.com/live/ID`는 `youtube.com/watch?v=ID`가 된다.
- `x.com/<사용자>/status/ID`는 `x.com/i/status/ID`가 된다. 핸들은 대소문자를 가리지 않고, `/i/status/ID`도 같은 글이다.
- 한 호스트에서만 공유 표시인 파라미터는 그 호스트에서만 뗀다. `x.com`의 `s`와 `t`, `youtube.com`의 `si`, `feature`, `t`다. 0:30부터 공유한
  영상도 같은 이야기다. 다른 사이트의 `feature`는 의미가 있는 값일 수 있어 남긴다.

원장 키는 읽을 때 다시 정규화한다. 예전 규칙으로 저장된 키도 지금 규칙의 키와 맞아야, 스냅샷을 읽지 못한 날에도 어제 이야기가 다시 들어오지 않는다.

**`item_id` 충돌은 새 id로 푼다.** 랭커는 점수를 `item_id`로 묶는다. 서로 다른 두 스토리가 같은 id를 가지면(두 피드의 맨 RSS GUID `"1234"` 같은 것)
하나로 합쳐지고 다른 하나는 조용히 사라진다. 그래서 dedup 뒤에 이미 본 id가 또 나오면 정규화 URL로 id를 새로 만든다.

**cross-day dedup.** `aggregate(items, exclude_urls=...)`에서 호출자(`run_pipeline`)가 넘긴 정규화 URL 집합(최근 발행 기사들)을 랭킹 이전에 제외한다
([§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)).

- 같은 스토리가 며칠 간격으로 재요약되지 않게 하고, 랭커 토큰도 아낀다.
- 핀 항목(`--pin-url`)은 URL과 제목 dedup을 모두 우회한다. 사용자가 오늘 명시적으로 요청한 URL이니, 최근 발행됐거나 제목이 겹쳐도 살아남아 랭커의 핀 복구 단계까지
  가야 한다.

**중복이 걸리면 품질로 승자를 고른다**(`_pick_survivor`). 순서는 다음과 같다.

1. 핀이 먼저
2. 그다음 리트윗보다 원문
3. 그다음 본문이 더 긴 쪽
4. 그다음 먼저 온 쪽

- 얇은 Reddit `.rss` 링크 포스트가 같은 기사의 전문 RSS나 웹 항목을 수집 순서만으로 밀어내면 안 된다. 랭커와 다이제스트가 읽는 것은 승자의 `text`다.
- 동점이면 먼저 온 것을 유지해 결정성을 지킨다.
- 패자의 메타데이터는 승자에 없는 키만 채우니 origin이나 engagement 값이 덮어써지지 않는다.

### 5.2 랭커 (`ranker.py`)

**입력 포맷.** 항목을 engagement와 origin을 포함해 포맷팅한다.

- `Origin` 줄은 `format_origin_label`이 만들고 web-search 항목도 포함한다. 프롬프트가 "Source Authority"를 채점하는데 web 항목만 매체명이 빠지면 콘텐츠 팜과
  통신사 기사가 구별되지 않는다.
- URL 호스트를 쓰며 `resolve_origin_key`와 똑같이 `netloc`에서 `www.`만 제거한다. 도메인 권위 표도, PSL 로직도 없다.
- Tavily의 relevance score는 넣지 않는다. 검색 적합도는 소스 권위가 아니다.

**점수 산출.** `ranking` 단계 모델(코드 기본 Sonnet 5.5, AI판 템플릿은 Opus 5.5)로 `RankingPrompt`를 병렬 배치 호출하고 점수를 `Rankings` 제약
출력으로 받는다.

- 프롬프트는 점수와 근거만 묻는다. 카테고리나 동일 사건 중복 페널티는 묻지 않는다.
- 같은 사건은 에디터가 하나만 고른다. 배치 경계에 따라 달라지는 페널티는 배치가 다른 두 항목을 둘 다 통과시킨다.

**배치 재시도와 fan-out 상한.**

- 각 배치의 Converse 호출은 `retry_async`로 재시도한다(`ranking_max_retries` 기본 3, `ranking_retry_backoff_sec` 기본 5초 선형 백오프). 재시도 없이 `[]`로
  삼키면 한 번의 스로틀이나 일시적 5xx가 경고 한 줄만 남기고 후보 40건을 그날 풀에서 지운다.
- 동시에 in-flight 배치 수를 `ranking_max_concurrency`(기본 4)로 묶어 큰 날에 스스로 ThrottlingException을 유발하지 않게 한다.
- 세마포어는 `rank()` 안, 실행 중인 루프에서 만든다.

**전면 실패만 승격한다.**

- 재시도까지 실패한 배치가 있으면 ERROR로 남기고 사라진 후보 수까지 로그에 적은 뒤 나머지 배치 결과로 계속 진행한다.
- 모든 배치가 실패했을 때만 RuntimeError로 올려 실행이 FAILED로 잡히게 한다(`gather_collector_results(raise_if_all_failed=True)`와 같은 규칙).
- 같은 판정을 `ContentRanker.health`(`RankingHealth`)에 남겨 `run_pipeline`이 `DigestResult.ranking_health`로 실어 보내고, 다이제스트 Lambda가 파이프라인
  이후에 별도 SNS 알림으로 게시한다([§8](#알림)). 배치 하나가 사라진 다이제스트도 겉보기엔 정상이기 때문이다.
- 아무것도 채점되지 않은 배치는(아래) RuntimeError로 올린다. 여기서 `[]`를 반환하면 `RankingHealth`가 깨끗해 보이고, 후보 한 배치가 사라진 날에도 알림이
  침묵한다.
- 핀 복구 경로는 그대로 돌아 그 배치의 핀을 `min_score`로 되살린다.

**응답은 배치 안 번호로 항목을 가리키고, 유일하게 접는다(`_rankings_to_items`).** 프롬프트는 항목마다 `=== Item N ===` 머리만 붙이고 id 필드는 싣지
않는다. 모델은 `"item": N`으로 답한다. 응답은 Bedrock의 JSON 스키마 제약 출력(`Rankings`, `method="json_schema"`)으로 받아 번호는 항상 정수다
([결정 기록](decisions.md#2026-10-랭킹-응답은-json-스키마-제약-출력)).

- 스키마는 숫자 범위를 걸 수 없어 0..1 밖의 점수는 `RankedItem` 검증이 그 항목만 버린다. 범위를 벗어난 번호는 그 항목만 건너뛴다.
- 0번이 하나라도 있으면 0부터 센 응답으로 보고 응답 전체를 버린다. 0부터 세면 다른 번호가 모두 한 칸씩 어긋나기 때문이고, 그 배치는 반으로 나뉘어 다시
  채점된다.
- 입력 항목당 `RankedItem`은 최대 하나이고 첫 항목이 이긴다. 접지 않으면 모델이 한 항목을 반복하고 다른 하나를 빠뜨렸을 때 다음 문제가 생긴다.
  - `len(ranked) == len(items)`가 되어 빠진 항목이 보이지 않는다.
  - `items_scored`가 실제 풀보다 커진다.
  - 에디터가 같은 스토리를 두 번 받는다.
- 빠진 항목은 다시 묻지 않고 경고로 남겨 `items_lost`에 센다. 제약 출력 뒤로는 항목이 빠지는 일이 사라져 재질의를 두지 않는다.

**아무것도 채점되지 않은 배치는 반으로 나눠 한 번 다시 매긴다.**

- 스키마 밖의 답(산문, 빈 응답)은 파싱 오류와 함께 모델의 원래 응답으로 돌아온다(`include_raw=True`). `_score_batch`는 그 응답의 중단 이유(`stopReason`)와
  출력 토큰 수를 경고로 남긴 뒤 재시도하지 않고 빈 결과로 돌린다(스키마 밖의 답은 `OutputParserException`이 된다).
- 같은 배치를 그대로 다시 물으면 원인이 된 항목도 그대로라 다시 실패한다. 반씩 나눠 매기면 문제 항목이 든 절반만 잃는다.
- 재귀로 계속 나누면 모든 배치가 실패하는 날 호출이 항목 수의 몇 배로 불어 Lambda 시간을 넘기므로 한 번에 그친다.
- 절반이 실패한 배치는 `batches_partly_lost`로 세어 랭킹 상태를 DEGRADED로 만든다. `items_lost`는 점수를 받지 못한 모든 후보를 센다.

**배치 구성(`_make_batches`).**

- 항목 수(`ranking_batch_size`)만 상한으로 쓴다. `ranking_batch_size` x `item_text_max_tokens`(40 x 10k)는 1M 창에 한참 못 미치므로 토큰 예산 상한은 항목마다
  CountTokens 호출만 늘린다.
- 배치 본문 포맷(항목별 truncate)은 동기 CountTokens를 부르므로 `asyncio.to_thread`로 돌린다. 루프에서 돌리면 병렬 배치가 사실상 직렬이 된다.
- 수 상한은 배치마다 고르게 나눈다(`ceil(n / ceil(n / ranking_batch_size))`, 41건이면 20/21). 꽉 채워 자르면 1건짜리 꼬리 배치가 비교 대상 없이 혼자 채점된다.
- 항목은 `item_id`의 **해시** 순으로 배치에 넣는다. 배치 구성이 결정론적이면서 소스와 문자 체계가 섞인다. `item_id` 자체로 정렬하면 한 피드의 글이 한 배치에
  몰린다.

**최근 다이제스트 제목을 랭커도 본다.** `rank(..., recent_titles=...)`는 `run_pipeline`이 에디터에게 주는 것과 같은 `_recent_story_titles(snapshots)`
(1일 전부터 `RECENT_TITLE_DAYS`=14일 전까지의 출고 스토리 제목)를 받아 RankingPrompt의 *Already in recent digests* 블록에 넣는다(`format_recent_titles`).

- 새로움 기준은 목록에 있는 스토리를 실질적 새 진전이 없으면 재탕으로 본다. AI판은 전문가가 다이제스트에 없던 추론이나 데이터를 더한 해설도 새 것으로 보고,
  요약과 정리는 재탕으로 둔다.
- URL 원장은 정확한 URL만 맞춘다. 다른 매체나 주간 정리로 돌아온 같은 사건은 랭커가 볼 근거가 없으면 높은 점수로 풀에 들어온다
  ([결정 기록](decisions.md#2026-10-11-최근-제목을-랭커와-에디터에)).
- 정보일 뿐 필터가 아니다.

**후보 풀과 품질 우선 선정.** `rank(items, select_count)`는 `top_n + digest_candidate_buffer`(기본 5 + 7 = 12)개의 후보 풀을 고른다.

- 소스 슬롯과 origin 상한은 이 **풀**을 채우는 데 쓰여서, 각 소스의 `min_score` 이상 최선 항목이 에디터 앞에 놓인다.
- 실제로 나가는 `top_n`개는 에디터가 풀에서 가장 강한 서로 다른 이야기를 골라 정한다. 보장 자리를 출고분에 강제하지 않는다. 강제하면 링크뿐인 글이 더 강한 보고서를
  밀어낸다([결정 기록](decisions.md#2026-10-품질-우선-선정-보장-자리는-후보-풀에만)).
- 다양성은 풀이 보장하고 품질은 에디터가 정한다. 예외는 운영자가 정한 투자판의 원문 두 건이다(`primary_quota`, [§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)).
- 버퍼가 7인 이유: 같은 출시를 연구소와 뉴스레터, X 계정 둘이 따로 올리면 제목·URL 중복 제거로는 묶이지 않는다. 버퍼가 작으면 풀에 서로 다른 이야기가 `top_n`개뿐인
  날이 생긴다.

임계 아래 항목을 구제하는 장치는 두지 않는다(그런 장치는 루브릭이 저가치라 부르는 0.6 미만 항목만 넣었다). 슬롯 보유 소스에 임계 이상 항목이 없으면 그
자리는 fill 패스가 다음 항목으로 채운다.

**선정과 다양성 (`_apply_source_slots`).**

1. `source_slots`로 소스별 기본 슬롯을 config 순서대로 채운다.
2. 나머지 풀은 점수 순으로 채우되 `max_per_origin`으로 한 origin 키가 차지하는 항목 수를 제한한다.
3. 그래도 모자라면 origin마다 **하나만 더**(`max_per_origin + 1`), 2단계가 받아들인 항목의 최저 점수보다 **높은** 항목만 버퍼까지 받는다. 조용한 날 캡이
   반쯤 빈 풀 밖에 더 높은 점수의 다른 이야기를 남기지 않게 하려는 것이다([결정 기록](decisions.md#2026-12-13-조용한-날-빈-자리는-더-높은-점수에게)).
4. 그래도 모자라면 점수와 상관없이 origin 캡을 풀고 채우되, 고정 URL(pin)과 합쳐 실릴 `top_n`개가 될 때까지만 푼다(핀이 둘이면 `top_n - 2`개). 버퍼까지
   채우려 풀면 대량 발행처가 조용한 날의 풀을 차지한다([결정 기록](decisions.md#2026-11-03-큐레이션-재검토-실리는-것은-랭킹-기준이-정한다)).

수집기(소스) 단위 상한은 없다.

- "rss"는 여러 매체를 묶고, 매체 단위 다양성은 `max_per_origin`이 이미 지킨다. 수집기당 상한을 두면 더 높은 점수의 항목이 풀 밖에 남고 낮은 항목이 들어온다
  ([결정 기록](decisions.md#2026-10-품질-우선-선정-보장-자리는-후보-풀에만)).
- 슬롯은 판 설정에서 소스별로 뺄 수 있다. AI판 템플릿은 Reddit 슬롯이 없다. 개인 모델 튜닝 글이 매일 그 자리를 차지했고, Reddit 글은 점수로 들어온다.
- 유료 글이 섞인 뉴스레터는 후보 풀의 유료 확인이 유료 글을 뺀다([수집 원칙](#수집-원칙)).

origin은 `resolve_origin_key`로 해석한다.

- YouTube는 channel_url, Reddit은 subreddit, X는 author이고, RSS와 Web은 기사 URL의 호스트(`urlparse().netloc`에서 `www.` 제거)다.
- RSS를 feed_url로 나누면 한 매체의 피드 여러 개가 각자 origin이 되어 `max_per_origin`을 우회한다. URL이 없는 RSS 항목만 feed_url을 쓴다.
- PSL이나 등록가능도메인 휴리스틱을 쓰지 않으니 서브도메인은 별개 origin이다.
- 모든 소스(리서치는 증권사, AWS 공지는 제품 태그)에 키가 있어야 한다. 한 소스만 키가 비면 그 소스의 항목이 origin 캡을 전부 우회한다.

**한 이야기는 한 자리다 (`_story_groups`).** URL과 제목 중복 제거는 같은 이야기를 여러 매체가 쓴 경우를 잡지 못해, 한 이야기가 풀 여러 석을 차지한다.

- 랭킹 배치마다 같은 사건을 깎는 방식은 배치 경계 때문에 일관되지 않다. 그래서 모든 배치가 끝난 뒤 기준을 넘은 후보 전체(점수순 상위 120)의 제목과 출처를
  `story-groups` 단계 모델에 한 번 보내 같은 이야기 묶음만 받는다(`StoryGroupPrompt`).
- 묶음은 origin 캡처럼 자리 배정의 상한 키로만 쓴다. 한 이야기는 한 자리이고, 조용한 날 풀이 모자라면 origin 캡보다 나중에 푼다.
- 후보(핀 포함)가 `top_n`개 이하인 날에만 부르지 않는다. 풀 자리가 남는 날에도 한 기사를 여러 지역 매체가 올려 석을 나눠 가질 수 있기 때문이다.
- 실패하면 묶음 없이 채운다.
- 같은 점수는 id의 해시로 정렬한다. 원래 id 순서로는 한 소스의 id가 매번 앞서 풀 경계의 동점을 가져간다.

**`source_slots: {}`도 origin 캡을 잃지 않는다.** 슬롯이 비었을 때 `above_threshold[:limit]`로 조기 반환하면 `max_per_origin`이 슬롯과 함께 사라져 한
피드가 그날 전부를 차지할 수 있다. 그래서 보장 슬롯 패스만 비고, fill 패스는 그대로 돈다.

**저자별 가산 보정은 없다.** origin별 가중 nudge를 두지 않는다.

- 모델 점수가 0.02–0.05 단위로 양자화되어 나와 작은 nudge는 거의 정확한 동점만 가른다. 그 대가로 손으로 관리하는 핸들 allowlist와 경고 경로가 생긴다.
- 권위는 프롬프트의 *Source Authority* 기준이 이미 판단한다. 같은 신호를 두 곳에서 판단하지 않는다.

**핀 항목도 캡에 계수한다.** 핀은 `rank()`가 앞에 붙이고 이 fill을 통과하지 않으니, 카운터에 반영하지 않으면 핀과 같은 origin의 항목이 나란히 실린다. 그래서
카운터를 핀으로 먼저 채운 뒤 나머지를 채우고, 캡 때문에 미달이 되면 완화 패스가 핀과 합쳐 `top_n`개가 될 때까지만 메운다.

### 5.3 트렌드 트래커 (`trend_tracker.py`)

구조화된 `trends.json`을 유지한다. slug id와 증거 리스트를 가진 `Trend` 객체들이다. 보존 기간이 지나면 삭제, momentum 감쇠 랭킹, active 캡이 전부 여기 있고,
자세한 규칙은 [§7.1](#71-트렌드--구조화-trendsjson)에 있다.

- 갱신은 다이제스트를 쓴 뒤 돌고 실패해도 그날 게시를 막지 않는다. 트렌드는 다음 날 lead의 재료일 뿐이라, 갱신의 모델 호출이나 S3 쓰기 하나가 스로틀되어 비용을 다
  치른 다이제스트가 저장도 게시도 되지 않으면 안 된다.
- 분류기는 lead와 implication이 아니라 스토리의 제목과 본문만 받는다. 에디터의 주장을 받으면 그 주장이 트렌드가 되어("the digest cautioned ...") 다음 날 lead의
  흐름으로 되돌아온다.

### 5.4 다이제스트 생성기 (`digest_generator.py`)

`digest` 단계 모델(Sonnet 5.5, [§6](#모델-팩토리))로 `DigestPrompt`를 호출해 구조화 `DigestContent`를 얻는다. Pydantic 모델이며 `lead`와, 각각 title, url,
source_tag, metrics, body, implication을 가진 `items[]`로 이루어진다. 헤드라인은 늘 `items[0]`이다.

**항목 스펙은 메뉴가 아니다.** `implication`의 요구는 하나다. 업계 일반론이 아니라 **이 스토리에** 서는 입장과 원문이 말하지 않는 것을, 독자가 써먹을 수
있게(무슨 뜻인지, 무엇을 지켜볼지) 친근하고 쉬운 말로 쓰는 한국어 한 문장이다.

- 비꼬지 않는다. 입장 문구를 빼고 말투만 친근하게 하면 통찰을 잃는다([결정 기록](decisions.md#2026-12-13-친근한-문체2차안-두-판-모두-운영자-결정)).
- '미검증', '자체 보고' 같은 단서까지 중요한 단서는 본문에 둔다.
- 금지 목록(조건절, `~수 있다`)으로 정의하면 모델이 단서 절로 방어하고, 형태를 여러 개 제시하면 그중 가장 안전한 조건부 헤지를 고른다.
- 표어형 마무리를 피하려고 `KOREAN_STYLE_RULES` 첫 줄은 "한국어로 먼저 쓴다: 구체적인 주어와 동사, 추상명사를 주어로 세우지 않는다"이다
  ([결정 기록](decisions.md#2026-10-implication-스펙-이-스토리에-대한-입장-한-문장), [2026-11-02](decisions.md#2026-11-02-implication은-덧붙이는-말-한국어로-먼저-쓴다)).

`body`도 고정 문장 수가 아니다. 고정하면 다섯 항목이 한 템플릿을 다시 채운 것처럼 읽힌다.

- `body`는 분야 밖의 똑똑한 친구에게 설명하듯 맥락(누구이고 어떤 문제인지), 일어난 일, 왜 중요한지를 항목 예산 안에서 쓴다.
- 용어는 처음 나올 때 쉬운 말로 풀거나 빼라는 지시는 `body` 설명 안이 아니라 Rules 목록 한 줄에 둔다(설명 안에서는 지켜지지 않는다).
- 대상 독자(`digest_audience_description`, `visual_audience_description`)는 '엔지니어와 호기심 있는 비전문가'이고, 기사 선별(`ranking_audience_description`)은
  품질 기준을 지키려고 더 전문적인 독자 기준으로 둔다.
- 보이스에는 SF식 여담이나 신조 한 줄 같은 선택 양념을 두지 않는다(수수께끼형 비유의 출처였다)([결정 기록](decisions.md#2026-10-26-body-스펙-맥락-일어난-일-왜-중요한지)).

**프롬프트는 줄이는 방향으로만, 판정을 거쳐 바꾼다.** 이 프롬프트에 규칙을 더하는 방향은 출력을 나쁘게 만들었고, 단순화도 진 적이 있다. 프롬프트 변경은
단순화하거나 구조를 바꾸면서 저장된 날에 대한 블라인드 양순서 판정(`scripts/eval_harness.py`, [§5.6](#56-데일리-비주얼-daily_visualpy))을 이겨야 반영한다.
짧아진 항목은 Threads 500자 캡에도 유리하다.

**LLM은 산문만 쓴다.** lead와 title, body, implication만 모델이 작성하고 source tag와 metrics는 코드(`_fill_source_metadata`)가 URL로 매칭해 채운다.

- 매칭 키는 집계기의 `normalize_url`이다. 에디터가 URL을 되쓸 때 생긴 trailing slash나 http에서 https로의 차이, utm 파라미터 때문에 소스 줄이 사라지면 안 되기
  때문이다.
- 매칭된 항목의 URL은 에디터가 되쓴 값이 아니라 수집한 URL로 바꿔 싣는다(산문 예산도 그 URL로 계산했다).
- 수집한 URL에서는 집계기가 마케팅 파라미터(`utm_*`, `fbclid`, `gclid`, `mc_*`)만 미리 떼고(`strip_tracking_params`) 나머지 쿼리는 바이트 그대로 둔다. 디코딩해
  다시 인코딩하면 EUC-KR 쿼리가 깨지고, `ref=`가 브랜치를 고르는 링크도 있다.
- 게시물 마크업은 모델이 아니라 `domain/renderers.py`가 만든다([§5.5](#55-threads-렌더링-domainrendererspy)).

**매칭되지 않는 항목은 독자에게 가지 않는다.** 어떤 후보와도 매칭되지 않는 항목은 에디터가 만들어 낸 스토리이거나 정규화로도 복구 못 할 만큼 URL을 망친
것이다. 드롭하고 ERROR로 남긴다.

- 통과시키면 자기 host가 태그로 붙어 실리고, 게시된 URL 원장에도 기록되어 TTL 동안 **진짜** 기사를 억제한다.
- 그것이 헤드라인이면 `DigestContentError`로 emission 자체를 거부한다. lead와 데일리 비주얼이 둘 다 `items[0]`을 두고 쓰이므로 건질 것이 없고, 호출자의 재질의가
  해결책이다(그래서 트림과 매칭이 재시도 클로저 안에 있다).
- 매칭은 트림보다 먼저 돈다. 트림이 먼저면 URL이 망가진 항목이 자리를 차지한 채 버려져 한 편 모자란 다이제스트가 나간다.
- 같은 후보로 매칭되는 두 번째 항목도 드롭한다(같은 스토리가 두 번 게시된다).
- 핀도 `normalize_url`로 비교한다.
- 이 함수는 살아남은 스토리별 소스 항목을 반환해서 그라운딩이 실제로 실린 것만 보게 한다.

**파싱 견고성 (`_parse_content`).**

- LLM JSON은 `parse_json_from_llm_output`으로 파싱한다(`strict=False`로 두어 문자열 값 안의 raw 제어문자를 허용한다).
- items는 개별 검증해, url이나 body가 빠진 항목 하나는 그 항목만 스킵하고 나머지를 유지한다.
- 단 `items[0]`(헤드라인)이 검증에 실패하거나 lead가 없거나 JSON이 통째로 깨지면 `DigestContentError`를 raise한다.
- 스토리 없는 minimal 폴백을 두지 않는다. 그런 다이제스트는 정상 게시로 통과해 버린다([결정 기록](decisions.md#장애에서-나온-규칙)).
- 호출자가 `digest_max_retries`만큼 재질의하고, 계속 실패하면 실행 자체가 실패로 남아 깨진 게시물이 나가지 않는다.

**JSON 키 순서가 load-bearing이다.** 프롬프트는 `items`를 먼저, `lead`를 마지막에 요청한다. 이미 쓴 스토리에 대한 논평으로 lead를 쓰게 만드는 장치이고,
헤드라인 reply와의 단어 겹침이 0.21–0.41에서 0.03–0.21로 떨어졌다.

- lead 스펙도 같은 이유로, `items[0]`의 implication이 이미 한 말이 아닌 논지(트렌드 재료가 뒷받침할 때 그 더 넓은 흐름)를 세우라고 한다.
- 트렌드에서 끌어오라고 못 박으면 lead가 매일 같은 트렌드로 끝나고, 뜻만 물으면 lead와 바로 아래 reply가 같은 논지를 연달아 말한다
  ([결정 기록](decisions.md#2026-10-lead-스펙-헤드라인-implication이-아직-하지-않은-논지)).
- 헤드라인 번호는 받지 않는다. 헤드라인은 늘 `items[0]`이라 에디터가 lead와 비주얼을 서로 다른 스토리로 가리킬 수 없다.

> **주의.** `DigestContent`의 필드 선언 순서(lead, items)에 맞춰 프롬프트 키 순서를 되돌리지 않는다. 모델은 쓰는 순서대로 생각하니 그 '정리'는 겹침 회귀다.

**예산은 코드가 계산해서 넘긴다.** 항목 산문 예산은 추정치가 아니라 코드가 소유한 고정 파트에서 파생한다(`_item_prose_budget`은 `THREADS_MAX_POST_CHARS`에서
그 항목의 `URL + 소스 줄 + 빈 줄 구분자`, 곧 `threads_item_overhead_chars`를 뺀 값이다).

- 예산은 **후보마다 따로** 계산해 `PROSE BUDGET`이라는 코드 소유 필드로 붙여 보낸다. 후보 전체의 최악 오버헤드로 숫자 하나를 프롬프트에 박으면 URL이 짧은 항목도
  가장 긴 URL 기준 예산을 받아 마지막 문장을 잃는다.
- 이 숫자에는 에디터가 쓰는 title도 들어간다. body와 implication만 세면 한국어 제목이 예산 밖에서 소비된다.
- 이 계산 위에 덧씌우는 고정 상한은 없다(URL이 짧은 항목은 약 440자를 받는다).
- lead도 예산을 받는다(`_lead_budget`은 500에서 코드가 앞에 붙이는 카운트다운 문장의 길이를 뺀 값이다).

캡과 계산에 쓰는 채널 무관 프리미티브는 `shared`와 `domain`에 둔다.

- `shared/constants.py`의 `THREADS_MAX_POST_CHARS`(500)와 `THREADS_POST_SEPARATOR`
- `domain/formatting.py`의 `split_sentences`, `truncate_at_word`, `strip_markup`, `threads_item_overhead_chars`

예산 계산이 `domain/renderers.py`의 private 헬퍼를 부르면 파이프라인이 출력 채널의 내부 이름에 의존하게 되고, 500이라는 같은 숫자가 렌더러와 게시기에 따로 박힌다.

**target_count와 반복 방지 입력.** `generate(..., recent_leads=..., recent_titles=...)`으로 함께 넣는다.

- `target_count`는 기본적으로 `min(top_n, 후보수)`다.
  - 사용자가 `top_n`보다 많은 URL을 핀하면 헤드라인 1개와 전체 핀을 담도록 올려서 핀도 헤드라인도 트림에 밀리지 않게 한다.
  - 에디터는 후보 풀에서 가장 강한 `target_count`개의 서로 다른 스토리를 고르고, 모델이 초과 emit하면 코드가 트림한다(`_trim_keeping_pinned`는 결정론적 상한이고,
    items[0] 헤드라인을 우선 보존한 뒤 나머지 슬롯에 핀을 보존한다).
- 같은 사건을 다룬 후보가 둘이면 더 충실한 하나만 남기고 그 글만으로 쓴다. 병합하면 그라운딩이 게시되는 URL의 원문만 보니 다른 후보에서 온 사실을 "근거
  없음"으로 지워 귀속이 틀어진다([결정 기록](decisions.md#2026-10-같은-사건의-두-후보-병합-대신-하나만)).
- `recent_leads`는 최근 lead를 "이 논지는 되풀이하지 말라"는 뜻으로 보여 준다. 특정 문구를 금지하지 않고 일반화하는 방식이다.
  - 각 lead의 **마지막** 문장만 보여 준다. lead는 첫 문장에서 스토리 이름을 대고 마지막에 논지를 놓으니, 되풀이하면 안 되는 것이 마지막 문장에 있다(스토리 반복은
    `recent_titles`가 다룬다).
  - 잘라내기는 포맷 시점(`_format_recent_leads`)에 일어나니 전문으로 저장된 기존 이력도 그대로 동작한다. `RECENT_LEAD_PREVIEW_CHARS`(200)는 문장 경계가 없는
    산문용 백스톱이다.
  - 다른 판의 최근 다이제스트 두 건(`RECENT_IMPLICATION_SNAPSHOTS`)의 implication도 같은 목록에 넣는다. 논지의 틀이 lead보다 implication에서 더 자주 되풀이됐다
    ([결정 기록](decisions.md#2026-11-01-반복-방지-입력에-최근-implication-추가)).
- 이 판 자신의 최근 맺음말은 `recent_remarks`가 최근 `recent_leads_window`개 스냅샷에서 모아 에디터(DigestPrompt)와 근거 단계(EvidenceImplicationPrompt)에
  별도 블록으로 준다. 같은 결론이 날을 넘어 되풀이되던 것을 줄였다([결정 기록](decisions.md#2026-12-16-맺음말-최근-맺음말을-입력으로-what-to-watch-삭제)).
- `recent_titles`는 1일 전부터 `RECENT_TITLE_DAYS`=14일 전까지 **모든** 스냅샷의 스토리 제목을 최신순으로 중복 없이 모은 목록이다.
  - 주간 요약 글이 이미 실린 이야기를 새 URL로 다시 가져오면 URL 원장은 알아보지 못한다.
  - 프레이밍은 한 줄이다. 실질적 새 진전이 있을 때만 다시 싣고, 그때는 지난번 이후 무엇이 새로운지 본문에 말하라고 한다.
  - 같은 목록을 랭커도 받는다([§5.2](#52-랭커-rankerpy)).
  - 임계나 유사도 휴리스틱은 없고, 실제로 재발행을 막는 것은 여전히 URL 원장이다.
  - `run_pipeline`이 cross-day dedup이 이미 가져온 스냅샷에서 뽑으니 추가 호출도 없다.

**시스템 오브 레코드.** `render_digest_text`가 구조화 콘텐츠를 평문 산문으로 렌더해 `digest_text`를 만들고, AgentCore 스냅샷이 그것을 쓴다.

**근거 시사점(`evidence_remarks`, 두 일간판 템플릿 on).** 다이제스트를 쓴 뒤 실린 스토리마다 그 스토리가 닿는 확립된 이론, 연구, 과거 사례와 데이터를
검색하고, 별도 단계(`EvidenceImplicationPrompt`, `evidence-implication`)가 implication만 그 근거로 다시 쓴다.

- 검색은 `application/evidence.py`가 한다. `evidence-queries` 단계 모델이 원문이 아니라 에디터가 쓴 제목과 본문(앞 500토큰까지)을 읽고 질의를 한 번에 쓰고,
  스토리마다 Tavily 웹 검색 하나와 OpenAlex 논문 검색 하나를 돌린다.
- 에디터에게 같은 근거를 후보 옆에 주면 implication을 바꾸지 않아 따로 떼었다([결정 기록](decisions.md#2026-11-21-근거-시사점-이론연구데이터로-쓰는-implication)).

세부 동작은 다음과 같다.

- 답은 세 칸이다(`EvidenceRemarks`, json_schema 제약 출력).
  - `evidence`: 근거 하나가 밝힌 결과를 누가 밝혔는지와 숫자까지 한 문장으로 쓴다.
  - `view`: 그 결과로 이 스토리에 서는 화자의 입장을 친근하고 쉬운 말로 쓴 한 문장이다.
  - `evidence_url`: 그 결과가 나온 검색 결과의 URL이다.
  - "누가 무엇을 분석했다"처럼 주제만 말하는 것은 결과가 아니다([결정 기록](decisions.md#2026-11-23-근거-시사점-근거와-의견을-나누고-출처-url을-확인한다)).
- `evidence_url`이 그 스토리의 검색 결과에 실제로 있는 URL이어야 반영한다(포함 검사, 한국어를 읽지 않는다). 맞는 근거가 없으면 세 칸을 비워 에디터의 문장을
  그대로 둔다.
- 반영하면 `DigestItem.evidence`, `evidence_url`, `implication`(=view)으로 스냅샷에 저장되어 인용을 나중에 확인할 수 있다(`recall_cli`도 내보낸다).
- 게시물에는 "내 생각: {evidence} {view}"로 렌더되어 라벨이 기사 본문이 끝나고 끝문장이 시작하는 곳을 표시한다(운영자 결정,
  [결정 기록](decisions.md#2026-11-29-끝문장-라벨을-근거-문장-앞으로-옮긴다운영자-결정)).
- 로그 "Evidence rewrote N of M remark(s) from a finding, K over budget, J citing no search result"의 N이 근거에 선 끝문장 수다.
- 에디터는 각 게시물에서 `evidence_remark_chars`(80자)를 남겨 두고 쓴다. 다시 쓴 문장이 그 스토리의 남은 예산을 넘거나 응답을 읽을 수 없으면 에디터의 문장을
  그대로 둔다.
- 단계는 120초에서 끊고 에디터의 문장으로 돌아간다. 재시도 없는 Lambda에서 시간 초과는 그날 게시 실패다.
  - 끊어도 Bedrock 호출 스레드는 읽기 타임아웃까지 남을 수 있지만, 만화 Lambda는 그 전에 호출되고 다이제스트 Lambda의 제한은 15분이다.
  - 질의 작성기 앞의 토큰 자르기(CountTokens)는 이 시간 안에서 돌지만 동기 호출이라 중간에 끊기지 않는다. 실패하는 호출은 읽기 타임아웃(300초)과 재시도까지
    이벤트 루프를 붙잡을 수 있고, 첫 실패 뒤에는 그 실행의 남은 카운트가 글자 수로 바뀐다.
- 검색 결과는 그라운딩의 소스로 함께 들어가 인용한 이론과 수치도 검사를 받되, implication의 근거로만 쓰인다. 그라운딩이 제목이나 본문을 늘려 500자를 넘기면
  렌더러가 본문 끝 문장부터 버리고 경고를 남긴다.
- Tavily 사용량은 `evidence-search` 단계로 기록된다. 검색 결과 원문은 저장하지 않는다(`DigestResult.evidence`는 직렬화에서 빠진다). 인용한 결과 문장과 URL만
  스토리에 남는다.

**그라운딩(`enable_grounding_check`, 기본 on).** 산문 필드의 구체적 주장을 소스 항목과 코드가 산출한 트렌드 사실에 대조해, 근거 없는 부분만 외과적으로 고친다.

- 대조 대상은 실제로 실린 스토리의 소스뿐이다(`_fill_source_metadata`가 돌려주는 매칭 결과). 랭킹 후보 전체를 이어 붙이면 에디터가 고르지 않은 후보에만 있는
  숫자나 제품명이 근거 있음으로 통과하고, 풀의 잉여 입력 토큰을 크리티컬 패스에 싣는다. 대조하는 산문에는 에디터가 쓴 제목도 들어간다.
- 수정본은 라벨 줄(`LEAD:`, `ITEM N TITLE:`, `ITEM N BODY:`, `ITEM N IMPLICATION:`)로 되돌려 붙인다.
  - 마커가 없거나 **비어 있는** 필드는 원래 값을 유지한다. 빈 마커를 그대로 적용하면 빈 필드가 게시된다.
  - 보내지 않은 라벨이 하나라도 돌아오면 수정본 전체를 버린다. 번호를 1부터 다시 매긴 응답은 0번 스토리의 수정을 1번에 덮어쓰기 때문이다.
- 수정안은 '근거 없는 구체값 빼기' 하나다.
  - '추론으로 낮추기'는 두지 않는다. 시사점 규칙이 금지하는 '~수 있다' 류 헤지를 그라운딩이 다시 써 넣게 되기 때문이다.
  - 근거 없는 주장에 "보도에 따르면"을 붙이는 선택지도 두지 않는다. 원문 어디에도 없는 주장에 출처를 붙이면 지어낸 사실이 거짓 출처를 얻는다.

**에디터의 한국어를 정규식으로 검사하지 않는다.** 산문 규칙은 프롬프트가 읽는 `KOREAN_STYLE_RULES`에만 있고, 그것을 코드로 다시 판정하는 린트 계층은 두지
않는다.

- 한국어 문법은 정규식으로 표현되지 않는다(`[가-힣]다,`는 '다'를 종결어미로 가정하지만 '소다'와 '바다'는 명사다).
- 보관된 코퍼스에서 참 양성이 거의 없었다.
- 걸려도 할 수 있는 일이 없다. 재질의는 같은 `prompt_vars`를 바이트 단위로 동일하게 다시 보내 무엇이 걸렸는지 모델에 전달되지 않는다.
- 품질 문제가 재발한다면 필요한 것은 정규식이 아니라 무엇이 틀렸는지 실어 보내는 재질의다([결정 기록](decisions.md#2026-10-에디터-한국어의-정규식-검사-삭제)).
- `_verify_grounding`은 이 규칙의 예외가 아니다. 그쪽은 주장이 원문에 있는지를 보는 포함 관계 검사라 코드로 판정되고, 문법 판단이 아니다.

**`KOREAN_STYLE_RULES`와 보이스 가이던스의 현재 모양**([결정 기록](decisions.md#2026-10-korean_style_rules와-보이스-가이던스-정리)).

- "A가 아니라 B"와 "A보다 B" 대비 공식을 피하라고 한다. 보이스 가이던스는 그 틀을 유도하는 문장도, 그대로 복사되는 예시 문구('~로 읽힌다', '보통 이런 구도는')도
  담지 않는다. 예시를 주면 모델이 그 문구를 lead와 리서치 리포트에 반복한다.
- 해석을 판단으로 표시하라는 문장은 두지 않는다. 시사점은 단정하라는 스펙과 충돌해 '~로 읽힌다 / 셈이다 / 모양새다' 헤지를 부른다. 추론을 보도된 사실처럼
  쓰지 말라는 원칙은 남는다.
- "누가 그 이득을 가져가나" 렌즈는 항상 쓰는 공식이 아니고, 순수 기술 스토리에서는 가볍게 둔다.
- 고유명사는 소스가 음역해도 공식 라틴 표기를 지킨다(Anthropic, OpenAI, SoftBank). 소스를 따르면 날마다 표기가 바뀌어 같은 이름의 검색이 갈라진다.
- lead 스펙은 "3-4 concrete sentences"다.

### 5.5 Threads 렌더링 (`domain/renderers.py`)

구조화 `DigestContent`와 리서치 리포트를 Threads 게시물로 바꾼다. 마크업은 없다(Threads는 렌더링하지 않는다).

**`render_threads_posts`.** root는 lead와 나머지 스토리 제목 목록(`· 제목`, 헤드라인 제외)이고, 항목마다 평탄한 reply 하나를 만든다. 500자 이하로 문장 경계에서
트림하며 title과 소스 줄, URL은 유지한다.

**root에 오늘의 나머지 스토리를 적는다(`_with_story_index`).**

- 스토리 답글 조회수는 root 조회수의 2~5%에 그쳐, 독자 대부분이 이미지와 root만 본다. root가 헤드라인 하나에 대한 논평이면 나머지 스토리는 거의 읽히지 않는다
  ([결정 기록](decisions.md#2026-10-15-root에-나머지-스토리-제목을-싣는다)).
- 제목은 lead 산문 아래에 붙고, 500자를 넘으면 끝에서부터 뺀다. lead는 목록 때문에 줄이지 않는다.

**소스 줄은 제목 줄의 괄호 안에 온다**(`제목 (r/LocalLLaMA · 조회 775)`).

- 조회수는 이모지가 아니라 `조회` 텍스트다(`YOUTUBE_VIEWS_LABEL`). Threads는 이모지를 UTF-8 바이트 수로 500자 한도에 세는데 렌더러는 `len()`으로 예산을 잡으므로,
  꽉 찬 reply가 넘쳐 떨어질 수 있다.
- 매체명만 한 줄을 차지하면 흘러나온 조각처럼 읽힌다. 괄호는 한국어에서 그 자체로 부가정보 표식이고, 모든 소스 형태에 라벨 단어 없이 적용된다.
- `threads_source_line: false`인 판은 출처 줄을 붙이지 않는다.

**YouTube 태그는 플랫폼이 아니라 채널명이다.** 다른 소스의 태그는 구체적 출처를 지목하는데(서브레딧, 계정, 매체, 호스트) 여기서만 리터럴 `YouTube`를 쓰면 독자가
얻는 정보가 없고, 에디터가 화자를 **제목에** 덧붙여 벌충한다. 수집기가 `author`에 `channelTitle`을 담고, RSS 폴백도 피드 엔트리의 author(YouTube Atom 피드에서는
채널명)를 쓴다.

**implication은 body와 한 단락으로 잇지 않는다.** 빈 줄로 분리해 자기 블록으로 내보내고, 앞에 `implication_label`을 붙인다.

- 이어 붙이면 목소리 줄이 본문의 마지막 문장처럼 읽혀서 항목이 착지하는 지점이 사라진다.
- 이 구분자와 라벨은 `threads_item_overhead_chars`(에디터에게 알려 주는 파생 예산)에도 반영된다.
- 들어가는 본문은 쓴 그대로 내보내니, 결과에서 본문이나 implication이 빠졌으면 잘린 것이다. 그런 항목은 개수만 WARNING으로 남긴다.

**`render_threads_research`.** 딥 리서치 리포트(Markdown)를 Threads용 root와 평탄한 reply chain(각 500자 이하)으로 렌더한다. 에이전트가 `---`만 있는 줄로 게시물
경계를 표시하고, 렌더러는 구분된 블록 하나를 게시물 하나로 만든다. 맨 앞과 맨 끝의 `---`는 지운다. 끝의 것을 남기면 마지막 게시물에 문자 그대로 실린다.

- **구분자가 없으면 리포트 전체가 게시물 하나다.** 문장 단위로 채워 넣는 폴백은 빈 줄마다 게시물을 끊어 소제목 한 줄을 공개 root로 내보내서 두지 않는다. 긴 무구분
  리포트는 500자로 잘리고 `trimmed`로 집계되니, 전달 단계가 `TOO_LONG`으로 에이전트에게 돌려보낸다([§9](#도구-adaptersresearch_toolspy)).
- **500자를 넘긴 게시물은 여러 개로 나누지 않고 한 개로 줄인다.** 앞 문장부터 들어가는 만큼 남기고 끝의 인용 URL은 다시 붙인다. URL 끝 문장부호는 `_trim_url`로
  떼서, 위키백과 `Foo_(bar)`처럼 `)`로 끝나는 URL도 살아남는다.
- `max_posts`(0보다 큰 값)로 총 게시물 수를 하드 캡하고 초과분은 드롭한다.
- "N/M" 번호는 캡을 적용한 **뒤에** 렌더러가 매긴다. 게시물이 둘 이상일 때만 붙인다.
- Markdown 마크업은 `strip_markup`으로 제거한다(`[label](url)`은 `label (url)`로 바꾼다).

### 5.6 데일리 비주얼 (`daily_visual.py`)

다이제스트 Lambda가 비동기로 호출하는 비주얼 Lambda에서 돌며, 그날 Threads 게시물의 루트 이미지인 한글 만화를 만든다. 이미지 생성 자체는
[§10](#10-시각화-생성기)에 있다.

**무엇을 그리는가.** 헤드라인(`items[0]`)을 그린다. lead와 이미지와 텍스트가 한 스토리로 일치하게 하려는 것이다.

- 에디터는 무엇을 그릴지가 아니라 어떻게 그릴지만 브리핑한다.
- 다이제스트 프롬프트의 헤드라인 선정은 중요도 우선이고, 시각화 용이성은 동등하게 중요한 스토리 사이의 tie-break만 한다.

**에디터는 헤드라인 기사와 최근 만화만 받는다.** 만화는 아이디어 하나를 싣는다. 에디터는 헤드라인 기사 전문과 최근 만화만 받고, 독자가 이해해야 할 것 하나를
고른다. 어려운 기사라면 그것이 어떻게 작동하는지를 일상의 말로 푼다. 다른 회사와 다른 기사는 뺀다.

- 다이제스트 리드를 주면 리드의 논증을 한 문장씩 한 컷에 옮겨 컷마다 사실과 회사와 장소가 새로 나온다.
- 헤드라인의 `implication`도 넘기지 않는다. 권고문이라 대사가 교훈이 된다. 아트 디렉터 instruction에도 관점은 붙지 않는다
  ([결정 기록](decisions.md#2026-10-만화-입력-리드와-implication을-주지-않는다)).
- 렌더 전의 조사 단계도 없다. 에디터는 헤드라인 전문을 이미 받고, 검색 단계는 실패 문자열을 그대로 맥락에 넣었다.

**형식은 기사가 정한다.** `VisualEditorPrompt`는 한 컷 만평, 2-6컷 스트립, 그림 해설 가운데 이야기에 맞는 형식을 고르게 하고, 프레임마다 짧은 한국어 대사 또는
내레이션 한 줄을 요구한다. 화자가 이끄는 2x2 4컷 고정 틀은 매일 같은 박자와 같은 관찰 구도를 만들어 쓰지 않는다
([결정 기록](decisions.md#2026-11-01-만화-재설계-형식은-기사가-정한다-scriptseval_harnesspy)).

편집기 출력은 `{skip, use_character, instruction}`이고, `instruction`은 시놉시스 틀을 따른다.

- LOGLINE: 무슨 일이 있었고 어떤 반전으로 이어지는지 한 문장
- COMPOSITION: 형식과 배치
- FRAME n마다 다음을 적는다.
  - 장소
  - 인물: 독자가 알아볼 실존 인물은 이름으로, 나머지는 역할로. 화자는 외모를 쓰지 않는다. 기준 시트가 정한다.
  - 행동
  - 대사 한 줄

**웃기는 기본 방법은 패러디다**(운영자 결정, [결정 기록](decisions.md#2026-12-13-만화는-유머패러디밈-두-판-모두-운영자-결정)). 목표는 기사를 읽지 않은 독자가 무슨
일이 있었고 왜 중요한지 이해하면서 바로 웃는 것이다. 기사의 아이디어 하나를 한눈에 알아듣는 농담으로 그린다.

- 누구나 아는 밈 형식, 영화·드라마·광고 장면, 한국 인터넷 밈 가운데 기사의 요점을 살리는 틀을 빌려 기사의 배역을 그 안에 세운다. 패러디는 구도, 장면 구성, 대사
  형식에만 있고, 저작권 캐릭터의 디자인이나 기사 밖 회사의 로고를 베끼지 않는다. 패러디의 틀 밖에서는 모든 것이 현실처럼 움직인다.
- 각 프레임은 앞 프레임에서 이어지고, 마지막 프레임이 농담을 완성한다. 그 대사는 그 프레임의 인물이 그려진 장면에 반응할 뿐, 앞 내용을 되풀이하거나 교훈을 말하지
  않는다. 그림 속 글자는 짧게, 숫자는 만화 전체에 많아야 하나다.
- 배역은 기사의 실존 인물, 회사, 제품이다. 대사와 간판·라벨은 비전문가가 아는 한국어로 쓰고(인명·회사·제품명은 그대로), 벤치마크명·지표·전문용어는 넣지 않는다.
- 인물은 배경 인물까지 모두 눈과 표정이 있는 얼굴로 그린다(스타일 문구. 이름 없는 인물이 얼굴 없이 나오곤 했다). 회사를 표현할 때는 실존 인물이나 그 회사의 로고·제품을
  쓰고 마스코트로 의인화하지 않는다.

**판형.** 아트 디렉터(`VisualSynopsisPrompt`)는 형식에 따라 판형을 브리프한다.

- 세로 스트립은 `tall`(848x2544, 같은 크기의 컷을 한 열로 쌓은 1:3. 2560을 넘는 해상도는 실험적이라 긴 변을 그 아래로 둔다)
- 2x2는 `portrait`
- 단일 컷과 해설은 맞는 모양

2x2(1024x1536)의 컷 하나는 512x768로 네 컷 세로 스트립(컷당 848x636)보다 작지만, 피드에서 모든 컷이 한 화면에 들어온다(세로 스트립은 피드 미리보기에서
펀치라인 컷이 가려질 수 있다). Threads는 종횡비 10:1과 8MB까지 받는다. 날마다 형식과 방향을 돌리던 장치(형식 이력, 최근 방향 넛지, 멀티패널·캐릭터 비율 넛지)는
형식을 바꾸지 못해 두지 않는다([결정 기록](decisions.md#2026-10-최근-만화-기록과-장소)).

**최근 만화를 에디터에게 보여 준다 (`recent_comics.json`, `recent_leads_window`).** 형식을 코드가 돌리는 것이 아니라 내용이 반복되지 않게 하는 입력이다. 에디터가 지난
만화를 모르면 비슷한 기사가 이어질 때 같은 소품과 장소로 같은 만화를 그린다.

- 루트 게시물에 이미지가 실제로 실린 날만 그 만화의 alt text(컷마다 한 문장)를 상태 저장소의 롤링 로그에 남긴다(같은 날 재실행은 교체한다).
- 에디터는 오늘보다 앞선 날짜의 기록을 받아 같은 개그와 소품을 되풀이하지 않는다.
- 장소는 기사가 정한다. 시놉시스에는 오늘 만화만 쓰고 피한 것은 쓰지 않는다. 쓰게 두면 이미지 프롬프트에 "NOT an office" 같은 부정 목록이 들어간다
  ([결정 기록](decisions.md#2026-10-최근-만화-기록과-장소)).

**브리프 모델의 제약.**

- `VisualBrief.orientation`은 필수 필드라 브리프가 빠뜨린 값이 조용히 기본값이 되지 않는다.
- `VisualBrief.prompt`의 상한은 GPT 이미지 API 한도인 32000자이고 `title`에는 상한이 없다. 여러 컷 브리프는 4000자를 넘기도 해서, 그보다 낮은 상한은 좋은 브리프를
  검증에서 떨어뜨려 그날 이미지를 잃게 한다(title은 로그 한 줄에만 쓰인다).
- 게시한 날의 `VisualBrief`는 `digest_state/visual_briefs/<날짜>.json`에 남겨 다음 결함을 지시까지 거슬러 볼 수 있게 한다.
- 같은 지시로도 렌더마다 결과가 크게 흔들리고, 인물이 쓰는 화면을 독자 쪽으로 돌리는 것은 지시보다 이미지 모델의 습관에 가깝다. 미술 감독 지시를 결함에 맞춰 다시 짠
  안은 이미지 판정에서 졌다([결정 기록](decisions.md#2026-11-03-그림-결함과-미술-감독-지시-재구성-반영하지-않음)).

**아트 디렉터는 대상을 알아보게만 한다.** 이야기에 필요한 실제 단서(인물, 조직 로고와 색, 제품, 장소)로 대상을 알아보게 하라고만 한다.

- 브랜드를 간판이나 배지 글자로 반드시 적으라는 지시는 두지 않는다. 그 지시는 이야기와 무관한 로고와 간판 문구를 끌어들였다.
- 아트 디렉터에게 따로 주는 유머 지시도 없다. 농담은 편집기가 쓰고 아트 디렉터는 그것을 옮긴다.

**이미지 문구는 한국어다.** 시험한 이미지 모델은 모두 한국어 문자열을 정확히 그렸고, 로고 정확도와 완성도, 장당 비용으로 `gpt-image-2.5-sunburst`를 쓴다
([결정 기록](decisions.md#2026-10-이미지-모델-품질-등급-글자), `gpt-image-2.6-sunburst`는 [반영하지 않음](decisions.md#2026-11-04-gpt-image-26-sunburst-반영하지-않음)).

- sunburst는 빈 벽을 지시하지 않은 영어 슬로건으로 채우는 경향이 있다. 그래서 아트 디렉터는 포스터와 슬로건, 캡션을 지어내지 않을 뿐 아니라 이미지 프롬프트에도
  "벽과 소품에는 다른 글자가 없다"고 적는다. 금지를 아트 디렉터에게만 두면 벽에 슬로건이 붙는다.
- 대사 외의 글자(화면, 표지, 라벨)는 크게 몇 단어를 한 번만 쓰고 여러 사본에 반복하지 않는다. 큰 글자 한 곳은 정확히 렌더되고, 작은 글자를 많은 사본에 쓰면 깨진다.

**화자 캐릭터는 켠 판에서, 필요할 때만 나온다 (`visual_character_enabled`, `visual_character_reference`, `visual_character_brief`, `visual_character_reference_note`).**
다이제스트 화자를 그린 재등장 마스코트이고 코드 기본값은 꺼져 있다.

- 켜면 기준 시트 이미지 경로와 문장 설명(`visual_character_brief`)이 모두 있어야 설정이 로드된다. AI·투자 템플릿은 원래 계정의 마스코트(특이점을 믿는 과학 덕후
  기술자)를 예시로 켠다.
- 편집기 프롬프트가 화자를 배역으로 제안하는 것도 이 설정이 켜진 판에서만이다.
  - `visual_editor_vars`가 `VISUAL_NARRATOR_OFFER`(화자가 나올 수 있다는 한 문장)와 `VISUAL_NARRATOR_NOTE`(시놉시스에서 화자는 'the narrator'로만 부르고 외모는 다른
    곳에서 정한다는 주석)를 `application/prompts/rules.py`에서 채운다. 꺼진 판에서는 둘 다 빈 문자열이다.
  - 마스코트가 없는 판에서 시놉시스에 "the narrator"가 나오면 그 외모가 어디에도 없어 이미지 모델이 낯선 인물을 지어냈다.
- 편집기는 화자가 실존 배역이 못 하는 무언가를 더할 때만 `use_character`를 켜고, 설정이 꺼져 있으면 그 값은 무시된다. 플랜이 그 값을 빠뜨리면 나오지 않는다. 기본
  시점 인물로 두면 매 만화가 화자가 관찰하고 마지막 컷에서 한마디 하는 구도가 된다.
- 화자가 나오는 날에는 다음과 같이 그린다.
  - `art_director_instruction`이 문장 설명을 instruction 끝(가드레일 뒤)에 붙이고, 정면·3/4·측면과 표정을 담은 기준 시트 이미지가 입력 이미지로 함께 간다.
  - 그래서 그날의 렌더는 `images.generate`가 아니라 `images.edit`이고, 프롬프트 앞에 시트를 어떻게 쓰라는 안내(`visual_character_reference_note`)가 붙는다.
  - 문장만으로는 날마다 얼굴과 옷이 달랐다([결정 기록](decisions.md#2026-10-화자-기준-시트-이미지)).
  - 시트 파일을 못 읽으면 경고하고 참조 없이 그린다.
- 화자의 외모는 세 곳에 있다. 외모를 바꾸려면 셋을 함께 고친다.
  - 기준 시트 이미지
  - 문장 설명
  - 안내 문구가 이름으로 부르는 특징(템플릿에서는 얼굴, 머리, 안경, 투톤 카디건)
- 설명은 몇 가지 식별 단서만 고정한다. 의상과 소품까지 자세히 적은 시트는 모든 렌더를 똑같은 그림으로 수렴시켰다.

**얼굴이 알려진 실존 인물만 그 모습으로 그린다.** 대중이 얼굴을 아는 인물은 이름과 알려진 모습으로 그리고 모든 컷에서 같게 유지한다. 그 밖의 인물은 역할로 그리고
외모를 지어내지 않는다. 모든 인물의 특징을 적게 하면 잘 알려지지 않은 연구자에게 지어낸 외모가 붙는다. 시사만평의 관행대로 실존 인물 묘사는 허용한다(운영자 결정).

**물리적으로 그럴듯해야 한다.** 렌더된 만화가 실제로 틀리는 것은 화풍이 아니라 배치다(선반에 의자째 올라앉은 로봇, 허공에 걸린 표지판, 쥐지 않은 채 손에 붙은 소품,
거리와 맞지 않는 크기). 그래서 화풍 설정 `pipeline.visual_style_aesthetic`의 기본값은 화풍(깔끔한 한국 웹툰체) 다음에 구체적인 규칙을 둔다.

- 컷마다 눈높이와 바닥면은 하나다.
- 모든 인물과 물체는 표면 위에 있거나 실제로 쥐고 있다.
- 크기는 거리와 맞는다.
- 떠 있는 표지판이나 불가능한 적층, 관통이 없다.
- 손가락은 다섯이다.

컷당 인물 셋 이하와 동작 하나는 에디터 프롬프트의 규칙이다. 품질 등급은 `xhigh`다. high와 고해상도보다 손과 소품, 원근이 일관됐다
([결정 기록](decisions.md#2026-10-이미지-모델-품질-등급-글자)).

**렌더 뒤 검수는 두지 않는다.** 이미지는 그린 그대로 게시한다. 결함을 고치는 `images.edit` 단계도, 로그로만 남기던 비전 검수도 중요한 결함을 줄이거나 잡지 못해
뺐다([결정 기록](decisions.md#2026-10-렌더-뒤-검수-단계-삭제)). 만화의 품질은 시놉시스가 만든다.

**가드레일 (`VISUAL_GUARDRAILS`, `application/prompts/rules.py`의 코드 상수).** 모든 아트 디렉터 instruction 끝에 붙는 규칙 셋이다.

- 기업이나 국가를 인종으로 코딩된 인물로 의인화하지 않는다. 인과 효과는 측정되지 않았고(이미지 생성이 확률적이라 사례당 한 샘플로는 노이즈와 구분되지 않는다)
  비용이 0이라는 근거로 둔다.
- 실존 인물을 모욕하거나 명예훼손으로 읽힐 수 있게 그리지 않는다. 패러디 만화와 함께 항상 붙는다
  ([결정 기록](decisions.md#2026-12-14-판정-하네스로-잰-후보-넷-실존-인물-가드레일만-반영)). 실존 인물을 알아보게 그리는 것은 허용한다.
- 이름은 공인만 그림에 쓴다. 기사 속 사인(애널리스트, 직원, 주민)은 역할이나 회사로만 나오고 명찰·라벨·자막에 이름을 쓰지 않는다
  ([결정 기록](decisions.md#2026-12-15-만화에-사인의-이름을-쓰지-않는다-운영자-결정)).

**만화와 글의 프롬프트 변경은 블라인드로 판정한다 (`scripts/eval_harness.py`).** 만화 규칙을 더하거나 바꾸려면 이 하네스가 두 순서 모두, 그린 이미지로, 다시 그린
대조군과 견줘 판정해야 한다.

- 기준은 운영자가 승인한 산출물 유형별 루브릭(`scripts/eval_rubrics.yaml`: 다이제스트, AWS, 만화, 리서치, 리서치 스레드)이다. 기준마다 가중치가 있고(유형별 합 1),
  사실 충실도와 자연스러운 한국어 같은 지킴 기준은 점수와 따로 거부권을 가진다. 가중 점수 차가 0.15 미만이면 무승부다.
- 평가자는 원문을 에디터가 본 것과 같은 길이로 받는다. 잘라 주면 뒤쪽의 실제 수치를 지어낸 것으로 채점해 판정이 뒤집힌다. 두 버전은 이름 없이 비교하고, 하네스가
  라벨을 바꾼 두 순서를 늘 함께 돌린다(`--repeats`로 순서당 반복).
- 결과는 부호 검정 p ≤ 0.1과 사례 단위 95% 부트스트랩 구간이 0을 넘지 않을 때만 승리로 보고, `--control`(바꾸지 않은 프롬프트로 다시 만든 쪽)이 있으면 그 차이보다
  커야 한다. 개발 날과 처음 보는 보류 날로 나눠 재고, 만화 변경은 브리프 판정과 이미지 판정이 갈릴 수 있어 그린 이미지로도 판정한다
  ([결정 기록](decisions.md#2026-11-07-만평-편집자-연속성-문장-삭제-반영하지-않음)).
- 형식 규칙은 [2026-10-26 평가](decisions.md#2026-10-26-만화와-글의-루브릭-블라인드-평가)와 [재설계 평가](decisions.md#2026-11-01-만화-재설계-형식은-기사가-정한다-scriptseval_harnesspy)에서
  정해졌다. 패러디 기본값 이전의 풍자·패러디 문장은 근거를 얻지 못했고([결정 기록](decisions.md#2026-11-14-만화-풍자패러디-반영하지-않음)), 연재와 여러 장 캐러셀은 넣지
  않았다.
- 하네스는 운영과 같은 입력으로 재현한다([§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)).

**브리프는 다이제스트와 같은 모델이 쓴다.** 편집기(`visual-editor`)와 아트 디렉터(`visual-synopsis`) 모두 기본 모델 Sonnet 5.5다([§6](#모델-팩토리)).

**플랜 파싱이 실패하면 그냥 건너뛴다.** 에디터 답은 `VisualPlan`(`domain/models.py`)으로 검증하고, JSON을 못 읽거나 스키마에 맞지 않으면 `VisualPlan(skip=True)`로
취급한다. 재질의도, 일반 폴백 instruction으로 렌더하는 낭비도 없다.

- `skip`과 `use_character`는 모델이 쓴 JSON 값이라 문자열일 수 있는데, Pydantic이 `"false"`를 False로 읽는다. 맨 truthiness로 읽으면 `"false"`가 True가 되어
  그날 그림이 사라진다.
- 최근 만화 기록(`RecentComic`)과 리서치 사실 확인의 지적(`FactIssue`)도 같은 방식으로 모듈 경계에서 검증하고, 형식이 깨진 항목은 그 항목만 버린다.

**비주얼 실패가 다이제스트를 삼키지 않는다.** 이미지는 첨부물이고, 이 Lambda가 Threads의 유일한 게시 경로다.

- 다음 경우는 모두 `_make_visual` 안에서 흡수되어 `(None, None)`으로 떨어지고, `run()`은 텍스트만으로 Threads(lead와 스토리별 reply)를 게시한다.
  - OpenAI 키가 없다.
  - 에디터 호출이 실패한다.
  - 에디터가 skip한다.
  - 렌더가 실패한다.
- OpenAI 키는 `strict=True`로 읽어 미설정과 SSM 읽기 실패를 구분하되, `SecretUnavailableError`는 `_make_visual` 안에서 잡는다. 엄격한 시크릿 읽기가 텍스트
  다이제스트를 비용으로 삼으면 안 된다.
- `enable_comic: false`인 판은 렌더 단계를 건너뛰고 글만 올린다.

**렌더 재료는 한 곳에서 만든다(`_compose`).** 헤드라인 소스, 에디터 플랜, 가드레일과 캐릭터 시트를 붙인 아트 디렉터 instruction을 `_compose`가 만들고, 프로덕션과
`scripts/sample_visual_brief.py`가 같이 쓴다.

- 샘플러는 AgentCore Memory에 저장된 그날의 스냅샷을 날짜로 읽어(비주얼 Lambda와 같은 입력) 플랜과 브리프를 쓴다.
- `--render`면 이미지까지 그리며, 아무것도 게시하거나 기록하지 않는다.
- `--recent-comics`로 그날 이전의 만화 목록을 넘기면 지난 날을 다시 돌려 볼 수 있다.
- 테스트가 `_compose`의 출력과 렌더가 받은 입력이 같음을 고정한다.

**게시는 `application/digest_publisher.py`의 `DigestPublisher`가 한다.** Threads root와 reply 체인과 그 체인의 멱등 원장이 여기 있고, 실제 게시와 이미지의 S3 호스팅은
`ThreadsPublisher` 포트를 구현한 `adapters/threads.py`의 `ThreadsGateway`가 맡는다. 게시기가 이미지를 **옵셔널 인자**로 받으니 렌더 실패는 구조적으로 텍스트 전용
게시일 뿐이고, 게시 경로를 OpenAI 키 없이 테스트할 수 있다.

**게시할 곳이 없으면 렌더하지 않는다.** 렌더 전에 `DigestPublisher.has_a_destination`에 묻는다. 다음 경우에는 에디터 호출과 렌더 비용을 쓰지 않는다.

- Threads가 꺼져 있다.
- 원장에 오늘이 이미 있다(force가 아닐 때).
- 스토리가 0건이다. 스토리 없는 날은 `threads_outcome = ThreadsDelivery(0, 1)`을 남겨 그날의 전달 알림이 no-op이 되지 않게 한다.

**올라간 날은 반드시 기록한다.** 게시 전의 날짜 선점이 원장 읽기 실패(S3 스로틀)로 기록되지 않으면, 게시가 성공해도 그날을 막을 것이 없어 다음 트리거가 같은 글을
한 번 더 올린다.

- 그래서 무언가 올라갔거나 올라갔을 수 있는 날(`posted > 0` 또는 `uncertain`)은 게시 뒤에 다시 기록한다.
- 그래도 원장에서 확인되지 않으면(읽기 실패 포함) `unprotected`로 표시해 visual Lambda가 "올라간 글을 지운 뒤에만 다시 올리라"는 Threads Delivery 알림을 보낸다.
- 상태 저장소를 만들지 못해 원장 자체가 없을 때도 같다.

**텍스트만 나간 날도 알린다.** `outcome.published and not outcome.with_image`면(만화를 켠 판에서) `adapters/alerts.publish_alert` 경로로 ALERT를 보낸다. 렌더 실패와
키 부재는 그 밖에는 maker 안의 로그 한 줄만 남기기 때문이다.

**헤드라인 매핑.** 큐레이션 헤드라인 `content.items[0]`을 `normalize_url`로 랭킹 항목에 되매핑해 그 기사 전문을 원문으로 쓴다.

- 매칭되지 않거나, 매칭된 랭킹 항목에 본문이 없으면 큐레이션 헤드라인 자신의 title과 body를 원문으로 쓴다. 랭킹 1위로 떨어뜨리지 않으니 이미지와 텍스트가 같은
  스토리를 다룬다.
- 본문 없는 랭킹 항목은 한도를 넘은 스냅샷이 본문을 덜어낸 경우다([§7.2](#72-다이제스트-스냅샷--agentcore-memory-adaptersmemorypy)).
- 같은 이유로 랭킹 항목이 하나도 없어도 비주얼을 건너뛰지 않는다.

전체적으로 best-effort다. 파이프라인을 막지 않으며 실패는 항상 로깅된다.

### 5.7 카운트다운 인트로 (`domain/formatting.py` `countdown_intro`)

lead를 여는 선택 인트로를 LLM이 아니라 코드가 계산한다(`countdown_date`, `countdown_template`, `countdown_after`).

- D-day 이전에는 `countdown_template`으로 카운트다운, D-day 당일과 이후에는 `countdown_after`로 카운트업한다.
- 코드 기본값은 모두 비어 있어 꺼져 있고, 날짜를 넣으면 `countdown_template`이 있어야 설정이 로드된다.
- 템플릿에는 원래 계정의 예시가 있다. AI판은 2027-12-31까지 "AGI 등장까지 N일 남았다"이고 그 뒤로는 "…AGI 등장 예정일 D+N일째, 아직이다"이며, 주간 AWS판은 끈다.

세부 규칙은 다음과 같다.

- **템플릿의 기준일은 인용한 사람의 말에 맞춘다.** AI판은 Anthropic CEO가 밝힌 시점 범위의 앞쪽 끝(2027년 말), 투자판(`config/invest-template.yaml`)은 같은 틀("보편적 고소득
  시대까지 N일 남았다")로 일론 머스크가 말한 범위의 이른 끝(2035-11-19)을 쓴다. 두 판의 첫 문장이 대구를 이루고, 인용한 사람의 이름은 문장에 넣지 않는다(운영자 결정,
  날짜만 그들의 말을 따른다. [결정 기록](decisions.md#2026-11-01-카운트다운-기준일은-인용한-말에서)).
- **템플릿 오류는 인트로를 비운다.** 템플릿은 운영자가 편집하는 config 문자열이니 `.format()`을 try/except로 감싼다. 잘못된 placeholder나 괄호 같은 오타가 있으면
  인트로를 비우고 생성 도중 크래시하지 않는다. 수집과 랭킹과 LLM 비용을 다 쓴 뒤에 죽는 것이 최악이다.
- **언제 붙는가.** 다이제스트 생성 시점에 `content.lead`에 붙이며(`digest_generator.generate` → `place_countdown_intro`) 그 실행의 `digest_date`로 계산한다. 인트로가
  저장 콘텐츠의 일부가 되니 Threads root에 함께 나가고, 트렌드 증거와 같은 시계(같은 날짜)를 쓴다.
- **lead를 연다.** 인트로는 lead 맨 앞에 붙어 Threads root의 첫 줄, 곧 피드 독자가 유일하게 보는 줄을 매일 같은 틀의 문장이 차지한다. 원래 계정에서 카운트다운은
  서명이고, 첫 줄 도달률보다 알아볼 수 있는 브랜딩을 위에 둔 운영자 결정이다. 첫 줄을 다른 데 쓰려면 카운트다운을 끈다.
- **논지만 비교한다.** 최근 lead 신선도 비교에는 각 lead의 마지막 문장(논지)만 보여 주니, 맨 앞의 인트로는 비교에 들어가지 않는다.
- **넘치면 앞 문장부터 남긴다.** Threads root가 500자를 넘으면 `_fit_lead`가 앞에서부터 온전한 문장만 남기니 인트로는 살아남는다. 트림이 일어나면 WARNING을 남긴다.
  에디터가 산문 예산을 넘겼다는 신호다.

### 5.8 Threads 전달 (`adapters/threads.py`, `enable_threads_post`)

**누가 부르는가.** 다이제스트 Lambda가 아니라 데일리 비주얼 Lambda가 `DigestPublisher.publish`로 게시한다.

- Threads 게시물은 이미지 root와 reply chain이 한 세트라 이미지를 만든 쪽이 함께 보내야 한다.
- 비주얼 Lambda는 항상 돌고 Threads 게시만 `enable_threads_post`가 정한다.
- 비주얼 Lambda를 끄는 토글은 두지 않는다. 이 Lambda가 유일한 게시 경로라서 그런 토글은 Threads 전달을 알림 없이 통째로 멈춘다(만화만 끄는 것은 `enable_comic`이다).

**흐름(`post_to_threads`).** 이미지 root를 게시하고 스토리당 reply 하나로 평탄한 chain을 만든다. reply는 서로가 아니라 모두 root에 매단다. reply-of-reply로 중첩되면
첫 개만 보인다.

**토픽 태그와 대체 텍스트는 root에만 붙는다.**

- Threads 게시물 하나는 토픽 태그를 하나만 가질 수 있고(1–50자, `.`과 `&` 불가), 붙은 게시물은 그 토픽 피드와 태그 검색에 들어간다.
- root가 `pipeline.threads_topic_tag`(기본 비어 있음=태그 없음, 템플릿은 `AI`·`투자`·`AWS`, config가 형식을 검증한다)를 싣고 reply에는 붙이지 않는다. 다섯 reply에
  같은 태그를 달면 스팸처럼 읽힌다. 리서치 리포트의 root도 같은 태그를 쓴다.
- 만화 root는 `alt_text`(최대 1000자, `THREADS_ALT_TEXT_MAX_CHARS`)로 `VisualBrief.alt_text`를 보낸다. 아트 디렉터가 쓰는 한국어 설명으로 컷마다 한 문장과 대사를
  담는다. 그러지 않으면 만화의 한국어 대사가 픽셀로만 남아 스크린 리더가 읽을 것이 없다.
- `alt_text`가 빈 브리프는 비정상 응답의 신호라 한 번 다시 받는다(`VisualGenerator.brief`, [결정 기록](decisions.md#장애에서-나온-규칙)). 다시 받은 브리프도 비어 있거나
  요청이 실패하면 받은 것을 그대로 그린다.

**이미지 호스팅.** Threads는 바이트 업로드를 받지 않고 공개 URL만 fetch하니, PNG를 S3에 올리고 단기 presigned URL(`THREADS_IMAGE_URL_TTL_SEC`, 900초)을 Meta에 한 번
넘긴다(`_upload_image_for_hosting`).

**컨테이너는 처리가 끝난 뒤에 게시한다(`_await_container`).** 텍스트든 이미지든 만든 컨테이너의 상태(`GET /{container-id}?fields=status,error_message`)를
`THREADS_CONTAINER_POLL_SEC`(3초) 간격으로, 최대 `THREADS_MEDIA_PROCESS_WAIT_SEC`(30초) 확인해 `IN_PROGRESS`를 벗어나면 게시한다.

- 아직 보이지 않는 컨테이너가 답하는 400도 진행 중으로 보고, 상태를 읽지 못하면 기다리지 않고 게시한다.
- 상태가 `ERROR`나 `EXPIRED`면 게시하지 않는다. 그런 컨테이너는 올라갈 수 없으니 컨테이너 자체가 거절된 것으로 올린다.
  - 이미지 root는 글만으로 다시 올린다(TEXT-ONLY 알림, 사유 `error_message`는 로그에).
  - reply는 새 컨테이너로 다시 시도한다.
  - 게시해 보면 `/threads_publish`의 4xx가 '올라갔을 수 있음'으로 읽혀 그날이 통째로 멈췄다.
- code 24 / subcode 4279009("media not found")가 지목하는 id는 root가 아니라 reply 자신의 컨테이너다. 만들자마자 게시하면 재시도가 새 컨테이너를 또 곧바로 게시해서
  같은 경쟁을 반복한다([결정 기록](decisions.md#장애에서-나온-규칙)).
- 그래도 code 24가 오면 다른 일시 오류(400·429·5xx)처럼 `THREADS_REPLY_RETRY_ATTEMPTS`(3)번까지 다시 시도한다.

**per-reply best-effort와 전달량 회계(`ThreadsDelivery`).**

- reply 게시는 건별로 try/except다. 한 reply가 실패해도 나머지를 포기하지 않아 chain이 중간에 끊기지 않는다.
- 반환값은 bool이 아니라 root를 포함한 `(posted, expected)` NamedTuple이며, `published`(최소 1건)와 `partial`(게시됐지만 일부 누락)을 구분한다. bool이면 5개 중
  4개만 붙은 실행도 그냥 성공이어서 잘린 chain을 아무도 알 수 없다.

> **주의.** 호출자는 값 자체의 truthiness로 분기하면 안 된다. NamedTuple은 `(0, 5)`도 truthy다. `digest_publisher`와 `research` 모두 `.published`를 명시적으로 읽는다.

아무것도 올라가지 않았을 때만 원장 마커를 롤백해 그날을 재시도 가능하게 둔다. root만 올라가고 답글이 모두 실패했으면 그 root가 계정에 남아 있으니 마커를 유지한다. 풀면
재실행이 두 번째 root를 올린다. 둘 다 실패로 보고된다.

**답글은 별도 게시물로 올라가지 않았는지 확인한다.** 답글마다 `is_reply`를 되읽어(`_landed_detached`) 별도 게시물로 올라갔으면 게시하지 않은 것으로 센다. Meta가 성공을
돌려준 재시도 답글이 별도 게시물로 올라간 일이 있다([결정 기록](decisions.md#장애에서-나온-규칙)).

**root는 아무것도 올라가지 않았다고 확실할 때만 다시 올린다(`_publish_root`).** 잘못 판단하면 공개 계정에 두 번째 root가 올라간다. 확실한 경우는 둘이다
(`_root_may_be_live`가 False).

- 컨테이너 생성 단계에서 실패했다.
- 게시(`threads_publish`) 단계가 429나 코드 24("게시하려는 컨테이너 없음")로 답했다. 답글의 코드 24 재시도는 중복 게시를 낸 적이 없고
  ([결정 기록](decisions.md#장애에서-나온-규칙)), root는 이 근거까지만 믿는다.

그 밖의 경우와 재시도 규칙은 다음과 같다.

- 그 밖의 게시 단계 오류(Meta는 일부 일시 오류를 400으로 돌려준다), 게시 단계 5xx, 네트워크 오류는 실제로 올라간 글에 돌아올 수 있으니 root를 다시 올리지 않고 예외를
  올린다.
- 확실한 경우 중 429, 코드 24, 컨테이너 생성 단계 5xx는 같은 root를 10초 간격(`THREADS_REPLY_RETRY_BACKOFF_SEC`)으로 `THREADS_REPLY_RETRY_ATTEMPTS`(3)번까지
  시도한다. 재시도가 없으면 이런 응답 한 번에 그날 만화를, 텍스트 root면 그날 게시 전체를 잃는다.
- 비주얼 Lambda가 넘긴 `deadline`이 답글 체인 몫(`THREADS_PUBLISH_RESERVE_SEC`)을 남기지 못하면 재시도를 시작하지 않는다.
- 시도를 다 쓰거나 이미지 컨테이너가 다른 이유로 거부되면(가져올 수 없는 URL, 지원하지 않는 형식) 이미지 root는 텍스트 root로 바꿔 처음부터 다시 시도한다. 텍스트만으로도
  글이 성립한다. 텍스트 root가 끝내 실패하면 예외를 올린다.
- 답글은 게시 단계 5xx에서 새 컨테이너로 재시도하지 않는다(같은 이야기가 두 번 올라간다).

**실패한 날의 마커와 알림.**

- 올라갔다고 알려진 것이 없는 날에는 비주얼 Lambda가 알림 뒤에 예외를 던져 Errors 알람과 DLQ로 보낸다.
- 위의 확실한 경우로 아무것도 올라가지 않았으면 마커를 풀어 재실행이 게시한다.
- 그 밖의 게시 단계 실패로 root가 올라갔을 수도 있으면(`uncertain`) 마커를 유지해 재실행이 건너뛴다. 그때 알림은 계정을 먼저 확인하라고 적는다.
- root만 올라간 날의 알림은 첫 글을 지운 뒤 `force_republish: true`로 다시 올리라고 적는다([§8](#게시량-메트릭과-날짜-전달-다이제스트에서-비주얼-lambda로)).
- 부분 전달과 전면 실패는 ERROR로 로깅되고, 비주얼 Lambda가 `ALERT_SNS_TOPIC_ARN`이 있을 때 SNS 알림을 올린다. 없으면 no-op이다.

**best-effort 계약.** API 오류는 로깅 후 건너뛰고 raise하지 않는다. `application/research.py`의 리서치 경로가 이 계약에 기댄다. 단 자격증명(`THREADS_ACCESS_TOKEN`,
`THREADS_USER_ID`) 부재는 ERROR로 올린다. `enable_threads_post`가 켜진 구성에서 자격증명이 없으면 그날 다이제스트가 어디에도 전달되지 않으니, INFO "skipping" 한 줄로
넘길 사건이 아니다.

**토큰 갱신.** `entrypoints/threads_refresh_handler.py`와 EventBridge 스케줄(`threads_token_refresh_days`)이 60일 만료 장기 토큰을 갱신해 SSM에 재기록한다
([§11](#application_stack)).

- 토큰은 갱신 요청의 쿼리 문자열에 실리고 httpx는 오류 문구에 요청 URL을 넣는다. 그래서 실패는 상태 코드와 응답 앞부분만 로그에 남기고 URL 없는 예외를 `from None`으로
  다시 던진다. 그대로 `str(e)`를 남기면 첫 갱신 실패에서 장기 토큰이 CloudWatch에 적힌다.
- SSM에 쓴 뒤에는 AI판 상태 접두사에 하트비트(`<s3_prefix>/digest_state/threads_token_refreshed.json`, `{"refreshed_at": <UTC ISO>}`)를 남긴다. 스케줄 규칙이 꺼지면
  실패하는 실행이 없어 오류 알람이 울리지 않으니, 갱신이 멈춘 것은 이 파일이 낡는 것으로만 보인다([§8](#알림)의 Run Health).
- 하트비트 쓰기가 실패하면 토큰은 갱신됐어도 raise해서 Errors 알람이 바로 원인을 알린다.

독자 댓글 자동 답글은 두지 않는다([결정 기록](decisions.md#2026-12-13-댓글-자동-답글-제거-운영자-결정)).

## 6. LLM 팩토리 (`adapters/bedrock.py`)

### 의존성 경계

이 프로젝트는 `langchain-core`(프롬프트, 출력 파서, 러너블, 콜백)와 `langchain-aws`(모델 클래스)만 쓴다. **최상위 `langchain` umbrella 패키지는 의존성이 아니며
다시 추가하지 않는다.** 아무것도 import하지 않으면서 `langchain-text-splitters`와 `sqlalchemy`를 끌고 오고, 그 둘은 이 코드가 도달하지 않는 경로의 권고로 pip-audit
게이트를 실패시킨다.

### 모델 팩토리

`BedrockLanguageModelFactory.get_model(stage, **kwargs)`가 그 단계의 모델(`models.for_stage(stage)`)로 `ChatBedrockConverse`를 반환한다. 리전은
`BedrockCrossRegionModelHelper`가 해석한다.

- `global.` inference-profile ID를 먼저, 없으면 리전 프리픽스(us-west-2면 `us.`)를 붙인 ID로 해석한다.
- 이 프로젝트의 application inference profile이 있으면 그 ARN을 우선한다([비용 귀속](#비용-귀속-application-inference-profile)).

**모델 클래스는 하나다.** `ChatBedrock`과 갈리는 분기도, thinking이나 1M 컨텍스트, 성능 레이턴시를 구성하는 역량 레이어도 없다.

- 해석기가 항상 profile ARN이나 `global.*` id를 돌려주니 다른 분기는 도달 불가이고, 레지스트리의 플래그는 **Converse** 기준의 값이다.
- 해석이 맨 모델 id로 폴백해도 Converse가 그것을 받는다.

**생성자 표면은 테스트로 고정한다.** `ChatBedrockConverse`가 pydantic `extra="forbid"`이니 프레임워크 메이저 업그레이드가 kwarg 하나를 바꾸면 즉시 깨진다. 나머지
테스트는 config 딕셔너리만 검증하니, 그 딕셔너리를 실제 클래스에 넣어 보지 않으면 그린으로 배포된다. 그래서 `tests/test_model_factory.py`의
`TestModelClassConstructorSurface`가 배포 환경에서만 도는 profile ARN 경로까지 포함해 실제 인스턴스를 생성한다.

**모델 ID와 단계별 선택.** 단계는 `shared/models.py`의 `ModelStage`이고, 유스케이스는 `get_model(ModelStage.X)`로 모델을 받을 뿐 모델 ID를 모른다. 어느 단계가 어느
모델로 도는지는 설정의 `models:` 절이 정한다.

- `models.stages`에 적은 단계는 그 모델로 돈다.
- 적지 않은 단계는 코드 기본값(`STAGE_DEFAULTS`: 리서치·평가 판정 Opus 5.5, CountTokens Sonnet 4.6) 또는 `models.default`(코드 기본 Sonnet 5.5)로 돈다.

내장 모델(`BUILTIN_MODELS`)은 다음과 같다.

- Claude Sonnet 4.6과 5.5 계열(Sonnet, Opus, Haiku)
- GPT `openai.gpt-6.1-terra`, `openai.gpt-6.1-sol`, `openai.gpt-6.2-sol`, `openai.gpt-6.2-astra`(6.2는 2026-12-17 확인). GPT도 같은 Bedrock Converse API로 `global.`
  프로필을 거쳐 호출하니 모델 클래스와 해석 경로가 그대로다.

모델을 더하거나 바꾸는 방법은 다음과 같다.

- 새 모델은 Converse로 검증한 플래그(tool choice, effort, temperature, 출력 상한)와 가격을 `models.registry`에 적으면 코드 변경 없이 쓸 수 있다(같은 키로 내장 모델의
  값도 덮는다).
- 등록되지 않은 ID는 설정을 읽을 때 거부되니, 잘못 적은 모델이 게시 도중에야 드러나지 않는다.
- 설정은 이미지에 구워지므로 바꾼 뒤 배포해야 반영된다.
- 한 번의 로컬 실행만 다른 모델로 돌릴 때는 설정 파일 대신 환경변수 `OMNISUMMARY_MODELS`를 쓴다(`"<id>"`는 `models.default`, `"default=<id> ranking=<id> image=<id>"`는
  여럿; `Config.load`가 파일과 같은 검증을 거쳐 덮는다).
- `uv run python scripts/models.py`는 등록된 모델과 그 판의 단계별 모델을 보여 준다(호출 없음).

단계별 모델은 다음과 같다. 이 표가 정본이고, README와 CLAUDE.md는 모델 id만 옮긴다.

| 단계(`stage=`) | 설정 | 모델 | 이유 |
|------|------|------|------|
| 랭킹(`ranking`) | `models.stages.ranking` | Sonnet 5.5(코드 기본, 투자판), AI판 config는 Opus 5.5 | 판마다 다르다(아래) |
| 다이제스트(`digest`), 그라운딩(`grounding`), 근거 시사점(`evidence-queries`, `evidence-implication`), 비주얼 편집기(`visual-editor`)와 아트 디렉터(`visual-synopsis`), 같은 이야기 묶음(`story-groups`), 리서치 사실 확인(`research-fact-check`), 제공 현황(`availability`) | `models.default` | Sonnet 5.5 | Opus 5.5는 lead와 본문 길이 스펙을 넘겼고 비용이 두 배를 넘었다 |
| 트렌드(`trends`), 쿼리 정제(`query-refine`) | `models.default` | Sonnet 5.5 | 짧은 구조화 출력 |
| 딥 리서치(`research`), 평가 판정(`eval-judge`) | 코드 기본값 | Opus 5.5 | 온디맨드 실행이고 품질이 결과물의 전부다 |
| CountTokens(`token-count`) | 코드 기본값 | Sonnet 4.6 | 5.5 계열은 CountTokens를 지원하지 않는다([토큰 카운트](#토큰-카운트)) |
| 이미지(`visual-render`) | `models.image` | `gpt-image-2.5-sunburst` | [§5.6](#56-데일리-비주얼-daily_visualpy) |

- 랭킹: 투자판은 Sonnet이 절반 이하 비용으로 블라인드 풀 심사를 이겼고 풀도 늘 찬다. AI판은 Sonnet이 점수를 낮게 매겨 `min_score` 0.6에서 12석 풀이 차지 않았다
  ([결정 기록](decisions.md#2026-11-03-11-05-랭킹-모델-코드-기본-sonnet-55-ai판-opus-55)).
- 다이제스트·그라운딩 등의 행: 단계마다 `models.stages`로 따로 바꿀 수 있다([결정 기록](decisions.md#2026-10-11-다이제스트-모델-sonnet-55)).
- 딥 리서치·평가 판정: 한 실행은 대략 수 분, 십여 사이클이고 입력의 대부분이 캐시 읽기다.
- CountTokens: CountTokens를 지원하지 않는 모델로 바꾸면 config 로드에서 거부한다.

등록하지 않은 모델과 가격이 없는 모델은 다음과 같다.

- Fable 5.1과 5.2는 등록하지 않았다. Bedrock이 계정의 기본 데이터 보존 모드에서 이 모델들을 거부하고("data retention mode 'default' is not available for this model"),
  쓰려면 계정 단위의 설정 변경이 필요하다.
- GPT-6.3 Astra도 등록하지 않았다. 이 계정의 분당 토큰 할당량이 0이라 호출마다 ThrottlingException이 나서 플래그를 확인할 수 없었다(2026-12-17). 할당량을 받은 뒤
  같은 확인을 거쳐 더한다.
- GPT 모델의 가격은 Bedrock 가격 API에 없어 비워 두었고, 사용량 로그에는 `usd=unpriced`로 남는다.

**GPT는 기본값이 아니다.** GPT-6.1 Sol은 다이제스트 블라인드 비교에서 Sonnet 5.5에 졌고, 근거 없는 주장을 덧붙인 것도 GPT뿐이었다. 딥 리서치는 GPT-6.1 Sol로도 끝까지
돈다([결정 기록](decisions.md#2026-10-gpt-61-sol-기본값으로-쓰지-않음)).

**레지스트리 플래그(`LanguageModelInfo`)는 Converse로 직접 확인한 값이다.** 재확인에 실제 호출 비용이 드니 docstring에도 같은 사실을 적어 두었다.

- `provider`: `"anthropic"`(기본값) 또는 `"openai"`.
  - effort 필드 이름, ARN의 `provider`, 리서치 에이전트의 캐싱 여부가 이 값으로 갈린다.
  - GPT 모델에는 `disable_streaming=True`도 명시한다. 파이프라인 호출은 모두 스트리밍이 아닌 `ainvoke`라 동작은 같고, langchain-aws가 GPT 모델을 만들 때마다 남기던
    스트리밍 미검증 경고만 사라진다.
- `supports_temperature`: Sonnet 4.6만 True다.
  - 나머지는 비기본 `temperature`를 ValidationException으로 거부하고, 레거시 `thinking.type="enabled"`/`budget_tokens`도 거부한다.
  - 팩토리는 False인 모델에 `temperature`를 보내지 않는다.
- `supports_forced_tool_choice`: Opus 5.5와 Sonnet 5.5는 `tool_choice`의 `any`와 `tool`을 거부한다. Haiku 5.5와 GPT-6.1은 받는다.
  - 팩토리는 이 값을 **항상** `supports_tool_choice_values`로 명시한다. True면 `("auto", "any", "tool")`, False면 `("auto",)`다.
  - langchain-aws의 추론에 맡기면 틀린다. id에 "claude"가 있으면 강제 선택을 지원한다고 보고, application inference profile ARN과 모든 GPT id에는 `()`를 추론한다.
    그러면 Opus·Sonnet 5.5는 global id에서 도구를 강제해 400이 나고, GPT는 강제되지 않은 `with_structured_output`에 산문으로 답해 결과가 `None`으로 파싱된다.
  - False인 모델이 도구를 부르지 않고 답하면 `VisualGenerator.brief()`가 명시적인 오류를 낸다.
- `effort`: Opus 5.5와 Haiku 5.5는 effort 기본값이 `medium`이고, GPT-6.1도 기본값이 `high`보다 낮다.
  - 그래서 이 모델들은 `effort="high"`로 고정한다. 단계의 모델을 바꿨다고 추론 깊이가 조용히 낮아지지 않게 하려는 것이다.
  - 필드 모양은 `request_fields()`가 provider별로 만든다. Claude는 `{"output_config": {"effort": "high"}}`, GPT는 `{"reasoning": {"effort": "high"}}`다. GPT는
    `output_config`를 거부한다("Unknown parameter").
  - 팩토리는 이 값을 `additional_model_request_fields`로, 리서치 에이전트는 Strands `additional_request_fields`로 보낸다.
  - 5.5 계열은 thinking을 끌 수 없고 생략하면 adaptive로 돈다.
- 스키마 모양의 답은 json_schema 제약 출력으로 받는다(`method="json_schema"`). 스키마 밖의 답은 `OutputParserException`이 된다.

### 단계 태깅과 사용량 로깅

`get_model(ModelStage.RANKING)`처럼 단계를 받고, 그 단계 이름(`ranking`, `story-groups`, `digest`, ...)이 로그의 `stage=`가 된다. 붙은 콜백이 호출마다
`LLM usage stage=... model=... input=... output=... cache_read=... cache_write=... usd=...`를 남긴다.

- 청구는 모델 단위인데 여러 단계가 한 모델을 공유하니, 이 태그 없이는 토큰 총량을 쓴 주체로 되짚을 수 없다.
- 단계 이름을 바꾸면 그 단계의 비용 이력이 갈라진다.
- 평가 하네스의 판정은 `eval-judge`다.

리서치 에이전트는 `get_model`을 우회하니 대신 CLI 결과 JSON의 `usage`가 입력, 출력, 캐시 읽기·쓰기 토큰과 `usd`를 보고한다.

- 여기서 `input_tokens`는 캐시를 뺀 입력이다(Bedrock 원래 값). 파이프라인 로그의 `input=`은 langchain-aws 관례대로 캐시 읽기·쓰기를 포함한다.
- 리서치 사실 확인은 `get_model`을 거치므로 이 로그에 `stage=research-fact-check`로 남고 CLI의 `usage`에는 들어가지 않는다.
- 텔레메트리는 설계상 best-effort이며 어떤 읽기 실패도 생성을 막지 못한다.

금액은 `LanguageModelInfo.price`(백만 토큰당 달러: 캐시 안 된 입력, 출력, 캐시 읽기, 캐시 쓰기)로 계산한다.

- 값은 Bedrock Standard 티어의 global 교차 리전 프로필 가격(Anthropic 정가와 같다. geographic 프로필은 10% 비싸다)이다.
- langchain-aws의 `input_tokens`는 캐시 읽기·쓰기를 포함하므로 그만큼 빼고 각 단가를 곱한다.
- 가격이 없는 모델은 `usd=unpriced`로 남는다. 파이프라인 단계의 기본 모델이 모두 가격을 갖는지 테스트가 고정한다.

같은 방식으로 이미지와 Tavily도 사용량을 남긴다.

- 이미지: `Image usage stage=visual-render model=... input_tokens=... text_input_tokens=... image_input_tokens=... output_tokens=... usd=...`(OpenAI 토큰 단가: 텍스트
  입력 $5, 이미지 입력 $8, 이미지 출력 $30 per MTok)
- Tavily: `Search usage stage=web-search|page-fill|pin-extract|research-search|research-read|evidence-search credits=...`. Tavily는 요금제마다 크레딧 단가가 달라 크레딧
  수만 잰다(`include_usage=True`로 응답이 보고한다).

Lambda에서는 호출마다 EMF 레코드도 하나 남긴다.

- `LLMCostUSD`·`ImageCostUSD`·`TavilyCredits` 지표가 Project/Stage/Edition 차원으로 쌓이고, `spend_stage`·`spend_model`과 토큰 수는 속성으로 붙는다.
- 로컬에서는 stdout이 CLI의 출력이라(리서치 CLI는 JSON 하나만 낸다) EMF를 내지 않는다.
- 판들이 같은 태그의 inference profile을 쓰므로 Cost Explorer로는 판별·단계별 비용을 가를 수 없다. 그 집계는 `scripts/cost_report.py [--days N] [--by stage|function]`가
  배포된 Lambda 로그를 Logs Insights로 읽어 낸다(읽기 전용).

### 비용 귀속 (application inference profile)

온디맨드 `InvokeModel`은 과금 대상 리소스가 없어서 비용 할당 태그가 붙지 않는다. 그래서 `BedrockCrossRegionModelHelper`가 시스템 프로필을 해석한 뒤, 이 프로젝트의
application inference profile(`{project}-{stage}-{model-slug}`)을 찾아 그 ARN을 반환한다.

- 이름은 `application_profile_name(model_id, project, stage)` 하나가 만든다.
- `scripts/put_inference_profiles.py`는 `config.aws.project_name`/`stage`로 이름과 `Project`·`Stage` 태그를 함께 정한다.
- 런타임 해석기는 스택이 같은 config에서 넣는 `PROJECT_NAME`/`STAGE`를 쓴다. 그래서 dev가 아닌 스테이지에서도 두 경로가 같은 이름을 본다.

해석이 이 한 곳뿐이라 LangChain 팩토리와 Strands 리서치 에이전트가 함께 커버된다.

- 프로필이 없거나 조회가 거부되면 시스템 프로필로 조용히 폴백한다. 리포팅이 생성을 막아서는 안 된다.
- `ChatBedrockConverse`는 ARN에 `provider`를 요구한다. ARN에는 모델 계열이 없으니 config 빌더가 레지스트리의 `provider`(`anthropic` 또는 `openai`)를 붙인다.

단계의 모델을 바꾸면 그 모델의 프로필을 `put_inference_profiles.py`로 다시 만든다. 없으면 시스템 프로필로 돌고 비용이 태그되지 않는다.

- 스크립트는 `config/config.yaml`과 다른 판의 `config/<판>.yaml`을 모두 읽어 쓰이는 모델마다 프로필을 만든다(CountTokens는 프로필을 거치지 않으니 뺀다).
- 스크립트는 런타임 해석기가 돌려주는 것을 `copyFrom`으로 쓴다.
  - ARN은 그대로 쓴다.
  - 시스템 프로필 id(`global.`, `us.` 등)는 계정이 든 `inference-profile` ARN으로 바꾼다.
  - 해석이 맨 모델 id로 폴백했으면 계정 없는 `foundation-model` ARN으로 바꾼다.
- `config/config.yaml`이 없으면 템플릿의 project/stage로 이름을 짓게 되니 실행하지 않는다.

> **IAM 주의.** `application-inference-profile`은 `inference-profile`과 다른 ARN 리소스 타입이라 정책에 따로 넣어야 한다. 누락하면 프로필이 존재하는 순간 모든 Bedrock
> 호출이 AccessDenied가 된다.

### 토큰 카운트

`count_tokens(text)`와 `truncate_to_tokens(text, max_tokens)`는 로컬 휴리스틱이 아니라 Bedrock CountTokens API로 권위 있는 카운트를 얻는다.

- 일부 베이스 모델만 CountTokens를 노출하니 호출자 모델과 무관하게 항상 `token-count` 단계 모델(Sonnet 4.6)로 카운트한다. 그래서 두 함수는 단계를 받지 않는다.
- GPT 모델도 CountTokens가 없어 같은 Sonnet 4.6 카운트를 쓴다. 토크나이저가 다르니 근사치지만 잘라내기 예산에는 충분하다.

**토크나이저 주의.** 카운트를 맡는 Sonnet 4.6과 실제로 읽는 5.5 모델은 토크나이저가 다르다. 측정하면 Sonnet 4.6은 영어를 약 1.7배 적게 센다. 그래서
`item_text_max_tokens`는 5.5 모델이 읽는 실제 토큰보다 작게 잡힌 상한이다.

카운트와 잘라내기의 세부 동작은 다음과 같다.

- cross-region `global.`이나 `us.` 같은 프리픽스는 베이스 id로 벗긴다.
- 오류가 나면 그 실행의 남은 카운트를 글자 수(`len(text)`)로 폴백한다.
- `truncate_to_tokens`는 전체 토큰 수에 비례해 문자 컷 지점을 잡고, 넘치면 같은 비율로 다시 줄여 몇 번 안에 맞춘다(맞지 않을 때만 그 아래를 이진 탐색한다).
- 그래도 수백 항목을 자르는 랭킹 입력에서는 CountTokens가 스로틀되므로, 랭커는 `pipeline.ranking_text_max_chars`(투자판 1,500자)가 있으면 CountTokens 없이 글자 수로
  자른다([결정 기록](decisions.md#2026-11-02-랭킹-입력의-counttokens-스로틀)). 점수는 앞부분으로 매기고, 에디터와 그라운딩은 `item_text_max_tokens`로 잰 전문을 읽는다.

**메모이제이션.** 결과를 팩토리 인스턴스에 텍스트 해시로 캐시한다.

- 프롬프트 빌드가 같은 항목 텍스트를 랭커와 다이제스트, 그라운딩 단계에서 반복 카운트하고 `truncate_to_tokens`가 겹치는 prefix를 여러 번 재는데, 각각 별도로 API
  호출될 것을 캐시가 흡수한다.
- 팩토리는 Lambda invoke당 한 번 생성되니 캐시도 그 범위로 bounded다.

### 시크릿 헬퍼

`resolve_secret(env_var, ssm_suffix)`는 env를 먼저 보고 그다음 SSM(`/{project}/{stage}/{suffix}`, SecureString 복호화)을 본다.

- OpenAI 키는 데일리 비주얼의 gpt-image 렌더에서만 쓰이고, Tavily 키는 리서치 백엔드와 웹 검색 수집기에서 같은 순서로 해소된다.
- 사다리는 이 하나뿐이다. 사본을 두면 플레이스홀더 처리와 리전 해석이 빠진 채로 갈라진다.

**리전은 `aws_region()`이 정한다.** 다음 순서로 본다.

1. env(`AWS_REGION` → `AWS_DEFAULT_REGION`)
2. 없으면 `config.aws.region`
3. 그것도 비면 `None`을 돌려 boto3가 프로파일에서 풀게 한다.

모듈마다 기본 리전 리터럴을 들고 있으면 `config.aws.region`과 갈라져, 다른 배포에서 SSM이나 AgentCore 호출이 엉뚱한 리전으로 간다.

env가 config보다 앞이라는 순서는 SSM 클라이언트(`adapters/aws.py`의 `_ssm_client`)에서는 AWS 안에서만 쓴다.

- AWS 밖에서는 `config.aws.region`이 먼저다. 모델 호출용으로 `AWS_REGION=us-west-2`를 물려받은 셸에서 SSM 조회가 그 리전으로 가 시크릿을 못 찾는 일을 막는다.
- AgentCore Memory와 상태 버킷, Threads 이미지 업로드도 `config.aws.region`과 설정된 프로필로 세션을 만들어 영향을 받지 않는다
  ([§7.2](#72-다이제스트-스냅샷--agentcore-memory-adaptersmemorypy)).
- Lambda에서는 `AWS_REGION`이 함수 리전이라 문제가 없다.

### 프롬프트 캐싱

Bedrock 프롬프트 캐싱의 체크포인트 최소치는 Opus·Sonnet·Haiku 5.5 기준 512 토큰이다(TTL 5분 또는 1시간). 최소치보다 재사용이 문제라서 효과가 있는 곳에만 적용한다.

**에이전트에는 적용한다.** 시스템 프롬프트와 도구 스키마, 누적된 도구 결과가 매 ReAct 스텝마다 재전송되니 그 프리픽스를 캐싱한다.
`BedrockModel(cache_config=CacheConfig(strategy="anthropic"))`(`adapters/research_agent.py`)이다.

여기서 `"auto"`가 아니라 `"anthropic"`인 것이 중요하다.

- Strands는 `"auto"`를 model id 문자열에 `claude`나 `anthropic`이 있는지로 판단한다. 배포되는 id는 application inference profile
  ARN(`arn:...:application-inference-profile/<opaque-id>`)이고 그 안에는 둘 다 없다. 그러면 `"auto"`는 cache point를 전부 조용히 버린다.
- 비용 귀속 프로필을 켜는 것만으로 캐싱이 꺼지는 셈이고, 리서치 턴은 누적된 대화 전체를 매번 재전송하니 모르고 잃으면 가장 비싼 기능이다.
- 그래서 문자열 추측에 맡기지 않고 레지스트리의 `provider`가 `anthropic`일 때만 `CacheConfig`를 명시한다.
- GPT는 Converse `cachePoint`를 거부하고("Cache point cannot be inserted") 캐싱을 암묵적으로 하니 설정하지 않는다.
- Claude의 검증은 `AgentResult.metrics.accumulated_usage`로 한다. 첫 호출에 `cacheWriteInputTokens`, 이후 `cacheReadInputTokens`가 나온다.

**파이프라인에는 적용하지 않는다.**

- 다이제스트와 그라운딩, 트렌드, 시각화 시놉시스는 실행당 한 번 호출되고 프롬프트와 원문이 서로 달라 재사용이 없다. 캐시 쓰기는 입력 단가의 1.25배라 재사용 없는
  캐싱은 손해다.
- 랭커의 배치들은 공통 프리픽스(지침과 최근 제목)를 갖지만, 배치가 `ranking_max_concurrency`개씩 나가 첫 묶음은 서로의 캐시를 읽을 수 없고 뒤 묶음의 절감은 측정한
  적이 없다.
- 캐싱하지 않는 것은 측정 없이 둔 기본값이고, 켜려면 실제 실행의 `cache_read`로 절감을 먼저 잰다.
- 그래서 모델 레지스트리에도 `supports_prompt_caching` 같은 플래그를 두지 않는다(모든 엔트리가 True가 되고 읽는 곳도 없다).
- 파이프라인 단계의 `cache_read`/`cache_write` 로그 필드가 항상 0인 것도 그래서 정상이다.

## 7. 메모리: 세 개의 분리된 저장소

기억해야 할 것이 세 종류이고 성격이 달라서 저장소도 셋이다.

- 트렌드는 여러 날에 걸쳐 누적되는 구조화된 상태다.
- 다이제스트 스냅샷은 Lambda 사이에 넘기는 그날의 사진이다.
- cross-day dedup 히스토리는 짧은 TTL의 원장이다.

**기억하는 것.**

- 매일 다이제스트를 분류해 `trends.json`에 트렌드별 한 줄 근거를 날짜와 함께 쌓는다.
- 날짜별 다이제스트 스냅샷(90일), 발행 URL과 Threads 게시 날짜, 최근 만화, 채점된 항목도 남긴다.

**압축하는 방식.** 요약을 다시 쓰지 않고 상한으로 자른다.

- 트렌드당 근거는 최근 `trend_max_evidence`(5)개만 남긴다. 날짜순으로 정렬한 뒤 자르므로, `--date` 백필이 오래된 날을 끝에 붙여도 새 근거가 밀려나지 않는다.
- `trend_retention_days`(30) 동안 다시 보이지 않으면 삭제한다.
- 다이제스트에는 모멘텀 상위 `trend_max_active_trends`(10)개만 넣는다.
- LLM이 매일 요약을 다시 쓰는 방식은 이력을 잃고 지어내서 쓰지 않는다.

**기억하지 않는 것.**

- 근거 5개를 넘는 오래된 흐름의 서사는 사라지고 첫 등장일과 남은 근거의 날짜만 남는다.
- 읽는 쪽(분류기와 다이제스트는 최신 근거, `recall_trends`는 최신 요지와 근거 날짜)이 그 이상을 쓰지 않는다.

### 7.1 트렌드 — 구조화 `trends.json`

`StateStore`에 저장되며 시스템 오브 레코드다(`trends.json`(`TrendMemory`)이 원천이고 렌더된 텍스트는 뷰다). 관리 주체는 `application/trend_tracker.py`의
`TrendTracker`다.

**스토어 선택(`adapters/state_store.py`의 `create_state_store`, `bootstrap.state_store`가 부른다).** `STATE_BUCKET`(env), `config.aws.state_bucket_name`, 로컬 파일 폴백
순으로 **버킷 유무만** 보고 결정한다.

- `is_running_in_aws()` 같은 플랫폼 감지로 가르면, Lambda가 아닌 호출자(로컬 리서치, 실 버킷을 향한 로컬 실행)가 `STATE_BUCKET`을 들고 있어도 trends.json을 로컬 파일시스템에 쓰게 되어 트렌드 히스토리가 갈라진다.
- AWS 밖에서는 세션을 `config.aws.profile`과 `region`으로 만들어 `.env`에 `STATE_BUCKET`을 둔 개발자가 자격증명을 잃지 않게 한다. AWS 안에서는 실행 역할, 곧 기본 세션을 쓴다.
- prefix 규약은 env 경로(`S3_PREFIX`가 곧 digest-state prefix)와 config 경로(`s3_prefix`에 `/digest_state`를 붙인다)가 서로 다르니 그대로 유지한다.

**읽기 실패는 히스토리 없음과 다르다(`StateReadError`).** 스로틀되거나 거부된 S3 GET이 `None`을 반환하면 키가 없는 것과 구분되지 않고, 다음 read-modify-write가 그
공백을 영구화한다. 발행 URL 원장과 Threads 멱등 마커가 한 번의 실패 읽기로 비워질 수 있다는 뜻이다.

- `read`는 `NoSuchKey`와 404만 조용히 없음으로 처리하고, 그 외 `ClientError`(및 로컬 `OSError`)는 `StateReadError`를 raise한다.
- 소비자는 모두 같게 처리한다. ERROR를 로깅하고, 히스토리는 모른다고 보고, 쓰기를 생략한다.
- 이 예외는 게시 경로로는 전파되지 않는다. `RollingLog.entries()`는 `[]`, `ThreadsPostLedger.already_posted()`는 `False`를 반환한다. 중복 게시는 복구할 수 있지만 미게시는 그렇지 않기 때문이다.
- `TrendTracker`는 그 실행의 trends.json 쓰기를 건너뛴다.

**LLM의 역할은 분류뿐이다.** `TrendClassifyPrompt`는 오늘 아이템이 기존 트렌드(id)의 확장인지 신규인지만 분류한다. 부기는 전부 결정론적 Python이다.

- 증거 날짜는 LLM이 아니라 코드가 찍는다.
- `last_seen`은 저장된 증거의 가장 늦은 날짜에서 도출한다(별도의 active/cooling 상태는 두지 않는다. 날짜와 momentum이 같은 정보를 준다). 그래서 같은 날 재실행이
  오늘 증거를 걷어내면 `last_seen`도 함께 뒤로 간다.
- `last_seen`이 `trend_retention_days`를 넘긴 트렌드는 보관 단계 없이 삭제한다(보관된 트렌드는 어느 독자도 읽지 않아 되살아날 수 없다).
- momentum은 recency 감쇠다. `0.5^(age/half_life)`이고 `trend_momentum_half_life_days` 기본값은 7일이다.
- 트렌드당 증거는 `trend_max_evidence`로 캡한다.
- `trend_max_active_trends`는 **읽는 쪽에만**(다이제스트용 블록, `get_trends_context`) 캡을 건다. 분류기용 `_render_existing`은 캡하지 않는다. 캡 때문에 숨긴 트렌드는
  분류기도 못 보게 되어 연장될 수 없고, 모델이 같은 주제에 중복 id를 새로 만든다.
- 동일 날짜 재실행은 멱등이다. 그날 증거를 교체한다.
  - 오늘 증거는 분류기용 목록을 렌더하기 **전에** 걷어내서, 분류기가 첫 실행의 스토리를 기존 트렌드로 보지 않는다.
  - 다이제스트용 블록도 다이제스트 날짜 **이전** 증거만 쓴다. 그렇지 않으면 그날 실행의 스토리가 재실행에 "최근 며칠의 트렌드"로 되돌아간다.

**로드 견고성.** 전체 `TrendMemory.model_validate_json`이 실패하면(스키마 드리프트나 제거된 enum 값 등) 모든 history를 버리지 않고 트렌드별로 관대하게 복구한다
(`_recover_trends`가 개별 검증해 살아남는 것만 유지한다).

- 복구가 무언가를 버렸으면(깨진 JSON 포함) 원본을 `trends.unrecovered-<시각>.json`에 먼저 남기고 평소처럼 저장한다.
- 쓰지 않고 버티면 레코드 하나 때문에 트렌드가 영원히 멈추고, 그냥 쓰면 버린 트렌드가 사라진다.
- 사본조차 못 남기면 그날은 쓰지 않는다.

**주입.** 다이제스트 생성 시 오늘 이전 증거가 있는 트렌드를 momentum 순으로 렌더해 `DigestPrompt`에 주입한다(`_render_ammunition`).

- 한 줄에 트렌드 제목과 가장 최근 증거 한 문장만 싣고(`trend_context_notes: false`면 제목만) 횟수는 싣지 않는다. 추적 일수 같은 수치를 붙이면 모델이 그 숫자를 리드에서 그대로 읊고, 그것을 막는 금지 문장이 또 필요해진다.
- 다이제스트용 블록만 `trend_max_active_trends`로 캡한다. 오래 끊긴 흐름까지 넣으면 20줄을 넘길 수 있고 대부분은 에디터가 쓰지 않는다.

### 7.2 다이제스트 스냅샷 — AgentCore Memory (`adapters/memory.py`)

`AgentCoreMemoryStore`가 그날의 스냅샷(`ranked_items`와 `digest_result`)을 단기 세션 이벤트로 기록한다(`create_event`, 세션 `digest-<date>`, 다른 판은
`digest-<판>-<date>`).

- 각 `RankedItem`이 자기 `CollectedItem`을 품고 있으니 수집 원본은 따로 저장하지 않는다.
- 데일리 비주얼 Lambda와 리서치의 `recall_digest`, `recall_cli.py`가 이 스냅샷을 읽는다.

**이벤트 한도(100k자)는 `_fit_to_limit`이 지킨다.** 넘치면 단계적으로 덜어낸다. 문자열을 바이트 단위로 자르면 JSON이 깨지니 키 단위로만 버린다.

1. 메타데이터를 뺀 남는 자리를 ranked 항목 수로 똑같이 나눠 본문을 자르고, 직렬화 길이(줄바꿈·따옴표 이스케이프 포함)로 맞을 때까지 다시 자른다. 고정 상한은 꽉 찬
   풀마다 넘쳐 만화가 기사 원문을 잃었다.
2. ranked 항목에서 본문을 빼고 메타데이터만 남긴다.
3. ranked 항목 목록을 통째로 버린다. `digest_result`는 남긴다. 비주얼 Lambda가 게시하는 것이 `digest_result`이고, 후보 목록은 만화의 원문 텍스트로만 쓰인다.
4. 그래도 넘치면 빈 스냅샷을 남긴다.

**읽기는 그 날짜의 세션을 직접 읽는다.** `get_digest(date)`가 그 날짜의 세션을 직접 읽는다.

- 비주얼 Lambda는 자기가 트리거된 날짜의 콘텐츠를 게시해야 하니 최신을 읽고 날짜를 비교하는 방식은 쓸 수 없다(`digest_result.generated_at`이 UTC라 09:00 KST 이전 실행에서는 KST 다이제스트 날짜와 어긋난다).
- 없으면 `None`이며 최신으로 폴백하지 않는다. 어제 스토리를 오늘 게시하는 것을 막는다.

**포트는 값 객체를 주고받는다.** 포트(`MemoryStore`)는 `DigestSnapshot`을 주고받는다.

- 어댑터는 직렬화된 dict만 다루고(`put_raw`/`get_raw`), 변환은 포트가 한 곳에서 한다.
- 저장된 스냅샷이 더는 파싱되지 않으면 읽기 실패(`MemoryReadError`)로 본다. 읽는 쪽마다 dict 사슬을 따라가면 필드 이름 하나가 바뀔 때 지난 기록이 조용히 빈 것으로 읽힌다.

**읽기 실패는 raise한다.** 읽기 자체가 실패하면(스로틀이나 거부) `None`이 아니라 `MemoryReadError`를 raise한다.

- `None`으로 떨어뜨리면 그날 다이제스트가 없는 것과 구분되지 않아 비주얼 Lambda가 게시를 건너뛰고 200을 반환한다.
- 게시 경로는 그대로 터뜨려 Errors 알람과 DLQ로 보낸다(`retry_attempts=0`이다).
- 보강용 읽기인 cross-day dedup 시드만 날짜별로 건너뛴다.

**세션 안에서도 최신 이벤트를 고른다.** 한 세션은 보통 이벤트 1건이지만 같은 날 재실행이 두 번째를 append하고, `list_events`는 순서를 보장하지 않는다.

- 그래서 `nextToken`을 따라 세션의 모든 페이지를 읽고 `eventTimestamp`로 최신을 고르며, 동률일 때만 페이로드의 `digest_result.generated_at`으로 tie-break를 한다.
- 세션은 그날의 실행 횟수만큼만 이벤트를 가지니 비용은 작다.
- 파싱 불가 이벤트는 건너뛰되, 그래서 아무것도 남지 않으면 예외를 올려 읽기 실패가 빈 날로 읽히지 않게 한다.

**시맨틱 recall과 장기 전략은 쓰지 않는다.**

- 관리형 추출은 트렌드의 흐름이 아니라 안정적인 사용자-사실을 뽑도록 설계돼 있어 이 용도에 맞지 않는다.
- cross-day 연속성은 `trends.json`이 담당한다([§7.1](#71-트렌드--구조화-trendsjson)).
- 메모리 리소스(`AWS::BedrockAgentCore::Memory`)는 이벤트 전용이고(단기, `event_expiry_duration` 90일) 시맨틱 전략도 `RetrieveMemoryRecords` 권한도 없다.

**스토어 선택(`adapters/memory.py`의 `create_memory_store`, `bootstrap.memory_store`가 부른다).** `MEMORY_ID`(CDK가 Lambda와 리서치 Runtime에 넣는다)가 있으면 그 id를,
없으면 스택이 만든 메모리를 이름(`digest_memory_name(project, stage)`, CDK와 같은 함수)으로 찾아 `config.aws.region`에서 연다.

- 로컬 실행(`main.py`, `research_cli.py --local`, `recall_cli.py --local`)이 배포된 스냅샷을 읽게 하려는 것이다. 로컬 파일로 떨어지면 cross-day dedup은 어제를 못 보고 `recall_digest`는 거의 모든 날짜에 답하지 못한다.
- 이름 조회와 이벤트를 읽는 `bedrock-agentcore` 클라이언트는 하나의 세션을 쓴다. 프로필은 `available_boto_profile(config.aws.profile)`, 리전은 스택 리전
  (`config.aws.region`)이다.
  - 셸의 `AWS_PROFILE`과 `AWS_REGION`은 다른 계정이나 모델 호출 리전을 가리킬 수 있고, 읽기 클라이언트만 기본 세션을 쓰면 이름으로 찾은 메모리를 "Memory not found"로 답한다.
  - AWS CLI로 확인할 때도 `--profile`과 `--region`을 넘긴다.
- `LocalMemoryStore`(`digest_*.json`)는 호출자가 `base_dir`를 넘겼거나 `aws.profile`이 비어 있을 때만 쓴다.
- 조회 자체가 실패하면(만료된 SSO, 권한, 스로틀) `MemoryReadError`를 던진다. `aws.profile`을 설정했는데 조회 결과에 메모리가 없을 때도 같다.
  - 설정한 프로필이 이 머신에 없으면 기본 자격 증명으로 조회하는데, 그것이 다른 계정이면 메모리가 없으니, 로컬 파일로 떨어지면 배포가 쓴 날짜를 "저장된 것 없음"으로 답하게 된다.
  - `recall_digest`는 이 오류를 "읽지 못했다"로 전하고, 다이제스트 실행(`run_pipeline`)은 실패해도 멈추지 않는다.

**윈도 조회.** `get_recent_digests(before, days)`가 cross-day dedup 시드를 제공한다([§7.3](#73-cross-day-dedup-히스토리-applicationhistorypy)).

- 세션 id가 날짜로 정해지니 `before` 이전 `days`일의 세션을 직접 읽고, 세션 목록을 페이지네이션하지 않는다(그래서 `ListSessions` 권한도 필요 없다).
- `before` 당일은 빼서 같은 날 재실행이 자기 스토리를 살리게 한다.
- 한 날짜의 읽기 실패는 경고하고 건너뛴다.

### 7.3 cross-day dedup 히스토리 (`application/history.py`)

`StateStore` 위에 작은 구조 세 개가 올라간다.

**`PublishedUrlLedger` (`published_urls.json`).** 정규화 URL에서 마지막 발행 ISO 날짜로 가는 롤링 맵이고 TTL은 `published_url_ttl_days`(기본 6)다.

- `recent_urls(today)`는 같은 날을 뺀 TTL 안의 날(`age != 0`이고 `-ttl < age < ttl`)을 반환한다.
  - 더 늦은 날도 들어가서, 옛 날짜 backfill이나 DLQ 재생이 그 뒤 날에 실린 기사를 다시 싣지 않는다.
  - 같은 날(age 0)을 빼니 같은 날 재실행이 자기 다이제스트를 재현할 수 있다. within-run 중복은 집계기가 처리한다.
- `record()`가 발행 URL을 오늘로 찍어 병합하고 TTL 밖 항목을 prune한다.
- 이미 더 늦은 날짜로 찍힌 URL은 그대로 둔다. `--date` backfill이 최근 발행을 옛 날짜로 덮으면 그 URL이 윈도에서 일찍 빠져 다시 실릴 수 있기 때문이다.

**`RollingLog`.** 한 JSON blob에 담는 capped FIFO다. 최근 만화(`recent_comics.json`)에 쓴다. `append(record, dedup_key=...)`로 같은 키 값의 기존 항목을 교체할 수 있어,
`date`로 dedup하면 같은 날 재실행이 항목을 중복 추가해 윈도를 잠식하지 않는다.

**`ThreadsPostLedger` (`threads_posted.json`).** 데일리 Threads 게시의 멱등 마커다.

- `{date: owner_run_id}` 맵으로 저장하고, 가장 최근에 마크한 90개만 남긴다. AgentCore 이벤트 보존 기간과 같아야 보존 기간 안의 어떤 날을 재생해도 마커가 있다.
- 날짜순이 아니라 마크한 순서라서 `--date`로 되살린 옛 날짜도 바로 밀려나지 않는다(예전 bare-list 형식은 읽지 않는다).
- 호출자(비주얼 Lambda)가 여러 분에 걸친 게시 전에 날짜를 마크하고 실패하면 롤백한다.
  - `unmark`은 소유권 스코프다. 자기 `run_id`(correlation id)일 때만 해제한다. 그러지 않으면 동시 invocation의 실패 롤백이 성공한 게시의 마커를 지우고 다음 실행이 중복 게시한다.
  - read-modify-write 자체는 원자적이 아니지만(락이 없다), 남의 성공을 내 실패가 지우는 경로는 이 스코프가 막는다(동시 실행은 비주얼 Lambda의 동시 실행 1이 막는다, [§11](#application_stack)).
- 원장을 읽지 못하면(S3 오류) 알 수 없는 것으로 보고 아무것도 쓰지 않는다.
- 읽혔지만 JSON 객체가 아니면(손으로 고치다 깨진 파일) 원문을 `threads_posted.corrupt.<epoch>.json`으로 옮겨 두고 빈 원장으로 다시 시작한다.
  - 그대로 두면 다시는 쓰이지 않아 이후 모든 게시가 보호 없이 나간다.
  - 옛 날짜의 재게시 보호는 옮겨 둔 파일의 날짜를 손으로 합쳐야 돌아온다([운영 문서](operations.md#threads-게시-원장이-깨졌을-때)).

**`published_urls_from_snapshots`.** 과거 다이제스트 스냅샷의 `content.items[].url`을 뽑아, dedup이 원장뿐 아니라 AgentCore Memory 히스토리로도 self-heal되게 한다.
원장이 비어도 작동한다.

**시드와 기록(`run_pipeline`).**

- exclude 집합을 원장과 최근 AgentCore Memory 스냅샷 양쪽에서 시드한다(원장이 제외하는 것과 같은 창, 1일 전부터 TTL 하루 전까지. TTL 당일에는 둘 다 같은 스토리를 다시 허용한다).
- 생성 후에는 발행된 `content.items` URL을 원장에 기록한다.
- 최근 lead와 최근 스토리 제목은 따로 저장하지 않고 스냅샷에서 꺼낸다.
  - `run_pipeline`이 `load_recent_history`로 두 창 중 긴 쪽(`RECENT_TITLE_DAYS`=14일)을 `get_recent_digests_dated`로 한 번만 읽고 날짜로 나눈다.
  - lead와 implication(`recent_angles`)은 원장 창의 스냅샷에서, 제목(`_recent_story_titles`)은 긴 창에서 꺼낸다.
  - 제목 창이 원장 창보다 긴 것은, 같은 출시가 일주일 넘게 지나 다른 매체의 기사로 다시 들어오기 때문이다.
- 스냅샷이 없는 날(판 시작 전, 건너뛴 날)은 INFO 로그만 남긴다.

**같은 계정의 다른 판(`pipeline.sibling_editions`).** 판들은 한 Threads 계정에 올라가므로, 다른 판의 그날과 전날 스냅샷(`sibling_snapshots`. 07:00 판과 19:00 판이라
같은 날짜가 이미 올라가 있을 수 있다)을 입력에 더한다.

- 제목은 `recent_titles`에, lead와 implication은 `recent_leads`에 더한다.
- 규칙이 아니라 입력이다. 판마다 자기 이력만 보면 두 판이 같은 이야기를 같은 논지로 다룬다([결정 기록](decisions.md#2026-11-06-같은-계정의-다른-판을-반복-방지-입력에)).
- 만화 기록(`recent_comics.json`)은 판마다 S3 접두사가 IAM으로 갈라져 있어 나누지 않는다.
- 읽기 실패는 그 맥락만 잃는다.

**에디터 프롬프트의 현재 모양**([결정 기록](decisions.md#2026-11-06-에디터-프롬프트-정리와-판정-원문)).

- 본문 숫자 개수 상한은 없다.
- 리드가 트렌드와 반드시 이어야 한다는 문장도 없다(리드가 어제 기사의 수치를 "더 넓은 흐름"으로 다시 꺼냈다).
- 제목은 "본문 없이 루트 글에서 읽히는 쉬운 말"이다.
- AI판은 트렌드 맥락에 최신 메모 없이 제목만 넘기고(`pipeline.trend_context_notes: false`), 투자판은 메모를 받는다.

**투자판은 원문 두 건을 싣는다(`pipeline.primary_quota`, `primary_source_types`).** 운영자가 정한, 품질 우선 선택(에디터의 선택에 소스별 몫을 두지 않는다)의 예외다
([결정 기록](decisions.md#2026-11-07-투자판-원문-두-건-보장과-리서치-pdf-본문)).

- 랭킹이 끝난 후보 풀에서 `primary_source_types`(증권사 리서치, X) 중 점수가 가장 높은 `primary_quota`(2)건을 반드시 실을 이야기로 표시한다. `require_primary`가
  `primary` 표시를 붙이고, 에디터는 `--pin-url`의 `pinned`와 같은 반드시 싣기 경로(`must_carry`)로 다룬다.
- 그중 리서치 노트에는 첨부 PDF의 본문을 붙인다(`NoteText` 포트, `adapters.collectors.naver_research.note_text`).
  - 원문 보장만으로는 요약과 트윗으로 본문을 쓰게 되어 사실 충실도가 떨어지고, PDF 본문을 함께 붙여야 이겼다.
  - 읽는 양은 에디터가 한 항목에서 읽는 예산(`item_text_max_tokens`, 한 글자는 많아야 한 토큰)까지다.
  - 내려받기와 해석에는 각각 시간 상한을 둔다. 압축된 페이지 내용 몇 KB가 수백만 자로 풀릴 수 있기 때문이다.
- 원문은 소스 유형으로 정한다. 유형으로 정하면 언론사 호스트 목록이 필요 없다.
- 여러 증권사 노트를 합친 컨센서스 항목에는 한 노트의 PDF만 붙이면 치우치므로 붙이지 않는다.

**실행마다 남기는 재현 자료.** 스냅샷은 후보 풀만 담아서, 랭킹·슬롯·상한·기준 점수를 바꾼 효과를 지난 날에 다시 보려면 따로 남겨야 한다.

- `digest_state/scored_items/<날짜>.json`: 채점된 모든 항목(URL, 제목, 소스, 출처 키, 점수, 이유)과 풀 구성에 쓰인 판정.
  - 판정은 같은 이야기 묶음 번호 `story`와 그날 묶기가 돌았는지 `grouped`, 유료 확인으로 빠졌는지 `paid`, 풀에 들었는지 `in_pool`이다.
  - 판정이 없으면 풀에서 빠진 항목이 묶음 때문인지 유료 때문인지 가릴 수 없다.
  - 랭킹에서 잃은 배치의 항목은 채점되지 않아 여기에 없다.
- `digest_state/scored_texts/<날짜>.json.gz`: 집계된 모든 항목의 본문(gzip).
  - 랭킹 프롬프트·기준·모델·입력을 바꾼 효과를 지난 날에 다시 채점해 보기 위한 것이고, 기록이 아니라 스택이 30일(`SCORED_TEXTS_DAYS`) 뒤 지운다.
  - 풀을 만들기 전에 직렬화하므로 원문 보장 표시와 PDF 본문은 들어 있지 않다(이 순서가 배포되기 전에 저장된 날은 들어 있어 `eval_harness.py rank-digest`가 되돌린다).
  - 2026-12-14부터 있다.
- `digest_state/pools/<날짜>.json`: 에디터가 읽은 후보 풀 전체(본문, 원문 보장 표시, PDF 본문). AgentCore 스냅샷은 이벤트 한도 때문에 항목 본문을 자르므로, 평가 하네스는
  이 파일이 있으면 이것으로 재현한다.

**평가 하네스는 운영과 같은 입력으로 재현한다.**

- 판정자는 에디터와 같은 원문을 본다.
- 최근 제목은 `RECENT_TITLE_DAYS`(14일)이다.
- 다른 판 스냅샷은 재현하는 날의 스냅샷보다 먼저 만들어진 것만 쓴다. 07:00 투자판을 재현하면서 같은 날 19:00 AI판을 보여 주면 실제 실행에는 없던 입력이 된다.
- 판정 하나를 읽지 못해도 이미 낸 판정은 파일에 남는다.
- 케이스는 `evals/<종류>[/<판>]/<라벨>/`에 판별로 따로 쌓인다(두 판이 같은 날짜를 재현하므로 한 폴더면 서로 덮어쓴다).
- 한 케이스의 생성이 실패해도 나머지 날짜는 계속 만든다.

**반영하지 않은 측정.** 다시 제안하기 전에 결과를 본다.

- 랭킹 기준·후보 풀 자리 조정([결정 기록](decisions.md#2026-11-07-랭킹-기준자리-조정-반영하지-않음))
- 시사점 스펙 축약([결정 기록](decisions.md#2026-11-07-implication-스펙-축약-반영하지-않음))
- 만평 편집자 연속성 문장 삭제([결정 기록](decisions.md#2026-11-07-만평-편집자-연속성-문장-삭제-반영하지-않음))
- 사실 검증 서식·원문 보장 범위·손 파싱 JSON의 제약 출력 전환([결정 기록](decisions.md#2026-11-08-사실-검증-서식-원문-보장-범위-손-파싱-json-반영하지-않음))

### `recall_trends`는 어디를 보는가

혼동하기 쉬운 지점이라 따로 적는다.

- `recall_trends` 도구와 `recall_cli.py trends`는 AgentCore가 아니라 `trends.json`을 직접 읽고, 증거가 있는 트렌드 전부를 momentum 순으로 돌려준다.
- AgentCore Memory는 날짜별 다이제스트 스냅샷만 담는다([§7.2](#72-다이제스트-스냅샷--agentcore-memory-adaptersmemorypy)).

## 8. 헬스 체크와 알림

### 모델 (`domain/models.py`)

- `SourceStatus`는 `ok`, `empty`, `failed`, `stale`, `degraded` 중 하나다.
- `SourceHealth(name, item_count, status, detail)`.
- `HealthReport(sources)`는 `failed_sources`, `stale_sources`, `degraded_sources`, `empty_sources`, `summary()`를 갖는다. 넷 다 **이름 목록**을 돌려준다. 하나만 bool로 두면
  알림 쪽이 그것을 쓸 수 없어 같은 판정을 인라인으로 다시 구현하게 되고, 판정이 두 벌로 갈라진다.
- `RankingHealth(batches_total, batches_failed, items_total, items_scored, items_lost, batches_partly_lost)`는 `coverage`와 `degraded`, `summary()`를 갖고 `DigestResult.ranking_health`로 실려
  나간다.
  - `degraded`는 재시도까지 실패한 배치나 절반을 잃은 분할 배치(`batches_partly_lost`)가 있을 때다.
  - 커버리지 비율로 degrade하는 조건은 두지 않는다. 실측 커버리지는 거의 1 아니면 0으로 갈려, 비율이 실패 배치 수와 다른 것을 가려낼 여지가 없다([결정 기록](decisions.md#장애에서-나온-규칙)).
  - 빠진 id는 `items_lost`에 세어진다([§5.2](#52-랭커-rankerpy)).

STALE과 DEGRADED는 실패가 아니니 `failed_sources`에 들어가지 않는다. FAILED 승격 경로와 분리되어 있다.

### 소스 분류 (`run_collectors_with_health`)

수집기의 `health_issue`(포트의 유일한 헬스 항목, `BaseCollector`가 `park_status`와 `degraded_detail`로 만든다)를 읽어 판정한다.

- 예외가 나면 **FAILED**이고 예외 메시지를 detail에 담는다.
- park 파일이 `degraded`(stale은 나이 예산 초과, error는 읽기 불가)면 **STALE**이고 항목 수와 park detail을 담는다. 항목은 나왔지만 그 sync가 멈춰 있다는 뜻이라 OK도
  FAILED도 아닌 별도 상태다.
- 수집기가 `degraded_detail`을 남겼으면 **DEGRADED**이고 항목 수와 detail을 담는다.
  - 항목은 제때 나왔지만 그 소스의 입력 중 일부만 응답한 경우로, RSSHub 계정 피드가 대부분 실패한 상황이 그렇다. 이 상태가 없으면 40개 계정이 3개로 줄어든 날도 OK로 읽힌다.
  - STALE 판정이 더 조치 가능하니 park가 degraded면 STALE이 우선한다.
  - 이 판정은 보고와 알림만 바꾸며 집계기에 도달하는 항목은 그대로다.
- 0 항목이면 **EMPTY**이고, 조용한 날엔 정상이다. 단 `collectors.alert_on_empty`가 이름을 지목한 소스는 어두워진 것이 사건이니 로컬 실행에서도 ERROR 한 줄을 남기고
  Lambda는 알림을 올린다.
- 그 외에는 **OK**다.

### 알림

**소스 알림(`_maybe_alert`, 다이제스트 Lambda).** FAILED, STALE, DEGRADED 소스와 `collectors.alert_on_empty`가 지목한 소스의 EMPTY를 '나쁜 상태'로 보고, 빈 항목 조기 반환
이전에 판정한다. 아무것도 수집하지 못한 날에도 장애가 알려져야 한다. FAILED만 보는 게이트라면 죽은 로컬 cron이 며칠간 무음으로 지나간다.

- 메일은 상태가 바뀔 때만 간다(`domain/alerting.py`의 `decide`).
  - 바뀐 경우는 소스가 새로 나빠지거나, 다른 나쁜 상태로 바뀌거나, FAILED의 사유가 달라지거나, 회복할 때다.
  - 바뀌지 않은 실패는 로그만 남기고, 진행 중인 실패는 주 1회 모아 알린다(그날 보고가 깨끗해도 ALERT로 보낸다).
  - 같은 실패가 날마다 메일로 오면 새 실패가 그 사이에 묻힌다([결정 기록](decisions.md#2026-12-13-알림은-상태가-바뀔-때만)).
- 이전 상태는 `<prefix>/digest_state/alert_state.json`에 둔다.
  - 메일이 실제로 나간 뒤에만(또는 보낼 메일이 없을 때) 저장한다. 그래서 게시에 실패한 전환은 다음 실행에서 다시 알린다.
  - 설정에서 빠진 소스는 상태에서 지운다.
  - 수집기가 하나도 돌지 않은 날(빈 보고)은 기억한 실패를 지우지 않는다.
- 제공 현황 조회(`availability`)도 같은 규칙의 소스 하나로 다룬다. 한 입력만 보는 이 보고는 주간 요약을 보내지 않는다. 주간 요약은 모든 소스를 보는 보고의 몫이다.
- 메일은 New or changed, Recovered, Still unhealthy를 나눠 담고 subject에 해당 소스 이름을 넣는다.
- EMPTY는 지목한 소스만 포함해 reddit이나 X의 조용한 날이 매일 페이징하지 않는다.
- 알림을 받았을 때 할 일은 [운영 문서](operations.md#source-health)에 있다.

**예약 실행 감시(`_watch_runs`, AI판 다이제스트 Lambda, `application/run_health.py`).** 실행이 시작조차 되지 않으면(스케줄 규칙이 꺼졌거나 EventBridge가 건너뜀)
실패한 호출이 없으니 오류 알람이 울리지 않는다. 그런 실행 둘을 매일 도는 AI판 다이제스트 Lambda가 실행 뒤에(실패한 실행 뒤에도) 확인한다.

- Threads 토큰 갱신: 하트비트(`threads_token_refreshed.json`)가 `aws.threads_token_refresh_days` + 2일(기본 9일) 이내다.
  - 규칙이 꺼진 채 두면 60일째 토큰이 조용히 죽는다.
  - `pipeline.enable_threads_post`가 꺼진 배포는 갱신할 토큰이 없으니 이 항목을 보지 않는다.
- 판마다 다이제스트 실행: 이미지에 있는 판(AI판과 `local_editions()`)마다 가장 최근 스냅샷(AgentCore Memory, 그 판의 세션)이 그 판의 `days_between_runs` + 1일(매일 2일,
  주간 8일) 이내다.
  - 기사 0건으로 끝난 실행은 스냅샷을 남기지 않아 '실행 안 됨'으로 보인다. 그때는 EmptyDigest 알람이 먼저 울린다.
  - 금요일 주간 실행이 빠지면 EmptyDigest 알람이 그날 14:00에, 이 확인이 일요일 19:00에 알린다.
- 기록이 없으면 감시가 그 이름을 처음 본 날에 기록이 생긴 것으로 친다.
  - 첫 배포와 나중에 추가한 판이 방금 실행된 것과 같은 유예를 받고, 끝내 기록이 생기지 않으면 유예가 끝난 날 알린다.
  - 처음 본 날은 상태 파일의 `watching`에 남는다.
- 메일은 Source Health와 같은 규칙(`domain/alerting.py`의 `decide`, 바뀔 때만, 진행 중이면 주 1회)으로 `Run Health`라는 이름으로 간다.
  - 상태는 `<prefix>/digest_state/run_health_state.json`에 따로 둔다.
  - `alert_state.json`에 두면 소스 보고가 모르는 이름이라 날마다 지워졌다가 새것으로 다시 알린다.
- **독자 반응 기록.** 같은 AI/ML판 실행 뒤에 계정의 최근 7일 게시물(첫 글과 답글)마다 조회·좋아요·답글·리포스트·인용 수를 읽기 전용으로
  가져와 `<prefix>/digest_state/threads_insights/<날짜>.json`에 남긴다(`adapters/threads.py`의 `recent_post_insights`).
  - 날마다 쌓이므로 한 게시물의 반응이 며칠에 걸쳐 어떻게 느는지 볼 수 있다.
  - 첫 글의 `replies`에는 기사 답글 5개가 들어 있다.
  - 큐레이션과 블라인드 판정에는 독자 신호가 없었다(12-02~15: 첫 글 조회 평균 약 115, 좋아요·댓글 거의 0).
  - 실패해도 실행은 그대로 끝난다.
- **그날 게시물 id.** 게시할 때마다 첫 글, 답글, 별도 게시물로 올라간 답글의 id를 `<prefix>/digest_state/threads_posts/<날짜>.json`에
  이어 붙인다(`DigestPublisher._record_posts`).
  - 첫 글만 지우면 답글이 프로필에 남으니, 다시 올리기 전에 지울 목록이다.
  - 저장 실패는 경고만 남긴다.
- 읽지 못한 확인(S3·Memory 오류, 판 설정 로드 실패)은 그날 보고에서 빼고 로그만 남긴다.
  - 그러면 그 이름의 이전 상태가 그대로 이어져 거짓 회복 메일이 가지 않는다.
  - 상태 파일 자체를 읽지 못하면 그날 감시를 통째로 건너뛴다(덮어쓰면 모든 유예가 다시 시작된다).
  - 감시의 어떤 실패도 다이제스트 실행을 실패시키지 않는다.
- 토큰 갱신에는 데이터 지점(메트릭)이 없어 CloudWatch 알람으로 둘 수 없다([결정 기록](decisions.md#2026-12-15-돌지-않은-예약-실행은-매일-도는-코드가-확인한다)).
- 판마다 실행은 EmptyDigest 알람도 잡는다. AI판 자기 실행이 빠진 날은 감시도 돌지 않지만, 그 판의 EmptyDigest 알람이 잡는다.

**랭킹 헬스 알림(`_maybe_alert_ranking`, 파이프라인 이후).**

- 수집기 알림은 파이프라인 이전 호출을 그대로 두고, 랭킹 판정은 별도로 게시한다. 파이프라인 예외가 수집기 알림을 삼켜서는 안 된다.
- 랭킹이 DEGRADED여도 커버리지가 `pipeline.ranking_alert_min_coverage`(기본 0.8) 이상이면 로그만 남기고, 그 아래일 때만 알린다.
- 그 위의 실패는 대개 모델 응답이 스키마 밖이었던 경우라 운영자가 할 일이 없다([운영 문서](operations.md#ranking-health)).

**출고된 다이제스트의 소스 구성은 알리지 않는다.**

- 무엇을 내보낼지는 에디터의 판단이고([§5.2](#52-랭커-rankerpy)), 사후에 할 수 있는 조치가 없다.
- 그런 알림은 자주 울려 진짜 소스 장애 알림을 소음에 묻는다.
- 알림은 사람이 조치할 수 있는 상태에만 쓴다.

**알림 경로는 한 곳이 소유한다(`adapters/alerts.publish_alert`).**

- `ALERT_SNS_TOPIC_ARN` 조회와 `format_alarm` 조립, publish, 경고 로그, 예외 삼키기가 모두 여기 있고, 핸들러는 `fields` 조립만 갖는다.
- 두 Lambda 핸들러가 같은 루틴을 각자 들면 알림 경로 수정이 한쪽에만 적용된다.
- 계약은 "절대 raise하지 않는다"다. 알림 실패가 자기가 보고하려던 실행을 실패시켜서는 안 된다.
- 대신 게시했는지를 bool로 돌려줘, 보낸 것을 기억하는 호출자(소스 알림)는 실제로 보낸 것만 기억한다.

**알림은 귀속 가능해야 한다(`format_alarm`).**

- subject는 `[{project}/{stage}] {event} — {STATUS}`이고 project와 stage를 각 함수의 env(`PROJECT_NAME`, `STAGE`)에서 읽는다.
- 하드코딩된 기본값에 의존하면 스테이지끼리 알림이 같아져 두 번째 배포가 엉뚱한 이름으로 알린다.
- 본문 마지막 필드는 correlation id다. 운영자가 메일에서 대응되는 JSON 로그 줄로 건너갈 수 있게 한다.

### 핸들러 예외 전파

다이제스트와 비주얼, Threads 갱신 핸들러는 실패를 correlation id와 함께 로깅한 뒤 다시 raise한다.

- 500 body를 반환하면 Lambda 입장에서는 정상 종료라서 Errors 알람도 비동기 DLQ도 울리지 않는다.
- 세 함수 모두 `retry_attempts=0`이니 재시도로 인한 이중 게시 위험은 없다.

### 게시량 메트릭과 날짜 전달 (다이제스트에서 비주얼 Lambda로)

**EMF 봉투는 `adapters/metrics.emit_emf`가 소유한다.** `_aws`/Timestamp 봉투를 호출 지점마다 손으로 만들면 `"Dimensions": [[]]`로 렌더되기 쉽고, 차원이 없으면 스테이지끼리
**같은 데이터포인트**에 쓴다. 그러면 한 스테이지가 아무것도 내지 못한 날 다른 스테이지의 실행이 빈 다이제스트 알람을 초록으로 유지한다.

- 그래서 이 함수가 `PROJECT_NAME`/`STAGE`에서 읽은 `Project`/`Stage` 차원(과 기본판이 아니면 `Edition`)을 붙인다. 값이 비면 그 차원은 생략한다. CloudWatch가 빈 차원 값을 가진 레코드를 거부한다.
- CDK 알람도 같은 `metric_dimensions` 맵으로 만든다.
- 네임스페이스는 `shared/constants.METRIC_NAMESPACE` 하나다.
- EMF는 로그 한 줄이니 새 AWS 리소스는 필요 없다.
- 타임스탬프는 어느 emit 지점에서든 `datetime.now(UTC)`를 쓴다. naive 로컬 시계로 찍으면 UTC epoch ms로 해석돼 엉뚱한 시각에 기록된다.

**`DigestItemsPublished`(EMF)는 큐레이션된 스토리 수(`digest.content.items`)를 센다.** 랭커 후보 수를 세면 스토리 0건으로 게시된 날도 만점처럼 보고되어 빈 다이제스트
알람이 울리지 않는다([결정 기록](decisions.md#장애에서-나온-규칙)).

**짧은 다이제스트는 성공으로 로깅되지 않는다.**

- `_parse_content`에서 emit된 항목이 드롭되면 ERROR다. 그 뒤 다이제스트는 겉보기 정상이라 이 줄이 유일한 흔적이다.
- 반면 동일 사건을 하나로 줄여 target보다 적어진 것은 정당하니 `run_pipeline`이 WARNING으로만 남긴다.

**이미 Threads에 올라간 날짜는 수집 전에 멈춘다(`application.digest_pipeline.already_published`).** 다이제스트 Lambda와 `main.py`가 날짜를 정한 직후 `ThreadsPostLedger`를
보고, 그날이 게시됐으면 WARNING 한 줄만 남기고 끝낸다.

- 그러지 않으면 같은 날의 두 번째 실행(중복 invoke, 로컬 실행)이 게시는 건너뛰면서도 그 전에 자기 스냅샷과 원장 기록을 저장해, 그날의 기록이 아무도 보지 못한 다이제스트로 바뀐다.
- `main.py`는 `--dry-run`(아무것도 저장하지 않는다)과 `--force-republish`(다시 게시하려는 실행이다)에서는 확인하지 않는다.
- Threads 게시가 꺼져 있으면 아무것도 게시될 수 없으니 확인하지 않고, 그날 기록을 다시 만드는 실행이 된다.
- 건너뛴 Lambda도 저장된 스냅샷의 이야기 수로 게시량 메트릭을 낸다. 빈 다이제스트 알람은 메트릭이 없으면 실패로 보기 때문이다(매일 판).
- 원장을 읽지 못하면 `already_posted()`가 False라 실행은 그대로 진행한다([§7.1](#71-트렌드--구조화-trendsjson)).

**날짜를 명시적으로 넘긴다.** `_trigger_visual(digest_date)`는 날짜를 페이로드에 담아 비동기로 invoke한다.

- 비주얼 Lambda는 `_requested_date`로 그 값과 날짜가 명시됐는지를 읽고(DLQ 재생 시에는 봉투의 `requestPayload` 아래 값도 인정한다) 해당 날짜의 스냅샷만 로드한다.
- 스냅샷이 없을 때 날짜가 명시된 invoke면 raise한다. 방금 persist한 실행이 부른 것이니 그날 무출력이라는 뜻이다.
- 오늘로 폴백한 invoke, 곧 로컬이나 수동 실행은 조용히 종료한다.

**다이제스트 날짜는 이벤트가 정한다.**

- 스케줄 이벤트의 `time`(또는 명시한 `digest_date`)을 다이제스트 시간대의 날짜로 읽고, DLQ 봉투면 `requestPayload` 안을 읽는다.
- 오늘로 계산하면 자정 넘어 다시 넣은 실패 메시지가 다음 날 다이제스트를 반쪽 수집 윈도로 만들어 게시하고, 실패한 날은 끝내 다시 만들지 않는다.

**`_trigger_visual`은 best-effort가 아니다.**

- AWS(`is_running_in_aws()`)에서 `VISUAL_FUNCTION_NAME`이 비었거나 invoke가 실패하면 raise한다.
- 스냅샷은 이미 persist된 시점이라 잃는 것이 없고, 이것이 Errors 알람과 DLQ 재생을 켜는 유일한 신호다.
- 로컬에서는 `main.py`가 비주얼을 인라인으로 실행하니 env 미설정이 정상이고 no-op이다.

**스냅샷 persist가 실패하면 비주얼을 트리거하지 않고 실패한다.**

- 비주얼 Lambda가 이 스냅샷으로 게시하는 유일한 Threads 경로이니, persist가 실패한 날 트리거하면 다른 날짜의 스토리를 게시하게 된다.
- 트리거를 건너뛰고 예외를 다시 raise해 Errors 알람과 DLQ(재생 가능)로 남긴다.
- 조용히 넘기면 '완전 무출력인데 아무 신호 없음'이 된다.

**Threads 부분 전달 알림.** 비주얼 Lambda는 `ThreadsDelivery`(posted/expected)를 보고 누락이 있거나, 텍스트만 나갔거나, 게시가 실패하면 `ALERT_SNS_TOPIC_ARN`으로 SNS
알림을 올린다. 알림은 할 일까지 적는다.

- 첫 글 id(`Root post`)와, 답글인데 별도 게시물로 올라간 글의 id(`Standalone posts`)를 싣는다.
- 아무것도 올라가지 않은 날에는 저장된 스냅샷을 그대로 다시 게시하는 명령을 실제 날짜로 적는다(`entrypoints/visual_handler.py`의 `_shortfall_detail`).
  - 그날이 게시 원장에 표시돼 있지 않으면 `{"digest_date": "YYYY-MM-DD"}`만 넘기는 명령이다.
  - 표시가 남아 있으면(앞선 시도의 결과가 불확실했거나 표시 해제가 실패했다) 평범한 재게시는 건너뛰므로, 계정에 아무것도 없는지 먼저 확인하라는 말과 함께
    `"force_republish": true`를 붙인 명령을 적는다. 첫 글의 게시 단계가 실패해 첫 글이 올라갔을 수도 있는 날도 같다.
  - 저장된 다이제스트에 스토리가 하나도 없으면 다시 올려도 같으니 재게시 명령 대신 `main.py --date <날짜> --force-republish`로 새로 쓰라고 적는다.
  - 판 Lambda의 알림은 명령 앞에 `OMNISUMMARY_EDITION=<판>`을 붙인다. `main.py`는 판을 환경 변수로 고르므로, 빠지면 AI/ML판의 그날을 다시 쓴다.
  - 로컬 설정에 `aws.state_bucket_name`이 없으면 게시 기록이 운영 원장이 아니라 로컬 `digest_state/`에 남는다.
  - `main.py --force-republish`는 다시 수집하고 새로 쓰므로 다른 다이제스트가 나간다.
- 글이 하나라도 올라간 날에는 첫 글과 답글(별도 게시물 포함)을 앱에서 지운 뒤 `force_republish: true` 명령으로 저장된 다이제스트를 다시 올리라고 적는다. 지우지 않고
  올리면 첫 글이 둘이 된다.

`DigestPublisher.publish`는 콘텐츠가 있었는데 아무것도 게시되지 않은 경로(스토리 0건, 게시 예외)에서도 `threads_outcome`을 남기니(`expected>=1`) 알림과 메트릭이 조용히
넘어가지 않는다. 이미 게시된 날의 스킵과 채널 비활성 스킵은 실패가 아니니 outcome을 남기지 않는다.

**로컬 실행은 종료 코드로 알린다.** 로컬 실행에는 알림이 없다.

- `main.py`는 스냅샷을 먼저 저장하고(`persist_digest`) `publish_inline`으로 그 자리에서 게시한다.
- 수집 0건, 다이제스트 없음, 게시 실패나 미완료(`PublishIncomplete`, 스냅샷은 이미 저장됐다)면 1로 끝난다.
- 게시 결과를 EMF 메트릭으로 따로 남기지 않는다. 읽는 알람이나 대시보드가 없고, 같은 판정을 SNS 알림이 이미 낸다.

**남은 실행 시간으로 게시 경로를 묶는다.** 비주얼 Lambda는 자기 `context.get_remaining_time_in_millis()`를 평범한 monotonic float 하나로 바꿔(`entrypoints/invocation.py`의
`remaining_deadline`. context 객체는 파이프라인에 넘기지 않는다) `run(deadline=...)`에서 `DigestPublisher.publish`, `post_to_threads`로, 그리고 이미지 생성기로 흘린다.

- `deadline=None`이면(로컬 실행과 `main.py`, `--local` 리서치) 아무것도 깎지 않는다.
- 데드라인이 있으면 이미지 작업은 게시에 남길 `THREADS_PUBLISH_BUDGET_SEC`(390초) 전에 끝난다.
- root 재시도는 reply 한 건의 재시도 사다리(`THREADS_PUBLISH_RESERVE_SEC`, 시도마다 컨테이너 대기 `THREADS_MEDIA_PROCESS_WAIT_SEC`을 더해 산출한다)를 남길 때만 한다.
- 이미지 쪽에서는 moderation 재렌더(추가 `visual_image_timeout_sec` 한 판)를 시간이 없으면 포기한다.

## 9. 딥 리서치 에이전트

자유형 토픽 하나를 열린 웹과 학술 문헌, 커뮤니티로 스스로 리서치해 한국어로 합성한 출처 표기 리포트를 쓰는 자율 에이전트다. 다이제스트와 분리된 독립 리서치이며
다이제스트 항목에 묶이지 않는다. 에이전트는 Amazon Bedrock AgentCore Runtime에서 Strands로 돈다
([결정 기록](decisions.md#2026-12-13-리서치-에이전트를-agentcore-runtime으로-운영자-결정)).

**실행 위치와 인증.**

- `research_stack`(스택 이름 `<project>-<stage>-research`)이 Runtime(ARM64 컨테이너, Dockerfile의 `research` 타깃), 그 IAM 역할, Cognito 사용자 풀과
  M2M 앱 클라이언트(클라이언트 자격증명 흐름, 범위 `omnisummary-research/invoke`)를 만든다.
- Runtime은 JWT 인증기로 그 앱 클라이언트가 받은 토큰만 받는다.
- `research_cli.py`는 토큰을 받아(`adapters/agentcore_runtime.py`) Runtime을 HTTPS로 부르고 Runtime의 JSON을 그대로 출력한다.
- 그래서 호출자에게는 AWS 자격증명도 SSO 로그인도 필요 없고, `.env`의 `OMNISUMMARY_RESEARCH_*` 다섯 값(Runtime ARN, 토큰 URL, 클라이언트 id, 시크릿, 범위)만 있으면 된다.
- 호출자가 `OMNISUMMARY_EDITION`만 설정했다면 클라이언트가 그 값을 `--edition`으로 넘긴다(`with_env_edition`). Runtime에는 그 환경 변수가 없기 때문이다.

**컨테이너 서버.**

- `entrypoints/research_runtime.py`는 표준 라이브러리로 HTTP 계약을 지킨다. `POST /invocations`는 `{"result": ..., "exit_code": n}`, `GET /ping`은 `Healthy`, 실행
  중에는 `HealthyBusy`다.
- AgentCore SDK는 웹 스택을 더 들이고 pydantic을 이 프로젝트보다 낮은 판으로 묶는다.
- 같은 서버가 `action: "recall"` 요청으로 `recall_cli.py`의 되읽기(`entrypoints/recall_run.py`)도 처리한다.
- 실행 하나가 세션 하나다.

**실행은 벽시계로 묶는다.** 동기 요청은 15분에서 끝나는데(고정 할당량), 턴과 토큰 상한은 비용을 묶을 뿐 시간을 묶지 않는다(출력 10만 토큰은 Opus로 20~30분).

- 그래서 실행 전체를 `agent.research_max_seconds`(780초)가 묶는다. 그 시각에 에이전트를 취소한다(`Agent.cancel`, 실행 중인 도구는 끝까지 돈다).
- Threads 스레드는 남은 시간이 `THREADS_PUBLISH_BUDGET_SEC` 이상일 때만 게시를 시작한다(`DeliveryContext.publish_by`). 그보다 늦으면 사실 확인도 게시도 하지 않고 `warnings`에 적는다.
- 상한이 없으면 호출자가 실패로 보고한 뒤에도 실행이 계속돼 스레드를 올릴 수 있다.

**답이 없으면 실행 상태를 모른다고 답한다.** 클라이언트는 14분 30초까지 기다린다.

- 연결 자체를 못 했거나 Runtime이 요청 단계에서 거부했으면(400, 401, 402, 403, 404, 413, 429) 실행은 시작되지 않은 것이다.
- 보낸 뒤 답이 없거나(타임아웃, 끊긴 연결) 408, 424, 5xx로 답했으면 실행이 시작돼 게시까지 했을 수 있다. 이때는 "아직 끝나는 중일 수 있다"(게시
  요청이면 "아직 올라갈 수 있다, 다시 돌리지 말 것")고 답한다(`RuntimeRunUnknownError`).
- 이때 같은 `--publish threads` 요청을 다시 돌리거나 `--local`로 돌리면 같은 스레드가 한 번 더 올라갈 수 있다.

**저장과 권한.**

- 리포트는 응답에 실리고 그 판의 상태 버킷 `digest_state/research/`에도 남는다.
- 역할은 상태 버킷을 읽고, 그 아래 `research/`와 Threads 이미지 경로에만 쓴다.
- Memory는 읽기만 한다.
- SSM은 리서치가 쓰는 시크릿(`RESEARCH_SECRETS`: Tavily, OpenAlex, Threads 토큰과 사용자 id)만 읽는다.
- `--local`은 같은 실행(`entrypoints/research_run.py`)을 로컬 AWS 프로필로 이 프로세스에서 돌린다(`uv run --extra research`). 평가 하네스의 `research` 종류는 이 모드로 지금 체크아웃의 코드를
  잰다.

### 9.1 CLI 계약 (`research_cli.py`)과 호출 방식

```bash
uv run python research_cli.py "<토픽>" [--publish threads|threads-preview] [--edition invest] [--output-dir PATH] [--local]
```

계약(인자, 결과 모양, 종료 코드, 저장 위치)은 `entrypoints/research_contract.py` 한 곳에 있다. 이 모듈은 에이전트 프레임워크를 import하지 않아, Runtime 클라이언트는 기본
설치만으로 돈다.

**stdout에는 JSON 객체 하나만 쓴다.** 로그는 전부 stderr로 간다.

- 필드는 `status`(`succeeded`, `failed`, `rejected`), `topic`, `title`, `markdown_path`, `markdown`, `sources`(리포트가 인용한 URL), `images`(stage된 OG 이미지), `threads`, `model`,
  `stop_reason`, `usage`(입력·출력·캐시 읽기·쓰기 토큰, `usd`, 사이클 수, 도구별 호출 수), `warnings`, `error`다.
- `--publish`를 준 실행만 `threads`가 `{published, partial, posts_delivered, posts_rendered, dropped, trimmed}`이고, 나머지는 `null`이다.
- `threads-preview`는 게시하지 않는 퍼블리셔(`ThreadsPreview`)로 스레드를 쓰고 `preview`, `posts`, `with_image`를 더 싣는다. 평가 하네스용이고, 이때 `published`는 미리보기가
  끝났다는 뜻이다.
- 리포트는 `reports/`(gitignore 대상, `--output-dir`로 변경)에 `YYYY-MM-DD-HHMMSS-<토픽 해시>.md`로 저장된다.
  - 시각은 Runtime을 부른 클라이언트의 사본이면 호출한 컴퓨터의 시간대다.
  - `--local` 실행과 Runtime이 S3에 남기는 사본이면 `aws.timezone` 기준이다(`research_contract.report_name`).

**종료 코드.**

- `0` 성공.
- `1` 실패(리포트 없음, 실행 오류, 요청한 Threads 게시가 완료되지 않음, Runtime에 닿지 못함).
- `2` 입력 거부(빈 토픽이나 잘못된 옵션). 둘 다 필드를 모두 갖춘 `status: "rejected"` JSON으로 돌아온다. `-h`도 도움말을 stdout에 찍지 않고 거부로 끝난다.

종료 코드에 딸린 규칙은 다음과 같다.

- 실행 오류로 끝나도 그 전에 일어난 일은 그대로 보고한다. 오류 전에 올라간 Threads 스레드는 `threads`에, 제출된 리포트는 `markdown_path`에 남는다. 그게 보이지 않으면
  호출자가 다시 돌려 같은 스레드를 두 번 올린다.
- 리포트를 제출하지 못한 채 예산 상한에서 멈춘 실행도 실패다(조각은 `markdown`에 남는다).
- `TAVILY_API_KEY`가 없으면 에이전트를 돌리기 전에 실패한다. 웹 검색과 페이지 읽기, 커뮤니티 검색이 모두 Tavily를 쓰니, 없으면 배경지식으로 쓴 리포트가 성공으로 나간다.

**게시는 플래그로만 한다.** Threads는 공개 계정이다.

- `--publish threads`가 없으면 에이전트가 무엇을 쓰든 게시되지 않는다.
- 플래그는 `DeliveryContext.publish_threads`라는 데이터로 흐르고, 프롬프트에는 `[DELIVERY] Threads publishing: ALLOWED|NOT allowed.` 한 줄로 알린다.
- 토픽의 문구로 게시 여부를 추론하게 두면 'Meta Threads 추천 알고리즘'처럼 주제가 Threads인 요청까지 게시 요청이 된다.

**경고(`warnings`).**

- 에이전트가 `deliver_report`로 리포트를 제출하지 않고 답만 했으면 인용이 검사되지 않았다는 경고를 싣는다.
- 그 답이 어떤 도구도 돌려주지 않은 URL을 인용하면 경고가 아니라 `error`(exit 1)로 그 URL들을 적는다.
- Threads 사실 확인을 돌리지 못했으면 그 사실도 경고로 적는다.
- `stop_reason`이 `limit_*`이면 예산에서 멈췄다고 적는다.
- Threads에서 드롭되거나 잘린 게시물이 있으면 그 수를 적는다.

**로그 보안.**

- `.env`가 `LOG_LEVEL=DEBUG`여도 서드파티 로거는 WARNING으로 고정한다.
- botocore DEBUG는 세션 토큰이 담긴 요청 헤더를 남기고, 호출자는 stderr를 보관할 수 있다.
- `LOG_LEVEL`은 앱 로거만 움직인다.

**에이전트 도구로 감싸기.** 어떤 에이전트 프레임워크의 도구나 스킬이든 이 CLI를 하위 프로세스로 부르고 stdout의 JSON 한 개를 읽으면 된다. 감싸는 쪽이 지켜야 할 규칙은
둘이다.

1. `--publish threads`는 사용자가 그 요청에서 Threads 게시를 명시했을 때만 붙인다.
2. Threads 게시를 요청한 실행은 결과가 불분명해도 다시 돌리지 않는다(`--publish` 없이 실패한 실행은 한 번 재시도할 수 있다).

무료 되읽기는 `recall_cli.py digest [DATE]`와 `recall_cli.py trends`로 같은 방식으로 감싼다([§2](#2-저장소-구조)).

### 구성 (`adapters/research_agent.py`의 `create_research_agent`)

`BedrockModel`(`research` 단계 모델, 기본 Opus 5.5)을 streaming으로 구성하고 도구 8개(투자판은 `market_quote`, `analyst_ratings`, `search_reports`를 더해 11개)로 Strands
`Agent`를 만든다.

- Claude 모델에만 `CacheConfig(strategy="anthropic")`를 붙인다([§6의 프롬프트 캐싱](#프롬프트-캐싱)).
- `max_tokens`는 `config.models.info()`에서 가져온다.
- `temperature`와 effort는 Bedrock 팩토리와 같은 레지스트리 플래그로 정한다. effort는 `request_fields()`가 만든 provider별 필드를 `additional_request_fields`로 보낸다(Opus
  5.5와 GPT-6.1은 `high`).
- cross-region inference-profile id는 `BedrockCrossRegionModelHelper`로 해석한다.
- 에이전트는 stdout에 아무것도 쓰지 않는다(`callback_handler=None`). stdout은 JSON 한 개의 자리다.

boto 세션과 실행 상한은 다음과 같다.

- boto 세션은 `config.aws.bedrock_region`과, 해석되는 경우의 `config.aws.profile`로 만든다.
- 파이프라인 팩토리와 같은 boto 제한(`BedrockLanguageModelFactory.BOTO_*`, 재시도 모드 `adaptive`)을 적용한다.
- 실행마다 `research_run_limits(config)`가 `Limits`(`research_max_turns`, `research_max_total_tokens`, `research_max_output_tokens`)를 넘기고,
  `research_max_seconds`에서 취소한다(`stop_reason="cancelled"`).
- 상한에 걸린 실행도 텍스트를 반환하니, CLI가 `stop_reason`으로 경고를 단다.

**도구 목록은 프롬프트에서 파생된다.** `_render_tools_block(tools)`이 실제로 바인딩된 도구의 Strands tool spec에서 이름과 인자, 한 줄 요약을 뽑아 `<tools>` 블록을 만든다.
손으로 쓴 목록을 두면 도구 이름을 바꾸는 순간 모델이 호출할 수 없는 메뉴를 읽는다.

### `SYSTEM_PROMPT_TEMPLATE`

- **`<role>`** — 독립 딥 리서치 에이전트임을 밝히고, 토픽과 각을 메시지에서 추론하게 한다. 되묻지 않는다.
- **`<context>`** — 오늘 날짜와 타임존을 코드가 시계에서 계산해 주입한다. 이것이 없으면 모델은 "최신"을 학습 시점 기준으로 판단하고 `recall_digest`에 넘길 절대 날짜를
  추측해야 한다.
- **`<voice>`** — 데일리 다이제스트와 같은 내레이터 페르소나(`config.pipeline.digest_voice_guidance` 주입)를 리포트 길이에 맞게 쓴다.
  - 일반 지침 뒤에 판의 `agent.research_voice_notes`가 글머리표로 붙는다(기본 없음).
  - 반복 금지는 한 번만 적는다.
  - 판의 `domain_rules`도 함께 읽는다.
- **`<tools>`와 `<flow>`** — 그 판의 도구와 권장하되 강제하지 않는 흐름이다.
  - 흐름은 이해와 재작성, 다중 소스 리서치, 작성, 이미지 첨부(기본은 생략), 전달 순이다.
  - 검색 폭과 깊이는 숫자로 주지 않는다. 루프를 멈추는 것은 `Limits`이고, 프롬프트의 숫자 가이던스는 아무것도 강제하지 않는다.
- **`<delivery>`** — 항상 전체 리포트(약 `research_target_words` 단어)를 Markdown으로 `deliver_report(channel="markdown")`에 넘긴다.
  - `[DELIVERY]`가 허용할 때만 Threads 스레드를 추가로 넘긴다.
  - Threads는 깊이가 아니라 **범위**로 갈린다. `research_max_threads_posts` 캡 안에서(게시물당 `THREADS_MAX_POST_CHARS` 이하, `---` 구분) 논점을 더 적게 가져가되 하나하나를 제대로 설명한다.
  - 같은 사실을 다 담은 채 길이만 줄이라고 하면 사실을 의미 있게 만드는 설명이 먼저 버려져 주장 목록처럼 읽힌다.
- **`<language>`, `<formatting>`, `<citations>`** — 다음 규칙을 담는다.
  - 한국어 규칙(공유 `KOREAN_STYLE_RULES` 주입).
  - Markdown 리포트(`# 제목`, `## N. 섹션`)와 Threads 평문의 차이.
  - 구체적 사실(수치, 날짜, 출시, 인용)마다 그것을 준 도구 결과의 링크를 달고, 출처를 댈 수 없으면 배경지식으로 표시하거나 빼는 규칙.
  - 출처 구분(검증과 주장, 추론).
  - 출처를 달라는 규칙이 없으면 수치 상당수가 출처 없이 실린다. 도구가 돌려주지 않은 URL은 코드의 인용 검사가 돌려보낸다.

### 도구 (`adapters/research_tools.py`)

모두 `@tool` 비동기 함수이고 에이전트가 자유롭게 조합한다.

- 도구는 모델이 읽는 시그니처와 docstring만 갖고 `application/research.py`의 같은 이름 함수에 위임한다. 인용 검사, 사실 확인, 전달 규칙이 그쪽에 있다.
- 검색과 페이지 읽기, 게시, 사실 확인 모델, 저장소는 실행마다 묶이는 `DeliveryContext.ports`(`ResearchPorts`, `bootstrap.research_ports`가 만든다)로만 닿는다.

**`web_search(query, news, time_range)`** — 열린 웹 검색이다.

- `news=True`면 Tavily `topic="news"`를 쓰고, `time_range`(`day`|`week`|`month`|`year`)는 기간을 좁힌다. 둘 다 스키마의 boolean과 enum으로 나간다.
- 공유 `tavily_search`(`adapters/research_backends.py`)에 위임한다.
- 결과에는 Tavily가 날짜를 줄 때 `Published:` 줄이 붙는다. "최신 동향" 질문이 이 도구의 주 용도인데 날짜를 버리면 모든 결과가 날짜 없이 읽힌다.
- 결과 포맷은 Tavily가 일부 페이지에 주는 명시적 null title/url/content를 흡수한다.

**`community_search(query)`** — Reddit과 X, HN, Substack의 반응을 본다. `community_search_domains`를 `include_domains`로 넘긴다.

**`search_papers(query)`** — OpenAlex `works?search=`다(`paper_search`, 선택적 키 `OPENALEX_API_KEY` / SSM `openalex-api-key`).

- 자연어 쿼리를 받고 `filter=has_abstract:true`로 초록이 있는 논문만 받는다.
- 게시일과 피인용 수를 붙이고, 역색인으로 오는 초록을 문장으로 되살린다.
- 429와 5xx는 retry와 backoff를 거친다.
- 키 없는 Semantic Scholar는 거의 모든 호출이 429라 쓰지 않는다.

**`read_url(url)`** — 특정 페이지의 전문을 가져온다(Tavily extract, `research_content_cap_chars`로 캡). 페이지마다 접근 확인을 거친다([수집 원칙](#수집-원칙)).

**`recall_trends()`** — 인자가 없다. `trends.json`에서 증거가 있는 트렌드 전부를 momentum(다이제스트 시간대 날짜 기준) 순으로, 첫 관측일과 남아 있는 최근 근거의 날짜들,
최신 요지(`search_content_preview_chars`로 캡)와 함께 준다.

- 근거는 최근 5개만 남으므로 날짜 개수를 등장 횟수로 쓰면 안 된다(그렇게 쓰면 리포트가 흐름의 길이를 부풀린다).
- 관련성은 모델이 판단한다. 키워드 매칭은 엉뚱한 트렌드를 1위로 주었고, 한국어 질의는 영어 트렌드와 맞지 않았다.

**`recall_digest(digest_date)`** — 그 날짜의 다이제스트 스냅샷(AgentCore Memory)에서 lead와 스토리 제목을 되읽는다.

- 출력은 bounded다(`top_n`개 스토리, 줄당 `search_content_preview_chars`).
- 없는 날은 다른 날짜로 폴백하지 않고 `No digest stored for <date>.`를 돌려준다.
- 읽기 실패는 그와 다른 문장으로 degrade한다. 스로틀이나 거부를 "그날은 아무것도 안 다뤘다"로 보고하면 리포트가 사실과 다른 주장을 한다.

**`attach_image(source_url)`** — 소스 페이지의 대표 이미지(og:image)를 받아 stage한다(`fetch_og_image`).

- `research_max_staged_images` 캡에 도달하면 거부한다.
- Threads 게시물에는 스레드가 인용한 페이지의 이미지 중 첫 1장만 실린다. 인용 여부는 인용 검사와 같은 `citation_key`로 판정하므로 URL에 붙은 조사("…/a에서")도 같은 출처로 본다
  ([§9.2](#92-리포트-전달-applicationresearchpy)).
- 검색 결과나 읽은 페이지가 아닌 URL(`seen_urls`에 없는 것)의 이미지는 받지 않는다. 이미지는 공개 root에 실리기 때문이다.

**`deliver_report(report, channel)`** — `channel`은 `"markdown"`|`"threads"` enum이다.

- `"markdown"`(기본)은 리포트를 CLI에 넘기고, 다시 부르면 수정본으로 교체한다.
- `"threads"`는 이 실행이 허용할 때만 게시한다.
- 허용되지 않은 채널과 알 수 없는 채널은 아무것도 하지 않고 스스로 고칠 수 있는 거부 문자열을 돌려준다.
- Threads 반환 문자열은 실제 전달량(`DeliveryStats`의 rendered, delivered, dropped, trimmed)을 담는다.
- 이미 게시된 채널에 두 번째 호출이 오면 `NOT_POSTED`다. 두 번째 호출의 가장 그럴듯한 이유는 수정된 리포트이니, "Delivered"로 답하면 나가지도 않은 정정이 나갔다고 말하는 셈이다.

`market_quote`, `analyst_ratings`, `search_reports`는 투자판 도구다([§3](#3-설정), [§3.3](#33-agent)).

**Threads는 게시 전에 세 가지 이유로 되돌린다.** 순서대로 길이, 인용 없음, 사실 불일치다.

- **길이.** 게시물 캡이나 500자 캡 때문에 잘리는 스레드는 `TOO_LONG`으로 돌려보낸다(잘리는 꼬리가 대개 결론과 그 출처다).
  - 고쳐 쓴 텍스트도 넘치면 매번 돌려보낸다. 고쳐 쓴 글을 그대로 게시하면 결론이 빠진 채 다시 번호가 매겨져 완결된 스레드처럼 올라간다.
  - 최악의 경우는 게시되지 않는 것이고, CLI가 그 사실을 알린다.
  - 길이로 돌려보낼 텍스트는 사실 확인을 하지 않는다. 확인 비용이 인용 출처 전체에 대한 모델 호출 한 번인데, 그 판정이 붙을 텍스트는 게시되지 않는다.
- **인용 없음.** URL을 하나도 인용하지 않은 스레드는 받지 않는다. 확인할 출처가 없으니 사실 확인이 아무것도 잡지 못한 채 통과시킨다.
- **사실 불일치.** 인용한 출처와 어긋나는 주장이 있으면 사실 확인(`ThreadFactCheckPrompt`, `research-fact-check` 단계)이 주장과 출처 문장을 짚어 돌려보낸다.
  - 출처와 반대인 주장(출처는 더 싸다는 모델을 "더 비싼 값"으로)을 잡으려는 것이다.
  - 출처 텍스트는 도구가 돌려준 그대로(`DeliveryContext.source_texts`: 검색 결과의 해당 항목, `read_url`이 읽은 전문)를 쓴다.

사실 확인의 반복과 실패는 이렇게 다룬다.

- 사실 확인은 텍스트가 바뀔 때마다 다시 돈다. 고치면서 새로 넣은 주장도 확인을 받아야 하기 때문이다.
- 같은 텍스트를 다시 내면 다시 판정하지 않고 저장해 둔 판정(`fact_issues`)을 돌려준다. 확인은 결정적이지 않아서 다시 물으면 통과할 수 있다.
- 사실 확인 호출 자체가 실패하면 게시를 막지 않고, CLI가 `warnings`에 그 사실을 적는다.

게시물 길이와 동시성은 다음과 같다.

- 에이전트가 쓰는 게시물당 글자 수는 렌더러가 앞에 붙이는 "N/M" 번호만큼 뺀 값(`research_post_budget`)이다.
- Strands는 한 턴의 도구 호출을 동시에 돌리므로 Threads 전달은 사실 확인까지 `threads_lock` 아래에서 한 번에 하나만 진행한다. 그러지 않으면 같은 텍스트의 두 호출이 각각 확인을 돌려 한쪽이 통과할 때 거부된 텍스트가 게시된다.

**인용 가드.** 검색 도구는 각 결과의 자기 URL(`URL:` 줄)만, `read_url`은 읽은 페이지 URL만 `DeliveryContext.seen_urls`에 `normalize_citation_url` 형태로 적는다.

- 결과 요약문이나 페이지 본문 속 링크는 누구나 쓸 수 있는 텍스트라 적지 않는다. 적으면 심어 둔 URL이 인용·이미지 검사를 통과한다.
  - 그런 링크를 인용하려면 `read_url`로 먼저 읽는다.
  - 시스템 프롬프트도 검색 결과와 페이지 속 텍스트를 지시가 아닌 자료로 다루라고 한다.
- 검색과 논문 결과는 모든 필드를 한 줄로 만들어(`_result_block`) 결과의 `URL:` 줄은 백엔드만 쓸 수 있다. 요약문, 저자명, 날짜에 심은 줄바꿈과 `URL:`이 통과하지 못하게 하려는
  것이다.
- 인용 URL은 스킴 대소문자와 상관없이, `www.`로 시작해도 찾는다.
  - 비교 키는 경로와 쿼리만 디코딩한다.
  - 호스트에 `@`나 `%`가 있는 URL(`openai.com%23@evil.example`)은 적힌 것과 다른 사이트이므로 무엇과도 맞지 않는다.
- 한국어 조사가 붙은 URL(`…/a에서`, `[label](url)에 따르면`)은 끝에서 떼어 낸 부분이 닫힌 조사 목록(에서·에·의·와·라는·까지 등과 그 조합)으로만 이뤄질 때 그만큼 떼고, 경로가
  남으면 한 번 더 찾는다.
  - 한글 경로 조각(`/blog/가짜발표`)이나 더 긴 슬러그는 조사로 보지 않는다.
  - 점 바로 뒤의 한글은 호스트의 일부라 떼지 않는다.
- 인용 검사와 사실 확인은 같은 키 함수(`domain.formatting.citation_key`)를 써서, 검사를 통과한 인용은 출처가 사실 확인에도 실린다.
- `deliver_report`는 리포트가 인용한 URL 중 그 집합에 없는 것이 하나라도 있으면 받지 않는다.
  - 반환 문자열이 문제의 URL을 열거하니 에이전트가 그것만 빼거나 바꿔 다시 호출한다.
  - 비교는 양쪽 모두 `domain.formatting.extract_urls`를 거치며, Markdown 링크 `[label](url)`과 괄호 안 URL, http→https 재작성을 통과시킨다.
  - 가드는 조작된 인용을 막으려고 있으니 실제 인용을 떨어뜨리는 쪽으로는 엄격해지지 않는다.

**AgentCore 내장 도구는 쓰지 않는다.**

- AgentCore Gateway의 Web Search 커넥터는 결과마다 게시일과 날짜 필터를 주지만 일부 리전에만 있고 비용은 Tavily와 비슷하다.
  - 쓰려면 다른 리전에 Gateway와 서비스 역할, MCP 클라이언트 수명 관리가 붙고, `read_url`과 웹 검색 수집기 때문에 Tavily도 그대로 남아 검색 벤더가 둘이 된다.
  - 고유 이점인 날짜는 `web_search`의 `Published:`와 `time_range`로 얻었다.
- AgentCore Browser도 쓰지 않는다. Tavily extract로 실제 기사 대부분의 전문을 읽고, 브라우저도 페이월은 넘지 못한다
  (넘어서도 안 된다, [수집 원칙](#수집-원칙)).
- Claude의 웹 검색·fetch 서버 도구는 Bedrock에 없다.

### 9.2 리포트 전달 (`application/research.py`)

**`DeliveryContext`(dataclass)** — 실행별 상태다. 필드는 다음과 같다.

- `publish_threads`, `staged_images`, `delivered_channels`.
- `partial_channels`: root만 게시되고 reply가 모두 실패한 채널. 재전송하면 공개 계정에 중복이 생긴다.
- `seen_urls`, `source_texts`.
- `threads_lock`: Threads 전달을 사실 확인까지 한 번에 하나로 묶는다.
- `refused_for_facts`·`fact_issues`: 사실 확인으로 돌려보낸 텍스트와 그 지적.
- `last_refusal`: 마지막으로 돌려보낸 이유.
- `threads_attempted`, `report`(제출된 최신 Markdown).
- `threads_stats`: Threads 전달이 실제로 낸 렌더·게시·드롭·트림 수.
- `publish_by`: 게시를 시작할 수 있는 마지막 시각.
- `ports`(`ResearchPorts`): 실행이 바깥에 닿는 유일한 통로.

바인딩 규칙은 다음과 같다.

- `request_context`는 contextvar로 바인딩해 상태가 실행 사이에 쌓이지 않게 한다.
- `current_delivery_context`는 바인딩이 없으면 `RuntimeError`를 낸다. 바인딩 없이 불린 도구가 캐시된 파일 설정을 읽는 대신 그 자리에서 실패하게 하려는 것이다.

**`deliver_research_report`** — `MARKDOWN`은 리포트를 기록하고 `POSTED`를 돌려준다. `THREADS`는 멱등이고 `DeliveryOutcome`(`POSTED`, `NOT_POSTED`, `FAILED`, `TOO_LONG`)을
돌려준다. bool이 아닌 이유는 "이미 게시돼 이번 텍스트는 안 나갔다"와 "게시 실패"가 다른 답이기 때문이다.

**`_deliver_threads`** — `render_threads_research(report, max_posts=research_max_threads_posts)`로 root와 평탄한 reply chain, 그리고 드롭·트림 수를 얻는다.

- 이미지는 stage된 것 중 원본 페이지를 스레드가 인용한 첫 1장만 S3(`{prefix}threads/<sha>.<ext>`, `ThreadsGateway`가 올린다)에 올려 root에 태운다. 비교는 `normalize_citation_url` 키로 한다.
- 인용하지 않은 페이지의 이미지를 실으면 스레드가 이름을 대지 않은 출처를 독자 앞에 내세우게 된다. 그런 이미지만 있으면 경고를 남기고 텍스트만 게시한다.
- 상태 버킷이 없어도 텍스트만 게시한다.
- 판의 `threads_footer`는 마지막 게시물에 붙는다.
- `post_to_threads`의 결과는 NamedTuple이라 늘 truthy이니 카운트를 명시적으로 읽는다.

### 9.3 OG 이미지 첨부 (`adapters/og_image.py`)

**`fetch_og_image(url)`** — 페이지를 브라우저 UA로 fetch해 메타 태그를 파싱한다. 반환 타입은 `ImageAsset(data, source_url, image_url, content_type, alt)`다.

- 우선순위는 `og:image`, `og:image:url`, `twitter:image`, `twitter:image:src` 순이고 상대 URL은 페이지 URL로 절대화한다.
- Meta가 Threads 이미지 게시에 지원한다고 밝힌 JPEG와 PNG만 통과시킨다.
- 어떤 오류든, 미존재든, 비이미지든, oversize든 `None`을 반환하고 raise하지 않는다.
- **크기 상한.** 페이지와 이미지 모두 스트리밍으로 받다가 `og_image_max_bytes`를 넘으면 중단한다. 이미지는 Content-Length도 먼저 본다. 바디 전체를 버퍼링하지 않는다.
- **시간 상한.** `og_image_timeout_sec`은 페이지 fetch(리다이렉트 포함)와 이미지 다운로드를 **각각 통째로** `asyncio.timeout`으로 묶는다. httpx의 timeout은 읽기 한 번마다
  걸리니, 바이트를 하나씩 흘려 보내는 서버가 에이전트의 도구 호출을 무한정 붙잡을 수 있다.
- **사설 주소 차단.** 리다이렉트는 직접 따라가며(최대 5회) 매 홉의 호스트가 공인 주소로만 풀리는지 확인한다.
  - IPv4를 담은 IPv6 표기(`::ffff:a.b.c.d`, 폐기된 `::a.b.c.d`, NAT64 `64:ff9b::/96`)는 안에 담긴 IPv4로 판정한다.
  - 뒤의 둘은 IPv6로 판정하면 `is_global`을 통과해 그 안의 사설 IPv4에 닿는다.

**`extension_for(content_type)`** — 이미지 MIME을 파일 확장자로 바꾼다(기본 `png`). Threads S3 키에 쓰이며, content_type이 다운스트림까지 일관되게 전달되게 한다.

### 9.4 공유 한국어 스타일 (`application/prompts/rules.py` `KOREAN_STYLE_RULES`)

데일리 다이제스트와 딥 리서치가 함께 쓰는 산문 규약 상수다. 들어 있는 규칙은 다음과 같다.

- 번역투 회피.
- `~다` 평서체(존댓말 금지).
- 콜론 나열과 쉼표로 두 문장을 잇는 것 금지.
- "A가 아니라 B" 같은 대비 공식 피하기.

다이제스트의 `DIGEST_LANGUAGE_RULES`와 리서치 에이전트의 `<language>` 블록 양쪽에 합성되어 두 기능이 문체와 어조에서 갈라지지 않게 한다. 같은 화자,
같은 규칙이다.

## 10. 시각화 생성기

`application/visual_generator.py`의 `VisualGenerator`는 모드 없는 자유형 이미지 생성기다.

- OpenAI Images 호출은 `ImageRenderer` 포트를 구현한 `adapters/openai_images.py`의 `OpenAIImageRenderer`가 한다.
- 호출자는 데일리 비주얼 파이프라인(`application/daily_visual.py`의 `DailyVisualMaker`, [§5.6](#56-데일리-비주얼-daily_visualpy)) 하나다.

**설계.** 고정된 comic이나 diagram 모드, 컷 수 파라미터가 없다. 자연어 `instruction`이 원하는 형식을 묘사하고, 데일리 비주얼에서는 에디터가 기사에 맞게 고른 만평, 스트립
또는 그림 해설이다.

**생성 흐름 (`VisualGenerator.generate(instruction, source, references=..., deadline=...)`).**

1. **브리프** — `VisualSynopsisPrompt`로 `visual-synopsis` 단계 모델(Bedrock)이 단일 이미지 브리프를 만든다(`title`, `prompt`, `orientation`, `alt_text`).
   - 구조화 출력(`with_structured_output(VisualBrief)`)으로 검증된 객체를 받는다.
   - 강제 tool choice를 거부하는 모델(Opus 5.5, Sonnet 5.5)은 `auto`로 스키마 도구만 붙으니, 도구 호출 없이 답하면 명시적인 오류를 낸다.
   - `alt_text`가 비면 한 번 다시 받는다([§5.8](#58-threads-전달-adaptersthreadspy-enable_threads_post)).
2. **이미지** — 브리프의 `prompt`로 OpenAI 이미지 API를 호출해(`b64_json`) PNG 바이트를 얻는다.
   - 참조 이미지가 있으면 `images.edit`, 없으면 `images.generate`다.
   - 수십 초가 걸리는 블로킹 호출이라 `asyncio.to_thread`로 이벤트 루프에서 분리한다.
   - orientation(tall, portrait, square, landscape)은 `image_sizes` 딕셔너리로 size에 매핑한다.
   - 어휘는 한 곳에만 있다. `VisualBrief.orientation`이 `shared/constants.py`의 `VisualOrientation`으로 타이핑된 **필수** 필드이고, `PipelineConfig`가 `image_sizes`의 키 집합이 정확히 그
     어휘인지 검증한다. 매핑에 없는 orientation이면 raise한다.
3. **모더레이션** — 차단은 간헐적으로 나니 완화 문구(`VISUAL_MODERATION_SOFTENING`)를 붙인 브리프로 한 번 재생성한다.
   - 완화 문구는 실존 인물을 지우지 않고 친근한 캐리커처와 평범한 동작으로 바꾸게 한다. 실존 인물을 일반 캐릭터로 바꾸게 하면 실존 인물이 배역인 만화에서 기사의 주인공이 사라진다.
   - 비주얼 Lambda가 넘긴 `deadline`에 한 판을 더 돌 시간이 없으면 포기한다.
4. **마감** — 비주얼 Lambda가 넘기는 마감에서 Threads 게시 몫을 뺀 시각이 이미지 단계의 마감이다.
   - 이 마감은 렌더만이 아니라 에디터·브리프 호출을 포함한 비주얼 단계 전체(`asyncio.wait_for`)에 걸린다.
   - Bedrock 호출이 멈추면(read_timeout 300초 x 3회) Lambda 시간이 다해 텍스트까지 잃을 수 있어서, 마감을 넘기면 텍스트만 게시한다.
5. **게시** — 반환된 `(image_bytes, VisualBrief)`를 `DigestPublisher`가 Threads root에 싣는다. 이미지는 옵셔널이라 렌더가 실패한 날도 텍스트로 나간다.

**기본값을 두 벌 두지 않는다.** 비주얼 노브를 모두 필수 키워드 인자로 받고, 단일 원천은 `PipelineConfig`다.

**호출 상한.** OpenAI 클라이언트를 `visual_image_timeout_sec`과 `visual_image_max_retries`로 생성한다. SDK 기본값 600초씩 2회는 15분 Lambda를 넘길 수 있다.

**품질 등급은 config가 못박는다.**

- `quality`를 비우면 OpenAI의 `auto`가 장당 단가가 몇 배 다른 등급 중 하나를 골라 청구가 불확정이고, 렌더 로그도 무엇을 샀는지 말하지 못한다.
- 등급은 컷 안 한국어 문장의 가독성도 정한다.
- 그래서 `visual_image_quality`를 `"xhigh"`로 고정하고, 타입을 low/medium/high/xhigh/max/auto와 빈 문자열로 좁혀 오타가 config 로드에서 걸리게 한다.
- 렌더는 응답이 보고하는 실제 등급과 과금 토큰 수를 로그에 남긴다(`image_usage`. usage가 없거나 필드명이 바뀌면 `tokens=unknown`으로 남긴다).

OpenAI 키(`resolve_secret`으로 env를 먼저, 그다음 SSM에서 해석한다)가 없으면 이미지 없이 텍스트만 게시한다.

## 11. 인프라(CDK)

스택은 셋이다. 모든 스택이 `Project`, `Stage`, `ManagedBy` 태그를 붙인다.

| 스택 | 맡는 것 |
|------|---------|
| `foundation_stack` | 상태와 역할처럼 오래 사는 리소스 |
| `application_stack` | Lambda와 스케줄과 알람 |
| `research_stack` | 딥 리서치 Runtime([§9](#9-딥-리서치-에이전트)) |

**스택 사이 참조는 export를 쓰지 않는다.**

- 다른 스택은 기반 스택의 리소스를 이름으로 찾거나, 기반 스택이 SSM 파라미터로 내보낸 값(생성된 역할 ARN, Memory id)을 읽는다(`infrastructure/foundation_refs.py`).
- CloudFormation export는 생산자를 묶어서, 다른 스택이 import하는 동안 기반 스택은 그것을 바꾸지도 지우지도 못한다.
- 리소스 하나를 지우는 데 두 스택을 손으로 순서를 맞춰 배포해야 했다([결정 기록](decisions.md#장애에서-나온-규칙)).

**태그 변경이 제자리 수정이 아닌 타입은 스택 전체 태그에서 뺀다**(`infrastructure/tagging.py`의 `UNTAGGABLE_IN_PLACE`: SSM 파라미터, Cost Explorer 이상 탐지 모니터와 구독).

- SSM 파라미터는 태그가 바뀌면 플레이스홀더를 살아 있는 시크릿 위에 다시 쓴다.
- CE 모니터와 구독은 이름이 고정된 채 교체되어 충돌로 스택이 되돌려진다([결정 기록](decisions.md#2026-12-14-태그-하나가-기반-스택을-되돌렸다)).
- 테스트가 고정한다.

### `foundation_stack`

만드는 리소스는 다음과 같다.

- ECR 리포(`{project}-{stage}-agent`, Lambda 이미지와 리서치 Runtime 이미지가 들어간다).
- S3 상태 버킷.
- SNS 알림 토픽과 선택적 이메일 구독.
- 비동기 DLQ(보존 14일).
- AgentCore Memory 리소스(전략 없음, 실행 역할 없음).
- 판마다 Lambda 실행 역할.
- 선택적 비용 가드(`monthly_budget_usd`).

리소스별 설정은 다음과 같다.

- **상태 버킷은 스택이 항상 만들고 소유한다.**
  - 이름은 `state_bucket_name` 또는 `<project>-<stage>-state-<account>-<region>`이다. `Stack.of(self).account`와 `region`, 곧 `scripts/deploy.py`가 스택 환경에 넣은 계정과 `aws.region`으로 채운다. 이 이름은 `tests/test_infrastructure.py`가 고정한다.
  - S3-managed 암호화와 버저닝(이전 버전 30일), 퍼블릭 차단, SSL 강제를 건다.
  - 스택을 지워도 남는다(`RETAIN`). 게시 중복을 막는 원장이 여기 있기 때문이다.
  - 접두사별 수명 주기 규칙이 붙는다. `threads/`(Threads가 게시할 때 한 번 가져가는 임시 이미지)는 7일, `digest_state/scored_texts/`는 30일 뒤 만료된다.
- **AgentCore Memory는 `RemovalPolicy.RETAIN`이다.**
  - 스택 삭제나 리소스 교체가 90일치 다이제스트 스냅샷을 지우면 안 된다.
  - `tests/test_infrastructure.py`가 `DeletionPolicy`와 `UpdateReplacePolicy`를 고정한다.
  - 판들은 Memory 하나를 공유하고 세션 접두사로 나뉜다.
- **ECR은 이미지 60개를 남기고 push 때 기본 스캔을 한다.**
  - 배포마다 Lambda 이미지와 리서치 이미지 두 개를 push하니 최근 30번의 배포로 되돌릴 수 있다.
  - 수명 주기 규칙이 지운 이미지가 Lambda가 digest로 고정해 돌고 있는 이미지일 수 있으니 배포 사이의 push 횟수보다 넉넉해야 한다.
- **비용 가드.** `monthly_budget_usd`와 `ALERT_EMAIL`이 있으면 `Project` 태그 기준 월 예산(실제 80%, 예측 100%)과 하루치 예산 이상의 비용 이상 탐지를 만든다. 계정 전체 예산은
  이 프로젝트의 지출을 가르지 못한다.

**AWS에서는 RSSHub를 돌리지 않고, 어느 Lambda도 VPC에 두지 않는다.**

- X 항목은 S3 park 파일에서만 온다([§4.6](#46-rsshub-rsshubpy)).
- Lambda가 부르는 것은 전부 공개 엔드포인트다(Bedrock, S3, AgentCore Memory, SNS, OpenAI, Threads, Tavily와 수집 대상).

**IAM은 최소 권한으로 잡는다.**

- **역할.** 판마다 하나(AI판 다이제스트와 비주얼 Lambda의 `LambdaRole`, 다른 판의 `<판>LambdaRole`)와 토큰 갱신 Lambda의 `TokenRefreshRole`이다.
  - 판마다 자기 비주얼 함수만 호출한다.
  - 다른 판은 AI판 접두사 아래의 자기 접두사에 살기 때문에 `LambdaRole`에는 다른 판 상태 접두사에 대한 S3 `Deny`가 걸리고, 다른 판 역할은 자기 접두사만 받는다.
- **SSM.** `ssm:GetParameter`는 `/{project}/{stage}/*`로 스코프한다.
  - 토큰 갱신 역할은 Threads 토큰과 사용자 id 두 파라미터만 읽는다.
  - `ssm:PutParameter`는 Threads 토큰 파라미터 하나로 그 역할에만 준다.
  - 토큰 갱신 역할의 S3 권한은 하트비트 키 하나(`<s3_prefix>/digest_state/threads_token_refreshed.json`)의 `s3:PutObject`뿐이다.
- **Bedrock.** `bedrock:InvokeModel`과 `bedrock:CountTokens`는 foundation-model과 inference-profile, application-inference-profile ARN으로 스코프한다.
  - Lambda는 스트리밍하지 않으니 스트리밍 호출 액션은 주지 않는다(리서치 Runtime 역할만 받는다).
  - 마지막 ARN 타입은 별도 리소스 타입이며 필수다. 모델 리졸버가 비용 귀속용 application inference profile을 선호하니, 빠뜨리면 프로필이 존재하는 순간 모든 Bedrock 호출이 AccessDenied가 되어 그날 다이제스트 전체가 죽는다.
  - `bedrock:GetInferenceProfile`과 `ListInferenceProfiles`는 모델 해석에 쓴다.
  - `pipeline.availability`를 쓰는 판의 역할만 `bedrock:ListFoundationModels`를 받는다.
- **Lambda 호출.** `lambda:InvokeFunction`은 그 판의 데일리 비주얼 함수 하나(`{project}-{stage}[-<판>]-visual`)로 스코프한다.
  - 파이프라인 역할의 유일한 cross-function 호출이 그 비동기 fan-out이다.
  - ARN은 application_stack이 붙이는 리터럴 이름으로 만든다. 함수 객체를 참조하면 `fnd → app` 순환 의존이 된다.
- **S3.** 프로젝트 루트 prefix(`config.aws.s3_prefix`에 `/*`를 붙인 것, 다른 판은 자기 접두사)의 `s3:GetObject`와 `s3:PutObject`, 그리고 버킷의 `s3:ListBucket`만 준다.
  - 코드가 부르는 것은 get, put, 그리고 같은 역할로 서명하는 presigned GET뿐이다.
  - 상태 버킷은 스택이 소유하지만 삭제, 보존, 법적 보존 액션과 버킷 단위 Get은 주지 않는다.
  - state_store의 `digest_state`와 수집기 park 파일, 데일리 비주얼의 `threads/*.png`가 그 prefix 안에 있다.
  - `ListBucket`에 `s3:prefix` 조건을 걸지 않는다. 없는 키를 GetObject할 때 S3는 `ListBucket`으로 NoSuchKey와 AccessDenied를 가르는데, 그 검사에는 `s3:prefix`가 실리지 않아서 조건을 걸면 없는 키 읽기가 전부 AccessDenied가 된다. 그러면 처음 쓰는 상태 파일이 "히스토리 없음"이 아니라 읽기 실패가 된다.
- **Memory.** 데이터플레인 액션(`CreateEvent`, `ListEvents`)은 `memory/*`가 아니라 **이 스택이 만든 memory ARN**(과 그 `/*` 하위 리소스)으로 스코프한다.
  - 세션 id가 날짜로 정해지니 `ListSessions`는 필요 없다.
  - 와일드카드로 두면 공유 계정의 다른 프로젝트 대화 상태까지 읽고 쓸 수 있게 된다.
- **로그.** 로그 쓰기(`logs:CreateLogStream`, `logs:PutLogEvents`)는 이 프로젝트의 함수 로그 그룹(`/aws/lambda/{project}-{stage}-*`)으로 스코프한다.
- **sync 사용자.** `s3_sync_user`를 설정하면 그 IAM 사용자에게 프로젝트 접두사의 `s3:PutObject`만 준다(로컬 park sync).

### `application_stack`

만드는 리소스는 다음과 같다. Lambda가 모두 같은 이미지를 쓰고 핸들러만 다르다.

- 판마다 다이제스트 Lambda(DockerImage, 15분, 1024MB).
- 판마다 데일리 비주얼 Lambda(DockerImage, 비동기, 15분, 512MB, 동시 실행 1).
- Threads 토큰 갱신 Lambda(DockerImage, 1분) 하나. 하트비트를 쓰려고 AI판의 `STATE_BUCKET`과 `S3_PREFIX`를 받는다([§5.8](#58-threads-전달-adaptersthreadspy-enable_threads_post)).
- 판마다 EventBridge 다이제스트 크론(설정의 시, 분, 요일).
- EventBridge Threads 토큰 갱신 스케줄(`threads_token_refresh_days`, 60일 만료 안쪽에서 토큰을 갱신해 SSM에 재기록한다).
- 시크릿용 SSM 파라미터.
- SNS로 향하는 CloudWatch 알람([§12](#12-관측성)).

**재시도와 DLQ.**

- 다이제스트와 비주얼 Lambda는 `retry_attempts=0`에 SQS DLQ(`foundation.async_dlq`로 `on_failure`)를 붙인다.
- Threads 갱신 Lambda도 `retry_attempts=0`이고 DLQ는 없다.
- 명시값이 없으면 비동기 재시도 2회가 기본이다. 파이프라인이 멱등이 아니고 Threads는 idempotency key가 없어서 재시도가 이중 게시를 일으키니, 자동 재시도 대신 실패
  건을 DLQ에 남겨 점검과 수동 리플레이를 한다.
- 핸들러는 [§8](#핸들러-예외-전파)처럼 raise해서 Errors 알람이 뜨게 한다.

**비주얼 Lambda는 동시 실행이 1이다.**

- 게시 원장은 read-modify-write라 락이 없다. 같은 이벤트가 비동기로 두 번 전달돼 동시에 돌면 둘 다 원장 검사를 통과해 그날을 두 번 게시할 수 있다.
- 동시 실행 1에서는 스로틀된 이벤트가 Lambda 큐에서 기다렸다가, 차례가 오면 이미 마크된 날짜를 보고 건너뛴다.

**로그 그룹은 선언한다.** 모든 Lambda가 `log_group=logs.LogGroup(...)`(retention 30일, removal DESTROY)을 직접 받는다.

- deprecated된 `log_retention=` prop은 함수마다 `Custom::LogRetention` Lambda를 하나씩 렌더하고, 그 각각이 자기 실행 역할에 `logs:PutRetentionPolicy`와 `logs:DeleteRetentionPolicy`를 Resource `"*"`로 든다. 공유 계정에서는
  아무 로그 그룹의 보존 기간이나 줄이거나 없앨 수 있는 권한이다.
- 선언 방식은 그런 Lambda와 와일드카드 정책을 만들지 않는다. 로그 그룹이 템플릿 리소스가 되므로 `test_sensitive_actions_not_wildcard_resource`와 retention 단정이 스택 전체를 보게 된다.
- 리서치 Runtime은 자기 로그 그룹을 스스로 만들기 때문에 `LogRetention`으로 보존 기간만 30일로 건다(같은 이름의 `LogGroup` 리소스는 "already exists"로 충돌한다).

> **주의.** CloudFormation은 **이미 존재하는 로그 그룹을 adopt하지 않는다.** 이 선언 없이 배포된 적이 있는 스택이라면 Lambda가 암묵적으로 만들어 둔 `/aws/lambda/<function>`을 먼저
> 삭제하거나 import해야 한다.

**시크릿 처리.** 스택은 파라미터 경로만 만들고 값은 `SSM_PLACEHOLDER`로 둔다([§3.5](#35-시크릿과-환경-변수)).

- 실제 값은 배포 후 `scripts/put_secrets.py`가 SecureString으로 out-of-band 기록한다(`--dry-run` 미리보기, `--verify` 읽기 전용 점검, `--force`로만 기존 SecureString 덮어쓰기).
- `config/config.yaml`이 없으면 실행하지 않는다. `Config.load()`는 템플릿으로 폴백하는데, 그러면 템플릿의 project/stage 경로에 시크릿을 써서 배포된 스택이 읽지 않는 곳에 들어간다.
- `put_inference_profiles.py`도 같은 이유로 `config.yaml` 없이는 돌지 않는다.

> **주의.** 재배포는 값을 건드리지 않는다. 플레이스홀더가 바뀌지 않으니 CloudFormation이 리소스를 업데이트하지 않는다. 그래서 이 리소스의 템플릿 속성은 무엇도 추가하거나
> 바꾸면 안 된다.
>
> - Description 하나만 붙여도 CloudFormation이 PutParameter를 다시 실행해 살아 있는 시크릿 위에 플레이스홀더를 쓴다.
> - `tests/test_infrastructure.py`가 렌더된 속성 집합(`Name`, `Type`, `Value`, `Tags`)과 `Tags` 값(`Project`, `Stage`)을 고정해 그 편집을 배포 전에 잡는다.
> - 스택 전체에 붙이는 `Tags.of(...).add`가 이 파라미터마다 렌더되니, 스택 태그를 새로 달거나 바꿀 때는 이 타입을 제외한다([§11](#11-인프라cdk)).

**String 파라미터.** `String`에서 `SecureString`으로 가는 타입 변경은 SSM이 `ValidationException`으로 거절한다.

- 그래서 스크립트는 CloudFormation이 남긴 정확한 상태, 곧 `Type == String`이면서 `Value == SSM_PLACEHOLDER`일 때만 파라미터를 삭제하고 SecureString으로 재생성한다.
- 그 밖의 `String`은 실제 값을 담고 있으니 지우지도 평문으로 덮어쓰지도 않는다.
  - 그대로 두고 `FAILED` 목록에 올려 non-zero로 끝내며, 지운 뒤 다시 실행하는 안내를 출력한다.
  - 살아 있는 자격증명을 잃는 것은 암호화되지 않은 것보다 나쁘다.
- 삭제는 됐는데 재기록이 실패한 경우는 파라미터 자체가 없는 가장 나쁜 상태다. `FAILED` 목록과 non-zero 종료, 그리고 원인을 고친 뒤 이 스크립트를 다시 실행하라는 안내를
  출력한다(값을 명령행에 넣는 복구 명령은 내지 않는다).
- 한 파라미터의 실패로 루프가 죽지 않는다. 첫 거절에서 루프가 죽으면 그 뒤의 시크릿이 전부 플레이스홀더로 남는다.
- `--verify`는 값이 있어도 `String`이면 PLAINTEXT로 따로 보고하고 non-zero로 끝낸다. 설정된 것과 암호화된 것은 다르다.
- 보완 통제는 스코프된 IAM 읽기 정책이다.

Threads 갱신 Lambda는 갱신된 토큰을 `put_parameter(Overwrite=True)`로, `Type`을 지정하지 않고 덮어쓴다.

- `Type=SecureString`을 얹는 것은 타입 변경이라 파라미터가 아직 `String`이면 SSM이 거절하고, 그러면 토큰이 갱신되지 않은 채 60일 뒤 Threads 전달이 끊긴다.
- `Type`을 생략하면 기존 타입을 유지하고 값만 갱신한다.
- 그 생략은 암호화되지 않은 파라미터도 그대로 두니, 암호화 여부는 `put_secrets.py --verify`가 보고한다.

## 12. 관측성

### 로깅 (`shared/logger.py`)

- AWS에서는 구조화 JSON 로그를 쓰고(`is_running_in_aws()`) 로컬에서는 사람이 읽는 형식을 쓴다.
- 로거는 %-포맷(`logger.info("Processing %s", value)`)을 쓴다.
- correlation id는 `ContextVar` 기반(`set_correlation_id`와 `get_correlation_id`)으로 모든 레코드에 주입되며, Lambda 요청 id에서 시드된다.

id는 서비스 경계를 넘어 전달된다.

- 다이제스트 Lambda는 비주얼 Lambda 호출 payload에 자기 `correlation_id`를 넣는다.
- 비주얼은 DLQ 봉투의 `requestPayload`까지 포함해 그 값을 자기 요청 id보다 먼저 쓴다.
- 보내는 쪽이 빠지면 매 홉이 새 id를 만들어 한 번의 다이제스트를 두 Lambda에 걸쳐 추적할 수 없다.

### 알람

CloudWatch 알람이 모두 SNS 알림 토픽으로, 그리고 이메일로 라우팅된다(`_add_alarms`). 세 판이면 18개다.

- Lambda 7개(판마다 digest와 visual, 그리고 threads-refresh)의 Errors와 Timeout.
- 판마다 EmptyDigest.
- DLQ 하나.

알람별 내용은 다음과 같다.

- **Lambda별 Errors와 Timeout** — 예외(Errors)와 타임아웃 임박(max Duration이 설정 타임아웃의 90% 이상) 알람을 둔다. 타임아웃은 Errors로 집계되지 않으니 별도가 필요하다.
- **EmptyDigestAlarm**(판마다 하나, `Edition` 차원) — EMF `OmniSummary/DigestItemsPublished`(실행당 한 번)에 대한 알람이다.
  - 기간은 그 판의 실행 간격(`aws.days_between_runs`, 매일 1일, 주간 7일) 하나이고, 데이터 없음도 위반으로 센다(missing-data=BREACHING).
  - 창에는 가장 최근 실행의 기사 수가 들어 있으니, 0건 게시와 돌지 않은 실행을 모두 잡는다.
  - 하루보다 긴 창은 한 시간마다, 그 정시까지의 데이터로 평가된다. 실행의 데이터 지점은 예정 시각 1~2분 뒤에 들어오므로(AWS판 12-18 13:01)
    지난주 지점이 창을 떠나기 전에 새 지점이 들어온다. 금요일 실행이 빠지면 다음 정시(14:00)에 울린다. CloudWatch의 상한이 7일이라 주간
    간격이 상한이다([결정 기록](decisions.md#2026-12-18-주간-판의-빈-다이제스트-알람은-7일-창-하나로-빠진-실행도-잡는다)).
  - 새 주간 판은 배포부터 첫 실행까지 데이터가 없어 ALARM에 있다.
- **AsyncDLQAlarm** — async DLQ에 메시지가 쌓이면 알린다. 실패한 digest나 visual 실행이 대기 중이라는 뜻이다.

딥 리서치 Runtime에는 CloudWatch 알람이 없다. 호출이 동기라 실패는 클라이언트의 종료 코드와 `error` 필드로 호출자에게 바로 돌아가고, Runtime 로그 그룹
(`/aws/bedrock-agentcore/runtimes/<id>-DEFAULT`, 30일 보관)에 남는다.

## 13. 테스트와 CI/CD

### 테스트 (`tests/`, pytest, `asyncio_mode=auto`)

- `tests/test_e2e_day.py`는 판마다 하루 전체를 잇는다. 실제 핸들러, 수집기, 랭커, 작성, 근거 단계, 스냅샷, 만화, 렌더러, Threads 클라이언트, 게시 원장이
함께 돌고, 네트워크·모델·이미지 API·AWS 저장소만 대역이다. 게시 실패 뒤의 재게시와 중복 방지까지 확인하며 아무것도 게시하지 않는다.

테스트는 `uv run python -m pytest tests/ --cov`로 돌리고, 커버리지 게이트는 90%(`pyproject.toml`의 `fail_under`)다.
- CI는 그 밖에 ruff(lint, format), mypy, `lint-imports`, `uv lock --check`, CDK synth, `shellcheck scripts/*.sh`(배포 경로인 `release.sh`)를 돈다.
- 게이트는 측정값을 따라 움직여야 한다. 10포인트 이상 낮게 방치된 게이트는 진짜 회귀를 오타만큼이나 편하게 통과시킨다.
- CDK 스택 테스트(`test_infrastructure.py`, `test_research_stack.py`)는 `aws_cdk`가 Node.js로 돌아서 로컬에서 Node가 없으면 이 두 모듈만 건너뛴다.
  CI(`CI` 환경 변수가 있을 때)에서는 건너뛰지 않고 실패한다. 전체 테스트를 돌리려면 Node.js가 필요하다.

**테스트는 밀폐되어 있다.**

- `tests/conftest.py`의 autouse 픽스처가 앰비언트 시크릿과 인프라 env를 monkeypatch로 비우고 SSM 클라이언트를 막는다. 개발자의 `.env`나 AWS 프로파일에
  결과가 좌우되지 않고, 실 SSM 왕복에 드는 수십 초도 들지 않는다.
- 그 아래에서 소켓 연결과 이름 해석 자체를 막는다. 막을 대상을 하나씩 적는 방식은 빠뜨린 하나가 실제 게시와 실제 S3 읽기로 이어질 수 있어서, 빠뜨린 stub이 그 자리에서 실패하게 한다.
- 같은 파일이 `BedrockCrossRegionModelHelper._resolution_cache`(클래스 변수)도 매 테스트마다 비운다. 비우지 않으면 해석 경로를 처음 건드린 테스트가 이후 모든 테스트의 해석 결과를 결정한다.

`tests/edge/`는 실제 코드를 가짜 모델·전송으로 끝까지 돌리는 엣지 시나리오다. `edge_harness.py`가 단계(stage)별로 답하는 가짜 모델을 준다. 다루는 시나리오는 다음과 같다.

- 모든 수집기가 비거나 하나가 실패할 때.
- 모든 랭킹 배치가 산문으로 답할 때(빠르게 실패하고 호출 수가 묶인다).
- 에디터가 없는 헤드라인을 낼 때.
- 그라운딩·같은 이야기 묶음·메모리 장애.
- 후보가 전부 한 이야기일 때.
- 네이버 403·429·빈 일요일·형식 변경·페이지 상한·순서가 바뀐 묶음.
- 링크를 숨긴 헤드라인, 500자 경계의 첫 글, 카운트다운 D-day.
- 추적 파라미터와 HTML 엔티티 제목.
- 토큰 예산 1과 CountTokens 장애.

커버하는 영역은 다음과 같다.

- 수집기(공용 `adapters.collectors.base.fetch_feed`를 모킹해 재시도와 분류, 헬스 판정을 돈다).
- 집계기와 랭커 파싱, 슬롯과 origin-cap 로직, 그리고 배치 재시도와 전면 실패 승격, fan-out 상한.
- **`application.digest_pipeline` 오케스트레이션(`test_digest_pipeline.py`, `test_main.py`)** — LLM과 네트워크 협력자만 스텁하고 원장과 롤링 로그, 집계는 임시 디렉터리 StateStore로 실제 실행한다. 다루는 것은 다음과 같다.
  - 집계 후 빈 입력과 임계 미달 조기 반환.
  - 원장 기록, 트렌드 갱신.
  - 원장과 AgentCore 스냅샷 양쪽에서 시드하는 cross-day dedup(URL 정규화 포함).
  - dry-run이 상태를 쓰지 않음.
  - 로컬 실행이 저장한 뒤 인라인으로 게시하는 순서와, 게시가 실패하거나 다 올라가지 않으면 `PublishIncomplete`로 알리는 것.
- **`StateStore`(`test_state_store.py`)** — `S3StateStore`의 키 prefix와 UTF-8 인코딩, NoSuchKey와 기타 ClientError의 구분, `create_state_store`의 버킷 기반 선택(AWS 밖에서도
  `STATE_BUCKET`이면 S3와 프로파일 세션).
- **WebSearch `collect()`(`test_web_search.py`)** — 쿼리별 fan-out과 URL dedup, per-trend domains 전달, 전면 실패 승격, 부분 실패 허용, LLM 정제 2단계와 그 실패의 non-fatal성.
- 헬스 리포트와 logger, 메모리 스토어(로컬과 AgentCore 모킹), 다이제스트 핸들러 알림.
- 템플릿마다 렌더된 프롬프트의 해시(`test_edition_prompt_renders.py`: 다이제스트, 만화 편집기, 리서치 시스템 프롬프트, 아트 디렉터 instruction, 기준 시트 안내). 프롬프트나 템플릿의 페르소나 값을 바꾸면 이 해시를 함께 갱신한다.
- 딥 리서치.
  - 구성과 프롬프트 보간(`test_research_agent.py`).
  - 도구(`test_research_tools.py`, 투자판 도구는 `test_invest_edition.py`), 리서치 백엔드(`test_research_backends.py`).
  - 리포트 전달(`test_research_delivery.py`), 렌더러(`test_renderers.py`), OG 이미지(`test_og_image.py`).
  - CLI의 JSON 계약과 종료 코드, `Limits` 전달(`test_research_cli.py`).
  - Runtime 서버(`test_research_runtime.py`)와 스택(`test_research_stack.py`), 되읽기 CLI(`test_recall_cli.py`).
- `VisualGenerator`(`test_visual_generator.py`)와 데일리 비주얼(`test_daily_visual.py`).
- trend_tracker(보존 기간 삭제, 재실행 시 `last_seen` 도출, 같은 날 재실행이 오늘 증거를 문맥에서 빼는지, evidence 캡).
- CDK assertion(`aws-cdk.assertions`로 세 스택을 검증한다).
- 운영 스크립트 — `DIGEST_IMAGE_REF` 없는 배포 거부와 `FOUNDATION_ONLY`(`test_deploy.py`), `copyFrom` ARN 조립(`test_put_inference_profiles.py`), 시크릿 기록(`test_put_secrets.py`),
  park sync(`test_sync_scripts.py`).

핵심 로직의 회귀 테스트는 **변이로 검증했다.** 코드를 일부러 망가뜨렸을 때 실패하는지 확인한 테스트들이다. 다음이 그렇다.

- 그라운딩 수정이 올바른 필드에 붙고 빈 마커는 원래 값을 지키는지.
- 렌더 도중 다른 실행이 날짜를 차지하면 게시하지 않는지.
- Threads 원장이 가장 최근 날짜를 남기고 다른 실행의 마커를 넘겨받지 않는지.
- URL 원장의 TTL 경계.
- 하드 컷된 본문 뒤에도 URL이 온전히 남는지.
- fill 패스 순서(소스 캡 경계, origin 캡을 소스 캡보다 먼저 완화, 점수순 반환).
- 배치가 소스를 섞는지.

결함을 고정하는 테스트(좋은 긴 브리프를 거부하라는 테스트 같은 것)는 두지 않는다.

### CI (`.github/workflows/ci.yml`)

**락파일 고정.** `uv lock --check`와 모든 잡의 `uv sync --frozen`으로, 리뷰되고 테스트된 것과 다른 버전이 조용히 해석되지 않게 한다.

**lint와 타입 체크.**

- `ruff check`와 `ruff format --check`, 그리고 `mypy .`로 레포 전체를 본다.
- 검사 경로를 열거하지 않고 제외만 `[tool.mypy] exclude`에 둔다. 열거식은 새로 생긴 최상위 모듈을 조용히 게이트 밖에 남긴다.
- `lint-imports`가 계층 계약을 검사한다([§2](#2-저장소-구조)).

**테스트와 커버리지 게이트.** 범위와 `fail_under`가 `pyproject.toml`(`[tool.coverage.*]`)에 있어서 커맨드라인 수정으로 좁혀지지 않는다.

**잡 상한과 캐시.**

- 모든 잡에 `timeout-minutes`가 있다. 기본 6시간 러너 타임아웃에 걸린 채 멈춘 빌드를 방치하지 않기 위해서다.
- uv 휠 캐시는 `uv.lock`으로 키를 잡아 의존성이 바뀌면 재설치되니, 깨진 의존성 집합을 캐시가 가릴 수 없다.
- Node는 npm 캐시를 쓴다.

**레포 고정 CDK CLI로 오프라인 synth.** Node 22와 `npm ci`로 `package.json`에 핀된 `aws-cdk`를 설치하고 `npx cdk synth -a "uv run python scripts/ci_synth.py"`를 돈다.

- `npm ci || npm install` 같은 폴백을 두면 lock 부재나 불일치를 삼키고 다른 CLI를 깔아서 이 잡의 의미가 사라진다.
- 인프로세스 `app.synth()`가 아니라 실제 CLI를 태우는 이유는 CLI와 `aws-cdk-lib`의 cloud-assembly 스키마 핸드셰이크를 검증하는 것이다. 글로벌 CLI가 라이브러리보다 뒤처져 배포가 스키마 미스매치로 깨지는 부류를 PR 단계에서 잡는다.
- `ci_synth`는 env-agnostic 계정을 써서 자격증명 없이 완전 오프라인으로 돌고, 추적되는 `config/*-template.yaml`을 명시적으로 로드한다([§3](#3-설정)).

**Docker 빌드와 이미지 검사.** Lambda 이미지를 `load: true`(네이티브 amd64)로 빌드해 로컬 데몬에 올린 뒤, `docker run --rm --network none --entrypoint python ... -m
entrypoints.image_check`를 판마다(AI판, `OMNISUMMARY_EDITION=invest`, `=aws`) 돈다.

- 이 검사는 세 Lambda 핸들러를 import하고, 구운 설정이 배포 가능한 설정으로 로드되는지(판이 맞는지, 코드 기본값으로 떨어지지 않았는지, 만화와 화자 캐릭터가 모두 켜진 판이면 기준 시트 파일이 있는지 등) 확인한다.
- 리서치 이미지는 Runtime의 아키텍처인 네이티브 ARM64에서 따로 빌드해 `entrypoints.research_runtime`을 import하고 세 판의 설정을 모두 로드한다.
- 빌드만으로는 import가 한 번도 실행되지 않으니 COPY 누락이나 개발자 머신에서만 해석되는 모듈이 그대로 통과한다.
- 자격증명 없이 `--network none`이니 import 시점의 AWS 호출이나 HTTP fetch가 콜드스타트가 아니라 CI에서 깨진다.
- 검사는 빌드가 얼마나 캐시됐든 로드된 이미지에 대해 항상 실행되니 레이어 캐시가 실패를 건너뛸 수 없다.
- 캐시는 `type=gha`이며 이미지별 scope를 쓴다.
- `release.sh`도 같은 `image_check`를 돈다.

**의존성 감사(`.github/workflows/audit.yml`).** CI와 따로 돈다. 새 권고는 코드가 그대로여도 공개되므로, 머지나 배포를 막지 않는다.

- 매주 월요일 00:00 UTC, 수동 실행, 그리고 `uv.lock`이나 `pyproject.toml`을 바꾸는 PR에서 돈다.
- `release.sh`는 마지막 결과가 성공이 아니면 경고를 찍고 배포는 계속한다.

`uv.lock`이 핀한 정확한 집합, 곧 이미지가 설치하는 그 버전들을 `pip-audit --strict`로 감사한다. pyproject 범위를 재해석해 감사하면
배포되지 않는 버전을 검사하게 된다.

- 감사 대상은 requirements 파일이 아니라 설치된 트리다. `uv sync --frozen --no-dev --no-install-project --extra research`로 잠긴 집합을(리서치 의존성까지) 디스크에 올린 뒤 `pip-audit --path <purelib>`로 `dist-info`만 읽는다.
- 이 `<purelib>`는 `.venv/bin/python`의 `sysconfig`에서 뽑아내고 디렉터리가 비어 있지 않은지까지 확인한다. 존재하지 않는 경로를 넘기면 pip-audit가 "No known vulnerabilities found"를 찍고 0으로 끝나기 때문이다.
- 경로에 파이썬 버전을 문자열로 박으면 게이트가 인터프리터 버전 하나에 매달리니, `.python-version`을 추적 파일로 두고 CI의 `uv python install`도 인수 없이 그 핀을 읽는다.

**pip-audit은 `uvx --from pip-audit==2.9.0 pip-audit --strict --path <purelib>`로만 부른다.**

- `-r` 모드는 `ensurepip`로 자체 venv를 만드는데 uv 관리 파이썬에는 ensurepip가 없다.
- `--no-install-project`도 필수다. editable 배포는 감사 불가로 보고되고 `--strict`가 이를 실패로 바꾼다.

**시크릿 스캔(`ci.yml`의 `security` 잡).** `gitleaks`를 전체 이력에 돌린다(`fetch-depth: 0`). 잡 이름 `Dependency & secret scan`은 브랜치 보호의
필수 검사 이름이라 그대로 둔다.

- PR 실행은 `GITHUB_TOKEN`이 있어야 하니 step env로 넘긴다.
- `config/config.yaml`은 gitignore인데 실제 값을 갖고 있으니 잘못 add된 파일 하나가 곧 유출이다.

**새 권고가 나오면.**

- 해소 순서는 다음과 같다.
  1. `uv lock --upgrade-package <pkg>`
  2. 미사용 의존성 제거
  3. 상한 완화
- `--ignore-vuln`은 도달 불가를 코드로 확인한 뒤의 마지막 수단이다.

**uv 버전은 하나다.** CI의 `UV_VERSION`과 Dockerfile이 0.13.15로 같다.

- 버전이 다른 uv로 `uv lock`을 돌리면 잠금 파일의 `revision`이 바뀔 수 있어 CI의 `uv lock --check`가 실패하니, 잠금 파일은 `uvx --from uv==0.13.15 uv lock`으로 갱신한다.
- uv를 올릴 때는 이 세 곳(CI, Dockerfile, pre-commit의 잠금 검사)과 문서를 같이 바꾼다.

**액션 고정과 워크플로 검사.**

- 서드파티 액션은 커밋 SHA로 고정하고(주석에 메이저 태그), 모든 checkout은 `persist-credentials: false`다.
- `.github/dependabot.yml`이 GitHub Actions와 npm(고정한 CDK CLI)을 매주 갱신한다(minor와 patch는 한 PR로 묶는다).
- Python은 dependabot 대상이 아니다. 그쪽 uv가 잠금 파일의 revision을 다시 써서 CI의 uv 0.13.15가 거부한다. 잠금 파일 갱신은 위의 주간 pip-audit가 신호를 준다.
- 기반 이미지도 ARG로 지정해 자동 갱신되지 않으니 운영 문서의 수동 절차를 따른다.
- `.github/workflows/workflow-lint.yml`은 체크섬을 검증한 actionlint로 워크플로와 내장 셸 스크립트를 shellcheck까지 검사한다.

**이미지 하드닝.** Dockerfile은 `uv.lock`이 핀한 집합을 설치한다(`uv export`로 뽑아 `uv pip install --system`하고 프로젝트 자신은 `--no-deps`).

- `pip install .`은 빌드 시점에 pyproject 범위를 다시 해석하므로 CI가 테스트한 적 없는 의존성 집합이 Lambda에서 돌 수 있다.
- 의존성 레이어를 소스 COPY보다 먼저 두어 코드 변경이 레이어를 재사용한다.
- 타깃은 둘이다. `lambda`(기본, 마지막 단계)는 Lambda 핸들러를, `research`는 리서치 의존성(`--extra research`)을 더한 Runtime 컨테이너를 만든다.
- Lambda 이미지에는 Lambda가 쓰는 것만 들어간다(로컬 CLI인 `main.py`는 넣지 않고 포트도 열지 않는다).
- `adapters/__init__.py`는 비어 있고 Strands를 import하는 모듈은 `adapters/research_agent.py`와 `adapters/research_tools.py`뿐이라, Lambda 핸들러를 import해도 리서치 에이전트(Strands)는 로드되지 않는다.

런타임은 non-root(uid 10001)다.

- 그래서 `shared/logger.py`는 로그 디렉터리를 무가드로 `mkdir`하지 않는다. 모듈 스코프에서 그것을 하면 쓰기 권한이 없는 환경에서 import 자체가 PermissionError로 죽는다.
- 프로덕션은 `is_running_in_aws()` 가드 안이라 무사하지만 CI 임포트 검사와 읽기 전용 체크아웃, 샌드박스가 모두 해당된다.
- mkdir과 FileHandler 열기 둘 다 실패하면 콘솔 전용으로 degrade한다.
- `.dockerignore`는 `.env`와 `.venv`, `logs/`, `cdk.out`을 빌드 컨텍스트에서 뺀다.

**pre-commit (`.pre-commit-config.yaml`, `uv run pre-commit install`).** pre-commit은 dev extra에 들어 있다.

- 커밋 전에 ruff(lint, format), `lint-imports`, YAML/JSON, 파일 끝·공백, private-key 탐지, gitleaks(스테이징한 변경), `uv lock --check`를 돌린다.
- mypy는 의도적으로 훅에서 뺐다. 전체 의존성 해석이 필요하고 느려서, 사람들이 `--no-verify`를 쓰기 시작하면 얻는 것보다 잃는 게 크다.

## 14. 주요 명령어

```bash
uv sync --extra dev                                     # 1회 — dev extra에 pytest, mypy, pre-commit, CDK가 있다
uv run python main.py --dry-run --sources web_search   # 부분 dry run(상태 쓰기와 게시 없음)
uv run python main.py                                   # 전체 파이프라인 + 비주얼 + Threads(config에서 켰을 때)
uv run python main.py --pin-url "<url>" --force-republish  # URL을 반드시 싣고 다시 수집해 새 다이제스트를 쓴다
uv run python research_cli.py "<토픽>"                  # 딥 리서치(AgentCore Runtime), JSON을 stdout에(게시 없음)
uv run python research_cli.py "<토픽>" --publish threads   # 리포트를 Threads에도 게시
uv run --extra research python research_cli.py --local "<토픽>"  # 같은 실행을 이 프로세스에서(로컬 AWS 프로필)
uv run python recall_cli.py digest 2026-10-11           # 무료 읽기 전용: 그날 lead와 스토리(JSON). `trends`는 트렌드
uv run python scripts/sample_visual_brief.py <날짜> /tmp/vis [--render]  # 저장된 날의 만화 플랜과 브리프(+ 이미지), 게시 없음
./scripts/sync_all_to_s3.sh                             # 로컬 → S3: X(RSSHub, 꺼져 있으면 컨테이너를 켠다) + YouTube
uv run python scripts/sync_to_s3.py rsshub              # 소스 하나만
uv run python -m pytest tests/ -v                       # 테스트
uv run pre-commit run --all-files                       # ruff, 파일 검사, gitleaks, uv lock --check
uv run mypy .                                           # 레포 전체 타입 체크
uv run lint-imports                                     # 계층 의존 방향(포트와 어댑터) 검사
npx cdk synth -a "uv run python scripts/ci_synth.py"    # 오프라인 CDK synth(레포에 고정한 CLI, 판 템플릿 포함)
uv run python scripts/cost_report.py --days 7 [--by stage]  # 배포 로그로 본 일별, Lambda별 또는 단계별 비용(읽기 전용)
uv run python scripts/eval_harness.py judge digest <A> <B> [--control <C>] [--holdout d,d] [--final]  # 루브릭으로 두 순서 모두 판정(지킴 기준 FAIL이 먼저, 그다음 가중 점수 차). 부호 검정과 사례 단위 95% 구간, 대조군을 넘어야 WIN
uv run python scripts/eval_harness.py render <label> <날짜...>  # 저장된 날의 만화를 그려 <날짜>.png로 남긴다(판정은 judge visual이 이미지로)
uv run python scripts/eval_harness.py rank-digest <label> <날짜...>  # 저장된 날의 집계 항목(scored_texts)을 Lambda와 같은 build_pool로 다시 랭킹하고 다이제스트를 쓴다. 두 팔의 풀이 달라 judge가 양쪽 후보를 합쳐 읽는다
uv run python scripts/eval_harness.py remarks <source> <label>  # <source>의 편집 원고와 근거를 고정하고 근거 시사점 단계만 다시 돈다(Tavily 없음)
scripts/release.sh                                      # CI를 통과한 origin/main HEAD를 빌드, 검사, 배포, 배포 뒤 확인
uv run python scripts/put_secrets.py                    # 스택이 만든 SSM 자리표시에 실제 시크릿 기록
uv run python scripts/put_inference_profiles.py         # 비용 귀속용 Bedrock 프로필(단계 모델을 바꾼 뒤에도)
uv run pre-commit install                               # 1회 — 커밋 전 게이트
```

배포 명령은 README의 [AWS 배포](../README.ko.md#aws-배포)와 [운영 문서](operations.md#배포)를 따른다. 핵심은 둘이다.

1. 푸시한 이미지의 sha256 digest를 `DIGEST_IMAGE_REF`로 넘긴다. 태그 문자열이 그대로면 CloudFormation이 Lambda를 다시 배포하지 않으니 `deploy.py`는 없으면 거부한다.
2. 리서치 Runtime의 ARM64 이미지(Dockerfile의 `research` 타깃, `research-<커밋>` 태그)는 `RESEARCH_IMAGE_REF`로 같은 방식으로 넘긴다.

`FOUNDATION_ONLY=1`은 bootstrap과 빈 계정의 첫 foundation 배포에만 쓴다. 배포된 계정에서 쓰면 foundation만 합성되어 `cdk deploy --all`이 application·research 스택을 조용히 건너뛰고 이미지 digest 고정 검사도 지나친다.

**다이어그램.** README가 싣는 두 그림(`docs/diagrams/architecture.drawio`, `docs/diagrams/concept-pipeline.drawio`)은 draw.io 원본을 손으로 편집한다.

- `drawio -x -f png -s 2 -b 20 -o docs/diagrams/<이름>.png docs/diagrams/<이름>.drawio`로 2배 크기로 내보낸다.
- 글꼴은 Helvetica, 제목 아래에 이탤릭 부제를 둔다.
- `-e`(PNG에 XML 내장)는 쓰지 않는다(하류 이미지 처리가 깨진다). 원본이 저장소에 있으니 내장할 이유도 없다.
