# 운영 가이드

이 저장소를 자기 AWS 계정에 배포한 운영자가 매일 확인할 것, 알림을 받았을 때 할 일, 문제가 생긴 날을 되살리는 방법을 모았다.
설계 이유는 [design.md](./design.md), 결정의 근거는 [decisions.md](./decisions.md), 설치와 첫 배포는 [README](../README.ko.md#aws-배포)를 본다.

## 시작하기 전에

아래 명령의 꺾쇠 자리는 자기 값으로 바꾼다. 셸에 그대로 붙여 넣으면 `<`가 리디렉션으로 읽힌다.

| 자리 | 값 |
|------|----|
| `<profile>` | `config/config.yaml`의 `aws.profile`(배포한 계정의 명명된 프로필) |
| `<region>` | `aws.region`(템플릿 기본값 `ap-northeast-2`) |
| `<project>-<stage>` | `aws.project_name`과 `aws.stage`(템플릿 기본값 `omnisummary-dev`) |
| `<edition>` | AI/ML판 밖의 판 이름(예: `invest`, `aws`) |
| `<account-id>` | 배포한 AWS 계정 id |
| `<상태 버킷>` | `aws.state_bucket_name`, 비어 있으면 `<project>-<stage>-state-<account-id>-<region>`(application 스택 출력 `StateBucket`) |

- `config/<edition>.yaml`이 있는 판마다 함수가 따로 생긴다.
- 셸이 모델 호출용이나 다른 계정의 `AWS_PROFILE`·`AWS_REGION`을 물려받을 수 있으니 AWS CLI에는 `--profile`과 `--region`을 항상 직접 적는다.
- zsh는 `P="--profile x --region y"`처럼 변수에 담은 옵션을 단어로 나누지 않으므로 옵션을 변수 하나에 묶지 않는다.

배포가 만드는 이름은 `shared/naming.py`와 CDK 스택이 함께 쓰는 규칙을 따른다.

| 리소스 | 이름 |
|--------|------|
| 스택 | `<project>-<stage>-foundation`, `<project>-<stage>-application`, `<project>-<stage>-research` |
| Lambda(AI/ML판) | `<project>-<stage>-digest`, `<project>-<stage>-visual` |
| Lambda(다른 판) | `<project>-<stage>-<edition>-digest`, `<project>-<stage>-<edition>-visual` |
| Lambda(토큰 갱신) | `<project>-<stage>-threads-refresh` |
| 로그 그룹 | `/aws/lambda/<함수 이름>`, 리서치 Runtime은 `/aws/bedrock-agentcore/runtimes/<runtime id>-DEFAULT` |
| 큐, 토픽, 이미지 저장소 | DLQ `<project>-<stage>-async-dlq`, SNS `<project>-<stage>-alerts`, ECR `<project>-<stage>-agent` |
| SSM | 비밀값 `/<project>/<stage>/<이름>`(예: `threads-access-token`), 스택 사이 값 `/<project>/<stage>/infra/…` |
| S3 키(상태) | `<s3_prefix>/digest_state/` |
| S3 키(X·YouTube 적재 파일) | `<s3_prefix>/rsshub_items.json`, `<s3_prefix>/youtube_items.json` |

- S3 키는 판마다 그 판 설정의 `aws.s3_prefix` 아래에 있다. `s3_prefix`가 비어 있으면 버킷 맨 위다.

알림은 `.env`의 `ALERT_EMAIL`로 간다. 첫 배포 뒤 SNS가 보내는 구독 확인 메일을 승인해야 알림이 도착한다.

## 하루의 흐름

- 시각은 템플릿 기본값이다.
- 실행 시각은 판마다 `aws.digest_cron_hour`, `aws.digest_cron_minute`, `aws.digest_cron_weekday`(모두 UTC)로 정한다.
- 날짜는 `aws.timezone`(기본 `Asia/Seoul`) 기준으로 센다.

| 시각(KST) | 일 | 어디서 |
|-----------|----|--------|
| 18:30 | X와 YouTube 자막을 모아 S3에 올린다 | 동기화를 돌리는 컴퓨터의 cron(`scripts/sync_all_to_s3.sh`) |
| 19:00 | AI/ML판: 수집, 랭킹, 다이제스트 작성, 스냅샷 저장 | `<project>-<stage>-digest` |
| 19:0x | 만화를 그리고 Threads에 첫 글과 기사 답글을 올린다 | `<project>-<stage>-visual`(digest가 비동기로 부른다) |
| 06:30 | 투자판의 X와 YouTube 자막 동기화 | cron(`OMNISUMMARY_EDITION=invest scripts/sync_all_to_s3.sh`) |
| 07:00 | 투자판: 수집부터 게시까지 | `<project>-<stage>-invest-digest`, `-invest-visual` |
| 금 13:00 | 주간 AWS AI/ML판: 지난 실행 뒤의 AWS What's New, 서울 리전·한국어 지원 확인, 글만 게시(최대 5건) | `<project>-<stage>-aws-digest`, `-aws-visual` |
| `aws.threads_token_refresh_days`(기본 7일)마다 | Threads 토큰을 갱신해 SSM에 쓴다 | `<project>-<stage>-threads-refresh` |

**로컬 동기화**

- cron 줄은 README의 [X와 YouTube의 로컬 동기화](../README.ko.md#x와-youtube의-로컬-동기화)에 있다.
- 동기화는 `.env`의 `S3_SYNC_ACCESS_KEY_ID`·`S3_SYNC_SECRET_ACCESS_KEY`가 있으면 그 키로, 없으면 `aws.profile`(비어 있으면 `AWS_PROFILE` 같은 환경의 자격 증명)로 S3에 쓴다.
- 버킷은 `aws.state_bucket_name`에 적힌 이름만 쓴다(비어 있으면 실패한다). 그래서 로컬 동기화를 쓰면 `aws.state_bucket_name`에 스택이 쓰는 상태 버킷 이름을 적는다.
- `S3_SYNC_*` 키를 쓴다면 `aws.s3_sync_user`에 적은 IAM 사용자와 그 액세스 키를 배포 전에 직접 만들어 둔다. 스택은 사용자를 만들지 않고 그 사용자에게 권한만 준다.
- RSSHub 주소는 `collectors.rsshub.base_url`이다. 응답이 없으면 스크립트가 `RSSHUB_CONTAINER`(기본 `rsshub`) 컨테이너를 띄운다.
- 아래 `localhost:1200` 예시는 기본 주소 기준이다.

**정상인 날의 확인**

- 정상인 날에는 알림이 오지 않는다. 확인하고 싶으면 그날 게시물을 읽거나 저장된 다이제스트를 읽는다.
- `recall_cli.py`는 리서치 Runtime을 거치므로 [딥 리서치 Runtime](#딥-리서치-runtime)의 `.env` 값이 필요하다. 없으면 `--local`로 로컬 프로필을 써서 읽는다.
- 로컬에서 `main.py`를 돌렸다면 종료 코드를 본다. 수집 0건, 다이제스트 없음, 게시 실패나 미완료면 1이다(로컬 실행은 알림을 보내지 않는다).

```bash
uv run python recall_cli.py digest              # 오늘 저장된 리드와 기사(JSON). 게시 여부는 Threads에서 본다
uv run python recall_cli.py digest 2026-10-28   # 특정 날짜
OMNISUMMARY_EDITION=invest uv run python recall_cli.py digest   # 다른 판(또는 --edition invest)
```

### 판의 게시를 켤 때

- 판마다 게시는 `config/<판>.yaml`의 `pipeline.enable_threads_post`로 켜고 끈다(템플릿은 모두 `false`). AI/ML판의 파일은 `config/config.yaml`이다.
- 설정은 이미지에 들어가므로 바꾼 뒤 다시 배포해야 반영된다.
- 새 판은 며칠 꺼 둔 채 저장된 다이제스트를 위 명령으로 읽어 본 뒤 켠다.

켠 뒤 확인한다.

1. 배포한 이미지가 켠 설정으로 빌드됐는지 본다. 배포한 체크아웃에서 `grep -n enable_threads_post config/<판>.yaml`(AI/ML판은 `config/config.yaml`)이 `true`여야 한다.
2. 다음 실행 뒤 그 판의 visual Lambda 로그에 게시 줄이 있는지 본다.
   - `Threads posting is disabled; nothing to publish for <날짜>`가 보이면 꺼진 설정이 배포된 것이다.
   - 아래 로그 그룹은 다른 판의 것이고, AI/ML판은 판 이름이 빠진 `/aws/lambda/<project>-<stage>-visual`이다.

```bash
aws logs filter-log-events --profile <profile> --region <region> --log-group-name /aws/lambda/<project>-<stage>-<edition>-visual \
  --filter-pattern '"Daily visual posted for <날짜>"' --query 'events[].message' --output text
```

3. Threads 앱에서 그날 첫 글(만화, 리드, 나머지 기사 제목, 판의 고지 문구)과 답글이 모두 올라왔는지 본다.

### 주간 AWS AI/ML판

- `config/aws.yaml`(`OMNISUMMARY_EDITION=aws`)은 지난 실행 뒤의 AWS What's New 공지를 `collectors.aws_whats_new.include_tags`의 태그로 걸러 읽는다.
- 태그 이름은 What's New 페이지가 쓰는 JSON(`https://aws.amazon.com/api/dirs/items/search`)에서 `tags[].id`의 `whats-new-v2#` 뒤 부분이다.
- 에디터가 쓰기 전에 후보마다 다음 사실을 붙이고(`pipeline.availability`), 에디터가 그 사실을 본문에 녹인다.
  - AWS Knowledge MCP 서버의 리전별 제공 현황
  - 서울 리전 Bedrock 모델 목록
  - 한국어 지원 문서 조각
- 한국어 지원은 기능이 텍스트·음성·문서를 다룰 때만 쓴다.

알림은 이렇게 온다.

- 조회가 실패하면 그 사실이 '이번 실행에서 읽지 못했다'로 적히고 Source Health 알림에 `availability` 소스가 `DEGRADED`로 온다. 전부 실패하면 발표문만으로 쓴다.
- 만화를 그리지 않으므로(`pipeline.enable_comic: false`) 글만 올라가도 TEXT-ONLY 알림이 오지 않는다.
- 빈 다이제스트 알람이 잡는 범위는 [CloudWatch 알람](#cloudwatch-알람) 표의 `AwsEmptyDigestAlarm` 행과 그 아래 설명을 본다.

### Threads 게시 원장이 깨졌을 때

- digest·visual 로그에 `Threads post ledger was not a JSON object; copied to …`가 보이면, 원장이 깨져 옮겨 두고 새로 시작한 것이다.
- 새 원장에는 그 뒤에 게시한 날만 있어서 옛 날짜를 다시 올리면 중복 게시가 된다.

복구는 실행 사이에 한다.

1. 옮겨 둔 파일(`<s3_prefix>/digest_state/threads_posted.corrupt.<epoch>.json`)을 받는다.
2. 읽을 수 있는 `"YYYY-MM-DD": "<run_id>"` 쌍을 지금 원장(`threads_posted.json`)에 합친다.
3. 합친 원장을 다시 올린다.

## 알림을 받았을 때

- 알림 메일 제목은 `[<project>/<stage>] <이벤트> — <상태>`이다.
- AI/ML판이 아닌 판은 스테이지 뒤에 판 이름이 붙는다(예: `[omnisummary/dev/invest] Threads Delivery — FAILED`).
- 본문 끝의 `Correlation id`로 그 실행의 로그를 찾는다. 이벤트마다 로그 그룹이 다르다.
  - Source Health, Ranking Health, Grounding: 그 판의 digest Lambda
  - Run Health: AI/ML판 digest Lambda
  - Threads Delivery: visual Lambda

```bash
aws logs filter-log-events --profile <profile> --region <region> --log-group-name /aws/lambda/<함수 이름> \
  --filter-pattern '"<correlation id>"' --query 'events[].message' --output text
```

### Source Health

메일은 상태가 바뀔 때와, 그 실패가 다음 날에도 이어질 때 한 번 더 온다(`domain/alerting.py`). 두 번째 메일은 저절로 풀리지 않는다는 뜻이니 조치한다.

- 메일이 오는 때:
  - 소스가 새로 나빠졌을 때
  - 나쁜 상태의 종류가 바뀌었을 때
  - `FAILED` 소스의 오류 내용이 바뀌었을 때
  - 회복했을 때
- 제목 괄호 안에 해당 소스 이름이 붙는다. 나쁜 소스가 하나도 남지 않았으면 상태가 `OK`다.
- 같은 실패가 이어지는 날은 로그에만 남는다. 7일에 한 번 `Source Health reminder` 메일이 이어지는 실패를 모아 `ALERT`로 보낸다.
- 근거는 [결정 기록](decisions.md#2026-12-13-알림은-상태가-바뀔-때만)에 있다.

마지막 상태는 판마다 상태 버킷의 `<s3_prefix>/digest_state/alert_state.json`에 있다.

- 지우면 다음 실행이 지금 나쁜 소스를 모두 새것으로 보고 한 번 메일을 보낸다.
- 상태는 메일이 나간 뒤에만 저장되므로 SNS 게시가 실패한 변화는 다음 실행에서 다시 온다.
- 설정에서 뺀 소스는 다음 실행에서 상태에서 지워진다.

상태별로 할 일은 다음과 같다.

**`FAILED`**: 소스가 아예 실패했다.

- 보고서의 오류를 본다.
- 같은 소스가 이틀 연속 실패하면 일시적인 장애가 아니다.
- 원인이 바깥에 있으면 그것을 고치고, 소스가 사라졌으면 설정에서 뺄지 정한다.

**`FAILED` + `pay-as-you-go limit`**: Tavily 종량제 한도에 걸려 웹 검색, RSS 본문 보강, 근거 시사점 검색이 모두 멈췄다.

- Tavily 대시보드에서 한도를 올린다.
- 로컬 평가와 운영이 같은 키를 쓰면 한도도 함께 쓴다. 평가를 많이 돌린 날에는 다음 실행 전에 남은 한도를 본다.
- OpenAI 지출 한도도 같다.

**`STALE`**: X나 YouTube 적재 파일이 `park_max_age_hours`(기본 12시간)보다 오래됐다. 그 판의 동기화가 실패했거나 돌지 않았다.

- 동기화의 일부 실패도 상세에 함께 적힌다.
- 다음을 본다.
  - 동기화를 돌리는 컴퓨터가 그 시각에 켜져 있었는지(잠든 사이의 cron은 실행되지 않는다)
  - Docker와 `rsshub` 컨테이너가 떠 있었는지
  - cron 로그(`logs/sync.log`)
- 하루 건너뛴 것은 다음 정상 동기화가 다시 읽어 와 복구된다. 이틀 연속이면 앞날은 잃는다.

**`DEGRADED`**: 입력의 일부만 응답했다.

- 보고서의 상세를 본다.
- X라면 쿠키 만료가 흔한 원인이다. README의 [RSSHub로 X 읽기](../README.ko.md#rsshub로-x-읽기)에 따라 쿠키를 새로 받아 컨테이너를 다시 만들고, 아래 'X 쿠키를 갱신한 뒤'로 확인한다.

**`EMPTY`**: `collectors.alert_on_empty`에 적은 소스가 0건이다.

- 피드 주소나 API 키를 확인한다.

### X 쿠키를 갱신한 뒤

1. 설정의 계정 하나로 RSSHub 경로가 항목을 돌려주는지 본다. `<item>`이 0개면 쿠키가 아직 맞지 않는다.

```bash
curl -s http://localhost:1200/twitter/user/<collectors.rsshub.accounts의 계정> | grep -c '<item>'   # 0보다 커야 한다
```

2. 동기화를 한 번 돌리고 적재 파일이 새로 올라갔는지 본다. 동기화 전용 IAM 사용자는 쓰기만 할 수 있으니 확인은 운영자 프로필로 한다.

```bash
./scripts/sync_all_to_s3.sh                             # 다른 판은 앞에 OMNISUMMARY_EDITION=<edition>
aws s3api head-object --profile <profile> --region <region> --bucket <상태 버킷> --key <s3_prefix>/rsshub_items.json \
  --query LastModified --output text                    # 방금 실행한 시각이어야 한다(s3_prefix가 비면 키는 rsshub_items.json)
tail -1 digest_state/last_park_sync_rsshub.txt          # 정상 동기화의 시작·업로드 시각(다른 판은 digest_state/<edition>/)
```

- 파일은 올라갔는데 `last_park_sync_rsshub.txt`에 새 줄이 없으면, 일부 입력만 응답한 비정상 동기화라 정상 동기화로 기록되지 않은 것이다.
- 이때는 쿠키와 계정 목록을 다시 본다.

### Run Health

예약 실행이 시작조차 되지 않았다는 뜻이다.

- 스케줄 규칙이 꺼졌거나 EventBridge가 건너뛴 실행은 실패한 호출이 없어 오류 알람이 울리지 않는다. 그래서 AI/ML판 digest Lambda가 매일 실행 뒤에 각 실행이 남긴 기록을 확인한다.
- 메일은 Source Health처럼 상태가 바뀔 때와 이틀째에 온다. 진행 중이면 7일에 한 번 `Run Health reminder`가 오고, 회복하면 `OK`가 온다.
- 상태는 상태 버킷의 `<s3_prefix>/digest_state/run_health_state.json`에 있다.
- 기록이 아예 없는 이름은 감시가 처음 본 날부터 유예를 센다(첫 배포, 새로 추가한 판).

메일에 적힌 이름별로 할 일은 다음과 같다.

**`threads_token_refresh`**: 토큰 갱신 하트비트(`<s3_prefix>/digest_state/threads_token_refreshed.json`)가 `aws.threads_token_refresh_days` + 2일(기본 9일)보다 오래됐다.

- 그대로 두면 마지막 갱신 60일 뒤 토큰이 만료돼 모든 판의 게시가 끊긴다.

1. 규칙이 켜져 있는지 본다. `aws events describe-rule --profile <profile> --region <region> --name <project>-<stage>-threads-refresh --query State --output text`가 `ENABLED`여야 한다.
2. `DISABLED`면 `aws events enable-rule --profile <profile> --region <region> --name <project>-<stage>-threads-refresh`로 켠다.
3. 켜져 있었으면 `/aws/lambda/<project>-<stage>-threads-refresh` 로그에서 최근 실행과 `heartbeat could not be written`을 본다.
4. 그다음 [CloudWatch 알람](#cloudwatch-알람)의 `ThreadsRefreshErrorsAlarm` 항목의 명령으로 한 번 갱신하고, 다음 날 `OK` 메일을 확인한다.

**`ai_digest_run`, `<edition>_digest_run`(예: `aws_digest_run`)**: 그 판의 가장 최근 다이제스트 스냅샷이 실행 간격 + 1일(매일 판 2일, 주간 판 8일)보다 오래됐다.

- 그 판의 실행이 시작되지 않았거나, 시작했지만 기사 0건으로 끝나 스냅샷을 남기지 않았다.

1. 같은 기간에 그 판의 EmptyDigest 알람이나 digest 로그의 `No items collected`가 있으면 실행은 돈 것이니 그쪽을 본다.
2. 없으면 그 판의 규칙이 켜져 있는지 본다. `aws events describe-rule --profile <profile> --region <region> --name <규칙 이름> --query State --output text`가 `ENABLED`여야 한다. 규칙 이름은 다음과 같다.
   - 매일 판: `<project>-<stage>-daily-digest`(다른 판 `<project>-<stage>-<edition>-daily-digest`)
   - 요일을 정한 판: `<project>-<stage>-<edition>-digest-<요일>`(예: `-aws-digest-fri`)
3. `DISABLED`면 `aws events enable-rule`로 같은 이름을 켠다.
4. 빠진 날짜를 다시 만든다. 어느 방법이든 먼저 Threads 앱에서 그날 글이 없는지 확인한다.
   - 빠진 실행은 저장된 스냅샷이 없으니 visual Lambda로는 다시 올릴 수 없다.
   - 그 판의 digest 함수(AI/ML판 `<project>-<stage>-digest`, 다른 판 `<project>-<stage>-<edition>-digest`)를 빠진 날짜로 부른다: `aws lambda invoke --profile <profile> --region <region> --function-name <digest 함수 이름> --invocation-type Event --cli-binary-format raw-in-base64-out --payload '{"digest_date": "YYYY-MM-DD"}' /dev/null`.
   - 게시 기록에 그 날짜가 있으면 아무것도 하지 않는다.
   - 로컬에서는 [그날을 다시 올리기](#그날을-다시-올리기)의 `main.py --date <날짜> --force-republish`(AI/ML판이 아니면 앞에 `OMNISUMMARY_EDITION=<edition>`)다.

### Ranking Health

랭킹 배치가 재시도까지 실패해 후보 일부가 빠진 채 다이제스트가 나갔다는 뜻이다. 게시물 자체는 정상이다.

- 메일은 채점된 후보 비율이 `pipeline.ranking_alert_min_coverage`(기본 0.8)보다 낮을 때만 온다. 그 위의 손실은 로그에만 남는다.
- 다이제스트 로그의 `returned no valid rankings (stop reason …)`가 원인(`refusal`, `max_tokens` 등)을 남긴다.
- 같은 경고가 며칠 이어지거나 원인이 스로틀·권한이면 Bedrock 할당량과 역할 권한을 본다.

### Grounding

`the grounding check did not complete; the digest shipped unchecked`: 근거 검사가 실패했거나, 근거 없는 주장을 짚고도 수정본을 보내지 않았거나, 그 결과를 적용할 수 없어 그날 다이제스트가
검사 없이 나갔다. 게시물은 정상이다.

- 다이제스트 로그에서 `Grounding check failed`의 원인(Bedrock 오류, 파싱 실패)이나 `sent no correction`, `labels do not match`를 본다.
- 며칠 이어지면 모델이나 권한을 본다.

### Threads Delivery

- 상태는 무언가 올라갔으면 `ALERT`, 아무것도 올라가지 않았으면 `FAILED`다.
- `Detail`에 할 일이 적혀 있다.
- 다시 올려야 하는 날에는 날짜, 리전, 함수 이름이 채워진 실행 명령이 함께 온다(이미지에 든 설정의 `aws.profile`이 있으면 `--profile`도 붙는다).
- 본문의 다른 항목:
  - `Root post`: 첫 글 id
  - `Standalone posts`: 답글인데 별도 게시물로 올라간 글의 id
  - `Threads error`: Threads API의 오류

`Detail`별로 할 일은 다음과 같다.

**`published TEXT-ONLY`**: 만화 없이 글만 올라갔다. 괄호 안에 원인이 붙는다.

- 원인을 고친다.
  - `organization_spend_limit_exceeded`면 OpenAI 플랫폼의 Organization > Limits에서 지출 한도를 올린다. 조직 단위라 다른 판의 다음 실행도 막힌다.
  - `OPENAI_API_KEY missing or unreadable`이면 SSM 값을 본다.
  - `ran past its deadline`이면 로그를 본다.
- 만화까지 다시 올리려면 Threads 앱에서 그날 글을 지운 뒤 visual Lambda에 `{"digest_date": "YYYY-MM-DD", "force_republish": true}`를 넘긴다.
  - 만화를 새로 그리므로 이미지 비용이 다시 들고 그림도 달라진다.
  - 지우지 않고 다시 올리면 그날 글이 둘이 된다.
- 편집기가 일부러 그리지 않은 날은 알림이 오지 않는다(고칠 것이 없다).

**`reply chain incomplete`**: 첫 글은 있고 답글 일부가 빠졌다.

- Threads 앱에서 그날 첫 글과 답글을 지운 뒤 알림의 `force_republish: true` 명령으로 저장된 다이제스트를 다시 올린다.

**`Standalone posts` 항목이 있다**: 답글이 첫 글 아래가 아니라 별도 게시물로 올라갔다.

- 첫 글을 지워도 이 게시물은 남으니 함께 지운 뒤 다시 올린다.

**`the root is live but no story reply landed under it`**: 첫 글만 올라갔다(답글이 실패했거나 별도 게시물로 올라갔다).

- 첫 글(과 별도 게시물)을 지운 뒤 알림의 `force_republish: true` 명령을 실행한다.

**`the root MAY be live`**: 첫 글 게시 요청이 오류로 끝났지만 실제로 올라갔는지 알 수 없다.

- Threads 앱에서 그날 첫 글이 있는지 본다.
- **없을 때만** 알림의 명령(`force_republish: true`)을 실행한다.

**`the stored digest has NO stories`**: 저장된 다이제스트에 기사가 없어 아무것도 올리지 않았다.

- 다시 게시해도 같으니 알림의 명령으로 새로 만든다.
- AI/ML판이 아니면 명령 앞에 `OMNISUMMARY_EDITION=<판>`이 붙어 있어야 한다. 없으면 AI/ML판을 다시 써 버린다.
- 로컬의 그 판 설정에서 `pipeline.enable_threads_post`가 켜져 있고 `.env`에 Threads 값이 있어야 게시된다.
- 로컬 설정의 `aws.state_bucket_name`에 상태 버킷 이름(application 스택 출력 `StateBucket`)이 있어야 게시 기록이 운영 원장에 남는다. 비어 있으면 로컬 `digest_state/`에만 기록돼 같은 날이 다시 게시될 수 있다.

**`could NOT be confirmed as recorded`**: 게시는 됐는데 게시 기록(원장)에 그날이 남았는지 확인하지 못했다.

- 올라간 글이 남아 있는 동안은 그날을 다시 올리지도, 다시 돌리지도 않는다.
- 기록이 없으면 막을 장치가 없어 같은 글이 한 번 더 올라간다.
- 같은 실행의 다른 알림이 지우고 다시 올리라고 하면, 지운 뒤에는 다시 올려도 된다.

**`NOT published to Threads`**: 아무것도 올라가지 않았다.

- 알림의 명령을 그대로 실행한다.

**`NOT published, but the date is still marked as posted`**: 아무것도 올라가지 않았는데 게시 기록이 남아 있다(앞선 시도의 결과가 불확실했다).

- 앱에서 첫 글이 없음을 확인한 뒤 알림의 `force_republish: true` 명령을 실행한다.

`Threads error`가 `code 190`이면 다시 올리기 전에 [토큰을 새로 받는다](#threads-토큰이-무효가-됐을-때).

### 비용 알림

- `aws.monthly_budget_usd`가 0보다 크고 `ALERT_EMAIL`이 있으면 기반 스택이 다음 둘을 만든다.
  - `Project` 태그 기준 월 예산 `<project>-<stage>-monthly`(실제 80%, 예측 100%에서 메일)
  - 비용 이상 탐지 `<project>-<stage>`(하루치 예산 이상의 이상)
- 예산의 태그 필터와 Cost Explorer의 태그별 보기는 Billing 콘솔에서 `Project`(와 `Stage`) 비용 할당 태그를 활성화해야 작동한다.

로컬 실행 비용은 따로 나뉜다.

- 로컬 실행(리서치 `--local`, 평가, 판정)은 `<stage>-local` 추론 프로필로 청구돼 `Stage` 태그로 운영과 나뉜다.
- 모델을 바꾸거나 프로필을 새로 만들 때는 `uv run python scripts/put_inference_profiles.py`를 다시 실행한다.
- 확인: Cost Explorer에서 `Stage` 태그로 묶어 `<stage>`와 `<stage>-local`이 따로 보인다.
- 단계별 지출은 Cost Explorer가 나누지 못하니 `scripts/cost_report.py`로 본다.

### CloudWatch 알람

- 알람은 모두 SNS 토픽으로 메일을 보낸다.
- 판마다 digest·visual Lambda의 Errors와 Timeout 알람 넷과 빈 다이제스트 알람 하나, threads-refresh의 둘, DLQ 하나다(세 판이면 18개).
- 아래 이름은 CDK 구성 id이고, 실제 알람 이름은 `<project>-<stage>-application-<id>…`처럼 이 id를 품는다.
- 다른 판의 id 앞에는 판 이름이 대문자로 시작해 붙는다(`Invest…`, `Aws…`).

| 알람 | 뜻 | 할 일 |
|------|----|-------|
| `DigestErrorsAlarm`, `VisualErrorsAlarm`, `<Edition>DigestErrorsAlarm`, `<Edition>VisualErrorsAlarm` | 그 Lambda가 예외로 끝났다 | 그 함수의 로그 그룹을 본다. 실패한 실행은 DLQ에도 쌓이니 아래 '그날을 다시 올리기'를 따른다 |
| `ThreadsRefreshErrorsAlarm` | Threads 토큰 갱신이 실패했다 | 표 아래 설명을 따른다 |
| 같은 이름의 `…TimeoutAlarm` | 실행 시간이 타임아웃(digest·visual 15분, threads-refresh 1분)의 90%에 닿았다 | 어느 단계가 느렸는지 로그를 본다 |
| `EmptyDigestAlarm`, 판마다 `<Edition>EmptyDigestAlarm`(예: `AwsEmptyDigestAlarm`) | 그 판의 실행 간격(매일 판 24시간, 주간 판 7일) 동안 게시할 기사가 0건이었거나 다이제스트가 돌지 않았다 | 그 판의 digest Lambda 로그를 본다(표 아래 설명) |
| `AsyncDLQAlarm` | 실패한 digest·visual 실행이 DLQ에 쌓였다 | 아래 '그날을 다시 올리기'를 따른다 |

`ThreadsRefreshErrorsAlarm`:

- `/aws/lambda/<project>-<stage>-threads-refresh`의 `HTTP …(code=…, type=…)`를 본다.
- `code=190`이면 [토큰을 새로 받는다](#threads-토큰이-무효가-됐을-때).
- 일시적인 오류면 다음 주기에 다시 시도된다.
- 바로 확인하려면 `aws lambda invoke --profile <profile> --region <region> --function-name <project>-<stage>-threads-refresh /dev/stdout`으로 한 번 부른다.

`EmptyDigestAlarm`:

- 로그에 그 시각 실행이 없으면 [Run Health](#run-health)의 `<edition>_digest_run` 항목대로 규칙이 켜져 있는지 보고 빠진 날짜로 digest 함수를 부른다.
- 주간 판은 예정 시각 다음 정시에 울린다(금요일 13:00 실행이면 14:00).
- 첫 배포 뒤 첫 실행 전까지는 데이터가 없어 울린다.

## 그날을 다시 올리기

먼저 Threads 앱에서 그날 첫 글이 정말 없는지 확인한다.

- 일부만 올라간 첫 글이 있으면 먼저 지운다. 지우지 않고 다시 올리면 첫 글이 둘이 된다.
- 첫 글을 지울 때는 그 아래 답글도 모두 지운다. 첫 글만 지우면 답글이 프로필 답글 탭에 부모 없이 남는다.

지울 게시물의 id는 다음과 같이 찾는다.

- 그날 게시물의 id는 상태 버킷 `<s3_prefix>/digest_state/threads_posts/<날짜>.json`에 게시할 때마다 쌓인다(첫 글, 답글, 별도 게시물로 올라간 답글).
- `aws s3 cp s3://<버킷>/<s3_prefix>/digest_state/threads_posts/<날짜>.json - --profile <프로필> --region <리전>`으로 읽고, 그 id의 게시물을 앱에서 지운다.
- 토큰에 `threads_delete` 권한이 없으면 API로는 지울 수 없다.
- 파일이 깨져 있으면 그 뒤의 게시는 하나씩 `<날짜>.<시각>.json`에 남는다. `<날짜>.json`과 `<날짜>.*.json`을 모두 본다.
- 게시 중에 Lambda가 끝나 버렸거나 첫 글 게시 단계가 애매하게 실패한 날은 이 파일이 없을 수 있다. 이때는 visual 로그의 `Posted Threads root '<id>'`와 앱에서 확인한다.

**저장된 스냅샷으로 다시 게시한다(권장).**

- 다이제스트는 이미 AgentCore Memory에 저장돼 있으니 그 판의 visual Lambda만 다시 부른다.
- 같은 글과 같은 기사가 나가고 만화는 새로 그린다.
- Threads Delivery 알림에는 그 판의 함수와 날짜가 채워진 명령이 오니 그대로 실행한다.
- 손으로 부를 때는 함수 이름을 그 판의 것으로 바꾼다.
  - AI/ML판: `<project>-<stage>-visual`
  - 다른 판: `<project>-<stage>-<edition>-visual`
  - DLQ 메시지라면 `requestContext.functionArn`의 함수
- 다른 판의 함수를 부르면 그 판의 같은 날짜가 대상이 된다. 거기에 `force_republish`를 더하면 그 판의 글이 한 번 더 올라간다.

```bash
aws lambda invoke --profile <profile> --region <region> --function-name <visual 함수 이름> --invocation-type Event \
  --cli-binary-format raw-in-base64-out --payload '{"digest_date": "2026-10-28"}' /dev/null
```

- 게시 기록에 그날이 남아 있으면(`the root MAY be live`나 `still marked as posted`였던 날) 이 호출은 건너뛴다.
- 앱에서 첫 글이 없음을 확인한 뒤에만 `"force_republish": true`를 더해 다시 부른다.
- 이 키는 페이로드 맨 위에 있을 때만 읽힌다.

```bash
aws lambda invoke --profile <profile> --region <region> --function-name <visual 함수 이름> --invocation-type Event \
  --cli-binary-format raw-in-base64-out --payload '{"digest_date": "2026-10-28", "force_republish": true}' /dev/null
```

다시 올린 뒤 확인한다. 둘 다 맞아야 끝난 것이다.

1. visual Lambda 로그에 그날의 게시 줄이 있다. `Daily visual skipped for <날짜>`가 보이면 게시 기록 때문에 건너뛴 것이다.

```bash
aws logs filter-log-events --profile <profile> --region <region> --log-group-name /aws/lambda/<visual 함수 이름> \
  --filter-pattern '"Daily visual posted for 2026-10-28"' --query 'events[].message' --output text
```

2. Threads 앱에서 그날 첫 글 하나와 그 아래 기사 답글이 모두 달려 있고, 별도 게시물로 올라간 답글이 없다. Threads Delivery 알림이 다시 오지 않았다.

**다시 수집해 새로 쓰기**

- `main.py --date <날짜> --force-republish`(AI/ML판이 아니면 앞에 `OMNISUMMARY_EDITION=<판>`)는 다시 수집하고 새로 쓴다.
- 그래서 그날 게시된 것과 다른 다이제스트가 나가고 저장된 기록도 그것으로 바뀐다.
- 저장된 스냅샷이 없거나 기사가 0건일 때만 쓴다.

### DLQ 메시지 처리

- DLQ는 모든 판이 함께 쓴다. 큐를 통째로 비우지 않는다.
- 메시지마다 `requestContext.functionArn`과 `requestPayload`로 어느 Lambda의 어느 날짜인지 확인한다.
- 다시 올리고 위 확인까지 마친 메시지만 수신 핸들로 지운다. 수신 핸들은 `--visibility-timeout` 동안만 유효하다.
- 아래 명령은 `jq`가 필요하다(macOS는 `brew install jq`).

```bash
Q=$(aws sqs get-queue-url --profile <profile> --region <region> --queue-name <project>-<stage>-async-dlq --query QueueUrl --output text)
aws sqs receive-message --profile <profile> --region <region> --queue-url "$Q" --max-number-of-messages 10 \
  --visibility-timeout 900 --output json \
  | jq -r '.Messages[]? | (.Body | fromjson) as $b | [.ReceiptHandle, $b.requestContext.functionArn, ($b.requestPayload | tostring)] | @tsv'
aws sqs delete-message --profile <profile> --region <region> --queue-url "$Q" --receipt-handle '<위에서 확인한 핸들>'
```

- **visual 메시지:** `requestContext.functionArn`의 함수(그 판의 visual Lambda)와 페이로드의 `digest_date`로 위 재게시 절차를 따른다.
- **digest 메시지:**
  - 그날의 저장된 다이제스트가 있고 게시만 실패했다면 digest 메시지를 다시 넣지 않는다. visual Lambda에 `{"digest_date": "YYYY-MM-DD"}`를 넘겨 저장된 것을 게시한다.
  - digest 메시지를 다시 실행하면 원래 이벤트의 `time`(또는 `digest_date`)이 가리키는 날짜의 다이제스트를 새로 만든다.
  - 그날 visual Lambda가 아직 게시 중이면 새 스냅샷이 그날의 기록을 덮어써서 게시된 글과 회상·재게시 기준이 달라진다.
  - 이미 게시된 날이면 digest Lambda는 아무것도 하지 않고 끝난다.

## 배포

`scripts/release.sh`는 origin/main에 올라가 CI를 통과한 HEAD만 배포한다. 운영자 쪽에 필요한 것은 다음과 같다.

- 작업 트리가 깨끗하고 HEAD가 `origin/main`과 같다.
- `gh` CLI가 로그인돼 있고, 그 커밋의 `CI` 워크플로가 `success`다.
  - 스크립트는 클론의 `origin` 원격(https나 ssh, 끝의 `/`와 `.git`은 무시한다)에서 `[HOST/]OWNER/REPO`를 뽑아 `gh run list -R`로 묻는다. 그래서 포크에서도 자기 저장소의 실행을 본다.
  - 호스트는 github.com일 때만 떼고 GitHub Enterprise 호스트는 남긴다.
  - 포크에서 GitHub Actions를 켜 두어야 하고, arm64 작업은 `ubuntu-24.04-arm` 러너를 쓴다.
  - 조직 저장소라면 `gitleaks-action`에 `GITLEAKS_LICENSE` 시크릿이 필요할 수 있다.
- `config/config.yaml`의 `aws.profile`이 비어 있지 않다. 계정과 리전은 셸의 `AWS_PROFILE`이 아니라 `aws.profile`, `aws.region`으로 정한다.
- 판마다 `config/<판>.yaml`과 `.env`의 `ALERT_EMAIL`이 있다. `ALERT_EMAIL` 없이 배포하면 알림 구독이 지워지므로 `scripts/deploy.py`가 거부한다.
- Docker와 arm64 빌드가 되는 `buildx`가 있다.
  - 리서치 Runtime 이미지는 ARM64다.
  - amd64 Linux 호스트에서는 QEMU·binfmt 에뮬레이션이 필요하고, Docker Desktop에는 들어 있다.
- 저장소에 고정한 CDK CLI(`npm ci` 뒤 `npx cdk`)가 있다. `package.json`에는 배포 스크립트가 없다. 배포는 `scripts/release.sh`다.

스크립트는 다음 순서로 돈다.

1. Lambda 이미지(`<커밋>`, `latest` 태그)를 빌드한다.
2. 올리기 전에 CI의 docker 작업과 같은 가져오기·설정 검사(`python -m entrypoints.image_check --all`)를 그 이미지로 다시 돌린다. CI가 보는 이미지에는 운영자 설정이 없기 때문이다.
3. 리서치 이미지(`research-<커밋>`)도 같은 식으로 검사한 뒤 올린다.
4. CDK 배포는 TTY 없는 셸에서도 끝나도록 승인을 묻지 않는다(`--require-approval never`).
5. 끝나면 다음을 읽기만 해서 확인하고, 하나라도 다르면 실패로 끝난다.
   - 스테이지의 이미지 Lambda가 모두 방금 올린 digest로 돈다(`ResolvedImageUri`). `State`가 `Active`, `LastUpdateStatus`가 `Successful`이다.
   - 리서치 Runtime이 `READY`이고 새 이미지를 쓴다.

이미지에는 `config/*.yaml`이 그대로 들어간다. 설정을 고쳐도 다음 배포 전까지 Lambda와 리서치 Runtime은 옛 설정으로 돈다.

### 이전 버전에서 올릴 때만: 상태 버킷 이름 고정

처음 배포한다면 건너뛴다.

- `aws.state_bucket_name`을 비워 둔 기본 이름이 `<project>-<stage>-state`에서 `<project>-<stage>-state-<account>-<region>`으로 바뀌었다(`shared/naming.py`의 `state_bucket_name`).
- 버킷 이름은 전역에서 하나라 템플릿의 프로젝트 이름을 그대로 쓰면 옛 이름은 이미 남의 버킷일 수 있기 때문이다.
- 옛 코드에서 `aws.state_bucket_name`을 비운 채 배포했다면, 새 코드로 배포하기 전에 `config.yaml`과 모든 판 설정의 `aws.state_bucket_name`에 옛 이름 `<project>-<stage>-state`를 적는다.
- 적지 않으면 스택이 빈 새 버킷을 만들고, Lambda가 Threads 게시 기록(같은 날이 두 번 게시될 수 있다)과 중복 제거 기록을 잃는다.
- 옛 버킷은 `RETAIN`이라 지워지지 않고 남는다.

```bash
aws s3api head-bucket --profile <profile> --region <region> --bucket <project>-<stage>-state   # 옛 버킷이 있는지 확인
uv run python -c "from shared import Config; print(Config.load().aws.state_bucket_name)"       # 판마다 OMNISUMMARY_EDITION=<판>
```

### 이전 버전에서 올릴 때만: 페르소나 설정 옮기기

처음 배포한다면 건너뛴다.

- 화자 문체, 카운트다운, Threads 토픽 태그, 마스코트, 리서치 문체 메모는 예전에 코드 기본값이었고 지금은 설정에만 있다(코드 기본값은 모두 비어 있다).
- 옛 코드로 운영하던 판 설정에 이 키가 없으면, 새 코드로 배포한 순간 다이제스트가 문체 없이 나가고 카운트다운·태그·마스코트가 꺼진다.
- 키가 아예 없으면 오류도 나지 않는다.
- 옛 템플릿에서 복사해 `visual_character_enabled: true`만 있는 설정은 설정을 읽을 때 오류로 멈춘다.
- 배포하기 전에 판마다 해당 템플릿(`config/<판>-template.yaml`)에서 아래 키를 운영 설정으로 옮긴다. 판 설정에 이미 있는 키는 그대로 둔다.

| 키 | 템플릿 |
|---|---|
| `pipeline.digest_voice_guidance` | AI, 투자 |
| `pipeline.countdown_date`, `countdown_template`, `countdown_after`, `threads_topic_tag` | AI(투자판 템플릿은 원래 자기 값을 적어 둔다) |
| `pipeline.visual_character_enabled`, `visual_character_reference`, `visual_character_brief`, `visual_character_reference_note` | AI, 투자 |
| `agent.research_voice_notes` | AI, 투자, AWS |

- 옛 코드는 모르는 키를 거부하니(`extra="forbid"`) 설정은 새 코드로 바꾸는 순간에 함께 바꾼다.
- 옮긴 뒤 판마다 확인한다.

```bash
OMNISUMMARY_EDITION=<판> uv run python -c "from shared import Config; c=Config.load(); p=c.pipeline; print(len(p.digest_voice_guidance), p.countdown_date, p.threads_topic_tag, p.visual_character_enabled, len(c.agent.research_voice_notes))"
```

### 되돌리기

- 보통은 되돌리는 커밋을 main에 올리고 CI를 거쳐 다시 `release.sh`를 돌린다.
- 급하면 이전 이미지로 바로 되돌린다.
  - ECR은 이미지를 60개까지 남기고 배포마다 Lambda 이미지와 리서치 이미지 두 개가 올라가므로, 최근 배포 30번 정도까지 되돌릴 수 있다.
  - 태그는 다시 빌드하면 옮겨질 수 있으니 digest로 고른다.

1. 이전 이미지의 digest를 찾는다. Lambda 이미지는 커밋 태그, 리서치 이미지는 `research-<커밋>` 태그다.

```bash
aws ecr describe-images --profile <profile> --region <region> --repository-name <project>-<stage>-agent \
  --query 'sort_by(imageDetails,&imagePushedAt)[].[imagePushedAt,imageDigest,join(`","`,imageTags || `[]`)]' --output text
```

2. 그 이미지의 커밋을 체크아웃하고 그 커밋의 CDK CLI를 설치한다(`git checkout <커밋> && npm ci`).
   - 스택은 지금 체크아웃에서 합성되므로 다른 커밋에서 배포하면 옛 이미지 주위에 새 스택이 놓인다.
   - `config/*.yaml`은 git 밖이라 그대로 남는다. 그 커밋의 `shared/config.py`에 없는 키를 잠시 빼야 합성이 통과한다(설정 모델이 `extra="forbid"`다). 배포 뒤 되살린다.
   - 확인: `uv run python -c "from shared import Config; Config.load()"`(판마다 `OMNISUMMARY_EDITION=<판>`).
3. `release.sh`의 cdk 단계와 같이 배포한다.
   - 자격증명 내보내기가 실패하면(SSO 세션 만료가 흔하다) 셸의 기본 자격증명으로 다른 계정에 배포될 수 있다.
   - 서브셸에서 실패하면 멈추고 계정을 확인한 뒤에만 배포한다.

```bash
(
  set -e
  CREDS="$(aws configure export-credentials --profile <profile> --format env)"
  eval "$CREDS"; unset AWS_PROFILE; export AWS_REGION=<region>
  [ "$(aws sts get-caller-identity --query Account --output text)" = "<account-id>" ] \
    || { echo "Exported credentials are not for account <account-id>" >&2; exit 1; }
  DIGEST_IMAGE_REF=<Lambda 이미지 digest> RESEARCH_IMAGE_REF=<리서치 이미지 digest> \
    npx cdk deploy --all -a "uv run python scripts/deploy.py" --require-approval never
)
```

4. main을 고칠 때까지 `release.sh`를 돌리지 않는다.

**옛 이미지의 설정**

- 옛 이미지에는 그때의 운영 설정(`config/*.yaml`, 게시 여부와 소스 목록)이 함께 들어 있어 되돌리면 그 설정으로 돈다.
- 그 설정을 보려면 이미지에서 꺼낸다. 먼저 `aws ecr get-login-password --profile <profile> --region <region> | docker login --username AWS --password-stdin <account-id>.dkr.ecr.<region>.amazonaws.com`으로 로그인한다.

```bash
docker run --rm --entrypoint cat <account-id>.dkr.ecr.<region>.amazonaws.com/<project>-<stage>-agent@<digest> config/<판>.yaml
```

- 옛 이미지로 그 뒤에 저장된 날을 다시 게시하면, 스냅샷에 있어도 옛 코드가 모르는 칸(예: 끝문장의 근거)은 빠진 채 나간다.

**`UPDATE_ROLLBACK_FAILED`에 멈췄을 때**

배포가 실패해 스택이 `UPDATE_ROLLBACK_FAILED`에 멈추면(되돌리던 리소스가 아직 바뀌는 중이었을 때) 다음 순서로 한다
([결정 기록](decisions.md#2026-12-14-태그-하나가-기반-스택을-되돌렸다)).

1. 그 리소스가 안정 상태(예: AgentCore Memory `ACTIVE`)가 되기를 기다린다.
2. 아래 명령으로 되돌리기를 마친다.
3. 원인을 고쳐 다시 배포한다.

```bash
aws cloudformation continue-update-rollback --profile <profile> --region <region> --stack-name <스택>
```

### 기반 이미지 갱신

- 기반 이미지는 `Dockerfile`의 `BASE_IMAGE`와 `.github/workflows/ci.yml`의 `build-args` 두 곳(Lambda, 리서치)에 같은 digest로 고정돼 있다.
- Dependabot은 ARG로 지정한 이미지를 갱신하지 않는다.
- ECR 스캔(`aws ecr describe-image-scan-findings --profile <profile> --region <region> --repository-name <project>-<stage>-agent --image-id imageDigest=<digest>`)에 HIGH가 쌓이면 `docker pull public.ecr.aws/docker/library/python:3.12-slim`으로 새 digest를 받아 세 줄을 함께 바꾼다.
- 그 사이의 OS 보안 패치는 빌드 때 `apt-get upgrade`가 받는다.

### 스택 사이 참조

application 스택과 research 스택은 기반 스택(`<project>-<stage>-foundation`)의 리소스를 다음으로 찾는다.

- 이름(`shared/naming.py`)
- 기반 스택이 올린 SSM 파라미터(`/<project>/<stage>/infra/role/<판>`(AI/ML판은 `role/ai`), `role/token-refresh`, `memory-id`)

CloudFormation export는 쓰지 않는다.

- 다른 스택이 가져다 쓰는 export는 바꾸거나 지울 수 없어 기반 스택을 고치는 배포가 막히기 때문이다.
- 새 참조도 export로 만들지 않는다(`tests/test_infrastructure.py`가 `Fn::ImportValue`를 막는다).
- 파라미터 값은 배포할 때 읽히므로 역할을 다시 만들었으면 기반 스택을 먼저 배포한다(`cdk deploy --all`과 `release.sh`는 의존 순서대로 배포한다).

**export를 쓰던 옛 커밋으로 되돌릴 때**

- `--all`로 배포한다. 기반 스택이 먼저 export를 다시 만들어야 옛 소비 스택이 가져다 쓸 수 있다.

**거기서 다시 main으로 올릴 때**

순서가 반대다. 옛 소비 스택이 export를 쓰는 동안 기반 스택은 그것을 지울 수 없다.

1. main을 체크아웃한다(`npm ci` 포함).
2. 되돌리기 3단계와 같은 서브셸(자격증명 내보내기와 계정 확인 포함)에서 같은 두 digest로 소비 스택만 먼저 새 코드로 배포한다(아래 명령).
3. `release.sh`(또는 `--all`)를 돌린다.

```bash
(
  set -e
  CREDS="$(aws configure export-credentials --profile <profile> --format env)"
  eval "$CREDS"; unset AWS_PROFILE; export AWS_REGION=<region>
  [ "$(aws sts get-caller-identity --query Account --output text)" = "<account-id>" ] \
    || { echo "Exported credentials are not for account <account-id>" >&2; exit 1; }
  DIGEST_IMAGE_REF=<Lambda 이미지 digest> RESEARCH_IMAGE_REF=<리서치 이미지 digest> \
    npx cdk deploy <project>-<stage>-application <project>-<stage>-research --exclusively \
    -a "uv run python scripts/deploy.py" --require-approval never
)
```

## 딥 리서치 Runtime

- 딥 리서치와 `recall_cli.py`는 `<project>-<stage>-research` 스택의 AgentCore Runtime에서 돈다([결정 기록](decisions.md#2026-12-13-리서치-에이전트를-agentcore-runtime으로-운영자-결정)).
- 호출하는 쪽(터미널, 에이전트 스킬 등)은 저장소 `.env`의 다섯 값으로 Cognito 토큰을 받아 부르므로 AWS 자격증명이 필요 없다.
- 배포 뒤 한 번 적는다.

| `.env` 키 | 값 |
|------|----|
| `OMNISUMMARY_RESEARCH_RUNTIME_ARN` | 스택 출력 `ResearchRuntimeArn` |
| `OMNISUMMARY_RESEARCH_TOKEN_URL` | 스택 출력 `ResearchTokenUrl` |
| `OMNISUMMARY_RESEARCH_CLIENT_ID` | 스택 출력 `ResearchClientId` |
| `OMNISUMMARY_RESEARCH_SCOPE` | 스택 출력 `ResearchScope` |
| `OMNISUMMARY_RESEARCH_CLIENT_SECRET` | 앱 클라이언트 시크릿(아래 명령으로 읽는다) |

- 시크릿은 화면에 출력하지 않고 `.env`에 바로 쓴다.

```bash
aws cloudformation describe-stacks --profile <profile> --region <region> --stack-name <project>-<stage>-research \
  --query 'Stacks[0].Outputs' --output table
# The secret goes straight into .env, never to the screen (replaces an existing line); umask 077 keeps .env.new private.
SECRET=$(aws cognito-idp describe-user-pool-client --profile <profile> --region <region> \
  --user-pool-id <ResearchUserPoolId> --client-id <ResearchClientId> --query 'UserPoolClient.ClientSecret' --output text)
[ -n "$SECRET" ] && (umask 077; grep -v '^OMNISUMMARY_RESEARCH_CLIENT_SECRET=' .env > .env.new \
  && echo "OMNISUMMARY_RESEARCH_CLIENT_SECRET=$SECRET" >> .env.new && mv .env.new .env && chmod 600 .env); unset SECRET
```

확인:

- `uv run python research_cli.py "<짧은 주제>"`가 `status: succeeded`로 끝난다.
- Runtime 로그 그룹 `/aws/bedrock-agentcore/runtimes/<runtime id>-DEFAULT`에 그 실행이 남는다.
- 리포트 사본은 상태 버킷의 `<s3_prefix>/digest_state/research/`(판마다 그 판의 `s3_prefix`)에 있다.

**비용**

- 실행 한 번의 모델 비용은 출력 JSON의 `usage`(`usd`)에 있다. 사실 검증 단계는 빠지고 로그의 `stage=research-fact-check`에 남는다.
- 여기에 Runtime이 실행 중인 몇 분의 vCPU·메모리 과금이 붙는다. 실행하지 않을 때는 과금되지 않는다.

**시크릿 교체**

1. `aws cognito-idp add-user-pool-client-secret`(사용자 풀 id, 클라이언트 id, `--profile`, `--region`)으로 새 시크릿을 더한다.
2. 응답의 새 값을 출력하지 말고 `.env`에 바로 쓴 뒤 한 번 실행해 확인한다.
3. `list-user-pool-client-secrets`로 옛 시크릿 id를 찾아 `delete-user-pool-client-secret`으로 지운다.

클라이언트 id는 그대로라 다시 배포할 필요가 없다.

**실패 모양**

모두 종료 코드 1이고 `error`에 실린다.

- 다섯 값이 없으면 `not configured: …`
- 토큰이 거부되면 `token request answered 400 … invalid_client`
- 토큰 요청이 닿지 않으면 `token request failed: …`
- Runtime이 요청 단계에서 거부하면(400, 401, 402, 403, 404, 413, 429) `invocation answered 4xx <X-Amzn-Bedrock-AgentCore-Runtime-Error>`
- 연결조차 못 하면(연결 거부, DNS 실패, 연결 시간 초과) `could not connect to the Runtime …; nothing was sent`. 이 경우는 실행이 시작되지 않았다.
- 424(에이전트가 멈추거나 죽음), 408, 5xx는 실행이 시작된 뒤일 수 있으니 아래 '답이 없을 때'와 같이 다룬다.
- Runtime 안의 실패(Bedrock 권한, Tavily 키)는 로컬 실행과 같은 JSON으로 온다.

**시간 상한**

- 실행 한 번은 `agent.research_max_seconds`(기본 780초)에서 멈춘다. Runtime이 동기 요청을 15분에 끊기 때문이다.
- Threads 스레드는 그 상한까지 `THREADS_PUBLISH_BUDGET_SEC`(390초)가 남아 있을 때만 게시를 시작한다. 아니면 게시하지 않았다고 `warnings`에 적는다.
- 클라이언트는 14분 30초까지 기다린다.

**답이 없을 때**

- 요청을 보냈는데 결과 없이 끝나면(시간 초과, 연결 끊김, 424·408·5xx) `error`가 실행이 Runtime에서 아직 끝나는 중일 수 있다고 말한다.
- 리포트는 위 S3 위치에 남는다.
- `--publish threads`였다면 스레드가 아직 올라갈 수 있으니 Threads 계정을 먼저 본다.
- 다시 실행하거나 `--local`로 돌리지 않는다. 다시 돌리면 같은 스레드가 두 번 올라간다.

**급할 때**

- 실행이 시작되기 전에 실패했을 때만(`not configured`, 토큰 거부나 토큰 요청 실패, 요청 단계의 4xx, `nothing was sent`) `uv run --extra research python research_cli.py --local "<주제>"`로 같은 실행을 로컬 AWS 프로필(`aws.profile`)로 돌린다.
- 424·408·5xx나 답 없음 뒤의 `--publish threads` 실행은 이미 게시했을 수 있으니 다시 돌리지 않는다.

## 자주 하는 점검

| 무엇을 | 명령 |
|--------|------|
| 비밀값이 모두 SecureString으로 들어 있는지 | `uv run python scripts/put_secrets.py --verify` |
| 설정이 읽히는지 | `uv run python -c "from shared import Config; Config.load()"`(판마다 `OMNISUMMARY_EDITION=<판>`) |
| X 수집기가 살아 있는지 | `curl -s http://localhost:1200/twitter/user/<설정의 X 계정> \| head` |
| 최근 정상 동기화 시각(시작, 업로드) | `cat digest_state/last_park_sync_rsshub.txt digest_state/last_park_sync_youtube.txt`(다른 판은 `digest_state/<edition>/`) |
| 동기화 로그 | `tail -50 logs/sync.log`(README의 crontab이 쓰는 경로) |
| 추적 중인 트렌드 | `uv run python recall_cli.py trends` |
| 저장된 날의 만화 계획(그리지 않는다, Bedrock 비용이 든다) | `uv run python scripts/sample_visual_brief.py 2026-10-28 /tmp/vis` |
| 최근 비용(일별, Lambda별 또는 단계별) | `uv run python scripts/cost_report.py --days 7 [--by stage]` |
| 근거 시사점이 도는지(근거로 다시 쓴 수, 예산 초과, 실패, 시간 초과) | digest Lambda 로그 그룹에 아래 Logs Insights 쿼리 |

```
filter @message like /Evidence rewrote|Evidence queries failed|Evidence implications failed|Evidence step timed out|Background evidence|Evidence searches failed/
```

**OpenAlex 키**

- 근거 시사점의 논문 검색(OpenAlex)은 키가 없으면 IP당 하루 공용 예산을 나눠 쓰고, 넘으면 429를 답한다.
- 검색이 실패하면 다이제스트 로그에 `Evidence searches failed: OpenAlex 429 x5`처럼 백엔드와 상태가 남는다.
- 무료 키는 `.env`의 `OPENALEX_API_KEY`에 두면 로컬에서 바로 쓰인다.
- Lambda는 SSM의 `/<project>/<stage>/openalex-api-key`에서 읽는다(프로세스당 한 번). 값은 `uv run python scripts/put_secrets.py`로 넣는다.
- 확인: `--verify`에서 `openalex-api-key`가 SecureString이고, 다음 실행 로그에 OpenAlex 429가 없다.

**근거 시사점 끄기**

- 근거 시사점(`pipeline.evidence_remarks`)을 끄려면 그 판의 설정에서 `false`로 바꾸고 `scripts/release.sh`로 배포한다.
- 설정이 이미지에 들어가므로 배포 전에는 반영되지 않는다.
- 끄면 에디터 예산에서 근거 문장 몫으로 떼어 두던 `pipeline.evidence_remark_chars`(기본 80자)도 함께 사라진다.

**`Extra inputs are not permitted`**

- 설정을 읽다가 `Extra inputs are not permitted`로 멈추면 코드에 없는 키가 운영 설정에 남은 것이다.
- 그 키를 지우거나, 추적되는 템플릿(`config/<판>-template.yaml`)에서 같은 설정이 옮겨 간 자리를 찾아 옮긴다.
- 코드에서 키를 지울 때는 운영 설정에서도 함께 지운다.

## 스택 삭제

스택을 지워도 상태 버킷과 AgentCore Memory는 남는다(둘 다 `RETAIN`, `infrastructure/foundation_stack.py`). 게시 원장과 90일치
다이제스트 스냅샷을 실수로 잃지 않기 위해서다.

1. `research`, `application`, `foundation` 순으로 하나씩 지운다. `scripts/deploy.py`는 이미지 참조 없이는 앱을 만들지 않으니
   CloudFormation으로 지운다.

   ```bash
   aws cloudformation delete-stack --stack-name <project>-<stage>-research --profile <profile> --region <region>
   aws cloudformation wait stack-delete-complete --stack-name <project>-<stage>-research --profile <profile> --region <region>
   ```

   - foundation 스택의 ECR 저장소는 지우는 대상이지만 이미지가 남아 있으면 CloudFormation이 지우지 못한다.
   - foundation을 지우기 전에 `aws ecr batch-delete-image`로 이미지를 비우거나, 실패한 뒤 저장소를 직접 지우고 다시 삭제한다.
2. application 스택을 지우면 그 스택이 만든 SSM 비밀값 파라미터(`/<project>/<stage>/tavily-api-key` 등,
   `infrastructure/application_stack.py`)도 함께 지워진다.
   - 다시 배포하면 자리표시자로 새로 생기므로 배포한 뒤 `uv run python scripts/put_secrets.py`를 다시 실행하고 `--verify`로 확인한다.
   - `.env`의 Threads 토큰은 갱신 Lambda가 돌린 SSM 값보다 오래됐을 수 있다. 첫 게시가 `code 190`으로 실패하면 아래 'Threads 토큰이 무효가 됐을 때'를 따른다.
3. 상태 버킷과 Memory는 이름이 고정이다.
   - 버킷: `aws.state_bucket_name`, 비어 있으면 `<project>-<stage>-state-<account-id>-<region>`
   - Memory: `<project>_<stage>_digest_state`(`-`는 `_`)
   - 둘 중 하나라도 남아 있으면 같은 `project_name`과 `stage`로 다시 배포할 때 foundation 스택이 이름 충돌로 실패한다.
   - 다시 배포하려면 둘 다 먼저 손으로 지운다. 버킷은 버전 관리가 켜져 있어 이전 버전까지 지워야 삭제된다. 버킷과 함께 Threads 게시
     원장(`threads_posted.json`)과 상태 파일이, Memory와 함께 다이제스트 스냅샷이 사라진다.
   - 버킷 이름만 바꿔 충돌을 피하지 않는다. 새 버킷에는 게시 원장이 없어 이미 올린 날을 한 번 더 올릴 수 있다.
   - 원장과 스냅샷을 지켜야 하면 foundation 스택은 지우지 않는다. `research`와 `application`만 지우고 다시 배포한다(2의 비밀값 재기록은
     그대로 필요하다).
   - 더 쓰지 않을 때만 남은 버킷과 Memory를 지운다.

Memory id 확인과 삭제:

```bash
aws bedrock-agentcore-control list-memories --profile <profile> --region <region> \
  --query "memories[?starts_with(id, '<project>_<stage>_digest_state')].id" --output text
aws bedrock-agentcore-control delete-memory --profile <profile> --region <region> --memory-id <위에서 확인한 id>
```

스택 밖에 만든 것도 남는다. 더 쓰지 않을 때 따로 지운다.

- Bedrock 애플리케이션 추론 프로필: `uv run python scripts/put_inference_profiles.py --delete`(먼저 `--dry-run`으로 대상을 본다).
- 손으로 만든 `aws.s3_sync_user` IAM 사용자와 그 액세스 키.
- CDK bootstrap 스택(`CDKToolkit`)은 같은 계정·리전의 다른 CDK 앱도 쓰니 확인한 뒤에만 지운다.

## 하지 말 것

- 첫 글이 이미 올라간 날에 `--force-republish`나 `force_republish: true`를 쓰지 않는다.
- 배포된 계정에서 `FOUNDATION_ONLY=1`을 쓰지 않는다.
  - 기반 스택만 합성되므로 `cdk deploy --all`이 Lambda와 Runtime 스택을 조용히 건너뛰고, 이미지 digest 고정 검사도 지나친다.
  - 첫 배포의 bootstrap과 기반 스택에만 쓴다.
- `ALERT_EMAIL`이 없는 `.env`로 배포하지 않는다(새 체크아웃이나 다른 작업 트리에서 배포할 때 흔하다).
  - 알림 구독이 지워진다.
  - `deploy.py`가 막지만, 다른 주소로 바꾸면 새 주소의 구독 확인을 다시 승인해야 한다.
- `aws.state_bucket_name`은 스택이 만들고 보존하는 상태 버킷이다(버전 관리, 이전 버전 30일 보관).
  - 이름을 바꾸면 새 버킷이 생기고 기존 버킷은 남는다.
  - 바꿀 때는 `config.yaml`과 모든 판 설정을 함께 바꾼다(`deploy.py`가 불일치를 거부한다).
  - 배포한 뒤 `aws s3 sync --profile <profile> --region <region>`으로 기존 버킷의 객체를 옮기고 객체 수를 확인한다.
  - 로컬 동기화 사용자(`aws.s3_sync_user`)의 쓰기 권한은 스택이 새 버킷으로 옮긴다.
- SSM 비밀값 파라미터의 템플릿 속성(설명, 태그 포함)을 바꾸지 않는다. CloudFormation이 실제 비밀값을 자리표시자로 덮는다.
- `put_secrets.py --force`로 Threads 토큰을 덮어쓰지 않는다.
  - Lambda가 갱신한 토큰이 오래된 로컬 값으로 돌아간다.
  - 예외는 토큰이 무효가 된 때다(아래).
- 리서치 클라이언트 시크릿, Threads 토큰 같은 비밀값을 화면, 명령행 인자, 로그에 남기지 않는다.

### Threads 토큰이 무효가 됐을 때

Threads Delivery 알림의 `Threads error`가 `code 190`(OAuthException)이거나 토큰 갱신 로그가 `code=190`이면 토큰이 만료되거나
취소됐다. 다시 게시해도 같은 오류로 실패하니 먼저 토큰을 새로 받는다.

1. Meta 개발자 앱에서 Threads 계정을 다시 인증해 장기 토큰을 받는다(앱 설정의 권한 범위는 그대로 둔다).
2. 로컬 `.env`의 `THREADS_ACCESS_TOKEN`만 새 값으로 바꾼다(출력하지 않는다).
3. 바뀌는 키가 그것 하나인지 먼저 본다: `uv run python scripts/put_secrets.py --force --only threads-access-token --dry-run`.
4. 그 키 하나만 덮어쓴다: `uv run python scripts/put_secrets.py --force --only threads-access-token`.
5. 확인한다.
   - `uv run python scripts/put_secrets.py --verify`가 모두 SecureString이다.
   - 알림에 적힌 재게시 명령을 실행한 뒤 위 '그날을 다시 올리기'의 확인을 마친다.
