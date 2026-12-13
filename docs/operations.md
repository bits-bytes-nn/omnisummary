# 운영 가이드

혼자 OmniSummary를 운영할 때 매일 확인할 것, 알림을 받았을 때 할 일, 문제가 생긴 날을 되살리는 방법을 모았다. 설계 이유는
[design.md](./design.md), 설치와 배포는 [README](../README.ko.md)를 본다.

아래 명령은 `research` 프로필 계정과 ap-northeast-2 기준이다. 다른 계정이면 `--profile`과 `--region`을 바꾼다. 셸이 다른 계정의
`AWS_PROFILE`·`AWS_REGION`을 물려받을 수 있으니 AWS CLI에는 항상 둘을 직접 적는다(zsh는 `P="--profile ..."`처럼 변수에 담은
옵션을 단어로 나누지 않는다).

## 하루의 흐름

| 시각(KST) | 일 | 어디서 |
|-----------|----|--------|
| 18:30 | X와 YouTube 자막을 모아 S3에 올린다 | 로컬 cron(`scripts/sync_all_to_s3.sh`) |
| 19:00 | 수집, 랭킹, 다이제스트 작성, 스냅샷 저장 | digest Lambda |
| 19:0x | 만화를 그리고 Threads에 첫 글과 답글 5개를 올린다 | visual Lambda |
| 06:30 | 투자판의 X와 YouTube 자막을 모아 S3(`omnisummary/invest/`)에 올린다 | 로컬 cron(`OMNISUMMARY_EDITION=invest scripts/sync_all_to_s3.sh`) |
| 07:00 | 투자판: 수집, 랭킹, 다이제스트 작성, 스냅샷 저장, 만화와 게시 | invest-digest, invest-visual Lambda |
| 금 13:00 | 주간 AWS AI/ML판: 지난 한 주의 AWS What's New 수집, 랭킹, 공식 문서로 서울 리전·한국어 지원 확인, "☁️ AWS AI/ML 새소식" 제목의 뉴스 글만 게시(최대 5건) | aws-digest, aws-visual Lambda |
| 매주 | Threads 토큰을 갱신해 SSM에 쓴다 | threads-refresh Lambda |

정상인 날에는 알림이 오지 않는다. 확인하고 싶으면 그날 게시물을 읽는다. 로컬에서 `main.py`를 돌렸다면 종료 코드를
본다. 수집 0건, 다이제스트 없음, 게시 실패나 미완료면 1이다(로컬에는 알림이 없다).

```bash
uv run python recall_cli.py digest            # 오늘 저장된 리드와 기사(JSON). 게시 여부는 Threads에서 본다
uv run python recall_cli.py digest 2026-10-28 # 특정 날짜
OMNISUMMARY_EDITION=invest uv run python recall_cli.py digest   # 투자판
```

투자판 게시는 `config/invest.yaml`의 `pipeline.enable_threads_post`로 켜고 끈다(11-01부터 켜져 있다). 새 판을 처음 켤 때는
며칠 꺼 두고 저장된 다이제스트를 위 명령으로 읽은 뒤 켠다. 바꾼 뒤에는 이미지를 다시 빌드하고 배포해야 반영된다. 투자판 알림 제목에는 `dev/invest`가 붙고, 재게시
명령은 `omnisummary-dev-invest-visual`을 가리킨다.

켠 뒤 확인한다.

1. 배포한 이미지가 켠 설정으로 빌드됐는지 본다. `grep -n enable_threads_post config/invest.yaml`이 `true`이고, 그 체크아웃에서 빌드한 이미지 digest로 배포했어야 한다.
2. 다음 07:00 실행 뒤 비주얼 Lambda 로그에 게시 줄이 있는지 본다. `Threads posting is disabled; nothing to publish for <날짜>`가 보이면 꺼진 설정이 배포된 것이다.

```bash
aws logs filter-log-events --profile research --region ap-northeast-2 --log-group-name /aws/lambda/omnisummary-dev-invest-visual \
  --filter-pattern '"Daily visual posted for <날짜>"' --query 'events[].message' --output text
```

3. Threads 앱에서 그날 투자판 첫 글(만화, 리드, 나머지 기사 제목, 고지 문구)과 답글이 모두 올라왔는지 본다.

주간 AWS AI/ML판(`config/aws.yaml`, `OMNISUMMARY_EDITION=aws`)은 금요일 13:00 KST에 지난 금요일 실행 뒤의 AWS What's New 공지를
`collectors.aws_whats_new.include_tags`의 태그로 걸러 읽는다. 에디터가 쓰기 전에 후보마다 AWS Knowledge MCP 서버의 리전별 제공
현황, 서울 리전 Bedrock 모델 목록, 한국어 지원 문서 조각을 붙이고(`pipeline.availability`), 에디터가 그 사실을 본문에 녹여 서울 리전 제공 여부를 쓴다. 한국어 지원은 발표된 기능이 텍스트·음성·문서를
다룰 때만 쓴다. 조회가 실패하면 그 사실이 '이번 실행에서 읽지 못했다'로 적히고 Source Health 알림에 `availability` 소스가 DEGRADED로 온다(전부 실패하면 발표문만으로 쓴다). 만화는
그리지 않으므로(`pipeline.enable_comic: false`) 글만 올라가도 TEXT-ONLY 알림이 오지 않는다. 빈 다이제스트 알람이 무엇을 잡고 무엇을 못 잡는지는 아래
[CloudWatch 알람](#cloudwatch-알람) 표의 `AwsEmptyDigestAlarm` 행을 본다. 확인은 투자판과 같다(`OMNISUMMARY_EDITION=aws uv run python recall_cli.py digest <금요일 날짜>`, 비주얼 Lambda
`omnisummary-dev-aws-visual`의 게시 줄). 태그 이름은 What's New 페이지의 JSON(`aws.amazon.com/api/dirs/items/search`)에서
`tags[].id`의 `whats-new-v2#` 뒤 부분이다.

## 알림을 받았을 때

알림 메일 제목에는 프로젝트, 스테이지, 이벤트, 상태가 들어가고, 본문 끝의 correlation id로 그 실행의 로그를 찾을 수 있다.
로그 그룹은 알림마다 다르다: Source Health, Ranking Health, Grounding은 다이제스트 Lambda(`omnisummary-dev-digest`,
투자판 `omnisummary-dev-invest-digest`, 주간 AWS판 `omnisummary-dev-aws-digest`), Threads Delivery는 비주얼 Lambda(`omnisummary-dev-visual`,
`-invest-visual`, `-aws-visual`)다. 알림 제목의 `dev/invest`, `dev/aws`가 판을 알려 준다. 아래 예의 그룹 이름을 바꿔 쓴다.

```bash
aws logs filter-log-events --profile research --region ap-northeast-2 --log-group-name /aws/lambda/omnisummary-dev-visual \
  --filter-pattern '"<correlation id>"' --query 'events[].message' --output text
```

### Source Health

메일은 바뀐 것이 있을 때만 온다(`domain/alerting.py`). 소스가 새로 나빠졌을 때, 나쁜 상태의 종류가 바뀌었을 때, 실패한 소스의
오류 내용이 바뀌었을 때, 회복했을 때(제목 끝이 `OK`)다. 같은 실패가 이어지는 날은 로그에만 남고, 7일에 한 번 `Source Health reminder`
메일이 이어지는 실패를 모아 보낸다. 마지막 상태는 판마다 상태 버킷의 `alert_state.json`에 있고, 지우면 다음 실행이 지금 나쁜 소스를
모두 새것으로 보고 한 번 메일을 보낸다. 상태는 메일이 나간 뒤에만 저장되므로, SNS 게시가 실패한 변화는 다음 실행에서 다시 온다.
설정에서 뺀 소스는 다음 실행에서 상태에서 지워진다. 이 규칙을 정한 근거는 [결정 기록](decisions.md#2026-12-13-알림은-상태가-바뀔-때만)에 있다.

| 상태 | 뜻 | 할 일 |
|------|----|-------|
| `FAILED` | 소스가 아예 실패했다 | 보고서의 오류를 본다. 같은 소스가 이틀 연속 실패하면 일시적인 장애가 아니다. 알림 제목에 실패한 소스 이름이 붙으니, 매일 오는 소스 말고 새 이름이 보이면 바로 본다. 원인이 바깥에 있으면 그것을 고치고, 소스가 사라졌으면 끌지 운영자가 정한다 |
| `FAILED` + `pay-as-you-go limit` | Tavily 종량제 한도에 걸려 웹 검색, RSS 본문 보강, 근거 시사점 검색이 모두 멈췄다 | Tavily 대시보드에서 한도를 올린다. 로컬 평가와 운영이 같은 키와 한도를 쓰므로(운영자 결정, 11-24), 평가를 많이 돌린 날에는 다음 실행 전에 남은 한도를 본다. OpenAI 지출 한도도 같다 |
| `STALE` | X나 YouTube 적재 파일이 12시간보다 오래됐다(그날 18:30 동기화, 투자판은 06:30 동기화가 실패했거나 돌지 않았다). 그 동기화의 일부 실패도 상세에 함께 적힌다 | Mac이 그 시각에 깨어 있었는지(잠든 사이의 cron은 실행되지 않는다), Docker Desktop과 `rsshub` 컨테이너가 떠 있었는지, cron 로그(`logs/sync.log`)를 본다. 하루 건너뛴 것은 다음 정상 동기화가 다시 읽어 와 복구된다(이틀 연속이면 앞날은 잃는다) |
| `DEGRADED` | 입력의 일부만 응답했다 | 보고서의 상세를 본다. X라면 쿠키 만료가 흔한 원인이다. README의 'RSSHub로 X 읽기' 절에 따라 쿠키를 새로 받아 컨테이너를 다시 만들고, 아래 'X 쿠키를 갱신한 뒤'로 확인한다 |
| `EMPTY` | 꼭 있어야 하는 소스가 0건이다 | 피드 주소나 API 키를 확인한다 |

### X 쿠키를 갱신한 뒤

1. 설정의 계정 하나로 RSSHub 경로가 항목을 돌려주는지 본다. 빈 채널(`<item>`이 0개)이면 쿠키가 아직 맞지 않는다.

```bash
curl -s http://localhost:1200/twitter/user/<collectors.rsshub.accounts의 계정> | grep -c '<item>'   # 0보다 커야 한다
```

2. 동기화를 한 번 돌리고 적재 파일이 새로 올라갔는지 본다. 키는 `aws.s3_prefix` 아래의 `omnisummary/rsshub_items.json`(투자판은 `omnisummary/invest/rsshub_items.json`)이고 버킷은 `aws.state_bucket_name`(비어 있으면 `omnisummary-dev-state`)이다.

```bash
./scripts/sync_all_to_s3.sh
aws s3api head-object --profile research --region ap-northeast-2 --bucket <상태 버킷> --key omnisummary/rsshub_items.json \
  --query LastModified --output text   # 방금 실행한 시각이어야 한다
tail -1 digest_state/last_park_sync_rsshub.txt   # 정상 동기화로 기록된 시작·업로드 시각(투자판은 digest_state/invest/)
```

`last_park_sync_rsshub.txt`에 새 줄이 없으면 그 동기화는 실패율이나 빈 응답률 임계를 넘은 비정상 동기화다. 쿠키와 계정 목록을 다시 본다.

### Ranking Health

랭킹 배치 하나가 재시도까지 실패해 후보 일부가 빠진 채 다이제스트가 나갔다는 뜻이다. 게시물 자체는 정상이다. 메일은 채점된 후보가
`pipeline.ranking_alert_min_coverage`(기본 80%)보다 적을 때만 오고, 그 위의 손실은 로그에만 남는다([결정 기록](decisions.md#2026-12-13-알림은-상태가-바뀔-때만)). 다이제스트 로그의 `returned no valid rankings (stop reason …)`가
원인(`refusal`, `max_tokens` 등)을 남긴다. 같은 경고가 며칠 이어지거나 원인이 스로틀·권한이면 Bedrock을 본다.


### Grounding

`the grounding check did not run; the digest shipped unchecked`: 근거 검사가 실패했거나 그 결과를 적용할 수 없어 그날
다이제스트가 검사 없이 나갔다. 게시물은 정상이다. 다이제스트 로그에서 `Grounding check failed`의 원인(Bedrock 오류,
파싱 실패)을 본다. 며칠 이어지면 모델이나 권한을 본다.
### Threads Delivery

`Detail`에 할 일이 적혀 있고, 아무것도 게시되지 않은 날에는 날짜를 채운 실행 명령도 함께 온다. `Root post`는 첫 글 id, `Standalone posts`는 답글인데 별도 게시물로 올라간 글의 id다.

| Detail | 뜻 | 할 일 |
|--------|----|-------|
| `published TEXT-ONLY` | 만화 없이 글만 올라갔다. 괄호 안에 원인이 붙는다 | 원인을 고친다. `organization_spend_limit_exceeded`면 platform.openai.com의 Organization > Limits에서 지출 한도를 올린다(조직 단위라 다른 판의 다음 실행도 막힌다). 키가 없으면 SSM, 시간 초과면 로그를 본다. 만화까지 다시 올리려면 Threads 앱에서 그날 글을 지운 뒤 비주얼 Lambda에 `{"digest_date": "YYYY-MM-DD", "force_republish": true}`를 넘긴다(만화를 새로 그리므로 이미지 비용이 다시 들고 그림도 달라진다). 지우지 않고 다시 올리면 그날 글이 둘이 된다. 편집기가 일부러 그리지 않은 날(`intentional`)은 고칠 것이 없다 |
| `reply chain incomplete` | 첫 글은 있고 답글 일부가 빠졌다 | Threads 앱에서 그날 첫 글과 그 답글을 지운 뒤 알림의 `force_republish: true` 명령으로 저장된 다이제스트를 다시 올린다. 지우지 않고 다시 올리면 그날 글이 둘이 된다 |
| `Standalone posts` 항목이 있다 | 답글이 첫 글 아래가 아니라 별도 게시물로 올라갔다 | 첫 글을 지워도 이 게시물은 남으니 함께 지운 뒤 다시 올린다 |
| `the root is live but no story reply landed under it` | 첫 글만 올라갔다(답글이 실패했거나 별도 게시물로 올라갔다) | 첫 글(과 별도 게시물)을 지운 뒤 알림의 `force_republish: true` 명령을 실행한다. 지우지 않고 다시 올리면 첫 글이 둘이 된다 |
| `the root MAY be live` | 첫 글 게시 요청이 오류로 끝났지만 실제로 올라갔는지 알 수 없다 | Threads 앱에서 그날 첫 글이 있는지 본다. **없을 때만** 알림에 적힌 명령(`force_republish: true`)을 실행한다 |
| `the stored digest has NO stories` | 저장된 다이제스트에 기사가 없어 아무것도 올리지 않았다 | 다시 게시해도 같으니, 알림에 적힌 `main.py --date … --force-republish`로 새로 만든다 |
| `could NOT be confirmed as recorded` | 게시는 됐는데 게시 기록(원장)에 그날이 남았는지 확인하지 못했다 | 올라간 글이 남아 있는 동안은 그날을 다시 올리지도, 다시 돌리지도 않는다. 기록이 없으면 막을 장치가 없어 같은 글이 한 번 더 올라간다. 같은 실행의 다른 알림이 지우고 다시 올리라고 하면, 지운 뒤에는 다시 올려도 된다. 다음 날부터는 영향이 없다 |
| `NOT published` | 아무것도 올라가지 않았다 | 알림에 적힌 명령을 실행한다. 게시 기록이 남아 있는 날이면 `force_republish: true`가 든 명령이 오니, 앱에서 첫 글이 없음을 확인한 뒤 실행한다 |

### 비용 알림

`aws.monthly_budget_usd`가 0보다 크면 스택이 `Project` 태그 기준 월 예산(실제 80%, 예측 100%)과 비용 이상 탐지(하루 예산만큼의 이상)를 만들고 알림 주소로 메일을 보낸다. 로컬 실행(리서치, 평가, 판정)은 `<stage>-local` 추론 프로파일로 청구돼 Cost Explorer에서 `Stage` 태그로 운영과 나뉜다. 모델을 바꾸거나 프로파일을 새로 만들 때는 `scripts/put_inference_profiles.py`를 다시 실행한다. 확인: Cost Explorer에서 태그 `Stage`로 묶어 `dev`와 `dev-local`이 따로 보이는지 본다.

### CloudWatch 알람

알람은 18개다. Lambda 7개(판마다 digest와 visual, 그리고 threads-refresh)마다 Errors와 Timeout 하나씩, 판마다 빈 다이제스트 알람 하나, DLQ 알람 하나다.

| 알람 | 뜻 | 할 일 |
|------|----|-------|
| `DigestErrorsAlarm`, `VisualErrorsAlarm`, `InvestDigestErrorsAlarm`, `InvestVisualErrorsAlarm`, `AwsDigestErrorsAlarm`, `AwsVisualErrorsAlarm`, `ThreadsRefreshErrorsAlarm` | 그 Lambda가 예외로 끝났다 | 로그 그룹 `/aws/lambda/omnisummary-dev-digest`, `-visual`, `-invest-digest`, `-invest-visual`, `-aws-digest`, `-aws-visual`, `-threads-refresh`를 본다 |
| 같은 이름의 `…TimeoutAlarm` | 실행 시간이 타임아웃의 90%에 닿았다 | 어느 단계가 느렸는지 로그를 본다 |
| `EmptyDigestAlarm` / `InvestEmptyDigestAlarm` | 하루 동안 게시할 기사가 0건이었거나 다이제스트가 돌지 않았다 | 해당 판의 digest Lambda 로그를 본다 |
| `AwsEmptyDigestAlarm` | 지난 7일 중 실행이 게시할 기사 0건으로 끝난 날이 있다 | `omnisummary-dev-aws-digest` 로그를 본다. 주간 판은 데이터가 없는 날을 위반으로 세지 않으므로, 쉬는 6일과 첫 실행 전에는 울리지 않는다. 그 대신 실행 자체가 빠진 주는 이 알람이 아니라 Lambda 오류 알람과 로그로만 보인다 |
| `AsyncDLQAlarm` | 실패한 digest·visual 실행이 DLQ에 쌓였다 | 아래 "그날을 다시 올리기"를 따른다 |


## 그날을 다시 올리기

먼저 Threads 앱에서 그날 첫 글이 정말 없는지 확인한다. 일부만 올라간 첫 글이 있으면 먼저 지운다. 지우지 않고 다시 올리면 첫 글이 둘이 된다.

**저장된 스냅샷으로 다시 게시한다(권장).** 다이제스트는 이미 만들어져 저장돼 있으니 visual Lambda만 다시 부른다. 같은
글과 같은 기사가 나가고, 만화는 새로 그린다. Threads Delivery 알림에 날짜와 프로필이 채워진 이 명령이 오니 그대로 실행한다.

```bash
aws lambda invoke --profile research --region ap-northeast-2 --function-name omnisummary-dev-visual --invocation-type Event \
  --cli-binary-format raw-in-base64-out --payload '{"digest_date": "2026-10-28"}' /dev/null
```

게시 기록에 그날이 남아 있으면(`the root MAY be live`였던 날) 이 호출은 건너뛴다. 앱에서 첫 글이 없음을 확인한 뒤에만
`"force_republish": true`를 더해 다시 부른다.

```bash
aws lambda invoke --profile research --region ap-northeast-2 --function-name omnisummary-dev-visual --invocation-type Event \
  --cli-binary-format raw-in-base64-out --payload '{"digest_date": "2026-10-28", "force_republish": true}' /dev/null
```

다시 올린 뒤 확인한다. 둘 다 맞아야 끝난 것이다.

1. 비주얼 Lambda 로그에 그날의 게시 줄이 있다. `Daily visual skipped for <날짜>`가 보이면 게시 기록 때문에 건너뛴 것이다.

```bash
aws logs filter-log-events --profile research --region ap-northeast-2 --log-group-name /aws/lambda/omnisummary-dev-visual \
  --filter-pattern '"Daily visual posted for 2026-10-28"' --query 'events[].message' --output text
```

2. Threads 앱에서 그날 첫 글 하나와 그 아래 기사 답글이 모두(보통 5개) 달려 있고, 별도 게시물로 올라간 답글이 없다. Threads Delivery 알림이 다시 오지 않았는지도 본다.

`main.py --date <날짜> --force-republish`는 다시 수집하고 새로 쓰므로 그날 게시된 것과 다른 다이제스트가 나가고, 저장된
기록도 그것으로 바뀐다. 저장된 스냅샷이 없거나 기사가 0건일 때만 쓴다.

DLQ에 쌓인 메시지는 다시 올리고 위 확인을 마친 뒤에만 지운다. digest Lambda 메시지를 다시 넣으면 그 메시지가 실행됐던 날짜의 다이제스트를 다시 만든다(이벤트의 `time`을 읽는다). 그날 비주얼 Lambda가 아직 게시 중이면 새로 만든 스냅샷이 그날의 기록을 덮어써서, 게시된 글과 회상·재게시 기준이 달라진다. 저장된 다이제스트가 있고 게시만 실패했다면 digest 메시지를 다시 넣지 말고 비주얼 Lambda에 `{"digest_date": "YYYY-MM-DD"}`를 넘겨 저장된 것을 게시한다.

DLQ는 세 판이 함께 쓴다. 큐를 통째로 비우지 말고, 메시지마다 `functionArn`과 `requestPayload`로 어느 Lambda의 어느 날짜인지
확인한 뒤 다시 올리고 확인까지 마친 메시지만 수신 핸들로 지운다. 수신한 메시지는 `--visibility-timeout` 동안만 핸들이 유효하다.

```bash
Q=$(aws sqs get-queue-url --profile research --region ap-northeast-2 --queue-name omnisummary-dev-async-dlq --query QueueUrl --output text)
aws sqs receive-message --profile research --region ap-northeast-2 --queue-url "$Q" --max-number-of-messages 10 \
  --visibility-timeout 900 --output json \
  | jq -r '.Messages[] | (.Body | fromjson) as $b | [.ReceiptHandle, $b.requestContext.functionArn, ($b.requestPayload | tostring)] | @tsv'
aws sqs delete-message --profile research --region ap-northeast-2 --queue-url "$Q" --receipt-handle '<위에서 확인한 핸들>'
```

## 배포

`scripts/release.sh`는 origin/main에 올라가 CI를 통과한 HEAD만 배포한다. 이미지를 빌드한 뒤 올리기 전에 CI의 docker 작업과 같은
가져오기·설정 검사(`python -m entrypoints.image_check`)를 그 이미지로 다시 돌린다(`config/<판>.yaml`이 있는 판마다). CI가 보는 이미지에는 운영자 설정이 없기
때문이다. CDK 배포는 승인을 묻지 않는다(`--require-approval never`, 운영자가 TTY 없는 셸에서 배포한다). 배포가 끝나면 스테이지의 이미지 Lambda가 모두 방금 올린
digest로 돌고(`ResolvedImageUri`), `State`가 `Active`, `LastUpdateStatus`가 `Successful`인지 읽기만 해서 확인하고, 하나라도 다르면
실패로 끝난다.

되돌리기는 보통 되돌리는 커밋을 main에 올리고 CI를 거쳐 다시 `release.sh`를 돌린다. 급하면 이전 이미지로 바로 되돌린다.
ECR은 이미지를 60개까지(`latest` 포함) 남긴다. 배포마다 Lambda 이미지와 리서치 Runtime 이미지(`research-<커밋>`) 두 개가 올라가므로 최근 배포 30번까지 되돌릴 수 있다. 태그는 다시 빌드하면 옮겨질 수 있으니 digest로 고른다.

1. 이전 이미지의 digest를 찾는다: `aws ecr describe-images --profile <aws.profile> --region <aws.region> --repository-name <project>-<stage>-agent --query 'sort_by(imageDetails,&imagePushedAt)[].[imageTags[0],imageDigest]' --output text`
2. 그 이미지의 커밋을 체크아웃한다(`git checkout <커밋>`). 스택과 설정이 지금 checkout에서 합성되므로, 다른 커밋에서 배포하면
   옛 이미지 주위에 새 스택이 놓인다. `config/*.yaml`(AI판, 투자판, AWS판)은 git 밖이라 그대로 남으니, 그 커밋의 코드에
   없는 키, 곧 그 커밋의 `shared/config.py`에 없는 키를 잠시 빼야(예: #86이나 #87로 가면 `implication_label`, 그 이전으로 가면
   `evidence_remarks`도) 합성이 통과한다(`extra="forbid"`).
   배포 뒤 되살린다. 확인: `uv run python -c "from shared import Config; Config.load()"`(투자판은 `OMNISUMMARY_EDITION=invest`).
3. `release.sh`의 cdk 단계와 같이 배포한다:
   `eval "$(aws configure export-credentials --profile <aws.profile> --format env)"; unset AWS_PROFILE; export AWS_REGION=<aws.region>`
   뒤에 `DIGEST_IMAGE_REF=<digest> RESEARCH_IMAGE_REF=<research- 태그 이미지의 digest> npx cdk deploy --all -a "uv run python scripts/deploy.py" --require-approval never`.
4. main을 고칠 때까지 `release.sh`를 돌리지 않는다.

배포가 실패해 스택이 `UPDATE_ROLLBACK_FAILED`에 멈추면(되돌리던 리소스가 아직 바뀌는 중이었을 때), 그 리소스가 안정 상태(예: AgentCore Memory `ACTIVE`)가 되기를 기다린 뒤 `aws cloudformation continue-update-rollback --stack-name <스택> --profile research --region ap-northeast-2`로 되돌리기를 마치고 원인을 고쳐 다시 배포한다.

옛 이미지에는 그때의 운영 설정(`config/*.yaml`, 게시 여부와 소스 목록)이 함께 들어 있다. 그때의 설정을 다시 보려면 그 이미지에서 꺼낸다: `docker run --rm --entrypoint cat <ECR>@<digest> config/invest.yaml`(먼저 `aws ecr get-login-password … | docker login …`). 되돌리면 그 설정으로 돈다. 11-24
배포(#94) 이전 이미지는 스토리의 `evidence` 칸을 모르므로, 그 뒤에 저장된 날을 옛 이미지로 다시 게시하면 근거 문장 없이 "내 생각:
{의견}"만 나간다. 11-24 배포(#94)부터 11-29 배포(#96) 전까지의 이미지는 라벨을 근거 문장 뒤에 붙여 "{근거} 내 생각: {의견}"으로 낸다.

기반 이미지는 `Dockerfile`의 `BASE_IMAGE`와 `.github/workflows/ci.yml`의 `build-args`에 같은 digest로 고정돼 있다. Dependabot은
ARG로 지정한 이미지를 갱신하지 않으므로, ECR 스캔(`aws ecr describe-image-scan-findings`)에 HIGH가 쌓이면
`docker pull public.ecr.aws/docker/library/python:3.12-slim`으로 새 digest를 받아 두 곳을 함께 바꾼다. 그 사이의 OS 보안 패치는
빌드 때 `apt-get upgrade`가 받는다.

### 스택 사이 참조

애플리케이션 스택과 리서치 스택은 기반 스택(`omnisummary-dev-foundation`)의 리소스를 이름(`shared/naming.py`)과 기반 스택이
올린 SSM 파라미터(`/<project>/<stage>/infra/role/<판>`, `role/token-refresh`, `memory-id`)로 찾는다. CloudFormation export는 쓰지 않는다.
다른 스택이 가져다 쓰는 export는 바꾸거나 지울 수 없어서, 기반 스택을 고치는 배포가 막힌다. 파라미터 값은 배포할 때 읽히므로
역할을 다시 만들었으면 기반 스택을 먼저 배포한다(`release.sh`는 의존 순서대로 배포한다).

새 참조도 export로 만들지 않는다(`tests/test_infrastructure.py`가 `Fn::ImportValue`를 막는다). 2026-12에 export 13개를 두 번에
나눠 뗐다. 1단계는 소비 스택을 이름과 파라미터로 바꾸면서 기반 스택이 `export_value`로 export를 유지했다. 그 뒤 export마다
가져다 쓰는 스택이 없는지 확인하고, 2단계에서 export를 지웠다. 확인 명령은 다음과 같다(가져다 쓰는 스택이 없으면
`list-imports`가 오류를 내고 `0`이 찍힌다).
`for e in $(aws cloudformation list-exports --profile research --region ap-northeast-2 --query "Exports[?ExportingStackId!=null && contains(ExportingStackId, 'omnisummary-dev-foundation')].Name" --output text); do echo "$e $(aws cloudformation list-imports --export-name "$e" --profile research --region ap-northeast-2 --query 'length(Imports)' --output text 2>/dev/null || echo 0)"; done`

2단계(#117) 이전 커밋으로 되돌릴 때는 `release.sh`의 cdk 단계처럼 `--all`로 배포한다. 기반 스택이 먼저 export를 다시 만들어야
옛 소비 스택이 그것을 가져다 쓸 수 있다.

그렇게 되돌린 뒤 다시 main으로 올릴 때는 순서가 반대다. 옛 소비 스택이 export를 가져다 쓰는 동안 기반 스택은 export를 지울 수
없으니, 먼저 소비 스택만 새 코드로 배포해 가져다 쓰기를 끊고 그다음 전체를 배포한다. 3단계의 자격증명과 `DIGEST_IMAGE_REF`,
`RESEARCH_IMAGE_REF`를 그대로 두고:
`npx cdk deploy omnisummary-dev-application omnisummary-dev-research --exclusively -a "uv run python scripts/deploy.py" --require-approval never`
뒤에 `release.sh`(또는 같은 명령을 `--all`로).

## 딥 리서치 Runtime

딥 리서치는 `omnisummary-dev-research` 스택의 AgentCore Runtime에서 돈다. 호출자(OpenClaw 스킬, 터미널)는 저장소 `.env`의 다섯 값으로
토큰을 받아 부른다. AWS 자격증명이나 SSO 로그인은 필요 없다.

| `.env` 키 | 값 |
|------|----|
| `OMNISUMMARY_RESEARCH_RUNTIME_ARN` | 스택 출력 `ResearchRuntimeArn` |
| `OMNISUMMARY_RESEARCH_TOKEN_URL` | 스택 출력 `ResearchTokenUrl` |
| `OMNISUMMARY_RESEARCH_CLIENT_ID` | 스택 출력 `ResearchClientId` |
| `OMNISUMMARY_RESEARCH_SCOPE` | 스택 출력 `ResearchScope` |
| `OMNISUMMARY_RESEARCH_CLIENT_SECRET` | 앱 클라이언트 시크릿(아래 명령으로 읽는다. 출력하지 말고 `.env`에 바로 쓴다) |

```bash
S=omnisummary-dev-research
aws cloudformation describe-stacks --profile research --region ap-northeast-2 --stack-name $S --query 'Stacks[0].Outputs' --output table
# The secret goes straight into .env, never to the screen (replaces an existing line).
SECRET=$(aws cognito-idp describe-user-pool-client --profile research --region ap-northeast-2 \
  --user-pool-id <ResearchUserPoolId> --client-id <ResearchClientId> --query 'UserPoolClient.ClientSecret' --output text)
grep -v '^OMNISUMMARY_RESEARCH_CLIENT_SECRET=' .env > .env.new && echo "OMNISUMMARY_RESEARCH_CLIENT_SECRET=$SECRET" >> .env.new \
  && mv .env.new .env && chmod 600 .env; unset SECRET
```

확인: `uv run python research_cli.py "<짧은 주제>"`가 `status: succeeded`로 끝나고, Runtime 로그 그룹
`/aws/bedrock-agentcore/runtimes/<runtime id>-DEFAULT`에 그 실행이 남는다. 리포트 사본은 상태 버킷
`omnisummary/digest_state/research/`(투자판은 `omnisummary/invest/digest_state/research/`)에 있다.

- **비용:** 실행 한 번의 Bedrock 비용(약 $1~2)에 Runtime이 실행 중인 몇 분의 vCPU·메모리 과금이 붙는다. 실행하지 않을 때는 과금되지 않는다.
- **시크릿 교체:** `aws cognito-idp add-user-pool-client-secret`(사용자 풀 id, 클라이언트 id)로 새 시크릿을 더하고, 응답의 새 값을 출력하지 말고 `.env`에 바로 쓴 뒤 한 번 실행해 확인한다. 그다음 `list-user-pool-client-secrets`로 옛 시크릿 id를 찾아 `delete-user-pool-client-secret`으로 지운다. 클라이언트 id는 그대로라 배포할 필요가 없다.
- **실패 모양:** 다섯 값이 없으면 `not configured: …`, 토큰이 거부되면 `token request answered 400 … invalid_client`, Runtime이 요청 단계에서 거부하면(400, 401, 402, 403, 404, 413, 429) `invocation answered 4xx <X-Amzn-Bedrock-AgentCore-Runtime-Error>`가 `error`에 실린다. 424(에이전트가 멈추거나 죽음), 408과 5xx는 실행이 시작된 뒤일 수 있어 아래 '답이 없을 때'와 같이 다룬다. 모두 종료 코드 1이다. Runtime 안의 실패(Bedrock 권한, Tavily 키)는 로컬 실행과 같은 JSON으로 온다.
- **시간 상한:** 실행 한 번은 `agent.research_max_seconds`(780초)에서 멈춘다. Runtime이 동기 요청을 15분에 끊기 때문이다. Threads 스레드는 그 상한까지 `THREADS_PUBLISH_BUDGET_SEC`(390초)가 남아 있을 때만 게시를 시작하고, 아니면 게시하지 않았다고 `warnings`에 적는다. 클라이언트는 14분 30초까지 기다린다.
- **답이 없을 때:** 요청을 보냈는데 결과 없이 끝나면(시간 초과, 연결 끊김, 424·408·5xx) `error`가 "Runtime에서 아직 끝나는 중일 수 있다"고 말하고, 리포트가 남을 S3 위치를 알려 준다. `--publish threads`였다면 스레드가 아직 올라갈 수 있으니 Threads 계정을 먼저 보고, 다시 실행하거나 `--local`로 돌리지 않는다. 다시 돌리면 같은 스레드가 두 번 올라간다.
- **급할 때:** Runtime이 죽었으면(`not configured`, 토큰 거부, 요청 단계의 4xx처럼 실행 전에 실패했을 때만. 424·408·5xx나 답 없음 뒤의 `--publish threads` 실행은 이미 게시했을 수 있으니 다시 돌리지 않는다) `--local`로 같은 실행을 로컬 AWS 프로필로 돌린다(SSO 로그인이 필요하다).

## 자주 하는 점검

| 무엇을 | 명령 |
|--------|------|
| 비밀값이 모두 들어 있는지 | `uv run python scripts/put_secrets.py --verify` |
| X 수집기가 살아 있는지 | `curl -s http://localhost:1200/twitter/user/<설정의 X 계정> \| head` |
| 최근 정상 동기화 시각(시작, 업로드) | `cat digest_state/last_park_sync_rsshub.txt digest_state/last_park_sync_youtube.txt`(투자판은 `digest_state/invest/`) |
| 동기화 로그 | `tail -50 logs/sync.log`(README의 crontab이 쓰는 경로) |
| 추적 중인 트렌드 | `uv run python recall_cli.py trends` |
| 저장된 날의 만화 계획(그리지 않는다, Bedrock 비용이 든다) | `uv run python scripts/sample_visual_brief.py 2026-10-28 /tmp/vis` |
| 최근 비용(일별, Lambda별 또는 단계별) | `uv run python scripts/cost_report.py --days 7 [--by stage]` |
| 근거 시사점이 도는지(근거의 결과로 다시 쓴 수, 예산 초과, 실패, 시간 초과) | 아래 Logs Insights 쿼리(digest Lambda) |

```
filter @message like /Evidence rewrote|Evidence queries failed|Evidence implications failed|Evidence step timed out|Background evidence/
```

근거 시사점의 논문 검색(OpenAlex)은 키 없이 IP당 하루 공용 예산을 나눠 쓰고, 넘으면 429를 답한다. 검색이 실패하면 다이제스트 로그에
`Evidence searches failed: OpenAlex 429 x5`처럼 백엔드와 상태가 남는다. 무료 키(이메일 확인)는 `.env`의 `OPENALEX_API_KEY`에 두면
로컬에서 바로 쓰이고, Lambda는 SSM `openalex-api-key` 파라미터에서 읽는다(프로세스당 한 번). 값은 `uv run python scripts/put_secrets.py`로
넣는다. 확인: `uv run python scripts/put_secrets.py --verify`에서 `openalex-api-key`가 SecureString이고, 다음 실행 로그에 OpenAlex 429가 없다.

근거 시사점(`pipeline.evidence_remarks`)을 끄려면 `config/config.yaml`이나 `config/invest.yaml`에서 `false`로 바꾸고
`scripts/release.sh`로 배포한다. 설정이 이미지에 들어가므로 배포 전에는 반영되지 않는다. 끄면 에디터 예산의 유보(80자)도 함께
사라진다.

설정을 읽다가 `Extra inputs are not permitted`로 멈추면 코드에서 빠진 키가 운영 설정에 남은 것이다. 예전 모델 키(`ranking_model`,
`digest_model`, `trend_model`, `refine_model`, `pipeline.image_model`, `agent.model_id`)는 `models:`(`default`, `stages`, `image`)로
옮긴다. 확인: `uv run python -c "from shared import Config; Config.load()"`(판마다 `OMNISUMMARY_EDITION`).

## 하지 말 것

- 첫 글이 이미 올라간 날에 `--force-republish`를 쓰지 않는다.
- 배포된 계정에서 `FOUNDATION_ONLY=1`을 쓰지 않는다. 기반 스택만 합성되므로 `cdk deploy --all`이 Lambda와 Runtime 스택을 조용히 건너뛰고, 이미지 digest 고정 검사도 지나친다.
- `aws.state_bucket_name`은 스택이 만들고 보존하는 상태 버킷이다(버전 관리, 이전 버전 30일 보관). 이름을 바꾸면 새 버킷이 생기고 기존 버킷은 남으니, 바꿀 때는 `config.yaml`과 판마다의 `invest.yaml`, `aws.yaml`을 함께 바꾸고(deploy.py가 불일치를 거부한다) 배포한 뒤 `aws s3 sync`로 `omnisummary/` 접두사를 옮기고 객체 수를 확인한다. 로컬 동기화 사용자(`aws.s3_sync_user`)의 쓰기 권한은 스택이 새 버킷으로 옮긴다.
- SSM 비밀값 파라미터의 템플릿 속성(태그 포함)을 바꾸지 않는다. CloudFormation이 실제 비밀값을 자리표시자로 덮는다.
- `put_secrets.py --force`로 Threads 토큰을 덮어쓰지 않는다. Lambda가 갱신한 토큰이 오래된 로컬 값으로 돌아간다. 예외는 토큰이 무효가 된 때다(아래).

### Threads 토큰이 무효가 됐을 때

Threads Delivery 알림의 `Threads error`가 `code 190`(OAuthException)이면 토큰이 만료되거나 취소됐다. 다시 게시해도 같은 오류로
실패하니 먼저 토큰을 새로 받는다.

1. Meta 개발자 앱에서 Threads 계정을 다시 인증해 장기 토큰을 받는다(앱 설정의 권한 범위는 그대로).
2. 로컬 `.env`의 `THREADS_ACCESS_TOKEN`만 새 값으로 바꾼다(출력하지 않는다).
3. 그 키 하나만 덮어쓴다: `uv run python scripts/put_secrets.py --force --only threads-access-token`(먼저 `--dry-run`을 붙여
   바뀌는 키가 그것 하나인지 본다).
4. 확인: `uv run python scripts/put_secrets.py --verify`가 모두 SecureString이고, 알림에 적힌 재게시 명령을 실행한다.
