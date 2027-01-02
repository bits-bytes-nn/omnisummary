#!/usr/bin/env bash
# Build, push and deploy the image of the pushed, CI-green HEAD of main. Usage: scripts/release.sh
# Refuses a dirty tree, an unpushed HEAD or a commit whose CI did not pass, so what runs in Lambda is a
# reviewed commit; the image carries that commit as a tag and a label. Needs the operator's local
# config/*.yaml and .env (they are baked in / read by deploy.py) and AWS credentials for the profile.
set -euo pipefail
cd "$(dirname "$0")/.."
# The account and region come from the config (aws.profile, aws.region), as for every other tool here: a shell's
# AWS_PROFILE is often the model-calling one and may be another account.
PROFILE="$(uv run python -c 'from shared import Config; print(Config.load().aws.profile)')"
REGION="$(uv run python -c 'from shared import Config; print(Config.load().aws.region)')"
[ -n "$PROFILE" ] || { echo "aws.profile is empty in config/config.yaml" >&2; exit 1; }

[ -z "$(git status --porcelain)" ] || { echo "Working tree is not clean" >&2; exit 1; }
git fetch -q origin main
SHA="$(git rev-parse HEAD)"
[ "$SHA" = "$(git rev-parse origin/main)" ] || { echo "HEAD is not origin/main" >&2; exit 1; }
# Ask about THIS clone's origin: in a fork, gh's default repository is often the parent, where the fork's commit
# has no CI run.
ORIGIN_URL="$(git remote get-url origin)"
ORIGIN_URL="${ORIGIN_URL%/}"
# [HOST/]OWNER/REPO from an https or ssh remote; the host is kept unless it is github.com (GitHub Enterprise).
ORIGIN_SLUG="$(printf '%s' "${ORIGIN_URL%.git}" | sed -E 's#^(https?://|ssh://)?([^@/]*@)?([^/:]+)(:[0-9]+/|[:/])(.+/[^/]+)$#\3/\5#; s#^github\.com/##')"
CI="$(gh run list -R "$ORIGIN_SLUG" --commit "$SHA" --workflow CI --json conclusion --jq '.[0].conclusion')"
[ "$CI" = "success" ] || { echo "CI for $SHA is '${CI:-missing}', not success" >&2; exit 1; }
# Shown, never a gate: an advisory published after the commit says nothing about this release's code.
AUDIT="$(gh run list -R "$ORIGIN_SLUG" --workflow audit.yml --branch main --limit 1 --json conclusion,createdAt \
  --jq '.[0] | "\(.conclusion) (\(.createdAt))"' 2>/dev/null || true)"
case "$AUDIT" in success*) ;; *) echo "WARNING: last dependency audit: ${AUDIT:-no run}; check its advisories" >&2 ;; esac

ACCOUNT="$(aws sts get-caller-identity --profile "$PROFILE" --query Account --output text)"
PROJECT_STAGE="$(uv run python -c 'from shared import Config; c=Config.load(); print(f"{c.aws.project_name}-{c.aws.stage}")')"
REPO="${PROJECT_STAGE}-agent"
ECR="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${REPO}"

aws ecr get-login-password --profile "$PROFILE" --region "$REGION" | docker login --username AWS --password-stdin "${ECR%%/*}"
docker build --platform linux/amd64 --provenance=false --target lambda --build-arg GIT_REVISION="$SHA" \
  -t "${ECR}:${SHA}" -t "${ECR}:latest" .
# The image that ships carries the operator's config, which CI never sees: the same import and config checks
# as the CI docker job, on this image, before anything is pushed.
check_image() {
  docker run --rm --network none --entrypoint python "${ECR}:${SHA}" -m entrypoints.image_check "$@"
}
check_image --all
docker push "${ECR}:${SHA}"
docker push "${ECR}:latest"
DIGEST_IMAGE_REF="$(aws ecr describe-images --profile "$PROFILE" --region "$REGION" --repository-name "$REPO" \
  --image-ids imageTag="$SHA" --query 'imageDetails[0].imageDigest' --output text)"
export DIGEST_IMAGE_REF
echo "Deploying ${SHA:0:12} as ${DIGEST_IMAGE_REF}"
# The deep-research Runtime image (the Dockerfile's `research` target): ARM64, the AgentCore Runtime's architecture,
# in the same repository under a research- tag. Checked before the push: the server and every edition's config
# import and load.
docker buildx build --platform linux/arm64 --provenance=false --load --target research \
  --build-arg GIT_REVISION="$SHA" -t "${ECR}:research-${SHA}" .
docker run --rm --network none --platform linux/arm64 --entrypoint python "${ECR}:research-${SHA}" -c \
  "import entrypoints.research_runtime; from shared import Config; from shared.config import local_editions; [Config.load(e) for e in (None, *local_editions())]"
docker push "${ECR}:research-${SHA}"
RESEARCH_IMAGE_REF="$(aws ecr describe-images --profile "$PROFILE" --region "$REGION" --repository-name "$REPO" \
  --image-ids imageTag="research-$SHA" --query 'imageDetails[0].imageDigest' --output text)"
export RESEARCH_IMAGE_REF
echo "Research Runtime image ${RESEARCH_IMAGE_REF}"
# The CDK CLI's SDK can fail to resolve an SSO profile the aws CLI still reads (near token expiry it drops the
# account silently), so cdk gets the credentials the aws CLI resolved for the profile. A failed export must abort
# (a bare eval of an empty string would not), and cdk must deploy to the account the image was pushed to.
(
  CREDS="$(aws configure export-credentials --profile "$PROFILE" --format env)"
  eval "$CREDS"
  unset AWS_PROFILE
  export AWS_REGION="$REGION"
  [ "$(aws sts get-caller-identity --query Account --output text)" = "$ACCOUNT" ] \
    || { echo "Exported credentials are not for account $ACCOUNT" >&2; exit 1; }
  npx cdk deploy --all -a "uv run python scripts/deploy.py" --require-approval never
)

# Read-only smoke check: every image function of the stage runs the image just pushed, and its update landed.
FUNCTIONS="$(aws lambda list-functions --profile "$PROFILE" --region "$REGION" --output text \
  --query "Functions[?starts_with(FunctionName, '${PROJECT_STAGE}-') && PackageType=='Image'].FunctionName")"
[ -n "$FUNCTIONS" ] || { echo "No ${PROJECT_STAGE}-* image functions found after deploy" >&2; exit 1; }
FAILED=0
for FN in $FUNCTIONS; do
  aws lambda wait function-updated-v2 --profile "$PROFILE" --region "$REGION" --function-name "$FN"
  read -r IMAGE STATE UPDATE <<<"$(aws lambda get-function --profile "$PROFILE" --region "$REGION" --function-name "$FN" \
    --query '[Code.ResolvedImageUri, Configuration.State, Configuration.LastUpdateStatus]' --output text)"
  if [ "${IMAGE##*@}" = "$DIGEST_IMAGE_REF" ] && [ "$STATE" = "Active" ] && [ "$UPDATE" = "Successful" ]; then
    echo "OK   $FN"
  else
    echo "FAIL $FN: image ${IMAGE##*@}, state $STATE, last update $UPDATE" >&2
    FAILED=1
  fi
done
# The research Runtime: READY and on the image just pushed.
RUNTIME_ARN="$(aws cloudformation describe-stacks --profile "$PROFILE" --region "$REGION" --stack-name "${PROJECT_STAGE}-research" \
  --query "Stacks[0].Outputs[?OutputKey=='ResearchRuntimeArn'].OutputValue" --output text)"
read -r RT_STATUS RT_IMAGE <<<"$(aws bedrock-agentcore-control get-agent-runtime --profile "$PROFILE" --region "$REGION" \
  --agent-runtime-id "${RUNTIME_ARN##*/}" \
  --query '[status, agentRuntimeArtifact.containerConfiguration.containerUri]' --output text)"
if [ "$RT_STATUS" = "READY" ] && [ "${RT_IMAGE##*@}" = "$RESEARCH_IMAGE_REF" ]; then
  echo "OK   ${RUNTIME_ARN##*/}"
else
  echo "FAIL research runtime: status $RT_STATUS, image ${RT_IMAGE##*@}" >&2
  FAILED=1
fi
[ "$FAILED" -eq 0 ] || { echo "Deployed functions do not all run ${DIGEST_IMAGE_REF}" >&2; exit 1; }
