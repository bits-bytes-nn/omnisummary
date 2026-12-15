from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from botocore.exceptions import BotoCoreError, ClientError

from adapters.aws import S3_MISSING_OBJECT_CODES
from application.ports import StateReadError, StateStore
from shared.logger import logger

if TYPE_CHECKING:
    from shared.config import Config


class LocalStateStore(StateStore):
    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def read(self, key: str) -> str | None:
        path = self.base_dir / key
        if not path.exists():
            return None
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as e:
            raise StateReadError(f"Failed to read state '{path}': {e}") from e
        logger.debug("Read state from '%s' (%d chars)", path, len(content))
        return content

    def read_bytes(self, key: str) -> bytes | None:
        path = self.base_dir / key
        return path.read_bytes() if path.exists() else None

    def write(self, key: str, content: str) -> None:
        path = self.base_dir / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        logger.debug("Wrote state to '%s' (%d chars)", path, len(content))

    def write_bytes(self, key: str, data: bytes) -> None:
        path = self.base_dir / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        logger.debug("Wrote state to '%s' (%d bytes)", path, len(data))


class S3StateStore(StateStore):
    def __init__(self, boto_session: Any, bucket_name: str, prefix: str = "") -> None:
        self.s3 = boto_session.client("s3")
        self.bucket = bucket_name
        self.prefix = prefix.strip("/")

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}".lstrip("/")

    def read(self, key: str) -> str | None:
        data = self.read_bytes(key)
        if data is None:
            return None
        content = data.decode("utf-8")
        logger.debug("Read state from 's3://%s/%s' (%d chars)", self.bucket, self._key(key), len(content))
        return content

    def read_bytes(self, key: str) -> bytes | None:
        s3_key = self._key(key)
        try:
            response = self.s3.get_object(Bucket=self.bucket, Key=s3_key)
            return response["Body"].read()
        except ClientError as e:
            code = e.response["Error"].get("Code", "")
            if code in S3_MISSING_OBJECT_CODES:
                return None
            # NOT None: "the object isn't there" and "S3 wouldn't tell me" are different answers,
            # and returning None for the second one let the next write persist an empty ledger.
            logger.error("Failed to read 's3://%s/%s': %s", self.bucket, s3_key, e)
            raise StateReadError(f"Failed to read 's3://{self.bucket}/{s3_key}': {e}") from e
        except BotoCoreError as e:
            # Connection/timeout/streaming errors: just as unreadable, and every caller catches only
            # StateReadError.
            logger.error("Failed to read 's3://%s/%s': %s", self.bucket, s3_key, e)
            raise StateReadError(f"Failed to read 's3://{self.bucket}/{s3_key}': {e}") from e

    def write(self, key: str, content: str) -> None:
        s3_key = self._key(key)
        self.s3.put_object(Bucket=self.bucket, Key=s3_key, Body=content.encode("utf-8"))
        logger.debug("Wrote state to 's3://%s/%s' (%d chars)", self.bucket, s3_key, len(content))

    def write_bytes(self, key: str, data: bytes) -> None:
        s3_key = self._key(key)
        self.s3.put_object(Bucket=self.bucket, Key=s3_key, Body=data)
        logger.debug("Wrote state to 's3://%s/%s' (%d bytes)", self.bucket, s3_key, len(data))


def state_boto_session(config: Config | None):
    """A session for the state bucket (the S3 store, the hosted Threads images): ambient credentials, with the configured profile honoured only
    where it actually resolves.

    Gated on is_running_in_aws() this took the named-profile branch in any runtime that sets none of
    the Lambda/Batch/ECS variables the sniff looks for, where there is no ~/.aws/config, so every
    trends.json read and write failed on ProfileNotFound."""
    import boto3

    from adapters.aws import session as aws_session

    if config is None:
        return boto3.Session()
    return aws_session(config.aws)


def create_state_store(config: Config | None = None) -> StateStore:
    """Select the S3-backed store whenever a state bucket is configured (STATE_BUCKET env, else
    config.aws.state_bucket_name), else the local filesystem fallback. Shared by the pipeline and
    the deep-research agent so both read/write the same trends.json.

    Gated on the BUCKET, not on is_running_in_aws(): that platform sniff meant any non-Lambda
    caller carrying STATE_BUCKET (the agent runtime, a container, a local run against the real
    bucket) silently wrote trends.json to the local filesystem and lost every trend thread."""
    from adapters.aws import state_location
    from shared.constants import LocalPaths

    bucket, root = state_location(config)
    if bucket:
        return S3StateStore(
            state_boto_session(config), bucket, prefix=f"{root}/digest_state" if root else "digest_state"
        )
    local = Path(LocalPaths.DIGEST_STATE_DIR.value)
    # Each edition its own local state too: with no bucket, the editions shared one post ledger.
    return LocalStateStore(local / config.edition if config is not None and config.edition else local)
