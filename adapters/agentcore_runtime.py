"""The deep-research agent on Amazon Bedrock AgentCore Runtime, as its callers reach it: an OAuth 2.0
client-credentials token from the stack's Cognito app client, then one HTTPS invocation with that bearer
token. No AWS credentials or SSO are involved on the caller's side (an agent tool, a script or a terminal).

The five settings come from the environment (`.env` locally), written after a deploy from the research
stack's outputs and the app client's secret (docs/operations.md)."""

from __future__ import annotations

import os
import uuid
from typing import Any
from urllib.parse import quote

import httpx

RUNTIME_ARN_ENV = "OMNISUMMARY_RESEARCH_RUNTIME_ARN"
TOKEN_URL_ENV = "OMNISUMMARY_RESEARCH_TOKEN_URL"
CLIENT_ID_ENV = "OMNISUMMARY_RESEARCH_CLIENT_ID"
CLIENT_SECRET_ENV = "OMNISUMMARY_RESEARCH_CLIENT_SECRET"
SCOPE_ENV = "OMNISUMMARY_RESEARCH_SCOPE"

# AgentCore Runtime ends a synchronous request at 15 minutes (a fixed quota). The turn and token caps bound
# cost, not time; agent.research_max_seconds (13 minutes, its Threads publish included) bounds the run, and
# the client waits a little longer than that and still under the quota.
_INVOKE_TIMEOUT_SEC = 14 * 60 + 30
_TOKEN_TIMEOUT_SEC = 30


class RuntimeClientError(RuntimeError):
    """The Runtime could not be reached or did not answer with a research result."""


class RuntimeRunUnknownError(RuntimeClientError):
    """The invocation was sent but no result came back (a timeout, a dropped connection or a 5xx): the run may still
    be finishing on the Runtime, and with Threads publishing it may still post."""


def _settings() -> dict[str, str]:
    names = (RUNTIME_ARN_ENV, TOKEN_URL_ENV, CLIENT_ID_ENV, CLIENT_SECRET_ENV, SCOPE_ENV)
    values = {name: os.environ.get(name, "").strip() for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeClientError(f"not configured: {', '.join(missing)} (or run with --local)")
    return values


def _token(settings: dict[str, str]) -> str:
    try:
        response = httpx.post(
            settings[TOKEN_URL_ENV],
            data={"grant_type": "client_credentials", "scope": settings[SCOPE_ENV]},
            auth=(settings[CLIENT_ID_ENV], settings[CLIENT_SECRET_ENV]),
            timeout=_TOKEN_TIMEOUT_SEC,
        )
    except httpx.HTTPError as e:
        raise RuntimeClientError(f"token request failed: {type(e).__name__}") from e
    if response.status_code != 200:
        # The body of a failed token call names the error ("invalid_client"), never a secret.
        raise RuntimeClientError(f"token request answered {response.status_code}: {response.text[:200]}")
    token = response.json().get("access_token", "")
    if not token:
        raise RuntimeClientError("token response carried no access_token")
    return str(token)


def invocation_url(runtime_arn: str) -> str:
    region = runtime_arn.split(":")[3]
    return f"https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{quote(runtime_arn, safe='')}/invocations"


_REFUSED_BEFORE_RUN = frozenset({400, 401, 402, 403, 404, 413, 429})


def invoke_research_runtime(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """(result, exit code) of one research run on the Runtime. Raises RuntimeClientError when there is none."""
    settings = _settings()
    token = _token(settings)
    try:
        response = httpx.post(
            invocation_url(settings[RUNTIME_ARN_ENV]),
            params={"qualifier": "DEFAULT"},
            json=payload,
            headers={
                "Authorization": f"Bearer {token}",
                # One session per run: the Runtime keeps a session's microVM warm, and runs share nothing.
                "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": f"research-{uuid.uuid4()}",
            },
            timeout=_INVOKE_TIMEOUT_SEC,
        )
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as e:
        # Never connected: nothing was sent, so nothing is running and nothing can post.
        raise RuntimeClientError(f"could not connect to the Runtime ({type(e).__name__}); nothing was sent") from e
    except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadError) as e:
        # Sent, then no answer: unlike a refused connection, the run itself may be going on server-side.
        raise RuntimeRunUnknownError(f"no answer from the Runtime ({type(e).__name__})") from e
    except httpx.HTTPError as e:
        raise RuntimeClientError(f"invocation failed: {type(e).__name__}") from e
    if response.status_code != 200:
        error = response.headers.get("X-Amzn-Bedrock-AgentCore-Runtime-Error", "")
        # Only a request-level refusal proves the run never started; a 424 (the agent stalled or died), a 408 and
        # any 5xx can come after it started and posted.
        failure = RuntimeClientError if response.status_code in _REFUSED_BEFORE_RUN else RuntimeRunUnknownError
        raise failure(f"invocation answered {response.status_code} {error}: {response.text[:300]}".strip())
    try:
        body = response.json()
        result, code = body["result"], int(body["exit_code"])
    except (ValueError, KeyError, TypeError) as e:
        raise RuntimeClientError(f"the Runtime answered without a result: {type(e).__name__}") from e
    if not isinstance(result, dict):
        raise RuntimeClientError("the Runtime's result is not an object")
    return result, code
