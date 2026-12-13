"""AvailabilityFacts from AWS's own sources: the public AWS Knowledge MCP server (regional availability catalog
and documentation search, AWS-operated, no auth), called as stateless JSON-RPC, and the Bedrock control plane
in the target region (which foundation models and system inference profiles it lists)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import boto3
import httpx

from adapters.aws import available_boto_profile
from application.ports import BedrockModel, Catalog, DocChunk, InferenceProfile
from shared import logger, retry_async
from shared.config import AvailabilityConfig, AWSConfig

_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
ENDPOINT = "https://knowledge-mcp.global.api.aws"
_REQUEST_TIMEOUT_SEC = 60
# The regional catalog answers one page at a time for a single region; ~1,400 names took 7 pages (2026-12-13).
_CATALOG_MAX_PAGES = 30
# A 429, a 5xx or a dropped connection is retried; anything else is the server's answer.
_MAX_ATTEMPTS = 3
_BACKOFF_SEC = 2.0
# AWS's catalog status words, explained once in each fact block so the editor reads them as AWS means them.
STATUS_LEGEND = (
    "isAvailableIn = offered there now; isPlannedIn = planned there, with AWS's launch quarter in parentheses; "
    "isBeingPlannedIn = being planned, no date; isNotExpandingIn = AWS does not plan to offer it there"
)


class _Transient(Exception):
    """A response worth retrying (429 or 5xx)."""


class AwsKnowledgeAvailability:
    def __init__(self, config: AvailabilityConfig, aws: AWSConfig) -> None:
        self.config = config
        self.aws = aws
        self.catalog_source = f"AWS regional availability catalog (AWS Knowledge MCP, {ENDPOINT})"
        self.models_source = f"Amazon Bedrock ListFoundationModels / ListInferenceProfiles in {config.region}"
        self.status_legend = STATUS_LEGEND

    async def catalog(self) -> Catalog:
        products: dict[str, str] = {}
        token: str | None = None
        complete = False
        async with httpx.AsyncClient(timeout=_REQUEST_TIMEOUT_SEC) as client:
            for _ in range(_CATALOG_MAX_PAGES):
                arguments: dict[str, Any] = {"resource_type": "product", "regions": [self.config.region]}
                if token:
                    arguments["next_token"] = token
                result = await self._call(client, "aws___get_regional_availability", arguments)
                page = (result.get("content") or {}).get("result") or {}
                for name, entry in (page.get("products") or {}).items():
                    products[name] = _status(entry)
                token = page.get("next_token")
                if not token:
                    complete = True
                    break
            else:
                logger.warning(
                    "Regional catalog for %s still had pages after %d; later names were not read",
                    self.config.region,
                    _CATALOG_MAX_PAGES,
                )
        if not products:
            raise ValueError(f"The regional catalog for {self.config.region} came back empty")
        return Catalog(products, complete)

    async def bedrock_models(self) -> dict[str, BedrockModel]:
        return await asyncio.to_thread(self._bedrock_models)

    def _bedrock_models(self) -> dict[str, BedrockModel]:
        session = boto3.Session(region_name=self.config.region, profile_name=available_boto_profile(self.aws.profile))
        client = session.client("bedrock", region_name=self.config.region)
        summaries = client.list_foundation_models().get("modelSummaries", [])
        names = {m["modelId"]: m.get("modelName", "") for m in summaries if m.get("modelId")}
        # ON_DEMAND means the region invokes the model itself; INFERENCE_PROFILE alone means only a cross-Region
        # profile serves it (2026-12-13: 6 of 43 Seoul models were on-demand, GPT-6.3 Astra profile-only).
        in_region = {m["modelId"] for m in summaries if "ON_DEMAND" in (m.get("inferenceTypesSupported") or [])}
        served: dict[str, list[InferenceProfile]] = {}
        for page in client.get_paginator("list_inference_profiles").paginate(typeEquals="SYSTEM_DEFINED"):
            for profile in page.get("inferenceProfileSummaries", []):
                route = InferenceProfile(profile["inferenceProfileId"], str(profile.get("description") or ""))
                # The models a profile routes to, by their ARNs: a model this region reaches only through a
                # cross-region profile is not in ListFoundationModels (2026-12-13: GLM 5.4, Ergo 1.0).
                for model_id in {
                    m["modelArn"].rsplit("/", 1)[-1] for m in profile.get("models", []) if m.get("modelArn")
                }:
                    served.setdefault(model_id, []).append(route)
                    names.setdefault(model_id, profile.get("inferenceProfileName", ""))
        return {
            model_id: BedrockModel(name, model_id in in_region, tuple(served.get(model_id, ())))
            for model_id, name in names.items()
        }

    async def search_documentation(self, query: str, limit: int) -> list[DocChunk]:
        async with httpx.AsyncClient(timeout=_REQUEST_TIMEOUT_SEC) as client:
            result = await self._call(client, "aws___search_documentation", {"search_phrase": query, "limit": limit})
        rows = (result.get("content") or {}).get("result") or []
        return [
            DocChunk(
                title=str(row.get("title") or ""), url=str(row.get("url") or ""), text=str(row.get("context") or "")
            )
            for row in rows
            if isinstance(row, dict) and row.get("url")
        ][:limit]

    async def _call(self, client: httpx.AsyncClient, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}

        async def post() -> httpx.Response:
            resp = await client.post(ENDPOINT, json=payload, headers=_HEADERS)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise _Transient(f"{tool} answered HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp

        resp = await retry_async(
            post,
            max_retries=_MAX_ATTEMPTS,
            backoff_sec=_BACKOFF_SEC,
            retry_on=(_Transient, httpx.TransportError),
            description=f"AWS Knowledge {tool}",
            jitter_seed=tool,
        )
        envelope = _json_rpc_body(resp.text)
        if envelope.get("error"):
            raise RuntimeError(f"{tool} failed: {envelope['error']}")
        result = envelope.get("result") or {}
        if result.get("isError"):
            raise RuntimeError(f"{tool} answered an error: {_text(result)[:300]}")
        return json.loads(_text(result))


def _json_rpc_body(raw: str) -> dict[str, Any]:
    """The JSON-RPC envelope, from a plain JSON answer or a one-event `text/event-stream` answer."""
    raw = raw.strip()
    if raw.startswith("{"):
        return json.loads(raw)
    data = [line[len("data:") :].strip() for line in raw.splitlines() if line.startswith("data:")]
    if not data:
        raise ValueError("The MCP server answered neither JSON nor an event stream")
    return json.loads(data[-1])


def _text(result: dict[str, Any]) -> str:
    return "".join(part.get("text", "") for part in result.get("content") or [] if isinstance(part, dict))


def _status(entry: Any) -> str:
    """AWS's status word, with the launch date when it gives one ("isPlannedIn (2027-03)")."""
    if not isinstance(entry, dict):
        return str(entry)
    status = str(entry.get("status") or "")
    when = entry.get("launch_date") or entry.get("launchDate")
    return f"{status} ({when})" if when else status
