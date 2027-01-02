"""One whole day per edition: the real handlers, collectors, ranker, writer, evidence step, snapshot, comic, renderer,
Threads client and post ledger, joined. Only the edges are fake: the network (one transport), the models (answers by
stage), the image API and AWS storage. It cannot reach anything real."""

import json
import re
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from urllib.parse import parse_qs
from zoneinfo import ZoneInfo

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from adapters import threads as threads_adapter
from adapters.memory import LocalMemoryStore
from domain.models import (
    EvidenceQueries,
    EvidenceQuery,
    EvidenceRemark,
    EvidenceRemarks,
    RankingEntry,
    Rankings,
    StoryGroups,
    VisualBrief,
)
from entrypoints import bootstrap, digest_handler, visual_handler
from shared.config import Config
from shared.models import ModelStage
from tests.fakes import FakeRenderer, FakeSources, MemoryStateStore

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
TEMPLATES = {"": "config-template.yaml", "invest": "invest-template.yaml", "aws": "aws-template.yaml"}
STORIES = 6
STUDY = "https://study.example/paper"


def _story_url(n: int, edition: str) -> str:
    return f"https://aws.amazon.com/about-aws/whats-new/story-{n}" if edition == "aws" else f"https://site{n}.example/a"


class World:
    """The fake outside: what the feeds serve, and every post Threads was asked for."""

    def __init__(self, edition: str) -> None:
        self.edition = edition
        self.now = datetime.now(UTC)
        self.threads_down = False
        self.containers: dict[str, dict[str, str]] = {}
        self.published: list[dict[str, str]] = []
        self.story_metric: list[int] = []
        self.visual_fired_for: list[str] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        if host == "graph.threads.net":
            return self._threads(request)
        if host == "feed.example":
            return httpx.Response(200, text=self._rss(), headers={"content-type": "application/rss+xml"})
        if host == "aws.amazon.com" and path.startswith("/api/"):
            return httpx.Response(200, json={"items": [self._announcement(n) for n in range(1, STORIES + 1)]})
        return httpx.Response(200, text="<html><body>open page</body></html>", headers={"content-type": "text/html"})

    def _threads(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"status": "FINISHED", "data": []})
        if self.threads_down:
            return httpx.Response(400, json={"error": {"code": 100, "message": "down"}})
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        if request.url.path.endswith("/threads_publish"):
            self.published.append(self.containers[form["creation_id"]])
            return httpx.Response(200, json={"id": f"post-{len(self.published)}"})
        self.containers[key := f"container-{len(self.containers) + 1}"] = form
        return httpx.Response(200, json={"id": key})

    def _rss(self) -> str:
        date = format_datetime(self.now - timedelta(hours=1))
        items = "".join(
            f"<item><title>Story {n} about subject{n}</title><link>{_story_url(n, '')}</link><pubDate>{date}</pubDate>"
            f"<description>{f'Fact {n} of subject{n} explained in full. ' * 120}</description></item>"
            for n in range(1, STORIES + 1)
        )
        return f"<?xml version='1.0'?><rss version='2.0'><channel><title>Feed</title>{items}</channel></rss>"

    def _announcement(self, n: int) -> dict:
        return {
            "item": {
                "id": str(n),
                "additionalFields": {
                    "headline": f"Amazon Service{n} launches capability{n}",
                    "headlineUrl": f"/about-aws/whats-new/story-{n}",
                    "postBody": f"<p>{f'Service{n} now does capability{n}. ' * 20}</p>",
                    "postDateTime": (self.now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            },
            "tags": [],
        }


class StageModels:
    """Answers each stage in the shape the real model is asked for."""

    def __init__(self, edition: str, top_n: int) -> None:
        self.edition, self.top_n = edition, top_n

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        return text

    def model_id(self, stage: ModelStage) -> str:
        return f"fake.{stage.value}"

    def get_model(self, stage: ModelStage, **_):
        text = RunnableLambda(lambda _prompt: AIMessage(json.dumps(self._json(stage), ensure_ascii=False)))

        class Model(RunnableLambda):
            def with_structured_output(self, schema, *, method, include_raw=False):
                def reply(prompt):
                    parsed = structured(schema, prompt.to_string())
                    return {"raw": AIMessage(""), "parsed": parsed, "parsing_error": None} if include_raw else parsed

                return RunnableLambda(reply)

        return Model(text.func)

    def _json(self, stage: ModelStage) -> dict:
        if stage is ModelStage.DIGEST:
            items = [
                {
                    "title": f"제목 {n}",
                    "url": _story_url(n, self.edition),
                    "body": f"본문 {n} 문장이다.",
                    "implication": "" if self.edition == "aws" else f"편집자 의견 {n}이다.",
                }
                for n in range(1, self.top_n + 1)
            ]
            return {"items": items, "lead": "오늘의 리드 문장이다."}
        return {
            ModelStage.GROUNDING: {"violations": [], "corrected_digest": ""},
            ModelStage.TRENDS: {"observations": [{"trend_id": "", "new_title": "trend", "summary": "Evidence."}]},
            ModelStage.VISUAL_EDITOR: {"skip": False, "use_character": False, "instruction": "LOGLINE: a comic."},
        }[stage]


def structured(schema, prompt: str):
    if schema is Rankings:
        numbers = sorted({int(n) for n in re.findall(r"=== Item (\d+) ===", prompt)})
        return Rankings(rankings=[RankingEntry(item=n, score=0.9) for n in numbers])
    if schema is EvidenceQueries:
        return EvidenceQueries(queries=[EvidenceQuery(index=1, web="theory")])
    if schema is EvidenceRemarks:
        remark = EvidenceRemark(index=1, evidence_url=STUDY, evidence="연구가 이를 보였다.", view="근거 있는 의견이다.")
        return EvidenceRemarks(remarks=[remark])
    if schema is VisualBrief:
        return VisualBrief(title="만화", prompt="draw it", orientation="landscape", alt_text="만화 설명이다.")
    assert schema is StoryGroups, schema
    return StoryGroups()


@pytest.fixture(params=sorted(TEMPLATES), ids=lambda e: e or "ai")
def day(request, monkeypatch, tmp_path):
    edition = request.param
    config = Config.from_yaml(str(CONFIG_DIR / TEMPLATES[edition]))
    config.pipeline.enable_threads_post = True
    config.pipeline.availability = None  # AWS's own lists: tests/test_availability.py
    config.pipeline.sibling_editions = []
    config.aws.state_bucket_name = "bucket"
    source = "aws_whats_new" if edition == "aws" else "rss"
    for name in type(config.collectors).model_fields:
        if hasattr(collector := getattr(config.collectors, name), "enabled"):
            collector.enabled = name == source
    config.collectors.rss.feeds = ["https://feed.example/rss"]
    config.collectors.alert_on_empty = []

    world, store, memory = World(edition), MemoryStateStore(), LocalMemoryStore(tmp_path)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: real_client(transport=httpx.MockTransport(world.answer), **kw)
    )
    monkeypatch.setenv("THREADS_ACCESS_TOKEN", "token")
    monkeypatch.setenv("THREADS_USER_ID", "user")
    monkeypatch.setattr(threads_adapter, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
    monkeypatch.setattr(threads_adapter, "_upload_image_for_hosting", lambda *a, **kw: "https://host.example/c.png")
    monkeypatch.setattr(Config, "load", classmethod(lambda cls, *a, **kw: config))
    monkeypatch.setattr(bootstrap, "create_state_store", lambda _config: store)
    monkeypatch.setattr(bootstrap, "create_memory_store", lambda *a, **kw: memory)
    monkeypatch.setattr(bootstrap, "language_models", lambda c: StageModels(edition, c.pipeline.top_n))
    monkeypatch.setattr(bootstrap, "research_sources", lambda _c: FakeSources(search=f"Study\nURL: {STUDY}\nfinding"))
    monkeypatch.setattr(bootstrap, "image_renderer", lambda _c: FakeRenderer())
    monkeypatch.setattr(digest_handler, "_emit_digest_items_metric", world.story_metric.append)
    monkeypatch.setattr(digest_handler, "_trigger_visual", lambda d: world.visual_fired_for.append(d.isoformat()))
    return config, world, memory


def test_a_day_goes_from_sources_to_one_thread_and_survives_a_failed_post(day):
    config, world, memory = day
    today = datetime.now(ZoneInfo(config.aws.timezone)).date().isoformat()
    event = {"digest_date": today}

    digest_handler.handler(event, None)
    snapshot = memory.get_digest(today)
    assert snapshot is not None and len(snapshot.content.items) == config.pipeline.top_n
    assert world.published == []  # the digest Lambda never posts
    assert world.visual_fired_for == [today]
    assert world.story_metric == [config.pipeline.top_n]  # the stories, not the STORIES candidates it ranked

    world.threads_down = True
    with pytest.raises(RuntimeError, match="posted nothing"):
        visual_handler.handler(event, None)
    assert world.published == []

    world.threads_down = False
    visual_handler.handler(event, None)
    root, *replies = world.published
    assert len(replies) == config.pipeline.top_n
    assert "오늘의 리드 문장이다." in root["text"] and all("reply_to_id" in reply for reply in replies)
    assert ("image_url" in root) == config.pipeline.enable_comic
    assert root.get("topic_tag", "") == config.pipeline.threads_topic_tag
    assert all(len(post["text"]) <= 500 for post in world.published)
    assert [f"본문 {n} 문장이다." in reply["text"] for n, reply in enumerate(replies, start=1)] == [True] * len(replies)
    if config.pipeline.evidence_remarks:
        assert "연구가 이를 보였다. 근거 있는 의견이다." in replies[0]["text"]
    if config.pipeline.threads_footer:
        assert config.pipeline.threads_footer.strip() in root["text"]

    posted = len(world.published)
    visual_handler.handler(event, None)
    digest_handler.handler(event, None)
    assert world.visual_fired_for == [today]
    assert len(world.published) == posted  # neither a replay nor a re-run posts the day twice
