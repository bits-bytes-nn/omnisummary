import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs

import httpx
import pytest

from adapters import threads as threads_handler
from adapters.threads import _landed_detached as real_landed_detached  # before conftest stubs it
from adapters.threads import is_media_not_found, post_to_threads


class TestPostToThreads:
    @pytest.mark.asyncio
    async def test_skips_without_credentials(self):
        with patch.object(threads_handler, "resolve_secret", return_value=""):
            assert (await post_to_threads(root_text="hi")).published is False

    @pytest.mark.asyncio
    async def test_posts_flat_replies_under_root(self):
        # Root + one reply PER pre-rendered item, every reply hanging off the ROOT (a flat
        # thread, NOT nested reply-of-reply); an over-long reply is hard-capped, still one post.
        published: list[dict] = []

        async def fake_publish(
            client,
            user_id,
            token,
            *,
            text="",
            image_url="",
            image_alt="",
            topic_tag="",
            reply_to_id="",
        ):
            pid = f"id{len(published)}"
            published.append({"text": text, "image_url": image_url, "reply_to_id": reply_to_id, "id": pid})
            return pid

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                ok = await post_to_threads(root_text="ROOT", replies=["reply one", "a" * 1100])

        assert ok.published is True
        assert len(published) == 3  # root + exactly 2 replies (one per input reply)
        assert published[0]["reply_to_id"] == "" and published[0]["text"] == "ROOT"
        # both replies point at the ROOT (id0), not at each other
        assert published[1]["reply_to_id"] == "id0"
        assert published[2]["reply_to_id"] == "id0"
        assert len(published[2]["text"]) <= 500  # over-long reply hard-capped, not re-split

    @pytest.mark.asyncio
    async def test_the_topic_tag_and_alt_text_ride_on_the_root_only(self):
        calls: list[dict] = []

        async def fake_publish(client, user_id, token, **kwargs):
            calls.append(kwargs)
            return f"id{len(calls)}"

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                await post_to_threads(root_text="ROOT", replies=["r1"], image_alt="1컷: ...", topic_tag="AI")
        assert calls[0]["topic_tag"] == "AI" and calls[0]["image_alt"] == "1컷: ..."
        assert "topic_tag" not in calls[1] and "image_alt" not in calls[1]

    @pytest.mark.asyncio
    async def test_publish_post_sends_alt_text_only_with_an_image(self):
        create = AsyncMock(return_value="cid")
        with patch.object(threads_handler, "_create_container", new=create):
            with patch.object(threads_handler, "_publish_container", new=AsyncMock(return_value="pid")):
                with patch.object(threads_handler.asyncio, "sleep", new=AsyncMock()):
                    client = _status_client((200, {"status": "FINISHED"}))
                    await threads_handler._publish_post(
                        client, "u", "t", text="x", image_url="https://i", image_alt="a" * 1200, topic_tag="AI"
                    )
                    await threads_handler._publish_post(client, "u", "t", text="x", image_alt="ignored")
        with_image, text_only = create.await_args_list
        assert len(with_image.kwargs["alt_text"]) == 1000 and with_image.kwargs["topic_tag"] == "AI"
        assert "alt_text" not in text_only.kwargs and "topic_tag" not in text_only.kwargs

    @pytest.mark.asyncio
    async def test_hosts_image_and_posts_with_url(self):
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", return_value="https://s3/img.png") as up:
                with patch.object(threads_handler, "_publish_post", new=AsyncMock(return_value="rid")) as pub:
                    ok = await post_to_threads(
                        config=MagicMock(),
                        root_text="R",
                        replies=[],
                        image_bytes=b"PNG",
                        image_bucket="b",
                        image_key="k.png",
                    )
        assert ok.published is True
        up.assert_called_once()
        # the root publish call received the hosted image url
        assert pub.await_args_list[0].kwargs["image_url"] == "https://s3/img.png"

    @pytest.mark.asyncio
    async def test_api_failure_returns_false(self):
        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        resp = httpx.Response(400, request=req, text="bad")
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(
                threads_handler,
                "_publish_post",
                new=AsyncMock(side_effect=httpx.HTTPStatusError("err", request=req, response=resp)),
            ):
                assert (await post_to_threads(root_text="R")).published is False

    @pytest.mark.asyncio
    async def test_reply_retries_on_media_not_found(self, monkeypatch):
        # The just-published root isn't instantly addressable as a reply target; the first
        # reply attempt 400s with code 24 and must be retried, not dropped.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        resp = httpx.Response(400, request=req, json={"error": {"code": 24, "error_subcode": 4279009}})
        not_found = httpx.HTTPStatusError("media not found", request=req, response=resp)

        calls = {"n": 0}

        async def fake_publish(
            client,
            user_id,
            token,
            *,
            text="",
            image_url="",
            image_alt="",
            topic_tag="",
            reply_to_id="",
        ):
            if reply_to_id:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise not_found  # first reply attempt: target not indexed yet
            return "id"

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                ok = await post_to_threads(root_text="R", replies=["only reply"])
        assert ok.published is True
        assert calls["n"] == 2  # failed once, retried once

    @pytest.mark.asyncio
    async def test_one_failing_reply_does_not_abandon_the_rest(self, monkeypatch):
        # A single reply that exhausts its retries must not drop the remaining replies — otherwise the
        # thread posts a half-finished comment chain ("댓글이 달리다 말았다").
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 10)
        clock = {"t": 0.0}
        monkeypatch.setattr(threads_handler.time, "monotonic", lambda: clock["t"])

        async def fake_sleep(sec):
            clock["t"] += sec

        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        resp = httpx.Response(400, request=req, json={"error": {"code": 24, "error_subcode": 4279009}})
        not_found = httpx.HTTPStatusError("media not found", request=req, response=resp)

        seen: list[str] = []

        async def fake_publish(
            client,
            user_id,
            token,
            *,
            text="",
            image_url="",
            image_alt="",
            topic_tag="",
            reply_to_id="",
        ):
            if reply_to_id:
                seen.append(text)
                if text == "second":  # second reply never indexes
                    raise not_found
            return "rid"

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                with patch.object(threads_handler.asyncio, "sleep", side_effect=fake_sleep):
                    ok = await post_to_threads(root_text="R", replies=["first", "second", "third"])
        assert ok.published is True
        # first and third land; second is attempted (and retried to the cap) but never blocks the others
        assert "first" in seen and "third" in seen

    @pytest.mark.asyncio
    async def test_media_not_found_is_retried_under_the_attempt_cap(self, monkeypatch):
        # Code 24 (the container not visible yet) is transient: retried, under the same cap as the other
        # transient errors since each container is waited on until FINISHED.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_ATTEMPTS", 3)
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 10)
        clock = {"t": 0.0}
        monkeypatch.setattr(threads_handler.time, "monotonic", lambda: clock["t"])

        async def fake_sleep(sec):
            clock["t"] += sec

        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        resp = httpx.Response(400, request=req, json={"error": {"code": 24, "error_subcode": 4279009}})
        not_found = httpx.HTTPStatusError("media not found", request=req, response=resp)

        calls = {"n": 0}

        async def fake_publish(
            client,
            user_id,
            token,
            *,
            text="",
            image_url="",
            image_alt="",
            topic_tag="",
            reply_to_id="",
        ):
            if reply_to_id:
                calls["n"] += 1
                if calls["n"] <= 2:
                    raise not_found
            return "id"

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                with patch.object(threads_handler.asyncio, "sleep", side_effect=fake_sleep):
                    ok = await post_to_threads(root_text="R", replies=["headline reply"])
        assert ok.published is True
        assert calls["n"] == 3  # two code-24 failures, then it landed on the last attempt

    @pytest.mark.asyncio
    async def test_transient_400_still_capped_at_fixed_attempts(self, monkeypatch):
        # A transient 400 (container processing) that never recovers stops at the attempt cap.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_ATTEMPTS", 3)
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 10)
        clock = {"t": 0.0}
        monkeypatch.setattr(threads_handler.time, "monotonic", lambda: clock["t"])

        async def fake_sleep(sec):
            clock["t"] += sec

        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        resp = httpx.Response(400, request=req, json={"error": {"code": 100, "message": "processing"}})
        transient = httpx.HTTPStatusError("bad", request=req, response=resp)

        calls = {"n": 0}

        async def fake_publish(
            client,
            user_id,
            token,
            *,
            text="",
            image_url="",
            image_alt="",
            topic_tag="",
            reply_to_id="",
        ):
            if reply_to_id:
                calls["n"] += 1
                raise transient  # never recovers
            return "id"

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                with patch.object(threads_handler.asyncio, "sleep", side_effect=fake_sleep):
                    ok = await post_to_threads(root_text="R", replies=["only reply"])
        assert ok.published is False
        assert calls["n"] == 3  # capped at the fixed attempt count

    @pytest.mark.asyncio
    async def test_reply_retries_on_transient_400(self, monkeypatch):
        # A container-processing 400 that is NOT "media not found" (the 2026-07-17 failure that
        # silently dropped one story) must be retried, not dropped on the first attempt.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        resp = httpx.Response(400, request=req, json={"error": {"code": 100, "message": "processing"}})
        transient = httpx.HTTPStatusError("bad", request=req, response=resp)

        calls = {"n": 0}

        async def fake_publish(
            client,
            user_id,
            token,
            *,
            text="",
            image_url="",
            image_alt="",
            topic_tag="",
            reply_to_id="",
        ):
            if reply_to_id:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise transient  # first attempt: transient processing failure
            return "id"

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                ok = await post_to_threads(root_text="R", replies=["only reply"])
        assert ok.published is True
        assert calls["n"] == 2  # failed once, retried once, then succeeded

    @pytest.mark.asyncio
    async def test_a_reply_whose_publish_step_5xx_is_not_posted_again(self, monkeypatch):
        # Driven through the real container/publish calls: a 5xx from threads_publish may be a live
        # reply, and a retry would create a second container and post the story twice.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        hits = {"create": 0, "publish": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"status": "FINISHED"})
            if request.url.path.endswith("/threads_publish"):
                hits["publish"] += 1
                return httpx.Response(500, json={"error": {"code": 2}})
            hits["create"] += 1
            return httpx.Response(200, json={"id": "c1"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await threads_handler._publish_reply_with_retry(client, "u", "tok", "story", "root")
        assert hits == {"create": 1, "publish": 1}

    @pytest.mark.asyncio
    async def test_reply_does_not_retry_on_auth_error(self, monkeypatch):
        # A non-transient error (401 auth) must raise immediately — retrying wastes the budget and
        # a bad token won't heal. The reply is dropped (best-effort) without burning 3 attempts.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        resp = httpx.Response(401, request=req, json={"error": {"code": 190, "message": "bad token"}})
        auth_err = httpx.HTTPStatusError("unauthorized", request=req, response=resp)

        calls = {"n": 0}

        async def fake_publish(
            client,
            user_id,
            token,
            *,
            text="",
            image_url="",
            image_alt="",
            topic_tag="",
            reply_to_id="",
        ):
            if reply_to_id:
                calls["n"] += 1
                raise auth_err
            return "id"

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                ok = await post_to_threads(root_text="R", replies=["only reply"])
        # root posted, sole reply failed → all replies failed → overall failure (retryable)
        assert ok.published is False
        assert calls["n"] == 1  # raised on the first attempt, no retry

    @pytest.mark.asyncio
    async def test_counts_delivered_posts_and_flags_a_partial_chain(self, monkeypatch):
        # Regression: a digest whose reply chain lost one story reported plain success, so nothing
        # downstream could tell 4-of-6 from 6-of-6. The outcome now carries both counts.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        resp = httpx.Response(401, request=req, json={"error": {"code": 190}})
        auth_err = httpx.HTTPStatusError("unauthorized", request=req, response=resp)

        async def fake_publish(
            client,
            user_id,
            token,
            *,
            text="",
            image_url="",
            image_alt="",
            topic_tag="",
            reply_to_id="",
        ):
            if text == "second":
                raise auth_err
            return "id"

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=fake_publish):
                ok = await post_to_threads(root_text="R", replies=["first", "second", "third"])
        assert (ok.posted, ok.expected) == (3, 4)  # root + 2 of 3 replies
        assert ok.published is True
        assert ok.partial is True
        assert ok.summary() == "3/4 posts"

    @pytest.mark.asyncio
    async def test_missing_credentials_report_every_intended_post_as_undelivered(self):
        # Empty credentials used to be an INFO "skipping" line: the day's only delivery path
        # silently did nothing. The counts now say the whole digest was undelivered.
        with patch.object(threads_handler, "resolve_secret", return_value=""):
            ok = await post_to_threads(root_text="R", replies=["a", "b"])
        assert (ok.posted, ok.expected) == (0, 3)
        assert ok.published is False
        assert ok.partial is False

    @pytest.mark.asyncio
    async def test_a_complete_post_is_not_partial(self):
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", new=AsyncMock(return_value="id")):
                ok = await post_to_threads(root_text="R", replies=["a", "b"])
        assert (ok.posted, ok.expected) == (3, 3)
        assert ok.partial is False

    def test_is_media_not_found_detects_code_24(self):
        req = httpx.Request("POST", "https://x")
        resp = httpx.Response(400, request=req, json={"error": {"code": 24}})
        assert is_media_not_found(httpx.HTTPStatusError("e", request=req, response=resp))
        other = httpx.Response(400, request=req, json={"error": {"code": 100}})
        assert not is_media_not_found(httpx.HTTPStatusError("e", request=req, response=other))

    def test_is_transient_reply_error_classification(self):
        req = httpx.Request("POST", "https://x")

        def err(status, body=None):
            resp = httpx.Response(status, request=req, json=body or {})
            return httpx.HTTPStatusError("e", request=req, response=resp)

        assert threads_handler.is_transient_reply_error(err(400, {"error": {"code": 24}}))  # media-not-found
        assert threads_handler.is_transient_reply_error(err(400, {"error": {"code": 100}}))  # processing
        assert threads_handler.is_transient_reply_error(err(429))
        assert threads_handler.is_transient_reply_error(err(503))
        assert not threads_handler.is_transient_reply_error(err(401))  # auth: don't retry
        assert not threads_handler.is_transient_reply_error(err(403))


def _status_client(*answers: tuple[int, dict]) -> MagicMock:
    """A client whose container-status GETs answer in turn, the last answer repeating."""
    req = httpx.Request("GET", "https://graph.threads.net/v1.0/c1")
    responses = [httpx.Response(code, request=req, json=body) for code, body in answers]
    client = MagicMock()
    client.get = AsyncMock(side_effect=lambda *a, **kw: responses.pop(0) if len(responses) > 1 else responses[0])
    return client


class TestPublishPost:
    @pytest.mark.asyncio
    async def test_text_post_sends_text_media_type_and_publishes_a_finished_container(self):
        client = _status_client((200, {"status": "FINISHED"}))
        with patch.object(threads_handler, "_create_container", new=AsyncMock(return_value="c1")) as create:
            with patch.object(threads_handler, "_publish_container", new=AsyncMock(return_value="p1")) as publish:
                with patch.object(threads_handler.asyncio, "sleep", new=AsyncMock()) as sleep:
                    post_id = await threads_handler._publish_post(client, "u", "tok", text="hello")
        assert post_id == "p1"
        assert create.await_args.kwargs["media_type"] == "TEXT"
        assert create.await_args.kwargs["text"] == "hello"
        assert "image_url" not in create.await_args.kwargs
        publish.assert_awaited_once()
        sleep.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_container_is_published_only_once_it_leaves_in_progress(self):
        # 2026-11-06: replies published right after creation answered code 24 for their own container,
        # each of which read FINISHED later. A container not visible yet answers 400.
        client = _status_client(
            (400, {"error": {"code": 24}}), (200, {"status": "IN_PROGRESS"}), (200, {"status": "FINISHED"})
        )
        with patch.object(threads_handler, "_create_container", new=AsyncMock(return_value="c1")):
            with patch.object(threads_handler, "_publish_container", new=AsyncMock(return_value="p1")) as publish:
                with patch.object(threads_handler.asyncio, "sleep", new=AsyncMock()) as sleep:
                    await threads_handler._publish_post(client, "u", "tok", text="t", reply_to_id="rid")
        assert client.get.await_count == 3
        assert sleep.await_count == 2
        assert publish.await_args.args[3] == "c1"

    @pytest.mark.asyncio
    async def test_an_unreadable_status_publishes_as_before_and_keeps_the_token_out_of_the_url(self):
        client = MagicMock()
        client.get = AsyncMock(side_effect=httpx.ConnectTimeout("slow"))
        with patch.object(threads_handler, "_create_container", new=AsyncMock(return_value="c1")):
            with patch.object(threads_handler, "_publish_container", new=AsyncMock(return_value="p1")) as publish:
                assert await threads_handler._publish_post(client, "u", "tok", text="t") == "p1"
        publish.assert_awaited_once()
        assert "access_token" not in client.get.await_args.kwargs["params"]
        assert client.get.await_args.kwargs["headers"] == {"Authorization": "Bearer tok"}

    @pytest.mark.asyncio
    async def test_a_container_that_never_finishes_is_published_at_the_wait_cap(self):
        client = _status_client((200, {"status": "IN_PROGRESS"}))
        clock = iter(range(0, 10_000, threads_handler.THREADS_CONTAINER_POLL_SEC))
        with patch.object(threads_handler, "_create_container", new=AsyncMock(return_value="c1")):
            with patch.object(threads_handler, "_publish_container", new=AsyncMock(return_value="p1")) as publish:
                with patch.object(threads_handler.asyncio, "sleep", new=AsyncMock()):
                    with patch.object(threads_handler.time, "monotonic", side_effect=lambda: next(clock)):
                        await threads_handler._publish_post(client, "u", "tok", text="t", image_url="https://s3/i.png")
        publish.assert_awaited_once()
        assert (
            client.get.await_count
            <= threads_handler.THREADS_MEDIA_PROCESS_WAIT_SEC // threads_handler.THREADS_CONTAINER_POLL_SEC + 2
        )

    @pytest.mark.asyncio
    async def test_text_is_hard_capped_at_the_api_limit(self):
        client = _status_client((200, {"status": "FINISHED"}))
        with patch.object(threads_handler, "_create_container", new=AsyncMock(return_value="c1")) as create:
            with patch.object(threads_handler, "_publish_container", new=AsyncMock(return_value="p1")):
                await threads_handler._publish_post(client, "u", "tok", text="x" * 900, reply_to_id="rid")
        assert len(create.await_args.kwargs["text"]) == threads_handler.THREADS_MAX_POST_CHARS
        assert create.await_args.kwargs["reply_to_id"] == "rid"

    @pytest.mark.asyncio
    async def test_create_container_posts_token_and_returns_id(self):
        req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        client = MagicMock()
        client.post = AsyncMock(return_value=httpx.Response(200, request=req, json={"id": "c9"}))
        assert await threads_handler._create_container(client, "u", "tok", media_type="TEXT") == "c9"
        assert client.post.await_args.kwargs["data"]["access_token"] == "tok"


class TestWireProtocol:
    """Every other test in this file patches `_publish_post` or `_create_container`, so nothing ever
    checked what actually goes ON THE WIRE — and that is the layer both 2026-08 incidents lived in.
    These drive the real request-building code through an httpx MockTransport: no new dependency,
    nothing patched but the transport and the credentials."""

    @staticmethod
    def _client_factory(recorded: list[httpx.Request]):
        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"status": "FINISHED"})
            recorded.append(request)
            if request.url.path.endswith("/threads_publish"):
                return httpx.Response(200, json={"id": f"published-{len(recorded)}"})
            return httpx.Response(200, json={"id": f"container-{len(recorded)}"})

        transport = httpx.MockTransport(handle)
        # Bind the REAL class now: threads_handler.httpx is the global module, so patching
        # httpx.AsyncClient would make this factory call itself and recurse forever.
        real_client = httpx.AsyncClient
        return lambda *a, **kw: real_client(transport=transport)

    @staticmethod
    def _form(request: httpx.Request) -> dict[str, str]:
        return {k: v[0] for k, v in parse_qs(request.content.decode()).items()}

    @pytest.mark.asyncio
    async def test_image_root_then_reply_hit_the_documented_two_step_endpoints(self):
        recorded: list[httpx.Request] = []
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", return_value="https://s3/i.png"):
                with patch.object(threads_handler.asyncio, "sleep", new=AsyncMock()):
                    with patch.object(threads_handler.httpx, "AsyncClient", new=self._client_factory(recorded)):
                        ok = await post_to_threads(
                            config=MagicMock(),
                            root_text="LEAD",
                            replies=["STORY"],
                            image_bytes=b"PNG",
                            image_bucket="b",
                            image_key="k.png",
                        )
        assert ok.published is True
        posts = [r for r in recorded if r.method == "POST"]
        assert [r.url.path for r in posts] == [
            "/v1.0/user1/threads",  # create the image container
            "/v1.0/user1/threads_publish",  # publish it
            "/v1.0/user1/threads",  # create the reply container
            "/v1.0/user1/threads_publish",  # publish the reply
        ]
        # every call is authenticated
        assert all(self._form(r)["access_token"] == "tok" for r in posts)

        root_create, root_publish, reply_create, _ = (self._form(r) for r in posts)
        assert root_create["media_type"] == "IMAGE"
        assert root_create["image_url"] == "https://s3/i.png"
        assert root_create["text"] == "LEAD"
        # the publish step must carry the id the CREATE step returned, not a re-derived one
        assert root_publish["creation_id"] == "container-1"
        # the reply is a TEXT post pointing at the PUBLISHED root id
        assert reply_create["media_type"] == "TEXT"
        assert reply_create["reply_to_id"] == "published-2"
        assert "image_url" not in reply_create

    @pytest.mark.asyncio
    async def test_an_image_container_marked_error_posts_the_root_text_only(self):
        # Threads usually fails an image AFTER creating its container: the status turns ERROR. Publishing
        # it anyway answered a 4xx from threads_publish, read as "may be live", and the day posted nothing.
        recorded: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            recorded.append(request)
            if request.method == "GET":
                return httpx.Response(200, json={"status": "ERROR" if request.url.path.endswith("/c1") else "FINISHED"})
            if request.url.path.endswith("/threads_publish"):
                return httpx.Response(200, json={"id": f"p{len(recorded)}"})
            return httpx.Response(200, json={"id": f"c{sum(r.method == 'POST' for r in recorded)}"})

        transport = httpx.MockTransport(handle)
        real_client = httpx.AsyncClient
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", return_value="https://s3/i.png"):
                with patch.object(threads_handler.asyncio, "sleep", new=AsyncMock()):
                    with patch.object(
                        threads_handler.httpx, "AsyncClient", new=lambda *a, **kw: real_client(transport=transport)
                    ):
                        outcome = await post_to_threads(
                            config=MagicMock(),
                            root_text="LEAD",
                            replies=["STORY"],
                            image_bytes=b"PNG",
                            image_bucket="b",
                            image_key="k.png",
                        )
        assert outcome.published is True and outcome.with_image is False and not outcome.uncertain
        posts = [r for r in recorded if r.method == "POST"]
        # the ERROR container c1 is never published; the text root and the reply are
        assert [r.url.path for r in posts] == [
            "/v1.0/user1/threads",
            "/v1.0/user1/threads",
            "/v1.0/user1/threads_publish",
            "/v1.0/user1/threads",
            "/v1.0/user1/threads_publish",
        ]
        assert "image_url" not in self._form(posts[1])

    @pytest.mark.asyncio
    async def test_overlong_reply_is_capped_before_it_reaches_the_api(self):
        # Threads rejects >500 chars outright; the cap has to be applied on the request, not just in
        # the renderer, or one long story 400s the whole reply.
        recorded: list[httpx.Request] = []
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler.asyncio, "sleep", new=AsyncMock()):
                with patch.object(threads_handler.httpx, "AsyncClient", new=self._client_factory(recorded)):
                    ok = await post_to_threads(root_text="R", replies=["가" * 900])
        assert ok.published is True
        creates = [self._form(r) for r in recorded if r.url.path.endswith("/threads")]
        assert all(len(c["text"]) <= threads_handler.THREADS_MAX_POST_CHARS for c in creates)

    @pytest.mark.asyncio
    async def test_api_rejection_on_the_publish_step_is_reported_not_swallowed(self):
        # A 400 on threads_publish (as opposed to the create step) must surface as failure.
        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/threads_publish"):
                return httpx.Response(400, json={"error": {"code": 100, "message": "nope"}})
            return httpx.Response(200, json={"id": "c1"})

        transport = httpx.MockTransport(handle)
        real_client = httpx.AsyncClient
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler.asyncio, "sleep", new=AsyncMock()):
                with patch.object(
                    threads_handler.httpx, "AsyncClient", new=lambda *a, **kw: real_client(transport=transport)
                ):
                    assert (await post_to_threads(root_text="R", replies=["one"])).published is False


class TestImageHosting:
    def test_uploads_with_content_type_and_presigns(self):
        s3 = MagicMock()
        s3.generate_presigned_url.return_value = "https://s3/presigned"
        with patch("adapters.state_store.state_boto_session") as session:
            session.return_value.client.return_value = s3
            url = threads_handler._upload_image_for_hosting(
                MagicMock(), b"PNG", "bucket", "k/p.jpg", content_type="image/jpeg"
            )
        assert url == "https://s3/presigned"
        assert s3.put_object.call_args.kwargs["ContentType"] == "image/jpeg"
        assert s3.put_object.call_args.kwargs["Key"] == "k/p.jpg"
        assert s3.generate_presigned_url.call_args.kwargs["ExpiresIn"] == threads_handler.THREADS_IMAGE_URL_TTL_SEC

    @pytest.mark.asyncio
    async def test_hosting_failure_falls_back_to_text_only(self):
        # A dead S3 upload must not sink the digest: the root still posts, just without the image.
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", side_effect=RuntimeError("denied")):
                with patch.object(threads_handler, "_publish_post", new=AsyncMock(return_value="rid")) as pub:
                    ok = await post_to_threads(
                        config=MagicMock(),
                        root_text="R",
                        replies=[],
                        image_bytes=b"PNG",
                        image_bucket="b",
                        image_key="k.png",
                    )
        assert ok.published is True
        assert pub.await_args_list[0].kwargs["image_url"] == ""

    @pytest.mark.asyncio
    async def test_a_rejected_image_root_is_posted_text_only(self):
        # Meta refusing the image (unfetchable URL, unsupported media) used to lose the whole post set.
        rejected = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads"),
            response=httpx.Response(400, json={"error": {}}),
        )
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", return_value="https://s3/x"):
                with patch.object(
                    threads_handler, "_publish_post", new=AsyncMock(side_effect=[rejected, "rid", "r1"])
                ) as pub:
                    with patch.object(threads_handler, "_publish_reply_with_retry", new=AsyncMock()):
                        outcome = await post_to_threads(
                            config=MagicMock(),
                            root_text="R",
                            replies=["a"],
                            image_bytes=b"PNG",
                            image_bucket="b",
                            image_key="k.png",
                        )
        assert outcome.published is True and outcome.with_image is False
        assert [c.kwargs["image_url"] for c in pub.await_args_list[:2]] == ["https://s3/x", ""]

    @pytest.mark.asyncio
    async def test_an_image_root_not_ready_at_the_publish_step_is_retried_with_its_image(self, monkeypatch):
        # Code 24 at threads_publish names the container as not found: nothing is live. It used to post
        # text-only at once, and the day lost its comic to a container that was still processing.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        not_ready = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish"),
            response=httpx.Response(400, json={"error": {"code": 24, "error_subcode": 4279009}}),
        )
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", return_value="https://s3/x"):
                with patch.object(
                    threads_handler, "_publish_post", new=AsyncMock(side_effect=[not_ready, "rid"])
                ) as pub:
                    with patch.object(threads_handler, "_publish_reply_with_retry", new=AsyncMock(return_value="r1")):
                        outcome = await post_to_threads(
                            config=MagicMock(),
                            root_text="R",
                            replies=["a"],
                            image_bytes=b"PNG",
                            image_bucket="b",
                            image_key="k.png",
                        )
        assert outcome.published is True and outcome.with_image is True
        assert [c.kwargs["image_url"] for c in pub.await_args_list] == ["https://s3/x", "https://s3/x"]

    @pytest.mark.asyncio
    async def test_a_root_is_not_retried_into_the_reply_chains_time(self, monkeypatch):
        # The retry itself costs a backoff: started with only the reserve left, it ate the replies' time.
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 10)
        limited = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish"),
            response=httpx.Response(429, json={"error": {"code": 4}}),
        )
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", new=AsyncMock(side_effect=[limited, "rid"])) as pub:
                deadline = time.monotonic() + threads_handler.THREADS_PUBLISH_RESERVE_SEC + 9
                outcome = await post_to_threads(root_text="R", replies=["a"], deadline=deadline)
        assert outcome.posted == 0 and pub.await_count == 1

    @pytest.mark.asyncio
    async def test_an_image_root_that_never_gets_ready_posts_as_text(self, monkeypatch):
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        not_ready = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish"),
            response=httpx.Response(400, json={"error": {"code": 24, "error_subcode": 4279009}}),
        )
        attempts = threads_handler.THREADS_REPLY_RETRY_ATTEMPTS
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", return_value="https://s3/x"):
                with patch.object(
                    threads_handler, "_publish_post", new=AsyncMock(side_effect=[not_ready] * attempts + ["rid"])
                ) as pub:
                    with patch.object(threads_handler, "_publish_reply_with_retry", new=AsyncMock(return_value="r1")):
                        outcome = await post_to_threads(
                            config=MagicMock(),
                            root_text="R",
                            replies=["a"],
                            image_bytes=b"PNG",
                            image_bucket="b",
                            image_key="k.png",
                        )
        assert outcome.published is True and outcome.with_image is False
        assert [c.kwargs["image_url"] for c in pub.await_args_list] == ["https://s3/x"] * attempts + [""]

    @pytest.mark.asyncio
    async def test_a_failed_image_publish_step_is_not_retried_as_text(self):
        # The publish step can fail for a post that went live; a text retry would be a second root.
        failed = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish"),
            response=httpx.Response(500, json={"error": {}}),
        )
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", return_value="https://s3/x"):
                with patch.object(threads_handler, "_publish_post", new=AsyncMock(side_effect=[failed])) as pub:
                    outcome = await post_to_threads(
                        config=MagicMock(),
                        root_text="R",
                        replies=["a"],
                        image_bytes=b"PNG",
                        image_bucket="b",
                        image_key="k.png",
                    )
        assert outcome.posted == 0
        assert outcome.uncertain is True  # the root may be live: the caller keeps the date marked
        assert pub.await_count == 1

    @pytest.mark.asyncio
    async def test_a_publish_step_container_not_found_posted_nothing(self, monkeypatch):
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        # Code 24 names the container being published as not found: nothing went live, so the date
        # must be released for a replay instead of being kept marked as "may be live".
        not_ready = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish"),
            response=httpx.Response(400, json={"error": {"code": 24, "error_subcode": 4279009}}),
        )
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", new=AsyncMock(side_effect=[not_ready] * 3)) as pub:
                outcome = await post_to_threads(root_text="R", replies=["a"])
        assert outcome.posted == 0 and outcome.uncertain is False
        assert pub.await_count == threads_handler.THREADS_REPLY_RETRY_ATTEMPTS  # retried: nothing was live

    @pytest.mark.asyncio
    async def test_a_rate_limited_text_root_is_retried(self, monkeypatch):
        monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
        limited = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish"),
            response=httpx.Response(429, json={"error": {"code": 4}}),
        )
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", new=AsyncMock(side_effect=[limited, "rid"])):
                with patch.object(threads_handler, "_publish_reply_with_retry", new=AsyncMock(return_value="r1")):
                    outcome = await post_to_threads(root_text="R", replies=["a"])
        assert outcome.published is True  # a rate-limited text root used to fail the whole day

    @pytest.mark.asyncio
    async def test_another_publish_step_400_may_be_live(self):
        temporary = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish"),
            response=httpx.Response(400, json={"error": {"code": 2, "is_transient": True}}),
        )
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", new=AsyncMock(side_effect=[temporary])):
                outcome = await post_to_threads(root_text="R", replies=["a"])
        assert outcome.posted == 0 and outcome.uncertain is True

    @pytest.mark.asyncio
    async def test_a_rejected_container_is_known_to_have_posted_nothing(self):
        rejected = httpx.HTTPStatusError(
            "bad",
            request=httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads"),
            response=httpx.Response(400, json={"error": {}}),
        )
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", new=AsyncMock(side_effect=[rejected])):
                outcome = await post_to_threads(root_text="R", replies=["a"])
        assert outcome.posted == 0 and outcome.uncertain is False

    @pytest.mark.asyncio
    async def test_the_outcome_records_whether_the_root_carried_the_image(self):
        # "6/6 posts" says nothing about a text-only fallback that silently dropped the visual, so
        # the verdict carries the image flag the visual Lambda emits as a metric.
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", return_value="https://s3/x"):
                with patch.object(threads_handler, "_publish_post", new=AsyncMock(return_value="rid")):
                    with_image = await post_to_threads(
                        config=MagicMock(),
                        root_text="R",
                        replies=["a"],
                        image_bytes=b"PNG",
                        image_bucket="b",
                        image_key="k.png",
                    )
        assert with_image.published is True and with_image.with_image is True

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting", side_effect=RuntimeError("denied")):
                with patch.object(threads_handler, "_publish_post", new=AsyncMock(return_value="rid")):
                    text_only = await post_to_threads(
                        config=MagicMock(),
                        root_text="R",
                        replies=["a"],
                        image_bytes=b"PNG",
                        image_bucket="b",
                        image_key="k.png",
                    )
        assert text_only.published is True and text_only.with_image is False

    @pytest.mark.asyncio
    async def test_no_bucket_configured_posts_text_only(self):
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_upload_image_for_hosting") as up:
                with patch.object(threads_handler, "_publish_post", new=AsyncMock(return_value="rid")) as pub:
                    ok = await post_to_threads(
                        config=MagicMock(), root_text="R", image_bytes=b"PNG", image_bucket="", image_key=""
                    )
        assert ok.published is True
        up.assert_not_called()
        assert pub.await_args_list[0].kwargs["image_url"] == ""


class TestAReplyThatLandsDetachedIsNotCounted:
    """2026-10-27: a reply retried after code 24 published as a standalone post while Meta answered
    success, so the day logged "5/5 replies" and nothing alerted."""

    async def test_the_read_back_asks_threads_with_the_token_in_a_header(self):
        seen = []

        def handler(request):
            seen.append(request)
            reply = {"m-detached": False, "m-ok": True}.get(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(200 if reply is not None else 500, json={"is_reply": reply})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert await real_landed_detached(client, "tok", "m-detached") is True
            assert await real_landed_detached(client, "tok", "m-ok") is False
            assert await real_landed_detached(client, "tok", "m-error") is False  # unknown never fails a reply
        assert "tok" not in str(seen[0].url) and seen[0].headers["Authorization"] == "Bearer tok"

    async def test_a_detached_reply_makes_the_chain_partial(self):
        detached = AsyncMock(side_effect=[False, True, False])
        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", new=AsyncMock(return_value="rid")):
                with patch.object(threads_handler, "_publish_reply_with_retry", new=AsyncMock(return_value="r")):
                    with patch.object(threads_handler, "_landed_detached", new=detached):
                        outcome = await post_to_threads(root_text="R", replies=["a", "b", "c"])
        assert (outcome.posted, outcome.expected) == (3, 4)
        assert outcome.partial


async def test_e2e_a_retried_reply_that_lands_standalone_is_counted_and_named(monkeypatch):
    # 2026-10-27 end to end against a fake Graph API: reply 1 hits code 24 once, reply 2 is published
    # but reads back as a standalone post. The outcome must say 2/3 with that id, and the alert name it.
    from datetime import date

    from entrypoints import visual_handler

    monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
    monkeypatch.setattr(threads_handler, "_landed_detached", real_landed_detached)
    state = {"containers": 0, "code24": 1}
    media = {}

    def graph(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path.endswith("/threads"):
            body = dict(parse_qs(request.content.decode()))
            if body.get("reply_to_id") and state["code24"]:
                state["code24"] -= 1
                return httpx.Response(400, json={"error": {"code": 24, "error_subcode": 4279009}})
            state["containers"] += 1
            return httpx.Response(200, json={"id": f"c{state['containers']}"})
        if request.method == "POST" and path.endswith("/threads_publish"):
            media_id = f"m{len(media)}"
            media[media_id] = len(media) != 2  # root m0, reply m1 ok, reply m2 lands standalone
            return httpx.Response(200, json={"id": media_id})
        if request.method == "GET" and path.rsplit("/", 1)[-1] in media:
            return httpx.Response(200, json={"is_reply": media[path.rsplit("/", 1)[-1]]})
        if request.method == "GET":
            return httpx.Response(200, json={"status": "FINISHED"})
        return httpx.Response(404)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        threads_handler.httpx,
        "AsyncClient",
        lambda **kw: real_client(
            transport=httpx.MockTransport(graph), **{k: v for k, v in kw.items() if k == "timeout"}
        ),
    )
    with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
        outcome = await post_to_threads(root_text="R", replies=["story 1", "story 2"])
    assert (outcome.posted, outcome.expected, outcome.root_id, outcome.detached) == (2, 3, "m0", ("m2",))

    monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
    sns = MagicMock()
    with patch("adapters.alerts.boto3.client", return_value=sns):
        visual_handler._maybe_alert_threads_outcome(outcome, date(2026, 10, 27))
    message = sns.publish.call_args.kwargs["Message"]
    assert "m0" in message and "m2" in message and "2/3 posts" in message


class TestThreadsGateway:
    """The adapter the application posts through: it names where the image is hosted."""

    @staticmethod
    async def _post(config, **kwargs):
        from domain.models import ThreadsDelivery

        post = AsyncMock(return_value=ThreadsDelivery(2, 2))
        with patch.object(threads_handler, "post_to_threads", new=post):
            await threads_handler.ThreadsGateway(config).post_thread("root", ["reply"], **kwargs)
        return post.await_args.kwargs

    async def test_the_image_is_hosted_under_the_configured_prefix(self):
        from shared.config import Config

        config = Config()
        config.aws.state_bucket_name = "bucket"
        config.aws.s3_prefix = "omni"
        sent = await self._post(config, image_bytes=b"PNG", image_alt="1컷")
        assert sent["image_bucket"] == "bucket"
        assert sent["image_key"].startswith("omni/threads/") and sent["image_key"].endswith(".png")
        assert sent["image_alt"] == "1컷"

    async def test_the_image_type_names_the_key_and_the_post_carries_the_topic_and_deadline(self):
        from shared.config import Config

        config = Config()
        config.aws.state_bucket_name = "bucket"
        sent = await self._post(config, image_bytes=b"JPG", image_content_type="image/jpeg", deadline=12.5)
        assert sent["image_key"].startswith("threads/") and sent["image_key"].endswith(".jpg")
        assert sent["topic_tag"] == config.pipeline.threads_topic_tag
        assert sent["deadline"] == 12.5

    async def test_no_bucket_posts_text_only(self):
        from shared.config import Config

        sent = await self._post(Config(), image_bytes=b"PNG")
        assert (sent["image_bucket"], sent["image_key"]) == ("", "")


class TestARootThatMayBeLive:
    """A root whose publish step failed in transit may be live: the verdict must say so, or the ledger
    is released and a replay posts a second public root."""

    @staticmethod
    async def _post(error):
        async def publish(client, user_id, token, **kwargs):
            raise error

        with patch.object(threads_handler, "resolve_secret", side_effect=["tok", "user1"]):
            with patch.object(threads_handler, "_publish_post", side_effect=publish):
                return await threads_handler.post_to_threads(root_text="root", replies=["r1"])

    @pytest.mark.parametrize("error_type", [httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ReadError])
    async def test_a_transport_failure_on_the_publish_step_may_be_live(self, error_type):
        request = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish")
        outcome = await self._post(error_type("x", request=request))
        assert (outcome.posted, outcome.uncertain) == (0, True)

    async def test_a_failure_creating_the_container_is_not(self):
        request = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
        outcome = await self._post(httpx.ReadTimeout("x", request=request))
        assert (outcome.posted, outcome.uncertain) == (0, False)

    def test_a_dropped_connection_on_a_reply_publish_may_be_live(self):
        request = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads_publish")
        assert threads_handler.publish_may_be_live(httpx.RemoteProtocolError("x", request=request))
        assert not threads_handler.publish_may_be_live(httpx.ConnectError("x", request=request))


class TestRootMayBeLive:
    """A wrong "not live" verdict releases the day's marker and a replay posts a second public root."""

    def test_a_failure_with_no_known_request_may_be_live(self):
        from adapters.threads import _root_may_be_live

        # e.g. the publish response could not be parsed after the root went up
        assert _root_may_be_live(ValueError("bad JSON in the publish response")) is True

    def test_a_container_or_rate_limit_failure_is_not_live(self):
        import httpx

        from adapters.threads import _root_may_be_live

        request = httpx.Request("POST", "https://graph.threads.net/v1.0/me/threads_publish")
        limited = httpx.HTTPStatusError("429", request=request, response=httpx.Response(429, request=request))
        assert _root_may_be_live(limited) is False


class TestLandedDetached:
    @staticmethod
    def _client(code: int, body: dict) -> MagicMock:
        client = MagicMock()
        client.get = AsyncMock(return_value=httpx.Response(code, json=body))
        return client

    @pytest.mark.asyncio
    async def test_only_an_explicit_is_reply_false_reads_as_standalone(self):
        # The operator is told to delete a standalone post: a reply Threads did not describe must not be one.
        assert await real_landed_detached(self._client(200, {"is_reply": False}), "t", "m") is True
        assert await real_landed_detached(self._client(200, {}), "t", "m") is False
        assert await real_landed_detached(self._client(200, {"is_reply": True}), "t", "m") is False
        assert await real_landed_detached(self._client(500, {}), "t", "m") is False


@pytest.mark.asyncio
async def test_a_publish_step_5xx_is_never_retried_even_when_it_names_code_24(monkeypatch):
    # The reply may be live behind a 5xx; a retry would post the story twice.
    monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
    publishes = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal publishes
        if request.method == "GET":
            return httpx.Response(200, json={"status": "FINISHED"})
        if request.url.path.endswith("/threads_publish"):
            publishes += 1
            return httpx.Response(500, json={"error": {"code": 24, "error_subcode": 4279009}})
        return httpx.Response(200, json={"id": "c1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await threads_handler._publish_reply_with_retry(client, "u", "tok", "story", "root")
    assert publishes == 1


@pytest.mark.parametrize("body", [b"<html>busy</html>", b"[]"])
async def test_a_status_body_that_is_not_a_status_object_still_publishes(body):
    req = httpx.Request("GET", "https://graph.threads.net/v1.0/c1")
    client = MagicMock()
    client.get = AsyncMock(return_value=httpx.Response(200, request=req, content=body))
    with patch.object(threads_handler, "_create_container", new=AsyncMock(return_value="c1")):
        with patch.object(threads_handler, "_publish_container", new=AsyncMock(return_value="p1")) as publish:
            assert await threads_handler._publish_post(client, "u", "tok", text="t") == "p1"
    publish.assert_awaited_once()


def test_the_publish_reserve_covers_one_full_reply_ladder():
    t = threads_handler
    ladder = t.THREADS_REPLY_RETRY_ATTEMPTS * (t.THREADS_MEDIA_PROCESS_WAIT_SEC + t.THREADS_REPLY_RETRY_BACKOFF_SEC)
    assert t.THREADS_PUBLISH_RESERVE_SEC >= ladder


async def test_a_reply_retry_that_cannot_finish_before_the_deadline_is_not_started(monkeypatch):
    """Without the indexing window, the caller's deadline is what keeps five reply ladders inside the Lambda."""
    monkeypatch.setattr(threads_handler, "THREADS_REPLY_RETRY_BACKOFF_SEC", 0)
    req = httpx.Request("POST", "https://graph.threads.net/v1.0/u/threads")
    resp = httpx.Response(400, request=req, json={"error": {"code": 24, "error_subcode": 4279009}})
    publish = AsyncMock(side_effect=httpx.HTTPStatusError("media not found", request=req, response=resp))
    with patch.object(threads_handler, "_publish_post", new=publish):
        with pytest.raises(httpx.HTTPStatusError):
            await threads_handler._publish_reply_with_retry(
                MagicMock(), "u", "t", "text", "root", deadline=time.monotonic() + 5
            )
        assert publish.await_count == 1
        publish.reset_mock()
        with pytest.raises(httpx.HTTPStatusError):
            await threads_handler._publish_reply_with_retry(
                MagicMock(), "u", "t", "text", "root", deadline=time.monotonic() + 3600
            )
        assert publish.await_count == threads_handler.THREADS_REPLY_RETRY_ATTEMPTS


def test_a_failed_post_set_carries_metas_error_code_not_its_message():
    import httpx

    from adapters.threads import meta_error

    request = httpx.Request("POST", "https://graph.threads.net/v1.0/me/threads")
    response = httpx.Response(
        400,
        json={
            "error": {
                "message": "Error validating access token: secret detail",
                "type": "OAuthException",
                "code": 190,
                "error_subcode": 463,
            }
        },
        request=request,
    )
    error = meta_error(httpx.HTTPStatusError("x", request=request, response=response))
    assert error == "HTTP 400, code 190, subcode 463, OAuthException"


@pytest.mark.asyncio
async def test_insights_skip_a_post_without_an_id():
    # One id-less post raised KeyError out of the loop and the run lost every row.
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/insights"):
            return httpx.Response(200, json={"data": [{"name": "views", "values": [{"value": 7}]}]})
        if request.url.path.endswith("/threads") or request.url.path.endswith("/replies"):
            return httpx.Response(
                200, json={"data": [{"text": "no id"}, {"id": "p1", "timestamp": "2026-12-19T10:00:00+0000"}]}
            )
        return httpx.Response(404, json={})

    transport = httpx.MockTransport(handle)
    real_client = httpx.AsyncClient
    with patch.object(threads_handler, "resolve_secret", return_value="tok"):
        with patch.object(threads_handler.httpx, "AsyncClient", new=lambda *a, **kw: real_client(transport=transport)):
            rows = await threads_handler.recent_post_insights(7, now=datetime(2026, 12, 19, 12, tzinfo=UTC))
    assert rows and all(r["id"] == "p1" for r in rows)
