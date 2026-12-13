"""One deep-research run: the agent, its delivery checks and the one JSON result. Shared by the local CLI
(`research_cli.py --local`) and the AgentCore Runtime server (`entrypoints/research_runtime.py`), so both
answer with exactly the same object. Exit codes: 0 succeeded, 1 failed, 2 rejected input."""

from __future__ import annotations

import threading
import time
from typing import Any

from adapters.aws import SecretUnavailableError, resolve_secret
from adapters.research_agent import create_research_agent, research_run_limits
from adapters.threads import THREADS_PUBLISH_BUDGET_SEC, ThreadsPreview
from application.research import MARKDOWN, THREADS, DeliveryContext, request_context
from domain.formatting import citation_key, extract_urls
from entrypoints import bootstrap
from entrypoints.research_contract import (
    DEFAULT_OUTPUT_DIR,
    EXIT_FAILED,
    EXIT_OK,
    EXIT_REJECTED,
    PREVIEW,
    ArgumentError,
    empty_result,
    parse_args,
    rejected,
    report_name,
    save_report,
)
from shared import Config, ModelStage, logger
from shared.models import LanguageModelInfo

__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_REJECTED",
    "PREVIEW",
    "ArgumentError",
    "empty_result",
    "parse_args",
    "rejected",
    "report_name",
    "run",
    "save_report",
]


def _usage(result: Any, model_info: LanguageModelInfo) -> dict[str, Any]:
    """Token usage the Strands run accumulated, and its price. `input_tokens` here is UNCACHED input
    (Bedrock's raw count), where the pipeline's `LLM usage input=` includes cache reads and writes."""
    metrics = getattr(result, "metrics", None)
    usage = dict(getattr(metrics, "accumulated_usage", {}) or {})
    tool_metrics = getattr(metrics, "tool_metrics", {}) or {}
    uncached = usage.get("inputTokens", 0)
    cache_read = usage.get("cacheReadInputTokens", 0)
    cache_write = usage.get("cacheWriteInputTokens", 0)
    price = model_info.price
    usd = (
        price.usd(
            input_tokens=uncached + cache_read + cache_write,
            output_tokens=usage.get("outputTokens", 0),
            cache_read=cache_read,
            cache_write=cache_write,
        )
        if price
        else None
    )
    return {
        "input_tokens": uncached,
        "output_tokens": usage.get("outputTokens", 0),
        "cache_read_input_tokens": cache_read,
        "cache_write_input_tokens": cache_write,
        "usd": round(usd, 4) if usd is not None else None,
        "cycles": int(getattr(metrics, "cycle_count", 0) or 0),
        "tool_calls": {name: getattr(m, "call_count", 0) for name, m in tool_metrics.items()},
    }


def _log_usage(usage: dict[str, Any], model: str) -> None:
    """The agent's spend as the same `LLM usage` line every pipeline call logs, so scripts/cost_report.py counts
    research runs too (the Runtime logged only their Tavily credits). `input` includes cache reads and writes,
    like the pipeline's line."""
    usd = usage.get("usd")
    logger.info(
        "LLM usage stage=%s model=%s input=%d output=%d cache_read=%d cache_write=%d usd=%s",
        ModelStage.RESEARCH.value,
        model,
        usage["input_tokens"] + usage["cache_read_input_tokens"] + usage["cache_write_input_tokens"],
        usage["output_tokens"],
        usage["cache_read_input_tokens"],
        usage["cache_write_input_tokens"],
        f"{usd:.4f}" if usd is not None else "unpriced",
    )


def _title(markdown: str) -> str:
    for line in markdown.splitlines():
        if line.strip():
            return line.strip().lstrip("#").strip()
    return ""


def _threads_result(delivery: DeliveryContext) -> dict[str, Any] | None:
    if not delivery.publish_threads:
        return None
    stats = delivery.threads_stats
    return {
        "published": THREADS in delivery.delivered_channels,
        "partial": THREADS in delivery.partial_channels,
        "posts_delivered": stats.delivered,
        "posts_rendered": stats.rendered,
        "dropped": stats.dropped,
        "trimmed": stats.trimmed,
    }


# Strands' stop_reason for a run ended through Agent.cancel.
CANCELLED = "cancelled"


def _run_until_deadline(agent: Any, prompt: str, config: Config, deadline: float) -> Any:
    """Run the agent, stopping it at the wall-clock deadline: the SDK's limits bound turns and tokens,
    never time. The deadline sets the invocation's cancel_signal (Strands' hook for an outside timeout),
    which stops the loop at its next safe point (mid model response or before the next tool), never inside a
    running Python tool, so a deliver_report in flight finishes; the run then ends with stop_reason
    'cancelled'. A thread can only start with THREADS_PUBLISH_BUDGET_SEC left (publish_by)."""
    cancel = threading.Event()
    timer = threading.Timer(max(0.0, deadline - time.monotonic()), cancel.set)
    timer.daemon = True
    timer.start()
    try:
        return agent(prompt, limits=research_run_limits(config), cancel_signal=cancel)
    finally:
        timer.cancel()


def run(argv: list[str] | None = None) -> tuple[dict[str, Any], int]:
    try:
        args = parse_args(argv)
    except ArgumentError as e:
        return rejected(f"Invalid arguments: {e}")
    topic = args.topic.strip()
    if not topic:
        return rejected("The topic is empty.")
    result = empty_result(topic)

    try:
        config = Config.load(args.edition or None)
    except Exception as e:
        # Still one JSON object on stdout: the caller (the OpenClaw skill) parses it either way.
        result["error"] = f"Config could not be loaded: {type(e).__name__}: {e}"
        return result, EXIT_FAILED
    result["model"] = config.models.for_stage(ModelStage.RESEARCH)
    started = time.monotonic()
    max_seconds = config.agent.research_max_seconds
    delivery = DeliveryContext(
        publish_threads=args.publish in (THREADS, PREVIEW),
        config=config,
        publish_by=started + max_seconds - THREADS_PUBLISH_BUDGET_SEC,
    )
    preview = ThreadsPreview() if args.publish == PREVIEW else None
    allowed = "ALLOWED" if delivery.publish_threads else "NOT allowed"
    prompt = f"{topic}\n\n[DELIVERY] Threads publishing: {allowed}."

    try:
        tavily_key = resolve_secret("TAVILY_API_KEY", "tavily-api-key", strict=True)
    except SecretUnavailableError as e:
        result["error"] = f"TAVILY_API_KEY could not be read: {e}"
        return result, EXIT_FAILED
    if not tavily_key:
        # Web search, page reads and community search all go through Tavily: without it the agent
        # wrote from background knowledge and the run still reported success.
        result["error"] = "TAVILY_API_KEY is not configured (env or SSM)."
        return result, EXIT_FAILED

    warnings: list[str] = result["warnings"]
    run_error: str | None = None
    markdown = ""
    with request_context(delivery):
        try:
            # Inside the try: building the ports opens AWS sessions, and a failure must still print the JSON.
            delivery.ports = bootstrap.research_ports(config)
            if preview is not None:
                delivery.ports.threads = preview
            agent = create_research_agent(config)
            run_result = _run_until_deadline(agent, prompt, config, started + max_seconds)
        except Exception as e:
            # Still report what already happened: a thread posted before the failure is live, and a
            # caller that can't see it re-runs and posts it twice.
            logger.error("Research run failed: %s", e, exc_info=True)
            run_error = f"{type(e).__name__}: {e}"
            markdown = delivery.report if MARKDOWN in delivery.delivered_channels else ""
        else:
            research_model = config.models.for_stage(ModelStage.RESEARCH)
            result["usage"] = _usage(run_result, config.models.info(research_model))
            _log_usage(result["usage"], research_model)
            sources = delivery.ports.sources if delivery.ports else None
            # Hosts that refused a read or market call, by host: the Runtime reads from a datacenter address.
            result["usage"]["refused_hosts"] = dict(sources.refused) if sources is not None else {}
            result["stop_reason"] = str(getattr(run_result, "stop_reason", "") or "")
            markdown = delivery.report
            if MARKDOWN not in delivery.delivered_channels:
                # The agent answered without submitting through deliver_report, so its citations were
                # never checked against what the tools returned. Use the answer, and say so.
                markdown = str(run_result).strip()
                if result["stop_reason"].startswith("limit_"):
                    run_error = (
                        f"The run stopped at its budget cap ({result['stop_reason']}) before submitting a report."
                    )
                warnings.append(
                    "The agent did not submit the report through deliver_report; its citations are unchecked."
                )
                unverified = [u for u in extract_urls(markdown) if citation_key(u, delivery.seen_urls) is None]
                if unverified:
                    # The citation guard never saw this answer: a URL no tool returned may be invented.
                    run_error = (
                        run_error or f"The report cites URLs no tool returned: {', '.join(dict.fromkeys(unverified))}"
                    )

    if result["stop_reason"] == CANCELLED:
        warnings.append(
            f"The run reached its {max_seconds}-second deadline (agent.research_max_seconds) and was stopped; "
            "the report may be partial."
        )
        if MARKDOWN not in delivery.delivered_channels and run_error is None:
            run_error = f"The run reached its {max_seconds}-second deadline before submitting a report."
    if delivery.last_refusal == "out of time":
        warnings.append("The Threads thread was not posted: too little of the run's time was left to post it safely.")
    if delivery.fact_check_skipped:
        warnings.append("The Threads fact check could not run; the thread went out without it.")
    if result["stop_reason"].startswith("limit_") and run_error is None:
        warnings.append(f"The run stopped at its budget cap ({result['stop_reason']}); the report may be partial.")
    result["threads"] = _threads_result(delivery)
    if preview is not None and result["threads"] is not None:
        result["threads"].update(preview=True, posts=preview.posts, with_image=preview.with_image)
    result["images"] = [
        {"image_url": a.image_url, "source_url": a.source_url, "content_type": a.content_type}
        for a in delivery.staged_images
    ]
    if not markdown:
        result["error"] = run_error or "The agent produced no report."
        return result, EXIT_FAILED
    result.update(
        title=_title(markdown),
        markdown=markdown,
        sources=list(dict.fromkeys(extract_urls(markdown))),
    )
    try:
        result["markdown_path"] = str(save_report(markdown, topic, args.output_dir, config.aws.timezone))
    except OSError as e:
        # The thread may already be live: the caller must still get the JSON that says so.
        warnings.append(f"Could not save the report file: {type(e).__name__}")
        result["markdown_path"] = None
    if run_error:
        result["error"] = run_error
        return result, EXIT_FAILED
    threads = result["threads"]
    if threads is not None and not threads["published"]:
        result["error"] = "Threads publishing was requested but did not complete."
        if not delivery.threads_attempted and delivery.last_refusal:
            warnings.append(
                f"Nothing was posted: every submission of the thread was sent back (last: {delivery.last_refusal})."
            )
        return result, EXIT_FAILED
    if threads is not None and threads["posts_delivered"] < threads["posts_rendered"]:
        warnings.append("Some Threads posts did not land.")
    result["status"] = "succeeded"
    return result, EXIT_OK
