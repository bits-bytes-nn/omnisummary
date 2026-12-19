"""Deep research on one AI/ML or investing topic (`--edition invest`), for agents, scripts and terminals.

By default the run happens on Amazon Bedrock AgentCore Runtime: this client takes a token from the stack's
Cognito app client (client credentials, no AWS credentials or SSO) and invokes the Runtime over HTTPS.
`--local` runs the agent in this process on the local AWS profile instead (development and evals).

Prints exactly ONE JSON object on stdout; every log line goes to stderr. Exit codes: 0 succeeded,
1 failed, 2 rejected input. Publishes to Threads only with `--publish threads`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# Third-party loggers stay at WARNING whatever LOG_LEVEL says: at DEBUG, botocore logs request
# headers — the session token included — and the caller may keep this stderr. LOG_LEVEL still drives
# the app's own logger (shared.logger), which has its own stderr handler.
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

from adapters.agentcore_runtime import (  # noqa: E402
    RuntimeClientError,
    RuntimeRunUnknownError,
    invoke_research_runtime,
)
from entrypoints import research_contract  # noqa: E402
from shared import logger  # noqa: E402
from shared.config import MODELS_ENV  # noqa: E402

LOCAL = "--local"


def run_unknown_message(reason: str, *, publishing: bool) -> str:
    """The error for a run that was sent but never answered: say it may still finish, and where it lands."""
    message = (
        f"The research Runtime did not answer ({reason}); the run may still be finishing there. Its report is "
        "kept in the state bucket under <edition prefix>/digest_state/research/<date>-<time>-<id>.md."
    )
    if publishing:
        message += (
            " It may still post the Threads thread: check the account before anything else, and do NOT re-run "
            "or run with --local, which would post it a second time."
        )
    return message


def run_remote(argv: list[str]) -> tuple[dict[str, Any], int]:
    """The same arguments, run on AgentCore Runtime; the report is also saved locally like a local run."""
    try:
        args = research_contract.parse_args(argv)
    except research_contract.ArgumentError as e:
        return research_contract.rejected(f"Invalid arguments: {e}")
    if not args.topic.strip():
        return research_contract.rejected("The topic is empty.", topic="")
    payload = {"topic": args.topic.strip(), "publish": args.publish, "edition": args.edition}
    try:
        result, code = invoke_research_runtime(payload)
    except RuntimeRunUnknownError as e:
        logger.error("Research Runtime call ended without an answer: %s", e)
        failed = research_contract.empty_result(args.topic.strip())
        failed["error"] = run_unknown_message(str(e), publishing=args.publish == "threads")
        return failed, research_contract.EXIT_FAILED
    except RuntimeClientError as e:
        logger.error("Research Runtime call failed: %s", e)
        failed = research_contract.empty_result(args.topic.strip())
        failed["error"] = f"The research Runtime could not be reached: {e}"
        return failed, research_contract.EXIT_FAILED
    if os.environ.get(MODELS_ENV, "").strip():
        # The Runtime runs on its deployed config: the one-run model switch reaches only a --local run.
        result.setdefault("warnings", []).append(f"{MODELS_ENV} is ignored on the Runtime; use --local to run with it")
    if result.get("markdown"):
        try:
            result["markdown_path"] = str(
                research_contract.save_report(result["markdown"], args.topic.strip(), args.output_dir)
            )
        except OSError as e:
            result.setdefault("warnings", []).append(f"Could not save the report file: {type(e).__name__}")
            result["markdown_path"] = None
    return result, code


def run(argv: list[str] | None = None) -> tuple[dict[str, Any], int]:
    argv = research_contract.with_env_edition(list(sys.argv[1:] if argv is None else argv))
    if LOCAL in argv:
        # Imported here: the agent framework is the research extra, which the Runtime client does not need.
        from entrypoints import research_run

        return research_run.run([a for a in argv if a != LOCAL])
    return run_remote(argv)


def main() -> None:
    result, code = run()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(code)


if __name__ == "__main__":
    main()
