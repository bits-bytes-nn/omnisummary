"""Read back what the digest has already published, for OpenClaw and other local callers.

`digest [DATE]` prints that day's lead and stories; `trends` prints the tracked cross-day trends,
strongest first, each with its latest evidence only. Read-only and free (no model call). Prints exactly ONE JSON
object on stdout; logs go to stderr. Exit codes: 0 succeeded (also when nothing is stored), 1 failed, 2 rejected
input.

By default the read runs on the research AgentCore Runtime with the `.env` client credentials, so no AWS login
is needed; `--local` reads in this process on the local AWS profile instead.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# Same reason as research_cli: botocore at DEBUG logs the session token.
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

from adapters.agentcore_runtime import RuntimeClientError, invoke_research_runtime  # noqa: E402

LOCAL = "--local"


def run_remote(argv: list[str]) -> tuple[dict[str, Any], int]:
    try:
        return invoke_research_runtime({"action": "recall", "argv": argv})
    except RuntimeClientError as e:
        # A read is safe to repeat: say so, unlike a research run that may post.
        return {"status": "failed", "kind": "", "error": f"The research Runtime could not answer the read: {e}"}, 1


def main() -> None:
    from entrypoints.research_contract import with_env_edition

    argv = with_env_edition(sys.argv[1:])
    if LOCAL in argv:
        from entrypoints import recall_run

        result, code = recall_run.run([a for a in argv if a != LOCAL])
    else:
        result, code = run_remote(argv)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(code)


if __name__ == "__main__":
    main()
