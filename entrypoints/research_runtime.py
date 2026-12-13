"""The deep-research agent as an Amazon Bedrock AgentCore Runtime container (HTTP protocol contract):
`POST /invocations` runs one research and answers `{"result": <research JSON>, "exit_code": n}`;
`GET /ping` reports `Healthy`, or `HealthyBusy` while a run is in flight.

The request is `{"topic": "...", "publish": "" | "threads" | "threads-preview", "edition": "" | "invest"}`,
the same choices as the CLI. The report is returned inline and also kept in the edition's state bucket
under `digest_state/research/`. The standard library serves it: the contract is two routes, and the
AgentCore SDK would add a web stack and pin pydantic below this project's version."""

from __future__ import annotations

import json
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from entrypoints import bootstrap, recall_run, research_contract, research_run
from shared import Config, logger

PORT = 8080
REPORTS_KEY = "research"

_running = 0
_lock = threading.Lock()
_non_http_logged = False


def _argv(payload: dict[str, Any], output_dir: Path) -> list[str]:
    argv = ["--output-dir", str(output_dir)]
    if publish := str(payload.get("publish") or ""):
        argv += ["--publish", publish]
    if edition := str(payload.get("edition") or ""):
        argv += ["--edition", edition]
    # After "--", a topic that starts with a dash is still the topic.
    return [*argv, "--", str(payload.get("topic") or "")]


def _keep_report(result: dict[str, Any], edition: str) -> None:
    """The report in the edition's state bucket; a failure is a warning, the caller still gets the result."""
    if not result.get("markdown"):
        return
    try:
        config = Config.load(edition or None)
        key = f"{REPORTS_KEY}/{research_contract.report_name(result.get('topic', ''), config.aws.timezone)}"
        bootstrap.state_store(config).write(key, result["markdown"])
        logger.info("Kept the research report at '%s'", key)
    except Exception as e:
        logger.warning("Could not keep the research report in the state bucket: %s", e)
        result.setdefault("warnings", []).append(f"Could not keep the report in S3: {type(e).__name__}")


def invoke(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("action") == "recall":
        # The free read-back (recall_cli.py): served here so a caller with no AWS credentials gets it too.
        argv = payload.get("argv")
        result, code = recall_run.run([str(a) for a in argv] if isinstance(argv, list) else [])
        return {"result": result, "exit_code": code}
    with tempfile.TemporaryDirectory() as scratch:
        result, code = research_run.run(_argv(payload, Path(scratch)))
    # The scratch copy is gone with the directory; the caller saves its own and S3 keeps one.
    result["markdown_path"] = None
    _keep_report(result, str(payload.get("edition") or ""))
    return {"result": result, "exit_code": code}


def _status() -> str:
    with _lock:
        return "HealthyBusy" if _running else "Healthy"


_HTTP_REQUEST_LINE = re.compile(r"^[A-Z]+ \S+ HTTP/\d\.\d$")


class _Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] == "/ping":
            self._send(200, {"status": _status()})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        global _running
        if self.path.split("?")[0] != "/invocations":
            self._send(404, {"error": "not found"})
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("the request body is not a JSON object")
        except ValueError as e:
            result, code = research_contract.rejected(f"Invalid request: {e}")
            self._send(200, {"result": result, "exit_code": code})
            return
        with _lock:
            _running += 1
        try:
            self._send(200, invoke(payload))
        except Exception as e:
            # research_run.run already answers its own failures; this is a crash around it.
            logger.error("Research invocation crashed: %s", e, exc_info=True)
            failed = research_contract.empty_result(str(payload.get("topic") or ""))
            failed["error"] = f"{type(e).__name__}: {e}"
            self._send(200, {"result": failed, "exit_code": research_contract.EXIT_FAILED})
        finally:
            with _lock:
                _running -= 1

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # The Runtime polls /ping every couple of seconds: about 140 lines a run said nothing.
        if "/ping" in str(args[0] if args else ""):
            return
        # A TLS handshake or a probe on the plain-HTTP port: its raw bytes made the log lines unreadable.
        # ThreadingHTTPServer builds a handler per connection, so the once-only flag lives on the module.
        if not _HTTP_REQUEST_LINE.match(getattr(self, "requestline", "") or ""):
            global _non_http_logged
            if not _non_http_logged:
                _non_http_logged = True
                logger.warning("Ignored a non-HTTP request from %s; later ones are not logged", self.address_string())
            return
        logger.info("%s %s", self.address_string(), format % args)


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", PORT), _Handler)  # noqa: S104 - the Runtime's serving contract
    logger.info("Research runtime listening on :%d", PORT)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
