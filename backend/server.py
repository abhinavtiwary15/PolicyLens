"""Localhost HTTP server for PolicyLens (stdlib http.server + Pydantic v2)."""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend.models import PolicyClause
from backend.retriever import PolicyLensV3Retriever
from baselines.policylens_v1.models import PolicyClause as V1PolicyClause
from baselines.policylens_v1.policylens import PolicyLensRetriever as V1Retriever
from baselines.policylens_v2.models import PolicyClause as V2PolicyClause
from baselines.policylens_v2.retriever import PolicyLensV2Retriever

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_POLICIES_PATH = _PROJECT_ROOT / "datasets" / "policies.json"
_DEFAULT_EVAL_PATH = _PROJECT_ROOT / "results" / "evaluation_results.json"
_FRONTEND_DIR = _PROJECT_ROOT / "frontend"


class PolicyLensAppState:
    """Holds loaded policies, V1/V2/V3 retrievers, and evaluation results."""

    def __init__(
        self,
        policies_path: Path = _DEFAULT_POLICIES_PATH,
        eval_path: Path = _DEFAULT_EVAL_PATH,
    ) -> None:
        raw_policies = json.loads(policies_path.read_text(encoding="utf-8"))
        self.clauses = [PolicyClause.model_validate(item) for item in raw_policies]
        self.v3_retriever = PolicyLensV3Retriever(self.clauses)

        v2_clauses = [V2PolicyClause.model_validate(item) for item in raw_policies]
        self.v2_retriever = PolicyLensV2Retriever(v2_clauses)

        v1_clauses = [
            V1PolicyClause(
                clause_id=c.clause_id,
                section_title=c.policy_title,
                text=c.text,
                version=c.version,
                effective_date=c.effective_date,
                category=c.category,
            )
            for c in self.clauses
            if c.status == "active"
        ]
        self.v1_retriever = V1Retriever(v1_clauses)
        self.eval_path = eval_path


def make_handler(state: PolicyLensAppState) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to `state`."""

    class PolicyLensHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, rel_path: str) -> None:
            clean = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
            target = (_FRONTEND_DIR / clean).resolve()
            if not str(target).startswith(str(_FRONTEND_DIR.resolve())) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return
            mime, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/api/policies":
                self._send_json([c.model_dump() for c in state.clauses])
                return
            if parsed.path == "/api/evaluation":
                if state.eval_path.is_file():
                    self._send_json(json.loads(state.eval_path.read_text(encoding="utf-8")))
                else:
                    self._send_json({"status": "not_yet_run", "experiments": {}})
                return
            self._serve_static(parsed.path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/query":
                self._send_json({"error": "Unknown endpoint"}, status=HTTPStatus.NOT_FOUND)
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
                return

            question = str(data.get("question", ""))
            v3_res = state.v3_retriever.query(question, query_id="LIVE")

            def _safe_query(fn: Any, label: str) -> dict[str, Any]:
                try:
                    return fn(question, query_id="LIVE").model_dump()
                except Exception as exc:
                    return {"available": False, "error": f"{label} unavailable: {exc}"}

            self._send_json(
                {
                    "v3": v3_res.model_dump(),
                    "v2": _safe_query(state.v2_retriever.query, "PolicyLens V2"),
                    "v1": _safe_query(state.v1_retriever.query, "PolicyLens V1"),
                }
            )

    return PolicyLensHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    policies_path: Path = _DEFAULT_POLICIES_PATH,
    eval_path: Path = _DEFAULT_EVAL_PATH,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    state = PolicyLensAppState(policies_path=policies_path, eval_path=eval_path)
    return ThreadingHTTPServer((host, port), make_handler(state))


def main() -> None:
    server = create_server(host="127.0.0.1", port=8000)
    print("PolicyLens listening on http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
