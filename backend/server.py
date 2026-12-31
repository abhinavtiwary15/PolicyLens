"""Localhost HTTP server for PolicyLens V3 (stdlib http.server + Pydantic v2)."""

from __future__ import annotations

import importlib.util
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend.models import PolicyClause
from backend.retriever import PolicyLensV3Retriever

_V3_ROOT = Path(__file__).resolve().parent.parent
_PHASE2_ROOT = _V3_ROOT.parent.parent / "Phase_2"
_V2_ROOT = _PHASE2_ROOT / "03_PolicyLens_V2"
_V1_ROOT = _V3_ROOT.parent.parent / "05_Engineering_Demo" / "PolicyLens"

if str(_V1_ROOT) not in sys.path:
    sys.path.insert(0, str(_V1_ROOT))

from src.models import PolicyClause as V1PolicyClause  # noqa: E402
from src.policylens import PolicyLensRetriever as V1Retriever  # noqa: E402


def _load_v2_classes():
    models_spec = importlib.util.spec_from_file_location("v2_models_srv", _V2_ROOT / "backend" / "models.py")
    v2_models = importlib.util.module_from_spec(models_spec)
    sys.modules["v2_models_srv"] = v2_models
    models_spec.loader.exec_module(v2_models)

    num_spec = importlib.util.spec_from_file_location("v2_numerical_srv", _V2_ROOT / "backend" / "numerical.py")
    v2_num = importlib.util.module_from_spec(num_spec)
    sys.modules["v2_numerical_srv"] = v2_num
    num_spec.loader.exec_module(v2_num)

    ret_src = (_V2_ROOT / "backend" / "retriever.py").read_text(encoding="utf-8")
    ret_src = ret_src.replace("from .models import", "from v2_models_srv import").replace(
        "from .numerical import", "from v2_numerical_srv import"
    )
    ns: dict[str, Any] = {}
    exec(compile(ret_src, str(_V2_ROOT / "backend" / "retriever.py"), "exec"), ns)
    return v2_models.PolicyClause, ns["PolicyLensV2Retriever"]


V2PolicyClause, PolicyLensV2Retriever = _load_v2_classes()

_DEFAULT_POLICIES_PATH = _V3_ROOT.parent / "03_Datasets" / "policies.json"
_FALLBACK_POLICIES_PATH = _PHASE2_ROOT / "04_Datasets" / "policies.json"
_DEFAULT_EVAL_PATH = _V3_ROOT.parent / "04_Evaluation" / "evaluation_results.json"
_FRONTEND_DIR = _V3_ROOT / "frontend"


class PolicyLensV3AppState:
    """Holds loaded policies and V1, V2, V3 retrievers."""

    def __init__(
        self,
        policies_path: Path | None = None,
        eval_path: Path = _DEFAULT_EVAL_PATH,
    ) -> None:
        resolved_policies = policies_path or (
            _DEFAULT_POLICIES_PATH if _DEFAULT_POLICIES_PATH.is_file() else _FALLBACK_POLICIES_PATH
        )
        raw_policies = json.loads(resolved_policies.read_text(encoding="utf-8"))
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


def make_handler(state: PolicyLensV3AppState) -> type[BaseHTTPRequestHandler]:
    class PolicyLensV3Handler(BaseHTTPRequestHandler):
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
                    self._send_json({"status": "not_yet_run", "datasets": {}})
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
            v2_res = state.v2_retriever.query(question, query_id="LIVE")
            v1_res = state.v1_retriever.query(question, query_id="LIVE")
            self._send_json(
                {
                    "v3": v3_res.model_dump(),
                    "v2": v2_res.model_dump(),
                    "v1": v1_res.model_dump(),
                }
            )

    return PolicyLensV3Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    policies_path: Path | None = None,
    eval_path: Path = _DEFAULT_EVAL_PATH,
) -> ThreadingHTTPServer:
    state = PolicyLensV3AppState(policies_path=policies_path, eval_path=eval_path)
    return ThreadingHTTPServer((host, port), make_handler(state))


def main() -> None:
    server = create_server(host="127.0.0.1", port=8000)
    print("PolicyLens V3 server listening on http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
