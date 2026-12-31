"""Live HTTP API and static frontend integration tests for PolicyLens V3."""

import json
import threading
import urllib.request

from backend.server import create_server


def test_v3_live_server_api_and_static_frontend() -> None:
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "PolicyLens — Evidence-based policy retrieval" in html

        with urllib.request.urlopen(f"{base}/api/policies") as resp:
            assert resp.status == 200
            policies = json.loads(resp.read().decode("utf-8"))
            assert len(policies) == 48

        req = urllib.request.Request(
            f"{base}/api/query",
            data=json.dumps({"question": "What is the minimum DSCR for MSME working capital?"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["v3"]["state"] == "SUPPORTED"
            assert payload["v3"]["citation"]["clause_id"] == "POL-MSME-01"
            assert payload["v3"]["citation_validation"]["semantic_sufficient"] is True
            assert "v1" in payload and "v2" in payload
    finally:
        server.shutdown()
        server.server_close()
