"""Standalone repository, counterexample, and API integration tests."""

import json
import threading
import urllib.request
from pathlib import Path

import pytest

from backend.numerical import verify_numbers_against_source
from backend.server import create_server

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_external_phase_dependencies_in_source() -> None:
    for folder in ("backend", "baselines", "evaluation", "frontend"):
        for path in (_REPO_ROOT / folder).rglob("*.py"):
            content = path.read_text(encoding="utf-8")
            assert "Phase_2" not in content, f"External Phase_2 reference in {path}"
            assert "Phase_3" not in content, f"External Phase_3 reference in {path}"
            assert "Inferova_Engineering_Review" not in content, f"External workspace ref in {path}"


@pytest.mark.parametrize(
    ("source", "bad_expected"),
    [
        ("10 months", ["10%"]),
        ("180%", ["80%"]),
        ("30 years", ["30 days"]),
        ("INR 50 lakh", ["INR 50 crore"]),
        ("10%", ["10% to 20%"]),
        ("10% fee, 20% interest", ["20% fee"]),
        ("under 10%", ["above 10%"]),
    ],
)
def test_all_seven_numerical_counterexamples(source: str, bad_expected: list[str]) -> None:
    ok, missing = verify_numbers_against_source(source, bad_expected)
    assert ok is False
    assert missing == bad_expected


def test_evaluation_endpoint_and_missing_results_handling(tmp_path: Path) -> None:
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/evaluation") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert "ALL_48" in data["experiments"]
            assert "ACTIVE_46" in data["experiments"]
    finally:
        server.shutdown()

    missing_eval = tmp_path / "does_not_exist.json"
    server2 = create_server(host="127.0.0.1", port=0, eval_path=missing_eval)
    port2 = server2.server_address[1]
    thread2 = threading.Thread(target=server2.serve_forever, daemon=True)
    thread2.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port2}/api/evaluation") as resp:
            assert resp.status == 200
            data2 = json.loads(resp.read().decode("utf-8"))
            assert data2["status"] == "not_yet_run"
    finally:
        server2.shutdown()
