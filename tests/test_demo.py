import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dcma.check import main
from dcma.demo import create_demo
from dcma.workspace import ROOT

CASES = ROOT / "examples/changes"


@pytest.mark.parametrize(
    ("key", "status", "verdict"),
    [
        ("rename", 1, "BLOCK"),
        ("widen", 0, "WITHIN SCOPE COMPATIBLE"),
        ("nullable", 1, "REVIEW REQUIRED"),
        ("constraint", 1, "Source constraint: violated"),
    ],
)
def test_ci_review(key, status, verdict, capsys):
    assert main(["--demo", str(CASES / f"{key}.json")]) == status
    text = capsys.readouterr().out
    assert verdict in text
    assert "customer_revenue.sql:1" in text
    assert "3 models inspected" in text


def test_gate_rejects_bad_inputs_and_redacts(tmp_path, capsys):
    invalid = tmp_path / "bad.json"
    invalid.write_text("private contents")
    link = tmp_path / "linked.json"
    link.symlink_to(CASES / "widen.json")
    assert main(["--demo", str(invalid), str(link), str(CASES / "rename.json")]) == 2
    text = capsys.readouterr().out
    assert text.count("No validated assessment") == 2
    assert "private contents" not in text
    assert "**BLOCK**" in text


def test_untrusted_summary_text(tmp_path, capsys):
    data = json.loads((CASES / "widen.json").read_text())
    data["request_id"] = "\n::error:: <a href='https://example.com'>click</a>"
    path = tmp_path / "request.json"
    path.write_text(json.dumps(data))
    assert main(["--demo", str(path)]) == 0
    text = capsys.readouterr().out
    assert "::error::" not in text and "<a" not in text


def test_demo_replays_match_engine(monkeypatch):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    app = create_demo()
    with TestClient(app, headers={"X-DCMA-Client": "1"}) as client:
        assert client.get("/health").json()["read_only"]
        assert [p["id"] for p in client.get("/api/projects").json()["projects"]] == ["demo"]
        recorded = json.loads((ROOT / "demo/cases.json").read_text())
        assert len(recorded["scenarios"]) == 4
        for case in recorded["scenarios"]:
            response = client.post("/api/investigations", json={"request": case["change"]})
            assert response.status_code == 202
            for _ in range(200):
                job = client.get("/api/investigations/" + response.json()["id"]).json()
                if job["status"] not in ("queued", "running"):
                    break
                time.sleep(0.025)
            assert job["status"] == "completed", job
            result = job["result"]
            assert result["review"]["verdict"] == case["verdict"]
            assert result["review"]["source_constraint_status"] == case["source"]
            assert result["assessment"]["findings"] == case["findings"]
            for finding in case["findings"]:
                assert (
                    recorded["models"][finding["model"]]
                    == (
                        Path(app.state.demo_directory.name)
                        / "warehouse"
                        / finding["evidence"][0]["path"]
                    )
                    .read_text()
                    .strip()
                )
