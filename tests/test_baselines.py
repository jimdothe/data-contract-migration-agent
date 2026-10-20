import json

import duckdb
import pytest

from dcma.acquire import ROOT
from dcma.oracle import load_cases, run_case, validate_baseline


@pytest.mark.parametrize("project", ["tpch001", "mrr001"])
def test_baseline_artifacts_and_successful_build(project):
    path, config, manifest = validate_baseline(project)
    results = json.loads((path / "target/run_results.json").read_text())
    assert all(row["status"] in ("success", "pass") for row in results["results"])
    models = {
        node["name"] for node in manifest["nodes"].values() if node["resource_type"] == "model"
    }
    assert models == set(config["model_order"])
    catalog = json.loads((path / "target/catalog.json").read_text())
    assert all(node["columns"] for node in catalog["nodes"].values())
    assert not catalog["errors"]


def test_mrr_uses_original_rows_and_excludes_prebuilt_answers():
    path, config, _ = validate_baseline("mrr001")
    with duckdb.connect(str(path / config["database_file"]), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM subscription_periods").fetchone()[0] == 121
        assert con.execute("SELECT count(*) FROM customer_revenue_by_month").fetchone()[0] == 358
        assert "mrr" not in {row[0] for row in con.execute("SHOW TABLES").fetchall()}


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c["request"]["request_id"])
def test_independent_execution_oracle(case, tmp_path):
    result = run_case(case, tmp_path)
    assert result["passed"], result
    if case.get("challenge"):
        assert all(value["status"] == "unchanged" for value in result["ddl_only_outcomes"].values())
        assert result["challenge"]["changed_source_rows"] > 0


def test_benchmark_inputs_still_match_download_checksums():
    from dcma.acquire import digest

    lock = json.loads((ROOT / "reports/source-lock.json").read_text())
    for record in lock["archives"][0]["extracted"]:
        assert digest(ROOT / ".data" / record["file"]) == record["sha256"]
