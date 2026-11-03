"""Migration context regression tests; not new benchmark questions or labels."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace

import pytest

from dcma.contracts import ChangeRequest
from dcma.evidence_context import (
    ContextBudgetError,
    EvidenceContext,
    build_evidence_context,
    collect_observations,
)
from dcma.investigation import Investigation
from dcma.workspace import Project, Workspace


@pytest.fixture
def inspected():
    investigation = Investigation(
        Workspace(Project.benchmark("mrr001")),
        ChangeRequest(
            request_id="context-interface-test",
            project_id="mrr001",
            table="subscription_periods",
            column="customer_id",
            kind="rename",
            new_name="subscriber_id",
        ),
    )
    return investigation, collect_observations(investigation)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def test_compact_context_keeps_all_models_paths_and_mechanical_labels(inspected):
    investigation, observed = inspected
    context = build_evidence_context(investigation, max_chars=10000, observations=observed)
    EvidenceContext.model_validate(context)
    assert len(encode(context)) <= 10000
    assert context["model_scope_complete"] is True
    assert context["all_required_evidence_inspected"] is True
    assert {item["model"] for item in context["models"]} == set(investigation.workspace.models)
    expected = observed[("mechanical_assessment", None)]
    labels = {finding["model"]: finding["classification"] for finding in expected["findings"]}
    for item in context["models"]:
        assert item["classification"] == labels[item["model"]]
        assert item["dependency_path"] == investigation.paths[item["model"]]
        file = observed[("read_model", item["model"])]
        assert item["source_sha256"] == hashlib.sha256(file["sql"].encode()).hexdigest()
        for citation in item["citations"]:
            assert citation["citation_id"] in file["citation_ids"]
            assert citation["quote"] == file["sql"].splitlines()[citation["line"] - 1]
    independent = next(item for item in context["models"] if item["model"] == "util_months")
    assert independent["dependency_path"] == []
    assert independent["citations"]
    assert any(item["omitted_nonblank_lines"] for item in context["models"])


def test_cached_context_does_not_reread_files_database_or_model(inspected, monkeypatch):
    investigation, observed = inspected

    def forbidden(*_args, **_kwargs):
        pytest.fail("Context compaction must use already inspected observations")

    monkeypatch.setattr(investigation, "dispatch", forbidden)
    monkeypatch.setattr(investigation.workspace, "read_model", forbidden)
    build_evidence_context(investigation, observations=observed)


def test_tiny_context_fails_instead_of_discarding_models(inspected):
    investigation, observed = inspected
    with pytest.raises(ContextBudgetError, match="Required migration evidence"):
        build_evidence_context(investigation, max_chars=1024, observations=observed)


@pytest.mark.parametrize("action", ["read_model", "trace_column"])
def test_missing_or_failed_required_observation_is_not_retrieval_success(inspected, action):
    investigation, observed = inspected
    observed[(action, "util_months")] = {"error": "fixture failure"}
    with pytest.raises(ValueError, match="Every required"):
        build_evidence_context(investigation, observations=observed)


def test_full_source_mode_has_no_line_omissions(inspected):
    investigation, observed = inspected
    context = build_evidence_context(
        investigation, mode="full", max_chars=60000, observations=observed
    )
    assert all(item["omitted_nonblank_lines"] == 0 for item in context["models"])
    assert context["mode"] == "full"


@pytest.mark.parametrize(
    "mutation", ["source", "sql", "line_offset", "trace", "lineage", "citation"]
)
def test_forged_cached_evidence_is_rejected(inspected, mutation):
    investigation, observed = inspected
    observed = copy.deepcopy(observed)
    if mutation == "source":
        observed[("inspect_schema", None)]["column"]["type"] = "FORGED"
    elif mutation == "sql":
        observed[("read_model", "util_months")]["sql"] = "SELECT 42 AS forged"
        observed[("read_model", "util_months")]["citation_ids"] = ["util_months:L1"]
    elif mutation == "line_offset":
        file = observed[("read_model", "util_months")]
        file["sql"] = "\n" + file["sql"]
        file["citation_ids"] = [
            f"util_months:L{i}"
            for i, line in enumerate(file["sql"].splitlines(), 1)
            if line.strip()
        ]
    elif mutation == "trace":
        observed[("trace_column", "util_months")]["used"] = True
    elif mutation == "lineage":
        observed[("lineage", None)]["paths"]["util_months"] = ["invented"]
    else:
        observed[("read_model", "util_months")]["citation_ids"] = ["util_months:L9999"]
    with pytest.raises(ValueError):
        build_evidence_context(investigation, observations=observed)


def test_context_hash_and_selection_are_stable_and_no_extra_corpus_is_included(inspected):
    investigation, observed = inspected
    observed[("read_model", "util_months")]["reference_sql"] = "never-include-this-sentinel"
    first = build_evidence_context(investigation, observations=observed)
    second = build_evidence_context(investigation, observations=observed)
    assert first == second
    assert "never-include-this-sentinel" not in json.dumps(first)
    assert (
        first["context_sha256"]
        == hashlib.sha256(
            encode({key: value for key, value in first.items() if key != "context_sha256"})
        ).hexdigest()
    )


@pytest.mark.parametrize("limit", [True, 0, 140001, float("inf")])
def test_bad_context_limits_rejected_before_inspection(inspected, limit):
    investigation, observed = inspected
    with pytest.raises(ValueError):
        build_evidence_context(investigation, max_chars=limit, observations=observed)


def test_source_whitespace_drift_invalidates_exact_citation_positions(tmp_path):
    original = Project.benchmark("mrr001")
    root = tmp_path / "source-only-copy"
    root.mkdir()
    manifest = json.loads(original.manifest_path.read_text())
    for node in manifest["nodes"].values():
        if node.get("resource_type") != "model":
            continue
        target = root / node["original_file_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((original.root / node["original_file_path"]).read_text())
    workspace = Workspace(replace(original, root=root))
    workspace.read_model("util_months")
    target = root / workspace.nodes[workspace.models["util_months"]]["original_file_path"]
    target.write_text("\n" + target.read_text())
    with pytest.raises(ValueError, match="Model source changed"):
        workspace.validate_snapshot()


def test_current_value_proof_and_policy_are_distinct_from_schema_binding():
    investigation = Investigation(
        Workspace(Project.benchmark("mrr001")),
        ChangeRequest(
            request_id="unit-widening-context",
            project_id="mrr001",
            table="subscription_periods",
            column="monthly_amount",
            kind="type",
            new_type="BIGINT",
        ),
    )
    observed = collect_observations(investigation)
    context = build_evidence_context(investigation, observations=observed, max_chars=24000)
    assert context["allow_lossless_integer_widening"] is True
    consumed = next(
        item for item in context["models"] if item["model"] == "customer_revenue_by_month"
    )
    assert consumed["schema_check"]["status"] == "schema_changed"
    assert consumed["value_check"]["status"] == "equal"
    assert consumed["value_check"]["completed"] is True
    assert consumed["value_check"]["difference_exists"] is False
    assert "raw_values" not in consumed["value_check"]
