"""Policy regression fixtures, not new benchmark records or expected labels."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from dcma.contracts import ChangeRequest
from dcma.investigation import Investigation
from dcma.schema_probe import ModelProbe, ProbeResult
from dcma.value_probe import ModelValueProbe, ValueProbeResult


def investigation(probe, *, new_type="VARCHAR", supported=True, allow_widening=False):
    item = Investigation.__new__(Investigation)
    item.request = ChangeRequest(
        request_id="unit-policy",
        project_id="unit",
        table="source",
        column="a",
        kind="type",
        new_type=new_type,
    )
    item.workspace = SimpleNamespace(
        project=SimpleNamespace(dialect="duckdb", allow_lossless_integer_widening=allow_widening),
        manifest_hash="a" * 64,
        catalog_hash="b" * 64,
        database_hash="c" * 64,
        models={"model": "model.unit.model"},
    )
    item.allow_lossless_integer_widening = allow_widening
    item.source = {"column": {"type": "INTEGER"}}
    item.graph_uncertainty = set()
    item.paths = {"model": ["source.unit.source", "model.unit.model"]}
    item.build_failure_models = set()
    item.probe_schema = lambda: ProbeResult(
        supported=supported,
        reason="Unit schema proof",
        models={"model": probe},
        manifest_sha256="a" * 64,
        catalog_sha256="b" * 64,
        database_sha256="c" * 64,
        request_sha256="d" * 64,
    )
    return item


def usage(*, numeric=False, used=True):
    return {"used": used, "numeric_operation": numeric, "contexts": [], "uncertainty": None}


def changed(before, after):
    return ModelProbe(
        status="schema_changed",
        reason="Isolated output schema changed",
        output_changes=[
            {
                "position": 1,
                "before": {"name": "a", "type": before},
                "after": {"name": "a", "type": after},
            }
        ],
    )


def test_output_contract_impact_does_not_mark_a_build_failure():
    item = investigation(changed("INT", "TEXT"))
    assert item.classify("model", usage())[0] == "confirmed_breaking"
    assert item.build_failure_models == set()


def test_schema_check_contradiction_defeats_numeric_failure_heuristic():
    item = investigation(ModelProbe("schema_unchanged", "CAST shield still binds"))
    label, reason = item.classify("model", usage(numeric=True))
    assert label == "unknown"
    assert "heuristic cannot establish failure" in reason
    assert item.build_failure_models == set()


def test_attributable_binder_failure_can_block_descendants():
    item = investigation(ModelProbe("binding_failure", "Operator cannot bind", build_failed=True))
    assert item.classify("model", usage())[0] == "confirmed_breaking"
    assert item.build_failure_models == {"model"}


def test_signed_integer_widening_still_requires_a_consumer_contract():
    item = investigation(changed("INT", "BIGINT"), new_type="BIGINT")
    assert item.classify("model", usage())[0] == "unknown"


def test_integer_widening_that_changes_decimal_precision_is_a_contract_impact():
    item = investigation(changed("DECIMAL(18, 2)", "DECIMAL(27, 2)"), new_type="BIGINT")
    assert item.classify("model", usage())[0] == "confirmed_breaking"
    assert item.build_failure_models == set()


@pytest.mark.parametrize("status", ["unsupported", "baseline_invalid"])
def test_incomplete_binding_cannot_make_unused_lineage_compatible(status):
    item = investigation(ModelProbe(status, "Incomplete schema check"))
    assert item.classify("model", usage(used=False))[0] == "unknown"


def test_global_abort_invalidates_partial_binding_evidence():
    item = investigation(ModelProbe("schema_unchanged", "Partial result"), supported=False)
    assert item.classify("model", usage(used=False))[0] == "unknown"


def values(item, status="equal", *, supported=True, completed=True, different=False):
    return ValueProbeResult(
        supported=supported,
        reason="Generic policy regression proof",
        models={"model": ModelValueProbe(status, "Unit value check", different, completed)},
        manifest_sha256=item.workspace.manifest_hash,
        catalog_sha256=item.workspace.catalog_hash,
        database_sha256=item.workspace.database_hash,
        request_sha256=hashlib.sha256(
            json.dumps(item.request.model_dump(), sort_keys=True).encode()
        ).hexdigest(),
    )


def test_default_acceptance_requires_completed_snapshot_bound_values():
    item = investigation(changed("INT", "BIGINT"), new_type="BIGINT", allow_widening=True)
    item.probe_values = lambda: values(item)
    assert item.classify("model", usage())[0] == "compatible"


@pytest.mark.parametrize(
    "field,value",
    [
        ("manifest_sha256", "0" * 64),
        ("catalog_sha256", "0" * 64),
        ("database_sha256", "0" * 64),
        ("request_sha256", "0" * 64),
        ("models", {}),
        ("supported", False),
    ],
)
def test_mismatched_or_partial_widening_proof_never_means_compatible(field, value):
    item = investigation(changed("INT", "BIGINT"), new_type="BIGINT", allow_widening=True)
    proof = values(item)
    setattr(proof, field, value)
    item.probe_values = lambda: proof
    assert item.classify("model", usage())[0] == "unknown"


@pytest.mark.parametrize(
    "status,completed,different,label",
    [
        ("equal", False, False, "unknown"),
        ("incomplete", False, None, "unknown"),
        ("unsupported", False, None, "unknown"),
        ("equal", True, True, "unknown"),
        ("changed", True, False, "unknown"),
        ("changed", True, True, "potentially_breaking"),
    ],
)
def test_value_status_must_be_complete_and_consistent(status, completed, different, label):
    item = investigation(changed("INT", "BIGINT"), new_type="BIGINT", allow_widening=True)
    item.probe_values = lambda: values(item, status, completed=completed, different=different)
    assert item.classify("model", usage())[0] == label


@pytest.mark.parametrize("mutation", [False, 1, "true"])
def test_mutated_runtime_policy_fails_before_widening_decision(mutation):
    item = investigation(changed("INT", "BIGINT"), new_type="BIGINT", allow_widening=True)
    item.workspace.project.allow_lossless_integer_widening = mutation
    with pytest.raises(ValueError, match="compatibility policy changed"):
        item.classify("model", usage())
