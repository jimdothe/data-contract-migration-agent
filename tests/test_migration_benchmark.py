"""Migration evaluation selection/provenance tests; no model inference is performed."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from dcma import benchmark
from dcma.agent import Budget, ProviderError
from dcma.oracle import load_cases
from dcma.workspace import Project


@pytest.fixture
def selected():
    return load_cases()[:1]


@pytest.fixture
def projects():
    return {name: Project.benchmark(name) for name in ("tpch001", "mrr001")}


def test_rules_suite_is_zero_model_with_scoped_provenance(monkeypatch, selected, projects):
    monkeypatch.setattr(
        benchmark,
        "create_provider",
        lambda *a, **k: pytest.fail("Rules cannot construct a model provider"),
    )
    result = benchmark.run_suite(selected, projects, "rules")
    assert result["provider"] is None and result["model"] is None
    assert result["operations"]["completed_input_tokens"] == 0
    assert result["operations"]["usage_complete"]
    assert result["operations"]["external_api_cost_usd"] == 0
    provenance = result["provenance"]
    assert provenance["measurement_integrity_valid"]
    assert provenance["registered_projects_unchanged"]
    assert provenance["selection"]["case_ids"] == [selected[0]["request"]["request_id"]]
    assert "src/dcma/providers.py" in provenance["source"]["files"]
    assert "src/dcma/nlq/providers.py" in provenance["source"]["files"]
    assert provenance["dependencies"]["installed_distributions"]["pydantic"]
    assert "hermetic" in provenance["source"]["limitation"]


def test_llm_suite_requires_explicit_opt_in_before_work(monkeypatch, selected, projects):
    monkeypatch.setattr(benchmark, "source_provenance", lambda: pytest.fail("Work started"))
    with pytest.raises(ValueError, match="allow_model_calls"):
        benchmark.run_suite(selected, projects, "workflow")


def test_llm_defaults_to_local_provider_and_preserves_positional_api(
    monkeypatch, selected, projects
):
    calls = []
    provider = SimpleNamespace(
        model="qwen3:8b",
        input_tokens=0,
        output_tokens=0,
        usage_unavailable_calls=0,
        metadata={
            "provider": "ollama",
            "model": "qwen3:8b",
            "preflight_verified": True,
            "model_digest": "a" * 64,
            "num_ctx": 16384,
            "ollama_version": "offline-test",
        },
    )

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return provider

    real_run = benchmark.run_agent

    def offline_run(investigation, strategy, actual_provider, budget, *, on_event, evidence_mode):
        assert strategy == "workflow" and actual_provider is provider
        assert budget.max_request_seconds == 5 and evidence_mode == "full"
        result = real_run(investigation, "rules", on_event=on_event)
        provider.input_tokens = 100
        provider.output_tokens = 20
        result["metrics"].update(input_tokens=100, output_tokens=20, cost_usd=None)
        return result

    monkeypatch.setattr(benchmark, "create_provider", factory)
    monkeypatch.setattr(benchmark, "run_agent", offline_run)
    result = benchmark.run_suite(
        selected,
        projects,
        "workflow",
        None,
        Budget(max_request_seconds=5),
        None,
        None,
        allow_model_calls=True,
        evidence_mode="full",
    )
    assert calls == [(("ollama", None), {"ollama_host": None, "num_ctx": 16384, "think": False})]
    assert result["model"] == "qwen3:8b"
    assert result["provider_metadata"][0]["model_digest"] == "a" * 64
    assert result["operations"]["completed_input_tokens"] == 100
    assert result["settings"]["budget"]["max_request_seconds"] == 5


def test_unknown_failure_tokens_remain_lower_bounds_without_retry(monkeypatch, selected, projects):
    provider = SimpleNamespace(
        model="qwen3:8b",
        input_tokens=0,
        output_tokens=0,
        usage_unavailable_calls=0,
        metadata={"provider": "ollama", "model": "qwen3:8b"},
    )
    calls = []
    monkeypatch.setattr(benchmark, "create_provider", lambda *a, **k: provider)

    def fail(*args, **kwargs):
        calls.append(1)
        provider.input_tokens = 107
        provider.output_tokens = 13
        provider.usage_unavailable_calls = 1
        raise ProviderError("USAGE_UNAVAILABLE", "Private response body must not be serialized")

    monkeypatch.setattr(benchmark, "run_agent", fail)
    result = benchmark.run_suite(selected, projects, "workflow", allow_model_calls=True)
    assert calls == [1]
    assert result["scores"]["submitted_cases"] == 0
    assert result["scores"]["total_cases"] == 1
    assert result["operations"]["failed_observed_input_tokens"] == 107
    assert result["operations"]["failed_observed_output_tokens"] == 13
    assert result["operations"]["usage_unavailable_calls"] == 1
    assert result["operations"]["usage_complete"] is False
    assert result["operations"]["total_cost_usd"] is None
    assert "Private response" not in json.dumps(result)


def test_source_change_marks_measurement_invalid(monkeypatch, selected, projects):
    snapshots = iter(
        [
            {"files": {"source.py": "a"}, "aggregate_sha256": "a"},
            {"files": {"source.py": "b"}, "aggregate_sha256": "b"},
        ]
    )
    monkeypatch.setattr(benchmark, "source_provenance", lambda: next(snapshots))
    result = benchmark.run_suite(selected, projects, "rules")
    assert not result["provenance"]["source_unchanged"]
    assert not result["provenance"]["measurement_integrity_valid"]


def test_registered_database_change_marks_measurement_invalid(monkeypatch, selected, projects):
    changed = {"value": False}
    original_hash = benchmark.sha256_file
    original_run = benchmark.run_agent
    target = projects[selected[0]["request"]["project_id"]].database.path

    def report_then_change(*args, **kwargs):
        result = original_run(*args, **kwargs)
        changed["value"] = True
        return result

    monkeypatch.setattr(benchmark, "run_agent", report_then_change)
    monkeypatch.setattr(
        benchmark,
        "sha256_file",
        lambda path: "b" * 64 if changed["value"] and path == target else original_hash(path),
    )
    result = benchmark.run_suite(selected, projects, "rules")
    assert not result["provenance"]["registered_projects_unchanged"]
    assert not result["provenance"]["measurement_integrity_valid"]


@pytest.mark.parametrize(
    "options",
    [
        {"input_price": 1.0},
        {"input_price": float("nan"), "output_price": 1},
        {"input_price": -1, "output_price": 0},
        {"allow_model_calls": "yes"},
    ],
)
def test_invalid_settings_rejected_before_work(selected, projects, options):
    with pytest.raises(ValueError):
        benchmark.run_suite(selected, projects, "rules", **options)


def test_duplicate_selected_ids_rejected(selected, projects):
    with pytest.raises(ValueError, match="unique"):
        benchmark.run_suite(selected * 2, projects, "rules")


def test_cli_llm_requires_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(
        benchmark, "run_suite", lambda *a, **k: pytest.fail("Model calls unauthorized")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--strategy", "workflow", "--output", str(tmp_path / "fresh.json")],
    )
    with pytest.raises(SystemExit) as failure:
        benchmark.main()
    assert failure.value.code == 2
    assert not (tmp_path / "fresh.json").exists()


def test_cli_refuses_existing_outputs_before_work(monkeypatch, tmp_path):
    frozen = tmp_path / "frozen.json"
    frozen.write_text("preserve original bytes")
    monkeypatch.setattr(benchmark, "run_suite", lambda *a, **k: pytest.fail("Should not run"))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(frozen)])
    with pytest.raises(SystemExit) as failure:
        benchmark.main()
    assert failure.value.code == 2
    assert frozen.read_text() == "preserve original bytes"


def test_cli_refuses_same_output_and_summary(monkeypatch, tmp_path):
    path = tmp_path / "fresh.json"
    monkeypatch.setattr(
        sys, "argv", ["benchmark", "--output", str(path), "--summary-output", str(path)]
    )
    with pytest.raises(SystemExit):
        benchmark.main()
    assert not path.exists()


def test_cli_rules_writes_only_fresh_output_paths(monkeypatch, tmp_path, selected, capsys):
    output, summary = tmp_path / "full.json", tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--case",
            selected[0]["request"]["request_id"],
            "--output",
            str(output),
            "--summary-output",
            str(summary),
        ],
    )
    monkeypatch.setattr(benchmark, "create_provider", lambda *a, **k: pytest.fail("Rules"))
    benchmark.main()
    full, compact = json.loads(output.read_text()), json.loads(summary.read_text())
    assert full["scores"]["total_cases"] == compact["scores"]["total_cases"] == 1
    assert compact["settings"]["provider"] is None
    assert compact["provenance"]["measurement_integrity_valid"]
    assert "results" not in compact["scores"]
    capsys.readouterr()


def test_real_catalog_split_metadata_keeps_ordered_json_safe_ids(monkeypatch, projects):
    """Exercise actual catalog case shape with fully fake investigation/scoring."""
    original = json.loads((benchmark.ROOT / "benchmarks/catalog-cases.json").read_text())["cases"]
    cases = [
        next(case for case in original if case["split"] == split)
        for split in ("development", "validation", "held_out_family")
    ]
    base = projects["mrr001"]
    registered = {
        case["request"]["project_id"]: SimpleNamespace(
            manifest_path=base.manifest_path,
            catalog_path=base.catalog_path,
            database=base.database,
            input_recipe_sha256=case["input_recipe_sha256"],
        )
        for case in cases
    }
    monkeypatch.setattr(benchmark, "Workspace", lambda project: SimpleNamespace(project=project))
    monkeypatch.setattr(
        benchmark, "Investigation", lambda workspace, request: SimpleNamespace(request=request)
    )
    monkeypatch.setattr(
        benchmark,
        "run_agent",
        lambda investigation, *a, **k: {
            "assessment": {"request": investigation.request.model_dump()},
            "metrics": {
                "seconds": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0,
                "first_attempt_valid": True,
            },
        },
    )
    monkeypatch.setattr(
        benchmark,
        "score_suite",
        lambda reports, selected, workspaces: {
            "results": [
                {"case_id": case["request"]["request_id"], "success": True} for case in selected
            ],
        },
    )
    result = benchmark.run_suite(cases, registered, "rules")
    assert result["provenance"]["selection"]["case_ids"] == [
        case["request"]["request_id"] for case in cases
    ]
    assert set(result["split_scores"]) == {"development", "validation", "held_out_family"}
    json.dumps(result, allow_nan=False)


def test_all_outputs_serialize_before_any_publication(tmp_path):
    full, summary = tmp_path / "full.json", tmp_path / "summary.json"
    with pytest.raises(TypeError, match="JSON serializable"):
        benchmark.publish_json_outputs([(full, {"valid": True}), (summary, {"invalid": {"set"}})])
    assert not full.exists() and not summary.exists()
    assert list(tmp_path.iterdir()) == []


def test_atomic_publication_refuses_a_racing_writer(monkeypatch, tmp_path):
    output = tmp_path / "result.json"
    original_link = benchmark.os.link

    def competitor(source, destination):
        destination.write_text("competitor bytes")
        original_link(source, destination)

    monkeypatch.setattr(benchmark.os, "link", competitor)
    with pytest.raises(FileExistsError):
        benchmark.publish_json_outputs([(output, {"new": "report"})])
    assert output.read_text() == "competitor bytes"
    assert not list(tmp_path.glob(".dcma-report-*.tmp"))


def test_real_frozen_catalog_identity_reconstructs_every_recipe_without_execution():
    root = benchmark.ROOT
    cases = json.loads((root / "benchmarks/catalog-cases.json").read_text())["cases"]
    records = json.loads((root / "reports/catalog-preparation.json").read_text())["projects"]
    lock = json.loads((root / "benchmarks/catalog-lock.json").read_text())
    identity = benchmark.verify_catalog_build(cases, records, lock)
    assert len(identity["selected_project_recipes"]) == len(lock["eligible_projects"])
    assert identity["historical_runtime_executed_for_this_measurement"] is False
    assert (
        identity["verified_preparation_dependency_lock_sha256"]
        == "562014512b664458fbb56e74396f7d28a61f26bcd40c050e4ef36dc6fd79eeb8"
    )


def test_catalog_case_recipe_cannot_be_rewritten_to_current_lock():
    import copy

    root = benchmark.ROOT
    cases = copy.deepcopy(
        json.loads((root / "benchmarks/catalog-cases.json").read_text())["cases"][:1]
    )
    records = json.loads((root / "reports/catalog-preparation.json").read_text())["projects"]
    lock = json.loads((root / "benchmarks/catalog-lock.json").read_text())
    cases[0]["input_recipe_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="Selected case differs"):
        benchmark.verify_catalog_build(cases, records, lock)


def test_recipe_explicit_build_lock_is_separate_from_current_runtime(monkeypatch, tmp_path):
    from dcma import catalog_prepare

    record = json.loads((benchmark.ROOT / "reports/catalog-preparation.json").read_text())[
        "projects"
    ][0]
    # Recipe identity must not depend on the optional expanded catalog cache.
    catalog_root = tmp_path / "catalog"
    project_root = catalog_root / "baselines" / record["project_id"]
    project_root.mkdir(parents=True)
    database_path = project_root / record["database_file"]
    with catalog_prepare.duckdb.connect(str(database_path)):
        pass
    monkeypatch.setattr(catalog_prepare, "CATALOG_ROOT", catalog_root)
    frozen = "562014512b664458fbb56e74396f7d28a61f26bcd40c050e4ef36dc6fd79eeb8"
    old = catalog_prepare.recipe_sha256(record, dependency_lock_sha256=frozen)
    monkeypatch.setattr(catalog_prepare, "digest", lambda path: "b" * 64)
    assert catalog_prepare.recipe_sha256(record) != old
    assert catalog_prepare.recipe_sha256(record, dependency_lock_sha256=frozen) == old
    monkeypatch.setattr(catalog_prepare, "verify_prepared", lambda path: None)
    project = catalog_prepare.project_from_record(record, dependency_lock_sha256=frozen)
    assert project.root == project_root
    assert project.database.path == database_path.resolve()
    assert project.input_recipe_sha256 == old


def test_invalid_explicit_recipe_lock_rejected():
    from dcma.catalog_prepare import recipe_sha256

    with pytest.raises(ValueError, match="lowercase SHA256"):
        recipe_sha256({}, dependency_lock_sha256="not a digest")
