"""Runtime compatibility-policy tests with generic fixtures, no model calls."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from dcma import benchmark
from dcma.adapters import Database
from dcma.workspace import Project, load_projects


def project(tmp_path, **options):
    root = tmp_path / "project"
    root.mkdir(exist_ok=True)
    manifest, catalog, database = (root / name for name in ("manifest.json", "catalog.json", "db"))
    manifest.write_text("{}")
    catalog.write_text("{}")
    database.write_bytes(b"generic fixture fingerprint; never opened")
    return Project(
        "generic",
        root,
        manifest,
        catalog,
        Database("duckdb://" + str(database)),
        **options,
    )


def test_project_defaults_to_verified_widening_and_preserves_explicit_strict_policy(tmp_path):
    registered = project(tmp_path)
    assert registered.allow_lossless_integer_widening is True
    strict = replace(registered, allow_lossless_integer_widening=False)
    assert strict.allow_lossless_integer_widening is False
    assert replace(strict, project_id="copy").allow_lossless_integer_widening is False
    assert strict.input_recipe_sha256 == registered.input_recipe_sha256


@pytest.mark.parametrize("value", ["true", "false", 0, 1, None, [], {}])
def test_project_policy_requires_exact_bool_not_truthy_or_integer(value, tmp_path):
    with pytest.raises(ValueError, match="must be a boolean"):
        project(tmp_path, allow_lossless_integer_widening=value)


def registration(tmp_path, monkeypatch, value=None, *, omitted=False):
    (tmp_path / "db").write_bytes(b"generic registration fixture; never opened")
    monkeypatch.setenv("DCMA_GENERIC_POLICY_CONNECTION", "duckdb://" + str(tmp_path / "db"))
    item = {
        "id": "registered",
        "project_root": str(tmp_path),
        "connection_env": "DCMA_GENERIC_POLICY_CONNECTION",
    }
    if not omitted:
        item["allow_lossless_integer_widening"] = value
    config = tmp_path / "registry.json"
    config.write_text(json.dumps({"projects": [item]}))
    return config


@pytest.mark.parametrize("value", [True, False])
def test_registry_accepts_explicit_json_booleans(tmp_path, monkeypatch, value):
    config = registration(tmp_path, monkeypatch, value)
    assert load_projects(config)["registered"].allow_lossless_integer_widening is value


def test_registry_policy_is_optional_with_verified_widening_default(tmp_path, monkeypatch):
    config = registration(tmp_path, monkeypatch, omitted=True)
    assert load_projects(config)["registered"].allow_lossless_integer_widening is True


@pytest.mark.parametrize("value", ["true", "false", 0, 1, None, [], {}])
def test_registry_rejects_non_boolean_json_policy_before_constructing_database(
    tmp_path, monkeypatch, value
):
    config = registration(tmp_path, monkeypatch, value)
    monkeypatch.setattr(
        "dcma.workspace.Database", lambda *a, **k: pytest.fail("Invalid policy reached database")
    )
    with pytest.raises(ValueError, match="JSON boolean"):
        load_projects(config)


@pytest.fixture
def offline_suite(tmp_path, monkeypatch):
    registered = project(tmp_path)
    cases = [
        {
            "request": {
                "request_id": name,
                "project_id": "generic",
                "schema_name": "main",
                "table": "source",
                "column": "value",
                "kind": "type",
                "new_type": "BIGINT",
            }
        }
        for name in ("generic-1", "generic-2")
    ]
    monkeypatch.setattr(
        benchmark,
        "source_provenance",
        lambda: {"files": {"generic.py": "frozen"}, "aggregate_sha256": "frozen"},
    )
    monkeypatch.setattr(benchmark, "dependency_provenance", lambda: {"offline": True})
    monkeypatch.setattr(benchmark, "Workspace", lambda p: SimpleNamespace(project=p))
    monkeypatch.setattr(
        benchmark,
        "Investigation",
        lambda w, r: SimpleNamespace(workspace=w, request=r),
    )
    monkeypatch.setattr(
        benchmark,
        "create_provider",
        lambda *a, **k: pytest.fail("No provider or model calls in runtime-policy tests"),
    )
    monkeypatch.setattr(
        benchmark,
        "score_suite",
        lambda reports, selected, workspaces: {
            "submitted_cases": len(reports),
            "total_cases": len(selected),
            "results": [],
        },
    )

    def run(investigation, *a, **k):
        return {
            "assessment": {"request": investigation.request.model_dump()},
            "metrics": {
                "seconds": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0,
                "first_attempt_valid": True,
            },
        }

    monkeypatch.setattr(benchmark, "run_agent", run)
    return cases, {"generic": registered}, run


@pytest.mark.parametrize("allow", [True, False])
def test_benchmark_records_policy_separate_from_data_recipe_and_checks_every_case(
    offline_suite, allow
):
    cases, projects, _ = offline_suite
    projects["generic"].allow_lossless_integer_widening = allow
    result = benchmark.run_suite(cases, projects, "rules")
    expected = {"generic": {"allow_lossless_integer_widening": allow}}
    settings, provenance = result["settings"], result["provenance"]
    assert settings["registered_project_policies"] == expected
    assert provenance["registered_project_policies"] == expected
    assert provenance["registered_project_policies_after"] == {"valid": True, "policies": expected}
    assert provenance["registered_project_policies_unchanged"] is True
    assert provenance["measurement_integrity_valid"] is True
    observations = provenance["registered_project_policies_before_cases"]
    assert [item["case_id"] for item in observations] == ["generic-1", "generic-2"]
    assert all(item["policies"] == expected and item["valid"] for item in observations)
    assert all(
        run["registered_project_policies_after_case"] == {"valid": True, "policies": expected}
        for run in result["runs"]
    )
    assert "policy" not in provenance["registered_projects"]["generic"]
    definition = settings["compatibility_policy"]
    assert definition["default"] is True
    assert len(definition["compatible_requires"]) == 3
    assert "strict-policy" in definition["comparison_boundary"]
    assert result["operations"]["completed_input_tokens"] == 0
    assert result["operations"]["completed_output_tokens"] == 0


@pytest.mark.parametrize("changed", [False, 0, 1, "true", None])
def test_benchmark_policy_mutation_blocks_later_cases_and_invalidates_measurement(
    offline_suite, monkeypatch, changed
):
    cases, projects, original_run = offline_suite
    calls = []

    def change_policy(*args, **kwargs):
        calls.append(1)
        result = original_run(*args, **kwargs)
        projects["generic"].allow_lossless_integer_widening = changed
        return result

    monkeypatch.setattr(benchmark, "run_agent", change_policy)
    result = benchmark.run_suite(cases, projects, "rules")
    assert calls == [1]
    assert result["operations"]["completed_cases"] == 1
    assert result["operations"]["failed_cases"] == 1
    assert result["provenance"]["registered_project_policies_unchanged"] is False
    assert result["provenance"]["measurement_integrity_valid"] is False
    assert result["settings"]["registered_project_policies"]["generic"] == {
        "allow_lossless_integer_widening": True
    }


def test_benchmark_restored_policy_cannot_hide_detected_midrun_mutation(offline_suite, monkeypatch):
    cases, projects, original_run = offline_suite
    original_score = benchmark.score_suite

    def change_policy(*args, **kwargs):
        result = original_run(*args, **kwargs)
        projects["generic"].allow_lossless_integer_widening = False
        return result

    def restore_policy(*args, **kwargs):
        projects["generic"].allow_lossless_integer_widening = True
        return original_score(*args, **kwargs)

    monkeypatch.setattr(benchmark, "run_agent", change_policy)
    monkeypatch.setattr(benchmark, "score_suite", restore_policy)
    result = benchmark.run_suite(cases, projects, "rules")
    assert result["provenance"]["registered_project_policies_after"]["policies"] == {
        "generic": {"allow_lossless_integer_widening": True}
    }
    assert result["provenance"]["registered_project_policies_unchanged"] is False
    assert result["provenance"]["measurement_integrity_valid"] is False


def test_benchmark_freezes_even_unused_registered_project_policies(offline_suite, monkeypatch):
    cases, projects, original_run = offline_suite
    projects["unused"] = replace(projects["generic"], project_id="unused")

    def change_unused_policy(*args, **kwargs):
        result = original_run(*args, **kwargs)
        projects["unused"].allow_lossless_integer_widening = False
        return result

    monkeypatch.setattr(benchmark, "run_agent", change_unused_policy)
    result = benchmark.run_suite(cases, projects, "rules")
    assert "unused" in result["settings"]["registered_project_policies"]
    assert result["operations"]["failed_cases"] == 1
    assert result["provenance"]["measurement_integrity_valid"] is False


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_benchmark_revalidates_mutated_project_before_any_work(offline_suite, monkeypatch, value):
    cases, projects, _ = offline_suite
    projects["generic"].allow_lossless_integer_widening = value
    monkeypatch.setattr(benchmark, "source_provenance", lambda: pytest.fail("Work started"))
    with pytest.raises(ValueError, match="must be a boolean"):
        benchmark.run_suite(cases, projects, "rules")
