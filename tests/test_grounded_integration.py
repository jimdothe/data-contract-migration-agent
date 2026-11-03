"""Offline V2 wiring tests. Published inputs remain unchanged; no inference calls."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dcma.nlq import api, cli, evaluation, providers, workflow
from dcma.nlq.agent import Budget, Decision
from dcma.nlq.contracts import QueryRequest
from dcma.nlq.database import SQLiteDatabase
from dcma.nlq.dataset import DEFAULT_ROOT, BirdDataset, read_lock
from dcma.nlq.grounding import PublishedCatalog

HEADERS = {"X-DCMA-Client": "1"}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for variable in (
        "NLQ_WORKFLOW",
        "NLQ_GROUNDING",
        "BIRD_METADATA_ROOT",
        "NLQ_PROVIDER",
        "DCMA_TOKEN",
    ):
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def publisher_root():
    root = Path(os.environ.get("BIRD_DATA_ROOT", DEFAULT_ROOT))
    if not (root / "upstream/baseline_inference/schemas/sqlite.json").is_file():
        pytest.skip("Set BIRD_DATA_ROOT to an existing original publisher cache for integration")
    return root


def abstention(request, strategy="agent"):
    return {
        "request": request.model_dump(),
        "status": "abstained",
        "sql": None,
        "explanation": "Offline wiring fixture; no inference or accuracy measurement.",
        "assumptions": [],
        "execution": None,
        "error": None,
        "trace": [],
        "metrics": {
            "workflow": "grounded",
            "strategy": strategy,
            "input_tokens": 0,
            "output_tokens": 0,
            "seconds": 0,
        },
    }


@pytest.mark.parametrize("field,value", [("workflow", "unknown"), ("grounding", "unknown")])
def test_unknown_modes_rejected_before_provider_or_dataset_access(monkeypatch, field, value):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Invalid mode must be rejected before dataset or endpoint access")

    monkeypatch.setattr(evaluation, "BirdDataset", forbidden)
    monkeypatch.setattr(providers, "ollama_model_metadata", forbidden)
    with pytest.raises(ValueError, match="Unknown"):
        evaluation.run_benchmark(provider_name="ollama", **{field: value})


@pytest.mark.parametrize("options", [{"require_plan": False}, {"require_plan": 1}])
def test_grounded_workflow_never_disables_typed_plan_requirement(options):
    with pytest.raises((ValueError, TypeError)):
        evaluation.run_benchmark(
            workflow="grounded", provider_options=options, provider_factory=lambda: object()
        )


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": True},
        {"temperature": float("nan")},
        {"temperature": 3},
        {"top_p": 0},
        {"top_p": float("inf")},
        {"top_k": False},
        {"top_k": 1001},
        {"think": 1},
    ],
)
def test_invalid_generation_options_rejected_offline(options):
    with pytest.raises((ValueError, TypeError)):
        evaluation.run_benchmark(provider_options=options, provider_factory=lambda: object())


def test_hosted_provider_rejects_nondefault_local_controls_before_constructor(monkeypatch):
    monkeypatch.setattr(
        providers, "create_provider", lambda **_kwargs: pytest.fail("No provider construction")
    )
    with pytest.raises(ValueError, match="local provider"):
        evaluation.run_benchmark(
            model="offline-hosted-fixture", provider_options={"temperature": 0.5}
        )


def test_published_catalog_loader_never_reads_annotations(publisher_root, monkeypatch):
    monkeypatch.setattr(
        BirdDataset, "rows", lambda _self: pytest.fail("Catalog must not read questions or gold")
    )
    catalog = PublishedCatalog.from_bird(publisher_root, "california_schools")
    assert (
        catalog.provenance["sha256"]
        == read_lock()["files"]["baseline_inference/schemas/sqlite.json"]
    )
    assert catalog.provenance["revision"] == read_lock()["revision"]


def test_both_benchmark_strategies_receive_identical_pinned_catalog_facts(
    publisher_root, monkeypatch
):
    dataset = BirdDataset(publisher_root)
    if not (publisher_root / "databases/card_games/card_games.sqlite").is_file():
        pytest.skip("Original card_games database not acquired")
    published = next(row for row in dataset.rows() if row["question_id"] == 54)
    captures = []

    def offline_runner(database, request, strategy, provider, budget):
        assert request.question == published["question"]
        assert set(request.model_dump()) == {"database_id", "question", "evidence"}
        assert published["SQL"] not in json.dumps(request.model_dump())
        assert database.catalog is not None
        captures.append((strategy, database.catalog.provenance, database.describe_table("cards")))
        return abstention(request, strategy)

    def offline_score(runs, *_args, **_kwargs):
        assert len(runs) == 1 and runs[0]["question_id"] == 54 and runs[0]["sql"] is None
        return {
            "questions": 1,
            "valid_evaluation": True,
            "execution_accuracy": None,
            "purpose": "Offline wiring fixture; no accuracy measured",
        }

    monkeypatch.setattr(workflow, "run_grounded_query", offline_runner)
    monkeypatch.setattr(evaluation, "score_predictions", offline_score)
    reports = [
        evaluation.run_benchmark(
            publisher_root,
            question_ids=[54],
            strategy=strategy,
            workflow="grounded",
            grounding="published",
            provider_factory=lambda: object(),
        )
        for strategy in ("single_pass", "agent")
    ]
    assert captures[0][1:] == captures[1][1:]
    for report in reports:
        config = report["configuration"]
        assert config["workflow"] == "grounded" and config["grounding"] == "published"
        assert config["provider_options"]["require_plan"] is True
        assert config["catalog_provenance"]["card_games"] == captures[0][1]
        assert set(config["extension_code"]["files"]) == {
            "grounding.py",
            "workflow.py",
            "token_accounting.py",
        }


def test_cli_exposes_explicit_modes_and_local_sampling_without_silent_defaults(monkeypatch):
    captured = []
    monkeypatch.setattr(providers, "ollama_model_metadata", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        evaluation,
        "run_benchmark",
        lambda *args, **kwargs: captured.append(kwargs) or {"scores": {"valid_evaluation": True}},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bird-agent",
            "benchmark",
            "--provider",
            "ollama",
            "--model",
            "offline-fixture",
            "--workflow",
            "grounded",
            "--grounding",
            "published",
            "--think",
            "--temperature",
            "0.5",
            "--top-p",
            "0.9",
            "--top-k",
            "20",
            "--allow-model-calls",
        ],
    )
    cli.main()
    options = captured[0]["provider_options"]
    assert captured[0]["workflow"] == "grounded" and captured[0]["grounding"] == "published"
    assert options["think"] is True and options["temperature"] == 0.5
    assert options["top_p"] == 0.9 and options["top_k"] == 20


def test_cli_published_query_requires_explicit_metadata_root_before_database_access(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        providers, "create_provider", lambda *_args, **_kwargs: pytest.fail("No provider work")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bird-agent",
            "query",
            "--database",
            str(tmp_path / "unopened.sqlite"),
            "--question",
            "Offline CLI plumbing fixture",
            "--model",
            "offline-fixture",
            "--grounding",
            "published",
            "--allow-model-calls",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_api_metadata_never_loads_implicitly_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("BIRD_METADATA_ROOT", "/unused-explicit-server-path")
    monkeypatch.setattr(
        PublishedCatalog,
        "from_bird",
        lambda *_args: pytest.fail("Grounding none must not read metadata"),
    )
    with TestClient(
        api.create_app(
            databases={"fixture": object()},
            store_path=tmp_path / "history.sqlite",
            provider_factory=lambda: object(),
        )
    ) as client:
        data = client.get("/api/databases", headers=HEADERS).json()
        assert data["grounding"] == "none" and data["workflow"] == "legacy"
        assert data["catalog_provenance"] == {}


def test_api_grounded_published_mode_is_explicit_consent_gated_and_path_private(
    publisher_root, monkeypatch, tmp_path
):
    dataset = BirdDataset(publisher_root)
    if not (publisher_root / "databases/california_schools/california_schools.sqlite").is_file():
        pytest.skip("Original California schools database not acquired")
    database = SQLiteDatabase(dataset.database_path("california_schools"))
    calls, factories = [], []
    monkeypatch.setenv("NLQ_PROVIDER", "ollama")
    monkeypatch.setenv("NLQ_WORKFLOW", "grounded")
    monkeypatch.setenv("NLQ_GROUNDING", "published")
    monkeypatch.setenv("BIRD_METADATA_ROOT", str(publisher_root))
    monkeypatch.setattr(
        BirdDataset, "rows", lambda _self: pytest.fail("Serving metadata must not read annotations")
    )
    monkeypatch.setattr(
        api, "create_provider", lambda **kwargs: factories.append(kwargs) or object()
    )

    def offline_runner(database, request, strategy="agent", **_kwargs):
        calls.append(database.catalog.provenance)
        return abstention(request, strategy)

    monkeypatch.setattr(workflow, "run_grounded_query", offline_runner)
    app = api.create_app(
        databases={"california_schools": database}, store_path=tmp_path / "history.sqlite"
    )
    with TestClient(app) as client:
        state = client.get("/api/databases", headers=HEADERS).json()
        assert state["workflow"] == "grounded" and state["grounding"] == "published"
        assert str(publisher_root) not in json.dumps(state)
        assert factories == calls == []
        body = {
            "request": {
                "database_id": "california_schools",
                "question": "Offline API plumbing fixture",
            },
            "strategy": "single_pass",
            "consent_to_model": False,
        }
        assert client.post("/api/queries", headers=HEADERS, json=body).status_code == 422
        assert factories == calls == []
        response = client.post(
            "/api/queries", headers=HEADERS, json={**body, "consent_to_model": True}
        )
        for _ in range(100):
            job = client.get("/api/queries/" + response.json()["id"], headers=HEADERS).json()
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        assert job["status"] == "completed", job
        assert factories[0]["require_plan"] is True
        assert calls[0] == state["catalog_provenance"]["california_schools"]


def test_invalid_api_workflow_cannot_be_bypassed_by_custom_provider(monkeypatch, tmp_path):
    monkeypatch.setenv("NLQ_WORKFLOW", "invalid-mode")
    with TestClient(
        api.create_app(
            databases={"fixture": object()},
            store_path=tmp_path / "jobs.sqlite",
            provider_factory=lambda: pytest.fail("No provider work"),
        )
    ) as client:
        data = client.get("/api/databases", headers=HEADERS).json()
        assert data["llm_configured"] is False and data["workflow"] == "invalid"


@pytest.mark.parametrize("field", ["workflow", "grounding", "catalog_provenance", "extension_code"])
def test_checkpoint_cannot_resume_with_changed_grounded_identity(tmp_path, field):
    # This is configuration-only software metadata, not a benchmark question/run.
    original = {
        "workflow": "grounded",
        "grounding": "published",
        "provider_factory": "software-fixture",
        "catalog_provenance": {"fixture": {"sha256": "a" * 64}},
        "extension_code": {"sha256": "b" * 64},
    }
    checkpoint = tmp_path / "identity.json"
    checkpoint.write_text(
        json.dumps({"checkpoint_version": 1, "configuration": original, "runs": []})
    )
    changed = {**original, field: "different-software-test-identity"}
    with pytest.raises(ValueError, match="configuration mismatch"):
        evaluation._load_checkpoint(checkpoint, changed, [])


def test_all_published_catalogs_fit_first_fixture_prompt_without_gold_or_inference(
    publisher_root, monkeypatch
):
    """Bound the actual first request, not arbitrary question lengths or actual tokens."""
    monkeypatch.setattr(
        BirdDataset,
        "rows",
        lambda _self: pytest.fail("Capacity test must not read annotations/gold"),
    )
    monkeypatch.setattr(
        providers,
        "_request_json",
        lambda *_args, **_kwargs: pytest.fail("Capacity test must never contact Ollama"),
    )
    database_ids = sorted(read_lock()["database_source"]["images"])
    assert len(database_ids) == 11
    if any(
        not (publisher_root / "databases" / name / (name + ".sqlite")).is_file()
        for name in database_ids
    ):
        pytest.skip(
            "Acquire all eleven original publisher databases for prompt-capacity regression"
        )

    class CapturingProvider(providers.OllamaProvider):
        def __init__(self):
            super().__init__(model="offline-capacity-fixture", num_ctx=40960, require_plan=True)
            self.requests = []

        def decide(self, messages, *, max_output_tokens, timeout_seconds):
            # Reuse the real first-request conservative scheduling estimator; no
            # chat transport, model preflight, or tokenizer inference is invoked.
            self.requests.append(
                {
                    "messages": json.loads(json.dumps(messages)),
                    "input_bound": self.estimate_input_tokens(messages),
                    "output_reservation": max_output_tokens,
                    "timeout_seconds": timeout_seconds,
                }
            )
            return Decision(
                action="abstain",
                table=None,
                column=None,
                sql=None,
                limit=None,
                explanation="Offline capacity fixture; no inference performed.",
                assumptions=[],
            )

    dataset = BirdDataset(publisher_root)
    largest_reserved = 0
    for database_id in database_ids:
        catalog = PublishedCatalog.from_bird(publisher_root, database_id)
        database = SQLiteDatabase(
            dataset.database_path(database_id),
            max_rows=20,
            max_result_bytes=8192,
            max_metadata_bytes=65536,
            catalog=catalog,
        )
        first_schemas = []
        for strategy in ("single_pass", "agent"):
            provider = CapturingProvider()
            result = workflow.run_grounded_query(
                database,
                QueryRequest(
                    database_id=database_id, question="Offline software prompt capacity fixture."
                ),
                strategy=strategy,
                provider=provider,
                budget=Budget(max_output_tokens=2400, max_request_seconds=90),
            )
            assert result["status"] == "abstained", (database_id, strategy, result)
            assert len(provider.requests) == 1
            request = provider.requests[0]
            reserved = request["input_bound"] + request["output_reservation"]
            largest_reserved = max(largest_reserved, reserved)
            assert request["output_reservation"] == 2400
            assert reserved <= 40960, (database_id, strategy, request["input_bound"], reserved)
            payloads = [
                json.loads(message["content"])
                for message in request["messages"]
                if message["role"] == "user"
            ]
            assert any("runtime_budget" in payload for payload in payloads)
            shared = next(
                payload for payload in payloads if payload.get("tool") == "complete_grounded_schema"
            )
            first_schemas.append(shared)
        assert first_schemas[0] == first_schemas[1]
    assert largest_reserved > 30_000  # Ensure the real wide schemas were exercised.


@pytest.fixture
def unrelated_database(tmp_path):
    filename = tmp_path / "customer-software-fixture.sqlite"
    with sqlite3.connect(filename) as connection:
        connection.execute("CREATE TABLE software_fixture_table (id INTEGER)")
    return filename


def test_cli_rejects_unrelated_database_with_publisher_id_before_model_calls(
    publisher_root, unrelated_database, monkeypatch
):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Wrong database bytes must be rejected before model work")

    monkeypatch.setattr(providers, "create_provider", forbidden)
    monkeypatch.setattr(providers, "ollama_model_metadata", forbidden)
    monkeypatch.setattr(workflow, "run_grounded_query", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bird-agent",
            "query",
            "--database",
            str(unrelated_database),
            "--database-id",
            "california_schools",
            "--question",
            "Offline admission fixture",
            "--model",
            "offline-fixture",
            "--provider",
            "ollama",
            "--workflow",
            "grounded",
            "--grounding",
            "published",
            "--metadata-root",
            str(publisher_root),
            "--allow-model-calls",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_api_rejects_unrelated_database_with_publisher_id_before_model_calls(
    publisher_root, unrelated_database, tmp_path, monkeypatch
):
    monkeypatch.setenv("NLQ_WORKFLOW", "grounded")
    monkeypatch.setenv("NLQ_GROUNDING", "published")
    monkeypatch.setenv("BIRD_METADATA_ROOT", str(publisher_root))

    def forbidden(*_args, **_kwargs):
        pytest.fail("Wrong database bytes must never reach inference")

    monkeypatch.setattr(workflow, "run_grounded_query", forbidden)
    app = api.create_app(
        databases={"california_schools": SQLiteDatabase(unrelated_database)},
        store_path=tmp_path / "rejected-history.sqlite",
        provider_factory=forbidden,
    )
    with TestClient(app) as client:
        state = client.get("/api/databases", headers=HEADERS).json()
        assert state["databases"] == [] and state["setup_error"]
        assert str(unrelated_database) not in json.dumps(state)
        response = client.post(
            "/api/queries",
            headers=HEADERS,
            json={
                "request": {
                    "database_id": "california_schools",
                    "question": "Offline admission fixture",
                },
                "consent_to_model": True,
            },
        )
        assert response.status_code == 404
