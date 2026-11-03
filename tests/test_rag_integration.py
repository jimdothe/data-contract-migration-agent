"""Offline RAG plumbing tests, not generated benchmark content or model accuracy.

Software fixtures below test interfaces only. Publisher integration reads original
acquired metadata/questions unchanged, never passes reference SQL to the solver.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dcma.nlq import api, cli, embeddings, evaluation, providers, workflow
from dcma.nlq.contracts import QueryRequest
from dcma.nlq.dataset import DEFAULT_ROOT, BirdDataset, read_lock

HEADERS = {"X-DCMA-Client": "1"}
BM25 = {
    "backend": "bm25",
    "embedding_model": None,
    "ollama_host": None,
    "top_k": 4,
    "max_context_bytes": 24000,
}
HYBRID = {
    **BM25,
    "backend": "hybrid",
    "embedding_model": "installed-embedding-fixture",
    "ollama_host": "http://127.0.0.1:11434",
}
EMBED_IDENTITY = {
    "provider": "ollama",
    "model": "installed-embedding-fixture",
    "model_digest": "b" * 64,
    "ollama_version": "offline-fixture",
    "remote": False,
    "preflight_verified": True,
}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for variable in (
        "NLQ_WORKFLOW",
        "NLQ_GROUNDING",
        "BIRD_METADATA_ROOT",
        "NLQ_PROVIDER",
        "DCMA_TOKEN",
        "OLLAMA_HOST",
        "RAG_RETRIEVAL_BACKEND",
        "RAG_EMBEDDING_MODEL",
        "RAG_RETRIEVAL_TOP_K",
        "RAG_RETRIEVAL_MAX_BYTES",
    ):
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def publisher_root():
    root = Path(os.environ.get("BIRD_DATA_ROOT", DEFAULT_ROOT))
    if not (root / "upstream/baseline_inference/schemas/sqlite.json").is_file():
        pytest.skip("Original publisher cache has not been acquired")
    if not (root / "databases/card_games/card_games.sqlite").is_file():
        pytest.skip("Original card_games database has not been acquired")
    return root


def abstention(request, strategy="agent", **metrics):
    return {
        "request": request.model_dump(),
        "status": "abstained",
        "sql": None,
        "explanation": "Offline software plumbing fixture; no inference or accuracy measured.",
        "assumptions": [],
        "execution": None,
        "error": None,
        "trace": [],
        "metrics": {
            "workflow": "rag",
            "strategy": strategy,
            "input_tokens": 0,
            "output_tokens": 0,
            "seconds": 0,
            **metrics,
        },
    }


def forbidden(*_args, **_kwargs):
    pytest.fail("Offline configuration test must not contact or construct model services")


@pytest.mark.parametrize("workflow_name", ["legacy", "grounded"])
def test_nonrag_rejects_even_empty_retrieval_settings_before_dataset_or_provider(
    monkeypatch, workflow_name
):
    monkeypatch.setattr(evaluation, "BirdDataset", forbidden)
    monkeypatch.setattr(providers, "ollama_model_metadata", forbidden)
    with pytest.raises(ValueError, match="require the rag"):
        evaluation.run_benchmark(workflow=workflow_name, retrieval_options={})


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "other"},
        {"backend": "hybrid"},
        {"embedding_model": "irrelevant"},
        {"ollama_host": "http://127.0.0.1:11434"},
        {"top_k": True},
        {"top_k": 0},
        {"top_k": 11},
        {"max_context_bytes": 4095},
        {"max_context_bytes": 60001},
        {"max_context_bytes": float("nan")},
        {"unrecognized": 1},
        {"backend": "hybrid", "embedding_model": "fixture", "ollama_host": "https://example.com"},
    ],
)
def test_invalid_rag_options_fail_before_any_dataset_or_endpoint_work(monkeypatch, options):
    monkeypatch.setattr(evaluation, "BirdDataset", forbidden)
    monkeypatch.setattr(providers, "ollama_model_metadata", forbidden)
    monkeypatch.setattr(embeddings, "create_embedding_provider", forbidden)
    with pytest.raises((TypeError, ValueError)):
        evaluation.run_benchmark(workflow="rag", retrieval_options=options)


@pytest.mark.parametrize("options", [{"require_plan": False}, {"allow_retrieval": False}])
def test_rag_native_grammar_cannot_be_disabled(options):
    with pytest.raises(ValueError):
        evaluation.run_benchmark(workflow="rag", provider_options=options)


def test_bm25_default_is_model_free_and_extension_fingerprint_binds_retrieval(monkeypatch):
    monkeypatch.setattr(embeddings, "OllamaEmbeddingProvider", forbidden)
    assert embeddings.validate_retrieval_options() == BM25
    assert embeddings.create_embedding_provider() is None
    files = evaluation._extension_fingerprint("rag", "none")["files"]
    assert set(files) == {
        "grounding.py",
        "workflow.py",
        "token_accounting.py",
        "retrieval.py",
        "embeddings.py",
    }
    assert "retrieval.py" not in evaluation._extension_fingerprint("grounded", "none")["files"]


def test_paired_benchmark_routes_same_catalog_and_public_inputs_without_gold(
    publisher_root, monkeypatch
):
    published = next(row for row in BirdDataset(publisher_root).rows() if row["question_id"] == 54)
    captured = []

    def runner(database, request, strategy, provider, budget, *, retrieval_options):
        assert request.question == published["question"]
        assert request.evidence == (published.get("evidence") or "")
        assert set(request.model_dump()) == {"database_id", "question", "evidence"}
        assert published["SQL"] not in json.dumps(request.model_dump())
        captured.append(
            (retrieval_options, database.catalog.provenance, database.describe_table("cards"))
        )
        return abstention(
            request,
            strategy,
            embedding_input_tokens=17,
            embedding_calls=2,
            input_tokens=20,
            output_tokens=5,
        )

    monkeypatch.setattr(workflow, "run_rag_query", runner)
    monkeypatch.setattr(embeddings, "create_embedding_provider", forbidden)
    monkeypatch.setattr(
        evaluation, "score_predictions", lambda *_a, **_kw: {"valid_evaluation": True}
    )
    for strategy in ("single_pass", "agent"):
        report = evaluation.run_benchmark(
            publisher_root,
            question_ids=[54],
            strategy=strategy,
            workflow="rag",
            grounding="published",
            provider_factory=lambda: object(),
        )
        assert report["configuration"]["retrieval_options"] == BM25
        assert report["configuration"]["provider_options"] == {
            "require_plan": True,
            "allow_retrieval": True,
        }
        assert report["operations"]["total_inference_tokens"] == 42
        assert report["operations"]["embedding_input_tokens"] == 17
        assert report["operations"]["reported_input_tokens"] == 20
        assert report["operations"]["cost_usd"] is None  # Custom fixture is not local inference.
    assert captured[0] == captured[1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("top_k", 3),
        ("max_context_bytes", 20000),
        ("backend", "hybrid"),
        ("embedding_model", "changed-model"),
        ("ollama_host", "http://127.0.0.1:1234"),
    ],
)
def test_changed_retrieval_identity_cannot_resume(tmp_path, field, value):
    config = {"workflow": "rag", "retrieval_options": BM25}
    checkpoint = tmp_path / "identity.json"
    checkpoint.write_text(
        json.dumps({"checkpoint_version": 1, "configuration": config, "runs": []})
    )
    changed = copy.deepcopy(config)
    changed["retrieval_options"][field] = value
    with pytest.raises(ValueError, match="configuration mismatch"):
        evaluation._load_checkpoint(checkpoint, changed, [])


def native_configuration():
    return {
        "provider_factory": None,
        "workflow": "rag",
        "strategy": "agent",
        "model": "generation-fixture",
        "provider_name": "openai",
        "provider_options": {"require_plan": True, "allow_retrieval": True},
        "retrieval_options": HYBRID,
        "run_metadata": {"embedding_model_metadata": EMBED_IDENTITY},
    }


def native_result():
    request = QueryRequest(database_id="fixture", question="Offline interface software fixture")
    return abstention(
        request,
        model="generation-fixture",
        provider="openai",
        embedding_calls=2,
        retrieval={"embedding_metadata": EMBED_IDENTITY},
    )


@pytest.mark.parametrize("field", ["model", "model_digest", "ollama_version"])
def test_native_embedding_identity_drift_rejected(field):
    result = native_result()
    evaluation._validate_native_result(result, native_configuration())
    result = copy.deepcopy(result)
    result["metrics"]["retrieval"]["embedding_metadata"][field] = "changed"
    with pytest.raises(ValueError, match="Embedding model identity changed"):
        evaluation._validate_native_result(result, native_configuration())


@pytest.mark.parametrize("calls", [True, -1, 1.0, "1"])
def test_native_embedding_call_count_requires_nonnegative_integer(calls):
    result = native_result()
    result["metrics"]["embedding_calls"] = calls
    with pytest.raises(ValueError, match="embedding call count"):
        evaluation._validate_native_result(result, native_configuration())


def test_native_completed_hybrid_cannot_omit_embedding_identity_or_usage():
    result = native_result()
    result["status"] = "completed"
    result["metrics"]["embedding_calls"] = 0
    with pytest.raises(ValueError, match="lacks embedding usage"):
        evaluation._validate_native_result(result, native_configuration())
    result["metrics"]["embedding_calls"] = 1
    result["metrics"]["retrieval"] = {}
    with pytest.raises(ValueError, match="Embedding model identity changed"):
        evaluation._validate_native_result(result, native_configuration())


def test_native_hybrid_attests_only_metadata_before_frozen_checkpoint(
    publisher_root, monkeypatch, tmp_path
):
    calls = []

    class OfflineEmbedding:
        def attest(self, *, timeout_seconds):
            calls.append(("attest", timeout_seconds))
            return EMBED_IDENTITY

        embed = forbidden

    def embedding_factory(options):
        assert options == HYBRID
        calls.append(("factory",))
        return OfflineEmbedding()

    monkeypatch.setattr(embeddings, "create_embedding_provider", embedding_factory)
    monkeypatch.setattr(
        providers, "create_provider", lambda **kw: calls.append(("text", kw)) or object()
    )
    monkeypatch.setattr(
        evaluation, "score_predictions", lambda *_a, **_kw: {"valid_evaluation": True}
    )

    def runner(_database, request, strategy, _provider, _budget, *, retrieval_options):
        assert retrieval_options == HYBRID
        return abstention(
            request,
            strategy,
            model="generation-fixture",
            provider="openai",
            embedding_calls=2,
            embedding_input_tokens=31,
            retrieval={"embedding_metadata": EMBED_IDENTITY},
        )

    monkeypatch.setattr(workflow, "run_rag_query", runner)
    checkpoint = tmp_path / "partial.json"
    report = evaluation.run_benchmark(
        publisher_root,
        workflow="rag",
        model="generation-fixture",
        question_ids=[54],
        retrieval_options=HYBRID,
        checkpoint=checkpoint,
    )
    assert calls[:2] == [("factory",), ("attest", 10)]
    assert calls[2][0] == "text"
    assert calls[2][1]["require_plan"] is True and calls[2][1]["allow_retrieval"] is True
    assert report["configuration"]["run_metadata"]["embedding_model_metadata"] == EMBED_IDENTITY
    saved = json.loads(checkpoint.read_text())
    assert saved["configuration"]["retrieval_options"] == HYBRID
    assert report["operations"]["total_inference_tokens"] == 31
    assert "per question" in report["operations"]["embedding_index_scope"]
    # Resume reattests local metadata but reuses the exact terminal record, not a retry.
    previous = copy.deepcopy(saved["runs"])
    resumed = evaluation.run_benchmark(
        publisher_root,
        workflow="rag",
        model="generation-fixture",
        question_ids=[54],
        retrieval_options=HYBRID,
        checkpoint=checkpoint,
        resume=True,
    )
    assert resumed["runs"] == previous
    assert resumed["operations"]["new_runs"] == 0
    assert sum(item[0] == "text" for item in calls) == 1


def invoke_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["bird-agent", *map(str, args)])
    cli.main()


def test_cli_rag_query_forwards_only_explicit_retrieval_and_grammar_flags(monkeypatch, tmp_path):
    captures = []
    monkeypatch.setattr("dcma.nlq.database.SQLiteDatabase", lambda path: object())
    monkeypatch.setattr(providers, "ollama_model_metadata", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        providers, "create_provider", lambda *a, **kw: captures.append(kw) or object()
    )

    def runner(_database, request, strategy, _provider, *, retrieval_options):
        captures.append(retrieval_options)
        return {**abstention(request, strategy), "status": "completed"}

    monkeypatch.setattr(workflow, "run_rag_query", runner)
    invoke_cli(
        monkeypatch,
        "query",
        "--database",
        tmp_path / "unopened.sqlite",
        "--question",
        "Offline plumbing fixture",
        "--model",
        "generation-fixture",
        "--provider",
        "ollama",
        "--workflow",
        "rag",
        "--retrieval-top-k",
        3,
        "--retrieval-max-bytes",
        12000,
        "--allow-model-calls",
    )
    assert captures[0]["require_plan"] is True and captures[0]["allow_retrieval"] is True
    assert captures[1] == {**BM25, "top_k": 3, "max_context_bytes": 12000}


@pytest.mark.parametrize(
    "arguments",
    [
        ["--retrieval-top-k", "2"],
        ["--workflow", "rag", "--retrieval-backend", "hybrid"],
        ["--workflow", "rag", "--embedding-model", "irrelevant"],
    ],
)
def test_cli_rejects_irrelevant_or_incomplete_flags_before_provider(monkeypatch, arguments):
    monkeypatch.setattr(providers, "ollama_model_metadata", forbidden)
    monkeypatch.setattr(evaluation, "run_benchmark", forbidden)
    with pytest.raises(SystemExit) as error:
        invoke_cli(
            monkeypatch, "benchmark", "--model", "fixture", "--allow-model-calls", *arguments
        )
    assert error.value.code == 2


def test_api_hybrid_is_lazy_consent_gated_and_host_private(monkeypatch, tmp_path):
    monkeypatch.setenv("NLQ_WORKFLOW", "rag")
    monkeypatch.setenv("RAG_RETRIEVAL_BACKEND", "hybrid")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "installed-embedding-fixture")
    monkeypatch.setenv("RAG_RETRIEVAL_TOP_K", "3")
    monkeypatch.setenv("NLQ_PROVIDER", "ollama")
    monkeypatch.setattr(embeddings, "create_embedding_provider", forbidden)
    calls = []
    monkeypatch.setattr(
        api, "create_provider", lambda **kw: calls.append(("provider", kw)) or object()
    )

    def runner(_database, request, strategy="agent", **kwargs):
        calls.append(("runner", kwargs["retrieval_options"]))
        return abstention(request, strategy)

    monkeypatch.setattr(workflow, "run_rag_query", runner)
    with TestClient(
        api.create_app(databases={"fixture": object()}, store_path=tmp_path / "jobs.sqlite")
    ) as client:
        state = client.get("/api/databases", headers=HEADERS).json()
        assert state["llm_configured"] is True and state["workflow"] == "rag"
        assert "ollama_host" not in state["retrieval_settings"]
        assert "11434" not in json.dumps(state)
        assert calls == []
        submission = {
            "request": {"database_id": "fixture", "question": "Offline API fixture"},
            "consent_to_model": False,
        }
        assert client.post("/api/queries", headers=HEADERS, json=submission).status_code == 422
        assert calls == []
        response = client.post(
            "/api/queries", headers=HEADERS, json={**submission, "consent_to_model": True}
        )
        assert response.status_code == 202
        for _ in range(100):
            job = client.get("/api/queries/" + response.json()["id"], headers=HEADERS).json()
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        assert job["status"] == "completed", job
        assert calls[0][1]["require_plan"] is True and calls[0][1]["allow_retrieval"] is True
        assert calls[1] == ("runner", {**HYBRID, "top_k": 3})


@pytest.mark.parametrize(
    "workflow_name,settings",
    [
        ("legacy", {"RAG_RETRIEVAL_TOP_K": "3"}),
        ("rag", {"RAG_RETRIEVAL_BACKEND": "hybrid"}),
        ("rag", {"RAG_RETRIEVAL_MAX_BYTES": "NaN"}),
    ],
)
def test_api_invalid_retrieval_config_blocks_even_custom_provider(
    monkeypatch, tmp_path, workflow_name, settings
):
    monkeypatch.setenv("NLQ_WORKFLOW", workflow_name)
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    with TestClient(
        api.create_app(
            databases={"fixture": object()},
            store_path=tmp_path / "jobs.sqlite",
            provider_factory=forbidden,
        )
    ) as client:
        assert client.get("/api/databases", headers=HEADERS).json()["llm_configured"] is False
        response = client.post(
            "/api/queries",
            headers=HEADERS,
            json={
                "request": {"database_id": "fixture", "question": "Offline fixture"},
                "consent_to_model": True,
            },
        )
        assert response.status_code == 422


def test_paired_runner_freezes_same_rag_options_for_both_strategies(monkeypatch, tmp_path):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "rag_runner_fixture", scripts / "run_local_bird_benchmark.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    lock = read_lock()
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "dataset": lock["dataset"],
                "revision": lock["revision"],
                "annotation_sha256": lock["files"]["data/mini_dev_sqlite.jsonl"],
                "count": 1,
                "question_ids": [54],
                "excluded_question_ids": [],
            }
        )
    )
    captures = []
    monkeypatch.setattr(runner, "ollama_model_metadata", lambda *_a: {})
    monkeypatch.setattr(
        runner,
        "run_benchmark",
        lambda *a, **kw: (
            captures.append(kw)
            or {"scores": {"valid_evaluation": True, "execution_accuracy": None}}
        ),
    )
    monkeypatch.setattr(runner, "write_report", lambda *_a: None)
    monkeypatch.setattr(runner, "compare", lambda *_a: {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--allow-model-calls",
            "--workflow",
            "rag",
            "--grounding",
            "published",
            "--retrieval-top-k",
            "3",
            "--selection",
            str(selection),
            "--output-dir",
            str(tmp_path / "fresh"),
        ],
    )
    runner.main()
    assert [call["strategy"] for call in captures] == ["single_pass", "agent"]
    for call in captures:
        assert call["workflow"] == "rag" and call["grounding"] == "published"
        assert call["retrieval_options"] == {**BM25, "top_k": 3}
        assert call["run_metadata"]["experiment"] == "rag-mcp-v1"
        assert call["question_ids"] == [54]
