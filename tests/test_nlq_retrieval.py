"""Schema-retrieval software fixtures; no benchmark questions, answers or rows."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from dcma.nlq import retrieval
from dcma.nlq.grounding import PublishedCatalog, compact_schema
from dcma.nlq.retrieval import RetrievalError, RetrievalTimeout, SchemaRetriever


def column(name, data_type="INTEGER", **kwargs):
    return {"name": name, "type": data_type, **kwargs}


def schema(name, columns=None, **kwargs):
    return {"table": name, "columns": columns or [column("id")], "foreign_keys": [], **kwargs}


def fk(source, target, target_column="id"):
    return {
        "id": 0,
        "sequence": 0,
        "from": source,
        "table": target,
        "to": target_column,
        "on_update": "NO ACTION",
        "on_delete": "CASCADE",
    }


@pytest.fixture
def schemas():
    return {
        "employees": schema(
            "employees",
            [
                column("id", nullable=False, primary_key_position=1),
                column(
                    "annualSalary",
                    "REAL",
                    description="Annual compensation amount",
                    examples=[100.5, 200.5],
                ),
                column("team_id"),
            ],
            foreign_keys=[fk("team_id", "teams")],
            provenance={
                "dataset": "unit-metadata",
                "source": "publisher-schema.json",
                "revision": "test-revision",
                "sha256": "a" * 64,
                "database_id": "fixture",
            },
        ),
        "teams": schema(
            "teams",
            [
                column("id", primary_key_position=1),
                column("label", "TEXT", examples=["Engineering"]),
            ],
        ),
        "weather": schema(
            "weather", [column("temperature", "REAL", description="Outdoor degrees")]
        ),
    }


def serialized_size(value):
    return len(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    )


def test_lexical_retrieval_preserves_original_semantics_and_constraints(schemas):
    index = SchemaRetriever(schemas, database_id="fixture")
    result = index.retrieve("annual salaries compensation", top_k=2)
    assert result["hits"][0]["table"] == "employees"
    assert result["hits"][0]["column"] == "annualSalary"
    assert "employees" in result["tables"]
    hydrated = next(item for item in result["schemas"] if item["table"] == "employees")
    assert hydrated == compact_schema(schemas["employees"])
    assert '"id" INTEGER NOT NULL' in hydrated["ddl"]
    assert 'PRIMARY KEY ("id")' in hydrated["ddl"]
    assert 'FOREIGN KEY ("team_id") REFERENCES "teams" ("id") ON DELETE CASCADE' in hydrated["ddl"]
    assert hydrated["columns"][1]["examples"] == [100.5, 200.5]
    assert result["inventory"] == sorted(schemas)
    assert result["coverage"]["scope"] == "retrieved_schema_subset_not_answer_verification"
    assert result["context_bytes"] == serialized_size(result)
    assert result["context_bytes"] <= 24000
    assert index.metadata["method"] == "bm25"


def test_stable_corpus_and_ids_do_not_depend_on_mapping_order_or_query_order(schemas):
    first = SchemaRetriever(schemas, database_id="fixture")
    second = SchemaRetriever(dict(reversed(list(schemas.items()))), database_id="fixture")
    assert first.metadata == second.metadata
    assert first.retrieve("annual compensation salary") == second.retrieve(
        "salary annual compensation"
    )
    assert (
        first.metadata["corpus_sha256"]
        == hashlib.sha256(
            retrieval._json({"database_id": "fixture", "schemas": first._schemas}).encode()
        ).hexdigest()
    )


def test_database_identity_and_changed_original_metadata_change_provenance(schemas):
    first = SchemaRetriever(schemas, database_id="fixture")
    other = SchemaRetriever(schemas, database_id="other")
    assert first.metadata["corpus_sha256"] != other.metadata["corpus_sha256"]
    assert first.retrieve("salary")["hits"][0]["id"] != other.retrieve("salary")["hits"][0]["id"]
    changed = copy.deepcopy(schemas)
    changed["employees"]["columns"][1]["description"] += " updated"
    newer = SchemaRetriever(changed, database_id="fixture")
    assert first.metadata["corpus_sha256"] != newer.metadata["corpus_sha256"]
    assert first.retrieve("salary")["hits"][0]["id"] == newer.retrieve("salary")["hits"][0]["id"]
    assert (
        first.retrieve("salary")["citations"][0]["text_sha256"]
        != newer.retrieve("salary")["citations"][0]["text_sha256"]
    )


def test_no_match_is_explicit_and_inventory_remains_available(schemas):
    result = SchemaRetriever(schemas, database_id="fixture").retrieve("zqxv unmatchedtoken")
    assert result["schemas"] == result["tables"] == result["hits"] == result["citations"] == []
    assert result["inventory"] == sorted(schemas)
    assert "No metadata terms matched" in result["coverage"]["note"]
    assert not result["truncated"]


def test_inputs_and_outputs_are_not_mutable_index_references(schemas):
    index = SchemaRetriever(schemas, database_id="fixture")
    schemas["employees"]["columns"][1]["description"] = "Mutated outside"
    result = index.retrieve("salary")
    result["schemas"][0]["columns"].clear()
    result["metadata"]["corpus_sha256"] = "changed"
    result["inventory"].clear()
    assert len(index.retrieve("salary")["schemas"][0]["columns"]) == 3
    assert index.metadata["corpus_sha256"] != "changed"


def test_projection_does_not_index_unrelated_labels_histories_or_unknown_fields(schemas):
    base = SchemaRetriever(schemas, database_id="fixture")
    schemas["employees"]["reference_sql"] = "DO NOT READ OR INDEX"
    schemas["employees"]["questions"] = ["NOT BENCHMARK CONTENT"]
    schemas["employees"]["columns"][1]["history"] = "FORBIDDEN SEARCH TOKEN"
    schemas["employees"]["provenance"]["secret"] = "FORBIDDEN SEARCH TOKEN"
    index = SchemaRetriever(schemas, database_id="fixture")
    assert index.metadata == base.metadata
    assert index.retrieve("FORBIDDEN SEARCH TOKEN")["hits"] == []


def test_retrieval_never_opens_files_or_network(schemas, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Metadata retrieval must not read files or access a socket")

    import builtins
    import socket

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    index = SchemaRetriever(schemas, database_id="fixture")
    assert index.retrieve("salary")["tables"]


def test_fk_bridge_expansion_preserves_intermediate_table_and_hints_are_verified():
    records = {
        "left": schema("left", [column("id", "TEXT", description="alphaSignal")]),
        "bridge": schema(
            "bridge",
            [column("left_id", "TEXT"), column("right_id", "TEXT")],
            foreign_keys=[
                fk("left_id", "left"),
                {**fk("right_id", "right"), "id": 1},
            ],
        ),
        "right": schema("right", [column("id", "TEXT", description="omegaSignal")]),
        "unrelated": schema("unrelated"),
    }
    result = SchemaRetriever(records, database_id="fixture").retrieve(
        "alphaSignal omegaSignal", top_k=2
    )
    assert {"left", "bridge", "right"} <= set(result["tables"])
    assert any(
        item["table"] == "bridge" and item["reason"] == "fk_bridge" for item in result["expansion"]
    )
    records["unrelated"]["published_join_hints"] = [
        {
            "from_table": "unrelated",
            "from_columns": ["id"],
            "to_table": "absent",
            "to_columns": ["ghost"],
        }
    ]
    result = SchemaRetriever(records, database_id="fixture").retrieve("unrelated", top_k=1)
    assert result["tables"] == ["unrelated"]
    assert result["schemas"][0]["published_join_hints"] == []


def test_verified_publisher_hints_expand_without_inventing_runtime_constraints():
    records = {
        "source": schema(
            "source",
            [column("owner")],
            published_join_hints=[
                {
                    "from_table": "source",
                    "from_columns": ["owner"],
                    "to_table": "owners",
                    "to_columns": ["id"],
                }
            ],
        ),
        "owners": schema("owners"),
    }
    result = SchemaRetriever(records, database_id="fixture").retrieve("source", top_k=1)
    assert set(result["tables"]) == {"source", "owners"}
    source = next(item for item in result["schemas"] if item["table"] == "source")
    assert "REFERENCES" not in source["ddl"]
    assert source["published_join_hints"][0]["to_table"] == "owners"


def test_small_budget_drops_whole_tables_explicitly_not_columns():
    records = {
        "wide": schema(
            "wide",
            [
                column(f"value_{i}", "TEXT", description="original semantics " * 20)
                for i in range(12)
            ],
        )
    }
    index = SchemaRetriever(records, database_id="fixture")
    result = index.retrieve("original semantics", top_k=2, max_context_bytes=4096)
    assert result["truncated"]
    assert result["dropped_tables"] == ["wide"]
    assert result["schemas"] == []
    assert result["inventory"] == ["wide"]
    assert serialized_size(result) <= 4096
    large = index.retrieve("original semantics", top_k=2, max_context_bytes=24000)
    assert len(large["schemas"][0]["columns"]) == 12
    assert large["schemas"][0] == compact_schema(records["wide"])


def test_large_top_k_explicitly_reports_tables_beyond_hydration_limit():
    records = {f"t{i}": schema(f"t{i}", [column("commonTerm")]) for i in range(12)}
    result = SchemaRetriever(records, database_id="fixture").retrieve(
        "commonTerm", top_k=10, max_context_bytes=60000
    )
    assert len(result["coverage"]["primary_tables"]) == 10
    assert len(result["tables"]) == 8
    assert len(result["dropped_tables"]) == 2
    assert result["truncated"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"top_k": True},
        {"top_k": 11},
        {"max_context_bytes": 4095},
        {"max_context_bytes": 60001},
        {"timeout_seconds": 0},
        {"timeout_seconds": True},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": 10**400},
    ],
)
def test_query_settings_fail_before_embedding(schemas, kwargs):
    backend = FakeEmbedding()
    index = SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend)
    with pytest.raises(RetrievalError):
        index.retrieve("salary", **kwargs)
    assert backend.calls == []


@pytest.mark.parametrize("query", ["", " ", None, "é" * 4097, "token " * 1025])
def test_query_text_is_bounded(schemas, query):
    with pytest.raises(RetrievalError):
        SchemaRetriever(schemas, database_id="fixture").retrieve(query)


@pytest.mark.parametrize(
    "records",
    [
        {1: schema("x")},
        {"x": schema("not-x")},
        {"x": schema("x", [column("a"), column("a")])},
        {"x": schema("x", [column("a", description="x" * 2049)])},
        {"x": schema("x", [column("a", examples=[float("nan")])])},
        {"x": schema("x", [column("a", examples=[10**5000])])},
        {"x": schema("x", foreign_keys=[None])},
        {"x": schema("x", foreign_keys=[{"id": []}])},
    ],
)
def test_malformed_or_oversized_metadata_is_rejected(records):
    with pytest.raises(RetrievalError):
        SchemaRetriever(records, database_id="fixture")


def test_corpus_document_and_inventory_caps_are_explicit():
    with pytest.raises(RetrievalError, match="tables"):
        SchemaRetriever(
            {f"table{i}": schema(f"table{i}") for i in range(129)}, database_id="fixture"
        )
    long_name = "ü" * 200
    records = {f"{long_name}{i}": schema(f"{long_name}{i}") for i in range(20)}
    index = SchemaRetriever(records, database_id="fixture")
    with pytest.raises(RetrievalError, match="inventory"):
        index.retrieve("unmatched", max_context_bytes=4096)
    with pytest.raises(RetrievalError, match="document"):
        SchemaRetriever(
            {"x": schema("x", [column(f"column{i}" + "q" * 90) for i in range(90)])},
            database_id="fixture",
        )


class FakeEmbedding:
    """Deterministic injected embedding mechanics, not a real model or benchmark."""

    def __init__(self):
        self.calls = []
        self.usage_unavailable_calls = 0
        self.input_tokens = 0
        self.requests = 0
        self.attested = False
        self.digest = "a" * 64

    @property
    def metadata(self):
        return {
            "provider": "unit-backend",
            "model": "unit-model",
            "preflight_verified": self.attested,
            **({"model_digest": self.digest, "dimensions": 2} if self.attested else {}),
        }

    def embed(self, texts, *, timeout_seconds):
        assert timeout_seconds > 0
        self.calls.append(list(texts))
        self.requests += 1
        self.input_tokens += len(texts)
        self.attested = True
        return [
            [1.0, 0.0]
            if any(word in text.lower() for word in ("salary", "compensation", "earnings"))
            else [0.0, 1.0]
            for text in texts
        ]


def test_hybrid_semantics_rescue_lexical_miss_and_cache_only_corpus(schemas):
    backend = FakeEmbedding()
    index = SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend)
    assert backend.calls == []
    assert not index.metadata["embedding"]["preflight_verified"]
    result = index.retrieve("earnings", top_k=1)
    assert result["coverage"]["matching_lexical_documents"] == 0
    assert result["hits"][0]["table"] == "employees"
    assert result["hits"][0]["cosine_similarity"] == 1.0
    assert result["metadata"]["method"] == "hybrid_bm25_cosine_rrf"
    assert result["metadata"]["embedding"]["model_digest"] == "a" * 64
    assert len(backend.calls) == 2
    corpus_calls = len(backend.calls)
    index.retrieve("salary")
    assert len(backend.calls) == corpus_calls + 1
    assert backend.calls[-1] == ["salary"]


def test_embedding_calls_are_batched_and_no_silent_fallback(schemas):
    schemas["large"] = schema("large", [column(f"col{i}") for i in range(70)])
    backend = FakeEmbedding()
    index = SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend)
    index.retrieve("salary")
    assert len(backend.calls) > 2
    assert max(map(len, backend.calls)) <= 32
    backend.digest = "b" * 64
    with pytest.raises(RetrievalError, match="identity changed"):
        index.retrieve("salary")


@pytest.mark.parametrize(
    "vector",
    [
        [True, 1],
        ["1", 1],
        [float("nan"), 1],
        [float("inf"), 1],
        [0, 0],
        [],
        [10**400, 1],
        [1e308, 1e308, 1e308, 1e308],
    ],
)
def test_malformed_numeric_vectors_fail_closed_as_retrieval_error(schemas, vector):
    backend = FakeEmbedding()
    backend.embed = lambda texts, **kwargs: [vector for _ in texts]
    with pytest.raises(RetrievalError):
        SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend).retrieve(
            "salary"
        )


@pytest.mark.parametrize("bad_result", [None, [], [[1, 0]], "vectors"])
def test_wrong_vector_counts_are_rejected(schemas, bad_result):
    backend = FakeEmbedding()
    backend.embed = lambda texts, **kwargs: bad_result
    with pytest.raises(RetrievalError, match="vector count"):
        SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend).retrieve(
            "salary"
        )


def test_embedding_dimensions_are_consistent_and_declared_dimensions_match(schemas):
    backend = FakeEmbedding()
    backend.embed = lambda texts, **kwargs: [
        [1, 0] if i == 0 else [1, 0, 0] for i in range(len(texts))
    ]
    with pytest.raises(RetrievalError, match="dimensions changed"):
        SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend).retrieve(
            "salary"
        )
    backend = FakeEmbedding()
    backend.attested = True
    backend.embed = lambda texts, **kwargs: [[1, 0, 0] for _ in texts]
    with pytest.raises(RetrievalError, match="Declared embedding dimension"):
        SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend).retrieve(
            "salary"
        )


def test_total_cached_dense_elements_are_bounded(schemas, monkeypatch):
    monkeypatch.setattr(retrieval, "_MAX_DENSE_ELEMENTS", 10)
    backend = FakeEmbedding()
    index = SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend)
    with pytest.raises(RetrievalError, match="dense-element memory"):
        index.retrieve("salary")
    assert index._vectors is None
    assert len(backend.calls) == 1


def test_provider_errors_do_not_leak_secrets_or_fall_back(schemas):
    backend = FakeEmbedding()

    def fail(*args, **kwargs):
        raise RuntimeError("sk-sensitive-local-path")

    backend.embed = fail
    with pytest.raises(RetrievalError, match="no lexical fallback") as error:
        SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend).retrieve(
            "salary"
        )
    assert "sensitive" not in str(error.value)


def test_missing_embedding_usage_is_an_error_not_lexical_success(schemas):
    backend = FakeEmbedding()
    original = backend.embed

    def missing_usage(*args, **kwargs):
        result = original(*args, **kwargs)
        backend.usage_unavailable_calls += 1
        return result

    backend.embed = missing_usage
    with pytest.raises(RetrievalError, match="usage is unavailable"):
        SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend).retrieve(
            "salary"
        )


def test_deadlines_apply_to_embedding_and_lock_acquisition(schemas):
    backend = FakeEmbedding()

    def slow(texts, **kwargs):
        time.sleep(0.01)
        return [[1, 0] for _ in texts]

    backend.embed = slow
    index = SchemaRetriever(schemas, database_id="fixture", embedding_provider=backend)
    with pytest.raises(RetrievalTimeout):
        index.retrieve("salary", timeout_seconds=0.001)
    assert index._vectors is None


def test_provider_public_metadata_excludes_credentials_and_arbitrary_nested_fields(schemas):
    class MetadataEmbedding(FakeEmbedding):
        @property
        def metadata(self):
            return {
                **super().metadata,
                "api_key": "secret-value",
                "host": "hidden",
                "provider": {"api_key": "secret-value"},
            }

    result = SchemaRetriever(
        schemas, database_id="fixture", embedding_provider=MetadataEmbedding()
    ).retrieve("salary")
    assert "secret-value" not in json.dumps(result)
    assert "host" not in result["metadata"]["embedding"]


def test_original_published_financial_semantics_without_annotation_or_gold_reads(monkeypatch):
    root_value = os.environ.get("BIRD_DATA_ROOT")
    if not root_value:
        pytest.skip("Set BIRD_DATA_ROOT to inspect an existing original publisher cache read-only")
    from dcma.nlq.database import SQLiteDatabase
    from dcma.nlq.dataset import BirdDataset

    def forbidden_rows(*args, **kwargs):
        pytest.fail("Retrieval must not inspect benchmark annotations")

    monkeypatch.setattr(BirdDataset, "rows", forbidden_rows)
    root = Path(root_value)
    catalog = PublishedCatalog.from_bird(root, "financial")
    db = SQLiteDatabase(root / "databases/financial/financial.sqlite", catalog=catalog)
    schemas = {item["name"]: db.describe_table(item["name"]) for item in db.list_tables()["tables"]}
    native_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.suffix != ".csv"
        assert "mini_dev" not in path.name.lower()
        return native_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    index = SchemaRetriever(schemas, database_id="financial")
    result = index.retrieve("average salary", top_k=4)
    assert any(hit["table"] == "district" and hit["column"] == "A11" for hit in result["hits"])
    district = next(item for item in result["schemas"] if item["table"] == "district")
    assert (
        "average salary"
        in next(item for item in district["columns"] if item["name"] == "A11")[
            "description"
        ].lower()
    )
    assert result["metadata"]["database_id"] == "financial"
    assert (
        next(item for item in result["citations"] if item["table"] == "district")["provenance"][
            "sha256"
        ]
        == catalog.provenance["sha256"]
    )
