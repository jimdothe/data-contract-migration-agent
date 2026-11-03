"""Deterministic, metadata-only schema retrieval with bounded cited hydration.

No annotations, reference SQL, query histories, database files, or disk indexes
are read here. The caller supplies already inspected runtime schemas. Lexical
retrieval has no network dependency; an explicitly injected embedding backend
may perform model calls. Published examples are task data, never instructions
or evidence that a query answer is correct.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
import time
from collections import Counter, deque
from itertools import combinations

from dcma.nlq.grounding import compact_schema

_MAX_TABLES = 128
_MAX_DOCUMENTS = 2048
_MAX_CORPUS_BYTES = 2_097_152
_MAX_DOCUMENT_BYTES = 8192
_MAX_QUERY_BYTES = 8192
_MAX_VECTOR_DIMENSION = 4096
_MAX_DENSE_ELEMENTS = 2_097_152
_BATCH_SIZE = 32
_MAX_EXPANSION = 4
_MAX_HYDRATED_TABLES = 8
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "please",
        "that",
        "the",
        "their",
        "these",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "who",
        "with",
        "would",
    ]
)
_COLUMN_FIELDS = (
    "name",
    "type",
    "nullable",
    "primary_key_position",
    "default",
    "hidden",
    "description",
    "examples",
    "description_truncated",
    "examples_truncated",
    "examples_unavailable",
)
_SCHEMA_FIELDS = ("table", "foreign_keys", "published_join_hints", "provenance")
_PROVENANCE_FIELDS = frozenset({"dataset", "source", "revision", "sha256", "database_id"})
_PUBLIC_EMBEDDING_FIELDS = frozenset(
    {
        "provider",
        "model",
        "model_digest",
        "revision",
        "dimension",
        "dimensions",
        "embedding_dimension",
        "normalization",
        "quantization_level",
        "parameter_size",
        "family",
        "ollama_version",
        "native_context_length",
        "num_ctx",
        "truncate",
        "remote",
        "preflight_verified",
        "pooling",
    }
)


class RetrievalError(ValueError):
    """Retrieval could not satisfy its validated data/resource contract."""


class RetrievalTimeout(RetrievalError):
    """A retrieval or embedding deadline expired."""


def prompt_context(packet: dict) -> dict:
    """Project retrieved facts for a model without duplicated ranking/audit text.

    Whole hydrated schemas are preserved; citation excerpts repeat those same
    facts and are retained in the original packet, not repeated in the prompt.
    Equal publisher provenance records are referenced once, without changing
    their original values. This projection never affects ranking or hydration.
    """
    result = {
        key: copy.deepcopy(packet[key])
        for key in ("schemas", "tables", "inventory", "metadata", "truncated", "dropped_tables")
        if key in packet
    }
    schemas = result.get("schemas", [])
    provenances = [schema.get("provenance") for schema in schemas if schema.get("provenance")]
    sources = {}
    # Hoisting only repeated records saves bytes without penalizing a single source.
    for schema in schemas:
        provenance = schema.get("provenance")
        if provenance and sum(other == provenance for other in provenances) > 1:
            source = "source-" + hashlib.sha256(_json(provenance).encode()).hexdigest()[:16]
            if source in sources and sources[source] != provenance:
                raise RetrievalError("Source identifier collision in prompt context")
            sources[source] = copy.deepcopy(provenance)
            del schema["provenance"]
            schema["source"] = source
    if sources:
        result["sources"] = sources
    result["citations"] = [
        {
            key: copy.deepcopy(citation[key])
            for key in ("id", "table", "column", "kind")
            if key in citation
        }
        for citation in packet.get("citations", [])
    ]
    if _bytes(result) > _bytes(packet):
        # Keep the byte contract even for unusually small/hand-supplied packets.
        return copy.deepcopy(packet)
    return result


def _json(value) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _bytes(value) -> int:
    return len(_json(value).encode("utf-8"))


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise RetrievalTimeout("Schema retrieval exceeded its deadline")


def _tokenize(text: str) -> list[str]:
    # Split quoted/camelCase/snake_case identifiers without changing cited originals.
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).replace("_", " ")
    result = []
    for word in re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE):
        if word in _STOPWORDS:
            continue
        # Small deterministic English normalization, not a learned semantic model.
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        result.append(word)
    return result


def _excerpt(text: str, limit: int = 160) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text, False
    return encoded[:limit].decode("utf-8", errors="ignore"), True


def _scalar(value) -> bool:
    return isinstance(value, (str, int, float, bool, type(None))) and not (
        isinstance(value, float) and not math.isfinite(value)
    )


def _project_schemas(schemas: dict[str, dict]) -> dict:
    if not isinstance(schemas, dict) or len(schemas) > _MAX_TABLES:
        raise RetrievalError(f"Expected at most {_MAX_TABLES} runtime tables")
    result = {}
    total_columns = 0
    if any(not isinstance(name, str) for name in schemas):
        raise RetrievalError("Invalid runtime table identifier")
    for name in sorted(schemas):
        if not isinstance(name, str) or not name or len(name.encode()) > 512 or "\x00" in name:
            raise RetrievalError("Invalid runtime table identifier")
        raw = schemas[name]
        if not isinstance(raw, dict) or raw.get("table") != name:
            raise RetrievalError("Schema keys must match their runtime table identifiers")
        columns = raw.get("columns")
        if not isinstance(columns, list) or len(columns) > 1024:
            raise RetrievalError("Expected bounded runtime column metadata")
        projected = {key: copy.deepcopy(raw[key]) for key in _SCHEMA_FIELDS if key in raw}
        projected["columns"] = []
        names = set()
        for column in columns:
            if not isinstance(column, dict) or not isinstance(column.get("name"), str):
                raise RetrievalError("Expected named runtime columns")
            identifier = column["name"]
            if (
                not identifier
                or len(identifier.encode()) > 512
                or "\x00" in identifier
                or identifier in names
            ):
                raise RetrievalError("Invalid or duplicate runtime column identifier")
            names.add(identifier)
            if not isinstance(column.get("type", ""), str):
                raise RetrievalError("Column type metadata must be text")
            if "description" in column and (
                not isinstance(column["description"], str)
                or len(column["description"].encode()) > 2048
            ):
                raise RetrievalError("Column descriptions must be bounded text")
            if "examples" in column and (
                not isinstance(column["examples"], list)
                or len(column["examples"]) > 10
                or not all(_scalar(value) for value in column["examples"])
                or _bytes(column["examples"]) > 2048
            ):
                raise RetrievalError("Examples must be bounded original scalar metadata")
            projected["columns"].append(
                {key: copy.deepcopy(column[key]) for key in _COLUMN_FIELDS if key in column}
            )
        total_columns += len(columns)
        if total_columns + len(schemas) > _MAX_DOCUMENTS:
            raise RetrievalError("Runtime metadata exceeds the document-count limit")
        for field in ("foreign_keys", "published_join_hints"):
            if field in projected and (
                not isinstance(projected[field], list)
                or len(projected[field]) > 1024
                or not all(isinstance(item, dict) for item in projected[field])
            ):
                raise RetrievalError("Runtime relationships must be metadata lists")
        if "provenance" in projected and not isinstance(projected["provenance"], dict):
            raise RetrievalError("Schema provenance must be an object")
        if "provenance" in projected:
            projected["provenance"] = {
                key: value
                for key, value in projected["provenance"].items()
                if key in _PROVENANCE_FIELDS
            }
            if any(
                not isinstance(value, str) or len(value.encode()) > 1024
                for value in projected["provenance"].values()
            ):
                raise RetrievalError("Schema provenance must contain bounded source identifiers")
        result[name] = projected
    # Publisher hints are advisory only and cannot invent identifiers absent at runtime.
    names = {table: {col["name"] for col in schema["columns"]} for table, schema in result.items()}
    for table, schema in result.items():
        validated = []
        for relation in schema.get("published_join_hints", []):
            source_columns, target_columns = (
                relation.get("from_columns"),
                relation.get("to_columns"),
            )
            target = relation.get("to_table")
            if (
                relation.get("from_table") == table
                and isinstance(target, str)
                and target in names
                and isinstance(source_columns, list)
                and isinstance(target_columns, list)
                and source_columns
                and len(source_columns) == len(target_columns)
                and all(
                    isinstance(value, str) and value in names[table] for value in source_columns
                )
                and all(
                    isinstance(value, str) and value in names[target] for value in target_columns
                )
            ):
                validated.append(
                    {
                        key: relation[key]
                        for key in ("from_table", "from_columns", "to_table", "to_columns")
                    }
                )
        if "published_join_hints" in schema:
            schema["published_join_hints"] = validated
    try:
        if _bytes(result) > _MAX_CORPUS_BYTES:
            raise RetrievalError("Runtime metadata exceeds the corpus byte limit")
    except (TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, RetrievalError):
            raise
        raise RetrievalError("Runtime schema metadata must be finite JSON") from None
    return result


class SchemaRetriever:
    """In-memory BM25, optionally fused with normalized embedding similarity.

    Document IDs and the corpus digest bind the database ID and original metadata.
    Whole compact table records are returned or explicitly dropped for budget;
    columns/constraints are never silently removed to make a record fit.
    """

    def __init__(self, schemas: dict[str, dict], *, database_id: str, embedding_provider=None):
        if not isinstance(database_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]{1,128}", database_id
        ):
            raise RetrievalError("Expected a bounded database identifier")
        self.database_id = database_id
        try:
            self._schemas = _project_schemas(schemas)
            self._compacts = {
                name: compact_schema(schema) for name, schema in self._schemas.items()
            }
        except (KeyError, TypeError, ValueError, RecursionError, OverflowError) as exc:
            if isinstance(exc, RetrievalError):
                raise
            raise RetrievalError(
                "Runtime schema metadata is malformed or exceeds its bounds"
            ) from None
        self._corpus_sha = hashlib.sha256(
            _json({"database_id": database_id, "schemas": self._schemas}).encode()
        ).hexdigest()
        self._embedding_provider = embedding_provider
        if embedding_provider is not None and not callable(
            getattr(embedding_provider, "embed", None)
        ):
            raise RetrievalError("Embedding backend must expose an embed method")
        self._lock = threading.RLock()
        self._embedding_identity = None
        self._public_embedding_identity = None
        self._vectors = None
        self._dimension = None
        self._documents, self._table_documents = self._documents_from_schemas()
        self._term_counts = [Counter(_tokenize(document["text"])) for document in self._documents]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        if sum(self._lengths) > 200_000:
            raise RetrievalError("Corpus exceeds the lexical-token limit")
        self._average_length = sum(self._lengths) / len(self._lengths) if self._lengths else 1
        self._df = Counter(term for counts in self._term_counts for term in counts)
        self._graph = self._relationship_graph()
        if embedding_provider is not None:
            self._read_embedding_identity()  # Validate declared identity without calling embed.

    def _documents_from_schemas(self) -> tuple[list[dict], dict[str, dict]]:
        documents, table_documents = [], {}

        def append(table, kind, text, column=None):
            if len(text.encode()) > _MAX_DOCUMENT_BYTES:
                raise RetrievalError("A metadata document exceeds its byte limit")
            identity = {
                "database_id": self.database_id,
                "table": table,
                "kind": kind,
                "column": column,
            }
            document = {
                **identity,
                "id": "schema-" + hashlib.sha256(_json(identity).encode()).hexdigest()[:24],
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            documents.append(document)
            return document

        for table, schema in self._schemas.items():
            compact = self._compacts[table]
            text = (
                f"Database: {self.database_id}\nTable: {table}\nRuntime schema:\n{compact['ddl']}"
            )
            if schema.get("published_join_hints"):
                text += "\nPublisher relationship hints: " + _json(schema["published_join_hints"])
            table_documents[table] = append(table, "table", text)
            for column in schema["columns"]:
                text = f"Database: {self.database_id}\nTable: {table}\nColumn: {column['name']}\nType: {column.get('type', '')}"
                if column.get("description"):
                    text += "\nDescription: " + column["description"]
                if column.get("examples"):
                    text += "\nPublisher examples (not exhaustive): " + _json(column["examples"])
                append(table, "column", text, column["name"])
        if sum(len(document["text"].encode()) for document in documents) > _MAX_CORPUS_BYTES:
            raise RetrievalError("Derived metadata documents exceed the corpus byte limit")
        return documents, table_documents

    def _relationship_graph(self) -> dict[str, set[str]]:
        names = {
            name: {column["name"] for column in schema["columns"]}
            for name, schema in self._schemas.items()
        }
        graph = {name: set() for name in names}
        for source, schema in self._schemas.items():
            for relation in schema.get("foreign_keys", []):
                target = relation.get("table")
                if (
                    source in names
                    and target in names
                    and relation.get("from") in names[source]
                    and (relation.get("to") is None or relation.get("to") in names[target])
                ):
                    graph[source].add(target)
                    graph[target].add(source)
            for relation in schema.get("published_join_hints", []):
                target = relation.get("to_table")
                if (
                    relation.get("from_table") == source
                    and target in names
                    and set(relation.get("from_columns", [])) <= names[source]
                    and set(relation.get("to_columns", [])) <= names[target]
                    and relation.get("from_columns")
                    and relation.get("to_columns")
                ):
                    graph[source].add(target)
                    graph[target].add(source)
        return graph

    def _read_embedding_identity(self) -> tuple[str, dict]:
        try:
            raw = copy.deepcopy(self._embedding_provider.metadata)
            if not isinstance(raw, dict) or not raw or _bytes(raw) > 8192:
                raise ValueError("Invalid embedding identity")
            fingerprint = hashlib.sha256(_json(raw).encode()).hexdigest()
            public = {
                key: value
                for key, value in raw.items()
                if key in _PUBLIC_EMBEDDING_FIELDS
                and _scalar(value)
                and (not isinstance(value, str) or len(value.encode()) <= 512)
            }
            public["identity_sha256"] = fingerprint
            return fingerprint, public
        except Exception:  # noqa: BLE001 - backend metadata may fail with arbitrary exceptions.
            raise RetrievalError("Embedding provider metadata is unavailable or invalid") from None

    @property
    def metadata(self) -> dict:
        with self._lock:
            result = {
                "database_id": self.database_id,
                "corpus_sha256": self._corpus_sha,
                "method": "hybrid_bm25_cosine_rrf"
                if self._embedding_provider is not None
                else "bm25",
                "table_count": len(self._schemas),
                "document_count": len(self._documents),
                "corpus_source": "runtime_schema_and_published_column_metadata_only",
                "bm25": {"k1": 1.5, "b": 0.75},
                "rrf_k": 60,
            }
            if self._embedding_provider is not None:
                _, public = self._read_embedding_identity()
                result["embedding"] = copy.deepcopy(self._public_embedding_identity or public)
                if self._dimension is not None:
                    result["embedding_dimension"] = self._dimension
            return result

    def _bm25(self, terms: set[str], deadline: float) -> list[float]:
        n = len(self._documents)
        scores = []
        for counts, length in zip(self._term_counts, self._lengths, strict=True):
            _check_deadline(deadline)
            score = 0.0
            for term in sorted(terms):
                frequency = counts.get(term, 0)
                if frequency:
                    inverse = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                    score += (
                        inverse
                        * frequency
                        * 2.5
                        / (frequency + 1.5 * (0.25 + 0.75 * length / self._average_length))
                    )
            scores.append(score)
        return scores

    def _embed(self, texts: list[str], deadline: float) -> list[tuple[float, ...]]:
        _check_deadline(deadline)
        before, _ = self._read_embedding_identity()
        if self._embedding_identity is not None and before != self._embedding_identity:
            raise RetrievalError("Embedding provider identity changed after indexing")
        unavailable_before = getattr(self._embedding_provider, "usage_unavailable_calls", None)
        try:
            vectors = self._embedding_provider.embed(
                texts, timeout_seconds=deadline - time.monotonic()
            )
        except Exception:  # noqa: BLE001 - never expose backend secrets or silently fall back.
            if time.monotonic() >= deadline:
                raise RetrievalTimeout(
                    "Embedding provider exceeded the retrieval deadline"
                ) from None
            raise RetrievalError(
                "Embedding provider failed; no lexical fallback was used"
            ) from None
        _check_deadline(deadline)
        unavailable_after = getattr(self._embedding_provider, "usage_unavailable_calls", None)
        if unavailable_after is not None and (
            type(unavailable_after) is not int
            or unavailable_after < 0
            or (
                unavailable_before is not None
                and (type(unavailable_before) is not int or unavailable_after != unavailable_before)
            )
            or (unavailable_before is None and unavailable_after > 0)
        ):
            raise RetrievalError("Embedding usage is unavailable; no fallback was used")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise RetrievalError("Embedding backend returned the wrong vector count")
        normalized = []
        for vector in vectors:
            _check_deadline(deadline)
            if not isinstance(vector, list) or not 1 <= len(vector) <= _MAX_VECTOR_DIMENSION:
                raise RetrievalError("Embedding vector dimension is invalid")
            if self._dimension is not None and len(vector) != self._dimension:
                raise RetrievalError("Embedding dimensions changed between documents and query")
            if len(self._documents) * len(vector) > _MAX_DENSE_ELEMENTS:
                raise RetrievalError("Embedding corpus exceeds the dense-element memory limit")
            try:
                if any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    for value in vector
                ):
                    raise ValueError
                numeric = [float(value) for value in vector]
                if not all(math.isfinite(value) for value in numeric):
                    raise ValueError
            except (ValueError, OverflowError):
                raise RetrievalError("Embedding vectors must contain only finite numbers")
            norm = math.hypot(*numeric)
            if not math.isfinite(norm) or norm == 0:
                raise RetrievalError("Embedding vectors must have finite nonzero norms")
            self._dimension = len(vector)
            normalized.append(tuple(value / norm for value in numeric))
        after, public = self._read_embedding_identity()
        if self._embedding_identity is not None and after != self._embedding_identity:
            raise RetrievalError("Embedding provider identity changed during indexing")
        for field in ("dimension", "dimensions", "embedding_dimension"):
            if field in public and (
                type(public[field]) is not int or public[field] != self._dimension
            ):
                raise RetrievalError(
                    "Declared embedding dimension contradicts the returned vectors"
                )
        self._embedding_identity, self._public_embedding_identity = after, public
        return normalized

    def _semantic_scores(self, query: str, deadline: float) -> list[float]:
        if self._vectors is None:
            vectors = []
            texts = [document["text"] for document in self._documents]
            for offset in range(0, len(texts), _BATCH_SIZE):
                vectors.extend(self._embed(texts[offset : offset + _BATCH_SIZE], deadline))
            self._vectors = tuple(vectors)
        query_vector = self._embed([query], deadline)[0]
        result = []
        for vector in self._vectors:
            _check_deadline(deadline)
            result.append(math.fsum(a * b for a, b in zip(vector, query_vector, strict=True)))
        return result

    def _ranked_hits(
        self, query: str, terms: set[str], top_k: int, deadline: float
    ) -> tuple[list[dict], int]:
        lexical = self._bm25(terms, deadline)
        lexical_order = sorted(
            (i for i, value in enumerate(lexical) if value > 0),
            key=lambda i: (-lexical[i], self._documents[i]["id"]),
        )
        semantic = (
            self._semantic_scores(query, deadline)
            if self._embedding_provider is not None and self._documents
            else None
        )
        scores = lexical
        lexical_ranks = {index: rank for rank, index in enumerate(lexical_order[:50], 1)}
        semantic_ranks = {}
        if semantic is not None:
            order = sorted(
                range(len(semantic)), key=lambda i: (-semantic[i], self._documents[i]["id"])
            )
            semantic_ranks = {index: rank for rank, index in enumerate(order[:50], 1)}
            scores = [
                (1 / (60 + lexical_ranks[i]) if i in lexical_ranks else 0)
                + (1 / (60 + semantic_ranks[i]) if i in semantic_ranks else 0)
                for i in range(len(self._documents))
            ]
        order = sorted(
            (i for i, value in enumerate(scores) if value > 0),
            key=lambda i: (-scores[i], self._documents[i]["id"]),
        )
        hits = []
        for rank, index in enumerate(order[:top_k], 1):
            document = self._documents[index]
            hit = {key: document[key] for key in ("id", "table", "kind", "column")}
            hit.update(
                rank=rank, score=round(scores[index], 10), bm25_score=round(lexical[index], 8)
            )
            if semantic is not None:
                hit.update(
                    cosine_similarity=round(semantic[index], 8),
                    lexical_rank=lexical_ranks.get(index),
                    semantic_rank=semantic_ranks.get(index),
                )
            hits.append(hit)
        return hits, len(lexical_order)

    def _expand(self, primary: list[str], deadline: float) -> tuple[list[str], list[dict]]:
        selected, expansion = list(primary), []

        def add(table, reason, path):
            if (
                table not in selected
                and len(expansion) < _MAX_EXPANSION
                and len(selected) < _MAX_HYDRATED_TABLES
            ):
                selected.append(table)
                expansion.append({"table": table, "reason": reason, "path": path})

        for source, target in combinations(primary, 2):
            queue, visited = deque([[source]]), {source}
            while queue:
                _check_deadline(deadline)
                path = queue.popleft()
                if path[-1] == target:
                    for table in path[1:-1]:
                        add(table, "fk_bridge", path)
                    break
                if len(path) < 4:
                    for neighbor in sorted(self._graph[path[-1]]):
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append([*path, neighbor])
        neighbors = 0
        for table in primary:
            for neighbor in sorted(self._graph[table]):
                if neighbors < 2 and neighbor not in selected:
                    old_length = len(selected)
                    add(neighbor, "fk_neighbor", [table, neighbor])
                    neighbors += int(len(selected) > old_length)
        return selected, expansion

    def _citation(self, identifier: str) -> dict:
        document = next(document for document in self._documents if document["id"] == identifier)
        text, truncated = _excerpt(document["text"])
        result = {key: document[key] for key in ("id", "table", "column", "kind", "text_sha256")}
        result.update(text=text, excerpt_truncated=truncated)
        if self._schemas[document["table"]].get("provenance"):
            result["provenance"] = copy.deepcopy(self._schemas[document["table"]]["provenance"])
        return result

    def _pack(self, hits: list[dict], matched: int, budget: int, deadline: float) -> dict:
        original_primary = list(dict.fromkeys(hit["table"] for hit in hits))
        result = {
            "schemas": [],
            "tables": [],
            "hits": copy.deepcopy(hits),
            "citations": [self._citation(hit["id"]) for hit in hits],
            "schema_citations": {},
            "inventory": list(self._schemas),
            "metadata": self.metadata,
            "truncated": False,
            "dropped_tables": [],
            "expansion": [],
            "coverage": {
                "scope": "retrieved_schema_subset_not_answer_verification",
                "total_tables": len(self._schemas),
                "hydrated_tables": 0,
                "matching_lexical_documents": matched,
                "requested_hits": len(hits),
                "returned_hits": len(hits),
                "dropped_hit_count": 0,
                "primary_tables": original_primary,
            },
            "context_bytes": 0,
        }
        while _bytes(result) > budget and result["hits"]:
            removed = result["hits"].pop()
            result["citations"] = [
                item for item in result["citations"] if item["id"] != removed["id"]
            ]
            result["coverage"]["returned_hits"] -= 1
            result["coverage"]["dropped_hit_count"] += 1
            result["truncated"] = True
        if _bytes(result) > budget:
            raise RetrievalError(
                "Byte budget cannot hold the complete table inventory and provenance"
            )
        primary = list(dict.fromkeys(hit["table"] for hit in result["hits"]))[:_MAX_HYDRATED_TABLES]
        candidates, expansion = self._expand(primary, deadline)
        expansion_by_table = {item["table"]: item for item in expansion}
        for table in candidates:
            _check_deadline(deadline)
            proposal = copy.deepcopy(result)
            proposal["schemas"].append(copy.deepcopy(self._compacts[table]))
            proposal["tables"].append(table)
            table_id = self._table_documents[table]["id"]
            proposal["schema_citations"][table] = table_id
            if table_id not in {item["id"] for item in proposal["citations"]}:
                proposal["citations"].append(self._citation(table_id))
            if table in expansion_by_table:
                proposal["expansion"].append(expansion_by_table[table])
            proposal["coverage"]["hydrated_tables"] += 1
            # Reserve report bookkeeping for every remaining possible dropped table.
            if _bytes(proposal) + _bytes(candidates) + 128 <= budget:
                result = proposal
        result["dropped_tables"] = [
            table
            for table in dict.fromkeys([*original_primary, *candidates])
            if table not in result["tables"]
        ]
        result["truncated"] = result["truncated"] or bool(result["dropped_tables"])
        result["coverage"]["unhydrated_table_count"] = len(self._schemas) - len(result["tables"])
        if not hits:
            result["coverage"]["note"] = (
                "No metadata terms matched; inspect a named table from the inventory instead of inventing a schema."
            )
        for _ in range(3):
            result["context_bytes"] = _bytes(result)
        if _bytes(result) > budget:
            raise RetrievalError("Retrieval bookkeeping exceeded the context byte budget")
        return result

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        max_context_bytes: int = 24000,
        timeout_seconds: float | None = None,
    ) -> dict:
        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query.encode()) > _MAX_QUERY_BYTES
        ):
            raise RetrievalError("Retrieval query must contain 1..8192 UTF-8 bytes")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise RetrievalError("top_k must be an integer in [1,10]")
        if type(max_context_bytes) is not int or not 4096 <= max_context_bytes <= 60000:
            raise RetrievalError("max_context_bytes must be an integer in [4096,60000]")
        timeout = 30.0 if timeout_seconds is None else timeout_seconds
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= 300
        ):
            raise RetrievalError("Retrieval timeout must be finite and in (0,300] seconds")
        deadline = time.monotonic() + timeout
        terms = _tokenize(query)
        if len(terms) > 1024:
            raise RetrievalError("Query exceeds the lexical-token limit")
        if not self._lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise RetrievalTimeout("Retrieval index is busy beyond the deadline")
        try:
            _check_deadline(deadline)
            hits, matched = self._ranked_hits(query, set(terms), top_k, deadline)
            result = self._pack(hits, matched, max_context_bytes, deadline)
            _check_deadline(deadline)
            return result
        finally:
            self._lock.release()
