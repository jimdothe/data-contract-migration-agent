"""Prompt projection mechanics, not benchmark question/SQL-label generation."""

from __future__ import annotations

import copy
import json

from dcma.nlq.retrieval import SchemaRetriever, prompt_context


def test_prompt_projection_preserves_every_hydrated_fact_and_source():
    provenance = {"source": "software-metadata-fixture", "revision": "fixed", "sha256": "a" * 64}
    schemas = {
        name: {
            "table": name,
            "columns": [
                {"name": "id", "type": "INTEGER", "nullable": False, "primary_key_position": 1},
                {
                    "name": "value",
                    "type": "TEXT",
                    "nullable": True,
                    "description": "Exact original value",
                    "examples": ["A", "B"],
                },
            ],
            "foreign_keys": [],
            "provenance": copy.deepcopy(provenance),
        }
        for name in ["first", "second"]
    }
    packet = SchemaRetriever(schemas, database_id="fixture").retrieve("first second value", top_k=4)
    before = copy.deepcopy(packet)
    compact = prompt_context(packet)
    assert packet == before
    assert compact["tables"] == packet["tables"]
    assert compact["inventory"] == packet["inventory"]
    assert compact["truncated"] == packet["truncated"]
    assert compact["dropped_tables"] == packet["dropped_tables"]
    assert compact["metadata"] == packet["metadata"]
    assert "hits" not in compact
    assert len(compact["sources"]) == 1
    for original, projected in zip(packet["schemas"], compact["schemas"], strict=True):
        restored = copy.deepcopy(projected)
        restored["provenance"] = compact["sources"][restored.pop("source")]
        assert restored == original  # Includes every quoted DDL/column/constraint/example.
    assert [item["id"] for item in compact["citations"]] == [
        item["id"] for item in packet["citations"]
    ]
    assert all("text" not in item and "text_sha256" not in item for item in compact["citations"])
    assert len(json.dumps(compact).encode()) < len(json.dumps(packet).encode())


def test_tiny_partial_packet_does_not_grow_or_get_mutated():
    packet = {"schemas": [], "tables": []}
    compact = prompt_context(packet)
    assert compact == packet
    assert compact is not packet
