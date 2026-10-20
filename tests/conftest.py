"""Evaluator controls use known labels; they are never agent predictions."""

from __future__ import annotations

import copy
import json
from collections import deque

import pytest

from dcma.acquire import ROOT
from dcma.oracle import load_cases, validate_baseline


@pytest.fixture(scope="session")
def cases():
    return load_cases()


@pytest.fixture(scope="session")
def control_report():
    def make(case):
        project = case["request"]["project_id"]
        if not (ROOT / ".data/baselines" / project / "provenance.json").exists():
            pytest.skip("Run python -m dcma.acquire and python -m dcma.prepare first")
        baseline, config, manifest = validate_baseline(project)
        provenance = json.loads((baseline / "provenance.json").read_text())
        source = next(
            uid
            for uid, node in manifest["sources"].items()
            if node["name"] == case["request"]["table"]
        )
        nodes = {
            node["name"]: node
            for node in manifest["nodes"].values()
            if node["resource_type"] == "model"
        }
        findings = []
        for name, label in case["expected"].items():
            queue = deque([[source]])
            path = []
            while queue:
                current = queue.popleft()
                if current[-1] == nodes[name]["unique_id"]:
                    path = current
                    break
                for child in manifest["child_map"].get(current[-1], []):
                    queue.append(current + [child])
            file = nodes[name]["original_file_path"]
            text = (baseline / file).read_text()
            findings.append(
                {
                    "model": name,
                    "classification": label,
                    "reason": case["rationale"],
                    "dependency_path": path,
                    "evidence": [
                        {
                            "path": file,
                            "start_line": 1,
                            "end_line": len(text.splitlines()),
                            "quote": text.strip(),
                        }
                    ],
                }
            )
        return {
            "schema_version": 1,
            "request": copy.deepcopy(case["request"]),
            "manifest_sha256": provenance["manifest_sha256"],
            "baseline_database_sha256": provenance["baseline_database_sha256"],
            "findings": findings,
            "coverage": {
                "scope": "selected_dbt_subgraph",
                "inspected_models": config["model_order"],
                "limitations": ["Development evaluator control; labels supplied directly."],
            },
            "conclusion": "Evaluator control fixture, not an agent-generated assessment.",
        }

    return make
