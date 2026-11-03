"""Offline verified-workflow transport/UI tests; no benchmark content or model calls."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from dcma.nlq import api, cli, evaluation, providers

HEADERS = {"X-DCMA-Client": "1"}
DEFAULTS = {
    "candidate_count": 1,
    "context_mode": "full",
    "semantic_policy": "enforce",
    "value_probe_limit": 2,
}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for variable in (
        "NLQ_WORKFLOW",
        "NLQ_GROUNDING",
        "NLQ_PROVIDER",
        "DCMA_TOKEN",
        "OLLAMA_HOST",
        "VERIFIED_CANDIDATE_COUNT",
        "VERIFIED_CONTEXT_MODE",
        "VERIFIED_SEMANTIC_POLICY",
        "VERIFIED_VALUE_PROBE_LIMIT",
        "RAG_RETRIEVAL_BACKEND",
        "RAG_EMBEDDING_MODEL",
        "RAG_RETRIEVAL_TOP_K",
        "RAG_RETRIEVAL_MAX_BYTES",
        "NLQ_RESPONSE_MODE",
        "OLLAMA_THINK",
        "NLQ_MAX_REQUEST_SECONDS",
    ):
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def verified(monkeypatch):
    """Only an interface double; the actual verifier has separate behavioral tests."""
    module = ModuleType("dcma.nlq.verified")
    module.validated = []
    module.calls = []

    def validate(options=None):
        options = dict(options or {})
        module.validated.append(dict(options))
        if set(options) - set(DEFAULTS):
            raise ValueError("Unknown verification setting")
        result = {**DEFAULTS, **options}
        if type(result["candidate_count"]) is not int or result["candidate_count"] not in (1, 3):
            raise ValueError("candidate_count must be 1 or 3")
        if result["context_mode"] not in ("full", "rag") or result["semantic_policy"] not in (
            "audit",
            "enforce",
        ):
            raise ValueError("Invalid verification mode")
        if (
            type(result["value_probe_limit"]) is not int
            or not 0 <= result["value_probe_limit"] <= 4
        ):
            raise ValueError("value_probe_limit must be 0..4")
        return result

    def run(database, request, strategy="agent", provider=None, **kwargs):
        module.calls.append((database, request, strategy, provider, kwargs))
        return {
            "request": request.model_dump(),
            "status": "abstained",
            "sql": None,
            "assumptions": ["Untrusted <business assumption>"],
            "explanation": "Review needed.",
            "execution": None,
            "error": None,
            "trace": [],
            "metrics": {
                "workflow": "verified",
                "correctness_verified": False,
                "semantic_review": {
                    "policy": kwargs["verification_options"]["semantic_policy"],
                    "context_mode": kwargs["verification_options"]["context_mode"],
                    "candidate_count_requested": kwargs["verification_options"]["candidate_count"],
                    "candidates_generated": 1,
                    "selected_candidate_id": None,
                    "issues": [
                        {
                            "code": "REVIEW",
                            "severity": "warning",
                            "message": "Needs human review",
                            "evidence": {"observed": "<script>untrusted</script>"},
                        }
                    ],
                    "candidates": [
                        {
                            "id": 1,
                            "status": "rejected",
                            "sql": "<untrusted proposal>",
                            "eligible": False,
                        }
                    ],
                    "semantic_correctness_verified": False,
                },
            },
        }

    module.validate_verification_options = validate
    module.run_verified_query = run
    monkeypatch.setitem(sys.modules, "dcma.nlq.verified", module)
    return module


def invoke(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["bird-agent", *map(str, arguments)])
    cli.main()


def forbidden(*_args, **_kwargs):
    pytest.fail("Invalid/unapproved configuration must not construct providers or open data")


@pytest.mark.parametrize(
    "arguments",
    [
        ["--candidate-count", "1"],
        ["--context-mode", "full"],
        ["--semantic-policy", "audit"],
        ["--value-probe-limit", "0"],
    ],
)
def test_verification_flags_rejected_outside_explicit_workflow(monkeypatch, arguments):
    monkeypatch.setattr(evaluation, "run_benchmark", forbidden)
    monkeypatch.setattr(providers, "ollama_model_metadata", forbidden)
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch, "benchmark", "--model", "fixture", "--allow-model-calls", *arguments)
    assert error.value.code == 2


def test_verified_cli_still_requires_model_consent(verified, monkeypatch, tmp_path):
    monkeypatch.setattr("dcma.nlq.database.SQLiteDatabase", forbidden)
    monkeypatch.setattr(providers, "create_provider", forbidden)
    with pytest.raises(SystemExit) as error:
        invoke(
            monkeypatch,
            "query",
            "--workflow",
            "verified",
            "--database",
            tmp_path / "unopened.sqlite",
            "--question",
            "Offline interface fixture",
            "--model",
            "fixture",
        )
    assert error.value.code == 2
    assert verified.calls == []


@pytest.mark.parametrize("value", ["-1", "5"])
def test_bad_verified_probe_limit_fails_before_provider_work(verified, monkeypatch, value):
    monkeypatch.setattr(evaluation, "run_benchmark", forbidden)
    with pytest.raises(SystemExit) as error:
        invoke(
            monkeypatch,
            "benchmark",
            "--workflow",
            "verified",
            "--model",
            "fixture",
            "--value-probe-limit",
            value,
            "--allow-model-calls",
        )
    assert error.value.code == 2


@pytest.mark.parametrize("context", ["full", "rag"])
def test_cli_forwards_verified_options_and_provider_grammar(
    verified, monkeypatch, tmp_path, context
):
    database, provider = object(), object()
    factories = []
    monkeypatch.setattr("dcma.nlq.database.SQLiteDatabase", lambda _path: database)
    monkeypatch.setattr(
        providers, "create_provider", lambda *a, **kw: factories.append(kw) or provider
    )
    arguments = [
        "query",
        "--workflow",
        "verified",
        "--context-mode",
        context,
        "--candidate-count",
        3,
        "--semantic-policy",
        "audit",
        "--value-probe-limit",
        4,
        "--database",
        tmp_path / "unopened.sqlite",
        "--question",
        "Offline interface fixture",
        "--model",
        "fixture",
        "--allow-model-calls",
    ]
    if context == "rag":
        arguments += ["--retrieval-top-k", 3]
    with pytest.raises(SystemExit) as exit_status:  # Fixture deliberately requests review.
        invoke(monkeypatch, *arguments)
    assert exit_status.value.code == 1
    assert factories[0]["require_plan"] is True
    assert factories[0].get("allow_retrieval", False) is (context == "rag")
    assert verified.calls[0][:4] == (database, verified.calls[0][1], "agent", provider)
    options = verified.calls[0][4]
    assert options["verification_options"] == {
        "candidate_count": 3,
        "context_mode": context,
        "semantic_policy": "audit",
        "value_probe_limit": 4,
    }
    assert ("retrieval_options" in options) is (context == "rag")
    if context == "rag":
        assert options["retrieval_options"]["top_k"] == 3


def test_cli_benchmark_forwards_configuration_once_with_one_shared_budget(verified, monkeypatch):
    calls = []
    monkeypatch.setattr(
        evaluation,
        "run_benchmark",
        lambda *a, **kw: calls.append(kw) or {"scores": {"valid_evaluation": True}},
    )
    invoke(
        monkeypatch,
        "benchmark",
        "--workflow",
        "verified",
        "--candidate-count",
        3,
        "--model",
        "fixture",
        "--max-tokens",
        12000,
        "--max-seconds",
        90,
        "--allow-model-calls",
    )
    assert len(calls) == 1
    assert calls[0]["workflow"] == "verified"
    assert calls[0]["verification_options"] == {**DEFAULTS, "candidate_count": 3}
    assert calls[0]["budget"].max_tokens == 12000 and calls[0]["budget"].max_seconds == 90
    assert "retrieval_options" not in calls[0]


def test_cli_full_context_rejects_retrieval_flags(verified, monkeypatch):
    monkeypatch.setattr(evaluation, "run_benchmark", forbidden)
    with pytest.raises(SystemExit) as error:
        invoke(
            monkeypatch,
            "benchmark",
            "--workflow",
            "verified",
            "--model",
            "fixture",
            "--retrieval-top-k",
            3,
            "--allow-model-calls",
        )
    assert error.value.code == 2


@pytest.mark.parametrize("context", ["full", "rag"])
def test_api_verified_is_lazy_consent_gated_and_exposes_only_public_settings(
    verified, monkeypatch, tmp_path, context
):
    monkeypatch.setenv("NLQ_WORKFLOW", "verified")
    monkeypatch.setenv("NLQ_PROVIDER", "ollama")
    monkeypatch.setenv("VERIFIED_CONTEXT_MODE", context)
    monkeypatch.setenv("VERIFIED_CANDIDATE_COUNT", "3")
    factories = []
    monkeypatch.setattr(api, "create_provider", lambda **kw: factories.append(kw) or object())
    with TestClient(
        api.create_app(databases={"fixture": object()}, store_path=tmp_path / "jobs.sqlite")
    ) as client:
        state = client.get("/api/databases", headers=HEADERS).json()
        assert state["workflow"] == "verified" and state["llm_configured"] is True
        assert state["verification_settings"] == {
            **DEFAULTS,
            "context_mode": context,
            "candidate_count": 3,
        }
        assert factories == verified.calls == []
        assert "11434" not in json.dumps(state)
        body = {
            "request": {"database_id": "fixture", "question": "Offline API software fixture"},
            "consent_to_model": False,
        }
        assert client.post("/api/queries", headers=HEADERS, json=body).status_code == 422
        assert factories == verified.calls == []
        response = client.post(
            "/api/queries", headers=HEADERS, json={**body, "consent_to_model": True}
        )
        assert response.status_code == 202
        for _ in range(100):
            job = client.get("/api/queries/" + response.json()["id"], headers=HEADERS).json()
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        assert job["status"] == job["result"]["status"] == "abstained"
        assert job["result"]["metrics"]["correctness_verified"] is False
        assert job["result"]["metrics"]["semantic_review"]["issues"]
        assert factories[0]["require_plan"] is True
        assert factories[0].get("allow_retrieval", False) is (context == "rag")
        assert ("retrieval_options" in verified.calls[0][4]) is (context == "rag")
        history = client.get("/api/history", headers=HEADERS).json()["queries"][0]
        assert history["id"] == job["id"] and history["status"] == "abstained"


@pytest.mark.parametrize(
    "workflow_name,settings",
    [
        ("legacy", {"VERIFIED_CANDIDATE_COUNT": "1"}),
        ("verified", {"VERIFIED_CANDIDATE_COUNT": "2"}),
        ("verified", {"VERIFIED_VALUE_PROBE_LIMIT": "NaN"}),
        ("verified", {"RAG_RETRIEVAL_TOP_K": "3"}),
    ],
)
def test_api_rejects_invalid_or_irrelevant_settings_even_with_custom_provider(
    verified, monkeypatch, tmp_path, workflow_name, settings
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
        state = client.get("/api/databases", headers=HEADERS).json()
        assert state["llm_configured"] is False
        body = {
            "request": {"database_id": "fixture", "question": "Offline fixture"},
            "consent_to_model": True,
        }
        assert client.post("/api/queries", headers=HEADERS, json=body).status_code == 422
        assert verified.calls == []


def test_semantic_review_ui_uses_text_nodes_and_preserves_untrusted_evidence():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable for offline DOM rendering regression")
    script = Path(__file__).parents[1] / "src/dcma/nlq/web/app.js"
    harness = r"""
const fs = require('fs'), vm = require('vm');
class Node {
  constructor(tag) { this.tag = tag; this.children = []; this._text = ''; this.hidden = false; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text; }
  set innerHTML(value) { throw Error('Unsafe HTML assignment'); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this._text = ''; this.children = [...nodes]; }
  addEventListener() {}
}
const nodes = new Map();
const document = {getElementById(id) { if (!nodes.has(id)) nodes.set(id, new Node(id)); return nodes.get(id); }, createElement(tag) { return new Node(tag); }, createTextNode(value) { const node = new Node('text'); node.textContent = value; return node; }};
const context = vm.createContext({document, console, setTimeout, clearTimeout});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8').replace(/\ninitialize\(\);\s*$/, '\n'), context);
const attack = '<img src=x onerror=alert(1)>';
context.showSemanticReview({semantic_review:{policy:'enforce',context_mode:'full',candidates_generated:1,selected_candidate_id:null,issues:[{code:'REVIEW',severity:'warning',message:attack,evidence:{observed:attack}}],candidates:[{id:1,status:'rejected',sql:attack,eligible:false}],semantic_correctness_verified:false}}, 'abstained');
function text(node) { return node._text + node.children.map(text).join(''); }
console.log(JSON.stringify({hidden:nodes.get('semantic-review').hidden,summary:text(nodes.get('semantic-summary')),issues:text(nodes.get('semantic-issues')),candidates:text(nodes.get('candidate-summaries')),details:text(nodes.get('semantic-details'))}));
"""
    completed = subprocess.run(
        [node, "-e", harness, str(script)], capture_output=True, text=True, check=True
    )
    rendered = json.loads(completed.stdout)
    assert rendered["hidden"] is False
    assert "Review needed" in rendered["summary"]
    assert "<img src=x onerror=alert(1)>" in rendered["issues"]
    assert "<img src=x onerror=alert(1)>" in rendered["candidates"]
    assert "semantic_correctness_verified" in rendered["details"]
    html = script.with_name("index.html").read_text()
    assert 'id="semantic-review"' in html and 'id="workflow-status"' in html
    assert "Checks, not correctness proof" in html


@pytest.mark.parametrize(
    "status,review_required,available,registered",
    [
        ("abstained", False, True, True),
        ("completed", True, True, True),
        ("completed", False, False, True),
        ("abstained", False, True, False),
    ],
)
def test_manual_clarification_restores_request_resets_consent_and_never_submits(
    status, review_required, available, registered
):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable for the offline DOM integration regression")
    script = Path(__file__).parents[1] / "src/dcma/nlq/web/app.js"
    harness = r"""
const fs = require('fs'), vm = require('vm');
let focused = null, requests = 0;
class Node {
  constructor(tag) { this.tag = tag; this.children = []; this._text = ''; this.value = ''; this.checked = false; this.hidden = false; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text; }
  set innerHTML(value) { throw Error('Unsafe HTML assignment'); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this._text = ''; this.children = [...nodes]; }
  addEventListener() {}
  focus() { focused = this.tag; }
  setSelectionRange(start, end) { this.selection = [start, end]; }
  scrollIntoView() {}
}
const nodes = new Map();
const document = {getElementById(id) { if (!nodes.has(id)) nodes.set(id, new Node(id)); return nodes.get(id); }, createElement(tag) { return new Node(tag); }, createTextNode(value) { const node = new Node('text'); node.textContent = value; return node; }};
const context = vm.createContext({document, console, setTimeout, clearTimeout, fetch() { requests += 1; throw Error('Clarification must not automatically submit'); }});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8').replace(/\ninitialize\(\);\s*$/, '\n'), context);
document.getElementById('question').value = 'Unsaved current draft';
document.getElementById('evidence').value = 'Draft context';
document.getElementById('evidence').parentElement = new Node('details');
document.getElementById('database').value = 'fixture';
document.getElementById('consent').checked = true;
const input = JSON.parse(process.argv[2]);
const request = {database_id:'fixture',question:'Original software fixture question',evidence:'Original human context'};
const job = {id:'original-job',status:input.status,events:[],request:{request,strategy:'agent'},result:{request,status:input.status,sql:null,execution:null,explanation:'Please define the qualifying customer population.',assumptions:[],metrics:{semantic_review:{review_required:input.review_required}}}};
vm.runInContext("state.configured = true; state.databases = " + (input.registered ? "[{id:'fixture'}]" : "[{id:'other-database'}]") + ";", context);
context.renderJob(job);
const visible = !document.getElementById('clarify-retry').hidden;
context.clarifyAndRetry();
console.log(JSON.stringify({visible,database:nodes.get('database').value,question:nodes.get('question').value,evidence:nodes.get('evidence').value,consent:nodes.get('consent').checked,expanded:nodes.get('evidence').parentElement.open === true,focused,requests,runDisabled:nodes.get('run').disabled,notice:nodes.get('notice')?.textContent || '',explanation:nodes.get('explanation').textContent,selection:nodes.get('evidence').selection}));
"""
    completed = subprocess.run(
        [
            node,
            "-e",
            harness,
            str(script),
            json.dumps(
                {"status": status, "review_required": review_required, "registered": registered}
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rendered = json.loads(completed.stdout)
    assert rendered["visible"] is available
    assert rendered["requests"] == 0
    assert rendered["explanation"] == "Please define the qualifying customer population."
    if available:
        assert rendered["question"] == "Original software fixture question"
        assert rendered["evidence"] == "Original human context"
        assert rendered["consent"] is False and rendered["runDisabled"] is True
        assert rendered["expanded"] is True and rendered["focused"] == "evidence"
        assert rendered["selection"] == [len("Original human context")] * 2
        assert rendered["notice"].startswith(
            "Add the missing business definition or clarify intent, then submit a new run"
        )
        assert rendered["database"] == ("fixture" if registered else "")
        if not registered:
            assert "original database is no longer registered" in rendered["notice"]
    else:
        assert rendered["question"] == "Unsaved current draft"
        assert rendered["consent"] is True and rendered["focused"] is None
    html = script.with_name("index.html").read_text()
    assert 'id="clarify-retry"' in html and "Manual clarification" in html
    assert '$("clarify-retry").addEventListener("click", clarifyAndRetry)' in script.read_text()
