from __future__ import annotations

import re
import shutil
import subprocess
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from dcma.api import create_app
from dcma.store import JobStore
from dcma.workspace import Project

HEADERS = {"X-DCMA-Client": "1"}
SUBMISSION = {
    "request": {
        "request_id": "web-test",
        "project_id": "mrr001",
        "table": "subscription_periods",
        "column": "customer_id",
        "kind": "rename",
        "new_name": "subscriber_id",
    },
    "strategy": "rules",
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.setenv("DCMA_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    for key in (
        "DCMA_OLLAMA_NUM_CTX",
        "DCMA_MAX_REQUEST_SECONDS",
        "DCMA_MAX_SECONDS",
        "DCMA_MAX_OUTPUT_TOKENS",
        "DCMA_MAX_TOKENS",
        "DCMA_EVIDENCE_MODE",
        "DCMA_THINK",
    ):
        monkeypatch.delenv(key, raising=False)
    app = create_app(
        projects={"mrr001": Project.benchmark("mrr001")}, store_path=tmp_path / "jobs.sqlite3"
    )
    with TestClient(app) as client:
        yield client


def test_full_web_to_database_investigation(client):
    assert client.get("/").status_code == 200
    assert "Data Contract Migration Agent" in client.get("/").text
    assert client.get("/assets/app.js").status_code == 200
    projects = client.get("/api/projects", headers=HEADERS).json()
    assert projects["projects"][0]["id"] == "mrr001"
    assert (
        projects["projects"][0]["compatibility_policy"]["allow_lossless_integer_widening"] is True
    )

    assert "connection" not in str(projects).lower()
    columns = client.get(
        "/api/projects/mrr001/columns?schema=main&table=subscription_periods", headers=HEADERS
    )
    assert columns.status_code == 200
    response = client.post("/api/investigations", json=SUBMISSION, headers=HEADERS)
    assert response.status_code == 202
    job_id = response.json()["id"]
    for _ in range(100):
        job = client.get("/api/investigations/" + job_id, headers=HEADERS).json()
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(0.02)
    assert job["status"] == "completed", job
    assert len(job["result"]["assessment"]["findings"]) == 3
    review = job["result"]["review"]
    assert review["verdict"] == "block"
    assert review["classification_counts"]["confirmed_breaking"] == 2
    assert sum(review["classification_counts"].values()) == 3
    assert review["migration_execution_authorized"] is False
    assert job["events"][-1]["kind"] == "completed"
    assert (
        client.get("/api/investigations", headers=HEADERS).json()["investigations"][0]["id"]
        == job_id
    )


def test_metadata_routes_do_not_fingerprint_customer_database(client, monkeypatch):
    from dcma.adapters import Database

    monkeypatch.setattr(
        Database,
        "fingerprint",
        lambda *args, **kwargs: pytest.fail("Metadata browsing must not hash the database"),
    )
    projects = client.get("/api/projects", headers=HEADERS)
    assert projects.status_code == 200
    metadata = projects.json()["projects"][0]
    assert metadata["metadata_status"] == "ready"
    assert metadata["database_fingerprint"] is None
    assert metadata["database_fingerprint_status"] == "not_computed_for_metadata"
    columns = client.get(
        "/api/projects/mrr001/columns?schema=main&table=subscription_periods", headers=HEADERS
    )
    assert columns.status_code == 200
    assert "customer_id" in {column["name"] for column in columns.json()["columns"]}


def test_cross_origin_and_unknown_hosts_rejected(client):
    assert client.get("/api/projects").status_code == 403
    assert (
        client.get(
            "/api/projects", headers={**HEADERS, "Origin": "https://evil.example"}
        ).status_code
        == 403
    )
    assert (
        client.get("/api/projects", headers={**HEADERS, "Host": "evil.example"}).status_code == 400
    )


def test_model_consent_and_configuration(client, monkeypatch):
    data = {**SUBMISSION, "strategy": "workflow"}
    assert client.post("/api/investigations", json=data, headers=HEADERS).status_code == 422
    monkeypatch.setenv("DCMA_PROVIDER", "unsupported")
    assert (
        client.post(
            "/api/investigations", json={**data, "consent_to_model": True}, headers=HEADERS
        ).status_code
        == 422
    )


def test_unregistered_resources_rejected(client):
    assert (
        client.get(
            "/api/projects/mrr001/columns?schema=main&table=not_a_source", headers=HEADERS
        ).status_code
        == 404
    )
    data = {**SUBMISSION, "request": {**SUBMISSION["request"], "project_id": "unregistered"}}
    assert client.post("/api/investigations", json=data, headers=HEADERS).status_code == 404
    assert client.get("/api/investigations/missing", headers=HEADERS).status_code == 404


def test_request_body_size_limit(client):
    response = client.post(
        "/api/investigations",
        content="x" * 70000,
        headers={**HEADERS, "Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_bearer_token_not_stored_or_exposed(tmp_path, monkeypatch):
    monkeypatch.setenv("DCMA_TOKEN", "test-local-token")
    with TestClient(create_app(projects={}, store_path=tmp_path / "jobs.sqlite3")) as client:
        assert client.get("/api/projects", headers=HEADERS).status_code == 401
        response = client.get(
            "/api/projects", headers={**HEADERS, "Authorization": "Bearer test-local-token"}
        )
        assert response.status_code == 200
        assert "test-local-token" not in response.text


def test_interrupted_jobs_are_not_reported_as_completed(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.create("unfinished", SUBMISSION)
    store.update("unfinished", "running")
    reopened = JobStore(tmp_path / "jobs.sqlite3")
    assert reopened.get("unfinished")["status"] == "interrupted"


@pytest.mark.parametrize("consent", ["true", "false", 0, 1, [], {}])
def test_model_consent_requires_a_json_boolean(client, consent):
    response = client.post(
        "/api/investigations", json={**SUBMISSION, "consent_to_model": consent}, headers=HEADERS
    )
    assert response.status_code == 422
    assert client.get("/api/investigations", headers=HEADERS).json()["investigations"] == []


def test_model_profile_is_offline_and_does_not_expose_host_or_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("DCMA_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    monkeypatch.setenv("OPENAI_API_KEY", "never-disclose-this")
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    called = []

    def forbidden_provider():
        called.append(True)
        raise AssertionError("Metadata endpoints must not construct a model provider")

    with TestClient(
        create_app(
            projects={}, store_path=tmp_path / "jobs.sqlite3", provider_factory=forbidden_provider
        )
    ) as web:
        data = web.get("/api/projects", headers=HEADERS).json()
        assert data["model_profile"]["provider"] == "ollama"
        assert data["model_profile"]["model"] == "qwen3:8b"
        assert data["model_profile"]["configured"] is True
        assert data["model_profile"]["availability"] == "not_probed"
        assert data["model_profile"]["preflight_verified"] is False
        assert "never-disclose-this" not in str(data)
        assert "11434" not in str(data)
        assert web.get("/health").json()["read_only"] is True
        assert web.get("/api/health", headers=HEADERS).json()["status"] == "ok"
    assert called == []


@pytest.mark.parametrize(
    "host",
    [
        "http://example.com:11434",
        "http://user:secret@localhost:11434",
        "http://127.0.0.1:11434/api",
        "http://[bad",
        "http://localhost:invalid",
    ],
)
def test_invalid_ollama_configuration_never_blocks_rules(client, monkeypatch, host):
    monkeypatch.setenv("OLLAMA_HOST", host)
    profile = client.get("/api/projects", headers=HEADERS).json()["model_profile"]
    assert profile["configured"] is False
    assert "secret" not in str(profile)
    assert (
        client.post(
            "/api/investigations",
            json={**SUBMISSION, "strategy": "workflow", "consent_to_model": True},
            headers=HEADERS,
        ).status_code
        == 422
    )
    assert client.post("/api/investigations", json=SUBMISSION, headers=HEADERS).status_code == 202


def test_unavailable_metadata_is_reported_and_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    project = Project.benchmark("mrr001")
    project.manifest_path = tmp_path / "private-missing-manifest.json"
    with TestClient(
        create_app(projects={"mrr001": project}, store_path=tmp_path / "jobs.sqlite3")
    ) as web:
        response = web.get("/api/projects", headers=HEADERS)
        assert response.status_code == 200
        assert response.json()["projects"][0]["metadata_status"] == "unavailable"
        assert "private-missing-manifest" not in response.text
        columns = web.get(
            "/api/projects/mrr001/columns?schema=main&table=subscription_periods", headers=HEADERS
        )
        assert columns.status_code == 422
        assert "private-missing-manifest" not in columns.text
        assert web.post("/api/investigations", json=SUBMISSION, headers=HEADERS).status_code == 422
        assert web.get("/api/investigations", headers=HEADERS).json()["investigations"] == []


def test_rules_never_construct_a_model_provider(tmp_path, monkeypatch):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)

    def forbidden_provider():
        raise AssertionError("Rules must not use a model")

    with TestClient(
        create_app(
            projects={"mrr001": Project.benchmark("mrr001")},
            store_path=tmp_path / "jobs.sqlite3",
            provider_factory=forbidden_provider,
        )
    ) as web:
        job_id = web.post("/api/investigations", json=SUBMISSION, headers=HEADERS).json()["id"]
        for _ in range(100):
            job = web.get("/api/investigations/" + job_id, headers=HEADERS).json()
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.02)
        assert job["status"] == "completed"
        assert job["result"]["metrics"]["input_tokens"] == 0


def test_browser_cannot_supply_model_configuration_or_paths(client):
    for extra in (
        {"connection_string": "duckdb:///tmp/untrusted"},
        {"ollama_host": "http://example.com"},
        {"model": "other-model"},
        {"project_root": "/tmp"},
        {"allow_lossless_integer_widening": False},
        {"compatibility_policy": "force-compatible"},
    ):
        assert (
            client.post(
                "/api/investigations", json={**SUBMISSION, **extra}, headers=HEADERS
            ).status_code
            == 422
        )


def test_security_headers_on_rejections_and_non_json_post(client):
    response = client.get("/api/projects")
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert client.post("/api/investigations", content="{}", headers=HEADERS).status_code == 415
    assert (
        client.get("/api/projects", headers={**HEADERS, "Sec-Fetch-Site": "cross-site"}).status_code
        == 403
    )


def test_unknown_source_column_rejected_before_creating_job(client):
    request = {**SUBMISSION["request"], "column": "not_a_column"}
    response = client.post(
        "/api/investigations", json={**SUBMISSION, "request": request}, headers=HEADERS
    )
    assert response.status_code == 422
    assert client.get("/api/investigations", headers=HEADERS).json()["investigations"] == []


def _await_job(web, job_id):
    for _ in range(100):
        job = web.get("/api/investigations/" + job_id, headers=HEADERS).json()
        if job["status"] not in {"queued", "running"}:
            return job
        time.sleep(0.02)
    raise AssertionError("Offline job did not finish")


def test_consented_workflow_with_scripted_provider_and_validated_review(tmp_path, monkeypatch):
    from dcma.agent import Decision, DraftFinding
    from dcma.contracts import ChangeRequest
    from dcma.investigation import Investigation
    from dcma.workspace import Workspace

    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.setenv("DCMA_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    project = Project.benchmark("mrr001")
    expected = Investigation(
        Workspace(project), ChangeRequest.model_validate(SUBMISSION["request"])
    ).baseline()

    class ScriptedProvider:
        input_tokens = output_tokens = usage_unavailable_calls = 0
        metadata: ClassVar[dict] = {
            "provider": "scripted_offline",
            "model": "no-inference",
            "usage_complete": True,
        }

        def decide(self, messages, **kwargs):
            self.input_tokens += 10
            self.output_tokens += 5
            return Decision(
                action="finish",
                model_name=None,
                conclusion="Scoped migration risk assessment.",
                findings=[
                    DraftFinding(
                        model=f.model,
                        classification=f.classification,
                        reason=f.reason,
                        evidence_ids=[f"{f.model}:L{f.evidence[0].start_line}"],
                    )
                    for f in expected.findings
                ],
            )

    with TestClient(
        create_app(
            projects={"mrr001": project},
            store_path=tmp_path / "jobs.sqlite3",
            provider_factory=ScriptedProvider,
        )
    ) as web:
        response = web.post(
            "/api/investigations",
            json={**SUBMISSION, "strategy": "workflow", "consent_to_model": True},
            headers=HEADERS,
        )
        assert response.status_code == 202
        job = _await_job(web, response.json()["id"])
        assert job["status"] == "completed", job
        assert job["result"]["review"]["classification_counts"] == {
            "confirmed_breaking": 2,
            "potentially_breaking": 0,
            "compatible": 1,
            "unknown": 0,
        }
        assert job["result"]["metrics"]["input_tokens"] == 10
        assert job["result"]["metrics"]["provider_metadata"]["provider"] == "scripted_offline"


def test_failed_model_request_preserves_known_usage_without_secrets(tmp_path, monkeypatch):
    from dcma.agent import ProviderError

    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.setenv("DCMA_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")

    class FailedProvider:
        input_tokens = output_tokens = usage_unavailable_calls = 0
        metadata: ClassVar[dict] = {"provider": "scripted_offline", "model": "no-inference"}

        def decide(self, messages, **kwargs):
            self.input_tokens = 123
            self.output_tokens = 4
            self.usage_unavailable_calls = 1
            raise ProviderError(
                "REQUEST_FAILED", "Never disclose a provider error containing secret-local-path"
            )

    with TestClient(
        create_app(
            projects={"mrr001": Project.benchmark("mrr001")},
            store_path=tmp_path / "jobs.sqlite3",
            provider_factory=FailedProvider,
        )
    ) as web:
        response = web.post(
            "/api/investigations",
            json={**SUBMISSION, "strategy": "workflow", "consent_to_model": True},
            headers=HEADERS,
        )
        job = _await_job(web, response.json()["id"])
        assert job["status"] == "failed"
        assert "secret-local-path" not in str(job)
        assert "assessment" not in job["result"]
        assert job["result"]["metrics"]["input_tokens"] == 123
        assert job["result"]["metrics"]["output_tokens"] == 4
        assert job["result"]["metrics"]["usage_unavailable_calls"] == 1
        assert job["result"]["metrics"]["usage_complete"] is False
        assert job["result"]["metrics"]["failure_code"] == "REQUEST_FAILED"


def test_migration_web_assets_have_matching_ids_and_safe_rendering():
    class IDs(HTMLParser):
        def __init__(self):
            super().__init__()
            self.values = []

        def handle_starttag(self, tag, attrs):
            self.values.extend(value for key, value in attrs if key == "id")

    assets = Path(__file__).resolve().parents[1] / "src/dcma/web"
    parser = IDs()
    parser.feed((assets / "index.html").read_text())
    assert len(parser.values) == len(set(parser.values))
    script = (assets / "app.js").read_text()
    referenced = set(re.findall(r'\$\("([a-z-]+)"\)', script))
    assert referenced <= set(parser.values)
    assert "classification_counts" in script
    assert "schemaVerification" in script
    assert "valueVerification" in script
    assert "build_failed" in script
    assert "output_changes" in script
    assert "before" in script and "after" in script
    assert "innerHTML" not in script
    assert "localStorage" not in script
    assert "sessionStorage" not in script
    assert "textContent" in script


@pytest.mark.parametrize("allow_widening", [True, False])
def test_registered_compatibility_policy_is_visible_and_saved_per_run(
    tmp_path, monkeypatch, allow_widening
):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    project = Project.benchmark("mrr001")
    project.allow_lossless_integer_widening = allow_widening
    with TestClient(
        create_app(projects={"mrr001": project}, store_path=tmp_path / "jobs.sqlite3")
    ) as web:
        data = web.get("/api/projects", headers=HEADERS).json()
        policy = data["projects"][0]["compatibility_policy"]
        assert policy["allow_lossless_integer_widening"] is allow_widening
        assert policy["name"] == (
            "verified_lossless_current_integer_widening"
            if allow_widening
            else "strict_output_contract"
        )
        assert policy["scope"] == "registered_current_snapshot"
        response = web.post("/api/investigations", json=SUBMISSION, headers=HEADERS)
        assert response.status_code == 202
        job = _await_job(web, response.json()["id"])
        assert job["status"] == "completed", job
        assert job["result"]["compatibility_policy"] == policy
        assert job["result"]["metrics"]["input_tokens"] == 0


def test_compatibility_policy_remains_visible_with_unavailable_metadata(tmp_path, monkeypatch):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    project = Project.benchmark("mrr001")
    project.allow_lossless_integer_widening = False
    project.manifest_path = tmp_path / "missing-private-manifest.json"
    with TestClient(
        create_app(projects={"mrr001": project}, store_path=tmp_path / "jobs.sqlite3")
    ) as web:
        response = web.get("/api/projects", headers=HEADERS)
        project_data = response.json()["projects"][0]
        assert project_data["metadata_status"] == "unavailable"
        assert project_data["compatibility_policy"]["allow_lossless_integer_widening"] is False
        assert "missing-private-manifest" not in response.text


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node is unavailable for isolated UI unit test"
)
def test_current_value_ui_facts_are_scoped_and_rendered_as_text():
    assets = Path(__file__).resolve().parents[1] / "src/dcma/web"
    script = r"""
const fs = require('node:fs'), vm = require('node:vm');
class Element {
  constructor(tag='div') { this.tagName=tag; this.children=[]; this.dataset={}; this.listeners={}; this.value=''; this.firstChild={textContent:''}; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children=nodes; }
  addEventListener(name, listener) { this.listeners[name]=listener; }
  get options() { return this.children; }
  get selectedOptions() { return []; }
}
const html=fs.readFileSync('index.html','utf8');
const nodes=new Map([...html.matchAll(/<([a-z]+)[^>]*id="([a-z-]+)"/g)].map(match=>[match[2],new Element(match[1])]));
const sandbox={document:{getElementById:id=>nodes.get(id),createElement:tag=>new Element(tag)},console};
vm.createContext(sandbox);
const source=fs.readFileSync('app.js','utf8').replace(/\nconnect\(\)\.catch\(showError\);\s*$/,'');
vm.runInContext(source+'\nglobalThis.probe=valueVerification; globalThis.setProject=(project)=>{projects=[project]; $("project").value=project.id; return updateSources();};',sandbox);
const text=node=>[node.textContent||'',...node.children.map(text)].join('\n');
const tags=node=>[node.tagName,...node.children.flatMap(tags)];
const danger='<img src=x onerror=alert(1)>';
const recorded=(status,completed,difference_exists)=>({checks:{value_probe:{models:{model:{status,completed,difference_exists,reason:danger}}}}});
for(const [status,completed,difference] of [['equal',true,false],['changed',true,true],['incomplete',false,null],['unsupported',false,null],['baseline_invalid',false,null],['independent',false,null]]) {
  const result=sandbox.probe(recorded(status,completed,difference),'model');
  if(!text(result).includes(danger))throw new Error('Reason not shown as literal text');
  if(tags(result).some(tag=>['img','script'].includes(tag)))throw new Error('Evidence interpreted as HTML');
  if(!text(result).includes('Future data and fixed external type contracts remain unverified'))throw new Error('Scope warning missing');
}
for(const result of [{},recorded('equal',true,true),recorded('equal','true',false)]) {
  if(!text(sandbox.probe(result,'model')).includes('not verified'))throw new Error('Missing or inconsistent facts treated as verified');
}
if(!text(sandbox.probe({checks:{value_probe:{models:{}}}},'__proto__')).includes('not verified'))throw new Error('Inherited property treated as check facts');
sandbox.setProject({id:'registered',metadata_status:'ready',models:['model'],sources:[],compatibility_policy:{description:danger}});
if(!nodes.get('project-status').textContent.includes(danger))throw new Error('Registered policy not rendered as literal text');
if(tags(nodes.get('project-status')).some(tag=>['img','script'].includes(tag)))throw new Error('Policy interpreted as HTML');
console.log('Read-only current-value facts and historical/malformed fallbacks passed; no fetch or inference available');
"""
    result = subprocess.run(
        [shutil.which("node")],
        input=script,
        text=True,
        capture_output=True,
        cwd=assets,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "no fetch or inference available" in result.stdout


@pytest.mark.parametrize(
    ("token_setting", "evidence_setting", "expected_tokens", "expected_mode"),
    [
        (None, None, 60000, "retrieved"),
        ("128", "full", 128, "full"),
        ("1000000", "retrieved", 1000000, "retrieved"),
        ("12345", "full", 12345, "full"),
    ],
)
def test_server_token_budget_and_evidence_mode_reach_workflow(
    client, monkeypatch, token_setting, evidence_setting, expected_tokens, expected_mode
):
    from dcma import api as migration_api
    from dcma import providers

    if token_setting is not None:
        monkeypatch.setenv("DCMA_MAX_TOKENS", token_setting)
    if evidence_setting is not None:
        monkeypatch.setenv("DCMA_EVIDENCE_MODE", evidence_setting)
    sentinel = object()
    observed = []

    def offline_provider(*args, **kwargs):
        return sentinel

    def offline_workflow(investigation, strategy, provider, budget, on_event, *, evidence_mode):
        observed.append((strategy, provider, budget.max_tokens, evidence_mode))
        return {
            "assessment": investigation.baseline().model_dump(mode="json"),
            "metrics": {"strategy": strategy},
            "trace": [],
        }

    monkeypatch.setattr(providers, "create_provider", offline_provider)
    monkeypatch.setattr(migration_api, "run_agent", offline_workflow)
    profile = client.get("/api/projects", headers=HEADERS).json()["model_profile"]
    assert profile["configured"] is True
    assert profile["max_tokens"] == expected_tokens
    assert profile["staged_evidence_mode"] == expected_mode
    response = client.post(
        "/api/investigations",
        json={**SUBMISSION, "strategy": "workflow", "consent_to_model": True},
        headers=HEADERS,
    )
    assert response.status_code == 202
    job = _await_job(client, response.json()["id"])
    assert job["status"] == "completed", job
    assert observed == [("workflow", sentinel, expected_tokens, expected_mode)]
    assert job["result"]["review"]["migration_execution_authorized"] is False


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("DCMA_MAX_TOKENS", "127"),
        ("DCMA_MAX_TOKENS", "1000001"),
        ("DCMA_MAX_TOKENS", "1.5"),
        ("DCMA_MAX_TOKENS", "NaN"),
        ("DCMA_MAX_TOKENS", "true"),
        ("DCMA_MAX_TOKENS", ""),
        ("DCMA_EVIDENCE_MODE", "bm25"),
        ("DCMA_EVIDENCE_MODE", "FULL"),
        ("DCMA_EVIDENCE_MODE", "retrieved "),
        ("DCMA_EVIDENCE_MODE", ""),
    ],
)
def test_invalid_server_token_or_evidence_setting_rejects_model_run(
    client, monkeypatch, setting, value
):
    from dcma import providers

    monkeypatch.setenv(setting, value)

    def forbidden_provider(*args, **kwargs):
        raise AssertionError("Invalid settings must fail before provider construction")

    monkeypatch.setattr(providers, "create_provider", forbidden_provider)
    profile = client.get("/api/projects", headers=HEADERS).json()["model_profile"]
    assert profile["configured"] is False
    assert any(setting in error for error in profile["configuration_errors"])
    response = client.post(
        "/api/investigations",
        json={**SUBMISSION, "strategy": "workflow", "consent_to_model": True},
        headers=HEADERS,
    )
    assert response.status_code == 422
    assert client.get("/api/investigations", headers=HEADERS).json()["investigations"] == []


@pytest.mark.parametrize("value", ["bm25", "FULL", "retrieved ", ""])
def test_rules_remains_usable_with_invalid_model_evidence_mode(client, monkeypatch, value):
    from dcma import providers

    monkeypatch.setenv("DCMA_EVIDENCE_MODE", value)

    def forbidden_provider(*args, **kwargs):
        raise AssertionError("Rules must not construct any model provider")

    monkeypatch.setattr(providers, "create_provider", forbidden_provider)
    response = client.post("/api/investigations", json=SUBMISSION, headers=HEADERS)
    assert response.status_code == 202
    job = _await_job(client, response.json()["id"])
    assert job["status"] == "completed", job
    assert job["result"]["metrics"]["input_tokens"] == 0
    assert job["result"]["metrics"]["output_tokens"] == 0
    assert job["result"]["review"]["migration_execution_authorized"] is False


@pytest.mark.parametrize(
    ("has_null", "status", "verdict"),
    [
        (True, "violated", "block"),
        (False, "satisfied", "within_scope_compatible"),
        (None, "incomplete", "review_required"),
    ],
)
def test_api_keeps_source_constraint_gate_separate_from_independent_model_counts(
    tmp_path, monkeypatch, has_null, status, verdict
):
    from dcma.adapters import Database

    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    project = Project.benchmark("mrr001")
    project.model_names = ["util_months"]  # Existing model has no source dependency.
    observed = []

    def mocked_source_check(self, schema, table, column, **kwargs):
        observed.append((schema, table, column))
        return {
            "check": "not_null",
            "method": "exists_null",
            "scope": "current_source",
            "complete": has_null is not None,
            "has_null": has_null,
            "null_rows_lower_bound": int(has_null) if has_null is not None else None,
            "current_rows_satisfy_not_null": not has_null if has_null is not None else None,
            "error_code": None if has_null is not None else "QUERY_TIMEOUT",
            "warning": "Mocked adapter evidence for an API gate unit test, not a benchmark prediction.",
        }

    def forbidden_provider():
        raise AssertionError("A rules review must never construct a model")

    monkeypatch.setattr(Database, "check_not_null", mocked_source_check)
    request = {key: value for key, value in SUBMISSION["request"].items() if key != "new_name"}
    request.update(kind="nullability", nullable=False)
    with TestClient(
        create_app(
            projects={"mrr001": project},
            store_path=tmp_path / "jobs.sqlite3",
            provider_factory=forbidden_provider,
        )
    ) as web:
        response = web.post(
            "/api/investigations", json={"request": request, "strategy": "rules"}, headers=HEADERS
        )
        assert response.status_code == 202
        job = _await_job(web, response.json()["id"])
        assert job["status"] == "completed", job
        review = job["result"]["review"]
        assert review["source_constraint_status"] == status
        assert review["verdict"] == verdict
        assert review["classification_counts"] == {
            "confirmed_breaking": 0,
            "potentially_breaking": 0,
            "compatible": 1,
            "unknown": 0,
        }
        assert review["affected_models"] == []
        assert review["unresolved_models"] == []
        assert review["migration_execution_authorized"] is False
        assert job["result"]["assessment"]["findings"][0]["dependency_path"] == []
    assert observed == [("main", "subscription_periods", "customer_id")]
