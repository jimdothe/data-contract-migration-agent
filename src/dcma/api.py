"""Local-only application API with registered connections and bounded work queue."""

from __future__ import annotations

import hmac
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from dcma.agent import Budget, run_agent
from dcma.contracts import Assessment, ChangeRequest
from dcma.investigation import Investigation
from dcma.review import build_review
from dcma.store import JobStore
from dcma.workspace import ROOT, Workspace, load_projects


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    request: ChangeRequest
    strategy: Literal["rules", "react", "workflow"] = "rules"
    consent_to_model: bool = False


def _compatibility_policy(project) -> dict:
    """Describe registered policy, not whether any proposed change passed its checks."""
    allow_widening = getattr(project, "allow_lossless_integer_widening", True) is True
    return {
        "allow_lossless_integer_widening": allow_widening,
        "name": "verified_lossless_current_integer_widening"
        if allow_widening
        else "strict_output_contract",
        "scope": "registered_current_snapshot",
        "description": (
            "Lossless signed integer widening may be compatible only after completed output-schema and current-value checks; future data and fixed external type contracts remain unverified."
            if allow_widening
            else "Strict output-contract review: integer widening is not accepted merely because current values remain equal."
        ),
    }


def _model_configuration() -> dict:
    """Return a public local profile without probing or loading a model."""
    provider = os.environ.get("DCMA_PROVIDER", "ollama")
    model = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
    errors = []
    try:
        host = urlparse(os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
        host_valid = (
            host.scheme == "http"
            and host.hostname in {"127.0.0.1", "localhost", "::1"}
            and not host.username
            and not host.password
            and host.path in {"", "/"}
            and not host.query
            and not host.fragment
            and (host.port is None or 1 <= host.port <= 65535)
        )
    except ValueError:
        host_valid = False
    if provider != "ollama":
        errors.append("The web application permits only local Ollama.")
    if not host_valid:
        errors.append("OLLAMA_HOST must be a loopback HTTP URL without credentials or paths.")
    if not model or len(model) > 160 or any(c.isspace() for c in model):
        errors.append("Configure a nonempty local OLLAMA_MODEL identifier.")
    values = {}
    for key, default, minimum, maximum in (
        ("DCMA_OLLAMA_NUM_CTX", 16384, 1024, 131072),
        ("DCMA_MAX_REQUEST_SECONDS", 90, 1, 600),
        ("DCMA_MAX_SECONDS", 180, 1, 1800),
        ("DCMA_MAX_OUTPUT_TOKENS", 2400, 64, 16384),
        ("DCMA_MAX_TOKENS", 60000, 128, 1000000),
    ):
        try:
            value = int(os.environ.get(key, str(default)))
            if not minimum <= value <= maximum:
                raise ValueError
            values[key] = value
        except ValueError:
            values[key] = default
            errors.append(f"{key} must be an integer from {minimum} to {maximum}.")
    thinking = os.environ.get("DCMA_THINK", "false").lower()
    if thinking not in {"true", "false"}:
        errors.append("DCMA_THINK must be true or false.")
    evidence_mode = os.environ.get("DCMA_EVIDENCE_MODE", "retrieved")
    if evidence_mode not in {"retrieved", "full"}:
        errors.append("DCMA_EVIDENCE_MODE must be retrieved or full.")
    return {
        "provider": "ollama" if provider == "ollama" else "unsupported",
        "model": model if len(model) <= 160 else "invalid",
        "local_only": True,
        "configured": not errors,
        "availability": "not_probed",
        "preflight_verified": False,
        "num_ctx": values["DCMA_OLLAMA_NUM_CTX"],
        "think": thinking == "true",
        "max_request_seconds": values["DCMA_MAX_REQUEST_SECONDS"],
        "max_seconds": values["DCMA_MAX_SECONDS"],
        "max_output_tokens": values["DCMA_MAX_OUTPUT_TOKENS"],
        "max_tokens": values["DCMA_MAX_TOKENS"],
        "max_turns": 20,
        "max_tool_calls": 32,
        "staged_evidence_mode": evidence_mode,
        "configuration_errors": errors,
    }


def create_app(
    config: Path | None = None,
    *,
    projects=None,
    store_path: Path | None = None,
    provider_factory=None,
) -> FastAPI:
    registry = projects if projects is not None else load_projects(config)
    store = JobStore(store_path or ROOT / ".runs/application/jobs.sqlite3")
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dcma")
    slots = threading.BoundedSemaphore(4)
    token = os.environ.get("DCMA_TOKEN", "")

    @asynccontextmanager
    async def lifespan(app):
        yield
        executor.shutdown(wait=True, cancel_futures=False)

    app = FastAPI(
        title="Data Contract Migration Agent",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
    )

    def secure(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        return response

    @app.middleware("http")
    async def security(request: Request, call_next):
        def reject(detail: str, status_code: int):
            return secure(JSONResponse({"detail": detail}, status_code=status_code))

        if request.url.path.startswith("/api/"):
            if request.headers.get("x-dcma-client") != "1":
                return reject("Missing local-client header", 403)
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return reject("Cross-origin requests are disabled", 403)
            if request.headers.get("sec-fetch-site") == "cross-site":
                return reject("Cross-site requests are disabled", 403)
            supplied = request.headers.get("authorization", "")
            if token and not hmac.compare_digest(supplied, "Bearer " + token):
                return reject("Authentication required", 401)
            if request.method == "POST":
                if request.headers.get("content-type", "").split(";", 1)[0] != "application/json":
                    return reject("Use application/json", 415)
                chunks, size = [], 0
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > 65536:
                        return reject("Request exceeds 64 KiB", 413)
                    chunks.append(chunk)
                request._body = b"".join(chunks)
        return secure(await call_next(request))

    @app.get("/health")
    def health():
        return {"status": "ok", "application": "data_contract_migration_agent", "read_only": True}

    @app.get("/api/health")
    def api_health():
        return health()

    @app.get("/api/projects")
    def project_list():
        result = []
        for name, project in registry.items():
            try:
                workspace = Workspace(project)
                sources = [
                    {"schema": node["schema"], "table": node.get("identifier", node["name"])}
                    for node in workspace.sources.values()
                ]
                result.append(
                    {
                        "id": name,
                        "engine": project.database.kind,
                        "models": list(workspace.models),
                        "sources": sources,
                        "metadata_status": "ready",
                        "manifest_sha256": workspace.manifest_hash,
                        "database_fingerprint": workspace.database_hash,
                        "compatibility_policy": _compatibility_policy(project),
                    }
                )
            except Exception:  # noqa: BLE001 -- conceal server paths and connection details
                result.append(
                    {
                        "id": name,
                        "engine": project.database.kind,
                        "models": [],
                        "sources": [],
                        "metadata_status": "unavailable",
                        "metadata_message": "Refresh compiled dbt artifacts and verify the registered database.",
                        "compatibility_policy": _compatibility_policy(project),
                    }
                )
        profile = _model_configuration()
        return {
            "projects": result,
            "llm_configured": profile["configured"],
            "model_profile": profile,
            "scope": "Registered dbt models only; no external consumer coverage or migration execution.",
        }

    @app.get("/api/projects/{project_id}/columns")
    def columns(project_id: str, schema: str, table: str):
        if project_id not in registry:
            raise HTTPException(404, "Project not registered")
        try:
            workspace = Workspace(registry[project_id])
            if not any(
                node["schema"] == schema and node.get("identifier", node["name"]) == table
                for node in workspace.sources.values()
            ):
                raise HTTPException(404, "Source is not registered in dbt")
            return {"columns": registry[project_id].database.columns(schema, table)}
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 -- HTTP boundary must not disclose connection errors
            raise HTTPException(
                422, "Cannot inspect source; verify connection and dbt artifacts"
            ) from None

    def perform(job_id: str, submission: Submission, profile: dict):
        try:
            store.update(job_id, "running")
            workspace = Workspace(registry[submission.request.project_id])
            investigation = Investigation(workspace, submission.request)
            provider = None
            if submission.strategy != "rules":
                if provider_factory:
                    provider = provider_factory()
                else:
                    from dcma.providers import create_provider

                    provider = create_provider(
                        "ollama",
                        profile["model"],
                        ollama_host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
                        num_ctx=profile["num_ctx"],
                        think=profile["think"],
                    )
            result = run_agent(
                investigation,
                submission.strategy,
                provider,
                Budget(
                    max_turns=20,
                    max_seconds=profile["max_seconds"],
                    max_output_tokens=profile["max_output_tokens"],
                    max_request_seconds=profile["max_request_seconds"],
                    max_tokens=profile["max_tokens"],
                ),
                lambda event: store.event(job_id, event),
                evidence_mode=profile["staged_evidence_mode"]
                if submission.strategy != "rules"
                else "retrieved",
            )
            assessment = Assessment.model_validate(result["assessment"])
            investigation.validate_assessment(assessment)
            result["assessment"] = assessment.model_dump(mode="json")
            result["review"] = build_review(
                assessment, source_check=investigation.verification_checks()["not_null_check"]
            ).model_dump(mode="json")
            result["compatibility_policy"] = _compatibility_policy(workspace.project)
            store.update(job_id, "completed", result=result)
        except Exception as exc:  # noqa: BLE001 -- record job failure without exposing secrets
            failure = None
            if hasattr(exc, "metrics"):
                failure = {"metrics": exc.metrics, "trace": getattr(exc, "trace", [])}
            store.update(
                job_id,
                "failed",
                result=failure,
                error=f"{type(exc).__name__}: investigation did not complete. Verify configuration, metadata, and budgets.",
            )
        finally:
            slots.release()

    @app.post("/api/investigations", status_code=202)
    def submit(submission: Submission):
        if submission.request.project_id not in registry:
            raise HTTPException(404, "Project not registered")
        profile = _model_configuration()
        if submission.strategy != "rules":
            if not submission.consent_to_model:
                raise HTTPException(
                    422,
                    "Explicit consent is required before sharing SQL and metadata with the local model",
                )
            if not profile["configured"]:
                raise HTTPException(
                    422, "Invalid local model configuration; inspect the server profile"
                )
        try:
            workspace = Workspace(registry[submission.request.project_id])
            workspace.validate_source(submission.request)
        except Exception:  # noqa: BLE001 -- conceal server paths and connection details
            raise HTTPException(
                422,
                "Source metadata is unavailable or inconsistent; refresh dbt artifacts and verify the proposed source column",
            ) from None
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Investigation queue is full; retry later")
        job_id = str(uuid.uuid4())
        try:
            store.create(job_id, submission.model_dump())
            executor.submit(perform, job_id, submission, profile)
        except Exception:
            slots.release()
            raise
        return {"id": job_id, "status": "queued"}

    @app.get("/api/investigations")
    def history():
        return {"investigations": store.recent()}

    @app.get("/api/investigations/{job_id}")
    def result(job_id: str):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "Investigation not found")
        return job

    static = Path(__file__).parent / "web"
    app.mount("/assets", StaticFiles(directory=static), name="assets")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app
