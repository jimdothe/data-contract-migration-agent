"""Loopback analytics application; only explicitly registered SQLite databases are exposed."""

from __future__ import annotations

import hmac
import json
import math
import os
import re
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

from dcma.nlq.agent import Budget, run_query
from dcma.nlq.contracts import QueryRequest
from dcma.nlq.database import SQLiteDatabase
from dcma.nlq.providers import create_provider, validate_ollama_host
from dcma.store import JobStore


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request: QueryRequest
    strategy: Literal["agent", "single_pass"] = "agent"
    consent_to_model: bool = False


def _registry(config: Path | None) -> tuple[dict, dict, str | None]:
    if config is None:
        return {}, {}, None
    try:
        config = config.resolve(strict=True)
        data = json.loads(config.read_text())
        if not isinstance(data, dict) or set(data) != {"databases"}:
            raise ValueError("Invalid registry")
        registry, labels = {}, {}
        if not isinstance(data["databases"], list):
            raise TypeError("Invalid databases")
        for entry in data["databases"]:
            if not isinstance(entry, dict) or set(entry) - {"id", "path", "label"}:
                raise ValueError("Invalid database entry")
            database_id, filename = entry["id"], entry["path"]
            if not isinstance(database_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_.-]{1,128}", database_id
            ):
                raise ValueError("Invalid database identifier")
            if database_id in registry or not isinstance(filename, str):
                raise ValueError("Duplicate database identifier")
            path = Path(filename)
            path = (config.parent / path).resolve() if not path.is_absolute() else path.resolve()
            if not path.is_file():
                raise ValueError("Database missing")
            label = entry.get("label", database_id)
            if not isinstance(label, str) or len(label) > 160:
                raise ValueError("Invalid label")
            registry[database_id] = SQLiteDatabase(path)
            labels[database_id] = label
        return registry, labels, None
    except (OSError, ValueError, KeyError, TypeError):
        return (
            {},
            {},
            "Cannot load the database registry. Verify its format and local SQLite files.",
        )


def create_app(
    config: Path | None = None,
    *,
    databases=None,
    store_path: Path | None = None,
    provider_factory=None,
) -> FastAPI:
    """Create a local application without opening datasets or contacting a model provider."""
    registry, labels, setup_error = (
        _registry(config) if databases is None else (dict(databases), {}, None)
    )
    workflow_name = (os.environ.get("NLQ_WORKFLOW") or "legacy").strip().lower()
    grounding_name = (os.environ.get("NLQ_GROUNDING") or "none").strip().lower()
    workflow_error = None
    selected_runner = run_query
    if workflow_name == "verified":
        from dcma.nlq.verified import run_verified_query

        selected_runner = run_verified_query
    elif workflow_name in {"grounded", "rag"}:
        if workflow_name == "rag":
            from dcma.nlq.workflow import run_rag_query

            selected_runner = run_rag_query
        else:
            from dcma.nlq.workflow import run_grounded_query

            selected_runner = run_grounded_query
    elif workflow_name != "legacy":
        workflow_name = "invalid"
        workflow_error = "Set NLQ_WORKFLOW to legacy, grounded, rag, or verified on the server."
    verification_options = None
    verification_variables = {
        "candidate_count": "VERIFIED_CANDIDATE_COUNT",
        "context_mode": "VERIFIED_CONTEXT_MODE",
        "semantic_policy": "VERIFIED_SEMANTIC_POLICY",
        "value_probe_limit": "VERIFIED_VALUE_PROBE_LIMIT",
    }
    raw_verification = {
        key: os.environ[variable]
        for key, variable in verification_variables.items()
        if variable in os.environ
    }
    if workflow_name != "verified" and raw_verification:
        workflow_error = "Verification settings require NLQ_WORKFLOW=verified."
    if workflow_name == "verified":
        from dcma.nlq.verified import validate_verification_options

        try:
            for field in ("candidate_count", "value_probe_limit"):
                if field in raw_verification:
                    raw_verification[field] = int(raw_verification[field])
            verification_options = validate_verification_options(raw_verification)
        except (TypeError, ValueError):
            workflow_error = "Invalid verified settings: candidate count 1 or 3, context full or rag, policy audit or enforce, and value-probe limit 0..4."
    retrieval_options = None
    retrieval_variables = {
        "backend": "RAG_RETRIEVAL_BACKEND",
        "embedding_model": "RAG_EMBEDDING_MODEL",
        "top_k": "RAG_RETRIEVAL_TOP_K",
        "max_context_bytes": "RAG_RETRIEVAL_MAX_BYTES",
    }
    raw_retrieval = {
        key: os.environ[variable]
        for key, variable in retrieval_variables.items()
        if variable in os.environ
    }
    retrieval_enabled = workflow_name == "rag" or (
        workflow_name == "verified"
        and verification_options is not None
        and verification_options["context_mode"] == "rag"
    )
    if not retrieval_enabled and raw_retrieval:
        workflow_error = "Retrieval settings require NLQ_WORKFLOW=rag or verified with VERIFIED_CONTEXT_MODE=rag."
    if retrieval_enabled:
        from dcma.nlq.embeddings import validate_retrieval_options

        try:
            for field in ("top_k", "max_context_bytes"):
                if field in raw_retrieval:
                    raw_retrieval[field] = int(raw_retrieval[field])
            retrieval_options = validate_retrieval_options(raw_retrieval)
        except (TypeError, ValueError):
            workflow_error = "Invalid RAG retrieval settings; hybrid requires an installed embedding model, top-k 1..10 and byte budget 4096..60000."
    if grounding_name not in {"none", "published"}:
        grounding_name = "invalid"
        workflow_error = "Set NLQ_GROUNDING to none or published on the server."
    catalog_provenance = {}
    if grounding_name == "published":
        try:
            from dcma.nlq.grounding import PublishedCatalog

            metadata_root = os.environ.get("BIRD_METADATA_ROOT")
            if not metadata_root:
                raise ValueError("Explicit metadata root required")
            enriched = {}
            for database_id, database in registry.items():
                catalog = PublishedCatalog.from_bird(Path(metadata_root), database_id)
                catalog.verify_database(database.path)
                enriched[database_id] = SQLiteDatabase(
                    database.path,
                    timeout=database.timeout,
                    max_rows=database.max_rows,
                    max_result_bytes=database.max_result_bytes,
                    max_metadata_bytes=65_536,
                    catalog=catalog,
                )
                catalog_provenance[database_id] = catalog.provenance
            registry = enriched
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            registry, labels, catalog_provenance = {}, {}, {}
            setup_error = "Cannot load pinned metadata or verify database bytes. Set BIRD_METADATA_ROOT and register exact original BIRD database snapshots."
    store = JobStore(store_path or Path.cwd() / ".runs/nlq/jobs.sqlite3")
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bird-sql")
    slots = threading.BoundedSemaphore(4)
    token = os.environ.get("DCMA_TOKEN", "")
    custom_provider = provider_factory is not None
    provider_name = (os.environ.get("NLQ_PROVIDER") or "openai").strip().lower()
    requested_provider = provider_name
    response_mode = os.environ.get("NLQ_RESPONSE_MODE", "decision").strip().lower()
    think = False
    request_seconds = 45.0
    profile_error = None
    try:
        raw_think = os.environ.get("OLLAMA_THINK", "false").strip().lower()
        if raw_think not in {"true", "false"}:
            raise ValueError("Invalid thinking setting")
        think = raw_think == "true"
        request_seconds = float(os.environ.get("NLQ_MAX_REQUEST_SECONDS", "45"))
        if not math.isfinite(request_seconds) or not 0 < request_seconds <= 90:
            raise ValueError("Invalid request deadline")
        if response_mode not in {"decision", "sql_only"}:
            raise ValueError("Invalid response mode")
        if response_mode == "sql_only" and (
            requested_provider != "ollama" or workflow_name not in {"grounded", "rag", "verified"}
        ):
            raise ValueError("Invalid SQL-only profile")
        if think and requested_provider != "ollama":
            raise ValueError("Thinking requires the local provider")
    except (TypeError, ValueError):
        profile_error = "Invalid local profile. SQL-only requires Ollama and grounded/rag/verified; OLLAMA_THINK must be true or false; request deadline must be in (0,90] seconds."
    model_name = None
    model_error = None
    if custom_provider:
        provider_name = "custom"
    elif provider_name == "ollama":
        model_name = (os.environ.get("OLLAMA_MODEL") or "qwen3:8b").strip()
        try:
            validate_ollama_host(os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434")
        except (ValueError, TypeError):
            model_error = (
                "OLLAMA_HOST must be a loopback HTTP server URL without credentials or paths."
            )
        if not model_name:
            model_error = "Set OLLAMA_MODEL to an installed local model."
    elif provider_name == "openai":
        model_name = (os.environ.get("OPENAI_MODEL") or "").strip() or None
        if not model_name or not os.environ.get("OPENAI_API_KEY"):
            model_error = "Set OPENAI_MODEL and OPENAI_API_KEY on the server."
    else:
        provider_name = "invalid"
        model_error = "Set NLQ_PROVIDER to ollama or openai on the server."
    if workflow_error:
        model_error = workflow_error
    if profile_error:
        model_error = profile_error

    # Configuration is reported without probing a model endpoint or disclosing host/keys.
    # A configured local endpoint is not a claim that it is reachable or the model is loaded.
    model_settings = {
        "provider": provider_name,
        "model": model_name,
        "local_endpoint": provider_name == "ollama",
        "configured": model_error is None,
        "configuration_error": model_error,
        "connectivity_checked": False,
        "response_mode": response_mode if response_mode in {"decision", "sql_only"} else "invalid",
        "think": think,
        "max_request_seconds": request_seconds
        if math.isfinite(request_seconds) and 0 < request_seconds <= 90
        else None,
    }

    def make_provider():
        if provider_factory is not None:
            return provider_factory()
        if response_mode == "sql_only":
            from dcma.nlq.sql_provider import SQLOnlyOllamaProvider

            return SQLOnlyOllamaProvider(model_name, think=think)
        plan_options = (
            {"require_plan": True} if workflow_name in {"grounded", "rag", "verified"} else {}
        )
        if retrieval_enabled:
            plan_options["allow_retrieval"] = True
        return create_provider(
            provider=provider_name,
            model=model_name,
            **plan_options,
            **({"think": True} if think else {}),
        )

    @asynccontextmanager
    async def lifespan(app):
        yield
        executor.shutdown(wait=True, cancel_futures=False)

    app = FastAPI(
        title="BIRD SQL Agent", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
    )

    @app.middleware("http")
    async def security(request: Request, call_next):
        response = None
        if request.url.path.startswith("/api/"):
            if request.headers.get("x-dcma-client") != "1":
                response = JSONResponse({"detail": "Missing local-client header"}, status_code=403)
            origin = request.headers.get("origin")
            parsed_origin = urlparse(origin) if origin else None
            if parsed_origin and (
                parsed_origin.scheme not in ("http", "https")
                or parsed_origin.netloc != request.headers.get("host")
            ):
                response = JSONResponse(
                    {"detail": "Cross-origin requests are disabled"}, status_code=403
                )
            if token and not hmac.compare_digest(
                request.headers.get("authorization", ""), "Bearer " + token
            ):
                response = JSONResponse({"detail": "Authentication required"}, status_code=401)
            if response is None and request.method == "POST":
                chunks, size = [], 0
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > 65536:
                        response = JSONResponse(
                            {"detail": "Request exceeds 64 KiB"}, status_code=413
                        )
                        break
                    chunks.append(chunk)
                if response is None:
                    request._body = b"".join(chunks)
        response = response if response is not None else await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        return response

    @app.get("/health")
    def health():
        return {"status": "ok", "application": "bird-sql-agent"}

    @app.get("/api/health")
    def api_health():
        return health()

    @app.get("/api/databases")
    def database_list():
        return {
            "databases": [
                {"id": name, "label": labels.get(name, name), "engine": "sqlite"}
                for name in registry
            ],
            "llm_configured": model_settings["configured"],
            "model_settings": model_settings,
            "setup_error": setup_error,
            "catalog_provenance": catalog_provenance,
            "workflow": workflow_name,
            "grounding": grounding_name,
            "verification_settings": verification_options or {},
            "retrieval_settings": {
                key: value
                for key, value in (retrieval_options or {}).items()
                if key != "ollama_host"
            },
        }

    @app.get("/api/databases/{database_id}/schema")
    def schema(database_id: str):
        if database_id not in registry:
            raise HTTPException(404, "Database not registered")
        try:
            database = registry[database_id]
            tables = database.list_tables()
            tables = tables["tables"] if isinstance(tables, dict) else tables
            names = [table["name"] if isinstance(table, dict) else table for table in tables]
            descriptions = []
            for name in names:
                description = database.describe_table(name)
                descriptions.append({"name": name, **description})
            return {"database_id": database_id, "tables": descriptions}
        except Exception:  # noqa: BLE001 -- connection paths/errors must not cross HTTP boundary
            raise HTTPException(
                422, "Cannot inspect this database. Verify the registered SQLite file."
            ) from None

    def perform(job_id: str, submission: Submission):
        try:
            store.update(job_id, "running")
            result = selected_runner(
                registry[submission.request.database_id],
                submission.request,
                strategy=submission.strategy,
                provider=make_provider(),
                **(
                    {"budget": Budget(max_request_seconds=request_seconds)}
                    if workflow_name == "verified"
                    or "NLQ_MAX_REQUEST_SECONDS" in os.environ
                    or response_mode == "sql_only"
                    else {}
                ),
                on_event=lambda event: store.event(job_id, event),
                **({"retrieval_options": retrieval_options} if retrieval_enabled else {}),
                **(
                    {"verification_options": verification_options}
                    if workflow_name == "verified"
                    else {}
                ),
            )
            if isinstance(result.get("metrics"), dict):
                result["metrics"]["execution_profile"] = {
                    "response_mode": response_mode,
                    "think": think,
                    "max_request_seconds": request_seconds,
                }
            status = "failed" if result.get("status") == "failed" else "completed"
            if workflow_name == "verified" and result.get("status") == "abstained":
                status = "abstained"
            store.update(job_id, status, result=result)
        except Exception:  # noqa: BLE001 -- provider errors may contain credentials and request data
            store.update(
                job_id,
                "failed",
                error="Query run did not complete. Check model configuration, database availability, and budgets.",
            )
        finally:
            slots.release()

    @app.post("/api/queries", status_code=202)
    def submit(submission: Submission):
        if submission.request.database_id not in registry:
            raise HTTPException(404, "Database not registered")
        if not submission.consent_to_model:
            raise HTTPException(
                422,
                "Explicit consent is required before sending questions, schema/catalog metadata, evidence, and selected row values to the model provider",
            )
        if not model_settings["configured"]:
            raise HTTPException(422, model_error)
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Query queue is full; retry later")
        job_id = str(uuid.uuid4())
        try:
            store.create(job_id, submission.model_dump())
            executor.submit(perform, job_id, submission)
        except Exception:  # noqa: BLE001 -- queue/storage failures must not disclose local paths
            slots.release()
            raise HTTPException(503, "Cannot queue the query. Retry later.") from None
        return {"id": job_id, "status": "queued"}

    @app.get("/api/queries/{job_id}")
    def result(job_id: str):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "Query not found")
        return job

    @app.get("/api/history")
    def history():
        return {"queries": store.recent()}

    static = Path(__file__).parent / "web"
    app.mount("/assets", StaticFiles(directory=static), name="assets")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app
