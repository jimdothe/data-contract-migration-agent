"""Opt-in requirement checks and bounded candidate selection, never an answer oracle.

All candidates share one question budget. Only the evaluator may inspect labels;
this module receives the public request, inspected schema and bounded SQL tools.
Complete preview agreement follows explicit contradictions, never certifies semantics.
Advisory counts are not calibrated risk scores and do not rank candidates.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import replace

from dcma.nlq.agent import Budget, OpenAIProvider
from dcma.nlq.contracts import QueryRequest, QueryResult
from dcma.nlq.workflow import _run_context_query

DEFAULTS = {
    "candidate_count": 1,
    "context_mode": "full",
    "semantic_policy": "enforce",
    "value_probe_limit": 2,
}

APPROACHES = (
    (
        "Translate the supplied requirements directly. Check the requested output, cohort, "
        "denominator, ties, NULL policy, units, and observed categorical literals."
    ),
    (
        "Build a structurally independent candidate. Where appropriate use CTEs to separate "
        "the entity cohort, per-entity aggregates, and final calculation. Do not invent examples "
        "or alter the requested meaning. Return only the normal public plan and action."
    ),
    (
        "Build an alternative relational formulation where useful, considering EXISTS or "
        "conditional aggregation rather than duplicate-expanding joins. Independently check "
        "quantifiers, denominator populations and maximum/minimum ties. Do not force an "
        "unnecessary rewrite or change the requested outputs."
    ),
)


def validate_verification_options(options: dict | None = None) -> dict:
    if options is not None and not isinstance(options, dict):
        raise TypeError("Verification settings must be an object")
    if set(options or {}) - set(DEFAULTS):
        raise ValueError("Unknown verification setting")
    result = {**DEFAULTS, **(options or {})}
    if type(result["candidate_count"]) is not int or result["candidate_count"] not in {1, 3}:
        raise ValueError("candidate_count must be 1 or 3")
    if result["context_mode"] not in {"full", "rag"}:
        raise ValueError("context_mode must be full or rag")
    if result["semantic_policy"] not in {"audit", "enforce"}:
        raise ValueError("semantic_policy must be audit or enforce")
    if type(result["value_probe_limit"]) is not int or not 0 <= result["value_probe_limit"] <= 4:
        raise ValueError("value_probe_limit must be an integer in [0,4]")
    return result


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _query_identity(sql: str | None) -> str | None:
    if not sql:
        return None
    try:
        import sqlglot

        normalized = sqlglot.parse_one(sql, read="sqlite").sql(dialect="sqlite", normalize=True)
    except Exception:  # noqa: BLE001 -- never make parsing a new execution capability
        normalized = sql.strip()
    return hashlib.sha256(normalized.encode()).hexdigest()


def _result_identity(execution: dict | None) -> str | None:
    if not execution or execution.get("truncated") is not False or execution.get("error"):
        return None
    rows, columns = execution.get("rows"), execution.get("columns")
    if not isinstance(rows, list) or not isinstance(columns, list):
        return None
    # Preserve duplicates and column order; ignore row order and alias spellings.
    return hashlib.sha256(
        _json([len(columns), sorted(_json(row) for row in rows)]).encode()
    ).hexdigest()


def run_verified_query(
    database,
    request,
    strategy="agent",
    provider=None,
    budget=None,
    on_event=None,
    *,
    verification_options=None,
    retrieval_options=None,
) -> dict:
    """Return checked/executed SQL or explicit failure/abstention, not certified truth.

    Enforce rejects explicit contradictions and unknown analysis. Advisory checks
    remain visible. Missing literal matches are advisory: absence alone does not
    prove a predicate wrong. Differently cased stored values are advisory because
    column-level collations are not independently established by the lookup.
    """
    from dcma.nlq.embeddings import validate_retrieval_options
    from dcma.nlq.semantics import check_semantics

    options = validate_verification_options(verification_options)
    if strategy not in {"agent", "single_pass"}:
        raise ValueError("Unknown query strategy")
    if options["context_mode"] != "rag" and retrieval_options is not None:
        raise ValueError("Retrieval settings require verified context_mode=rag")
    retrieval = (
        validate_retrieval_options(retrieval_options) if options["context_mode"] == "rag" else None
    )
    request = QueryRequest.model_validate(request)
    budget = budget or Budget()
    provider = provider or OpenAIProvider(max_output_tokens=budget.max_output_tokens)
    started = time.monotonic()
    traces, candidates, probe_cache, value_probes = [], [], {}, []
    listener_errors = 0
    initial_input = getattr(provider, "input_tokens", 0)
    initial_output = getattr(provider, "output_tokens", 0)
    initial_unknown = getattr(provider, "usage_unavailable_calls", 0)
    used = Counter()

    def emit(event):
        nonlocal listener_errors
        recorded = {
            **event,
            "sequence": len(traces),
            "seconds": round(time.monotonic() - started, 3),
        }
        traces.append(recorded)
        if on_event:
            try:
                on_event(dict(recorded))
            except Exception:  # noqa: BLE001 -- listeners cannot influence outcomes
                listener_errors += 1

    def reviewer(decision, schemas, tool):
        review = check_semantics(request, decision.sql, schemas, decision.plan)
        issues = list(review.get("issues", []))
        feedback = []
        for probe in review.get("literal_probes", [])[:4]:
            key = _json([probe["table"], probe["column"], probe["value"]])
            if key not in probe_cache:
                if len(probe_cache) >= options["value_probe_limit"]:
                    continue
                observed = tool(
                    "lookup_values",
                    fresh=True,
                    table=probe["table"],
                    column=probe["column"],
                    value=probe["value"],
                    limit=5,
                )
                probe_cache[key] = observed
                value_probes.append(
                    {
                        "table": probe["table"],
                        "column": probe["column"],
                        "match_mode": observed.get("match_mode"),
                        "matches": len(observed.get("values", [])),
                        "truncated": observed.get("truncated", False),
                        "error_code": observed.get("error_code"),
                    }
                )
            observed = probe_cache[key]
            values = observed.get("values", [])
            code = None
            severity = "needs_review"
            if observed.get("error"):
                code, message = "VALUE_PROBE_UNAVAILABLE", "A literal grounding check failed."
            elif not values:
                code = "LITERAL_NOT_OBSERVED"
                message = "No matching stored value was observed; this does not prove the predicate wrong."
            elif observed.get("match_mode") == "casefold" and probe["value"] not in values:
                code = "LITERAL_CASE_MISMATCH"
                # NOCASE/custom collations may intentionally accept case differences.
                # Report an advisory unless the analyzer independently proves the semantics.
                message = "The lookup found a differently cased original value. Check the comparison collation and use the intended stored spelling."
            if code:
                issues.append(
                    {
                        "code": code,
                        "severity": severity,
                        "message": message,
                        "evidence": probe.get("evidence", []),
                        "sql_evidence": probe.get("sql_evidence", []),
                    }
                )
                feedback.append({"probe": probe, "untrusted_observation": observed})
        blocking = review.get("status") == "unknown" or any(
            issue.get("severity") == "contradiction" for issue in issues
        )
        # lookup_values uses binary matching before a casefold fallback; it cannot
        # establish an implicit NOCASE/custom column collation. Do not turn this
        # advisory into a false semantic rejection.
        accepted = options["semantic_policy"] == "audit" or not blocking
        return {
            **review,
            "issues": issues,
            "review_required": review.get("review_required", False) or bool(issues),
            "accepted": accepted,
            "policy": options["semantic_policy"],
            "grounding_feedback": feedback,
            "semantic_correctness_verified": False,
        }

    fatal = None
    embedding_identity = None
    requested_count = options["candidate_count"]
    emit({"kind": "started", "workflow": "verified", "strategy": strategy})
    for index in range(requested_count):
        slots = requested_count - index
        remaining_seconds = budget.max_seconds - (time.monotonic() - started)
        remaining_tokens = budget.max_tokens - used["total_inference_tokens"]
        remaining_tools = budget.max_tool_calls - used["tool_calls"]
        remaining_turns = budget.max_turns - used["turns"]
        if min(remaining_seconds, remaining_tokens, remaining_tools, remaining_turns) <= 0:
            break
        child_budget = replace(
            budget,
            max_seconds=remaining_seconds / slots,
            max_request_seconds=min(budget.max_request_seconds, remaining_seconds / slots),
            max_tokens=max(1, remaining_tokens // slots),
            max_tool_calls=max(1, remaining_tools // slots),
            max_turns=max(1, remaining_turns // slots),
            max_repairs=max(0, budget.max_repairs - used["repairs"]),
        )
        emit({"kind": "candidate_started", "candidate_id": index, "approach": index})

        def candidate_event(event, candidate_id=index):
            emit({**event, "candidate_id": candidate_id})

        child = _run_context_query(
            database,
            request,
            strategy,
            provider,
            child_budget,
            candidate_event,
            _retrieval_options=retrieval,
            _candidate_reviewer=reviewer,
            _generation_hint=APPROACHES[index],
        )
        metrics = child["metrics"]
        for name in (
            "turns",
            "tool_calls",
            "tool_errors",
            "repairs",
            "embedding_input_tokens",
            "embedding_calls",
            "embedding_usage_unavailable_calls",
            "usage_unavailable_calls",
        ):
            used[name] += metrics.get(name, 0)
        used["total_inference_tokens"] += (
            metrics.get("input_tokens", 0)
            + metrics.get("output_tokens", 0)
            + metrics.get("embedding_input_tokens", 0)
        )
        review = metrics.get("semantic_review") or {}
        identity = _query_identity(child.get("sql"))
        child_eligible = child["status"] == "completed" and review.get("accepted") is True
        duplicate = next(
            (
                c["id"]
                for c in candidates
                if identity and c["eligible"] and c["sql_identity"] == identity
            ),
            None,
        )
        embedding_metadata = (metrics.get("retrieval") or {}).get("embedding_metadata", {})
        candidates.append(
            {
                "id": index,
                "status": child["status"],
                "sql": child.get("sql"),
                "sql_identity": identity,
                "duplicate_of": duplicate,
                "issues": review.get("issues", []),
                "checks": review.get("checks", []),
                "check_status": review.get("status", "not_checked"),
                "eligible": child_eligible,
                "embedding_calls": metrics.get("embedding_calls", 0),
                "embedding_input_tokens": metrics.get("embedding_input_tokens", 0),
                "embedding_metadata": embedding_metadata,
                "execution_summary": {
                    "preview_rows": len((child.get("execution") or {}).get("rows", [])),
                    "truncated": (child.get("execution") or {}).get("truncated"),
                    "agreement_scope": "complete bounded result only; never truncated previews",
                },
                "result_identity": _result_identity(child.get("execution")),
                "error": child.get("error"),
                "_result": child,
            }
        )
        if getattr(provider, "integrity_failed", False):
            # Attestation may fail before inference, with usage still known. It
            # invalidates the whole pool, including an earlier eligible answer.
            fatal = "MODEL_IDENTITY_CHANGED"
            break
        if used["usage_unavailable_calls"] or used["embedding_usage_unavailable_calls"]:
            fatal = "USAGE_UNAVAILABLE"
            break
        if metrics.get("embedding_calls", 0):
            measured_identity = {
                field: embedding_metadata.get(field)
                for field in ("model", "model_digest", "ollama_version")
            }
            if not measured_identity["model_digest"] or (
                embedding_identity is not None and embedding_identity != measured_identity
            ):
                fatal = "EMBEDDING_IDENTITY_CHANGED"
                break
            embedding_identity = measured_identity
        if child.get("error") == "RETRIEVAL_INTEGRITY":
            fatal = "RETRIEVAL_INTEGRITY"
            break

    eligible = [c for c in candidates if c["eligible"] and c["duplicate_of"] is None]
    support = Counter(c["result_identity"] for c in eligible if c["result_identity"] is not None)

    def rank(candidate):
        contradictions = sum(i.get("severity") == "contradiction" for i in candidate["issues"])
        return (
            contradictions,
            -support[candidate["result_identity"]],
            candidate["id"],
        )

    selected = min(eligible, key=rank) if eligible and not fatal else None
    technical_failure = not candidates or all(c["status"] == "failed" for c in candidates)
    status = "completed" if selected else "failed" if fatal or technical_failure else "abstained"
    if selected:
        chosen = selected["_result"]
    else:
        chosen = {
            "explanation": "No eligible candidate remained within the shared budget. Review the reported checks or clarify the question.",
            "assumptions": [],
        }
    public_candidates = [{k: v for k, v in c.items() if k != "_result"} for c in candidates]
    semantic_review = {
        "policy": options["semantic_policy"],
        "context_mode": options["context_mode"],
        "candidate_count_requested": requested_count,
        "candidates_generated": sum(bool(c["sql"]) for c in candidates),
        "candidates_attempted": len(candidates),
        "unique_candidates": len({c["sql_identity"] for c in candidates if c["sql_identity"]}),
        "pool_complete": len(candidates) == requested_count,
        "pool_integrity_valid": fatal is None,
        "selected_candidate_id": selected["id"] if selected else None,
        "selection_method": "evidence_checks_then_complete_result_agreement",
        "selection_limitations": "Requirement extraction and checks are incomplete; agreement can be correlated and is not proof. Advisory counts are not calibrated risk scores and do not rank candidates; equal support uses stable candidate order. No reference answers enter selection.",
        "issues": selected["issues"]
        if selected
        else [i for c in candidates for i in c["issues"]][:64],
        "checks": selected["checks"] if selected else [],
        "review_required": not selected or bool(selected["issues"]),
        "candidates": public_candidates,
        "value_probes": value_probes,
        "semantic_correctness_verified": False,
    }
    emit({"kind": status, "selected_candidate_id": semantic_review["selected_candidate_id"]})
    metrics = {
        "workflow": "verified",
        "strategy": strategy,
        "model": getattr(provider, "model", None),
        "provider": getattr(
            provider,
            "provider_name",
            "openai" if isinstance(provider, OpenAIProvider) else "custom",
        ),
        "provider_metadata": getattr(provider, "metadata", {}),
        "verification_options": options,
        "seconds": round(time.monotonic() - started, 3),
        **dict(used),
        "input_tokens": max(0, getattr(provider, "input_tokens", 0) - initial_input),
        "output_tokens": max(0, getattr(provider, "output_tokens", 0) - initial_output),
        "usage_unavailable_calls": max(
            used["usage_unavailable_calls"],
            getattr(provider, "usage_unavailable_calls", 0) - initial_unknown,
        ),
        "listener_errors": listener_errors,
        "correctness_verified": False,
        "semantic_review": semantic_review,
        "plan": selected["_result"]["metrics"].get("plan") if selected else None,
        "cost_usd": None,
    }
    for key in (
        "turns",
        "tool_calls",
        "tool_errors",
        "repairs",
        "embedding_input_tokens",
        "embedding_calls",
        "embedding_usage_unavailable_calls",
    ):
        metrics.setdefault(key, 0)
    if selected and "retrieval" in selected["_result"]["metrics"]:
        metrics["retrieval"] = selected["_result"]["metrics"]["retrieval"]
    return QueryResult(
        request=request,
        status=status,
        sql=selected["sql"] if selected else None,
        explanation=chosen.get("explanation", ""),
        assumptions=chosen.get("assumptions", []),
        execution=chosen.get("execution") if selected else None,
        trace=traces,
        metrics=metrics,
        error=fatal
        or (
            None
            if selected
            else (candidates[-1].get("error") if candidates else None) or "BUDGET_EXCEEDED"
            if technical_failure
            else "SEMANTIC_REVIEW_REQUIRED"
        ),
    ).model_dump(mode="json")
