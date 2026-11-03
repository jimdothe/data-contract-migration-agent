"""Explicit, lazy local embeddings; lexical RAG never contacts a model.

Native endpoint and truncation semantics: https://docs.ollama.com/api/embed
The trusted local daemon is attested before sending metadata. No downloads,
cloud endpoints, redirects, proxies, credentials, retries or silent truncation.
"""

from __future__ import annotations

import math
import os
import re
import time

from dcma.nlq.providers import (
    ProviderError,
    _model_name,
    _request_json,
    validate_ollama_host,
)


class EmbeddingError(ValueError):
    """Sanitized embedding failure; no original metadata or response body."""


def validate_retrieval_options(options: dict | None = None) -> dict:
    if options is not None and not isinstance(options, dict):
        raise TypeError("Retrieval options must be an object")
    options = dict(options or {})
    allowed = {"backend", "top_k", "max_context_bytes", "embedding_model", "ollama_host"}
    if set(options) - allowed:
        raise ValueError("Unknown retrieval options")
    result = {
        "backend": options.get("backend", "bm25"),
        "top_k": options.get("top_k", 4),
        "max_context_bytes": options.get("max_context_bytes", 24000),
        "embedding_model": options.get("embedding_model"),
        "ollama_host": options.get("ollama_host"),
    }
    if result["backend"] not in {"bm25", "hybrid"}:
        raise ValueError("Retrieval backend must be bm25 or hybrid")
    for key, low, high in (("top_k", 1, 10), ("max_context_bytes", 4096, 60000)):
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError(f"{key} must be an integer in [{low},{high}]")
    if result["backend"] == "bm25":
        if result["embedding_model"] is not None or result["ollama_host"] is not None:
            raise ValueError("Embedding settings require the hybrid retrieval backend")
    else:
        if not isinstance(result["embedding_model"], str):
            raise ValueError("Hybrid retrieval requires an explicitly installed embedding model")
        result["embedding_model"] = _model_name(result["embedding_model"])
        result["ollama_host"] = validate_ollama_host(
            result["ollama_host"]
            if result["ollama_host"] is not None
            else os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        )
    return result


def create_embedding_provider(options: dict | None = None):
    """Construction validates settings but performs no network access."""
    options = validate_retrieval_options(options)
    if options["backend"] == "bm25":
        return None
    return OllamaEmbeddingProvider(options["embedding_model"], host=options["ollama_host"])


def _timeout(value) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("Embedding timeout must be finite and positive")
    return float(value)


def _canonical(name):
    if not isinstance(name, str):
        return ""
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"


def _finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


class OllamaEmbeddingProvider:
    """Bounded /api/embed adapter for explicitly selected, already installed models."""

    def __init__(self, model: str, *, host: str | None = None):
        self.model = _model_name(model)
        self.host = validate_ollama_host(
            host if host is not None else os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        )
        self.input_tokens = 0
        self.requests = 0
        self.usage_unavailable_calls = 0
        self._attested = None
        self._dimensions = None
        self._input_token_limit = 60000

    def set_token_budget(self, remaining_tokens: int) -> None:
        """Reserve against the caller's remaining overall inference allowance."""
        if type(remaining_tokens) is not int or remaining_tokens < 0:
            raise ValueError("Remaining embedding token allowance must be nonnegative")
        self._input_token_limit = self.input_tokens + remaining_tokens

    @property
    def metadata(self) -> dict:
        return {
            "provider": "ollama",
            "model": self.model,
            "truncate": False,
            "batch_size": 8,
            "preflight_verified": self._attested is not None,
            **(self._attested or {}),
            **({"dimensions": self._dimensions} if self._dimensions is not None else {}),
        }

    def attest(self, *, timeout_seconds: float = 10) -> dict:
        deadline = time.monotonic() + _timeout(timeout_seconds)

        def fetch(endpoint, payload=None):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EmbeddingError("Embedding preflight deadline exceeded")
            return _request_json(self.host, endpoint, payload, remaining)

        try:
            version = fetch("/api/version").get("version")
            models = fetch("/api/tags").get("models")
            if not isinstance(models, list):
                raise EmbeddingError("Installed embedding model metadata is unavailable")
            matches = [
                item
                for item in models
                if isinstance(item, dict)
                and _canonical(self.model)
                in {_canonical(item.get("name")), _canonical(item.get("model"))}
            ]
            if len(matches) != 1:
                raise EmbeddingError("Embedding model is not uniquely installed; no automatic pull")
            selected = matches[0]
            shown = fetch("/api/show", {"model": self.model})
            if any(
                record.get(key)
                for record in (selected, shown)
                for key in ("remote", "remote_host", "remote_model")
            ):
                raise EmbeddingError("Remote embedding models are disabled")
            digest = selected.get("digest")
            if not isinstance(digest, str) or not re.fullmatch(
                r"(?:sha256:)?[0-9a-fA-F]{64}", digest
            ):
                raise EmbeddingError("Embedding model digest is unavailable")
            capabilities = shown.get("capabilities")
            if not isinstance(capabilities, list) or "embedding" not in capabilities:
                raise EmbeddingError("Select a model with verified embedding capability")
            if not isinstance(version, str) or not 1 <= len(version) <= 128:
                raise EmbeddingError("Local provider version is unavailable")
            identity = {
                "ollama_version": version,
                "model_digest": digest.removeprefix("sha256:").lower(),
                "remote": False,
            }
            if self._attested is not None and self._attested != identity:
                raise EmbeddingError("Embedding model identity changed during the run")
            self._attested = identity
            return self.metadata
        except EmbeddingError:
            raise
        except (ProviderError, ValueError, TypeError, KeyError):
            raise EmbeddingError("Local embedding preflight failed") from None

    def embed(self, texts: list[str], *, timeout_seconds: float = 30) -> list[list[float]]:
        deadline = time.monotonic() + _timeout(timeout_seconds)
        if (
            not isinstance(texts, list)
            or not 1 <= len(texts) <= 2048
            or any(
                not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 8192
                for text in texts
            )
            or sum(len(text.encode("utf-8")) for text in texts) > 2_097_152
        ):
            raise ValueError("Embedding inputs exceed the bounded metadata-text contract")
        # Tags are mutable. Re-attest before reuse so a cached document index
        # cannot silently be queried with a different or newly remote model.
        self.attest(timeout_seconds=max(0.001, deadline - time.monotonic()))
        vectors = []
        for offset in range(0, len(texts), 8):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EmbeddingError("Embedding deadline exceeded")
            batch = texts[offset : offset + 8]
            # No implicit tokenizer/model download. Bytes plus per-document
            # template headroom conservatively schedule each submitted batch.
            reserved = sum(len(text.encode("utf-8")) + 512 for text in batch)
            if self.input_tokens + reserved > self._input_token_limit:
                raise EmbeddingError("Insufficient embedding token allowance for the next batch")
            self.requests += 1
            try:
                response = _request_json(
                    self.host,
                    "/api/embed",
                    {"model": self.model, "input": batch, "truncate": False, "keep_alive": "5m"},
                    remaining,
                )
            except (ProviderError, ValueError, TypeError):
                self.usage_unavailable_calls += 1
                raise EmbeddingError("Embedding request failed; usage is unavailable") from None
            tokens = response.get("prompt_eval_count")
            if type(tokens) is not int or tokens < 0:
                self.usage_unavailable_calls += 1
                raise EmbeddingError("Embedding token usage is unavailable")
            self.input_tokens += tokens
            if self.input_tokens > self._input_token_limit:
                raise EmbeddingError("Provider-reported embedding usage exceeded its allowance")
            if _canonical(response.get("model")) != _canonical(self.model):
                raise EmbeddingError("Embedding response model differs from the requested model")
            rows = response.get("embeddings")
            if not isinstance(rows, list) or len(rows) != len(batch):
                raise EmbeddingError("Embedding response vector count is invalid")
            for row in rows:
                if (
                    not isinstance(row, list)
                    or not 1 <= len(row) <= 4096
                    or any(not _finite_number(value) for value in row)
                    or not math.isfinite(math.hypot(*row))
                    or math.hypot(*row) == 0
                ):
                    raise EmbeddingError("Embedding vectors must be bounded finite nonzero arrays")
                if self._dimensions is None:
                    self._dimensions = len(row)
                if len(row) != self._dimensions:
                    raise EmbeddingError("Embedding vector dimensions changed during the run")
                vectors.append([float(value) for value in row])
            if len(vectors) * self._dimensions > 2_097_152:
                raise EmbeddingError("Embedding response exceeds its vector-memory limit")
            if time.monotonic() >= deadline:
                raise EmbeddingError("Embedding deadline exceeded")
        return vectors
