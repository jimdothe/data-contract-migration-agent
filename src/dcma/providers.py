"""Explicit local migration-decision provider; no model downloads or automatic retries.

The shared transport only permits a loopback Ollama daemon, disables proxies and
redirects, and bounds response bytes and elapsed time. Migration actions use their
own strict contract, not the separate text-to-SQL agent's protocol.
"""

from __future__ import annotations

import json
import os
import time
from copy import deepcopy

from pydantic import ValidationError

from dcma.agent import Decision, OpenAIProvider, ProviderError
from dcma.nlq.providers import (
    _model_name,
    _positive_integer,
    _remote,
    _request_json,
    _timeout,
    ollama_model_metadata,
    validate_ollama_host,
)


def decision_schema() -> dict:
    """Constrain action arguments in the decoder as well as in Pydantic."""
    base = Decision.model_json_schema()
    variants = []
    for action in base["properties"]["action"]["enum"]:
        variant = deepcopy(base)
        variant.pop("$defs", None)
        variant["properties"]["action"] = {"type": "string", "const": action}
        if action in {"read_model", "trace_column"}:
            variant["properties"]["model_name"] = {
                "type": "string",
                "minLength": 1,
                "maxLength": 256,
            }
        else:
            variant["properties"]["model_name"] = {"type": "null"}
        if action == "finish":
            variant["properties"]["findings"] = {
                "type": "array",
                "items": {"$ref": "#/$defs/DraftFinding"},
                "minItems": 1,
                "maxItems": 1000,
            }
            variant["properties"]["conclusion"] = {
                "type": "string",
                "minLength": 1,
                "maxLength": 8000,
            }
        else:
            variant["properties"]["findings"] = {"type": "null"}
            variant["properties"]["conclusion"] = {"type": "null"}
        variants.append(variant)
    return {"title": "MigrationDecision", "anyOf": variants, "$defs": base.get("$defs", {})}


class OllamaProvider:
    """Native Ollama migration actions, with observed accounting and fail-closed usage."""

    provider_name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        *,
        host: str | None = None,
        num_ctx: int = 16384,
        think: bool = False,
    ):
        self.model = _model_name(
            model if model is not None else os.environ.get("OLLAMA_MODEL", "qwen3:8b")
        )
        self.host = validate_ollama_host(
            host if host is not None else os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        )
        self.num_ctx = _positive_integer(num_ctx, "num_ctx", 1_048_576)
        if not isinstance(think, bool):
            raise TypeError("think must be a boolean")
        self.think = think
        self.input_tokens = self.output_tokens = self.usage_unavailable_calls = 0
        self._verified: dict = {}
        self._previous_messages: tuple[str, ...] | None = None
        self._previous_prompt_tokens: int | None = None
        self._invalid = False

    @property
    def metadata(self) -> dict:
        return {
            "provider": "ollama",
            "model": self.model,
            "num_ctx": self.num_ctx,
            "think": self.think,
            "temperature": 0,
            "seed": 42,
            "preflight_verified": False,
            **self._verified,
            "usage_complete": self.usage_unavailable_calls == 0,
            "usage_unavailable_calls": self.usage_unavailable_calls,
            "integrity_valid": not self._invalid,
            "token_accounting": "observed_prefix_utf8_suffix_bound",
        }

    @staticmethod
    def _snapshot(messages: list[dict]) -> tuple[str, ...]:
        if (
            not isinstance(messages, list)
            or not 1 <= len(messages) <= 256
            or any(
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message.get("role") not in {"system", "user", "assistant"}
                or not isinstance(message.get("content"), str)
                for message in messages
            )
        ):
            raise ValueError("Expected bounded text-only migration messages")
        result = tuple(
            json.dumps(message, sort_keys=True, ensure_ascii=False, allow_nan=False)
            for message in messages
        )
        if sum(len(message.encode("utf-8")) for message in result) > 200_000:
            raise ValueError("Migration message context exceeds its byte limit")
        return result

    def estimate_input_tokens(self, messages: list[dict]) -> int:
        """Conservative byte reservation; never silently truncate or discard evidence."""
        current = self._snapshot(messages)
        if (
            self._previous_messages is not None
            and self._previous_prompt_tokens is not None
            and current[: len(self._previous_messages)] == self._previous_messages
        ):
            suffix = messages[len(self._previous_messages) :]
            return (
                self._previous_prompt_tokens
                + sum(len(message["content"].encode()) for message in suffix)
                + 256
                + 128 * len(suffix)
            )
        # JSON HTTP escaping is decoded before chat templating and is not part
        # of model input. Count the actual text plus explicit template headroom.
        return (
            sum(len(message["content"].encode()) for message in messages) + 256 + 128 * len(current)
        )

    def decide(
        self, messages: list[dict], *, max_output_tokens: int, timeout_seconds: float
    ) -> Decision:
        content = self._chat(
            messages,
            decision_schema(),
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )
        try:
            return Decision.model_validate_json(content)
        except (ValidationError, ValueError):
            raise ValueError("Local model did not return a valid migration decision") from None

    def generate_json(
        self,
        messages: list[dict],
        *,
        schema: dict,
        max_output_tokens: int,
        timeout_seconds: float,
    ) -> dict:
        """Decode one JSON object under a caller-supplied, case-specific schema."""
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise TypeError("Constrained output requires an object JSON schema")
        content = self._chat(
            messages, schema, max_output_tokens=max_output_tokens, timeout_seconds=timeout_seconds
        )
        try:
            value = json.loads(content)
        except ValueError:
            raise ValueError("Local model did not return valid constrained JSON") from None
        if not isinstance(value, dict):
            raise ValueError(  # noqa: TRY004 - invalid model output is explicitly repairable
                "Local model did not return a JSON object"
            )
        return value

    def _chat(
        self,
        messages: list[dict],
        output_schema: dict,
        *,
        max_output_tokens: int,
        timeout_seconds: float,
    ) -> str:
        if self._invalid or self.usage_unavailable_calls:
            raise ProviderError(
                "PROVIDER_INVALIDATED",
                "Provider cannot continue after an integrity or usage failure",
            )
        max_output_tokens = _positive_integer(max_output_tokens, "max_output_tokens", self.num_ctx)
        timeout_seconds = _timeout(timeout_seconds)
        if self.estimate_input_tokens(messages) + max_output_tokens > self.num_ctx:
            raise ProviderError(
                "CONTEXT_LIMIT", "Local context reservation exceeded; no evidence was discarded"
            )
        started = time.monotonic()
        try:
            verified = ollama_model_metadata(
                self.model,
                self.host,
                num_ctx=self.num_ctx,
                timeout_seconds=min(timeout_seconds, 10),
            )
        except Exception:  # noqa: BLE001 - shared transport boundary, never expose private endpoints
            self._invalid = True
            raise ProviderError(
                "MODEL_PREFLIGHT", "Local model identity could not be verified"
            ) from None
        if self._verified and any(
            verified.get(key) != self._verified.get(key)
            for key in ("model", "model_digest", "ollama_version", "num_ctx", "capabilities")
        ):
            self._invalid = True
            raise ProviderError("MODEL_MISMATCH", "Local model identity changed between requests")
        self._verified = verified
        if self.think and "thinking" not in verified.get("capabilities", []):
            self._invalid = True
            raise ProviderError(
                "MODEL_CAPABILITY", "Selected local model does not advertise thinking capability"
            )
        remaining = timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise ProviderError("REQUEST_DEADLINE", "Preflight exhausted the request deadline")
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": output_schema,
            "think": self.think,
            "keep_alive": "5m",
            "options": {
                "temperature": 0,
                "num_ctx": self.num_ctx,
                "num_predict": max_output_tokens,
                "seed": 42,
            },
        }
        try:
            response = _request_json(self.host, "/api/chat", payload, remaining)
        except Exception:  # noqa: BLE001 - failed inference may consume unreported tokens
            self.usage_unavailable_calls += 1
            raise ProviderError(
                "REQUEST_FAILED", "Local inference failed; token usage is unavailable"
            ) from None
        missing_usage = False
        for key, attribute in (
            ("prompt_eval_count", "input_tokens"),
            ("eval_count", "output_tokens"),
        ):
            count = response.get(key)
            if type(count) is int and count >= 0:
                setattr(self, attribute, getattr(self, attribute) + count)
            else:
                missing_usage = True
        if missing_usage:
            self.usage_unavailable_calls += 1
            raise ProviderError(
                "USAGE_UNAVAILABLE", "Local response omitted valid token accounting"
            )
        if (
            response["eval_count"] > max_output_tokens
            or response["prompt_eval_count"] + response["eval_count"] > self.num_ctx
        ):
            self._invalid = True
            raise ProviderError(
                "ACCOUNTING_LIMIT",
                "Local response usage exceeded its configured generation or context limit",
            )
        self._previous_messages = self._snapshot(messages)
        self._previous_prompt_tokens = response["prompt_eval_count"]
        canonical = lambda name: name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"
        if (
            _remote(response)
            or not isinstance(response.get("model"), str)
            or canonical(response["model"]) != canonical(self.model)
        ):
            self._invalid = True
            raise ProviderError(
                "MODEL_MISMATCH", "Local response did not attest the selected local model"
            )
        if response.get("done") is not True or response.get("done_reason") != "stop":
            raise ProviderError(
                "INCOMPLETE_RESPONSE", "Local response was incomplete or output-limited"
            )
        message = response.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ProviderError(
                "INVALID_RESPONSE", "Local response did not contain an assistant message"
            )
        if not self.think and message.get("thinking"):
            self._invalid = True
            raise ProviderError(
                "THINKING_MISMATCH", "Local response violated the configured thinking setting"
            )
        if not isinstance(message.get("content"), str):
            raise ValueError(  # noqa: TRY004 - invalid model decisions are explicitly repairable
                "Local model did not return a valid migration decision"
            )
        return message["content"]


def create_provider(
    provider: str = "ollama",
    model: str | None = None,
    *,
    ollama_host: str | None = None,
    num_ctx: int = 16384,
    think: bool = False,
):
    """Construction is offline; the first explicit agent call performs preflight."""
    if provider == "ollama":
        return OllamaProvider(model, host=ollama_host, num_ctx=num_ctx, think=think)
    if provider == "openai":
        if ollama_host is not None or num_ctx != 16384 or think is not False:
            raise ValueError("Ollama-specific settings cannot be applied to OpenAI")
        return OpenAIProvider(model)
    raise ValueError("provider must be ollama or openai")
