"""Explicit remote/local provider selection; Ollama never receives API credentials.

Native Ollama endpoints and schema validation follow the official documentation:
https://docs.ollama.com/api/chat
https://docs.ollama.com/capabilities/structured-outputs
https://github.com/ollama/ollama/blob/main/docs/api.md
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import time
from copy import deepcopy
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pydantic import ValidationError

from dcma.nlq.agent import Decision, OpenAIProvider, Provider, ProviderError
from dcma.nlq.token_accounting import ObservedTokenEstimator

_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_DEFAULT_HOST = "http://127.0.0.1:11434"


def ollama_decision_schema(*, require_plan: bool = False, allow_retrieval: bool = False) -> dict:
    """Constrain tool arguments by action, rather than relying on prompt compliance.

    Decision remains the transport-independent parsed contract. Each grammar
    variant retains every required field while making unused arguments null.
    """
    base = Decision.model_json_schema()
    required_arguments = {
        "list_tables": {},
        "describe_table": {"table": {"type": "string", "minLength": 1}},
        "sample_values": {
            "table": {"type": "string", "minLength": 1},
            "column": {"type": "string", "minLength": 1},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        "lookup_values": {
            "table": {"type": "string", "minLength": 1},
            "column": {"type": "string", "minLength": 1},
            "value": {"type": "string", "minLength": 1, "maxLength": 512},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        "execute_sql": {"sql": {"type": "string", "minLength": 1, "maxLength": 30000}},
        "finish": {"sql": {"type": "string", "minLength": 1, "maxLength": 30000}},
        "abstain": {},
    }
    if allow_retrieval:
        required_arguments["retrieve_context"] = {
            "value": {"type": "string", "minLength": 1, "maxLength": 512},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        }
    variants = []
    for action, arguments in required_arguments.items():
        variant = deepcopy(base)
        variant.pop("$defs", None)
        variant["title"] = f"{action}_Decision"
        variant["properties"]["action"] = {"type": "string", "const": action}
        variant["required"] = list(variant["properties"])
        for argument in ("table", "column", "sql", "limit", "value"):
            variant["properties"][argument] = arguments.get(argument, {"type": "null"})
        if "plan" in base["properties"]:
            if action == "finish" and require_plan:
                variant["properties"]["plan"] = {"$ref": "#/$defs/SQLPlan"}
            elif action != "finish":
                variant["properties"]["plan"] = {"type": "null"}
        variants.append(variant)
    result = {"title": "ActionSpecificDecision", "anyOf": variants}
    if "$defs" in base:
        result["$defs"] = base["$defs"]
    return result


class LocalResponseError(ProviderError):
    """Safe, machine-readable failure classification without raw model content."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def validate_ollama_host(host: str) -> str:
    """Canonicalize an HTTP loopback origin, with no credentials or URL suffix."""
    message = "OLLAMA_HOST must be an HTTP loopback origin without credentials or a path"
    if (
        not isinstance(host, str)
        or host != host.strip()
        or any(character in host for character in ("?", "#", "\\", "\r", "\n", "\t"))
    ):
        raise ValueError(message)
    try:
        parsed = urlsplit(host)
        if (
            parsed.scheme != "http"
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(message)
        hostname = parsed.hostname
        port = parsed.port
        if hostname == "localhost":
            # Do not rely on DNS, /etc/hosts, or proxy interpretation of localhost.
            address = ipaddress.ip_address("127.0.0.1")
        else:
            address = ipaddress.ip_address(hostname)
        if not address.is_loopback or (port is not None and not 1 <= port <= 65535):
            raise ValueError(message)
        literal = f"[{address.compressed}]" if address.version == 6 else address.compressed
        return f"http://{literal}" + (f":{port}" if port is not None else "")
    except (ValueError, TypeError):
        raise ValueError(message) from None


def _model_name(model: str) -> str:
    if (
        not isinstance(model, str)
        or not model.strip()
        or model != model.strip()
        or len(model) > 256
        or any(character.isspace() or ord(character) < 32 for character in model)
        or model.lower().endswith((":cloud", "-cloud"))
    ):
        raise ValueError("Select an explicit local Ollama model, not a cloud model")
    return model


def _positive_integer(value, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be a positive integer at most {maximum}")
    return value


def _timeout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("timeout_seconds must be finite and positive")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    return float(value)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        raise ProviderError("Local provider redirects are disabled")


def _request_json(host: str, endpoint: str, payload: dict | None, timeout_seconds: float) -> dict:
    """No proxy discovery, redirects, auth headers, retries, or unbounded body reads."""
    started = time.monotonic()
    timeout_seconds = _timeout(timeout_seconds)
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    request = Request(
        host + endpoint,
        data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if payload is not None
        else None,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with opener.open(request, timeout=timeout_seconds) as response:
            if response.status != 200:
                raise ProviderError("Local provider returned an unsuccessful response")
            data = bytearray()
            # HTTPResponse.read1 returns currently available buffered bytes, so a
            # slowly trickling body cannot defeat the total-deadline check below.
            read = getattr(response, "read1", response.read)
            while True:
                remaining = timeout_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise ProviderError("Local provider deadline exceeded")
                # urllib exposes no public per-read timeout setter. CPython's
                # underlying socket supports one; fake/alternate transports may
                # omit it and still receive the original bounded open timeout.
                socket = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
                if socket is not None:
                    socket.settimeout(remaining)
                chunk = read(min(65536, _MAX_RESPONSE_BYTES + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > _MAX_RESPONSE_BYTES:
                    raise ProviderError("Local provider response exceeded its byte limit")
            if time.monotonic() - started >= timeout_seconds:
                raise ProviderError("Local provider deadline exceeded")
        result = json.loads(data.decode("utf-8"))
        if not isinstance(result, dict) or result.get("error"):
            raise ProviderError("Local provider returned an invalid response")
        return result
    except Exception:  # noqa: BLE001 - never expose endpoints, response bodies, or credentials
        raise ProviderError("Local provider request failed or exceeded its limits") from None


def _remote(record: dict) -> bool:
    return bool(record.get("remote_host") or record.get("remote_model") or record.get("remote"))


def ollama_model_metadata(
    model: str,
    host: str | None = None,
    *,
    num_ctx: int = 40960,
    timeout_seconds: float = 10,
) -> dict:
    """Attest local model identity/capabilities before submitting any task content.

    This trusts the local Ollama daemon; it is not remote attestation of an
    adversarial server. Raw modelfiles, templates and local paths are not returned.
    """
    model = _model_name(model)
    host = validate_ollama_host(
        host if host is not None else os.environ.get("OLLAMA_HOST", _DEFAULT_HOST)
    )
    num_ctx = _positive_integer(num_ctx, "num_ctx", 1_048_576)
    timeout_seconds = _timeout(timeout_seconds)
    started = time.monotonic()

    def fetch(endpoint, payload=None):
        remaining = timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise ProviderError("Local model preflight deadline exceeded")
        return _request_json(host, endpoint, payload, remaining)

    version = fetch("/api/version").get("version")
    models = fetch("/api/tags").get("models")
    if not isinstance(version, str) or not version or len(version) > 128:
        raise ProviderError("Local provider version metadata is unavailable")
    if not isinstance(models, list):
        raise ProviderError("Local provider model list is unavailable")

    def canonical(name):
        if not isinstance(name, str):
            return ""
        return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"

    selected = [
        entry
        for entry in models
        if isinstance(entry, dict)
        and canonical(model) in {canonical(entry.get("name")), canonical(entry.get("model"))}
    ]
    if len(selected) != 1:
        raise ProviderError("Requested local model is not uniquely installed; pull it explicitly")
    listed = selected[0]
    if _remote(listed):
        raise ProviderError("Remote Ollama models are disabled")
    shown = fetch("/api/show", {"model": model})
    if _remote(shown):
        raise ProviderError("Remote Ollama models are disabled")
    digest = listed.get("digest")
    if not isinstance(digest, str) or not re.fullmatch(r"(?:sha256:)?[0-9a-fA-F]{64}", digest):
        raise ProviderError("Local model digest is unavailable")
    capabilities = shown.get("capabilities")
    if (
        not isinstance(capabilities, list)
        or "completion" not in capabilities
        or not all(isinstance(value, str) for value in capabilities)
    ):
        raise ProviderError("Local model does not advertise text completion capability")
    information = shown.get("model_info", {})
    if not isinstance(information, dict):
        raise ProviderError("Local model context metadata is unavailable")
    architecture = information.get("general.architecture")
    native_context = information.get(f"{architecture}.context_length")
    if native_context is None:
        candidates = [
            value
            for key, value in information.items()
            if isinstance(key, str)
            and key.endswith(".context_length")
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        ]
        native_context = min(candidates) if candidates else None
    if (
        isinstance(native_context, bool)
        or not isinstance(native_context, int)
        or native_context < num_ctx
    ):
        raise ProviderError("Requested context exceeds the verified local model context")
    details = shown.get("details", listed.get("details", {}))
    if not isinstance(details, dict):
        raise ProviderError("Local model details are unavailable")
    return {
        "provider": "ollama",
        "model": model,
        "ollama_version": version,
        "model_digest": digest,
        "parameter_size": details.get("parameter_size"),
        "quantization_level": details.get("quantization_level"),
        "family": details.get("family"),
        "capabilities": capabilities,
        "native_context_length": native_context,
        "num_ctx": num_ctx,
        "remote": False,
        "preflight_verified": True,
    }


class OllamaProvider:
    """Native local chat with strict schema validation and explicit generation settings."""

    provider_name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        *,
        host: str | None = None,
        num_ctx: int = 40960,
        think: bool = False,
        require_plan: bool = False,
        allow_retrieval: bool = False,
        temperature: float = 0,
        top_p: float | None = None,
        top_k: int | None = None,
    ):
        self.model = _model_name(
            model if model is not None else os.environ.get("OLLAMA_MODEL", "qwen3:8b")
        )
        self.host = validate_ollama_host(
            host if host is not None else os.environ.get("OLLAMA_HOST", _DEFAULT_HOST)
        )
        self.num_ctx = _positive_integer(num_ctx, "num_ctx", 1_048_576)
        if not isinstance(think, bool):
            raise TypeError("think must be a boolean")
        self.think = think
        if not isinstance(require_plan, bool):
            raise TypeError("require_plan must be a boolean")
        self.require_plan = require_plan
        if not isinstance(allow_retrieval, bool):
            raise TypeError("allow_retrieval must be a boolean")
        self.allow_retrieval = allow_retrieval
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError("temperature must be a finite number")
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be in [0,2]")
        if top_p is not None and (
            isinstance(top_p, bool)
            or not isinstance(top_p, (int, float))
            or not math.isfinite(top_p)
            or not 0 < top_p <= 1
        ):
            raise ValueError("top_p must be in (0,1]")
        if top_k is not None:
            _positive_integer(top_k, "top_k", 1000)
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self._token_estimator = ObservedTokenEstimator()
        self.input_tokens = self.output_tokens = self.usage_unavailable_calls = 0
        self.settings = {
            "provider": "ollama",
            "model": self.model,
            "num_ctx": self.num_ctx,
            "think": self.think,
            "temperature": self.temperature,
            "seed": 42,
            "keep_alive": "10m",
            "require_plan": self.require_plan,
            "allow_retrieval": self.allow_retrieval,
            "token_accounting": "observed_prompt_prefix_with_utf8_suffix_bound",
        }
        if top_p is not None:
            self.settings["top_p"] = top_p
        if top_k is not None:
            self.settings["top_k"] = top_k
        self._verified = {}

    @property
    def metadata(self):
        return {**self.settings, "preflight_verified": False, **self._verified}

    def estimate_input_tokens(self, messages: list[dict]) -> int:
        return self._token_estimator.estimate(messages)

    def decide(
        self, messages: list[dict], *, max_output_tokens: int, timeout_seconds: float
    ) -> Decision:
        max_output_tokens = _positive_integer(max_output_tokens, "max_output_tokens", self.num_ctx)
        timeout_seconds = _timeout(timeout_seconds)
        started = time.monotonic()
        schema = ollama_decision_schema(
            require_plan=self.require_plan, allow_retrieval=self.allow_retrieval
        )
        # Decoder grammar is not prompt text. A measured immutable prefix allows
        # conservative reservation for just new messages; edited histories use a
        # full byte bound. No message is silently removed to make a request fit.
        reservation = self.estimate_input_tokens(messages) + max_output_tokens
        if reservation > self.num_ctx:
            raise ValueError("Local model context reservation exceeded; no messages were discarded")
        if not self._verified:
            self._verified = ollama_model_metadata(
                self.model,
                self.host,
                num_ctx=self.num_ctx,
                timeout_seconds=min(timeout_seconds, 10),
            )
        if self.think and "thinking" not in self._verified.get("capabilities", []):
            raise ValueError("Selected local model does not advertise thinking capability")
        remaining = timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise ProviderError("Local model preflight exhausted the request deadline")
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "think": self.think,
            "keep_alive": "10m",
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": max_output_tokens,
                "seed": 42,
            },
        }
        if self.top_p is not None:
            payload["options"]["top_p"] = self.top_p
        if self.top_k is not None:
            payload["options"]["top_k"] = self.top_k
        try:
            response = _request_json(self.host, "/api/chat", payload, remaining)
        except ProviderError:
            self.usage_unavailable_calls += 1
            raise
        missing_usage = False
        for key, attribute in (
            ("prompt_eval_count", "input_tokens"),
            ("eval_count", "output_tokens"),
        ):
            count = response.get(key)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                missing_usage = True
            else:
                setattr(self, attribute, getattr(self, attribute) + count)
        if missing_usage:
            self.usage_unavailable_calls += 1
        prompt_tokens = response.get("prompt_eval_count")
        if type(prompt_tokens) is int and prompt_tokens >= 0:
            self._token_estimator.observe(messages, prompt_tokens)
        else:
            self._token_estimator.reset()
        if _remote(response):
            raise ProviderError("Remote Ollama responses are disabled")
        if response.get("done_reason") == "length":
            raise LocalResponseError(
                "OUTPUT_TRUNCATED", "Local model response was truncated by its output limit"
            )
        if response.get("done") is not True or response.get("done_reason") != "stop":
            raise LocalResponseError(
                "INCOMPLETE_RESPONSE", "Local model response was incomplete or interrupted"
            )
        message = response.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ProviderError("Local model returned an invalid assistant message")
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(  # noqa: TRY004 - semantic model-output validation triggers repair
                "Local model did not return a valid structured action"
            )
        try:
            return Decision.model_validate_json(content)
        except (ValidationError, ValueError):
            raise ValueError("Local model did not return a valid structured action") from None


def create_provider(
    provider: str = "openai",
    model: str | None = None,
    *,
    ollama_host: str | None = None,
    num_ctx: int = 40960,
    think: bool = False,
    require_plan: bool = False,
    allow_retrieval: bool = False,
    temperature: float = 0,
    top_p: float | None = None,
    top_k: int | None = None,
) -> Provider:
    """Construction performs no network calls; local inference needs no API key."""
    if not isinstance(allow_retrieval, bool):
        raise TypeError("allow_retrieval must be a boolean")
    if provider == "openai":
        if think or temperature != 0 or top_p is not None or top_k is not None:
            raise ValueError("These generation controls are supported only by the local provider")
        return OpenAIProvider(model)
    if provider == "ollama":
        return OllamaProvider(
            model,
            host=ollama_host,
            num_ctx=num_ctx,
            think=think,
            require_plan=require_plan,
            allow_retrieval=allow_retrieval,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
    raise ValueError("provider must be openai or ollama")
