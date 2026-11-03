"""Conservative scheduling estimates anchored to observed local prompt usage.

Ollama reports prompt_eval_count for the complete prompt, not just uncached work.
For an append-only conversation we retain that measured prefix and reserve UTF-8
bytes for new messages plus template headroom. This avoids repeatedly treating
every byte of an already-tokenized history as a token. It is a trusted-provider
estimate, not a tokenizer or an OS-level resource limit; actual usage is still
checked after each response. Edited histories fall back to the full byte bound.
"""

from __future__ import annotations

import json


def _snapshot(messages: list[dict]) -> tuple[str, ...]:
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise TypeError("Messages must be a list of objects")
    return tuple(
        json.dumps(message, sort_keys=True, ensure_ascii=False, allow_nan=False)
        for message in messages
    )


class ObservedTokenEstimator:
    """Use measured prefixes only when all previous message objects are unchanged."""

    def __init__(self):
        self._messages: tuple[str, ...] | None = None
        self._prompt_tokens: int | None = None
        self.mode = "full_utf8_bound"

    def reset(self) -> None:
        self._messages = None
        self._prompt_tokens = None

    def observe(self, messages: list[dict], prompt_tokens: int) -> None:
        if type(prompt_tokens) is not int or prompt_tokens < 0:
            self.reset()
            raise ValueError("Observed prompt tokens must be a nonnegative integer")
        self._messages = _snapshot(messages)
        self._prompt_tokens = prompt_tokens

    def estimate(self, messages: list[dict]) -> int:
        current = _snapshot(messages)
        if (
            self._messages is not None
            and self._prompt_tokens is not None
            and len(current) >= len(self._messages)
            and current[: len(self._messages)] == self._messages
        ):
            suffix = current[len(self._messages) :]
            self.mode = "observed_prefix_utf8_suffix_bound"
            return (
                self._prompt_tokens
                + sum(len(m.encode("utf-8")) for m in suffix)
                + 256
                + 128 * len(suffix)
            )
        self.mode = "full_utf8_bound"
        return sum(len(m.encode("utf-8")) for m in current) + 256 + 128 * len(current)
