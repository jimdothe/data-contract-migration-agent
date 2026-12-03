"""Public, reproducible descriptions of the registered compatibility policy."""

from __future__ import annotations

import json
from hashlib import sha256


def compatibility_policy(project) -> dict:
    """Describe policy settings, never whether a proposed change passed its checks.

    The fingerprint covers the versioned public definition, serialized as UTF-8
    JSON with sorted keys and no insignificant whitespace. It contains no paths,
    connection details or project identifiers. An Investigation may be supplied
    to describe its captured policy instead of mutable registration settings.
    """
    allow_widening = getattr(project, "allow_lossless_integer_widening", True)
    if type(allow_widening) is not bool:
        raise ValueError("allow_lossless_integer_widening must be a boolean")
    definition = {
        "policy_version": 1,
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
    encoded = json.dumps(
        definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return {**definition, "fingerprint_sha256": sha256(encoded).hexdigest()}
