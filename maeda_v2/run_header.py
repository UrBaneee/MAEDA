"""Run header: what configuration produced a run. No secrets."""
from __future__ import annotations

import re

from . import PROTOCOL_VERSION, final_answer, terminal
from .sandbox.reading import READING_RULES_VERSION

# V2 `auto` shares V1's name but not its meaning (2.5).
SWITCH_SEMANTICS_VERSION = "2"
SWITCH_MODES = ("force_off", "force_on", "auto")
INITIAL_PROFILE_SOURCE = "maeda_v2_sandbox"

_REQUIRED = (
    "run_uid", "benchmark", "question_id", "trial", "arm", "cleaner_mode", "retrieval_mode",
    "config_frozen", "strict_mode", "model", "sampling_params", "limits", "prices",
    "sandbox_image_id", "manifest_sha256", "code", "glossary", "cleaner_has_w5",
)
_SECRET_KEY = re.compile(r"api[_-]?key|secret|password|authorization|credential|access_token",
                         re.I)
_SECRET_VALUE = re.compile(r"^(sk-|Bearer )")


def _reject_secrets(value, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if _SECRET_KEY.search(str(key)):
                raise ValueError(f"run header must not carry secrets: {path}.{key}")
            _reject_secrets(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_secrets(item, path)
    elif isinstance(value, str) and _SECRET_VALUE.match(value):
        raise ValueError(f"run header must not carry secrets: {path}")


def build(**fields) -> dict:
    missing = [k for k in _REQUIRED if k not in fields]
    if missing:
        raise ValueError(f"run header is missing {missing}")
    for key in ("cleaner_mode", "retrieval_mode"):
        if fields[key] not in SWITCH_MODES:
            raise ValueError(f"{key} must be one of {SWITCH_MODES}")
    for key in ("config_frozen", "cleaner_has_w5"):
        if not isinstance(fields[key], bool):
            raise ValueError(f"{key} must be a boolean")
    if fields["glossary"].get("status") not in ("loaded", "missing"):
        raise ValueError("glossary.status must be 'loaded' or 'missing'")
    _reject_secrets(fields, "header")
    return {
        **fields,
        "protocol_version": PROTOCOL_VERSION,
        "switch_semantics_version": SWITCH_SEMANTICS_VERSION,
        "terminal_vocabulary_version": terminal.TERMINAL_VOCABULARY_VERSION,
        "final_answer_schema_version": final_answer.SCHEMA_VERSION,
        "initial_profile_source": INITIAL_PROFILE_SOURCE,
        "reading_rules_version": READING_RULES_VERSION,
    }
