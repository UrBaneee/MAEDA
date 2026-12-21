"""Names MAEDA shares with the Data Cleaner.

NOT FROZEN. This follows the candidates in handoff V2 appendix P (proposal M as
amended by O, and T4a proposal N). It is the only module in `maeda_v2` that may spell these names, so
the frozen version replaces one file. The execution-contract version is the
exception: frozen (2.7 #27, J.3).
"""
from __future__ import annotations

import re
import secrets

from .canon import sha256_json

EXECUTION_CONTRACT_VERSION = "2"  # frozen
CALL_PROTOCOL_VERSION = "1"

# M.1 identifiers
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_RUN_UID_RE = re.compile(r"^[0-9a-f]{32}$")
CHILD_TOOLS = {
    "profile": "profile_dataset",
    "clean": "clean_dataset",
    "reprofile": "profile_dataset",
    "validate": "validate_quality",
}


def new_run_uid() -> str:
    return secrets.token_hex(16)


def clean_call_id(run_uid: str, seq: int) -> str:
    if not _RUN_UID_RE.match(run_uid) or not 1 <= seq <= 99:
        raise ValueError(f"bad run_uid or clean call sequence: {run_uid!r}, {seq!r}")
    return f"{run_uid}_c{seq:02d}"


def child_run_id(parent: str, op: str) -> str:
    if op not in CHILD_TOOLS:
        raise ValueError(f"unknown cleaner child call {op!r}")
    return f"{parent}_{op}"


# M.4 parameters, response keys, error codes
PLANNING_BUDGET_PARAM = "planning_budget_s"
RESPONSE_KEYS = (
    "call_protocol_version", "request_sha256", "replayed", "cleaner_build",
    "planner_config_fingerprint", "semantic_no_change", "row_map", "llm_usage",
)
HEALTH_KEYS = (
    "call_protocol_version", "cleaner_build", "planner_config_fingerprint", "strict_run_id",
)
LLM_USAGE_KEYS = (
    "calls", "prompt_tokens", "cached_prompt_tokens", "completion_tokens",
    "calls_without_usage", "attempts_failed", "models",
)
ERR_PLANNING_FAILED = "planning_failed"
ERR_RUN_IN_PROGRESS = "run_in_progress"
ERR_RUN_ID_IN_USE = "run_id_in_use"
ERR_RUN_INCOMPLETE = "run_incomplete"
ERR_PATH_NOT_ALLOWED = "path_not_allowed"
ERR_INVALID_CONSTRAINTS = "invalid_constraints"
ERR_PERMISSION_VIOLATION = "permission_violation"
CONSTRAINT_CONTRACT_VERSION = "1"
PLANNING_FAILED_REASONS = (
    "budget_exhausted", "invalid_json", "plan_validation", "provider_error",
)

# M.6 data-version record
VERSION_SCHEMA = "1"
VERSION_CLEANER_FIELDS = (
    "clean_call_id", "cache_hit", "source_clean_call_id", "cleaner_run_ids",
    "cleaner_build", "planner_config_fingerprint", "execution_contract_version",
    "bytes_identical", "semantic_no_change", "row_map_sha256",
)
CLEAN_OUTCOMES = ("published", "no_change", "failed", "unknown")

# M.7
NULL_RATIO_KEY = "null_ratio"


# M.5 cache key
def cache_key(*, input_sha256: str, input_name: str, intent: dict | None, planner_mode: str,
              max_rounds: int, quality_contract_version: str, cleaner_build: dict,
              planner_config_fingerprint: str) -> str:
    """`intent` carries the whole T4a `constraints` block."""
    if cleaner_build.get("dirty") is not False:
        raise ValueError("only a Cleaner build known to be clean is cached")
    if intent is not None and "dataset_path" in intent:
        intent = {**intent, "dataset_path": input_name}
    return sha256_json({
        "input_sha256": input_sha256, "input_name": input_name, "intent": intent,
        "planner_mode": planner_mode, "max_rounds": max_rounds,
        "execution_contract_version": EXECUTION_CONTRACT_VERSION,
        "quality_contract_version": quality_contract_version,
        "call_protocol_version": CALL_PROTOCOL_VERSION,
        "cleaner_build": cleaner_build,
        "planner_config_fingerprint": planner_config_fingerprint,
    })
