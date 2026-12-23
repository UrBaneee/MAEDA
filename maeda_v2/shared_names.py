"""Names MAEDA shares with the Data Cleaner.

FROZEN. The binding text is handoff V2 appendix V.1 (S1-S18, call protocol "1",
2.7 #34) and the K1-K13 of constraint contract "2" (appendix JJ.3, 2.7 #50 and
#52, which replaces V.2, with the K6, K9 and K13 wording of 2026-12-21 for the
unit-price fill and repair). The execution contract
"2" is 2.7 #27 (J.3). The frozen lists live here; `cleaner.py` reads and writes
those fields and checks replies against the lists. A change needs a proposal,
the affected owners and a new version.

S15 was extended by one health key, `rule_fallback_allowed` (user agreed
2026-12-21, appendix Y.6 text unchanged).

SHA-256 of the frozen lines: S1-S18 ef2b7090...6264, K1-K13 91757594...2721 (2.7 #89,
appendix PP.1: code adds the repair a model's plan lacks and marks that step `added_by`; same
versions).
"""
from __future__ import annotations

import re
import secrets

from .canon import sha256_json

EXECUTION_CONTRACT_VERSION = "2"  # frozen
CALL_PROTOCOL_VERSION = "1"

# S1 identifiers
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


# S8-S11, S15 parameters, response and health keys, error codes
PLANNING_BUDGET_PARAM = "planning_budget_s"
RESPONSE_KEYS = (
    "call_protocol_version", "request_sha256", "replayed", "cleaner_build",
    "planner_config_fingerprint", "semantic_no_change", "row_map", "llm_usage",
)
HEALTH_KEYS = (
    "call_protocol_version", "cleaner_build", "planner_config_fingerprint", "strict_run_id",
    "rule_fallback_allowed",  # S15
    "constraint_contract_version",  # K12
    "execution_contract_version",  # J.3 H14
)
ROW_MAP_KEYS = ("path", "sha256", "kind")
CLEANER_BUILD_KEYS = ("commit", "dirty", "code_sha256")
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
PLANNING_FAILED_REASONS = (
    "budget_exhausted", "invalid_json", "plan_validation", "provider_error",
)

# K1-K3, K8, K11 column permissions and unit-price rules
CONSTRAINT_CONTRACT_VERSION = "2"
CONSTRAINTS_KEY = "constraints"
CONSTRAINTS_KEYS = ("constraint_contract_version", "permissions", "unit_price_rules")
PERMISSION_KEYS = ("write_columns", "row_removal", "schema_change")
ROW_REMOVAL_KINDS = ("exact_duplicate", "other")
UNIT_PRICE_RULE_KEYS = (
    "rule_id", "amount_column", "quantity_column", "group_by", "reference",
    "relative_tolerance", "min_group_rows", "min_consistent_share",
)
UNIT_PRICE_REFERENCE = "group_median"
ENFORCEMENT_KEY = "constraint_enforcement"
ENFORCEMENT_KEYS = (
    "constraint_contract_version", "enforced", "permissions", "blocked", "rule_results",
    "number_conversion",
)
# K11: per writable column of numbers, only those with a count above zero
NUMBER_CONVERSION_KEYS = ("column", "converted", "blanked", "unresolved", "unconverted")
BLOCKED_KEYS = ("step_id", "mcp_tool", "effect", "reason", "columns")
BLOCKED_EFFECTS = ("step_skipped", "columns_excluded")
BLOCKED_REASONS = (
    "column_not_writable", "row_removal_not_allowed", "schema_change_not_allowed",
    "outlier_change_not_allowed", "numeric_fill_not_allowed",
)
RULE_RESULT_KEYS = (
    "rule_id", "status", "rows_checked", "rows_unchecked", "rows_flagged",
    "rows_repaired", "rows_filled", "rows_blank", "flags_path",
)
RULE_STATUSES = ("checked", "unverifiable")

# S18 data-version record
VERSION_SCHEMA = "1"
VERSION_CLEANER_FIELDS = (
    "clean_call_id", "cache_hit", "source_clean_call_id", "cleaner_run_ids",
    "cleaner_build", "planner_config_fingerprint", "execution_contract_version",
    "bytes_identical", "semantic_no_change", "row_map_sha256",
)
CLEAN_OUTCOMES = ("published", "no_change", "failed", "unknown")

# S17
NULL_RATIO_KEY = "null_ratio"


# S16 cache key
def cache_key(*, input_sha256: str, input_name: str, intent: dict | None, planner_mode: str,
              max_rounds: int, quality_contract_version: str, cleaner_build: dict,
              planner_config_fingerprint: str) -> str:
    """`intent` carries the whole T4a `constraints` block."""
    if max_rounds != 1:
        raise ValueError("max_rounds is fixed at 1")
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
