"""Appendices V.1 and JJ.3 (frozen), item by item: every name and value MAEDA spells."""
import pytest

from maeda_v2 import registry, versions
from maeda_v2 import shared_names as n

from .helpers import make_bundle

UID = "0123456789abcdef" * 2


def test_s1_identifiers():
    assert len(n.new_run_uid()) == 32 and int(n.new_run_uid(), 16) >= 0
    assert n.clean_call_id(UID, 1) == UID + "_c01" and n.clean_call_id(UID, 12) == UID + "_c12"
    assert {op: n.child_run_id("p", op) for op in n.CHILD_TOOLS} == {
        "profile": "p_profile", "clean": "p_clean",
        "reprofile": "p_reprofile", "validate": "p_validate"}
    assert n.CHILD_TOOLS == {"profile": "profile_dataset", "clean": "clean_dataset",
                             "reprofile": "profile_dataset", "validate": "validate_quality"}
    for bad in (("short", 1), (UID, 0), (UID, 100)):
        with pytest.raises(ValueError):
            n.clean_call_id(*bad)
    with pytest.raises(ValueError):
        n.child_run_id("p", "other")


FROZEN = {
    # S8, S9, S11, S15, J.3
    "PLANNING_BUDGET_PARAM": "planning_budget_s",
    "CALL_PROTOCOL_VERSION": "1",
    "EXECUTION_CONTRACT_VERSION": "2",
    "RESPONSE_KEYS": ("call_protocol_version", "request_sha256", "replayed", "cleaner_build",
                      "planner_config_fingerprint", "semantic_no_change", "row_map",
                      "llm_usage"),
    "ROW_MAP_KEYS": ("path", "sha256", "kind"),
    "LLM_USAGE_KEYS": ("calls", "prompt_tokens", "cached_prompt_tokens", "completion_tokens",
                       "calls_without_usage", "attempts_failed", "models"),
    "CLEANER_BUILD_KEYS": ("commit", "dirty", "code_sha256"),
    "HEALTH_KEYS": ("call_protocol_version", "cleaner_build", "planner_config_fingerprint",
                    "strict_run_id", "rule_fallback_allowed", "constraint_contract_version",
                    "execution_contract_version"),
    # S10, K5, K6
    "ERR_PLANNING_FAILED": "planning_failed",
    "PLANNING_FAILED_REASONS": ("budget_exhausted", "invalid_json", "plan_validation",
                                "provider_error"),
    "ERR_RUN_IN_PROGRESS": "run_in_progress",
    "ERR_RUN_ID_IN_USE": "run_id_in_use",
    "ERR_RUN_INCOMPLETE": "run_incomplete",
    "ERR_PATH_NOT_ALLOWED": "path_not_allowed",
    "ERR_INVALID_CONSTRAINTS": "invalid_constraints",
    "ERR_PERMISSION_VIOLATION": "permission_violation",
    # S17, S18
    "NULL_RATIO_KEY": "null_ratio",
    "VERSION_SCHEMA": "1",
    "CLEAN_OUTCOMES": ("published", "no_change", "failed", "unknown"),
    # K1-K3, K8, K11
    "CONSTRAINT_CONTRACT_VERSION": "2",
    "CONSTRAINTS_KEY": "constraints",
    "CONSTRAINTS_KEYS": ("constraint_contract_version", "permissions", "unit_price_rules"),
    "PERMISSION_KEYS": ("write_columns", "row_removal", "schema_change"),
    "ROW_REMOVAL_KINDS": ("exact_duplicate", "other"),
    "UNIT_PRICE_RULE_KEYS": ("rule_id", "amount_column", "quantity_column", "group_by",
                             "reference", "relative_tolerance", "min_group_rows",
                             "min_consistent_share"),
    "UNIT_PRICE_REFERENCE": "group_median",
    "ENFORCEMENT_KEY": "constraint_enforcement",
    "ENFORCEMENT_KEYS": ("constraint_contract_version", "enforced", "permissions", "blocked",
                         "rule_results", "number_conversion"),
    "NUMBER_CONVERSION_KEYS": ("column", "converted", "blanked", "unresolved", "unconverted"),
    "BLOCKED_KEYS": ("step_id", "mcp_tool", "effect", "reason", "columns"),
    "BLOCKED_EFFECTS": ("step_skipped", "columns_excluded"),
    "BLOCKED_REASONS": ("column_not_writable", "row_removal_not_allowed",
                        "schema_change_not_allowed", "outlier_change_not_allowed",
                        "numeric_fill_not_allowed"),
    "RULE_RESULT_KEYS": ("rule_id", "status", "rows_checked", "rows_unchecked", "rows_flagged",
                         "rows_repaired", "rows_filled", "rows_blank", "flags_path"),
    "RULE_STATUSES": ("checked", "unverifiable"),
}


@pytest.mark.parametrize("name", FROZEN)
def test_frozen_value(name):
    assert getattr(n, name) == FROZEN[name]


def test_no_unlisted_constant():
    """A new shared name has to be added to the list above."""
    public = {k for k in vars(n) if k.isupper() and not k.startswith("_")}
    assert public - set(FROZEN) == {"RUN_ID_RE", "CHILD_TOOLS", "VERSION_CLEANER_FIELDS"}


KEY = dict(input_sha256="a", input_name="v0.csv", intent={"dataset_path": "/x/v0.csv"},
           planner_mode="llm", max_rounds=1, quality_contract_version="2",
           cleaner_build={"commit": "c", "dirty": False, "code_sha256": "s"},
           planner_config_fingerprint="f")


def test_s16_every_input_changes_the_key():
    base = n.cache_key(**KEY)
    changes = dict(input_sha256="b", input_name="v1.csv",
                   intent={"dataset_path": "/x/v0.csv", "constraints": {}},
                   planner_mode="rule", quality_contract_version="3",
                   cleaner_build={"commit": "d", "dirty": False, "code_sha256": "s"},
                   planner_config_fingerprint="g")
    assert all(n.cache_key(**{**KEY, k: v}) != base for k, v in changes.items())
    with pytest.raises(ValueError):
        n.cache_key(**{**KEY, "max_rounds": 2})


@pytest.mark.parametrize("name", ["CALL_PROTOCOL_VERSION", "EXECUTION_CONTRACT_VERSION"])
def test_s16_contract_versions_are_in_the_key(name, monkeypatch):
    base = n.cache_key(**KEY)
    monkeypatch.setattr(n, name, "next")
    assert n.cache_key(**KEY) != base


def test_s18_version_record_fields(tmp_path):
    bundle = make_bundle(tmp_path)
    store = versions.VersionStore(bundle.versions_dir, tmp_path / "versions.jsonl",
                                  registry.Registry(UID))
    record = store.init(bundle.primary)
    assert set(record) == {
        "schema_version", "version_id", "parent_version_id", "resource_id", "source",
        "content_sha256", "rows", "columns", "created_at_step", "clean_call_id", "cache_hit",
        "source_clean_call_id", "cleaner_run_ids", "cleaner_build",
        "planner_config_fingerprint", "execution_contract_version", "bytes_identical",
        "semantic_no_change", "row_map_sha256"}
