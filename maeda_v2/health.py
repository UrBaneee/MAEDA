"""Start-up check of a Data Cleaner `health` answer, before the first paid call.

`v2`: the frozen keys (J.3 H14, appendix V S15 and K12). `v1-best`: the V1
server, which must not report an execution contract at all.
"""
from __future__ import annotations

from . import shared_names as names

SYSTEMS = ("v2", "v1-best")


def problems(system: str, health: dict) -> list[str]:
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}")
    if not isinstance(health, dict) or health.get("status") != "ok":
        return ["health did not report status ok"]
    if system == "v1-best":
        if "execution_contract_version" in health:
            return ["a v1-best Cleaner must not report execution_contract_version"]
        return []
    found = [f"missing key {key}" for key in names.HEALTH_KEYS if key not in health]
    expected = {"execution_contract_version": names.EXECUTION_CONTRACT_VERSION,
                "call_protocol_version": names.CALL_PROTOCOL_VERSION,
                "constraint_contract_version": names.CONSTRAINT_CONTRACT_VERSION,
                "strict_run_id": True,
                "rule_fallback_allowed": False}
    found += [f"{key} must be {value!r}, got {health[key]!r}"
              for key, value in expected.items()
              if key in health and health[key] != value]
    build = health.get("cleaner_build")
    if "cleaner_build" in health and (
            not isinstance(build, dict) or set(build) != set(names.CLEANER_BUILD_KEYS)):
        found.append("cleaner_build does not have the frozen keys")
    if "planner_config_fingerprint" in health and not health["planner_config_fingerprint"]:
        found.append("planner_config_fingerprint is empty")
    return found
