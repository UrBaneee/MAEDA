"""Three-value guardrail status: pass / fail / unverified."""
from __future__ import annotations

import json

PASS = "pass"
FAIL = "fail"
UNVERIFIED = "unverified"


def parse_judge(text: str | None, finish_reason: str | None) -> tuple[str, str]:
    """Strict parse of `{"passed": <bool>, ...}`. Anything else is unverified."""
    if finish_reason == "length":
        return UNVERIFIED, "truncated"
    if not text or not text.strip():
        return UNVERIFIED, "empty_response"
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return UNVERIFIED, "not_json"
    if not isinstance(data, dict) or not isinstance(data.get("passed"), bool):
        return UNVERIFIED, "passed_is_not_a_boolean"
    return (PASS if data["passed"] else FAIL), "judged"


def combine(deterministic_failures: list[str], judge_status: str | None) -> str:
    """A deterministic failure outranks the judge, including a judge timeout."""
    if deterministic_failures:
        return FAIL
    if judge_status in (PASS, FAIL):
        return judge_status
    return UNVERIFIED
