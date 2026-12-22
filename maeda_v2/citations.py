"""Basic output-citation check (proposal 19.1.4, T2 part).

It asks where a number came from, never whether it is right, and it does not
change how a run ends: existence of the cited steps, the value's presence in the
output the model saw, and whether the step's own code already contained it.
Field binding, transforms and the guardrail retry are T8.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import trace

_NUMBER = r"(?<![\w.])-?(?:{})(?:\.\d+)?(?:[eE][+-]?\d+)?"
_PLAIN = re.compile(_NUMBER.format(r"\d+"))
_GROUPED = re.compile(_NUMBER.format(r"\d{1,3}(?:,\d{3})+|\d+"))


def _numbers(text: str) -> set[Decimal]:
    """Both readings of commas: thousands separators and list separators."""
    found = set()
    for pattern in (_PLAIN, _GROUPED):
        for match in pattern.findall(text):
            found.add(Decimal(match.replace(",", "")))
    return found


def _as_number(value: str) -> Decimal | None:
    try:
        number = Decimal(value.strip().replace(",", ""))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _contains(text: str, value: str) -> bool:
    number = _as_number(value)
    if number is None:
        return bool(value.strip()) and value.strip() in text
    return number in _numbers(text)


def _tool_steps(directory: Path) -> dict[int, dict]:
    """A step number stands for every tool output of that step. Output of a failed
    call is not evidence next to a successful one; the step is an error step only
    if all its calls failed."""
    found = {}
    for record in trace.steps(directory):
        runs = record.get("tool_runs")
        if not runs:
            continue
        outputs, code = [], []
        for run in runs:
            if run["error_code"] is None:
                info = run["output"]
                text = (directory / info["file"]).read_text(encoding="utf-8")
                text = text[:info["shown_chars"]]
                spans = (run.get("tool_record") or {}).get("content_spans")
                if spans is not None:  # retrieval: passage text only, not ids or dates
                    text = "\n".join(text[start:end] for start, end in spans)
                outputs.append(text)
            if run["tool"] == "python" and run["error_code"] != "invalid_arguments":
                call = record["tool_calls"][run["call_index"]]
                code.append(json.loads(call["function"]["arguments"])["code"])
        errors = [run["error_code"] for run in runs]
        found[record["step"]] = {"output": "\n".join(outputs), "code": "\n".join(code),
                                 "error": errors[0] if all(errors) else None}
    return found


def _step_status(steps: dict, number: int) -> str:
    if number not in steps:
        return "no_such_tool_step"
    return "error_step" if steps[number]["error"] else "ok"


def check(directory, answer: dict) -> dict:
    steps = _tool_steps(Path(directory))
    claims = []
    for claim in answer.get("claims") or []:
        result = {**claim, "step_status": _step_status(steps, claim["step"]),
                  "in_output": False, "literal_in_code": False}
        if result["step_status"] == "ok":
            step = steps[claim["step"]]
            result["in_output"] = _contains(step["output"], claim["value"])
            result["literal_in_code"] = _contains(step["code"], claim["value"])
        if result["step_status"] != "ok":
            result["status"] = result["step_status"]
        elif claim.get("transform", "none") != "none":
            result["status"] = "unverified_transform"
        elif result["literal_in_code"]:
            result["status"] = "literal_in_code"
        else:
            result["status"] = "found" if result["in_output"] else "not_found"
        claims.append(result)
    claimed = set()
    for claim in claims:
        claimed |= _numbers(claim["value"])
    stated = _numbers(answer["answer"]) | _numbers(answer["explanation"])
    return {
        "supporting_steps": [{"step": n, "status": _step_status(steps, n)}
                             for n in answer["supporting_steps"]],
        "claims": claims,
        "numbers_without_claim": sorted(str(n) for n in stated - claimed),
    }
