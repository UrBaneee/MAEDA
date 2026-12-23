"""`final_answer` schema 1.

Shape only. Whether cited values appear in step outputs is T2/T8. Version 1 adds
the optional `cited_doc_ids` (T7-0); the rest of the scoring schema is T7.
"""
from __future__ import annotations

SCHEMA_VERSION = "1"
TOOL_NAME = "final_answer"
TRANSFORMS = ("none", "round", "percent", "thousand", "million")
CLEANING_METHODS = ("none", "cleaner", "python", "both")

_STR = {"type": "string"}
_STEP = {"type": "integer", "minimum": 1}
_CLAIM = {
    "type": "object", "additionalProperties": False, "required": ["value", "step", "locator"],
    "properties": {"value": {**_STR, "description":
                             "One value, copied as the cited step printed it. No words, ranges "
                             "or sentences around it; explanations go in `explanation`."},
                   "step": _STEP, "locator": _STR,
                   "transform": {"type": "string", "enum": list(TRANSFORMS)}},
}
PARAMETERS = {
    "type": "object", "additionalProperties": False,
    "required": ["answer", "explanation", "supporting_steps"],
    "properties": {
        "answer": _STR,
        "explanation": _STR,
        "supporting_steps": {"type": "array", "items": _STEP},
        "claims": {"type": "array", "items": _CLAIM},
        "data_versions_used": {"type": "array", "items": _STR},
        "cited_doc_ids": {"type": "array", "items": _STR,
                          "description": "doc_id of each document the answer relies on"},
        "cleaning_decision": {
            "type": "object", "additionalProperties": False,
            "required": ["cleaned", "method", "reason"],
            "properties": {"cleaned": {"type": "boolean"},
                           "method": {"type": "string", "enum": list(CLEANING_METHODS)},
                           "reason": _STR},
        },
    },
}
TOOL_SCHEMA = {"type": "function", "function": {
    "name": TOOL_NAME, "description": "Submit the final answer and end the task.",
    "parameters": PARAMETERS}}


def _check(value, schema: dict, path: str, errors: list[str]) -> None:
    kind = schema["type"]
    python_type = {"object": dict, "array": list, "string": str, "integer": int,
                   "boolean": bool}[kind]
    if not isinstance(value, python_type) or (kind == "integer" and isinstance(value, bool)):
        errors.append(f"{path}: expected {kind}")
        return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']}")
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{path}: must be >= {schema['minimum']}")
    if kind == "array":
        for i, item in enumerate(value):
            _check(item, schema["items"], f"{path}[{i}]", errors)
    if kind == "object":
        for key in schema["required"]:
            if key not in value:
                errors.append(f"{path}.{key}: required")
        for key, item in value.items():
            if key in schema["properties"]:
                _check(item, schema["properties"][key], f"{path}.{key}", errors)
            else:
                errors.append(f"{path}.{key}: not allowed")


def validate(args, *, empty_ok: bool = False) -> list[str]:
    """`empty_ok`: the task says an empty string is the answer to give in some
    case (2.7 #103). What the model is shown is the same either way."""
    errors: list[str] = []
    _check(args, PARAMETERS, "final_answer", errors)
    if not errors and not empty_ok and not args["answer"].strip():
        errors.append("final_answer.answer: must not be empty")
    return errors


def scoring_view(args: dict) -> dict:
    """What blind judging and formal submission may see: no cleaning diagnostics."""
    return {k: v for k, v in args.items() if k != "cleaning_decision"}
