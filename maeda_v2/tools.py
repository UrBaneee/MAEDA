"""The T2 tools: `python` (in the sandbox) and `read_document` (registry)."""
from __future__ import annotations

from .canon import sha256_text
from .protocol import ToolOutcome
from .registry import Registry
from .sandbox.runner import Sandbox

PYTHON = {"type": "function", "function": {
    "name": "python",
    "description": (
        "Run Python 3 in a persistent session for this task, like a notebook: variables are "
        "kept between calls and the value of the last expression is shown. pandas, numpy and "
        "duckdb are installed; there is no network. Data files are read-only under /data and "
        "/tmp is writable. load_version('v0') returns the primary table as a DataFrame "
        "(list_versions() lists the versions); use it, not pd.read_csv, for that table."),
    "parameters": {"type": "object", "additionalProperties": False, "required": ["code"],
                   "properties": {"code": {"type": "string"}}}}}

READ_DOCUMENT = {"type": "function", "function": {
    "name": "read_document",
    "description": "Return the whole text of one document of this task.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["resource_id"],
                   "properties": {"resource_id": {"type": "string"}}}}}


def _only(args: dict, name: str) -> str | None:
    value = args.get(name)
    if set(args) != {name} or not isinstance(value, str) or not value.strip():
        return None
    return value


def _bad_arguments(name: str) -> ToolOutcome:
    return ToolOutcome(f"Error (invalid_arguments): expected exactly one non-empty string, "
                       f"{name!r}", error_code="invalid_arguments")


def python_handler(sandbox: Sandbox):
    def run(args: dict) -> ToolOutcome:
        code = _only(args, "code")
        if code is None:
            return _bad_arguments("code")
        result = sandbox.execute(code)
        record = {"code_sha256": sha256_text(code), "versions_loaded": result.versions_loaded,
                  "paths_opened": result.paths_opened,
                  "paths_incomplete": result.paths_incomplete,
                  "total_bytes": result.total_bytes, "capped": result.capped}
        error = f"sandbox_{result.lost}" if result.lost else (
            "code_error" if result.is_error else None)
        if result.is_error:
            failure = f"[this step failed: {result.error_summary or result.lost or 'error'}]"
        else:
            failure = ("[the output passed the byte limit and the rest was discarded; "
                       "no error was raised]" if result.capped else "")
        return ToolOutcome(result.output or "(no output)", error_code=error,
                           kernel_rebuilt=result.lost is not None, record=record,
                           failure=failure)
    return run


def read_document_handler(registry: Registry, limit_chars: int):
    def read(args: dict) -> ToolOutcome:
        resource_id = _only(args, "resource_id")
        if resource_id is None:
            return _bad_arguments("resource_id")
        return ToolOutcome(registry.read_document(resource_id), output_limit=limit_chars,
                           record={"resource_id": resource_id})
    return read
