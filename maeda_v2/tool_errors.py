"""Tool error -> what happens to the run.

Every error code is registered. An unregistered code raises, so it cannot drift
silently into any terminal state. Zero retrieval hits are not an error: the call
succeeds with an empty result, which is not evidence that nothing is recorded.
"""
from __future__ import annotations

import re

from . import shared_names as names

# FastMCP prepends this to the text of an error raised inside a tool.
_PREFIX = r"^(?:Error executing tool [\w.]+: )?"
_CODE = re.compile(_PREFIX + r"([A-Z][A-Z0-9_]*): ")
_VALIDATION = re.compile(_PREFIX + r"\d+ validation errors? for ")

# Back to the agent; the step counts.
CORRECTABLE = "agent_correctable"
RECOVERABLE = "recoverable"
# End the run.
ENVIRONMENT = "environment"
MCP = "mcp"

_TABLE = {
    "unknown_tool": CORRECTABLE,
    "invalid_arguments": CORRECTABLE,
    "multiple_tool_calls": CORRECTABLE,
    "resource_denied": CORRECTABLE,
    "code_error": CORRECTABLE,
    "sandbox_timeout": RECOVERABLE,
    "sandbox_oom": RECOVERABLE,
    "sandbox_crashed": RECOVERABLE,
    "sandbox_unavailable": ENVIRONMENT,
    # rag
    "INVALID_FILTER": CORRECTABLE,
    "RETRIEVAL_TIMEOUT": RECOVERABLE,
    "EMBEDDING_PROVIDER_UNAVAILABLE": RECOVERABLE,
    "RERANKER_UNAVAILABLE": RECOVERABLE,
    "RETRIEVAL_INTERNAL_ERROR": RECOVERABLE,
    "INDEX_NOT_FOUND": ENVIRONMENT,
    "INDEX_CONFIG_MISMATCH": ENVIRONMENT,
    "INVALID_COLLECTION": ENVIRONMENT,
    # Data Cleaner (appendix V.1). A planning failure keeps the committed
    # version, in strict mode too; no rule-planner fallback.
    names.ERR_PLANNING_FAILED: RECOVERABLE,
    names.ERR_RUN_IN_PROGRESS: RECOVERABLE,
    names.ERR_RUN_INCOMPLETE: RECOVERABLE,
    names.ERR_RUN_ID_IN_USE: MCP,
    names.ERR_PATH_NOT_ALLOWED: MCP,
    names.ERR_INVALID_CONSTRAINTS: MCP,  # MAEDA validates first, so this is a defect
    names.ERR_PERMISSION_VIOLATION: MCP,
    "uncoded_tool_error": MCP,
    "contract_violation": MCP,
    # ours: the call ended without a new version; the run goes on
    "cleaner_error": RECOVERABLE,
    "cleaning_not_adopted": RECOVERABLE,
    "cleaning_outcome_unknown": RECOVERABLE,
    "connection": MCP,
}


class UnregisteredToolError(KeyError):
    pass


def classify(code: str) -> str:
    try:
        return _TABLE[code]
    except KeyError:
        raise UnregisteredToolError(code) from None


def code_from_error_text(text: str) -> str:
    """The code in a tool's error text.

    Matched only at the start (after FastMCP's prefix), so text echoed from the
    input cannot pose as a code. Rejected arguments carry no code.
    """
    found = _CODE.match(text)
    if found:
        return found.group(1)
    return "invalid_arguments" if _VALIDATION.match(text) else "uncoded_tool_error"
