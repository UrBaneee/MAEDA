"""Tool error -> what happens to the run.

Every error code is registered. An unregistered code raises, so it cannot drift
silently into any terminal state. Zero retrieval hits are not an error: the call
succeeds with an empty result, which is not evidence that nothing is recorded.
"""
from __future__ import annotations

from . import shared_names as names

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
    # Data Cleaner (names not frozen). A planning failure keeps the committed
    # version, in strict mode too; no rule-planner fallback.
    names.ERR_PLANNING_FAILED: RECOVERABLE,
    names.ERR_RUN_IN_PROGRESS: RECOVERABLE,
    names.ERR_RUN_INCOMPLETE: RECOVERABLE,
    names.ERR_RUN_ID_IN_USE: MCP,
    names.ERR_PATH_NOT_ALLOWED: MCP,
    names.ERR_INVALID_CONSTRAINTS: MCP,  # MAEDA validates first, so this is a defect
    names.ERR_PERMISSION_VIOLATION: MCP,
    "contract_violation": MCP,
    "connection": MCP,
}


class UnregisteredToolError(KeyError):
    pass


def classify(code: str) -> str:
    try:
        return _TABLE[code]
    except KeyError:
        raise UnregisteredToolError(code) from None
