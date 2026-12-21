"""V2 terminal states. Adds `incomplete` to V1's five; V1's module is untouched.

`success` means an answer was delivered, not that it is correct.
`safe_refusal` <=> the last guardrail verdict was `fail` (V1 附录 CU.3, kept).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

TERMINAL_VOCABULARY_VERSION = "2"

SUCCESS = "success"
SAFE_REFUSAL = "safe_refusal"
PIPELINE_ERROR = "pipeline_error"
MCP_ERROR = "mcp_error"
ENVIRONMENT_ERROR = "environment_error"
INCOMPLETE = "incomplete"
TERMINAL_STATES = (SUCCESS, SAFE_REFUSAL, PIPELINE_ERROR, MCP_ERROR, ENVIRONMENT_ERROR,
                   INCOMPLETE)

STEP_LIMIT = "step_limit"
TOKEN_OR_COST_LIMIT = "token_or_cost_limit"
KERNEL_FAILURES = "kernel_failures"
INCOMPLETE_REASONS = (STEP_LIMIT, TOKEN_OR_COST_LIMIT, KERNEL_FAILURES)


@dataclass(frozen=True)
class Terminal:
    state: str
    detail: str | None = None
    had_rejected_draft: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def resolve(*, environment: str | None = None, mcp: str | None = None,
            pipeline: str | None = None, accepted: bool = False,
            limit: str | None = None, rejected_draft: bool = False) -> Terminal:
    """The one place that decides how a run ended.

    `rejected_draft` means the last guardrail verdict on a schema-valid answer
    was `fail` and no later answer replaced it.
    """
    if limit is not None and limit not in INCOMPLETE_REASONS:
        raise ValueError(f"unknown incomplete reason {limit!r}")
    for state, detail in ((ENVIRONMENT_ERROR, environment), (MCP_ERROR, mcp),
                          (PIPELINE_ERROR, pipeline)):
        if detail is not None:
            return Terminal(state, detail, rejected_draft)
    if accepted:
        return Terminal(SUCCESS)
    if rejected_draft:
        detail = "final_refusal" if limit is None else f"retry_interrupted:{limit}"
        return Terminal(SAFE_REFUSAL, detail, True)
    if limit is not None:
        return Terminal(INCOMPLETE, limit)
    raise ValueError("the run has not ended")
