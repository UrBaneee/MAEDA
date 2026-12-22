"""
Token-usage and cost tracking per agent per call.
Supports OpenAI and Anthropic pricing models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ─── Pricing tables (USD per 1 000 tokens) ────────────────────────────────────
# Verified against https://developers.openai.com/api/docs/pricing and
# https://claude.com/pricing as of 2026-07-29. Provider prices change
# without notice — re-check both pages before trusting this table again.

_PRICING: dict[str, dict[str, float]] = {
    # OpenAI — current generation
    "gpt-5.6-sol":             {"input": 0.005,   "output": 0.03},
    "gpt-5.6-terra":           {"input": 0.0025,  "output": 0.015},
    "gpt-5.6-luna":            {"input": 0.001,   "output": 0.006},
    "gpt-5.4-mini":            {"input": 0.00075, "output": 0.0045},
    # GLM-5.3-Flash via DMXAPI: 0.632 / 2.212 CNY per million tokens at 7.2 CNY per USD.
    "glm-5.3-flash": {"input": 0.0000878, "output": 0.000307},
    "claude-haiku-5-5": {"input": 0.0001, "output": 0.0005},
    # OpenAI — still callable, prices current as of the date above
    "gpt-4o":                  {"input": 0.0025,  "output": 0.01},
    "gpt-4o-mini":             {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo":             {"input": 0.01,    "output": 0.03},
    # Anthropic — current generation
    "claude-opus-5":           {"input": 0.005,   "output": 0.025},
    # Introductory pricing through 2026-08-31; reverts to 0.003/0.015 after.
    "claude-sonnet-5":         {"input": 0.002,   "output": 0.01},
    "claude-fable-5":          {"input": 0.01,    "output": 0.05},
    "claude-haiku-4-5-20251001":  {"input": 0.001,   "output": 0.005},
    # Anthropic — still callable, dated-snapshot pricing doesn't change
    "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
    "claude-3-haiku-20240307":    {"input": 0.00025, "output": 0.00125},
    "claude-opus-4-6":            {"input": 0.015,   "output": 0.075},
    "claude-sonnet-4-6":          {"input": 0.003,   "output": 0.015},
}
# Fallback for an unrecognized model name — deliberately pinned to the
# current top-tier rate (gpt-5.6-sol) so an unmatched model overcounts
# cost rather than undercounts it silently.
_DEFAULT_PRICING = {"input": 0.005, "output": 0.03}


def _price_for(model: str) -> dict[str, float]:
    """
    Match model name -> pricing tier by substring, longest key first.

    Shortest-first (dict insertion order) silently mispriced every
    gpt-4o-mini call at gpt-4o's rate: "gpt-4o" is a substring of
    "gpt-4o-mini", so the "gpt-4o" entry matched (and returned) before the
    loop ever reached the correct "gpt-4o-mini" key -- a 33x overcount on
    the model this project uses by default. Checking longest keys first
    means a more specific name always wins over a shorter one it contains.
    """
    model_lower = model.lower()
    for key in sorted(_PRICING, key=len, reverse=True):
        if key in model_lower:
            return _PRICING[key]
    return _DEFAULT_PRICING


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class CallRecord:
    agent_name: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    call_label: str = ""    # e.g., "parse_intent", "plan_analysis"

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class AgentUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def add(self, record: CallRecord) -> None:
        self.input_tokens += record.input_tokens
        self.output_tokens += record.output_tokens
        self.cost_usd += record.cost_usd
        self.calls += 1

    def to_dict(self) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "calls": self.calls,
        }


@dataclass
class CostTracker:
    """
    Tracks token usage and cost across all agents in a session.

    Usage (in an agent node):
        tracker = CostTracker()
        record = tracker.record(
            agent_name="intent_parser",
            model="gpt-4o-mini",
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )
        state["token_usage"] = tracker.to_state_dict()
    """
    max_cost_usd: float = 1.0
    _per_agent: dict[str, AgentUsage] = field(default_factory=dict, repr=False)
    _call_log: list[CallRecord] = field(default_factory=list, repr=False)

    def record(
        self,
        agent_name: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        call_label: str = "",
    ) -> CallRecord:
        """Record one LLM call. Raises BudgetExceededError if over limit."""
        pricing = _price_for(model)
        cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1000

        rec = CallRecord(
            agent_name=agent_name,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            call_label=call_label,
        )
        self._call_log.append(rec)
        if agent_name not in self._per_agent:
            self._per_agent[agent_name] = AgentUsage()
        self._per_agent[agent_name].add(rec)

        if self.total_cost > self.max_cost_usd:
            raise BudgetExceededError(
                f"Session cost ${self.total_cost:.4f} exceeds limit ${self.max_cost_usd:.4f}"
            )
        return rec

    @property
    def total_cost(self) -> float:
        return sum(a.cost_usd for a in self._per_agent.values())

    @property
    def total_tokens(self) -> int:
        return sum(a.input_tokens + a.output_tokens for a in self._per_agent.values())

    def to_state_dict(self) -> dict:
        """Return a dict suitable for MAEDAState["token_usage"]."""
        return {
            agent: usage.to_dict()
            for agent, usage in self._per_agent.items()
        }

    @classmethod
    def from_state_dict(cls, data: Optional[dict], max_cost_usd: float = 1.0) -> "CostTracker":
        """
        Rehydrate a tracker's running totals from state["token_usage"].

        Agents are long-lived module-level singletons (src/graph/nodes.py),
        reused across every query in the process and, in a multi-user
        deployment, across every concurrent session. A CostTracker kept as
        a persistent attribute on such an agent accumulates forever across
        all of that -- one query's (or one user's) cost silently leaks into
        another's reported token_usage and budget check. Rebuilding a
        tracker from state on every call keeps the running total scoped to
        exactly the request that owns this `state` object, which is
        already unique per call (see initial_state()).
        """
        tracker = cls(max_cost_usd=max_cost_usd)
        for agent_name, usage in (data or {}).items():
            tracker._per_agent[agent_name] = AgentUsage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cost_usd=usage.get("cost_usd", 0.0),
                calls=usage.get("calls", 0),
            )
        return tracker

    def summary(self) -> dict:
        return {
            "total_cost_usd": round(self.total_cost, 6),
            "total_tokens": self.total_tokens,
            "per_agent": self.to_state_dict(),
        }


class BudgetExceededError(RuntimeError):
    """Raised when session cost exceeds the configured maximum."""
