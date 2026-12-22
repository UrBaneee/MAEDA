"""Step, token and cost budget. Wall clock is only a hang guard.

Only `max_steps` has a decided value (20, 2.7 / proposal 17.4.2). Every other
limit is a required argument; T3a sets the numbers.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import terminal


@dataclass(frozen=True)
class Prices:
    """USD per million tokens."""
    input: float
    cached_input: float
    output: float


@dataclass(frozen=True)
class Limits:
    max_tokens: int
    max_cost_usd: float
    final_reserve_tokens: int
    final_reserve_usd: float
    max_output_tokens: int
    wall_clock_guard_s: float
    max_steps: int = 20
    max_kernel_rebuilds: int = 2
    max_guardrail_retries: int = 1


@dataclass
class Budget:
    limits: Limits
    prices: Prices
    steps: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    estimated_calls: int = 0
    kernel_rebuilds: int = 0
    last_prompt_tokens: int = 0
    charges: list = field(default_factory=list)

    def charge(self, usage: dict | None, request_chars: int, source: str = "model") -> dict:
        """Charge one request. Missing usage is estimated high, never zero."""
        usage = usage or {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        estimated = prompt is None or completion is None
        if prompt is None:
            prompt = request_chars // 2 + 1
        if completion is None:
            completion = self.limits.max_output_tokens
        cached = min(usage.get("cached_prompt_tokens") or 0, prompt)
        cost = ((prompt - cached) * self.prices.input + cached * self.prices.cached_input
                + completion * self.prices.output) / 1e6
        self.prompt_tokens += prompt
        self.cached_prompt_tokens += cached
        self.completion_tokens += completion
        self.cost_usd += cost
        self.estimated_calls += estimated
        self.last_prompt_tokens = prompt
        entry = {"source": source, "prompt_tokens": prompt, "cached_prompt_tokens": cached,
                 "completion_tokens": completion, "cost_usd": cost, "estimated": estimated}
        self.charges.append(entry)
        return entry

    def charge_external(self, prompt: int, cached: int, completion: int, prices: Prices,
                        *, estimated: bool, source: str) -> dict:
        """A model call another service made for this run, at its own prices. It
        does not change what the next call of the run is expected to cost."""
        cached = min(cached, prompt)
        cost = ((prompt - cached) * prices.input + cached * prices.cached_input
                + completion * prices.output) / 1e6
        self.prompt_tokens += prompt
        self.cached_prompt_tokens += cached
        self.completion_tokens += completion
        self.cost_usd += cost
        self.estimated_calls += estimated
        entry = {"source": source, "prompt_tokens": prompt, "cached_prompt_tokens": cached,
                 "completion_tokens": completion, "cost_usd": cost, "estimated": estimated}
        self.charges.append(entry)
        return entry

    def charge_retrieval(self, embed_tokens: int, rerank_tokens: int, cost_usd: float,
                         *, estimated: bool) -> dict:
        """Embedding and rerank spend: money of the run, not model tokens."""
        self.cost_usd += cost_usd
        self.estimated_calls += estimated
        entry = {"source": "retrieval", "embed_tokens": embed_tokens,
                 "rerank_tokens": rerank_tokens, "cost_usd": cost_usd, "estimated": estimated}
        self.charges.append(entry)
        return entry

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def over_hard_limit(self) -> bool:
        return (self.tokens > self.limits.max_tokens
                or self.cost_usd > self.limits.max_cost_usd)

    def exhausted(self) -> str | None:
        if self.tokens >= self.limits.max_tokens or self.cost_usd >= self.limits.max_cost_usd:
            return terminal.TOKEN_OR_COST_LIMIT
        if self.steps >= self.limits.max_steps:
            return terminal.STEP_LIMIT
        if self.kernel_rebuilds > self.limits.max_kernel_rebuilds:
            return terminal.KERNEL_FAILURES
        return None

    def must_force_final(self) -> bool:
        """True when the next call should be the forced `final_answer`."""
        if self.steps >= self.limits.max_steps - 1:
            return True
        out = self.limits.max_output_tokens
        next_tokens = self.last_prompt_tokens + out
        next_cost = (self.last_prompt_tokens * self.prices.input + out * self.prices.output) / 1e6
        return (self.limits.max_tokens - self.tokens
                < next_tokens + self.limits.final_reserve_tokens
                or self.limits.max_cost_usd - self.cost_usd
                < next_cost + self.limits.final_reserve_usd)

    def snapshot(self) -> dict:
        data = asdict(self)
        data.pop("charges")
        data.pop("limits")
        data.pop("prices")
        return data
