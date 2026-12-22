"""Model configuration by role (react, guardrail, ...). One file, recorded in
the run header. A role names the environment variable that holds its key; the
key itself is never in the file, the header or a log."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .budget import Prices
from .llm import ChatClient


@dataclass(frozen=True)
class Role:
    model: str
    base_url: str
    key_variable: str
    sampling_params: dict
    max_output_tokens: int
    prices: Prices  # USD per million tokens


def load(path) -> dict[str, Role]:
    """A wrong or missing field fails here, before anything is sent."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: Role(**{**entry, "prices": Prices(**entry["prices"])})
            for name, entry in data["roles"].items()}


def record(roles: dict[str, Role]) -> dict:
    return {name: {**asdict(role), "prices": role.prices.record()} for name, role in roles.items()}


def client(role: Role, environ, *, timeout_s: float, max_attempts: int = 3,
           retry_wait_s: float = 5) -> ChatClient:
    key = environ.get(role.key_variable)
    if not key:
        raise RuntimeError(f"{role.key_variable} is not set")
    # one attempt means exactly one request; otherwise a busy or unreachable
    # service is waited for (5 s doubling to 60, about a quarter of an hour in all)
    return ChatClient(role.base_url, key, timeout_s=timeout_s, max_attempts=max_attempts,
                      retry_wait_s=retry_wait_s, busy_retries=20 if max_attempts > 1 else 0)
