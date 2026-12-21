"""Full trajectory storage.

`messages.jsonl` holds exactly what was sent to the model, in order, so the
request of any step can be rebuilt and checked against its stored hash (the
step-10 branch forks after step 9). Full tool outputs are audit files; the model
only ever sees the truncated view.
"""
from __future__ import annotations

import json
from pathlib import Path

from .canon import canonical_json, sha256_json, sha256_text


class TraceError(Exception):
    pass


class Trace:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "outputs").mkdir()
        self.messages: list[dict] = []

    def _append(self, name: str, record) -> None:
        with (self.directory / name).open("a", encoding="utf-8") as f:
            f.write(canonical_json(record) + "\n")

    def add_message(self, message: dict) -> None:
        message = json.loads(canonical_json(message))  # detach, and JSON-safe
        self.messages.append(message)
        self._append("messages.jsonl", message)

    def add_step(self, record: dict) -> None:
        self._append("steps.jsonl", record)

    def write_json(self, name: str, value) -> None:
        (self.directory / name).write_text(canonical_json(value), encoding="utf-8")

    def model_view(self, name: str, output: str, limit_chars: int) -> tuple[str, dict]:
        """Store the full output; return what the model sees. Head only."""
        (self.directory / "outputs" / f"{name}.txt").write_text(output, encoding="utf-8",
                                                                errors="backslashreplace")
        info = {"file": f"outputs/{name}.txt", "chars": len(output),
                "sha256": sha256_text(output.encode("utf-8", "backslashreplace").decode()),
                "truncated": len(output) > limit_chars,
                "shown_chars": min(len(output), limit_chars)}
        if not info["truncated"]:
            return output, info
        return (output[:limit_chars]
                + f"\n[output truncated: {limit_chars} of {len(output)} characters shown]"), info


def _lines(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def steps(directory) -> list[dict]:
    return _lines(Path(directory) / "steps.jsonl")


def restore_request(directory, step: int) -> dict:
    """The request body sent at `step`, verified against its hash."""
    record = steps(directory)[step - 1]
    messages = _lines(Path(directory) / "messages.jsonl")[:record["messages_in_request"]]
    request = {**record["request_without_messages"], "messages": messages}
    if sha256_json(request) != record["request_sha256"]:
        raise TraceError(f"step {step}: rebuilt request does not match its hash")
    return request


def context_after(directory, step: int) -> tuple[list[dict], dict]:
    """Messages and budget counters at the end of `step` (where a branch forks)."""
    record = steps(directory)[step - 1]
    messages = _lines(Path(directory) / "messages.jsonl")[:record["messages_after_step"]]
    return messages, record["budget_after"]
