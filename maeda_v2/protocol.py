"""One step = one model reply.

Several calls in one reply run in order within that step only if all of them are
read-only (handoff 2.7 #42); `final_answer` is then not accepted among them.
In the forced step the first `final_answer` with valid arguments is taken.
With `first_tool` (force_on) the first request lists only that tool.

This module owns step counting, the budget, tool dispatch and how a run ends.
The ReAct loop, prompts, real tools and the model client are T2: a caller does
`while run.terminal is None: run.step(client)`.

`client.complete(request)` returns `{message, usage, model, finish_reason,
failed_attempts?, attempts?}` or raises `ModelCallError`. `attempts` (seconds,
connected, error of each) is only copied into the step record.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from . import final_answer, guardrail_status, terminal, tool_errors, waiting
from .budget import Budget, provider_cny
from .canon import canonical_json, sha256_json
from .registry import ManifestError, ResourceDenied
from .sandbox.runner import SandboxUnavailable
from .trace import Trace


# Tools that change nothing a later call of the same reply could depend on.
BATCHABLE = frozenset({"python", "read_document", "search_documents", "read_chunks"})


FIRST_TOOL_REQUESTS = 3


class ModelCallError(Exception):
    def __init__(self, message: str, attempts: list | None = None):
        super().__init__(message)
        # One usage (or None) per attempt that may have been billed; [] means the
        # provider rejected every attempt, so nothing was billed.
        self.attempts = [None] if attempts is None else attempts


@dataclass
class ToolOutcome:
    content: str
    error_code: str | None = None
    kernel_rebuilt: bool = False
    record: dict = field(default_factory=dict)  # versions_loaded, call ids, ...
    output_limit: int | None = None  # overrides the run's limit for this output
    failure: str = ""  # shown after a truncated output, so that the cut cannot hide it


class RunProtocol:
    def __init__(self, *, model: str, sampling_params: dict, tools: list[dict],
                 handlers: dict[str, Callable[[dict], ToolOutcome]], budget: Budget,
                 trace: Trace, initial_messages: list[dict], output_limit_chars: int,
                 guardrail: Callable[[dict], tuple[str, list[str]]] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 first_tool: str | None = None, empty_answer_ok: bool = False):
        self.empty_answer_ok = empty_answer_ok
        self.model, self.params = model, dict(sampling_params)
        reserved = {"model", "messages", "tools", "tool_choice", "parallel_tool_calls"}
        if reserved & set(self.params):
            raise ValueError(f"sampling params may not set {reserved & set(self.params)}")
        self.tools = {t["function"]["name"]: t for t in tools}
        self.tools[final_answer.TOOL_NAME] = final_answer.TOOL_SCHEMA
        if first_tool is not None and first_tool not in self.tools:
            raise ValueError(f"first tool {first_tool!r} is not one of the tools")
        self.first_tool, self.first_attempts, self.first_done = first_tool, 0, False
        self.handlers, self.budget, self.trace = handlers, budget, trace
        self.guardrail, self.output_limit = guardrail, output_limit_chars
        self.clock, self.started = clock, clock()
        self.waited_before = waiting.total()
        for message in initial_messages:
            trace.add_message(message)
        self.terminal: terminal.Terminal | None = None
        self.answer: dict | None = None
        self.guardrail_status: str | None = None
        self.guardrail_rounds: list[dict] = []
        self.rejected_draft = False
        self.final_answers: dict | None = None  # what the forced step sent

    @property
    def cleaning_arm_invalid(self) -> bool:
        """force_on ran without its first call. The result is kept and marked."""
        return self.first_tool is not None and not self.first_done

    def _asking_first(self) -> bool:
        return self.cleaning_arm_invalid and self.first_attempts < FIRST_TOOL_REQUESTS

    def _finish(self, **kw) -> None:
        self.terminal = terminal.resolve(rejected_draft=self.rejected_draft, **kw)
        self.trace.write_json("result.json", {
            "terminal": self.terminal.as_dict(), "answer": self.answer,
            "guardrail_status": self.guardrail_status,
            "guardrail_rounds": self.guardrail_rounds, "final_answers": self.final_answers,
            "cleaning_arm_invalid": self.cleaning_arm_invalid,
            "budget": self.budget.snapshot(), "charges": self.budget.charges})

    def request(self, forced: bool) -> dict:
        if forced:
            names = [final_answer.TOOL_NAME]
        else:  # the single tool is listed, not named in tool_choice
            names = [self.first_tool] if self._asking_first() else list(self.tools)
        choice = ({"type": "function", "function": {"name": final_answer.TOOL_NAME}}
                  if forced else "auto")
        return {**self.params, "model": self.model, "messages": list(self.trace.messages),
                "tools": [self.tools[n] for n in names], "tool_choice": choice,
                "parallel_tool_calls": False}

    def step(self, client) -> None:
        if self.terminal is not None:
            raise RuntimeError("the run has ended")
        waited = waiting.total() - self.waited_before
        if self.clock() - self.started - waited > self.budget.limits.wall_clock_guard_s:
            return self._finish(environment="wall_clock_guard")
        limit = self.budget.exhausted()
        if limit:
            return self._finish(limit=limit)
        forced = self.budget.must_force_final()
        request = self.request(forced)
        chars = len(canonical_json(request))
        record = {
            "step": self.budget.steps + 1, "forced_final": forced,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_sha256": sha256_json(request),
            "request_without_messages": {k: v for k, v in request.items() if k != "messages"},
            "messages_in_request": len(request["messages"]),
            "budget_before": self.budget.snapshot(),
        }
        try:
            response = client.complete(json.loads(canonical_json(request)))
        except ModelCallError as exc:
            for usage in exc.attempts:
                self.budget.charge(usage, chars)
            self.trace.add_step({**record, "model_error": str(exc)[:500],
                                 "attempts": getattr(exc, "log", None),
                                 "messages_after_step": len(self.trace.messages),
                                 "budget_after": self.budget.snapshot()})
            return self._finish(environment="model_call_failed")
        record["failed_attempts"] = response.get("failed_attempts") or []
        record["attempts"] = response.get("attempts")
        for usage in record["failed_attempts"]:
            self.budget.charge(usage, chars)
        charged = self.budget.charge(response.get("usage"), chars)
        record["cost"] = {"ours_usd": charged["cost_usd"],
                          "provider_cny": provider_cny(response.get("usage"))}
        self.budget.steps += 1
        message = response["message"]
        self.trace.add_message(message)  # verbatim, reasoning content included
        record.update(response_model=response.get("model"), usage=response.get("usage"),
                      finish_reason=response.get("finish_reason"))
        calls = message.get("tool_calls") or []
        end = (self._cut_off(calls, record) if response.get("finish_reason") == "length"
               else self._dispatch(calls, forced, record))
        record.update(messages_after_step=len(self.trace.messages),
                      budget_after=self.budget.snapshot())
        self.trace.add_step(record)
        if end is None:
            limit = self.budget.exhausted()
            end = {"limit": limit} if limit else None
        if end is not None:
            self._finish(**end)

    def _judge(self, args: dict) -> tuple[str, list[str]]:
        """A guardrail that errors leaves the answer unverified; it still ships."""
        if self.guardrail is None:
            return guardrail_status.UNVERIFIED, ["no guardrail configured"]
        try:
            return self.guardrail(args)
        except Exception as exc:  # noqa: BLE001
            return guardrail_status.UNVERIFIED, [f"guardrail error: {type(exc).__name__}"]

    def _reply(self, call: dict, content: str) -> None:
        self.trace.add_message({"role": "tool", "tool_call_id": call.get("id"),
                                "content": content})

    def _error(self, call: dict, code: str, detail: str, record: dict) -> None:
        record.setdefault("tool_errors", []).append(code)
        self._reply(call, f"Error ({code}): {detail}")

    def _cut_off(self, calls: list, record: dict) -> None:
        """A reply the service says it cut off at the output limit: none of its
        calls is run or accepted, however complete it looks (2.7 #104). The step
        and its cost count as usual."""
        record["tool_calls"], record["cut_off"] = calls, True
        said = ("your reply was cut off at the output limit, so nothing in it was run "
                "or accepted. Send it again in full, shorter if you can.")
        for call in calls:
            self._reply(call, "Error: " + said)
        if not calls:
            record["no_tool_call"] = True
            self.trace.add_message({"role": "user", "content": said.capitalize()})

    def _dispatch(self, calls: list, forced: bool, record: dict) -> dict | None:
        """Returns the keyword arguments of `_finish`, or None to continue."""
        record["tool_calls"] = calls
        if not forced and self._asking_first():
            return self._first(calls, record)
        if not calls:
            record["no_tool_call"] = True
            self.trace.add_message({"role": "user", "content":
                                    "Please continue using the tools. Call "
                                    "final_answer when you are done."})
            return None
        if forced:
            return self._forced(calls, record)
        if len(calls) > 1:
            return self._batch(calls, record)
        return self._one(calls[0], False, record)

    def _first(self, calls: list, record: dict) -> dict | None:
        """Only the first call of the listed tool runs. It counts once it ran
        with arguments the tool accepted, whatever came of it."""
        self.first_attempts += 1
        targets = [c for c in calls
                   if (c.get("function") or {}).get("name") == self.first_tool]
        record["first_call"] = note = {"tool": self.first_tool, "attempt": self.first_attempts,
                                       "calls": len(targets), "obtained": False}
        for call in calls:
            if targets and call is targets[0]:
                continue
            if call in targets:
                self._reply(call, f"Not executed: only the first {self.first_tool} call is run.")
            else:
                self._error(call, "unknown_tool", "not available now", record)
        if not calls:
            record["no_tool_call"] = True
            self.trace.add_message({"role": "user", "content": f"Call {self.first_tool}."})
        if not targets:
            return None
        end = self._one(targets[0], False, record)
        runs = record.get("tool_runs")
        note["obtained"] = self.first_done = bool(runs) and runs[0]["error_code"] != "invalid_arguments"
        return end

    def _forced(self, calls: list, record: dict) -> dict | None:
        """Nothing but an answer counts now. Of several, the first one in output
        order with valid arguments is taken, never chosen by what it says."""
        finals, valid = [], []
        for call in calls:
            if (call.get("function") or {}).get("name") != final_answer.TOOL_NAME:
                continue
            finals.append(call)
            try:
                args = json.loads(call["function"].get("arguments") or "")
                split, _, problem = final_answer.unglue(args)
                if isinstance(args, dict) and not problem and not final_answer.validate(
                        split, empty_ok=self.empty_answer_ok):
                    valid.append((call, args, split["answer"].strip()))
            except ValueError:
                pass
        record["final_answers"] = self.final_answers = {
            "calls": len(finals), "valid": len(valid),
            "differ": len({text for _, _, text in valid}) > 1}
        if not valid:  # each call gets its own error
            end = None
            for call in calls:
                end = self._one(call, True, record) or end
            return end
        chosen, args, _ = valid[0]
        for call in calls:
            if call is not chosen:
                self._reply(call, "Not executed.")
        return self._final(chosen, args, True, record)

    def _batch(self, calls: list, record: dict) -> dict | None:
        names = [(c.get("function") or {}).get("name") for c in calls]
        alone = [n for n in names
                 if n in self.tools and n != final_answer.TOOL_NAME and n not in BATCHABLE]
        if alone:  # reject the whole batch; execute nothing
            for call in calls:
                self._error(call, "multiple_tool_calls",
                            f"{alone[0]} must be the only call in its reply; "
                            "none of them was executed", record)
            return None
        for call, name in zip(calls, names):
            if name == final_answer.TOOL_NAME:  # written before its results were seen
                self._error(call, "final_answer_in_batch",
                            "not accepted: send final_answer on its own, after seeing the results",
                            record)
                continue
            end = self._one(call, False, record)
            if end is not None:
                return end
        return None

    def _one(self, call: dict, forced: bool, record: dict) -> dict | None:
        name = (call.get("function") or {}).get("name")
        if name not in self.tools or (forced and name != final_answer.TOOL_NAME):
            self._error(call, "unknown_tool", f"{str(name)[:80]!r} is not available now", record)
            return None
        try:
            args = json.loads(call["function"].get("arguments") or "")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as exc:
            self._error(call, "invalid_arguments", str(exc)[:200], record)
            return None
        if name == final_answer.TOOL_NAME:
            return self._final(call, args, forced, record)
        return self._tool(call, name, args, record)

    def _tool(self, call, name, args, record) -> dict | None:
        started = time.monotonic()
        try:
            try:
                outcome = self.handlers[name](args)
            except ResourceDenied as exc:
                outcome = ToolOutcome(f"Error (resource_denied): {exc}",
                                      error_code="resource_denied")
            category = None
            if outcome.error_code is not None:
                category = tool_errors.classify(outcome.error_code)
        except tool_errors.UnregisteredToolError as exc:
            record["unregistered_error_code"] = str(exc.args[0])
            return {"pipeline": f"unregistered_tool_error:{exc.args[0]}"}
        except (SandboxUnavailable, ManifestError) as exc:
            record["tool_exception"] = f"{type(exc).__name__}: {exc}"[:500]
            code = ("sandbox_unavailable" if isinstance(exc, SandboxUnavailable)
                    else "input_changed")
            return {"environment": code}
        except Exception as exc:  # noqa: BLE001 - a defect in a tool ends the run
            record["tool_exception"] = f"{type(exc).__name__}: {exc}"[:500]
            return {"pipeline": f"tool_exception:{type(exc).__name__}"}
        seconds = round(time.monotonic() - started, 3)
        runs = record.setdefault("tool_runs", [])
        label = f"step_{record['step']:02d}" + (f"_{len(runs) + 1}" if runs else "")
        view, info = self.trace.model_view(label, outcome.content,
                                           outcome.output_limit or self.output_limit)
        if info["truncated"] and outcome.failure:
            view = f"{view}\n{outcome.failure}"
        runs.append({"call_index": record["tool_calls"].index(call), "tool": name,
                     "output": info, "tool_record": outcome.record,
                     "error_code": outcome.error_code, "seconds": seconds})
        self._reply(call, f"[step {record['step']}]\n{view}")  # the number to cite
        if outcome.kernel_rebuilt:
            self.budget.kernel_rebuilds += 1
        if category == tool_errors.ENVIRONMENT:
            return {"environment": outcome.error_code}
        if category == tool_errors.MCP:
            return {"mcp": outcome.error_code}
        return None

    def _final(self, call, args, forced, record) -> dict | None:
        if self.budget.over_hard_limit():
            self._reply(call, "Not accepted: the budget is used up.")
            return {"limit": terminal.TOKEN_OR_COST_LIMIT}
        args, split, problem = final_answer.unglue(args)  # the trace keeps the raw call
        if split:
            record["answer_split"] = split
        errors = final_answer.validate(args, empty_ok=self.empty_answer_ok)
        if problem:
            errors = [problem, *errors]
        if errors:
            self._error(call, "invalid_arguments", "; ".join(errors)[:500], record)
            return None
        status, reasons = self._judge(args)
        round_ = {"step": record["step"], "status": status, "reasons": reasons}
        self.guardrail_rounds.append(round_)
        record["guardrail"] = round_
        self.guardrail_status = status
        if status != guardrail_status.FAIL:
            self.answer, self.rejected_draft = args, False
            self._reply(call, "Answer recorded.")
            return {"accepted": True}
        self.rejected_draft = True
        self._reply(call, "Not accepted by the checks: " + "; ".join(reasons))
        failures = sum(r["status"] == guardrail_status.FAIL for r in self.guardrail_rounds)
        room = (not forced and failures <= self.budget.limits.max_guardrail_retries
                and self.budget.exhausted() is None)
        return None if room else {}
