"""The 10-step branch (2.6 (j)), made from a finished 20-step trace.

Fork at the end of step 9. A run that had already ended is taken over as it is.
Every other run gets one forced `final_answer` under the 10-step policy. The
main run's step 10 is reused only if it sent exactly the forced request. Budget,
guardrail and result are settled per branch; `new_spend_usd` is what the branch
itself cost on top of the main run.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import citations, final_answer
from .budget import Budget, Limits, Prices
from .canon import canonical_json, sha256_json
from .protocol import RunProtocol
from .trace import Trace, context_after, steps

_RESERVED = ("model", "messages", "tools", "tool_choice", "parallel_tool_calls")


class _Replay:
    """Returns the reply the main run already paid for."""

    def __init__(self, record: dict, message: dict):
        self.response = {"message": message, "usage": record.get("usage"),
                         "model": record.get("response_model"),
                         "finish_reason": record.get("finish_reason"),
                         "failed_attempts": record.get("failed_attempts"),
                         "attempts": record.get("attempts")}

    def complete(self, request):
        return self.response


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fork(main_dir, out_dir, client, *, at: int = 10, guardrail=None) -> dict:
    main_dir, out_dir = Path(main_dir), Path(out_dir)
    header = _read(main_dir / "header.json")
    if header["limits"]["max_steps"] <= at:
        raise ValueError("the main run must have a longer step limit than the branch")
    out_dir.mkdir(parents=True, exist_ok=False)
    scoring = _read(main_dir / "scoring.json")
    trace_dir = main_dir / "trace"
    records = steps(trace_dir) if (trace_dir / "steps.jsonl").exists() else []

    final_answers = None
    cleaning_arm_invalid = scoring.get("cleaning_arm_invalid", False)
    if len(records) >= at:  # as of the fork, not as the longer run ended
        notes = [r["first_call"] for r in records[:at - 1] if "first_call" in r]
        cleaning_arm_invalid = bool(notes) and not any(n["obtained"] for n in notes)
    if len(records) < at:  # ended within the first at-1 steps
        source, spend = "main_run_had_ended", 0.0
        terminal, answer = scoring["terminal"], scoring["answer"]
    else:
        source, spend, terminal, answer, final_answers = _forced_step(
            header, trace_dir, records, out_dir / "trace", client, at, guardrail)

    result = {**{k: scoring[k] for k in
                 ("run_uid", "benchmark", "question_id", "trial", "arm")},
              "step_branch": at, "source": source, "new_spend_usd": spend,
              "terminal": terminal, "answer": answer, "final_answers": final_answers,
              "cleaning_arm_invalid": cleaning_arm_invalid}
    (out_dir / "scoring.json").write_text(canonical_json(result), encoding="utf-8")
    return result


def _forced_step(header, main_trace, records, directory, client, at, guardrail):
    messages, counters = context_after(main_trace, at - 1)
    prior = records[:at - 1]
    budget = Budget(Limits(**{**header["limits"], "max_steps": at}), Prices(**header["prices"]))
    for key, value in counters.items():
        setattr(budget, key, value)
    params = {k: v for k, v in prior[0]["request_without_messages"].items()
              if k not in _RESERVED}
    trace = Trace(directory)
    if (main_trace / "given_documents.json").exists():  # what its guard counts as read
        shutil.copyfile(main_trace / "given_documents.json", directory / "given_documents.json")
    for record in prior:  # so that any step of the branch can be rebuilt
        trace.add_step(record)
        for ran in record.get("tool_runs") or []:
            shutil.copyfile(main_trace / ran["output"]["file"], directory / ran["output"]["file"])
    run = RunProtocol(model=header["model"], sampling_params=params, tools=[], handlers={},
                      budget=budget, trace=trace, initial_messages=messages,
                      output_limit_chars=1,
                      empty_answer_ok=header.get("empty_answer_ok", False))
    run.guardrail_rounds = [r["guardrail"] for r in prior if "guardrail" in r]
    if run.guardrail_rounds:
        run.guardrail_status = run.guardrail_rounds[-1]["status"]
        run.rejected_draft = run.guardrail_status == "fail"

    main_step = records[at - 1]
    reuse = ("model_error" not in main_step
             and sha256_json(run.request(True)) == main_step["request_sha256"])
    if reuse and "guardrail" in main_step:  # the same answer keeps its verdict
        verdict = main_step["guardrail"]
        run.guardrail = lambda args: (verdict["status"], verdict["reasons"])
    elif hasattr(guardrail, "bound"):
        run.guardrail = guardrail.bound(trace, budget)
    else:
        run.guardrail = guardrail
    if reuse:
        every, _ = context_after(main_trace, at)
        client = _Replay(main_step, every[len(messages)])
    cost_before = budget.cost_usd
    run.step(client)
    if run.answer is not None:
        trace.write_json("citations.json", citations.check(directory, run.answer))
    answer = None if run.answer is None else final_answer.scoring_view(run.answer)
    return ("main_run_step_reused" if reuse else "forced_call",
            0.0 if reuse else budget.cost_usd - cost_before,
            run.terminal.as_dict(), answer, run.final_answers)
