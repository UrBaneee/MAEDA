"""The 10-step branch, with the fake client."""
import json
from dataclasses import asdict

import pytest

from maeda_v2 import branch, budget, terminal, trace
from maeda_v2.canon import canonical_json
from maeda_v2.protocol import ModelCallError, RunProtocol, ToolOutcome

from .stub_model import call
from .test_protocol import PY, FakeModel, answer, drive, py


class Never:
    def complete(self, request):
        raise AssertionError("no call expected")


def main_run(tmp_path, model, **limit_overrides):
    values = dict(max_tokens=10_000_000, max_cost_usd=10.0, final_reserve_tokens=0,
                  final_reserve_usd=0.0, max_output_tokens=10, wall_clock_guard_s=600)
    limits = budget.Limits(**{**values, **limit_overrides})
    prices = budget.Prices(1, 1, 1)
    directory = tmp_path / "main"
    directory.mkdir(parents=True)
    run = RunProtocol(model="fake", sampling_params={"temperature": 0}, tools=[PY],
                      handlers={"python": lambda a: ToolOutcome("out " + a["code"])},
                      budget=budget.Budget(limits, prices),
                      trace=trace.Trace(directory / "trace"), output_limit_chars=100,
                      initial_messages=[{"role": "user", "content": "q"}])
    drive(run, model)
    (directory / "header.json").write_text(canonical_json(
        {"limits": asdict(limits), "prices": asdict(prices), "model": "fake"}))
    (directory / "scoring.json").write_text(canonical_json({
        "run_uid": "u", "benchmark": "b", "question_id": "q", "trial": 1, "arm": "v2",
        "terminal": run.terminal.as_dict(), "answer": run.answer}))
    return directory, run


def script(*replies):
    """Consumed one by one; the last one repeats."""
    return FakeModel(*replies)


@pytest.mark.parametrize("before", [0, 4, 8])
def test_a_run_that_had_ended_is_taken_over(tmp_path, before):
    directory, _ = main_run(tmp_path, script(*[py()] * before, answer("done")))
    result = branch.fork(directory, tmp_path / "b", Never())
    assert result["source"] == "main_run_had_ended" and result["new_spend_usd"] == 0
    assert result["answer"]["answer"] == "done" and result["step_branch"] == 10


def test_a_running_run_gets_one_forced_answer(tmp_path):
    directory, run = main_run(tmp_path, script(*[py()] * 12, answer("late")))
    assert run.budget.steps == 13 and run.answer["answer"] == "late"
    model = FakeModel(answer("ten"))
    result = branch.fork(directory, tmp_path / "b", model)
    assert result["source"] == "forced_call" and result["answer"]["answer"] == "ten"
    assert result["terminal"]["state"] == terminal.SUCCESS
    request = model.requests[0]
    assert len(model.requests) == 1
    assert [t["function"]["name"] for t in request["tools"]] == ["final_answer"]
    assert request["tool_choice"]["function"]["name"] == "final_answer"
    # exactly the context after step 9, nothing of the main run's step 10
    assert request["messages"] == trace.context_after(directory / "trace", 9)[0]
    branch_trace = tmp_path / "b" / "trace"
    assert trace.restore_request(branch_trace, 10) == request
    records = trace.steps(branch_trace)
    assert len(records) == 10 and records[-1]["budget_after"]["steps"] == 10
    assert result["new_spend_usd"] == pytest.approx(15 / 1e6)
    assert records[-1]["budget_after"]["cost_usd"] == pytest.approx(150 / 1e6)
    assert (branch_trace / "outputs" / "step_09.txt").exists()


def test_no_answer_in_the_forced_call_is_incomplete(tmp_path):
    directory, _ = main_run(tmp_path, script(*[py()] * 12, answer()))
    result = branch.fork(directory, tmp_path / "b", FakeModel(py()))
    assert (result["terminal"]["state"], result["terminal"]["detail"]) == (
        terminal.INCOMPLETE, "step_limit")
    assert result["answer"] is None


def test_model_failure_in_the_forced_call(tmp_path):
    directory, _ = main_run(tmp_path, script(*[py()] * 12, answer()))
    result = branch.fork(directory, tmp_path / "b", FakeModel(ModelCallError("503", [None])))
    assert result["terminal"]["state"] == terminal.ENVIRONMENT_ERROR
    assert result["new_spend_usd"] > 0


def test_identical_step_ten_is_reused(tmp_path):
    """A main run that was itself forced at step 10 (budget) sent the same request."""
    directory, run = main_run(
        tmp_path, script(*[py()] * 9, answer("same")),
        max_tokens=194, final_reserve_tokens=40)
    assert trace.steps(directory / "trace")[9]["forced_final"]
    result = branch.fork(directory, tmp_path / "b", Never())
    assert result["source"] == "main_run_step_reused" and result["new_spend_usd"] == 0
    assert result["answer"]["answer"] == "same"


def test_rejected_draft_before_the_fork_is_kept(tmp_path):
    def reject(args):
        return ("fail", ["no"]) if args["answer"] == "bad" else ("pass", [])

    directory, _ = main_run(tmp_path, script(*[py()] * 12, answer()))
    records = trace.steps(directory / "trace")
    records[4]["guardrail"] = {"step": 5, "status": "fail", "reasons": ["no"]}
    (directory / "trace" / "steps.jsonl").write_text(
        "".join(canonical_json(r) + "\n" for r in records))
    result = branch.fork(directory, tmp_path / "b", FakeModel(answer("bad")), guardrail=reject)
    assert result["terminal"]["state"] == terminal.SAFE_REFUSAL
    assert json.loads((tmp_path / "b" / "scoring.json").read_text())["answer"] is None


def test_the_branch_needs_a_longer_main_run(tmp_path):
    directory, _ = main_run(tmp_path, script(answer()), max_steps=10)
    with pytest.raises(ValueError):
        branch.fork(directory, tmp_path / "b", Never())


def test_batched_steps_survive_the_fork(tmp_path):
    two = [py("1"), call("python", {"code": "2"}, "c2")]
    directory, _ = main_run(tmp_path, script(two, *[py()] * 11, answer()))
    model = FakeModel(answer("ten"))
    result = branch.fork(directory, tmp_path / "b", model)
    assert result["answer"]["answer"] == "ten"
    assert model.requests[0]["messages"] == trace.context_after(directory / "trace", 9)[0]
    assert (tmp_path / "b" / "trace" / "outputs" / "step_01_2.txt").exists()
    assert len(trace.restore_request(tmp_path / "b" / "trace", 2)["messages"]) == 4


def test_two_answers_in_the_forced_branch_step(tmp_path):
    directory, _ = main_run(tmp_path, script(*[py()] * 12, answer()))
    result = branch.fork(directory, tmp_path / "b", FakeModel([answer("first"), answer("second")]))
    assert result["answer"]["answer"] == "first" and result["final_answers"]["differ"]


@pytest.mark.parametrize("obtained_at_step,invalid", [(2, False), (12, True), (None, True)])
def test_branch_judges_the_first_call_as_of_the_fork(tmp_path, obtained_at_step, invalid):
    directory, _ = main_run(tmp_path, script(*[py()] * 12, answer()))
    records = trace.steps(directory / "trace")
    for record in records:
        if record["step"] in (1, obtained_at_step):
            record["first_call"] = {"obtained": record["step"] == obtained_at_step}
    (directory / "trace" / "steps.jsonl").write_text(
        "".join(canonical_json(r) + "\n" for r in records))
    result = branch.fork(directory, tmp_path / "b", FakeModel(answer("ten")))
    assert result["cleaning_arm_invalid"] is invalid


def test_the_forced_call_takes_an_empty_answer_only_if_the_main_run_did(tmp_path):
    """2.7 #103: the branch reads it from the main run's header."""
    directory, _ = main_run(tmp_path, script(*[py()] * 12, answer("late")))
    assert branch.fork(directory, tmp_path / "no", FakeModel(answer("")))["answer"] is None
    header = json.loads((directory / "header.json").read_text())
    (directory / "header.json").write_text(canonical_json({**header, "empty_answer_ok": True}))
    result = branch.fork(directory, tmp_path / "yes", FakeModel(answer("")))
    assert result["answer"]["answer"] == "" and result["terminal"]["state"] == terminal.SUCCESS


def test_a_cut_off_forced_call_is_not_delivered(tmp_path):
    class Cut(FakeModel):
        def complete(self, request):
            return {**super().complete(request), "finish_reason": "length"}

    directory, _ = main_run(tmp_path, script(*[py()] * 12, answer("late")))
    result = branch.fork(directory, tmp_path / "b", Cut(answer("1, 2")))
    assert result["answer"] is None and result["terminal"]["state"] == terminal.INCOMPLETE
    assert trace.steps(tmp_path / "b" / "trace")[-1]["cut_off"]
