import json

import pytest

from maeda_v2 import budget, terminal, trace
from maeda_v2.protocol import ModelCallError, RunProtocol, ToolOutcome
from maeda_v2.registry import ResourceDenied
from maeda_v2.sandbox.runner import SandboxUnavailable

PY = {"type": "function", "function": {"name": "python", "parameters": {
    "type": "object", "properties": {"code": {"type": "string"}}}}}
USAGE = {"prompt_tokens": 10, "completion_tokens": 5}


def call(name, args, id_="c1"):
    return {"id": id_, "type": "function",
            "function": {"name": name,
                         "arguments": args if isinstance(args, str) else json.dumps(args)}}


def py(code="1"):
    return call("python", {"code": code})


def answer(text="42"):
    return call("final_answer", {"answer": text, "explanation": "", "supporting_steps": []})


class FakeModel:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def complete(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        calls = reply if isinstance(reply, list) else [reply]
        return {"message": {"role": "assistant", "content": "", "reasoning_content": "think",
                            "tool_calls": [c for c in calls if c]},
                "usage": USAGE, "model": "fake", "finish_reason": "tool_calls"}


def make(tmp_path, handler=None, guardrail=None, limit=200, **limits):
    base = dict(max_tokens=10_000_000, max_cost_usd=10, final_reserve_tokens=0,
                final_reserve_usd=0, max_output_tokens=10, wall_clock_guard_s=600)
    executed = []

    def default(args):
        executed.append(args)
        return ToolOutcome("ok")

    run = RunProtocol(
        model="fake", sampling_params={"temperature": 0}, tools=[PY],
        handlers={"python": handler or default},
        budget=budget.Budget(budget.Limits(**{**base, **limits}), budget.Prices(1, 1, 1)),
        trace=trace.Trace(tmp_path / "trace"), output_limit_chars=limit,
        initial_messages=[{"role": "user", "content": "q"}], guardrail=guardrail)
    run.executed = executed
    return run


def drive(run, model):
    while run.terminal is None:
        run.step(model)
    return run.terminal


def test_success_and_request_shape(tmp_path):
    run, model = make(tmp_path), FakeModel(py(), answer())
    assert drive(run, model).state == terminal.SUCCESS
    assert run.guardrail_status == "unverified" and run.budget.steps == 2
    assert all(r["parallel_tool_calls"] is False for r in model.requests)


def test_read_only_batch_runs_in_order_as_one_step(tmp_path):
    run = make(tmp_path)
    run.step(FakeModel([call("python", {"code": "1"}, "a"), call("python", {"code": "2"}, "b")]))
    assert run.executed == [{"code": "1"}, {"code": "2"}] and run.budget.steps == 1
    replies = run.trace.messages[-2:]
    assert [(m["tool_call_id"], m["content"].split("\n")[0]) for m in replies] == [
        ("a", "[step 1]"), ("b", "[step 1]")]
    record = trace.steps(run.trace.directory)[0]
    assert [(r["call_index"], r["output"]["file"]) for r in record["tool_runs"]] == [
        (0, "outputs/step_01.txt"), (1, "outputs/step_01_2.txt")]


def test_final_answer_in_a_batch_is_not_accepted_but_the_others_run(tmp_path):
    run = make(tmp_path)
    early = {"answer": "early", "explanation": "", "supporting_steps": []}
    run.step(FakeModel([call("final_answer", early, "f"), call("python", {"code": "1"}, "a"),
                        call("shell", {}, "s")]))
    assert run.terminal is None and run.answer is None and run.executed == [{"code": "1"}]
    content = {m["tool_call_id"]: m["content"] for m in run.trace.messages[-3:]}
    assert "final_answer_in_batch" in content["f"] and "unknown_tool" in content["s"]
    assert content["a"].startswith("[step 1]")


def test_batch_with_a_writing_tool_is_rejected_whole(tmp_path):
    run = make(tmp_path)
    run.tools["clean_data"] = {"type": "function", "function": {"name": "clean_data"}}
    run.handlers["clean_data"] = run.handlers["python"]
    run.step(FakeModel([call("python", {"code": "1"}, "a"), call("clean_data", {}, "b")]))
    assert run.executed == [] and run.budget.steps == 1
    assert all("multiple_tool_calls" in m["content"] for m in run.trace.messages[-2:])


@pytest.mark.parametrize("reply", [None, call("shell", {}), call("python", "{bad"),
                                   call("python", "[1]"),
                                   call("final_answer", {"answer": "1"})])
def test_model_mistakes_cost_a_step(tmp_path, reply):
    run = make(tmp_path)
    run.step(FakeModel(reply))
    assert run.budget.steps == 1 and run.terminal is None and run.executed == []


def test_step_limit_forces_then_incomplete(tmp_path):
    run, model = make(tmp_path, max_steps=3), FakeModel(py())
    result = drive(run, model)
    assert (result.state, result.detail) == (terminal.INCOMPLETE, "step_limit")
    assert run.budget.steps == 3 and len(run.executed) == 2
    last = model.requests[-1]
    assert last["tool_choice"]["function"]["name"] == "final_answer"
    assert [t["function"]["name"] for t in last["tools"]] == ["final_answer"]


def test_budget_exhaustion(tmp_path):
    result = drive(make(tmp_path, max_tokens=40), FakeModel(py()))
    assert (result.state, result.detail) == (terminal.INCOMPLETE, "token_or_cost_limit")


def test_answer_over_the_hard_limit_is_not_accepted(tmp_path):
    run = make(tmp_path, max_tokens=12)
    result = drive(run, FakeModel(answer()))
    assert result.state == terminal.INCOMPLETE and run.answer is None


def reject(args):
    return ("fail", ["number not found"]) if args["answer"] == "bad" else ("pass", [])


def test_one_retry_then_refusal(tmp_path):
    result = drive(make(tmp_path / "a", guardrail=reject), FakeModel(answer("bad")))
    assert (result.state, result.detail) == (terminal.SAFE_REFUSAL, "final_refusal")
    run = make(tmp_path / "b", guardrail=reject)
    assert drive(run, FakeModel(answer("bad"), answer("good"))).state == terminal.SUCCESS


def test_rejection_at_the_last_step_and_interrupted_retry(tmp_path):
    last = drive(make(tmp_path / "a", guardrail=reject, max_steps=1), FakeModel(answer("bad")))
    assert (last.state, last.detail) == (terminal.SAFE_REFUSAL, "final_refusal")
    cut = drive(make(tmp_path / "b", guardrail=reject, max_steps=2),
                FakeModel(answer("bad"), py()))
    assert (cut.state, cut.detail) == (terminal.SAFE_REFUSAL, "retry_interrupted:step_limit")


def test_kernel_rebuild_limit(tmp_path):
    def lost(args):
        return ToolOutcome("lost", error_code="sandbox_oom", kernel_rebuilt=True)

    result = drive(make(tmp_path, handler=lost), FakeModel(py()))
    assert (result.state, result.detail) == (terminal.INCOMPLETE, "kernel_failures")


@pytest.mark.parametrize("code,state", [
    ("planning_failed", None), ("RETRIEVAL_TIMEOUT", None), ("INDEX_NOT_FOUND", "environment_error"),
    ("run_id_in_use", "mcp_error"), ("BRAND_NEW", "pipeline_error"),
])
def test_tool_error_codes(tmp_path, code, state):
    run = make(tmp_path, handler=lambda args: ToolOutcome("x", error_code=code))
    run.step(FakeModel(py()))
    assert (run.terminal and run.terminal.state) == state


def test_model_failure_and_wall_clock(tmp_path):
    run = make(tmp_path / "a")
    assert drive(run, FakeModel(ModelCallError("503", [None, None]))).state == "environment_error"
    assert run.budget.estimated_calls == 2 and run.budget.cost_usd > 0
    run = make(tmp_path / "b", wall_clock_guard_s=-1)
    assert drive(run, FakeModel(py())).detail == "wall_clock_guard"


def test_step_nine_can_be_restored_and_truncated_tail_stays_out(tmp_path):
    marker = "TAIL-ONLY-MARKER"
    run = make(tmp_path, handler=lambda args: ToolOutcome("h" * 500 + marker), limit=100)
    model = FakeModel(py())
    for _ in range(10):
        run.step(model)
    directory = run.trace.directory
    for step in range(1, 11):
        assert trace.restore_request(directory, step) == model.requests[step - 1]
    messages, counters = trace.context_after(directory, 9)
    assert messages == model.requests[9]["messages"] and counters["steps"] == 9
    assert marker not in json.dumps(messages) and messages[1]["reasoning_content"] == "think"
    assert marker in (directory / "outputs" / "step_01.txt").read_text()
    record = trace.steps(directory)[0]
    assert record["tool_runs"][0]["output"]["truncated"] and record["tool_runs"][0]["output"]["chars"] == 500 + len(marker)


def test_tampered_trace_is_detected(tmp_path):
    run = make(tmp_path)
    run.step(FakeModel(py()))
    path = run.trace.directory / "messages.jsonl"
    path.write_text(path.read_text().replace('"q"', '"Q"'))
    with pytest.raises(trace.TraceError):
        trace.restore_request(run.trace.directory, 1)


@pytest.mark.parametrize("exc,state", [
    (SandboxUnavailable("gone"), "environment_error"), (ResourceDenied("no"), None),
    (RuntimeError("bug"), "pipeline_error"),
])
def test_tool_exceptions(tmp_path, exc, state):
    def handler(args):
        raise exc

    run = make(tmp_path, handler=handler)
    run.step(FakeModel(py()))
    assert (run.terminal and run.terminal.state) == state


def test_guardrail_error_ships_as_unverified(tmp_path):
    def broken(args):
        raise TimeoutError

    run = make(tmp_path, guardrail=broken)
    assert drive(run, FakeModel(answer())).state == terminal.SUCCESS
    assert run.guardrail_status == "unverified"


def final(text, cid):
    return call("final_answer", {"answer": text, "explanation": "", "supporting_steps": []}, cid)


@pytest.mark.parametrize("calls,taken,counts", [
    ([final("7", "a"), final("8", "b")], "7", (2, 2, True)),
    ([final("7", "a"), final("7", "b")], "7", (2, 2, False)),
    ([call("python", {"code": "1"}, "p"), final("", "a"), final("8", "b")], "8", (2, 1, False)),
])
def test_forced_step_takes_the_first_valid_answer(tmp_path, calls, taken, counts):
    judged = []

    def guardrail(args):
        judged.append(args["answer"])
        return "pass", []

    run = make(tmp_path, max_steps=1, guardrail=guardrail)
    run.step(FakeModel(calls))
    assert run.terminal.state == terminal.SUCCESS and run.answer["answer"] == taken
    assert judged == [taken] and run.executed == []
    assert tuple(run.final_answers[k] for k in ("calls", "valid", "differ")) == counts
    assert [m["tool_call_id"] for m in run.trace.messages if m["role"] == "tool"].__len__() == len(calls)


def test_forced_step_without_a_valid_answer_is_incomplete(tmp_path):
    run = make(tmp_path, max_steps=1)
    run.step(FakeModel([final("", "a"), final(" ", "b")]))
    assert (run.terminal.state, run.terminal.detail) == (terminal.INCOMPLETE, "step_limit")
    assert run.answer is None and run.final_answers["valid"] == 0


CLEAN = {"type": "function", "function": {"name": "clean_data"}}


def forced_on(tmp_path, reject=0, max_steps=20):
    """A protocol in force_on with a stand-in clean_data that rejects the first
    `reject` argument sets."""
    seen = []

    def clean(args):
        seen.append(args)
        bad = len(seen) <= reject
        return ToolOutcome("cleaned", error_code="invalid_arguments" if bad else None)

    limits = budget.Limits(max_tokens=10**7, max_cost_usd=10, final_reserve_tokens=0,
                           final_reserve_usd=0, max_output_tokens=10, wall_clock_guard_s=600,
                           max_steps=max_steps)
    run = RunProtocol(model="fake", sampling_params={}, tools=[PY, CLEAN],
                      handlers={"python": lambda a: ToolOutcome("ok"), "clean_data": clean},
                      budget=budget.Budget(limits, budget.Prices(1, 1, 1)),
                      trace=trace.Trace(tmp_path / "trace"), output_limit_chars=100,
                      initial_messages=[{"role": "user", "content": "q"}], first_tool="clean_data")
    return run, seen


def listed(request):
    return [t["function"]["name"] for t in request["tools"]]


def test_force_on_lists_only_clean_data_first(tmp_path):
    run, seen = forced_on(tmp_path)
    model = FakeModel(call("clean_data", {"n": 1}, "a"), answer())
    drive(run, model)
    assert listed(model.requests[0]) == ["clean_data"] and model.requests[0]["tool_choice"] == "auto"
    assert listed(model.requests[1]) == ["python", "clean_data", "final_answer"]
    assert not run.cleaning_arm_invalid and seen == [{"n": 1}]


def test_force_on_runs_only_the_first_of_two_clean_calls(tmp_path):
    run, seen = forced_on(tmp_path)
    run.step(FakeModel([call("clean_data", {"n": 1}, "a"), call("clean_data", {"n": 2}, "b")]))
    assert seen == [{"n": 1}] and run.budget.steps == 1
    assert "only the first" in run.trace.messages[-2]["content"]
    assert trace.steps(run.trace.directory)[0]["first_call"]["calls"] == 2


@pytest.mark.parametrize("replies,invalid,reject", [
    ([None, py(), call("clean_data", {}, "a")], False, 0),
    ([None, py(), answer()], True, 0),
    ([call("clean_data", {}, "a")] * 3, False, 2),
    ([call("clean_data", {}, "a")] * 3, True, 3),
])
def test_force_on_asks_three_times_at_most(tmp_path, replies, invalid, reject):
    run, _ = forced_on(tmp_path, reject)
    model = FakeModel(*replies, answer())
    assert drive(run, model).state == terminal.SUCCESS
    assert [listed(r) == ["clean_data"] for r in model.requests[:4]] == [True] * 3 + [False]
    assert run.cleaning_arm_invalid is invalid and run.answer is not None
    result = json.loads((tmp_path / "trace" / "result.json").read_text())
    assert result["cleaning_arm_invalid"] is invalid


def test_an_empty_answer_only_where_the_task_asks_for_one(tmp_path):
    """2.7 #103. What the model is shown does not change with it."""
    refused, asked = make(tmp_path / "a"), make(tmp_path / "b")
    asked.empty_answer_ok = True
    plain, empty = FakeModel(answer(""), answer("7")), FakeModel(answer(""), answer("7"))
    assert drive(refused, plain).state == drive(asked, empty).state == terminal.SUCCESS
    assert refused.answer["answer"] == "7" and refused.budget.steps == 2
    assert asked.answer["answer"] == "" and asked.budget.steps == 1
    assert plain.requests[0] == empty.requests[0]
    assert "must not be empty" in refused.trace.messages[2]["content"]
    for bad in ({"answer": None}, {"explanation": ""}):  # still the schema's answer
        run = make(tmp_path / str(len(bad)) / next(iter(bad)), max_steps=1)
        run.empty_answer_ok = True
        run.step(FakeModel(call("final_answer", bad)))
        assert run.answer is None
