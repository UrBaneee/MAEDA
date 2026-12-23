import json

import pytest

from maeda_v2 import budget, final_answer, terminal, trace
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


def final_call(**args):
    return call("final_answer", args)


def tag(name, value, closed=""):
    return f'\n<parameter name="{name}">{value}{closed}'


GLUED = ("1, 2, 3</answer>" + tag("explanation", "two <b>rules</b>\nmatched", "</parameter>")
         + tag("supporting_steps", "[1]"))


def test_fields_written_into_the_answer_are_taken_out():
    """2.7 #104, the shape of the dev traces on question 1464."""
    args = {"answer": "  " + GLUED, "claims": []}
    split, fields, problem = final_answer.unglue(args)
    assert problem is None and fields == ["explanation", "supporting_steps"]
    assert split == {"answer": "1, 2, 3", "claims": [], "supporting_steps": [1],
                     "explanation": "two <b>rules</b>\nmatched"}
    assert args["answer"] == "  " + GLUED  # the call is not edited
    same = {"answer": GLUED, "supporting_steps": [1]}  # given twice, the same
    assert final_answer.unglue(same)[2] is None
    for plain in ({"answer": "a < b, <NA>"}, {"answer": 3}, {}, "text"):
        assert final_answer.unglue(plain) == (plain, [], None)


@pytest.mark.parametrize("text,why", [
    ("1</answer>\n<explanation>x</explanation>", ""),  # other tags: not guessed at
    ("1</answer>", ""),
    ('1</parameter>' + tag("explanation", "x"), ""),
    ("1</answer> and then" + tag("explanation", "x"), ""),
    ("1</answer>" + tag("cleaned_decision", "{}"), ""),  # not a field of the tool
    ("1</answer>" + tag("answer", "2"), ""),
    ("1</answer>" + tag("explanation", "x", "</parameter> trailing"), ""),
    ("1</answer>" + tag("explanation", "x") + tag("explanation", "y"), ""),
    ("1</answer>" + tag("supporting_steps", "[1, 2"), "not valid JSON"),
    ("1</answer>" + tag("supporting_steps", "[2]"), "differs from"),
])
def test_anything_else_is_refused_with_a_message(text, why):
    args = {"answer": text, "supporting_steps": [1]}
    split, fields, problem = final_answer.unglue(args)
    assert (split, fields) == (args, []) and why in problem
    assert "contains markup from other fields" in problem


def test_a_split_answer_is_checked_and_delivered_like_any_other(tmp_path):
    seen = []
    run = make(tmp_path, guardrail=lambda a: seen.append(a) or ("pass", []))
    run.step(FakeModel(final_call(answer=GLUED)))
    assert run.answer["answer"] == "1, 2, 3" and seen == [run.answer]
    record = trace.steps(run.trace.directory)[0]
    assert record["answer_split"] == ["explanation", "supporting_steps"]
    assert record["tool_calls"][0]["function"]["arguments"] == json.dumps({"answer": GLUED})

    run = make(tmp_path / "bad")
    run.step(FakeModel(final_call(answer="1</answer>\n<explanation>x", explanation="",
                                  supporting_steps=[])))
    assert run.answer is None
    assert "markup from other fields" in run.trace.messages[-1]["content"]
    # the other fields are still asked for when the split itself is fine
    run = make(tmp_path / "half")
    run.step(FakeModel(final_call(answer="1</answer>" + tag("explanation", "x"))))
    assert run.answer is None
    assert "supporting_steps: required" in run.trace.messages[-1]["content"]


def test_a_split_answer_in_the_forced_step_and_in_a_batch(tmp_path):
    run = make(tmp_path, max_steps=1)
    run.step(FakeModel([final_call(answer=GLUED),
                        call("final_answer", {"answer": "1, 2, 3", "explanation": "",
                                              "supporting_steps": []}, "c2")]))
    assert run.answer["answer"] == "1, 2, 3" and run.final_answers == {
        "calls": 2, "valid": 2, "differ": False}
    run = make(tmp_path / "batch")
    run.step(FakeModel([call("python", {"code": "1"}, "a"), final_call(answer=GLUED)]))
    assert run.answer is None


@pytest.mark.parametrize("calls", [[answer("1, 2")], [py()], []])
def test_nothing_of_a_cut_off_reply_is_run_or_accepted(tmp_path, calls):
    class CutOnce(FakeModel):
        def complete(self, request):
            response = super().complete(request)
            return {**response, "finish_reason": "length" if len(self.requests) == 1
                    else "tool_calls"}

    run, model = make(tmp_path), CutOnce(calls, answer("1, 2, 3"))
    assert drive(run, model).state == terminal.SUCCESS
    assert run.answer["answer"] == "1, 2, 3" and run.budget.steps == 2 and run.executed == []
    assert "cut off" in model.requests[1]["messages"][-1]["content"]
    first = trace.steps(run.trace.directory)[0]
    assert first["cut_off"] and first["cost"]["ours_usd"] > 0 and "guardrail" not in first


def test_a_cut_off_reply_at_the_last_step_is_not_delivered(tmp_path):
    class Cut(FakeModel):
        def complete(self, request):
            return {**super().complete(request), "finish_reason": "length"}

    run = make(tmp_path, max_steps=1)
    assert drive(run, Cut(answer("1, 2"))).state == terminal.INCOMPLETE
    assert run.answer is None and trace.steps(run.trace.directory)[0]["forced_final"]


@pytest.mark.parametrize("output,shown", [("x" * 500, True), ("short", False)])
def test_a_cut_output_cannot_hide_that_the_step_failed(tmp_path, output, shown):
    failure = "[this step failed: ZeroDivisionError: division by zero]"
    run = make(tmp_path, limit=100, handler=lambda a: ToolOutcome(
        output, error_code="code_error", failure=failure))
    run.step(FakeModel(py()))
    content = run.trace.messages[-1]["content"]
    assert content.endswith(failure) if shown else content == "[step 1]\nshort"
