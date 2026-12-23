"""The guardrail on a submitted answer: the code checks on hand-made traces, the
judge and the retry against stub models. Nothing leaves this machine."""
import json
from decimal import Decimal

import pytest

from maeda_v2 import agent, branch, budget, final_answer, guard, prompt, terminal, trace
from maeda_v2.canon import sha256_text
from maeda_v2.protocol import ModelCallError, ToolOutcome

from .stub_model import call, serve
from .test_agent import config, final, task
from .test_protocol import FakeModel, answer, drive, make, py
from .test_sandbox import needs_image

STRICT = guard.Checks(bad_step="fail", value_not_in_output="fail", literal_in_code="fail",
                      unseen_doc="fail", answer_numbers="seen", literal_min_digits=3)


@pytest.mark.parametrize("text,found", [
    ("sales fell 12.5% in 2023-08", ["12.5"]),
    ("from 2022 to 2024, Q3 2024 and March 2023", []),
    ("€1,234.50 on 5 August 2024", ["1234.50"]),
    ("fee ids 384, 394", ["384", "394"]),
    ("a change of -0.5", ["-0.5"]),
    ("in 2023 there were 7", ["2023", "7"]),  # a bare year stays; the question exempts it
])
def test_numbers_leave_dates_out(text, found):
    assert guard.numbers(text) == [Decimal(x) for x in found]


@pytest.mark.parametrize("shown,value,transform,expected", [
    ("12.3456", "12.35", "none", True), ("12.3456", "12", "none", True),
    ("12.3456", "12.36", "none", False), ("0.4213", "42.13", "percent", True),
    ("0.4213", "42", "none", True), ("1234567", "1.23", "million", True),
    ("1234567", "1.23", "none", False), ("-12", "12", "none", False),
    ("97403.96119999999", "97403.96120000000000", "none", True),  # float noise
])
def test_rounding_and_the_allowed_forms(shown, value, transform, expected):
    assert guard.shows({Decimal(shown)}, Decimal(value), transform) is expected


def test_the_unicode_minus_is_a_minus():
    for text in ("\u22123.95%", "-3.95%"):
        assert guard.numbers(text) == [Decimal("-3.95")]
    for text in ("\u2212$1,200", "-$1,200", "$-1,200", "fell to \u2212\u20ac1,200"):
        assert guard.numbers(text) == [Decimal("-1200")], text
    assert guard.numbers("$5-$10") == [Decimal("5"), Decimal("10")]


def run_of(tmp_path, *steps):
    """A trace of python steps given as (code, output, error_code)."""
    made = trace.Trace(tmp_path / "trace")
    made.add_message({"role": "user", "content": "What was it in 2023? Round to 2 places."})
    for number, (code, output, error) in enumerate(steps, 1):
        _, info = made.model_view(f"step_{number:02d}", output, 1000)
        made.add_step({"step": number, "tool_calls": [call("python", {"code": code})],
                       "tool_runs": [{"call_index": 0, "tool": "python", "output": info,
                                      "tool_record": {}, "error_code": error}]})
    return made


def kinds(made, checks=STRICT, **fields):
    args = {"answer": "x", "explanation": "", "supporting_steps": [1], **fields}
    found = guard.check(made.directory, made.messages, args, checks)
    return sorted(f["kind"] for f in found if f["fails"])


def claim(value, step=1, **extra):
    return {"value": value, "step": step, "locator": "stdout", **extra}


def test_what_fails_and_what_does_not(tmp_path):
    made = run_of(tmp_path, ("df.total()", "total 1234.5678\n", None),
                  ("boom", "Error (code_error): x", "code_error"),
                  ("print(999.5)", "999.5\n", None),
                  ("df[df.id == 1234.5678].fee", "fee 3\n", None))
    assert kinds(made, answer="1234.57", claims=[claim("1,234.57")]) == []
    assert kinds(made, answer="2023", claims=[]) == []  # the question's own number
    assert kinds(made, answer="3", supporting_steps=[4]) == []  # too short to call typed in
    assert kinds(made, supporting_steps=[2]) == ["bad_step"]
    assert kinds(made, supporting_steps=[9]) == ["bad_step"]
    assert kinds(made, claims=[claim("777")]) == ["value_not_in_output"]
    assert kinds(made, answer="888.1") == ["answer_number_never_seen"]
    assert kinds(made, answer="999.5") == ["literal_in_code"]
    assert kinds(made, claims=[claim("999.5", 3)]) == ["literal_in_code"]
    # a number an earlier step computed may be typed into a later one
    assert kinds(made, answer="1234.5678", claims=[claim("1234.5678")]) == []
    # printed before the call failed: seen by the model, not evidence for a claim
    partly = run_of(tmp_path / "p", ("print(555); boom", "555\nError", "code_error"))
    assert kinds(partly, answer="555", supporting_steps=[]) == []
    # words are recorded only, as is a number that only the explanation states
    assert kinds(made, answer="NL", claims=[claim("NL")], explanation="about 4321") == []


def findings(made, **fields):
    args = {"answer": "x", "explanation": "", "supporting_steps": [1], **fields}
    return guard.check(made.directory, made.messages, args, STRICT)


def test_a_claim_number_an_earlier_step_showed_passes_and_is_recorded(tmp_path):
    made = run_of(tmp_path, ("df.count()", "rows 1277\n", None),
                  ("boom", "4444\nError", "code_error"),
                  ("df.head()", "rows again 1277\n", None),
                  ("df.total()", "total 55.25\n", None),
                  ("df.other()", "8888\n", None))
    words = claim("1277 transactions", 4)
    [found] = findings(made, claims=[words])
    assert (found["kind"], found["fails"], found["steps"], found["cited"]) == (
        "value_in_another_step", False, [1, 3], 4)
    assert kinds(made, claims=[words]) == []
    # still refused: shown nowhere, only by a later step, only by a failed one
    assert kinds(made, claims=[claim("777", 4)]) == ["value_not_in_output"]
    assert kinds(made, claims=[claim("8888", 4)]) == ["value_not_in_output"]
    assert kinds(made, claims=[claim("4444", 4)]) == ["value_not_in_output"]
    # a cited step that failed or is no tool step is not looked around
    assert kinds(made, claims=[claim("1277", 2)]) == ["bad_step"]
    assert kinds(made, claims=[claim("1277", 9)]) == ["bad_step"]
    # one number of the value found elsewhere, another nowhere
    assert kinds(made, claims=[claim("1277 of 9999", 4)]) == ["value_not_in_output"]


def test_a_number_found_in_an_earlier_step_that_typed_it_is_refused(tmp_path):
    made = run_of(tmp_path, ("print(999.5)", "999.5\n", None),
                  ("df.total()", "total 1\n", None))
    assert kinds(made, claims=[claim("999.5", 2)]) == ["literal_in_code"]
    later = run_of(tmp_path / "l", ("df.mean()", "999.5\n", None),
                   ("x = 999.5; print(x)", "999.5\n", None), ("df.total()", "1\n", None))
    assert kinds(later, claims=[claim("999.5", 3)]) == []  # computed first, typed later


def test_the_final_answer_tool_says_what_a_value_is():
    value = final_answer.TOOL_SCHEMA["function"]["parameters"]["properties"]["claims"][
        "items"]["properties"]["value"]
    assert value["type"] == "string" and "as the cited step printed it" in value["description"]
    # said, not enforced: a worded value still has a valid form
    assert final_answer.validate({"answer": "1", "explanation": "", "supporting_steps": [],
                                  "claims": [{"value": "about 3 rows", "step": 1,
                                              "locator": "x"}]}) == []


def test_the_actions_are_settings(tmp_path):
    made = run_of(tmp_path, ("print(999.5)", "999.5\n", None))
    lenient = guard.Checks(bad_step="record", value_not_in_output="record",
                           literal_in_code="record", unseen_doc="record",
                           answer_numbers="record", literal_min_digits=3)
    wrong = dict(answer="999.5 and 5555", supporting_steps=[7], cited_doc_ids=["doc_9"],
                 claims=[claim("777")])
    assert kinds(made, lenient, **wrong) == []
    claimed = guard.Checks(**{**vars(lenient), "answer_numbers": "claimed"})
    assert kinds(made, claimed, answer="999.5") == ["answer_number_without_claim"]
    assert kinds(made, claimed, answer="999.5", claims=[claim("999.5")]) == []
    with pytest.raises(ValueError):
        guard.Checks(**{**vars(lenient), "bad_step": "ignore"})


def test_a_cited_document_must_have_been_seen(tmp_path):
    made = run_of(tmp_path)
    text = "[1] chunk_id=doc_1#0 doc_id=doc_1\nThe outage."
    _, info = made.model_view("step_01", text, 1000)
    made.add_step({"step": 1, "tool_calls": [], "tool_runs": [{
        "call_index": 0, "tool": "search_documents", "output": info, "error_code": None,
        "tool_record": {"chunks": [{"doc_id": "doc_1"}],
                        "content_spans": [[text.index("The"), len(text)]]}}]})
    assert kinds(made, cited_doc_ids=["doc_1", "doc_1#0"]) == []
    assert kinds(made, cited_doc_ids=["doc_2"]) == ["unseen_doc"]


class JudgeModel:
    def __init__(self, content):
        self.content, self.requests = content, []

    def complete(self, request):
        self.requests.append(request)
        if isinstance(self.content, Exception):
            raise self.content
        return {"message": {"role": "assistant", "content": self.content},
                "usage": {"prompt_tokens": 500, "completion_tokens": 40},
                "finish_reason": "stop", "model": "judge-stub"}


def judged(tmp_path, content, *replies, **limits):
    judge = guard.Judge(JudgeModel(content), "judge-stub", {"temperature": 0}, 200,
                        budget.Prices(1, 1, 1))
    run = make(tmp_path, **limits)
    run.guardrail = guard.Guard(STRICT, "q", judge).bound(run.trace, run.budget)
    drive(run, FakeModel(*replies))
    return run, judge.client


@pytest.mark.parametrize("content,status", [
    ('{"passed": true, "reasons": []}', "pass"),
    ('```json\n{"passed": true}\n```', "pass"),
    ("I think it is fine", "unverified"),
    (ModelCallError("down"), "unverified"),
])
def test_the_judge_reply(tmp_path, content, status):
    run, client = judged(tmp_path, content, answer("done"))
    assert run.terminal.state == terminal.SUCCESS and run.guardrail_status == status
    assert [c["source"] for c in run.budget.charges] == ["model", "guardrail"]
    assert client.requests[0]["messages"][1]["content"].startswith("QUESTION:\nq")


def test_one_retry_with_the_reason_then_refusal(tmp_path):
    fail = '{"passed": false, "reasons": ["no passage states this cause"]}'
    run, client = judged(tmp_path, fail, answer("done"), answer("done"))
    assert (run.terminal.state, run.terminal.detail) == (terminal.SAFE_REFUSAL, "final_refusal")
    assert len(client.requests) == 2 and run.answer is None
    told = [m["content"] for m in run.trace.messages if m["role"] == "tool"]
    assert told[0] == "Not accepted by the checks: no passage states this cause"


def test_a_code_finding_is_not_sent_to_the_judge(tmp_path):
    run, client = judged(tmp_path, '{"passed": true}', answer("4711"), answer("done"))
    assert run.terminal.state == terminal.SUCCESS and run.answer["answer"] == "done"
    assert len(client.requests) == 1
    assert [r["status"] for r in run.guardrail_rounds] == ["fail", "pass"]
    report = json.loads((run.trace.directory / "guardrail_step_01.json").read_text())
    assert report["findings"][-1]["kind"] == "answer_number_never_seen"


@needs_image
def test_a_full_run_is_checked_retried_and_branched(tmp_path):
    python = call("python", {"code": "load_version('v0').amount.sum()"})
    replies = [python, final("31.5", 1), final("30.0", 1)]
    with serve(*replies) as (client, seen):
        result = agent.run_task(task(tmp_path), config(checks=STRICT), client, tmp_path / "out")
    assert result.terminal.state == terminal.SUCCESS and result.answer["answer"] == "30.0"
    header = json.loads((result.directory / "header.json").read_text())
    assert header["guardrail"]["judge"] is None
    assert header["guardrail"]["checks"]["answer_numbers"] == "seen"
    result_json = json.loads((result.directory / "trace/result.json").read_text())
    assert [r["status"] for r in result_json["guardrail_rounds"]] == ["fail", "pass"]
    assert "31.5 is not in the output" in json.loads(seen[2]["body"])["messages"][-1]["content"]
    with serve(final("99.0", 1)) as (client, _):  # step 2 had failed: no room left at 2
        forked = branch.fork(result.directory, tmp_path / "b", client, at=2,
                             guardrail=result.guard)
    assert forked["terminal"]["state"] == terminal.SAFE_REFUSAL


@pytest.mark.parametrize("output,answer_text,claims,fails", [
    # a list written without spaces
    ("[123, 345, 560]", "123,345,560", [], False),
    ("[101, 102, 1003]", "101,102,1003", [], False),
    ("123345560", "123,345,560", [], False),
    ("[123, 345]", "123,345,560", [], True),
    ("[2, 500]", "2,500", [], False),
    ("2 and 0", "2,000", [], True),
    # a scale word next to the number, or declared by a claim with the same value
    ("1250000", "1.25 million", [], False),
    ("1250000", "1.25M", [], False),
    ("768438.73", "768.4k", [], False),
    ("1250000", "1.25", [claim("1.25", transform="million")], False),
    ("1250000", "1.25 m", [], True),
    ("1250000", "1.35 million", [], True),
    # a fall stated in words
    ("-0.0395", "fell by 3.95%", [], False),
    ("-0.0395", "a decrease of about 3.95%", [], False),
    ("-3.95", "3.95% lower", [], False),
    ("-3.95", "fell by 3.95%", [claim("3.95")], False),
    ("-3.95", "3.95%", [], True),
    ("-3.95", "grew by 3.95%", [], True),
    ("-3.95", "fell to 3.95", [], True),
])
def test_how_a_stated_number_is_read(tmp_path, output, answer_text, claims, fails):
    made = run_of(tmp_path, ("print(x)", output, None))
    found = guard.check(made.directory, made.messages, {
        "answer": answer_text, "explanation": "", "supporting_steps": [1], "claims": claims},
        STRICT)
    assert any(f["fails"] for f in found) is fails, found


def steps_of(result):
    path = result.directory / "trace/steps.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def guarded(tmp_path, replies, **kw):
    with serve(*replies) as (client, _):
        result = agent.run_task(task(tmp_path), config(**{"checks": STRICT, **kw}), client,
                                tmp_path / "out")
    ended = json.loads((result.directory / "trace/result.json").read_text())
    return result, [r["status"] for r in ended["guardrail_rounds"]]


SUM = call("python", {"code": "load_version('v0').amount.sum()"})


@needs_image
def test_rejected_twice_ends_refused_and_keeps_the_draft(tmp_path):
    result, rounds = guarded(tmp_path, [SUM, final("31.5", 1), final("32.5", 1)])
    assert (result.terminal.state, result.terminal.detail) == ("safe_refusal", "final_refusal")
    assert result.answer is None and rounds == ["fail", "fail"]
    last = steps_of(result)[-1]
    assert last["guardrail"]["status"] == "fail"
    assert json.loads(last["tool_calls"][0]["function"]["arguments"])["answer"] == "32.5"


@needs_image
def test_rejected_on_the_last_step_ends_refused(tmp_path):
    result, rounds = guarded(tmp_path, [SUM, final("31.5", 1)],
                             limits=config(max_steps=2).limits)
    assert (result.terminal.state, result.terminal.detail) == ("safe_refusal", "final_refusal")
    assert rounds == ["fail"] and result.answer is None


@needs_image
def test_a_judge_error_delivers_the_answer_as_unverified(tmp_path):
    judge = guard.Judge(JudgeModel(ModelCallError("down")), "judge-stub", {}, 200,
                        budget.Prices(1, 1, 1))
    result, rounds = guarded(tmp_path, [SUM, final("30.0", 1)], judge=judge)
    assert result.terminal.state == terminal.SUCCESS and result.answer["answer"] == "30.0"
    assert rounds == ["unverified"]


@needs_image
def test_the_prompt_says_answers_are_checked_only_when_they_are(tmp_path):
    seen_by = {}
    for name, checks in (("checked", STRICT), ("unchecked", None)):
        with serve(SUM, final("30.0", 1)) as (client, seen):
            result = agent.run_task(task(tmp_path / name), config(checks=checks), client,
                                    tmp_path / name / "out")
        system = json.loads(seen[0]["body"])["messages"][0]["content"]
        header = json.loads((result.directory / "header.json").read_text())
        assert header["system_prompt_sha256"] == sha256_text(system)
        seen_by[name] = system
    added = seen_by["checked"].removeprefix(seen_by["unchecked"])
    assert added == prompt.CHECKED and "Your answer is checked against this run" in added
    assert "checked" not in seen_by["unchecked"].split("check your result")[1]


def test_settings_are_per_benchmark():
    class Role:
        model, sampling_params, max_output_tokens = "j", {"temperature": 0}, 100
        prices = budget.Prices(1, 1, 1)
    entry = {"eventbench2": {"checks": vars(STRICT), "judge": True},
             "dabstep": {"checks": vars(STRICT), "judge": False}}
    made = guard.from_settings(entry, "eventbench2", {"guardrail": Role}, lambda role: "c")
    assert made["checks"] == STRICT and made["judge"].client == "c"
    assert guard.from_settings(entry, "dabstep", {}, None)["judge"] is None
    assert guard.from_settings(None, "dabstep", {}, None) == {}
    with pytest.raises(ValueError):
        guard.from_settings(entry, "h1", {}, None)


@pytest.mark.parametrize("cited,failed", [
    (["sales.csv"], []), (["res_data"], []), (["v0"], []), (["v0.csv"], []),
    (["sales.csv", "doc-1"], []),  # beside a document that was read
    (["sales.csv", "doc-2"], ["doc-2"]),  # beside one that was not
    (["other.csv"], ["other.csv"]), (["v1"], ["v1"]), (["/data/sales.csv"], ["/data/sales.csv"]),
    (["sales.md"], ["sales.md"]), (["sales.csv#1"], ["sales.csv#1"]),  # not the file's name
])
def test_a_data_file_cited_as_a_document_is_only_recorded(tmp_path, cited, failed):
    made = run_of(tmp_path, ("print(1)", "1\n", None))
    _, info = made.model_view("step_02", "text of doc-1", 1000)
    made.add_step({"step": 2, "tool_calls": [call("read_document", {"resource_id": "doc-1"})],
                   "tool_runs": [{"call_index": 0, "tool": "read_document", "output": info,
                                  "tool_record": {"resource_id": "doc-1"}, "error_code": None}]})
    names = {"sales.csv", "res_data", "v0", "v0.csv"}
    found = guard.check(made.directory, made.messages, {
        "answer": "x", "explanation": "", "supporting_steps": [1], "cited_doc_ids": cited},
        STRICT, names)
    assert [f["detail"].split("'")[1] for f in found if f["kind"] == "unseen_doc"] == failed
    assert all(f["fails"] == (f["kind"] == "unseen_doc") for f in found)
    assert sum(f["kind"] == "data_file_cited" for f in found) == len(set(cited) & names)


@needs_image
def test_a_run_knows_its_data_files(tmp_path):
    work = task(tmp_path)
    args = {"answer": "x", "explanation": "", "supporting_steps": [1],
            "cited_doc_ids": [work.manifest["primary"], "v0"]}
    with serve(call("python", {"code": "print('x')"}), call("final_answer", args)) as (client, _):
        result = agent.run_task(work, config(checks=STRICT), client, tmp_path / "runs")
    kept = json.loads(next((result.directory / "trace").glob("guardrail_step_*.json")).read_text())
    assert kept["status"] == "pass" and kept["version"] == guard.VERSION == "6"
    assert [f["kind"] for f in kept["findings"]] == ["data_file_cited"] * 2


def given(made, *documents):
    """As a run has it: the text in the first message and named beside the trace."""
    made.add_message({"role": "user", "content": "\n".join(text for _, text in documents)})
    made.write_json("given_documents.json", [
        {"resource_id": f"res_{n}", "name": name, "text": text}
        for n, (name, text) in enumerate(documents)])
    return made


def test_a_document_shown_at_the_start_counts_as_read(tmp_path):
    """2.7 #106."""
    made = given(run_of(tmp_path, ("x", "total 8\n", None), ("boom", "ZeroDivisionError 77\n",
                                                            "code_error")),
                 ("manual.md", "The fee is 0.35 EUR, at most 4171 per year."))
    for doc in ("res_0", "manual.md", "manual.md#fees"):
        assert kinds(made, cited_doc_ids=[doc]) == []
    assert kinds(made, cited_doc_ids=["payments-readme.md", "res_1"]) == ["unseen_doc"] * 2
    found = findings(made, claims=[claim("4171")], answer="4171")
    assert [(f["kind"], f["fails"], f["documents"]) for f in found
            if f["kind"] == "value_in_given_document"] == [
                ("value_in_given_document", False, ["manual.md"])]
    assert not [f for f in found if f["fails"]]
    assert kinds(made, claims=[claim("4172")]) == ["value_not_in_output"]
    # a step that did not run or errored is still refused, whatever the manual says
    for step in (2, 9):
        assert kinds(made, claims=[claim("4171", step)]) == ["bad_step"]
    # only the documents: the question's own 2023 is no source for a claim
    assert kinds(made, claims=[claim("2023")]) == ["value_not_in_output"]
    # the judge gets the text of a cited one
    judge = guard.Judge(None, "m", {}, 10, budget.Prices(1, 1, 1))
    answer_ = {"answer": "x", "explanation": "", "supporting_steps": [1],
               "cited_doc_ids": ["manual.md"]}
    assert "at most 4171" in judge.request("q", answer_, made.directory)["messages"][1]["content"]


def test_without_documents_at_the_start_nothing_changes(tmp_path):
    made = run_of(tmp_path, ("x", "total 8\n", None))
    assert kinds(made, cited_doc_ids=["manual.md"]) == ["unseen_doc"]
    assert kinds(made, claims=[claim("4171")]) == ["value_not_in_output"]


@needs_image
@pytest.mark.parametrize("limit", [0, 1000])
def test_documents_shown_in_full_are_known_to_the_guard_and_the_branch(tmp_path, limit):
    """Through the loop and the 10-step branch; with the limit at 0 the first
    message, the trace and the verdict are as they were."""
    cited = final("30.0", 1, cited_doc_ids=["manual.md"])
    code = call("python", {"code": "print(load_version('v0').amount.sum())"})
    with serve(*[code] * 11, cited, final("30.0", 1, cited_doc_ids=["manual.md"])) as (client, seen):
        config_ = config(checks=STRICT, inline_doc_max_chars=limit)
        result = agent.run_task(task(tmp_path), config_, client, tmp_path / "out")
        forked = branch.fork(result.directory, result.directory / "branch10", client,
                             guardrail=guard.Guard(STRICT, "q"))
    first = json.loads(seen[0]["body"])["messages"][1]["content"]
    shown = limit > 0
    assert ("shown in full above" in first) is shown and ('<document name="manual.md">' in first) is shown
    for directory in (result.directory, result.directory / "branch10"):
        assert (directory / "trace/given_documents.json").exists() is shown
    assert (result.answer is not None) is shown
    assert (forked["answer"] is not None) is shown


MANUAL_LIKE = ("7.3 Fees\nThe rate is 7.7%-8.3% for volumes of 100k-1m, at 3-5 days.\n"
               "Call 555 for merchant 8062. A refund is -0.5 EUR.\n")


@pytest.mark.parametrize("value,passes", [
    ("7.3", True), ("7.7", True), ("8.3", True), ("8062", True), ("555", True), ("-0.5", True),
    ("5", True), ("100", True),
    ("730", False), ("770", False), ("-8.3", False), ("-5", False), ("0.5", False),
    ("7", False), ("8000", False), ("5 million", False),
])
def test_a_number_of_a_given_document_counts_only_as_written(tmp_path, value, passes):
    """2.7 #108: as a claim and as the answer."""
    made = given(run_of(tmp_path, ("x", "ok\n", None)), ("manual.md", MANUAL_LIKE))
    failed = kinds(made, claims=[claim(value)], answer=value)
    assert failed == ([] if passes else ["answer_number_never_seen", "value_not_in_output"])


def test_typed_numbers_declared_scales_and_tool_outputs(tmp_path):
    documents = ("manual.md", MANUAL_LIKE)
    for number, expected in (("555", []), ("556", ["literal_in_code"])):
        made = given(run_of(tmp_path / number, (f"print({number})", f"{number}\n", None)), documents)
        assert kinds(made, claims=[claim(number)], answer=number) == expected
    made = given(run_of(tmp_path / "scale", ("x", "ok\n", None)), documents)
    assert kinds(made, claims=[claim("8062", transform="thousand")]) == ["value_not_in_output"]
    # a tool output keeps its rules: rounding and the percent form
    made = given(run_of(tmp_path / "out", ("x", "rate 0.07299\n", None)), documents)
    assert kinds(made, claims=[claim("7.30")], answer="7.30") == []
    # and the rest is as strict as before
    made = given(run_of(tmp_path / "bad", ("boom", "E 7.3\n", "code_error")), documents)
    assert kinds(made, claims=[claim("7.3")], cited_doc_ids=["fees.md"]) == [
        "bad_step", "bad_step", "unseen_doc"]
