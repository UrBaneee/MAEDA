"""The ReAct loop against the local stub and the formal sandbox, on synthetic data."""
import json

import pytest

from maeda_v2 import agent, budget, citations, guard, prompt, terminal, trace

from .helpers import MANUAL, make_manifest, make_sources
from .stub_model import call, serve
from .test_protocol import FakeModel
from .test_sandbox import needs_image


def config(**kw):
    limits = budget.Limits(max_tokens=10_000_000, max_cost_usd=10, final_reserve_tokens=0,
                           final_reserve_usd=0, max_output_tokens=1000, wall_clock_guard_s=600,
                           max_steps=kw.pop("max_steps", 20))
    values = dict(model="stub-model", sampling_params={"temperature": 0},
                  prices=budget.Prices(1, 1, 1), limits=limits, output_limit_chars=4000,
                  doc_output_limit_chars=20000, inline_doc_max_chars=0, cell_timeout_s=60)
    return agent.RunConfig(**{**values, **kw})


def task(tmp_path, **kw):
    source = make_sources(tmp_path / "source")
    return agent.Task(benchmark="synthetic", question_id="q1", source_root=source,
                      manifest=make_manifest(source), guidelines="A number.",
                      question="What is the total amount?", **kw)


def final(value, step, **extra):
    return call("final_answer", {
        "answer": value, "explanation": "", "supporting_steps": [step],
        "claims": [{"value": value, "step": step, "locator": "stdout"}],
        "cleaning_decision": {"cleaned": False, "method": "none", "reason": "not needed"},
        **extra})


def load(directory, name):
    return json.loads((directory / name).read_text())


@needs_image
def test_full_run(tmp_path):
    code = "load_version('v0').amount.sum()"
    with serve(call("python", {"code": code}), final("30.0", 1)) as (client, seen):
        result = agent.run_task(task(tmp_path), config(), client, tmp_path / "out")
    assert result.terminal.state == terminal.SUCCESS and result.answer["answer"] == "30.0"
    directory = result.directory

    header = load(directory, "header.json")
    assert header["glossary"] == {"status": "missing"}
    assert header["cleaner_mode"] == header["retrieval_mode"] == "force_off"
    assert header["sampling_params"] == {"temperature": 0, "max_tokens": 1000}
    scoring = load(directory, "scoring.json")
    assert scoring["answer"]["answer"] == "30.0" and "cleaning_decision" not in scoring["answer"]

    first = json.loads(seen[0]["body"])
    user = first["messages"][1]["content"]
    assert prompt.NO_GLOSSARY in user and "payments.csv" in user and '"null_ratio"' in user
    assert "read it with read_document" in user and MANUAL.strip() not in user
    assert str(tmp_path) not in json.dumps(first)
    assert [t["function"]["name"] for t in first["tools"]] == [
        "python", "read_document", "final_answer"]
    assert json.loads(seen[1]["body"])["messages"][-1]["content"] == "[step 1]\n30.0\n"

    for step, sent in enumerate(seen, 1):
        assert trace.restore_request(directory / "trace", step) == json.loads(sent["body"])
    record = trace.steps(directory / "trace")[0]
    ran = record["tool_runs"][0]["tool_record"]
    assert ran["versions_loaded"] == ["v0"] and ran["paths_opened"] == ["/versions/v0.csv"]
    checked = load(directory / "trace", "citations.json")
    assert [c["status"] for c in checked["claims"]] == ["found"]
    assert checked["supporting_steps"] == [{"step": 1, "status": "ok"}]


@needs_image
def test_documents_errors_and_citation_verdicts(tmp_path):
    def read(request_index, resource_id):
        return call("read_document", {"resource_id": resource_id}, f"c{request_index}")

    claims = [("999", 2, "none"), ("7", 3, "none"), ("5", 1, "none"), ("1", 9, "none"),
              ("50", 4, "percent")]
    answer = call("final_answer", {
        "answer": "999 and 123", "explanation": "", "supporting_steps": [2, 3, 9],
        "claims": [{"value": v, "step": s, "locator": "x", "transform": t}
                   for v, s, t in claims]})
    with serve(read(1, "res_0000000000000000"),
               call("python", {"code": "print(999)"}),
               call("python", {"code": "1/0"}),
               call("python", {"code": "0.25*2"}), answer) as (client, seen):
        result = agent.run_task(task(tmp_path), config(), client, tmp_path / "out")
    assert result.terminal.state == terminal.SUCCESS  # the check never gates
    steps = trace.steps(result.directory / "trace")
    assert [s["tool_runs"][0]["error_code"] for s in steps[:4]] == [
        "resource_denied", None, "code_error", None]
    assert load(result.directory / "trace", "denials.json")[0]["resource_id"].startswith("res_0")
    checked = load(result.directory / "trace", "citations.json")
    assert [c["status"] for c in checked["claims"]] == [
        "literal_in_code", "error_step", "error_step", "no_such_tool_step",
        "unverified_transform"]
    assert checked["numbers_without_claim"] == ["123"]


@needs_image
def test_document_inline_or_read(tmp_path):
    def document_id(seen):
        text = json.loads(seen[0]["body"])["messages"][1]["content"]
        return text.split("- res_")[1].split(":")[0]

    with serve(final("1", 1)) as (client, seen):
        agent.run_task(task(tmp_path / "a"), config(inline_doc_max_chars=1000, max_steps=1),
                       client, tmp_path / "a" / "out")
    user = json.loads(seen[0]["body"])["messages"][1]["content"]
    assert MANUAL.strip() in user and "shown in full above" in user

    class Reader:
        """Asks for the document whose id the initial message names."""
        def __init__(self, client, seen):
            self.client, self.seen, self.sent = client, seen, []

        def complete(self, request):
            self.sent.append(request)
            if len(self.sent) == 1:
                rid = "res_" + request["messages"][1]["content"].split("- res_")[1][:16]
                return {"message": {"role": "assistant", "content": "", "tool_calls": [
                    call("read_document", {"resource_id": rid})]}, "usage": None,
                    "model": "stub-model", "finish_reason": "tool_calls"}
            return self.client.complete(request)

    with serve(final("1", 1)) as (client, seen):
        reader = Reader(client, seen)
        result = agent.run_task(task(tmp_path / "b"), config(), reader, tmp_path / "b" / "out")
    assert result.terminal.state == terminal.SUCCESS
    assert reader.sent[1]["messages"][-1]["content"] == "[step 1]\n" + MANUAL


@needs_image
def test_forced_final_and_model_failure(tmp_path):
    with serve(call("python", {"code": "1"}), final("1", 1)) as (client, seen):
        result = agent.run_task(task(tmp_path / "a"), config(max_steps=2), client,
                                tmp_path / "a" / "out")
    assert result.terminal.state == terminal.SUCCESS
    forced = json.loads(seen[1]["body"])
    assert forced["tool_choice"] == {"type": "function", "function": {"name": "final_answer"}}
    assert [t["function"]["name"] for t in forced["tools"]] == ["final_answer"]

    with serve((500, {})) as (client, seen):
        result = agent.run_task(task(tmp_path / "b"), config(), client, tmp_path / "b" / "out")
    assert (result.terminal.state, result.answer) == (terminal.ENVIRONMENT_ERROR, None)
    assert load(result.directory, "scoring.json")["answer"] is None
    assert load(result.directory / "trace", "result.json")["budget"]["estimated_calls"] == 3


def test_no_sandbox_no_model_call(tmp_path):
    class Never:
        def complete(self, request):
            raise AssertionError("the model must not be called")

    result = agent.run_task(task(tmp_path), config(sandbox_image_id="sha256:" + "0" * 64),
                            Never(), tmp_path / "out")
    assert (result.terminal.state, result.terminal.detail) == (
        terminal.ENVIRONMENT_ERROR, "sandbox_unavailable")
    assert load(result.directory, "scoring.json")["terminal"]["state"] == "environment_error"


@pytest.mark.parametrize("text,value,found", [
    ("total 1,234.50", "1234.5", True), ("[100,200]", "200", True), ("-3", "3", False),
    ("v12 3.5.1", "12", False), ("name: North", "North", True),
])
def test_number_matching(text, value, found):
    assert citations._contains(text, value) is found


@needs_image
def test_two_calls_in_one_reply_share_the_step_and_its_citations(tmp_path):
    batch = [call("python", {"code": "print(111)"}, "a"),
             call("python", {"code": "print(20+2)"}, "b")]
    claims = [{"value": v, "step": 1, "locator": "x", "transform": "none"}
              for v in ("22", "111", "7")]
    answer = call("final_answer", {"answer": "22", "explanation": "", "supporting_steps": [1],
                                   "claims": claims})
    result = agent.run_task(task(tmp_path), config(), FakeModel(batch, answer), tmp_path / "out")
    assert result.terminal.state == terminal.SUCCESS
    checked = load(result.directory / "trace", "citations.json")
    assert [c["status"] for c in checked["claims"]] == ["found", "literal_in_code", "not_found"]


@needs_image
def test_a_task_that_asks_for_an_empty_answer_can_be_given_one(tmp_path):
    """2.7 #103: through the loop, the guard and scoring.json; nothing the model
    is sent differs from a task that does not ask for it."""
    empty = call("final_answer", {"answer": "", "explanation": "", "supporting_steps": [1]})
    checks = guard.Checks(bad_step="fail", value_not_in_output="fail", literal_in_code="fail",
                          unseen_doc="fail", answer_numbers="seen", literal_min_digits=3)
    sent = {}
    for name, ok in (("asked", True), ("not", False)):
        with serve(call("python", {"code": "print(len([1] * 7))"}), empty,
                   final("7", 1)) as (client, seen):
            result = agent.run_task(task(tmp_path / name, empty_answer_ok=ok),
                                    config(checks=checks), client, tmp_path / name / "out")
        sent[name] = [json.loads(s["body"]) for s in seen]
        assert load(result.directory, "scoring.json")["answer"]["answer"] == ("" if ok else "7")
        assert load(result.directory, "header.json").get("empty_answer_ok") is (ok or None)
    assert len(sent["asked"]) == 2 and len(sent["not"]) == 3
    for one, other in zip(sent["asked"], sent["not"]):
        assert one["messages"][0] == other["messages"][0] and one["tools"] == other["tools"]


@needs_image
def test_the_model_is_told_of_a_failure_behind_a_long_output(tmp_path):
    """2.7 #104, in the formal sandbox: an error after more output than is shown,
    one past the byte cap, a cut output without an error, and a short error."""
    cells = ["print('A' * 6100)\n1 / 0", "print('A' * 2_100_000)\nraise KeyError('gone')",
             "print('A' * 2_100_000)", "print('A' * 6100)", "1 / 0"]
    with serve(*[call("python", {"code": c}) for c in cells], final("7", 4)) as (client, seen):
        agent.run_task(task(tmp_path), config(output_limit_chars=1000), client, tmp_path / "out")
    said = [json.loads(s["body"])["messages"][-1]["content"] for s in seen[1:]]
    assert said[0].endswith("\n[this step failed: ZeroDivisionError: division by zero]")
    assert said[1].endswith("\n[this step failed: KeyError: 'gone']")
    assert said[2].endswith("no error was raised]")
    assert said[3].endswith("characters shown]")  # nothing failed: as before
    assert said[4].endswith("ZeroDivisionError: division by zero\n")  # not cut: as before
    assert "[this step failed" not in said[4]
