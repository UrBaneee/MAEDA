import pytest

from maeda_v2 import budget, final_answer, guardrail_status as g, run_header, shared_names as n
from maeda_v2 import terminal as t
from maeda_v2 import tool_errors


def limits(**kw):
    base = dict(max_tokens=1_000_000, max_cost_usd=1.0, final_reserve_tokens=0,
                final_reserve_usd=0.0, max_output_tokens=100, wall_clock_guard_s=600)
    return budget.Limits(**{**base, **kw})


PRICES = budget.Prices(input=1.0, cached_input=0.5, output=2.0)


def test_missing_usage_is_estimated_not_zero():
    b = budget.Budget(limits(), PRICES)
    entry = b.charge(None, request_chars=1000)
    assert entry["estimated"] and entry["prompt_tokens"] == 501
    assert entry["completion_tokens"] == 100 and b.cost_usd > 0


def test_cached_tokens_are_priced_separately():
    b = budget.Budget(limits(), PRICES)
    b.charge({"prompt_tokens": 1000, "cached_prompt_tokens": 1000, "completion_tokens": 0}, 0)
    assert b.cost_usd == pytest.approx(0.0005)


def test_forced_final_by_step_and_by_cost():
    b = budget.Budget(limits(max_steps=3), PRICES)
    assert not b.must_force_final()
    b.steps = 2
    assert b.must_force_final()
    b = budget.Budget(limits(max_cost_usd=0.001, final_reserve_usd=0.0009), PRICES)
    assert b.must_force_final()


def test_terminal_rules():
    assert t.resolve(accepted=True).state == t.SUCCESS
    assert t.resolve(limit=t.STEP_LIMIT) == t.Terminal(t.INCOMPLETE, "step_limit")
    assert t.resolve(rejected_draft=True).detail == "final_refusal"
    interrupted = t.resolve(rejected_draft=True, limit=t.STEP_LIMIT)
    assert (interrupted.state, interrupted.detail) == (t.SAFE_REFUSAL,
                                                       "retry_interrupted:step_limit")
    env = t.resolve(environment="model_call_failed", rejected_draft=True)
    assert env.state == t.ENVIRONMENT_ERROR and env.had_rejected_draft
    with pytest.raises(ValueError):
        t.resolve()


@pytest.mark.parametrize("text,finish", [
    ("", "stop"), (None, "stop"), ('{"passed": tr', "stop"), ('{"passed": "false"}', "stop"),
    ('{"passed": true}', "length"), ('{"verdict": 1}', "stop"), ("[true]", "stop"),
])
def test_bad_judge_output_is_unverified(text, finish):
    assert g.parse_judge(text, finish)[0] == g.UNVERIFIED


def test_judge_status_and_deterministic_priority():
    assert g.parse_judge('{"passed": false}', "stop")[0] == g.FAIL
    assert g.combine(["sign mismatch"], g.UNVERIFIED) == g.FAIL
    assert g.combine([], None) == g.UNVERIFIED
    assert g.combine([], g.PASS) == g.PASS


def test_final_answer_schema():
    ok = {"answer": "42", "explanation": "", "supporting_steps": [1],
          "cleaning_decision": {"cleaned": False, "method": "none", "reason": "clean"}}
    assert final_answer.validate(ok) == []
    assert "cleaning_decision" not in final_answer.scoring_view(ok)
    for bad in ({**ok, "answer": " "}, {**ok, "extra": 1}, {**ok, "supporting_steps": [True]},
                {**ok, "supporting_steps": [0]}, {"answer": "1"}, None):
        assert final_answer.validate(bad), bad


def test_unregistered_error_code_is_loud():
    assert tool_errors.classify("INVALID_FILTER") == tool_errors.CORRECTABLE
    assert tool_errors.classify("RETRIEVAL_TIMEOUT") == tool_errors.RECOVERABLE
    with pytest.raises(tool_errors.UnregisteredToolError):
        tool_errors.classify("SOMETHING_NEW")


def header_fields(**kw):
    base = dict(run_uid="0" * 32, benchmark="dabstep", question_id="1", trial=1, arm="v2",
                cleaner_mode="force_off", retrieval_mode="force_off", config_frozen=False,
                strict_mode=True, model="m", sampling_params={"temperature": 0},
                limits={"max_tokens": 1}, prices={}, sandbox_image_id="sha256:x",
                manifest_sha256="x", code={"commit": "x", "dirty": False},
                glossary={"status": "missing"}, cleaner_has_w5=False)
    return {**base, **kw}


def test_run_header():
    header = run_header.build(**header_fields())
    assert header["reading_rules_version"] == "1"
    assert header["switch_semantics_version"] == "2" and header["config_frozen"] is False
    for bad in (dict(model={"api_key": "x"}), dict(model="sk-abc"), dict(cleaner_mode="on"),
                dict(glossary={})):
        with pytest.raises(ValueError):
            run_header.build(**header_fields(**bad))


def test_cache_key_and_identifiers():
    uid = n.new_run_uid()
    parent = n.clean_call_id(uid, 1)
    for op in n.CHILD_TOOLS:
        assert n.RUN_ID_RE.match(n.child_run_id(parent, op))
    key = dict(input_sha256="a", input_name="v0.csv", planner_mode="llm", max_rounds=1,
               quality_contract_version="2", cleaner_build={"commit": "c", "dirty": False},
               planner_config_fingerprint="f")
    one = n.cache_key(intent={"dataset_path": "/a/v0.csv", "q": 1}, **key)
    assert one == n.cache_key(intent={"dataset_path": "/b/v0.csv", "q": 1}, **key)
    assert one != n.cache_key(intent={"dataset_path": "/a/v0.csv", "q": 2}, **key)
    changed = {"dataset_path": "/a/v0.csv", "q": 1, "constraints": {"permissions": {}}}
    assert one != n.cache_key(intent=changed, **key)
    for dirty in (True, None):
        with pytest.raises(ValueError):
            n.cache_key(intent=None, **{**key, "cleaner_build": {"commit": None, "dirty": dirty}})


@pytest.mark.parametrize("text,code", [
    ("Error executing tool search_documents: INVALID_FILTER: field=region", "INVALID_FILTER"),
    ("RETRIEVAL_TIMEOUT: stage=embedding", "RETRIEVAL_TIMEOUT"),
    ("Error executing tool search_documents: 1 validation error for Args", "invalid_arguments"),
    ("Error executing tool x: boom INVALID_FILTER: echoed", "uncoded_tool_error"),
    ("Unknown tool: x", "uncoded_tool_error"),
])
def test_code_from_error_text(text, code):
    assert tool_errors.code_from_error_text(text) == code
    tool_errors.classify(code)
