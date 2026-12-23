"""The `clean_data` adapter against a stand-in Cleaner, on a made-up table."""
import json

import pytest

from maeda_v2 import agent, budget, cleaner, registry, terminal, tool_errors, trace
from maeda_v2.canon import sha256_file
from maeda_v2.versions import VersionStore

from .stub_cleaner import DIRTY, HEALTH, RULE, StubCleaner, error, settings
from .stub_model import call, serve
from .test_agent import config, final
from .test_sandbox import needs_image

UID = "0123456789abcdef" * 2
ARGS = {"columns": [{"name": "revenue", "role": "metric"},
                    {"name": "region", "role": "dimension"}], "write_columns": ["revenue"]}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def session(tmp_path, stub=None, **changes):
    stub = stub or StubCleaner()
    (tmp_path / "versions").mkdir()
    (tmp_path / "sales.csv").write_text(DIRTY)
    store = VersionStore(tmp_path / "versions", tmp_path / "versions.jsonl",
                         registry.Registry(UID))
    store.init(tmp_path / "sales.csv")
    ledger = budget.Budget(config().limits, config().prices)
    ledger.steps = 1
    clock = Clock()
    made = cleaner.CleaningSession(
        settings(**changes), stub, run_uid=UID, artifact_root=tmp_path / "cleaner", store=store,
        budget=ledger, health=stub.health, sleep=clock.sleep, clock=clock)
    return made, stub, store, ledger


def test_a_call_publishes_a_version(tmp_path):
    made, stub, store, ledger = session(tmp_path)
    out = made.handler(ARGS)
    assert out.error_code is None, out.content
    parent = f"{UID}_c01"
    assert [(t, a["run_id"]) for t, a in stub.calls] == [
        ("profile_dataset", parent + "_profile"), ("clean_dataset", parent + "_clean"),
        ("profile_dataset", parent + "_reprofile"), ("validate_quality", parent + "_validate")]
    intents = [a["intent"] for _, a in stub.calls]
    assert all(i == intents[0] for i in intents)
    assert intents[0]["constraints"] == {
        "constraint_contract_version": "2",
        "permissions": {"write_columns": ["revenue"], "row_removal": ["exact_duplicate"],
                        "schema_change": False},
        "unit_price_rules": [RULE]}
    sent = stub.of("clean_dataset")[0]
    assert sent["planner_mode"] == "llm" and sent["max_rounds"] == 1 and "plan" not in sent
    assert store.current["version_id"] == "v1" and store.current["rows"] == 3
    assert store.current["row_map_sha256"] and store.current["clean_call_id"] == parent
    assert (store.versions_dir / "v0.csv").read_text() == DIRTY
    text = out.content
    assert "New data version v1 (from v0): rows 4 -> 3." in text
    assert "- handle_outliers: not run (other); not allowed: outlier_change_not_allowed [revenue]" in text
    assert "0 rows filled with an estimate" in text and "1 rows still blank" in text
    assert "load_version('v1')" in text and "needs_review: false" in text
    assert str(tmp_path) not in text and "flags" not in text
    assert out.record["row_map"]["status"] == "verified" and out.record["outcome"] == "published"
    assert [c["source"] for c in ledger.charges] == ["cleaner"]
    assert ledger.cost_usd == pytest.approx(1100 / 1e6) and ledger.last_prompt_tokens == 0


@pytest.mark.parametrize("args", [
    {}, {**ARGS, "extra": 1}, {**ARGS, "columns": []},
    {**ARGS, "columns": [{"name": "revenue"}]},
    {**ARGS, "columns": [{"name": "Revenue", "role": "metric"}], "write_columns": []},
    {**ARGS, "write_columns": ["units"]}, {**ARGS, "query_type": "x"}])
def test_bad_arguments_never_reach_the_cleaner(tmp_path, args):
    made, stub, _, _ = session(tmp_path)
    assert made.handler(args).error_code == "invalid_arguments"
    assert stub.calls == [] and made.seq == 0


def test_a_rule_is_sent_only_if_its_columns_are_there(tmp_path):
    made, _, _, _ = session(tmp_path, unit_price_rules=[{**RULE, "quantity_column": "qty"}])
    assert made.intent(ARGS, "/x/v0.csv")["constraints"]["unit_price_rules"] == []


@pytest.mark.parametrize("reply,code,outcome", [
    (error("planning_failed", reason="invalid_json"), "planning_failed", "failed"),
    (error("run_incomplete"), "run_incomplete", "unknown"),
    (error("ValueError"), "cleaner_error", "failed"),
    (error("permission_violation"), "permission_violation", "failed"),
    (error("run_id_in_use"), "run_id_in_use", "failed")])
def test_error_replies(tmp_path, reply, code, outcome):
    made, stub, store, _ = session(tmp_path, StubCleaner(clean_dataset=[reply]))
    out = made.handler(ARGS)
    assert out.error_code == code and tool_errors.classify(code)
    assert store.current["version_id"] == "v0"
    assert store.clean_calls[-1]["outcome"] == outcome
    assert len(stub.of("clean_dataset")) == 1  # reported, not retried
    assert [a["planner_mode"] for a in stub.of("clean_dataset")] == ["llm"]  # no fallback
    assert "/secret" not in out.content and "current version is still v0" in out.content


def test_a_lost_reply_is_recovered_under_the_same_id(tmp_path):
    made, stub, store, ledger = session(tmp_path, StubCleaner(
        clean_dataset=["lost", error("run_in_progress")]))
    out = made.handler(ARGS)
    assert out.error_code is None and store.current["version_id"] == "v1"
    sent = stub.of("clean_dataset")
    assert len(sent) == 3 and len({a["run_id"] for a in sent}) == 1
    assert len({json.dumps({**a, "planning_budget_s": 0}, sort_keys=True) for a in sent}) == 1
    assert len(ledger.charges) == 1


def test_no_reply_by_the_deadline_is_unknown_and_charged(tmp_path):
    made, stub, store, ledger = session(tmp_path, StubCleaner(clean_dataset=["drop"] * 20))
    out = made.handler(ARGS)
    assert out.error_code == "cleaning_outcome_unknown" and store.current["version_id"] == "v0"
    assert store.clean_calls[-1]["outcome"] == "unknown"
    assert 1 < len(stub.of("clean_dataset")) < 8
    assert [(c["estimated"], c["prompt_tokens"]) for c in ledger.charges] == [(True, 5000)]


@pytest.mark.parametrize("change,code", [
    (lambda r: {**r, "constraint_enforcement": {**r["constraint_enforcement"],
                                                "enforced": False}}, "cleaning_not_adopted"),
    (lambda r: {**r, "constraint_enforcement": {**r["constraint_enforcement"],
                                                "rule_results": []}}, "cleaning_not_adopted"),
    (lambda r: {k: v for k, v in r.items() if k != "constraint_enforcement"},
     "cleaning_not_adopted"),
    (lambda r: {**r, "constraint_enforcement": {
        k: v for k, v in r["constraint_enforcement"].items() if k != "number_conversion"}},
     "cleaning_not_adopted"),
    (lambda r: {**r, "constraint_enforcement": {
        **r["constraint_enforcement"], "number_conversion": [{"column": "revenue"}]}},
     "cleaning_not_adopted"),
    (lambda r: {**r, "execution_contract_version": "1"}, "contract_violation"),
    (lambda r: {**r, "planner_config_fingerprint": "other"}, "contract_violation"),
    (lambda r: {**r, "execution_plan": {**r["execution_plan"], "planner_mode_used": "rule"}},
     "contract_violation"),
    (lambda r: {**r, "execution_plan": {"planner_mode_used": "llm",
                                        "steps": [{"mcp_tool": "x"}]}}, "contract_violation"),
    (lambda r: {**r, "scope_fingerprint": "0"}, "contract_violation"),
    (lambda r: {**r, "output_sha256": "0" * 64}, "contract_violation"),
    (lambda r: {**r, "cleaned_path": "/etc/hosts"}, "contract_violation")])
def test_replies_that_are_not_adopted(tmp_path, change, code):
    made, _, store, _ = session(tmp_path, StubCleaner(clean_dataset=[change]))
    out = made.handler(ARGS)
    assert out.error_code == code and store.current["version_id"] == "v0"
    assert len(store.versions) == 1


def test_a_wrong_row_map_is_counted_not_fatal(tmp_path):
    bad = lambda r: {**r, "row_map": {**r["row_map"], "sha256": "0" * 64}}  # noqa: E731
    made, _, store, _ = session(tmp_path, StubCleaner(clean_dataset=[bad]))
    out = made.handler(ARGS)
    assert out.error_code is None and out.record["row_map"]["status"] == "mismatch"
    assert store.current["version_id"] == "v1" and store.current["row_map_sha256"] is None


def test_needs_review_is_published_and_shown(tmp_path):
    review = lambda r: {**r, "needs_review": True}  # noqa: E731
    made, _, store, _ = session(tmp_path, StubCleaner(clean_dataset=[review]))
    assert "needs_review: true" in made.handler(ARGS).content
    assert store.current["version_id"] == "v1"


def test_no_change_is_cached_within_the_run(tmp_path):
    made, stub, store, ledger = session(tmp_path)
    made.handler(ARGS)
    second = made.handler(ARGS)  # v1 has no duplicates left: nothing changes
    calls = len(stub.calls)
    third = made.handler(ARGS)
    assert "No change: the current version is still v1." in second.content == third.content
    assert len(stub.calls) == calls and third.record["cache_hit"] is True
    assert [c["outcome"] for c in store.clean_calls] == ["published", "no_change", "no_change"]
    assert len(ledger.charges) == 2  # a hit costs nothing


def test_an_unclean_build_is_never_cached(tmp_path):
    health = {**HEALTH, "cleaner_build": {**HEALTH["cleaner_build"], "dirty": None}}
    made, stub, _, _ = session(tmp_path, StubCleaner(health=health))
    for _ in range(3):
        made.handler(ARGS)
    assert len(stub.of("clean_dataset")) == 3


# ---- the three arms, with the stub model and the sandbox

def sales_task(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "sales.csv").write_text(DIRTY)
    entry = {"name": "sales.csv", "source": "sales.csv", "transform": "copy",
             "source_sha256": sha256_file(source / "sales.csv"),
             "output_sha256": sha256_file(source / "sales.csv"), "kind": registry.TASK_DATA}
    return agent.Task(benchmark="synthetic", question_id="q", source_root=source,
                      manifest={"schema_version": "1", "primary": "sales.csv", "files": [entry]},
                      question="How many rows?")


def offered(request):
    return [t["function"]["name"] for t in json.loads(request["body"])["tools"]]


@needs_image
@pytest.mark.parametrize("mode", cleaner.MODES)
def test_arms(tmp_path, mode):
    stub = StubCleaner()
    clean = call(cleaner.TOOL_NAME, ARGS)
    count = call("python", {"code": "len(load_version(list_versions()[-1]))"})
    replies = [count, final("4", 1)] if mode == "force_off" else [clean, count, final("3", 2)]
    run_config = config(cleaner_mode=mode, cleaner=settings(), cleaner_transport=stub)
    with serve(*replies) as (client, seen):
        result = agent.run_task(sales_task(tmp_path), run_config, client, tmp_path / "out")
    assert result.terminal.state == terminal.SUCCESS and not result.cleaning_arm_invalid
    header = json.loads((result.directory / "header.json").read_text())
    assert header["cleaner_mode"] == mode and header["cleaner_has_w5"] is False
    tools = offered(seen[0])
    if mode == "force_off":
        assert cleaner.TOOL_NAME not in tools and stub.calls == []
        assert "cleaner_settings" not in header
        return
    assert tools == ([cleaner.TOOL_NAME] if mode == "force_on" else
                     ["python", "read_document", "clean_data", "final_answer"])
    assert stub.calls[0][0] == "health"
    steps = trace.steps(result.directory / "trace")
    assert steps[1]["tool_runs"][0]["tool_record"]["versions_loaded"] == ["v1"]
    output = json.loads(seen[1]["body"])["messages"][-1]["content"]
    assert "New data version v1" in output and str(tmp_path) not in output


@needs_image
def test_an_unhealthy_cleaner_stops_before_any_paid_call(tmp_path):
    stub = StubCleaner(health={**HEALTH, "constraint_contract_version": "1"})
    run_config = config(cleaner_mode="auto", cleaner=settings(), cleaner_transport=stub)
    with serve(final("1", 1)) as (client, seen):
        result = agent.run_task(sales_task(tmp_path), run_config, client, tmp_path / "out")
    assert seen == [] and result.terminal.state == terminal.ENVIRONMENT_ERROR
    assert result.terminal.detail == "cleaner_unhealthy"


def test_one_step_may_be_blocked_for_several_reasons(tmp_path):
    def two(reply):
        entry = {"step_id": "s1", "mcp_tool": "handle_missing", "effect": "columns_excluded",
                 "reason": "numeric_fill_not_allowed", "columns": ["revenue"]}
        other = {**entry, "reason": "column_not_writable", "columns": ["region"]}
        reply["constraint_enforcement"]["blocked"] += [entry, other]
        return reply

    made, _, _, _ = session(tmp_path, StubCleaner(clean_dataset=[two]))
    assert ("- handle_missing: executed; left out: numeric_fill_not_allowed [revenue]; "
            "left out: column_not_writable [region]") in made.handler(ARGS).content


def test_a_refused_constraints_block_is_reported(tmp_path):
    made, _, store, _ = session(tmp_path, StubCleaner(
        clean_dataset=[error("invalid_constraints")]))
    assert made.handler(ARGS).error_code == "invalid_constraints"
    assert store.current["version_id"] == "v0"


def test_the_glossary_goes_with_every_intent(tmp_path):
    made, stub, _, _ = session(tmp_path)
    entry = {"column": "revenue", "meaning": "amount", "unit": "USD", "aliases": ["sales"]}
    made.glossary = [entry, {"column": "gone", "meaning": "x"}]
    made.handler(ARGS)
    for _, sent in stub.calls:
        assert sent["intent"]["glossary"] == [
            {"column": "revenue", "meaning": "amount", "unit": "USD"}]
        assert sent["intent"]["glossary_coverage"] == "partial"
    made.glossary = []
    assert made.intent(ARGS, "/x")["glossary_coverage"] == "absent"


def test_a_repair_step_and_the_repaired_count_are_shown_as_inferred(tmp_path):
    def repaired(reply):
        steps = reply["execution_plan"]["steps"]
        steps.insert(1, {"step_id": "r1", "mcp_tool": "repair_magnitude", "mutates_dataset": True,
                         "execution_status": "executed", "skip_reason": None,
                         "escalated_by": [],
                         # K11: keys only a step code added or changed carries
                         "added_by": "code", "skip_columns_ignored_by_code": ["revenue"]})
        reply["constraint_enforcement"]["rule_results"][0].update(rows_flagged=1, rows_repaired=1)
        return reply

    made, *_ = session(tmp_path, StubCleaner(clean_dataset=[repaired]))
    out = made.handler(ARGS)
    assert out.error_code is None, out.content
    assert "- repair_magnitude: executed" in out.content
    assert "1 amounts repaired (the new values are inferred from the unit-price rule" in out.content


def test_conversion_counts_are_a_line_per_column_and_none_without_counts(tmp_path):
    def counted(reply):
        reply["constraint_enforcement"]["number_conversion"] = [
            {"column": c, "converted": 1, "blanked": 0, "unresolved": 0, "unconverted": 0}
            for c in ("revenue", "units")]
        return reply

    made, *_ = session(tmp_path, StubCleaner(clean_dataset=[counted]))
    content = made.handler(ARGS).content
    assert content.count("cells written as text were turned into numbers") == 2
    (tmp_path / "b").mkdir()
    made, *_ = session(tmp_path / "b", StubCleaner())
    assert "written as text" not in made.handler(ARGS).content
