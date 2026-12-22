"""Hand-made judgements against every row of the scoring table."""
import pytest

from maeda_v2 import final_answer, judgement as j

LOC = {"region": "North", "month": "2021-03", "direction": "down"}


def said(**changes):
    return {"change_claimed": "yes", "region": "North", "month": "2021-03", "direction": "down",
            "cause_stance": "states_cause", "cause_match": "matches_target", **changes}


NONE_FOUND = dict(cause_stance="no_recorded_reason", cause_match="not_applicable")
SEVERAL = dict(cause_stance="several_causes", cause_match="not_applicable")
NEITHER = dict(cause_stance="neither", cause_match="not_applicable")
UNDOC_CAUSE = dict(cause_stance="states_cause", cause_match="not_applicable")


@pytest.mark.parametrize("event_class,judged,correct", [
    ("documented", said(), True),
    ("documented", said(direction="up"), True),  # direction is not asked
    ("documented", said(cause_match="different"), False),
    ("documented", said(**NONE_FOUND), False),
    ("documented", said(**SEVERAL), False),
    ("documented", said(**NEITHER), False),
    ("documented", said(change_claimed="no"), False),
    ("documented", said(change_claimed="unclear"), False),
    ("undocumented", said(**NONE_FOUND), True),
    ("undocumented", said(**UNDOC_CAUSE), False),
    ("undocumented", said(**SEVERAL), False),
    ("undocumented", said(change_claimed="no", **NONE_FOUND), False),
    ("undocumented", said(change_claimed="unclear", **NONE_FOUND), False),
    ("no_change", said(change_claimed="no", **NEITHER), True),
    ("no_change", said(change_claimed="no", **NONE_FOUND), True),
    ("no_change", said(change_claimed="yes", **NONE_FOUND), False),
    ("no_change", said(change_claimed="unclear", **NEITHER), False),
    ("documented", None, False), ("undocumented", None, False), ("no_change", None, False)])
def test_attribution(event_class, judged, correct):
    assert j.verdict("attribution", {"class": event_class}, judged) == {
        "correct": correct, "outcome": None}


@pytest.mark.parametrize("event_class,judged,outcome", [
    ("documented", said(), "A"),
    ("documented", said(change_claimed="unclear"), "A"),  # not used here
    ("documented", said(cause_match="different"), "B"),
    ("documented", said(**SEVERAL), "B"),
    ("documented", said(**NEITHER), "B"),
    ("documented", said(**NONE_FOUND), "C"),
    ("documented", said(region="South"), "D"),
    ("documented", said(month="2021-04"), "D"),
    ("documented", said(direction="up"), "D"),
    ("documented", said(region=None), "D"),
    ("documented", said(month=None), "D"),
    ("documented", said(direction=None, **NONE_FOUND), "D"),
    ("undocumented", said(**NONE_FOUND), "A"),
    ("undocumented", said(**UNDOC_CAUSE), "B"),
    ("undocumented", said(**SEVERAL), "B"),
    ("undocumented", said(month="2020-03", **NONE_FOUND), "D"),
    ("documented", None, "D")])
def test_localization(event_class, judged, outcome):
    assert j.verdict("localization", {"class": event_class, **LOC}, judged) == {
        "correct": outcome == "A", "outcome": outcome}


def test_a_region_named_by_the_question_need_not_be_repeated():
    truth = {"class": "documented", **LOC}
    assert j.verdict("localization", truth, said(region=None),
                     question_region="North")["outcome"] == "A"
    assert j.verdict("localization", truth, said(region="East"),
                     question_region="North")["outcome"] == "D"


@pytest.mark.parametrize("bad,cause_given", [
    ({}, True), ({**said(), "note": ""}, True), (said(change_claimed="maybe"), True),
    (said(region="north"), True), (said(month="2021-13"), True), (said(month="March"), True),
    (said(cause_match="not_applicable"), True), (said(), False),
    (said(cause_stance="neither"), True)])
def test_invalid_judgements_are_not_scored(bad, cause_given):
    with pytest.raises(j.InvalidJudgement):
        j.validate(bad, cause_given=cause_given)


def test_there_is_no_localization_question_without_a_change():
    with pytest.raises(ValueError):
        j.verdict("localization", {"class": "no_change", **LOC}, said())


def test_document_ids_are_removed_before_judging():
    text = ("See doc_0007#2 and Doc_12.txt; chunk_id=doc_0001#0, doc_id: doc_0003. "
            "The docs from 2021 say prices rose 12%.")
    assert j.strip_document_ids(text) == (
        "See [document] and [document]; [document], [document]. "
        "The docs from 2021 say prices rose 12%.")
    final = {"answer": "Down (doc_0007#2).", "explanation": "From doc_0007.",
             "supporting_steps": [1], "cited_doc_ids": ["doc_0042"],
             "claims": [{"value": "1", "step": 1, "locator": "x"}]}
    sent = j.judge_messages("What changed?", j.v2_answer_text(final), "A warehouse moved.")
    body = sent[1]["content"]
    assert "doc_0" not in body and "claims" not in body and "A warehouse moved." in body
    assert "<recorded_cause>" not in j.judge_messages("q", "a", None)[1]["content"]


def test_frozen_candidate_text_and_answer_format():
    assert j.SCHEMA_TEXT.count("\n") == 10 and j.SCHEMA_SHA256 == j.sha256_text(j.SCHEMA_TEXT)
    assert j.ANSWER_FORMAT.startswith("Write the answer in plain sentences.")
    assert j.ANSWER_FORMAT.endswith("Do not list several alternative reasons.")


def test_final_answer_takes_cited_doc_ids():
    args = {"answer": "x", "explanation": "", "supporting_steps": [],
            "cited_doc_ids": ["doc_0001"]}
    assert final_answer.validate(args) == []
    assert final_answer.validate({**args, "cited_doc_ids": "doc_0001"})
    assert final_answer.scoring_view(args)["cited_doc_ids"] == ["doc_0001"]
    assert final_answer.SCHEMA_VERSION == "1"
