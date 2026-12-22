"""The retrieval adapter against a stand-in server with the shapes of JJ.1."""
import json

import pytest

from maeda_v2 import agent, budget, retrieval, terminal
from maeda_v2.transport import ToolCallError, TransportError

from .stub_model import call, serve
from .test_agent import config, final, task
from .test_sandbox import needs_image

UID = "0123456789abcdef" * 2
HIT = {"chunk_id": "doc_0007#2", "doc_id": "doc_0007", "regions": ["North"],
       "time_window": {"start": "2024-03-01", "end": "2024-03-31"},
       "retrieval_source": "both", "rrf_score": 0.031, "bm25_score": 4.5, "vector_score": 0.6,
       "rerank_score": None, "truncated": False, "content": "Prices rose 12% in March."}
REPLY = {"candidates_in_scope": 14, "retrieval_mode": "hybrid", "embedding_provider": "openai",
         "embedding_model": "text-embedding-3-small", "reranker_provider": None,
         "degraded_reason": None, "embed_tokens": 18, "rerank_calls": 0, "rerank_tokens": 0,
         "unknown_exclude_ids": [], "chunks": [HIT]}
READ = {"missing_chunk_ids": ["doc_0001#9"],
        "chunks": [{**{k: HIT[k] for k in ("chunk_id", "doc_id", "regions", "time_window")},
                    "prev_chunk_id": "doc_0007#1", "next_chunk_id": None, "truncated": True,
                    "content": "Prices rose"}]}


def settings(**changes):
    return retrieval.Settings(**{
        "db_path": "/secret/docstore.db", "index_dir": "/secret/index",
        "trace_db_path": "/secret/trace.db", "embedding_provider": "openai",
        "embedding_model": "text-embedding-3-small", "vector_dimension": 1536,
        "reranker_provider": "none", "reranker_model": "none", "call_timeout_s": 20,
        "embed_usd_per_mtok": 1, "rerank_usd_per_mtok": 2, "unknown_rerank_tokens": 500,
        **changes})


def failed(code, retryable):
    return ToolCallError(f"Error executing tool search_documents: {code}: "
                         f"retryable={'true' if retryable else 'false'}; see /secret/index")


class StubRag:
    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def call(self, tool, arguments, timeout_s):
        self.calls.append((tool, arguments, timeout_s))
        action = self.script.pop(0) if self.script else (
            REPLY if tool == "search_documents" else READ)
        if isinstance(action, Exception):
            raise action
        return json.loads(json.dumps(action))


def session(*script, **changes):
    stub = StubRag(*script)
    ledger = budget.Budget(config().limits, config().prices)
    return retrieval.RetrievalSession(settings(**changes), stub, run_uid=UID,
                                      budget=ledger), stub, ledger


def test_adapter_fields_are_added_and_operational_fields_removed():
    made, stub, ledger = session()
    out = made.search_handler({"query": "price change", "region": "North"})
    assert out.error_code is None and out.output_limit == 24_000
    tool, sent, timeout = stub.calls[0]
    assert set(sent) == {"input"} and timeout == 20
    assert sent["input"]["client_call_id"] == f"{UID}_r01" and sent["input"]["attempt"] == 1
    assert sent["input"]["max_chars"] == 1200 and sent["input"]["index_dir"] == "/secret/index"
    assert "chunk_id=doc_0007#2" in out.content and HIT["content"] in out.content
    for word in ("secret", "openai", "hybrid", "0.031", UID, "embed"):
        assert word not in out.content
    start, end = out.record["content_spans"][0]
    assert out.content[start:end] == HIT["content"]
    assert [(c["embed_tokens"], c["estimated"]) for c in ledger.charges] == [(18, False)]
    assert ledger.cost_usd == pytest.approx(18 / 1e6) and ledger.tokens == 0

    read = made.read_handler({"chunk_ids": ["doc_0007#2", "doc_0001#9"]})
    sent = stub.calls[1][1]["input"]
    assert sent["client_call_id"] == f"{UID}_r02" and sent["max_chars"] == 2000
    assert "attempt" not in sent and "embedding_provider" not in sent
    assert "Missing chunk ids: doc_0001#9" in read.content and "(truncated)" in read.content
    assert len(ledger.charges) == 1  # reading calls no service


@pytest.mark.parametrize("args", [
    {}, {"query": "  "}, {"query": "a" * 1001}, {"query": "a", "top_k": 9},
    {"query": "a", "region": "north"}, {"query": "a", "time_window": {"start": "2024-01-01"}},
    {"query": "a", "max_chars": 100}, {"query": "a", "db_path": "/x"}])
def test_bad_arguments_never_reach_rag(args):
    made, stub, _ = session()
    assert made.search_handler(args).error_code == "invalid_arguments"
    assert made.read_handler({"chunk_ids": []}).error_code == "invalid_arguments"
    assert stub.calls == []


def test_one_retry_only_when_the_error_says_so():
    made, stub, ledger = session(failed("RETRIEVAL_TIMEOUT", True))
    out = made.search_handler({"query": "q"})
    assert out.error_code is None
    assert [a["input"]["attempt"] for _, a, _ in stub.calls] == [1, 2]
    assert len({a["input"]["client_call_id"] for _, a, _ in stub.calls}) == 1
    assert [c["estimated"] for c in ledger.charges] == [True, False]

    made, stub, _ = session(*[failed("RETRIEVAL_TIMEOUT", True)] * 3)
    out = made.search_handler({"query": "q"})
    assert out.error_code == "RETRIEVAL_TIMEOUT" and len(stub.calls) == 2
    assert len(out.record["attempts"]) == 2 and "secret" not in out.content

    made, stub, _ = session(failed("RETRIEVAL_INTERNAL_ERROR", False))
    assert made.search_handler({"query": "q"}).error_code == "RETRIEVAL_INTERNAL_ERROR"
    assert len(stub.calls) == 1


def test_a_transport_failure_is_not_retried():
    made, stub, ledger = session(TransportError("timeout"))
    out = made.search_handler({"query": "abc"})
    assert out.error_code == "connection" and len(stub.calls) == 1
    assert [(c["embed_tokens"], c["rerank_tokens"], c["estimated"])
            for c in ledger.charges] == [(3, 500, True)]


def test_a_reply_without_its_fields_is_a_violation():
    made, _, _ = session({k: v for k, v in REPLY.items() if k != "candidates_in_scope"})
    assert made.search_handler({"query": "q"}).error_code == "contract_violation"


@needs_image
def test_arm_and_citations_count_passage_text_only(tmp_path):
    search = call("search_documents", {"query": "price change"})
    answer = call("final_answer", {
        "answer": "12", "explanation": "", "supporting_steps": [1],
        "claims": [{"value": "12", "step": 1, "locator": "passage"},
                   {"value": "14", "step": 1, "locator": "heading"}],
        "cleaning_decision": {"cleaned": False, "method": "none", "reason": "not needed"}})
    run_config = config(retrieval_mode="auto", retrieval=settings(),
                        retrieval_transport=StubRag())
    with serve(search, answer) as (client, seen):
        result = agent.run_task(task(tmp_path), run_config, client, tmp_path / "out")
    assert result.terminal.state == terminal.SUCCESS
    names = [t["function"]["name"] for t in json.loads(seen[0]["body"])["tools"]]
    assert names == ["python", "read_document", "search_documents", "read_chunks",
                     "final_answer"]
    header = json.loads((result.directory / "header.json").read_text())
    assert header["retrieval_mode"] == "auto" and "/secret" not in json.dumps(header)
    checked = json.loads((result.directory / "trace" / "citations.json").read_text())
    assert [c["status"] for c in checked["claims"]] == ["found", "not_found"]


@needs_image
def test_force_on_lists_search_first(tmp_path):
    run_config = config(retrieval_mode="force_on", retrieval=settings(),
                        retrieval_transport=StubRag())
    with serve(call("search_documents", {"query": "q"}), final("1", 1)) as (client, seen):
        agent.run_task(task(tmp_path), run_config, client, tmp_path / "out")
    assert [t["function"]["name"] for t in json.loads(seen[0]["body"])["tools"]] == [
        "search_documents"]
