"""`search_documents` and `read_chunks`: MAEDA's side of retrieval (appendix
JJ.1, call rule 2.7 #38).

The agent sees its own fields and the passages; paths, providers, ids of the
call and usage are added or removed here. One automatic retry, only for a tool
error that says `retryable=true`. A transport failure is not retried.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .budget import Budget
from .protocol import ToolOutcome
from .tool_errors import code_from_error_text
from .transport import ToolCallError, TransportError

SEARCH, READ = "search_documents", "read_chunks"
MODES = ("force_off", "force_on", "auto")
REGIONS = ("Central", "East", "North", "South", "West")
OUTPUT_LIMIT_CHARS = 24_000
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RETRYABLE = re.compile(r": retryable=(true|false); ?")

_SEARCH_OUTPUT = ("candidates_in_scope", "retrieval_mode", "embedding_provider",
                  "embedding_model", "reranker_provider", "degraded_reason", "embed_tokens",
                  "rerank_calls", "rerank_tokens", "unknown_exclude_ids", "chunks")
_READ_OUTPUT = ("missing_chunk_ids", "chunks")
_PASSAGE = ("chunk_id", "doc_id", "regions", "time_window", "truncated", "content")


def _function(name: str, description: str, properties: dict, required: list) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "additionalProperties": False,
                       "required": required, "properties": properties}}}


SEARCH_DOCUMENTS = _function(SEARCH, (
    "Search the document corpus. Returns the best-matching passages with their document "
    "labels. region and time_window restrict the search to documents whose labels match."), {
    "query": {"type": "string", "description": "1 to 1000 characters"},
    "top_k": {"type": "integer", "description": "1 to 8, default 5"},
    "region": {"type": "string", "enum": list(REGIONS)},
    "time_window": {"type": "object", "additionalProperties": False,
                    "required": ["start", "end"],
                    "properties": {"start": {"type": "string", "description": "YYYY-MM-DD"},
                                   "end": {"type": "string", "description": "YYYY-MM-DD"}}},
    "exclude_chunk_ids": {"type": "array", "items": {"type": "string"},
                          "description": "at most 100"}}, ["query"])
READ_CHUNKS = _function(READ, (
    "Read passages by chunk_id, with their document labels and the ids of the neighbouring "
    "passages."), {
    "chunk_ids": {"type": "array", "items": {"type": "string"},
                  "description": "1 to 5 ids"}}, ["chunk_ids"])


@dataclass(frozen=True)
class Settings:
    """Run configuration of retrieval; nothing here is chosen by the agent."""
    db_path: str
    index_dir: str
    trace_db_path: str
    embedding_provider: str
    embedding_model: str
    vector_dimension: int
    reranker_provider: str
    reranker_model: str
    call_timeout_s: float
    embed_usd_per_mtok: float
    rerank_usd_per_mtok: float
    unknown_rerank_tokens: int  # charged, marked estimated, when usage is missing
    index_identity: dict = field(default_factory=dict)  # recorded in the header

    def record(self) -> dict:
        data = asdict(self)
        for key in ("db_path", "index_dir", "trace_db_path"):
            del data[key]
        return data


def _strings(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def check_search(args: dict) -> str | None:
    extra = set(args) - set(SEARCH_DOCUMENTS["function"]["parameters"]["properties"])
    if extra:
        return f"unknown fields {sorted(extra)}"
    query = args.get("query")
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        return "query: a non-blank string of at most 1000 characters"
    if "top_k" in args and (type(args["top_k"]) is not int or not 1 <= args["top_k"] <= 8):
        return "top_k: an integer from 1 to 8"
    if "region" in args and args["region"] not in REGIONS:
        return f"region: one of {list(REGIONS)}"
    window = args.get("time_window")
    if "time_window" in args and not (
            isinstance(window, dict) and set(window) == {"start", "end"}
            and all(isinstance(v, str) and _DATE.match(v) for v in window.values())):
        return "time_window: {start, end}, both YYYY-MM-DD"
    exclude = args.get("exclude_chunk_ids", [])
    if not _strings(exclude) or len(exclude) > 100:
        return "exclude_chunk_ids: a list of at most 100 strings"
    return None


def check_read(args: dict) -> str | None:
    if set(args) != {"chunk_ids"} or not _strings(args["chunk_ids"]) \
            or not 1 <= len(args["chunk_ids"]) <= 5:
        return "chunk_ids: a list of 1 to 5 strings, and no other field"
    return None


def _passage_head(number: int, chunk: dict) -> str:
    parts = [f"[{number}] chunk_id={chunk['chunk_id']} doc_id={chunk['doc_id']}"]
    if chunk["regions"]:
        parts.append(f"regions={','.join(chunk['regions'])}")
    if chunk["time_window"]:
        parts.append(f"time_window={chunk['time_window']['start']}.."
                     f"{chunk['time_window']['end']}")
    for key in ("prev_chunk_id", "next_chunk_id"):
        if chunk.get(key):
            parts.append(f"{key}={chunk[key]}")
    if chunk["truncated"]:
        parts.append("(truncated)")
    return " ".join(parts)


def render(tool: str, reply: dict) -> tuple[str, list[list[int]]]:
    """The text the agent sees and where each passage's content sits in it. Only
    those spans count as citable output: ids and dates in the headings do not."""
    lines = []
    if tool == SEARCH:
        lines.append(f"{len(reply['chunks'])} passages; "
                     f"{reply['candidates_in_scope']} in scope of the filters.")
        if reply["unknown_exclude_ids"]:
            lines.append(f"Unknown excluded ids: {', '.join(reply['unknown_exclude_ids'])}")
    elif reply["missing_chunk_ids"]:
        lines.append(f"Missing chunk ids: {', '.join(reply['missing_chunk_ids'])}")
    text, spans = "\n".join(lines), []
    for number, chunk in enumerate(reply["chunks"], 1):
        text += ("\n" if text else "") + _passage_head(number, chunk) + "\n"
        spans.append([len(text), len(text) + len(chunk["content"])])
        text += chunk["content"]
    return text, spans


class RetrievalSession:
    """One run's retrieval calls; both tools share one call counter."""

    def __init__(self, settings: Settings, transport, *, run_uid: str, budget: Budget):
        self.settings, self.transport = settings, transport
        self.run_uid, self.budget = run_uid, budget
        self.seq = 0

    def _arguments(self, tool: str, args: dict, client_call_id: str, attempt: int) -> dict:
        s = self.settings
        fields = {**args, "client_call_id": client_call_id, "db_path": s.db_path,
                  "index_dir": s.index_dir, "trace_db_path": s.trace_db_path}
        if tool == READ:
            return {"input": {**fields, "max_chars": 2000}}
        return {"input": {
            **fields, "max_chars": 1200, "attempt": attempt,
            "embedding_provider": s.embedding_provider, "embedding_model": s.embedding_model,
            "vector_dimension": s.vector_dimension, "reranker_provider": s.reranker_provider,
            "reranker_model": s.reranker_model}}

    def _charge(self, args: dict, reply: dict | None) -> dict:
        """Retrieval spend, kept apart from model tokens. An attempt that did
        not report usage is estimated high."""
        s = self.settings
        embed = reply["embed_tokens"] if reply else None
        rerank = reply["rerank_tokens"] if reply else None
        estimated = embed is None or rerank is None
        if embed is None:
            embed = len(args["query"].encode("utf-8"))
        if rerank is None:
            rerank = s.unknown_rerank_tokens
        cost = (embed * s.embed_usd_per_mtok + rerank * s.rerank_usd_per_mtok) / 1e6
        self.budget.charge_retrieval(embed, rerank, cost, estimated=estimated)
        return {"embed_tokens": embed, "rerank_tokens": rerank, "cost_usd": cost,
                "estimated": estimated}

    def _call(self, tool: str, args: dict) -> ToolOutcome:
        self.seq += 1
        client_call_id = f"{self.run_uid}_r{self.seq:02d}"
        record = {"client_call_id": client_call_id, "attempts": []}
        for attempt in (1, 2):
            entry = {"attempt": attempt}
            record["attempts"].append(entry)
            try:
                reply = self.transport.call(
                    tool, self._arguments(tool, args, client_call_id, attempt),
                    self.settings.call_timeout_s)
            except ToolCallError as exc:
                code = code_from_error_text(exc.text)
                flag = _RETRYABLE.search(exc.text)
                retryable = bool(flag) and flag.group(1) == "true"
                entry.update(error_code=code, retryable=retryable, error=exc.text[:500])
                if tool == SEARCH and code not in ("invalid_arguments", "INVALID_FILTER"):
                    entry["usage"] = self._charge(args, None)
                if retryable and attempt == 1:
                    continue
                # only a filter error says something the agent can act on
                detail = exc.text[flag.end():][:300] if flag and code == "INVALID_FILTER" \
                    else "the call failed"
                return ToolOutcome(f"Error ({code}): {detail}", error_code=code, record=record)
            except TransportError as exc:
                entry.update(error_code="connection", error=str(exc)[:500])
                if tool == SEARCH:
                    entry["usage"] = self._charge(args, None)
                return ToolOutcome("Error (connection): retrieval did not answer",
                                   error_code="connection", record=record)
            expected = _SEARCH_OUTPUT if tool == SEARCH else _READ_OUTPUT
            if not isinstance(reply, dict) or set(expected) - set(reply) \
                    or any(set(_PASSAGE) - set(c) for c in reply["chunks"]):
                entry["error_code"] = "contract_violation"
                return ToolOutcome("Error (contract_violation): the reply is not usable",
                                   error_code="contract_violation", record=record)
            if tool == SEARCH:
                entry["usage"] = self._charge(args, reply)
            text, spans = render(tool, reply)
            record.update(reply={k: v for k, v in reply.items() if k != "chunks"},
                          chunks=[{k: v for k, v in c.items() if k != "content"}
                                  for c in reply["chunks"]],
                          content_spans=spans)
            return ToolOutcome(text, record=record, output_limit=OUTPUT_LIMIT_CHARS)

    def search_handler(self, args: dict) -> ToolOutcome:
        problem = check_search(args)
        if problem:
            return ToolOutcome(f"Error (invalid_arguments): {problem}",
                               error_code="invalid_arguments")
        return self._call(SEARCH, args)

    def read_handler(self, args: dict) -> ToolOutcome:
        problem = check_read(args)
        if problem:
            return ToolOutcome(f"Error (invalid_arguments): {problem}",
                               error_code="invalid_arguments")
        return self._call(READ, args)
