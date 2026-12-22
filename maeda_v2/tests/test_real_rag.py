"""The retrieval adapter against the real rag tools: BM25 only, stdio, invented
documents, no key. Only `rag` and `configs` of a pinned commit are unpacked, into a
temporary directory; skipped when the repository or its interpreter is not here."""
import json
import os
import subprocess
from pathlib import Path

import pytest

from maeda_v2 import budget, retrieval
from maeda_v2.transport import McpTransport

from .test_agent import config
from .test_retrieval import UID, settings

REPO = Path(os.environ.get("RAG_REPO", Path.home() / "rag-framework"))
PYTHON = Path(os.environ.get("RAG_PYTHON", REPO / ".venv/bin/python"))
COMMIT = "83cb3b8"  # both tools registered (appendix JJ.1)

# Run by the rag interpreter: ingest, label and freeze two documents.
BUILD = """
import hashlib, json, sys
from pathlib import Path
from rag.app.mcp_server import agent_retrieval as ar
from rag.app.mcp_server.schemas import IngestToolInput
from rag.app.mcp_server.server import rag_ingest
from rag.infra.stores.docstore_readonly import freeze_docstore
root = Path(sys.argv[1])
paths = {"db_path": str(root / "docs.db"), "index_dir": str(root / "index")}
window = {"start": "2019-03-01", "end": "2019-03-31"}
docs = {"doc_0001": ("The north warehouse moved and deliveries slipped 12 days.", ["North"]),
        "doc_0002": ("A partner dispute in the south delayed deliveries.", ["South"]),
        "doc_0003": ("Canteen menu and parking notice.", None)}
labels = []
for stem, (text, regions) in docs.items():
    doc = root / (stem + ".txt")
    doc.write_text(text, encoding="utf-8")
    out = rag_ingest(IngestToolInput(source_path=str(doc), embedding_provider="none", **paths))
    assert out.error is None, out.error
    labels.append({"schema_version": "eventbench2.doc_labels/1", "doc_id": stem,
                   "content_sha256": hashlib.sha256(doc.read_bytes()).hexdigest(),
                   "regions": regions, "time_window": window if regions else None})
(root / "index" / ar.LABELS_FILENAME).write_text(
    "".join(json.dumps(x) + "\\n" for x in labels), encoding="utf-8")
freeze_docstore(paths["db_path"])
"""


def have_commit():
    return PYTHON.is_file() and subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "-e", COMMIT + "^{commit}"],
        capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not have_commit(), reason="rag code not available")


@pytest.fixture(scope="module")
def rag(tmp_path_factory):
    root = tmp_path_factory.mktemp("rag")
    (root / "code").mkdir()
    packed = subprocess.run(["git", "-C", str(REPO), "archive", COMMIT, "rag", "configs"], check=True,
                            capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(root / "code")], input=packed, check=True)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(root), "PYTHONPATH": str(root / "code"),
           "PYTHONDONTWRITEBYTECODE": "1", "LITELLM_MODE": "PRODUCTION",
           "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    built = subprocess.run([str(PYTHON), "-c", BUILD, str(root)], cwd=root / "code", env=env,
                           capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr[-2000:]
    with open(root / "server.log", "w") as log:
        yield root, McpTransport(command=[str(PYTHON), "-m", "rag.app.mcp_server.server"],
                                 env=env, cwd=str(root / "code"), errlog=log)


def session(rag, tmp_path):
    root, transport = rag
    ledger = budget.Budget(config().limits, config().prices)
    made = retrieval.RetrievalSession(
        settings(db_path=str(root / "docs.db"), index_dir=str(root / "index"),
                 trace_db_path=str(tmp_path / "trace.db"), embedding_provider="none",
                 reranker_provider="none", call_timeout_s=60),
        transport, run_uid=UID, budget=ledger)
    return made, ledger


def test_search_then_read(rag, tmp_path):
    made, ledger = session(rag, tmp_path)
    out = made.search_handler({"query": "deliveries", "region": "North",
                               "time_window": {"start": "2019-03-01", "end": "2019-03-31"}})
    assert out.error_code is None, (out.content, out.record)
    assert "chunk_id=doc_0001#0" in out.content and "slipped 12 days" in out.content
    assert "doc_0002" not in out.content
    assert ledger.cost_usd == 0 and ledger.charges[0]["estimated"] is False
    read = made.read_handler({"chunk_ids": ["doc_0001#0", "doc_0009#0"]})
    assert read.error_code is None, (read.content, read.record)
    assert "Missing chunk ids: doc_0009#0" in read.content
    start, end = read.record["content_spans"][0]
    assert read.content[start:end].startswith("The north warehouse")


def test_errors_arrive_with_their_codes(rag, tmp_path):
    made, _ = session(rag, tmp_path)
    out = made.search_handler({"query": "x", "time_window": {"start": "2019-03-31",
                                                            "end": "2019-03-01"}})
    assert out.error_code == "INVALID_FILTER", (out.content, out.record)
    assert len(out.record["attempts"]) == 1 and str(rag[0]) not in out.content
    made.settings = settings(db_path=str(tmp_path / "no.db"), index_dir=str(tmp_path / "no"),
                             trace_db_path=str(tmp_path / "trace.db"),
                             embedding_provider="none", reranker_provider="none",
                             call_timeout_s=60)
    out = made.search_handler({"query": "deliveries"})
    assert out.error_code in ("INDEX_NOT_FOUND", "INDEX_CONFIG_MISMATCH"), (out.content,
                                                                           out.record)
    assert str(tmp_path) not in out.content
