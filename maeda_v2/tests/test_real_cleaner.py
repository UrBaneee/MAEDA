"""The adapter against the real Cleaner code, rule mode: no key, no model, no
network beyond 127.0.0.1. The server is a throwaway clone at a pinned commit on
a free port; skipped when the repository or its interpreter is not here."""
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

from maeda_v2 import budget, cleaner, health, registry
from maeda_v2.transport import McpTransport, TransportError
from maeda_v2.versions import VersionStore

from .stub_cleaner import RULE, settings
from .test_agent import config

REPO = Path(os.environ.get("CLEANER_REPO", Path.home() / "agentic-data-cleaner-v2"))
PYTHON = Path(os.environ.get("CLEANER_PYTHON", Path.home() / "anaconda3/bin/python3"))
COMMIT = "ec999b2"  # constraint contract of 2.7 #79
UID = "fedcba9876543210" * 2
ARGS = {"columns": [{"name": "revenue", "role": "metric"}, {"name": "units", "role": "metric"},
                    {"name": "product", "role": "dimension"}], "write_columns": ["revenue"]}


def have_commit():
    return PYTHON.is_file() and subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "-e", COMMIT + "^{commit}"],
        capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not have_commit(), reason="Cleaner code not available")


def table():
    rows = [["n", "product", "revenue", "units"]]
    for i in range(40):
        rows.append([str(i), "w" if i % 2 else "g",
                     f"{(i % 5 + 1) * (10 if i % 2 else 20)}.0", str(i % 5 + 1)])
    rows[5][2] = ""  # a blank amount
    rows[7][2] = "99999.0"  # an extreme value that must survive
    rows.append(list(rows[9]))  # an exact copy
    return "".join(",".join(r) + "\n" for r in rows)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("cleaner")
    clone = root / "code"
    for command in (["git", "clone", "-q", "--no-hardlinks", str(REPO), str(clone)],
                    ["git", "-C", str(clone), "checkout", "-q", COMMIT]):
        subprocess.run(command, check=True, capture_output=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {"PATH": "/usr/bin:/bin", "HOME": str(root), "PYTHONPATH": str(clone),
           "PYTHONDONTWRITEBYTECODE": "1", "LITELLM_MODE": "PRODUCTION",
           "LITELLM_LOCAL_MODEL_COST_MAP": "True", "CLEANER_STRICT_RUN_ID": "1",
           "CLEANER_NO_RULE_FALLBACK": "1"}
    with open(root / "server.log", "w") as log:
        process = subprocess.Popen(
            [str(PYTHON), "-m", "mcp_server.mcp_app", "--transport", "http", "--port", str(port)],
            cwd=clone, env=env, stdout=log, stderr=subprocess.STDOUT)
    transport = McpTransport(f"http://127.0.0.1:{port}")
    try:
        for _ in range(120):
            try:
                answered = transport.call("health", {}, 30)
                break
            except TransportError:
                assert process.poll() is None, (root / "server.log").read_text()[-2000:]
                time.sleep(0.5)
        else:
            raise AssertionError((root / "server.log").read_text()[-2000:])
        yield transport, answered
    finally:
        process.terminate()
        process.wait(timeout=20)


class LosesFirstCleanReply:
    def __init__(self, inner):
        self.inner, self.lost, self.replies = inner, False, []

    def call(self, tool, arguments, timeout_s):
        reply = self.inner.call(tool, arguments, timeout_s)
        if tool == "clean_dataset":
            self.replies.append(reply)
            if not self.lost:
                self.lost = True
                raise TransportError("reply lost")
        return reply


def session(tmp_path, transport, answered, text=None):
    (tmp_path / "versions").mkdir()
    (tmp_path / "sales.csv").write_text(text or table())
    store = VersionStore(tmp_path / "versions", tmp_path / "versions.jsonl",
                         registry.Registry(UID))
    store.init(tmp_path / "sales.csv")
    ledger = budget.Budget(config().limits, config().prices)
    made = cleaner.CleaningSession(
        settings(planner_mode="rule", call_timeout_s=120, deadline_s=240,
                 unit_price_rules=[{**RULE, "group_by": ["product"], "min_group_rows": 5}]),
        transport, run_uid=UID, artifact_root=tmp_path / "artifacts", store=store,
        budget=ledger, health=answered, sleep=lambda s: None)
    return made, store, ledger


def test_health_passes_the_start_up_check(server):
    assert health.problems("v2", server[1]) == []


def test_clean_fills_from_the_rule_keeps_extremes_and_drops_the_copy(server, tmp_path):
    transport = LosesFirstCleanReply(server[0])
    made, store, ledger = session(tmp_path, transport, server[1])
    out = made.handler(ARGS)
    assert out.error_code is None, (out.content, out.record)
    assert [r.get("replayed") for r in transport.replies] == [False, True]
    text = (store.versions_dir / "v1.csv").read_text().splitlines()
    assert store.current["rows"] == 40 and len(text) == 41
    assert any(",99999.0," in line for line in text)
    assert "1 rows filled with an estimate" in out.content, out.content
    assert "0 rows still blank" in out.content
    assert out.record["row_map"]["status"] == "verified"
    assert ledger.charges == []  # the rule planner calls no model


def test_without_write_permission_the_amounts_stay(server, tmp_path):
    made, store, _ = session(tmp_path, server[0], server[1])
    out = made.handler({**ARGS, "write_columns": []})
    assert out.error_code is None, (out.content, out.record)
    assert "0 rows filled with an estimate" in out.content and "1 rows still blank" in out.content
    assert "rows 41 -> 40" in out.content
    lines = (store.versions_dir / f"{store.current['version_id']}.csv").read_text().splitlines()
    assert sum(line.split(",")[2] == "" for line in lines[1:]) == 1


def test_a_fuzzy_plan_still_removes_only_the_exact_copy(server, tmp_path):
    # With a date column the rule planner sees near-duplicate dates and plans a
    # fuzzy dedup on it; under these permissions K6 runs it over whole rows.
    text = table().replace("n,product", "date,product", 1).split("\n")
    for i, line in enumerate(text[1:-1], 1):
        n, rest = line.split(",", 1)
        text[i] = f"2024-01-{int(n) % 28 + 1:02d},{rest}"
    made, store, _ = session(tmp_path, server[0], server[1], "\n".join(text))
    rows = store.current["rows"]
    out = made.handler(ARGS)
    assert out.error_code is None, (out.content, out.record)
    kept = (store.versions_dir / "v1.csv").read_text().splitlines()[1:]
    removed = rows - len(kept)
    before = text[1:-1]
    assert removed == len(before) - len({line for line in before}) and removed >= 1
    assert "- deduplicate: executed" in out.content, out.content


def test_a_second_call_with_nothing_to_do(server, tmp_path):
    made, store, _ = session(tmp_path, server[0], server[1])
    made.handler(ARGS)
    version = store.current["version_id"]
    out = made.handler(ARGS)
    assert out.error_code is None, (out.content, out.record)
    assert f"No change: the current version is still {version}." in out.content


def test_amounts_written_as_text_are_counted(server, tmp_path):
    lines = table().split("\n")
    for i, text in ((11, "TBD"), (13, "50%")):
        cells = lines[i].split(",")
        cells[2] = text
        lines[i] = ",".join(cells)
    cells = lines[15].split(",")
    cells[2] = "$" + cells[2]
    lines[15] = ",".join(cells)
    made, *_ = session(tmp_path, server[0], server[1], "\n".join(lines))
    out = made.handler(ARGS)
    assert out.error_code is None, (out.content, out.record)
    assert out.record["constraint_enforcement"]["number_conversion"] == [
        {"column": "revenue", "converted": 1, "blanked": 1, "unresolved": 1, "unconverted": 0}]
    assert ("Column revenue, this call: 1 cells written as text were turned into numbers, 1 "
            "placeholder words were blanked (some may since have been filled), 1 cells could not "
            "be read as one number and were not converted, 0 cells still hold a number or a "
            "placeholder written as text.") in out.content
