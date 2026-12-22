"""The paid check's limits, against stubs only."""
import json

import pytest

from maeda_v2 import force_on_check as check
from maeda_v2.protocol import ModelCallError


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_dry_run_records_each_request(tmp_path):
    summary = check.dry_run(tmp_path / "out")
    assert summary["requests"] <= 30 and len(summary["runs"]) == 10
    assert summary["stopped"] is None and summary["obtained"] >= 1
    log = lines(tmp_path / "out/requests.jsonl")
    assert len(log) == summary["requests"]
    assert all(e["tools_offered"] == ["clean_data"] for e in log)
    called = [c for e in log for c in e["called"]]
    assert {c.get("valid") for c in called} == {True, False, None}
    assert {e["prompt_tokens"] for e in log} == {900} and summary["spent_yuan"] > 0
    with pytest.raises(FileExistsError):
        check.dry_run(tmp_path / "out")


class Failing:
    def __init__(self, message, attempts):
        self.message, self.attempts, self.calls = message, attempts, 0

    def complete(self, request):
        self.calls += 1
        raise ModelCallError(self.message, self.attempts)


@pytest.mark.parametrize("message", [
    "HTTP 401: invalid key", "HTTP 403: no", "HTTP 402: pay", "HTTP 429: insufficient quota",
    "HTTP 500: 余额不足", "KeyError: 'choices'", "connection failed: refused"])
def test_stops_on_the_first_such_error(tmp_path, message):
    client = Failing(message, [])
    summary = check.run(client, tmp_path / "out")
    assert client.calls == 1 and summary["stopped"]


def test_passing_errors_are_not_retried_and_end_the_check_at_three(tmp_path):
    client = Failing("HTTP 503: busy", [None])
    summary = check.run(client, tmp_path / "out")
    assert client.calls == 3 and summary["spent_yuan"] > 0  # charged as if billed


class Quiet:
    """Never calls the tool; reports the usage it is told to."""

    def __init__(self, prompt_tokens=900, completion_tokens=2000):
        self.usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}

    def complete(self, request):
        return {"message": {"role": "assistant", "content": ""}, "usage": self.usage}


def test_the_cap_and_the_request_limit_hold(tmp_path, monkeypatch):
    summary = check.run(Quiet(), tmp_path / "all")
    assert summary["requests"] == 30 and summary["obtained"] == 0  # 10 runs of 3
    monkeypatch.setattr(check, "CAP_YUAN", 0.02)
    summary = check.run(Quiet(), tmp_path / "cap")
    assert summary["stopped"] == "spending cap" and summary["spent_yuan"] <= 0.02
    monkeypatch.setattr(check, "CAP_YUAN", 100)
    monkeypatch.setattr(check, "MAX_REQUESTS", 4)
    assert check.run(Quiet(), tmp_path / "count")["requests"] == 4


def test_usage_above_the_worst_case_ends_the_check(tmp_path):
    summary = check.run(Quiet(100_000, 10_000), tmp_path / "out")
    assert summary["requests"] == 1 and "worst-case" in summary["stopped"]


def test_only_the_key_line_is_read_and_send_is_once(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nexport DMX_API_KEY='k-123'\n")
    assert check.read_key(env) == "k-123"
    (tmp_path / "done").mkdir()
    monkeypatch.setattr(check, "OUT", tmp_path / "done")
    monkeypatch.setattr(check, "read_key", lambda: pytest.fail("the key must not be read"))
    with pytest.raises(SystemExit):
        check.main(["--send"])
