"""The live check, against the local stub only."""
import json

from maeda_v2 import live_check

from .stub_model import call, serve


def test_twenty_requests_and_verdicts(tmp_path):
    with serve(call("final_answer", {"answer": "1"})) as (client, seen):
        counts = live_check.run(client, tmp_path / "out")
    assert len(seen) == 20
    assert counts["A_false"]["held"] == counts["B_history"]["held"] == 5
    assert counts["A_control"]["not_held"] == 5
    history = json.loads(seen[-1]["body"])
    assert [m["role"] for m in history["messages"]] == ["user", "assistant", "tool", "user"]
    assert history["messages"][1]["reasoning_content"] == "think"
    assert [t["function"]["name"] for t in history["tools"]] == ["final_answer"]


def test_default_sends_nothing(capsys):
    live_check.main([])
    out = capsys.readouterr().out
    assert out.count("\n") == 16 and "DMX" not in out
