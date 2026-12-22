import hashlib
import json
import socket
import time

import pytest

from maeda_v2 import waiting
from maeda_v2.budget import Budget, Limits, Prices, provider_cny
from maeda_v2.canon import sha256_json
from maeda_v2.llm import ChatClient
from maeda_v2.protocol import ModelCallError, RunProtocol, ToolOutcome
from maeda_v2.trace import Trace, steps

from .stub_model import call, serve

REQUEST = {"model": "m", "messages": [{"role": "user", "content": "单价"}],
           "tools": [], "tool_choice": "auto", "parallel_tool_calls": False, "temperature": 0}
CALL = call("python", {"code": "1"})


def test_body_is_the_request_the_trace_hashes():
    with serve(CALL) as (client, seen):
        response = client.complete(REQUEST)
    assert hashlib.sha256(seen[0]["body"]).hexdigest() == sha256_json(REQUEST)
    assert json.loads(seen[0]["body"]) == REQUEST
    assert seen[0]["path"] == "/v1/chat/completions"
    assert seen[0]["authorization"] == "Bearer stub-key"
    assert response["message"] == {"role": "assistant", "content": "",
                                   "reasoning_content": "think", "tool_calls": [CALL]}
    usage = response["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"],
            usage["cached_prompt_tokens"]) == (100, 20, 40)
    assert response["failed_attempts"] == [] and response["model"] == "stub-model"
    [attempt] = response["attempts"]
    assert attempt["connected"] and attempt["error"] is None and attempt["seconds"] >= 0


def test_server_errors_are_retried_and_counted():
    with serve((500, {}), (200, b"not json"), CALL) as (client, seen):
        response = client.complete(REQUEST)
    assert len(seen) == 3 and response["failed_attempts"] == [None, None]


@pytest.mark.parametrize("status,sent,billed", [(429, 3, 0), (500, 3, 3), (400, 1, 0),
                                                (401, 1, 0), (302, 1, 0)])
def test_failures(status, sent, billed):
    with serve((status, {"error": "no stub-key"})) as (client, seen):
        with pytest.raises(ModelCallError) as caught:
            client.complete(REQUEST)
    assert len(seen) == sent and len(caught.value.attempts) == billed
    assert "stub-key" not in str(caught.value) and f"HTTP {status}" in str(caught.value)


def test_refused_connection_is_not_billed():
    client = ChatClient("http://127.0.0.1:1", "k", timeout_s=5, max_attempts=2, retry_wait_s=0)
    with pytest.raises(ModelCallError) as caught:
        client.complete(REQUEST)
    assert caught.value.attempts == []


def test_connecting_has_its_own_timeout_and_is_not_billed(monkeypatch):
    waited = []

    def never(address, timeout=None, source_address=None):
        waited.append(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr(socket, "create_connection", never)
    client = ChatClient("https://example.invalid/v1", "k", timeout_s=600, max_attempts=2,
                        retry_wait_s=0, proxies={})
    with pytest.raises(ModelCallError) as caught:
        client.complete(REQUEST)
    assert waited == [10, 10] and caught.value.attempts == []
    assert [a["connected"] for a in caught.value.log] == [False, False]


def test_a_silent_tls_handshake_ends_at_the_connect_timeout():
    with socket.create_server(("127.0.0.1", 0)) as server:  # accepts, never answers
        client = ChatClient(f"https://127.0.0.1:{server.getsockname()[1]}/v1", "k",
                            timeout_s=30, max_attempts=1, retry_wait_s=0, connect_timeout_s=0.3)
        started = time.monotonic()
        with pytest.raises(ModelCallError) as caught:
            client.complete(REQUEST)
    assert time.monotonic() - started < 5 and caught.value.attempts == []


def test_a_slow_reply_keeps_the_long_timeout_and_is_billed():
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"http://127.0.0.1:{server.getsockname()[1]}/v1"
        client = ChatClient(url, "k", timeout_s=0.8, max_attempts=1, retry_wait_s=0,
                            connect_timeout_s=0.1)
        with pytest.raises(ModelCallError) as caught:
            client.complete(REQUEST)
    assert caught.value.attempts == [None]
    [attempt] = caught.value.log
    assert attempt["connected"] and attempt["seconds"] > 0.7


def test_a_silent_proxy_tunnel_ends_at_the_connect_timeout():
    with socket.create_server(("127.0.0.1", 0)) as server:
        proxy = f"http://127.0.0.1:{server.getsockname()[1]}"
        client = ChatClient("https://example.invalid/v1", "k", timeout_s=30, max_attempts=1,
                            retry_wait_s=0, connect_timeout_s=0.3, proxies={"https": proxy})
        with pytest.raises(ModelCallError) as caught:
            client.complete(REQUEST)
    assert caught.value.attempts == [] and caught.value.log[0]["seconds"] < 5


def test_each_step_records_when_it_ran_and_how_long(tmp_path):
    budget = Budget(Limits(max_tokens=10**6, max_cost_usd=1, final_reserve_tokens=0,
                           final_reserve_usd=0, max_output_tokens=100, wall_clock_guard_s=600),
                    Prices(input=1, cached_input=1, output=1))
    trace = Trace(tmp_path / "trace")
    schema = {"type": "function", "function": {"name": "python", "parameters": {}}}
    run = RunProtocol(model="m", sampling_params={}, tools=[schema],
                      handlers={"python": lambda args: ToolOutcome("1")}, budget=budget,
                      trace=trace, initial_messages=REQUEST["messages"], output_limit_chars=100)
    with serve(CALL) as (client, _):
        run.step(client)
    [record] = steps(tmp_path / "trace")
    assert record["started_utc"].endswith("+00:00")
    assert record["attempts"][0]["connected"] and record["tool_runs"][0]["seconds"] >= 0


def test_a_busy_service_is_waited_for_and_the_wait_is_not_the_questions_time():
    before = waiting.total()
    with serve((429, {}), (429, {}), (429, {}), CALL, max_attempts=2, busy_retries=5,
               retry_wait_s=0.05) as (client, seen):
        response = client.complete(REQUEST)
    assert len(seen) == 4 and response["failed_attempts"] == []
    assert len(response["attempts"]) == 4 and waiting.total() - before > 0.08


def test_busy_waiting_ends_and_the_ordinary_attempts_still_follow():
    with serve((429, {}), max_attempts=2, busy_retries=3) as (client, seen):
        with pytest.raises(ModelCallError) as caught:
            client.complete(REQUEST)
    assert len(seen) == 5 and caught.value.attempts == []


def test_a_server_error_is_not_waited_for_as_busy():
    with serve((500, {}), max_attempts=2, busy_retries=5) as (client, seen):
        with pytest.raises(ModelCallError) as caught:
            client.complete(REQUEST)
    assert len(seen) == 2 and len(caught.value.attempts) == 2


def test_waiting_does_not_count_against_the_wall_clock(tmp_path):
    budget = Budget(Limits(max_tokens=10**6, max_cost_usd=1, final_reserve_tokens=0,
                           final_reserve_usd=0, max_output_tokens=100, wall_clock_guard_s=600),
                    Prices(input=1, cached_input=1, output=1))
    now = [0.0]
    run = RunProtocol(model="m", sampling_params={}, tools=[], handlers={}, budget=budget,
                      trace=Trace(tmp_path / "trace"), initial_messages=REQUEST["messages"],
                      output_limit_chars=100, clock=lambda: now[0])
    waiting.add(1000)
    now[0] = 1500.0
    with serve(CALL) as (client, seen):
        run.step(client)
    assert len(seen) == 1 and run.terminal is None
    now[0] = 1601.0
    run.step(client)
    assert run.terminal.detail == "wall_clock_guard"


def test_an_overloaded_service_is_waited_for_and_not_billed():
    with serve((529, {}), CALL, max_attempts=2, busy_retries=5) as (client, seen):
        response = client.complete(REQUEST)
    assert len(seen) == 2 and response["failed_attempts"] == []


def test_a_refused_forced_final_answer_ends_the_run_as_an_environment_error(tmp_path):
    budget = Budget(Limits(max_tokens=10**6, max_cost_usd=1, final_reserve_tokens=0,
                           final_reserve_usd=0, max_output_tokens=100, wall_clock_guard_s=600,
                           max_steps=1), Prices(input=1, cached_input=1, output=1))
    schema = {"type": "function", "function": {"name": "final_answer", "parameters": {}}}
    run = RunProtocol(model="m", sampling_params={}, tools=[schema], handlers={}, budget=budget,
                      trace=Trace(tmp_path / "trace"), initial_messages=REQUEST["messages"],
                      output_limit_chars=100)
    with serve((400, {"error": "tool_choice not supported"})) as (client, seen):
        run.step(client)
    assert json.loads(seen[0]["body"])["tool_choice"] == {
        "type": "function", "function": {"name": "final_answer"}}
    assert len(seen) == 1 and budget.cost_usd == 0
    assert (run.terminal.state, run.terminal.detail) == ("environment_error", "model_call_failed")


def test_a_long_prompt_costs_more_all_of_it():
    prices = Prices(0.1, 0.01, 0.5, long_prompt_tokens=100_000, long_prompt_factor=5)
    assert prices.cost(100_000, 0, 1000) == pytest.approx((100_000 * 0.1 + 1000 * 0.5) / 1e6)
    assert prices.cost(100_001, 0, 1000) == pytest.approx(5 * (100_001 * 0.1 + 1000 * 0.5) / 1e6)
    budget = Budget(Limits(max_tokens=10**7, max_cost_usd=0.06, final_reserve_tokens=0,
                           final_reserve_usd=0, max_output_tokens=10_000,
                           wall_clock_guard_s=600), prices)
    budget.last_prompt_tokens = 89_000
    assert not budget.must_force_final()  # the next prompt stays under the line
    budget.last_prompt_tokens = 95_000  # the next one would be over it
    assert budget.must_force_final()


def test_the_yuan_a_service_reports_is_read_from_the_usage():
    assert provider_cny({"provider_usage": {"cost": "¥0.006842"}}) == 0.006842
    assert provider_cny({"provider_usage": {}}) is None and provider_cny(None) is None


def test_plain_http_only_on_this_machine():
    with pytest.raises(ValueError):
        ChatClient("http://example.invalid/v1", "k", timeout_s=1, max_attempts=1,
                   retry_wait_s=0)
