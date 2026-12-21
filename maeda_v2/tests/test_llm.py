import hashlib
import json

import pytest

from maeda_v2.canon import sha256_json
from maeda_v2.llm import ChatClient
from maeda_v2.protocol import ModelCallError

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


def test_plain_http_only_on_this_machine():
    with pytest.raises(ValueError):
        ChatClient("http://example.invalid/v1", "k", timeout_s=1, max_attempts=1,
                   retry_wait_s=0)
