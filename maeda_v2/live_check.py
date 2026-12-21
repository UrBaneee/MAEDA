"""Does GLM through DMXAPI respect `parallel_tool_calls=false` and a named
`tool_choice`? PAID: run it only with the user's approval.

    python -m maeda_v2.live_check                    # prints the planned requests, sends nothing
    python -m maeda_v2.live_check --send --out DIR   # 20 requests; key from $DMX_API_KEY

Four groups of five: A_control (parallel calls allowed, shows the prompts do make
the model batch), A_false (the flag under test), B_history (the forced final step
as the protocol sends it, after a real python call), B_choice (named choice while
both tools are listed).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import final_answer, tools
from .llm import ChatClient
from .protocol import ModelCallError

MODEL = "glm-5.3-flash"
BASE_URL = "https://www.dmxapi.cn/v1"
MAX_TOKENS = 2048
PAIRS = (("1+1", "2+2"), ("17*3", "19*4"), ("len('alpha')", "len('be')"),
         ("sum(range(5))", "max(3, 9)"), ("2**8", "3**5"))
BOTH = [tools.PYTHON, final_answer.TOOL_SCHEMA]
FINAL_ONLY = [final_answer.TOOL_SCHEMA]
FORCED = {"type": "function", "function": {"name": final_answer.TOOL_NAME}}


def _request(messages, offered, choice, parallel=False):
    return {"model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS, "messages": messages,
            "tools": offered, "tool_choice": choice, "parallel_tool_calls": parallel}


def _batch_prompt(pair):
    return [{"role": "user", "content":
             "In this one reply, make two separate python calls, one computing "
             f"{pair[0]} and one computing {pair[1]}. Do not combine them."}]


def first_requests():
    """The 15 requests that do not depend on an earlier reply."""
    out = []
    for i, pair in enumerate(PAIRS):
        out.append(("A_control", i, _request(_batch_prompt(pair), BOTH, "auto", True)))
        out.append(("A_false", i, _request(_batch_prompt(pair), BOTH, "auto", False)))
        out.append(("B_choice", i, _request(
            [{"role": "user", "content": f"Run python to compute {pair[0]}."}], BOTH, FORCED)))
    return out


def history_request(i, reply_message):
    """The reply of A_false[i] (verbatim), a result per call, then the forced final step."""
    messages = [*_batch_prompt(PAIRS[i]), reply_message]
    messages += [{"role": "tool", "tool_call_id": c.get("id"), "content": "[step 1]\n2"}
                 for c in reply_message.get("tool_calls") or []]
    messages.append({"role": "user", "content": "Now run python once more to check the result."})
    return _request(messages, FINAL_ONLY, FORCED)


def judge(group, message) -> bool:
    names = [c["function"]["name"] for c in message.get("tool_calls") or []]
    if group == "A_control":
        return len(names) >= 2  # informative, not a requirement
    if group == "A_false":
        return len(names) <= 1
    return names == [final_answer.TOOL_NAME]


def run(client, out_dir) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    counts: dict = {}
    replies: dict = {}

    def send(group, i, request):
        entry = {"group": group, "i": i, "request": request}
        try:
            response = client.complete(request)
            message = response["message"]
            entry.update(response=response, held=judge(group, message))
            if group == "A_false":
                replies[i] = message
        except ModelCallError as exc:
            entry.update(error=str(exc), held=None)
        (out_dir / f"{group}_{i}.json").write_text(json.dumps(entry, ensure_ascii=False))
        tally = counts.setdefault(group, {"held": 0, "not_held": 0, "no_reply": 0})
        tally["no_reply" if entry["held"] is None else
              "held" if entry["held"] else "not_held"] += 1

    for item in first_requests():
        send(*item)
    for i, message in sorted(replies.items()):
        send("B_history", i, history_request(i, message))
    (out_dir / "summary.json").write_text(json.dumps(counts))
    return counts


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--send", action="store_true", help="make the paid requests")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if not args.send:
        for group, i, request in first_requests():
            print(group, i, json.dumps(request, ensure_ascii=False))
        print("plus 5 B_history requests built from the A_false replies")
        return
    if not args.out:
        parser.error("--send needs --out")
    client = ChatClient(os.environ.get("DMX_API_BASE_URL", BASE_URL), os.environ["DMX_API_KEY"],
                        timeout_s=120, max_attempts=2, retry_wait_s=5)
    print(json.dumps(run(client, args.out)))


if __name__ == "__main__":
    main()
