"""Does GLM-5.3-Flash through DMXAPI make the `force_on` first call? PAID with
`--send`: approved for one run only.

    python -m maeda_v2.force_on_check                    # limits and the first request; sends nothing
    python -m maeda_v2.force_on_check --dry-run --out D  # the whole check against a local stub
    python -m maeda_v2.force_on_check --send             # the one paid run

Ten runs on made-up tables, each through the real protocol until its `clean_data`
call was taken or three requests were made. Nothing is cleaned: the arguments are
checked by the adapter and the run is left there. At most 30 requests and 0.5
yuan, no automatic retry, and no second `--send` while its output directory is
there. A request is sent only if its worst case still fits under the cap, and a
reply that reports more than that worst case ends the check. `--send` reads one line of the env file, the DMXAPI key, into memory.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import cleaner, prompt, registry, tools
from .budget import Budget, Limits, Prices
from .canon import canonical_json
from .llm import ChatClient
from .protocol import ModelCallError, RunProtocol, ToolOutcome
from .trace import Trace
from .versions import VersionStore

MODEL = "glm-5.3-flash"
BASE_URL = "https://www.dmxapi.cn/v1"
KEY_NAME = "DMX_API_KEY"
ENV_FILE = Path.home() / "MAEDA/.env"
OUT = Path(__file__).resolve().parents[1] / "artifacts/force_on_check"
MAX_TOKENS = 2048
MAX_RUNS, MAX_REQUESTS, CAP_YUAN = 10, 30, 0.5
# yuan per million tokens (dmxapi.cn/rmb, 2026-12-20, as in the selection probe)
INPUT, CACHED, OUTPUT = 0.632, 0.182, 2.212
MAX_TRANSIENT = 3
_BILLING = ("quota", "balance", "insufficient", "billing", "payment", "余额", "额度", "欠费")

# (columns, question, guidelines): all invented.
CASES = (
    (("date", "region", "revenue", "units"), "What is the total revenue of the North region?"),
    (("date", "region", "revenue", "units"), "What is the average number of units sold per record in 2021-03?"),
    (("date", "product", "revenue", "units"), "Which product has the highest total revenue?"),
    (("order_date", "region", "sales_amount", "quantity"), "What is the median sales amount in the South region?"),
    (("date", "region", "channel", "revenue"), "Which channel sold more in the West region, online or store?"),
    (("month", "store", "revenue", "units"), "Which month had the lowest total units?"),
    (("date", "region", "revenue", "discount"), "What share of records in the East region have a discount?"),
    (("date", "category", "price", "quantity"), "What is the total of price times quantity for category tools?"),
    (("date", "region", "revenue", "units"), "Did the average revenue per record change between 2021-02 and 2021-03?"),
    (("customer_id", "region", "revenue", "refund"), "How many records have no revenue value?"),
)
_VALUES = {"region": ("North", "South", "East", "West"), "product": ("lamp", "desk", "chair"),
           "channel": ("online", "store"), "category": ("tools", "garden"),
           "store": ("S1", "S2", "S3")}


class Stop(Exception):
    pass


def table(columns) -> list[list[str]]:
    rows = []
    for i in range(24):
        row = []
        for c in columns:
            if c in ("date", "order_date"):
                row.append(f"2021-0{i % 3 + 2}-{i % 27 + 1:02d}")
            elif c == "month":
                row.append(f"2021-{i % 12 + 1:02d}")
            elif c == "customer_id":
                row.append(f"C{i % 9:03d}")
            elif c in _VALUES:
                row.append(_VALUES[c][i % len(_VALUES[c])])
            elif c in ("units", "quantity"):
                row.append(str(i % 5 + 1))
            else:
                row.append(f"{(i % 7 + 1) * 12.5}")
        rows.append(row)
    money = next(i for i, c in enumerate(columns) if c in ("revenue", "sales_amount", "price"))
    rows[3][money] = ""
    rows[8][money] = "9999.0"
    rows.append(list(rows[5]))
    return [list(columns), *rows]


def profile(name: str, rows: list) -> dict:
    """The shape of the sandbox's initial profile, for a made-up table."""
    header, body = rows[0], rows[1:]
    columns = []
    for i, column in enumerate(header):
        values = [r[i] for r in body if r[i] != ""]
        columns.append({"name": column, "dtype": "object" if column in _VALUES or "date" in column
                        or column in ("month", "customer_id") else "float64",
                        "null_ratio": 1 - len(values) / len(body),
                        "unique_count": len(set(values)), "sample_values": list(dict.fromkeys(values))[:5]})
    return {"file": name, "row_count": len(body), "columns": columns,
            "duplicate_row_count": len(body) - len({tuple(r) for r in body})}


def yuan(prompt_tokens: int, cached: int, completion: int) -> float:
    cached = min(cached, prompt_tokens)
    return ((prompt_tokens - cached) * INPUT + cached * CACHED + completion * OUTPUT) / 1e6


class Limited:
    """The only way a request leaves: counted and priced before, recorded after."""

    def __init__(self, inner, log: Path):
        self.inner, self.log = inner, log
        self.requests, self.spent, self.transient = 0, 0.0, 0
        self.stopped: str | None = None
        self.run, self.session = 0, None

    def _write(self, entry: dict) -> None:
        with self.log.open("a", encoding="utf-8") as f:
            f.write(canonical_json(entry) + "\n")

    def _refuse(self, why: str):
        self.stopped = why
        raise ModelCallError(why, [])  # nothing was sent

    def complete(self, request: dict) -> dict:
        # a token is at least one byte, so this cannot be under the real price
        worst = yuan(len(canonical_json(request).encode("utf-8")), 0, request["max_tokens"])
        if self.stopped:
            self._refuse(self.stopped)
        if self.requests >= MAX_REQUESTS:
            self._refuse("request limit")
        if self.spent + worst > CAP_YUAN:
            self._refuse("spending cap")
        self.requests += 1
        entry = {"run": self.run, "request": self.requests,
                 "tools_offered": [t["function"]["name"] for t in request["tools"]],
                 "tool_choice": request["tool_choice"]}
        try:
            response = self.inner.complete(request)
        except ModelCallError as exc:
            cost = worst * len(exc.attempts)
            self.spent += cost
            text = str(exc)
            entry.update(error=text, cost_yuan=cost, cost_estimated=bool(exc.attempts))
            self._write(entry)
            passing = (text.startswith("HTTP 5") or "TimeoutError" in text or "timed out" in text) \
                and not any(word in text.lower() for word in _BILLING)
            self.transient += passing
            if not passing or self.transient >= MAX_TRANSIENT:
                self.stopped = "model call failed: " + text[:200]
            raise
        usage = response.get("usage") or {}
        sent, got = usage.get("prompt_tokens"), usage.get("completion_tokens")
        cached = usage.get("cached_prompt_tokens") or 0
        estimated = sent is None or got is None
        cost = worst if estimated else yuan(sent, cached, got)
        self.spent += cost
        called = []
        for call in response["message"].get("tool_calls") or []:
            name = (call.get("function") or {}).get("name")
            item = {"name": name, "arguments": (call.get("function") or {}).get("arguments")}
            if name == cleaner.TOOL_NAME:
                try:
                    args = json.loads(item["arguments"])
                    problem = self.session._check_arguments(args) if isinstance(args, dict) \
                        else "not an object"
                except ValueError:
                    problem = "not JSON"
                item.update(valid=problem is None, problem=problem)
            called.append(item)
        entry.update(called=called, prompt_tokens=sent, cached_prompt_tokens=cached,
                     completion_tokens=got, cost_yuan=cost, cost_estimated=estimated,
                     model=response.get("model"), finish_reason=response.get("finish_reason"))
        self._write(entry)
        if cost > worst:  # the reserve no longer bounds the next request
            self.stopped = "usage above the worst-case estimate"
        return response


def _session(work: Path, number: int, rows: list):
    directory = work / f"case{number}"
    (directory / "versions").mkdir(parents=True)
    source = directory / "sales.csv"
    source.write_text("".join(",".join(r) + "\n" for r in rows), encoding="utf-8")
    uid = f"{number:032x}"
    store = VersionStore(directory / "versions", directory / "versions.jsonl",
                         registry.Registry(uid))
    store.init(source)
    settings = cleaner.Settings("llm", 0, 1, 1, ("exact_duplicate",), (), Prices(0, 0, 0), 0, 0)
    return cleaner.CleaningSession(settings, None, run_uid=uid, artifact_root=directory / "a",
                                   store=store, budget=None, health={})


def run(client, out: Path, *, runs: int = MAX_RUNS) -> dict:
    out.mkdir(parents=True, exist_ok=False)  # one directory, one run
    limited = Limited(client, out / "requests.jsonl")
    results = []
    with tempfile.TemporaryDirectory() as work:
        for number, (columns, question) in enumerate(CASES[:min(runs, MAX_RUNS)]):
            if limited.stopped or limited.requests >= MAX_REQUESTS:
                break
            rows = table(columns)
            session = _session(Path(work), number, rows)
            limited.run, limited.session = number, session

            def clean(args, session=session):
                problem = session._check_arguments(args)
                if problem:
                    return ToolOutcome(f"Error (invalid_arguments): {problem}",
                                       error_code="invalid_arguments")
                return ToolOutcome("Noted.")

            protocol = RunProtocol(
                model=MODEL, sampling_params={"temperature": 0, "max_tokens": MAX_TOKENS},
                tools=[tools.PYTHON, tools.READ_DOCUMENT, cleaner.CLEAN_DATA],
                handlers={cleaner.TOOL_NAME: clean},
                budget=Budget(Limits(max_tokens=10**9, max_cost_usd=1, final_reserve_tokens=0,
                                     final_reserve_usd=0, max_output_tokens=MAX_TOKENS,
                                     wall_clock_guard_s=900), Prices(0, 0, 0)),
                trace=Trace(out / f"run{number}"),
                initial_messages=prompt.build(
                    question=question, guidelines="Answer briefly.",
                    data_files=[{"name": "sales.csv", "profile": profile("sales.csv", rows)}],
                    primary="sales.csv", documents=[], inline_limit_chars=0, glossary=None),
                output_limit_chars=4000, first_tool=cleaner.TOOL_NAME)
            before = limited.requests
            while protocol.terminal is None and protocol._asking_first():
                protocol.step(limited)
            results.append({"run": number, "requests": limited.requests - before,
                            "obtained": protocol.first_done})
    summary = {"runs": results, "obtained": sum(r["obtained"] for r in results),
               "requests": limited.requests, "spent_yuan": round(limited.spent, 6),
               "stopped": limited.stopped}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def read_key(path: Path = ENV_FILE) -> str:
    """The one line that is needed; nothing else of the file is kept."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == KEY_NAME and value.strip():
                return value.strip().strip("\"'")
    raise SystemExit(f"{KEY_NAME} is not set in {path}")


class _Stub(BaseHTTPRequestHandler):
    """Answers in turn: a good call, bad arguments, another tool, no call."""
    count = 0

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).count += 1
        user = request["messages"][1]["content"]
        name = next(c for c in ("region", "product", "store", "category", "revenue")
                    if f'"name": "{c}"' in user)
        good = json.dumps({"columns": [{"name": name, "role": "dimension"}], "write_columns": []})
        calls = [("clean_data", good), ("clean_data", '{"columns": []}'),
                 ("python", '{"code": "1"}'), None][(self.count - 1) % 4]
        message = {"role": "assistant", "content": "stub"}
        if calls:
            message["tool_calls"] = [{"id": f"c{self.count}", "type": "function", "function": {
                "name": calls[0], "arguments": calls[1]}}]
        body = json.dumps({"model": "stub", "choices": [{"message": message,
                                                         "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 900, "completion_tokens": 120}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def dry_run(out: Path) -> dict:
    _Stub.count = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = ChatClient(f"http://127.0.0.1:{server.server_address[1]}", "stub-key",
                            timeout_s=10, max_attempts=1, retry_wait_s=0)
        return run(client, out)
    finally:
        server.shutdown()
        server.server_close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--send", action="store_true", help="make the paid requests")
    mode.add_argument("--dry-run", action="store_true", help="local stub only")
    parser.add_argument("--out", help="for --dry-run")
    args = parser.parse_args(argv)
    if args.dry_run:
        if not args.out:
            parser.error("--dry-run needs --out")
        print(json.dumps(dry_run(Path(args.out))))
    elif args.send:
        if args.out:
            parser.error("--send always writes to " + str(OUT))
        if OUT.exists():
            raise SystemExit(f"{OUT} exists: the approved run has been made")
        client = ChatClient(BASE_URL, read_key(), timeout_s=120, max_attempts=1, retry_wait_s=0)
        print(json.dumps(run(client, OUT)))
    else:
        rows = table(CASES[0][0])
        messages = prompt.build(
            question=CASES[0][1], guidelines="Answer briefly.",
            data_files=[{"name": "sales.csv", "profile": profile("sales.csv", rows)}],
            primary="sales.csv", documents=[], inline_limit_chars=0, glossary=None)
        print(json.dumps({"model": MODEL, "base_url": BASE_URL, "max_tokens": MAX_TOKENS,
                          "runs": len(CASES), "max_requests": MAX_REQUESTS,
                          "cap_yuan": CAP_YUAN, "tools": [cleaner.CLEAN_DATA],
                          "messages": messages}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
