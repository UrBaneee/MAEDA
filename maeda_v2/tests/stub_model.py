"""A local chat-completions stand-in on 127.0.0.1. Each request takes the next
scripted item: a tool call, a list of them, or (status, body)."""
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

from maeda_v2.llm import ChatClient


def call(name, args, id_="c1"):
    return {"id": id_, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def reply(calls, content=None):
    calls = calls if isinstance(calls, list) else [calls]
    return {"model": "stub-model", "choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": content, "refusal": None,
        "reasoning_content": "think", "tool_calls": calls}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                  "prompt_tokens_details": {"cached_tokens": 40}}}


@contextmanager
def serve(*script, **client_kw):
    remaining, seen = list(script), []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append({"path": self.path, "authorization": self.headers["Authorization"],
                         "body": self.rfile.read(int(self.headers["Content-Length"]))})
            item = remaining.pop(0) if len(remaining) > 1 else remaining[0]
            status, body = item if isinstance(item, tuple) else (200, reply(item))
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            if status in (301, 302, 307):
                self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    options = {"timeout_s": 10, "max_attempts": 3, "retry_wait_s": 0, **client_kw}
    try:
        yield ChatClient(f"http://127.0.0.1:{server.server_port}/v1", "stub-key",
                         **options), seen
    finally:
        server.shutdown()
        server.server_close()
