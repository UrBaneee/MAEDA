"""Chat-completions client. Standard library only.

The body sent is the canonical JSON of the request dictionary, byte for byte
what `request_sha256` in the trace hashes: nothing is added, renamed or dropped.
Endpoint and key are arguments; this module reads no environment file.
"""
from __future__ import annotations

import http.client
import json
import random
import ssl
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from . import waiting
from .canon import canonical_json
from .protocol import ModelCallError

_LOOPBACK = ("127.0.0.1", "::1", "localhost")
_RETRY_STATUS = (408, 429)
_BUSY_WAIT_CAP_S = 60


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # the key never follows a redirect
        return None


class _NotConnected(OSError):
    """DNS, TCP, proxy tunnel or TLS failed, so no request was sent."""


def _timed_connect(base, connect_timeout_s: float):
    class Connection(base):
        def connect(self):
            read = self.timeout
            self.timeout = min(connect_timeout_s, read)
            try:
                super().connect()
            except OSError as exc:
                raise _NotConnected(f"{type(exc).__name__}: {exc}") from exc
            self.timeout = read
            self.sock.settimeout(read)
    return Connection


class _Http(urllib.request.HTTPHandler):
    def __init__(self, connect_timeout_s: float):
        super().__init__()
        self._connection = _timed_connect(http.client.HTTPConnection, connect_timeout_s)

    def http_open(self, request):
        return self.do_open(self._connection, request)


class _Https(urllib.request.HTTPSHandler):
    def __init__(self, connect_timeout_s: float):
        super().__init__()
        self._connection = _timed_connect(http.client.HTTPSConnection, connect_timeout_s)

    def https_open(self, request):
        return self.do_open(self._connection, request, context=self._context)


class ChatClient:
    def __init__(self, base_url: str, api_key: str, *, timeout_s: float, max_attempts: int,
                 retry_wait_s: float, proxies: dict | None = None,
                 connect_timeout_s: float = 10, busy_retries: int = 0):
        parts = urlsplit(base_url)
        if parts.scheme != "https" and parts.hostname not in _LOOPBACK:
            raise ValueError("base_url must be https, or http on this machine")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self.timeout_s, self.max_attempts, self.retry_wait_s = timeout_s, max_attempts, retry_wait_s
        self.busy_retries = busy_retries
        handlers = [_NoRedirect, _Http(connect_timeout_s), _Https(connect_timeout_s)]
        if parts.hostname in _LOOPBACK:
            proxies = {}
        if proxies is not None:
            handlers.append(urllib.request.ProxyHandler(proxies))
        self._opener = urllib.request.build_opener(*handlers)

    def complete(self, request: dict) -> dict:
        body = canonical_json(request).encode("utf-8")
        billed: list = []  # attempts that failed but may have been billed
        log: list = []  # every attempt: how long it took and how it ended
        attempt, busy = 0, 0
        while True:
            retry, connected, started = True, True, time.monotonic()
            turned_away, asked_wait = False, 0.0  # not taken in at all, so not billed
            try:
                parsed = _parse(self._post(body))
                log.append(_attempt(started, True, None))
                return {**parsed, "failed_attempts": billed, "attempts": log}
            except urllib.error.HTTPError as exc:
                detail = exc.read(300).decode("utf-8", "replace")
                error = f"HTTP {exc.code}: {detail}"
                if (exc.code >= 500 and exc.code != 529) or exc.code == 408:  # 529: not taken in
                    billed.append(None)
                retry = exc.code >= 500 or exc.code in _RETRY_STATUS
                turned_away = exc.code in (429, 529)
                after = str(exc.headers.get("Retry-After") or "") if turned_away else ""
                asked_wait = min(float(after), 2 * _BUSY_WAIT_CAP_S) if after.isdigit() else 0.0
            except urllib.error.URLError as exc:  # before a response: refused, DNS, TLS
                error = f"connection failed: {exc.reason}"
                connected = not isinstance(exc.reason, _NotConnected)
                turned_away = not connected and not isinstance(
                    exc.reason.__cause__, ssl.SSLCertVerificationError)
                if isinstance(exc.reason, TimeoutError):
                    billed.append(None)
            except Exception as exc:  # noqa: BLE001 - timeout, reset, unusable body
                error = f"{type(exc).__name__}: {exc}"
                billed.append(None)
            log.append(_attempt(started, connected, error.replace(self._key, "***")[:200]))
            if turned_away and busy < self.busy_retries:  # does not use up an attempt
                delay = min(self.retry_wait_s * 2 ** busy, _BUSY_WAIT_CAP_S)
                delay = max(asked_wait, delay * random.uniform(0.5, 1))  # not all at once
                busy += 1
                time.sleep(delay)
                waiting.add(time.monotonic() - started)
                continue
            attempt += 1
            if not retry or attempt >= self.max_attempts:
                break
            time.sleep(self.retry_wait_s * attempt)
        failure = ModelCallError(error.replace(self._key, "***")[:500], billed)
        failure.log = log
        raise failure

    def _post(self, body: bytes) -> dict:
        request = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        with self._opener.open(request, timeout=self.timeout_s) as response:
            return json.loads(response.read())


def _attempt(started: float, connected: bool, error: str | None) -> dict:
    return {"seconds": round(time.monotonic() - started, 3), "connected": connected,
            "error": error}


def _parse(reply: dict) -> dict:
    """Raises on anything that is not one assistant message."""
    choice = reply["choices"][0]
    message = {k: v for k, v in choice["message"].items() if v is not None}
    if message.get("role") != "assistant":
        raise ValueError("the reply is not an assistant message")
    message.setdefault("content", "")
    usage = reply.get("usage")
    if usage is not None:
        usage = {"prompt_tokens": usage.get("prompt_tokens"),
                 "completion_tokens": usage.get("completion_tokens"),
                 "cached_prompt_tokens":
                     (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                 "provider_usage": usage}
    return {"message": message, "usage": usage, "model": reply.get("model"),
            "finish_reason": choice.get("finish_reason")}
