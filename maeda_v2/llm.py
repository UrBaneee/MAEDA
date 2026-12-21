"""Chat-completions client. Standard library only.

The body sent is the canonical JSON of the request dictionary, byte for byte
what `request_sha256` in the trace hashes: nothing is added, renamed or dropped.
Endpoint and key are arguments; this module reads no environment file.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .canon import canonical_json
from .protocol import ModelCallError

_LOOPBACK = ("127.0.0.1", "::1", "localhost")
_RETRY_STATUS = (408, 429)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # the key never follows a redirect
        return None


class ChatClient:
    def __init__(self, base_url: str, api_key: str, *, timeout_s: float, max_attempts: int,
                 retry_wait_s: float, proxies: dict | None = None):
        parts = urlsplit(base_url)
        if parts.scheme != "https" and parts.hostname not in _LOOPBACK:
            raise ValueError("base_url must be https, or http on this machine")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self.timeout_s, self.max_attempts, self.retry_wait_s = timeout_s, max_attempts, retry_wait_s
        handlers = [_NoRedirect]
        if parts.hostname in _LOOPBACK:
            proxies = {}
        if proxies is not None:
            handlers.append(urllib.request.ProxyHandler(proxies))
        self._opener = urllib.request.build_opener(*handlers)

    def complete(self, request: dict) -> dict:
        body = canonical_json(request).encode("utf-8")
        billed: list = []  # attempts that failed but may have been billed
        for attempt in range(1, self.max_attempts + 1):
            retry = True
            try:
                reply = self._post(body)
                return {**_parse(reply), "failed_attempts": billed}
            except urllib.error.HTTPError as exc:
                detail = exc.read(300).decode("utf-8", "replace")
                error = f"HTTP {exc.code}: {detail}"
                if exc.code >= 500 or exc.code == 408:
                    billed.append(None)
                retry = exc.code >= 500 or exc.code in _RETRY_STATUS
            except urllib.error.URLError as exc:  # before a response: refused, DNS, TLS
                error = f"connection failed: {exc.reason}"
                if isinstance(exc.reason, TimeoutError):
                    billed.append(None)
            except Exception as exc:  # noqa: BLE001 - timeout, reset, unusable body
                error = f"{type(exc).__name__}: {exc}"
                billed.append(None)
            if not retry or attempt == self.max_attempts:
                break
            time.sleep(self.retry_wait_s * attempt)
        raise ModelCallError(error.replace(self._key, "***")[:500], billed)

    def _post(self, body: bytes) -> dict:
        request = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        with self._opener.open(request, timeout=self.timeout_s) as response:
            return json.loads(response.read())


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
