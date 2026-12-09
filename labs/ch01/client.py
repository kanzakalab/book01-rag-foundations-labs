"""One small client for local and hosted chat models, over plain HTTP.

Two wire formats cover almost every runtime:
  * OpenAI-compatible:  POST {base}/chat/completions, streaming as server-sent events
  * Ollama native:      POST {base}/api/chat, streaming as one JSON object per line

The client adds what production code needs and demos leave out: a timeout on every call,
retries only for errors that retrying can fix, streaming with a hard stop, and usage numbers.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterator

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class ModelError(Exception):
    """A call failed in a way the caller must handle; `retryable` says whether trying again helps."""

    def __init__(self, message: str, status: int | None = None, retryable: bool = False,
                 retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after_s = retry_after_s


@dataclass
class Reply:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0
    attempts: int = 1


@dataclass
class ClientConfig:
    base_url: str
    model: str
    flavor: str = "openai"            # "openai" or "ollama"
    api_key: str = ""
    timeout_s: float = 30.0
    max_attempts: int = 3
    backoff_base_s: float = 0.5
    max_wait_s: float = 30.0          # a server asking us to wait longer than this is an outage
    temperature: float = 0.0
    seed: int | None = 7
    max_tokens: int = 512


@dataclass
class ModelClient:
    config: ClientConfig
    sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=lambda: random.Random(0))

    # ---- request building -------------------------------------------------
    def _request(self, messages: list[dict], stream: bool) -> urllib.request.Request:
        c = self.config
        if c.flavor == "ollama":
            url = c.base_url.rstrip("/") + "/api/chat"
            options = {"temperature": c.temperature, "num_predict": c.max_tokens}
            if c.seed is not None:
                options["seed"] = c.seed
            body = {"model": c.model, "messages": messages, "stream": stream, "options": options}
        else:
            url = c.base_url.rstrip("/") + "/chat/completions"
            body = {"model": c.model, "messages": messages, "stream": stream,
                    "temperature": c.temperature, "max_tokens": c.max_tokens}
            if c.seed is not None:
                body["seed"] = c.seed
        headers = {"Content-Type": "application/json"}
        if c.api_key:
            headers["Authorization"] = f"Bearer {c.api_key}"
        return urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")

    # ---- one attempt -------------------------------------------------------
    def _open(self, req: urllib.request.Request):
        try:
            return urllib.request.urlopen(req, timeout=self.config.timeout_s)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            raise ModelError(f"HTTP {exc.code}: {detail}", exc.code, exc.code in RETRYABLE_STATUS,
                             retry_after(exc.headers.get("Retry-After"))) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ModelError(f"connection failed: {reason}", None, True) from None

    def _parse(self, raw: bytes) -> tuple[str, int | None, int | None]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise ModelError("model server returned invalid JSON", None, True) from None
        if self.config.flavor == "ollama":
            return (data.get("message", {}).get("content", ""),
                    data.get("prompt_eval_count"), data.get("eval_count"))
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return choice.get("message", {}).get("content", ""), usage.get("prompt_tokens"), usage.get("completion_tokens")

    # ---- retries -----------------------------------------------------------
    def _with_retries(self, attempt: Callable[[], Reply]) -> Reply:
        last: ModelError | None = None
        for n in range(1, self.config.max_attempts + 1):
            try:
                reply = attempt()
                reply.attempts = n
                return reply
            except ModelError as exc:
                last = exc
                if not exc.retryable or n == self.config.max_attempts:
                    break
                delay = self.config.backoff_base_s * (2 ** (n - 1))
                delay += self.rng.uniform(0, delay)  # exponential backoff with jitter
                if exc.retry_after_s is not None:
                    if exc.retry_after_s > self.config.max_wait_s:
                        break                        # the server's own estimate says: not soon
                    delay = max(delay, exc.retry_after_s)
                self.sleep(delay)
        assert last is not None
        raise last

    # ---- public API --------------------------------------------------------
    def chat(self, messages: list[dict]) -> Reply:
        def attempt() -> Reply:
            start = time.monotonic()
            with self._open(self._request(messages, stream=False)) as resp:
                text, pt, ct = self._parse(resp.read())
            return Reply(text, self.config.model, pt, ct, time.monotonic() - start)
        return self._with_retries(attempt)

    def stream(self, messages: list[dict], max_chars: int = 20_000) -> Iterator[str]:
        """Yield text pieces as they arrive. Stops at max_chars even if the server does not."""
        resp = self._open(self._request(messages, stream=True))
        total = 0
        with resp:
            for piece in iter_stream_pieces(resp, self.config.flavor):
                total += len(piece)
                if total > max_chars:
                    raise ModelError(f"stream exceeded {max_chars} characters; stopped", None, False)
                yield piece


def retry_after(header: str | None) -> float | None:
    """Seconds from a Retry-After header; the HTTP-date form is treated as unknown."""
    try:
        return max(0.0, float(header)) if header else None
    except ValueError:
        return None


def iter_stream_pieces(lines: Iterator[bytes], flavor: str) -> Iterator[str]:
    """Parse either streaming format into text pieces; raise if the stream ends without finishing."""
    finished = False
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        if flavor == "ollama":
            event = json.loads(line)
            piece = event.get("message", {}).get("content", "")
            finished = bool(event.get("done"))
        else:
            if not line.startswith("data:"):
                continue  # comments and keep-alives
            payload = line[5:].strip()
            if payload == "[DONE]":
                finished = True
                break
            event = json.loads(payload)
            piece = (event.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
        if piece:
            yield piece
        if finished:
            break
    if not finished:
        raise ModelError("stream ended before the model finished", None, True)
