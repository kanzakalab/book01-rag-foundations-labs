"""A fake model server for tests and offline demos, speaking both wire formats.

Behaviours are scripted per request through `FakeServer.script`, a list consumed in order:
  ("ok", text)            reply normally
  ("status", code)        reply with an HTTP error
  ("slow", seconds)       sleep before replying (to trigger client timeouts)
  ("cut", text)           stream part of the text and stop without a final event
  ("limited", seconds)    reply 429 with a Retry-After header
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeServer:
    def __init__(self) -> None:
        self.script: list[tuple[str, object]] = []
        self.requests: list[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep test output quiet
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append({"path": self.path, "body": body,
                                        "auth": self.headers.get("Authorization", "")})
                kind, arg = server.script.pop(0) if server.script else ("ok", "default reply")
                if kind == "status":
                    self.send_response(int(arg))
                    self.end_headers()
                    self.wfile.write(b'{"error": "scripted failure"}')
                    return
                if kind == "limited":
                    self.send_response(429)
                    self.send_header("Retry-After", str(arg))
                    self.end_headers()
                    self.wfile.write(b'{"error": "rate limited"}')
                    return
                if kind == "slow":
                    time.sleep(float(arg))
                    kind, arg = "ok", "late reply"
                ollama = self.path.endswith("/api/chat")
                try:
                    if body.get("stream"):
                        self._stream(str(arg), ollama, complete=(kind != "cut"))
                    else:
                        self._reply(str(arg), ollama)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client stopped reading, which some tests do on purpose

            def _reply(self, text: str, ollama: bool) -> None:
                if ollama:
                    data = {"message": {"role": "assistant", "content": text},
                            "prompt_eval_count": 40, "eval_count": len(text.split()), "done": True}
                else:
                    data = {"choices": [{"message": {"role": "assistant", "content": text}}],
                            "usage": {"prompt_tokens": 40, "completion_tokens": len(text.split())}}
                payload = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _stream(self, text: str, ollama: bool, complete: bool) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson" if ollama else "text/event-stream")
                self.end_headers()
                words = text.split(" ")
                for i, w in enumerate(words):
                    piece = w if i == 0 else " " + w
                    if ollama:
                        line = json.dumps({"message": {"content": piece}, "done": False}) + "\n"
                    else:
                        line = "data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) + "\n\n"
                    self.wfile.write(line.encode())
                    self.wfile.flush()
                if complete:
                    end = json.dumps({"message": {"content": ""}, "done": True}) + "\n" if ollama else "data: [DONE]\n\n"
                    self.wfile.write(end.encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
