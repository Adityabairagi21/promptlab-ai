"""Shared fixtures. EchoClient exists only in tests; the application never uses it."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from promptlab.config import Settings
from promptlab.history import HistoryStore
from promptlab.lab import PromptLab
from promptlab.llm.base import LLMClient
from promptlab.schemas import LLMResult, Usage
from promptlab.tokens import TokenCounter


class EchoClient(LLMClient):
    """Returns queued replies and remembers what it was sent."""
    provider, label, model, context_window = "test", "Test client", "test-model", 1000
    supported_params = ("temperature", "max_tokens", "seed")

    def __init__(self, replies=("ok",)):
        self.replies, self.calls = list(replies), []

    def complete(self, messages, params):
        self.calls.append((messages, params))
        item = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(item, Exception):
            raise item
        sent, ignored = params.split(self.supported_params)
        return LLMResult(text=item, provider=self.provider, model=self.model, latency_s=0.5, sent_params=sent,
                         ignored_params=ignored, usage=Usage(input_tokens=10, output_tokens=5, source="reported"))


def word_counter() -> TokenCounter:
    """One token per word: easy to check by hand."""
    return TokenCounter("words", True, encode=lambda t: list(range(len(t.split()))), decode=str)


@pytest.fixture
def make_lab(tmp_path):
    def make(*replies, max_input=500):
        s = Settings("local", "test-model", "", 1000, max_input, 5.0)
        return PromptLab(s, EchoClient(replies or ("ok",)), word_counter(), HistoryStore(tmp_path / "h.db"))
    return make


@pytest.fixture
def api_server():
    """A real HTTP server that answers like an OpenAI-compatible API. Set .script to a list of (status, body)."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            srv.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            status, reply = srv.script.pop(0) if len(srv.script) > 1 else srv.script[0]
            data = reply.encode() if isinstance(reply, str) else json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("retry-after-ms", "1")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    srv.requests, srv.script = [], []
    srv.url = f"http://127.0.0.1:{srv.server_port}/v1"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
