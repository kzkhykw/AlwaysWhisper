"""Optional Loyal local LLM backend: endpoint selection, timeout, Ollama-compatible shim."""
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alwayswhisper.live import loyal_ollama_shim as shim
from alwayswhisper.live import translator as tr


def _env(values):
    return lambda name: values.get(name, "")


def test_default_local_endpoint_is_ollama(monkeypatch):
    monkeypatch.setattr(tr, "_env_value", _env({}))
    assert tr._local_endpoint(None) == "http://127.0.0.1:11434/api/chat"
    assert tr.DEFAULT_LOCAL_MODEL == "qwen3.5:9b"


def test_loyal_backend_selects_shim(monkeypatch):
    monkeypatch.setattr(tr, "_env_value", _env({"LOCAL_LLM_BACKEND": "loyal"}))
    assert tr._local_endpoint(None) == "http://127.0.0.1:11435/api/chat"


def test_explicit_ollama_url_wins_over_backend(monkeypatch):
    monkeypatch.setattr(tr, "_env_value", _env({"LOCAL_LLM_BACKEND": "loyal",
                                               "OLLAMA_API_URL": "http://127.0.0.1:9999/api/chat"}))
    assert tr._local_endpoint(None) == "http://127.0.0.1:9999/api/chat"
    assert tr._local_endpoint("http://example/api/chat") == "http://example/api/chat"


def test_local_timeout_override(monkeypatch):
    monkeypatch.setattr(tr, "_env_value", _env({}))
    assert tr._local_timeout(tr.DEFAULT_TIMEOUT_SEC) == tr.DEFAULT_TIMEOUT_SEC
    monkeypatch.setattr(tr, "_env_value", _env({"LOCAL_LLM_TIMEOUT_SEC": "90"}))
    assert tr._local_timeout(tr.DEFAULT_TIMEOUT_SEC) == 90.0
    assert tr._local_timeout(5.0) == 5.0  # explicit timeout wins
    monkeypatch.setattr(tr, "_env_value", _env({"LOCAL_LLM_TIMEOUT_SEC": "abc"}))
    assert tr._local_timeout(tr.DEFAULT_TIMEOUT_SEC) == tr.DEFAULT_TIMEOUT_SEC


def test_translate_local_uses_loyal_endpoint_and_timeout(monkeypatch):
    monkeypatch.setattr(tr, "_env_value", _env({"LOCAL_LLM_BACKEND": "loyal",
                                               "LOCAL_LLM_TIMEOUT_SEC": "75"}))
    seen = {}

    def post(url, headers, payload, timeout):
        seen.update(url=url, timeout=timeout, model=payload["model"])
        return {"message": {"role": "assistant", "content": "Hello."}, "done": True}

    out = tr.translate("こんにちは", backend="local", post_json=post)
    assert out == "Hello."
    assert seen["url"] == "http://127.0.0.1:11435/api/chat"
    assert seen["timeout"] == 75.0
    assert seen["model"] == "qwen3.5:9b"


def test_shim_builds_openai_request_from_ollama_chat():
    payload, stream, thinking = shim.build_openai_request(
        {"model": "qwen3.5:9b", "messages": [{"role": "user", "content": "hi"}],
         "stream": False, "options": {"temperature": 0.2, "num_predict": 50}}, False)
    assert payload["model"] == "loyal"
    assert payload["messages"] == [{"role": "user", "content": "hi"}]
    assert stream is False and thinking is False
    assert payload["temperature"] == 0.2 and payload["max_tokens"] == 50
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_shim_strips_think_block():
    assert shim._strip_think("<think>x</think>answer") == "answer"


class _FakeLoyal(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeLoyal.requests.append((self.path, body))
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "<think></think>Hello."},
                                        "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 3, "completion_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_shim_forwards_ollama_chat_to_openai_server(monkeypatch):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLoyal)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    monkeypatch.setattr(shim, "UPSTREAM", f"http://127.0.0.1:{upstream.server_address[1]}")
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), shim.Handler)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{proxy.server_address[1]}/api/chat",
            data=json.dumps({"model": "qwen3.5:9b", "stream": False,
                             "messages": [{"role": "user", "content": "こんにちは"}]}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.load(r)
    finally:
        proxy.shutdown()
        upstream.shutdown()
    assert out["message"]["content"] == "Hello."
    assert out["done"] is True
    path, body = _FakeLoyal.requests[-1]
    assert path == "/v1/chat/completions" and body["model"] == "loyal"


def test_shim_warmup_uses_translation_prompts():
    prompts = shim._warmup_prompts()
    assert [name for name, _ in prompts] == ["translate ja->en", "translate en->ja"]
