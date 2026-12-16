#!/usr/bin/env python3
"""Ollama-compatible shim that forwards to the local Loyal 6GB llama-server.

Listens on 127.0.0.1:11435 (override with LOYAL_SHIM_PORT) and accepts the
Ollama endpoints AlwaysWhisper's local translation uses:

  POST /api/chat       -> POST <Loyal>/v1/chat/completions
  POST /api/generate   -> POST <Loyal>/v1/chat/completions
  GET  /api/tags, /api/version, /  (so health checks that probe Ollama work)

The requested Ollama model name (qwen3.8, qwen3.5:9b, ...) is ignored; every
request goes to Loyal (alias "loyal"). Responses are converted back to the
Ollama JSON shape (message.content / response, done, done_reason).

Supported request fields: messages / prompt+system, stream (true -> NDJSON),
think (false -> Loyal thinking off; default off), format ("json" or a JSON
schema), options.temperature, top_p, top_k, min_p, num_predict, seed,
presence_penalty, repeat_penalty, stop. keep_alive and num_ctx are ignored.

Stdlib only. Upstream: LOYAL_UPSTREAM (default http://127.0.0.1:8080).
"""
from __future__ import annotations

import json
import os
import sys
import select
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
PORT = int(os.environ.get("LOYAL_SHIM_PORT", "11435"))
UPSTREAM = os.environ.get("LOYAL_UPSTREAM", "http://127.0.0.1:8080").rstrip("/")
UPSTREAM_TIMEOUT = float(os.environ.get("LOYAL_SHIM_TIMEOUT", "600"))
ALIAS = "loyal"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _strip_think(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text


def build_openai_request(body: dict, generate: bool) -> tuple[dict, bool, bool]:
    """Return (openai payload, stream, thinking_enabled)."""
    if generate:
        messages = []
        if body.get("system"):
            messages.append({"role": "system", "content": str(body["system"])})
        messages.append({"role": "user", "content": str(body.get("prompt", ""))})
    else:
        messages = []
        for m in body.get("messages") or []:
            content = m.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            messages.append({"role": m.get("role", "user"), "content": content})
    think = body.get("think", False)
    thinking = bool(think) and think not in ("false", "off", "none")
    stream = bool(body.get("stream", True))  # Ollama streams by default
    payload: dict = {
        "model": ALIAS,
        "messages": messages,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    opts = body.get("options") or {}
    mapping = {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "seed": "seed",
        "presence_penalty": "presence_penalty",
        "repeat_penalty": "repeat_penalty",
    }
    for src, dst in mapping.items():
        if src in opts and opts[src] is not None:
            payload[dst] = opts[src]
    if opts.get("num_predict") not in (None, -1, -2):
        payload["max_tokens"] = int(opts["num_predict"])
    if opts.get("stop"):
        payload["stop"] = opts["stop"]
    fmt = body.get("format")
    if fmt == "json":
        payload["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": fmt, "strict": False},
        }
    return payload, stream, thinking


class ClientGone(Exception):
    pass


class _CancelWatch:
    """Close the upstream response as soon as the client socket hangs up, so
    llama-server stops generating for a request the caller already abandoned
    (e.g. the live app's 20 s timeout)."""

    def __init__(self, client: socket.socket):
        self.client = client
        self.upstream = None
        self.cancelled = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def attach(self, resp):
        self.upstream = resp
        if self.cancelled:
            self._close_upstream()

    def stop(self):
        self._stop.set()

    def _close_upstream(self):
        # HTTPResponse.close() does not interrupt a read blocked in another
        # thread, so shut the socket down first; llama-server then sees the
        # disconnect and cancels the task.
        resp = self.upstream
        if resp is None:
            return
        try:
            resp.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            resp.close()
        except Exception:
            pass

    def _gone(self) -> bool:
        try:
            r, _, _ = select.select([self.client], [], [], 0.25)
            if not r:
                return False
            return self.client.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _run(self):
        while not self._stop.is_set():
            if self._gone():
                self.cancelled = True
                if self.upstream is not None:
                    self._close_upstream()
                return
            self._stop.wait(0.05)


def _upstream(payload: dict):
    req = urllib.request.Request(
        UPSTREAM + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT)


def _ollama_obj(model: str, generate: bool, content: str, done: bool,
                done_reason: str | None = None, usage: dict | None = None,
                timings: dict | None = None) -> dict:
    obj: dict = {"model": model, "created_at": _now()}
    if generate:
        obj["response"] = content
    else:
        obj["message"] = {"role": "assistant", "content": content}
    obj["done"] = done
    if done:
        obj["done_reason"] = done_reason or "stop"
        usage = usage or {}
        obj["prompt_eval_count"] = usage.get("prompt_tokens", 0)
        obj["eval_count"] = usage.get("completion_tokens", 0)
    return obj


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "loyal-ollama-shim/1.0"

    def log_message(self, fmt, *args):  # concise log to stderr
        sys.stderr.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), fmt % args))

    def _send_json(self, status: int, obj: dict):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/tags":
            self._send_json(200, {"models": [{"name": ALIAS, "model": ALIAS,
                                              "details": {"family": "loyal", "format": "gguf"}}]})
        elif path == "/api/version":
            self._send_json(200, {"version": "loyal-ollama-shim"})
        elif path == "/":
            data = b"Loyal Ollama shim is running"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/ps":
            self._send_json(200, {"models": []})
        else:
            self._send_json(404, {"error": f"not found: {path}"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in ("/api/chat", "/api/generate"):
            self._send_json(404, {"error": f"not found: {path}"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
        except Exception as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return
        generate = path == "/api/generate"
        model = str(body.get("model") or ALIAS)
        payload, stream, thinking = build_openai_request(body, generate)
        t0 = time.time()
        watch = _CancelWatch(self.connection)
        watch.start()
        try:
            resp = _upstream(payload)
        except urllib.error.HTTPError as exc:
            watch.stop()
            if watch.cancelled:
                self.log_message("%s client disconnected; upstream cancelled", path)
                return
            detail = exc.read().decode("utf-8", "replace")[:500]
            self._send_json(502, {"error": f"Loyal upstream HTTP {exc.code}: {detail}"})
            return
        except Exception as exc:
            watch.stop()
            if watch.cancelled:
                self.log_message("%s client disconnected; upstream cancelled", path)
                return
            self._send_json(502, {"error": f"Loyal upstream unreachable at {UPSTREAM}: {exc}"})
            return
        watch.attach(resp)
        try:
            if not stream:
                data = json.load(resp)
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                if not thinking:
                    content = _strip_think(content)
                reason = "length" if choice.get("finish_reason") == "length" else "stop"
                self._send_json(200, _ollama_obj(model, generate, content, True, reason,
                                                 data.get("usage")))
            else:
                self._stream(resp, model, generate, thinking)
        except Exception as exc:
            if watch.cancelled:
                self.log_message("%s client disconnected; upstream cancelled", path)
            else:
                try:
                    self._send_json(500, {"error": f"shim error: {exc}"})
                except Exception:
                    pass
        finally:
            watch.stop()
            resp.close()
            self.log_message("%s model=%s stream=%s %.2fs", path, model, stream, time.time() - t0)

    def _stream(self, resp, model: str, generate: bool, thinking: bool):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(obj: dict):
            line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            self.wfile.write(b"%x\r\n" % len(line) + line + b"\r\n")
            self.wfile.flush()

        finish = "stop"
        usage = None
        pending = ""  # buffer until a leading <think> block ends, when thinking is off
        checked = thinking
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                if choice.get("finish_reason"):
                    finish = "length" if choice["finish_reason"] == "length" else "stop"
                piece = (choice.get("delta") or {}).get("content") or ""
                if not piece:
                    continue
                if not checked:
                    pending += piece
                    if "</think>" in pending:
                        piece = _strip_think(pending)
                        pending = ""
                        checked = True
                    elif len(pending) > 16 and not pending.lstrip().startswith("<"):
                        piece = pending
                        pending = ""
                        checked = True
                    else:
                        continue
                if piece:
                    emit(_ollama_obj(model, generate, piece, False))
        if pending:
            emit(_ollama_obj(model, generate, _strip_think(pending) if not thinking else pending, False))
        emit(_ollama_obj(model, generate, "", True, finish, usage))
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


# ---------------------------------------------------------------------------
# Prompt-cache warmup. Loyal processes prompts at ~37 tok/s, and AlwaysWhisper's
# translation prompt is long, so the first call with a
# prompt takes ~70 s while later calls that share the cached prefix take a few
# seconds. At startup (and every LOYAL_WARMUP_INTERVAL seconds, default 600)
# send each consumer's system prompt once with max_tokens=1 so the prefix is
# cached before the live app needs it. Disable with LOYAL_WARMUP=0.
# ---------------------------------------------------------------------------
WARMUP_ENABLED = os.environ.get("LOYAL_WARMUP", "1") != "0"
WARMUP_INTERVAL = float(os.environ.get("LOYAL_WARMUP_INTERVAL", "600"))


def _warmup_prompts():
    """System prompts AlwaysWhisper sends to the local LLM (JA<->EN caption
    translation), so their prefix is cached before the first live caption."""
    prompts = []
    try:
        from . import translator
    except ImportError:  # run directly as a script: python loyal_ollama_shim.py
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import translator  # type: ignore
    try:
        for d in (translator.JA_TO_EN, translator.EN_TO_JA):
            prompts.append(("translate " + d,
                            translator.build_payload("テスト", d, ALIAS)["messages"]))
    except Exception as exc:
        print(f"warmup: translator prompts unavailable: {exc}", flush=True)
    return prompts


def _loyal_idle() -> bool:
    try:
        with urllib.request.urlopen(UPSTREAM + "/slots", timeout=5) as r:
            slots = json.load(r)
        return not any(s.get("is_processing") for s in slots)
    except Exception:
        return False


def _loyal_ready() -> bool:
    try:
        with urllib.request.urlopen(UPSTREAM + "/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _warm_once(first: bool):
    prompts = _warmup_prompts()
    for name, messages in prompts:
        # On periodic refreshes, wait until Loyal is idle so warmup never delays a live request.
        if not first:
            waited = 0.0
            while not _loyal_idle() and waited < 120:
                time.sleep(2)
                waited += 2
        payload = {
            "model": ALIAS,
            "messages": messages,
            "max_tokens": 1,
            "stream": False,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.time()
        try:
            with _upstream(payload) as resp:
                data = json.load(resp)
            usage = data.get("usage", {})
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            print(f"warmup: {name} {time.time() - t0:.1f}s prompt={usage.get('prompt_tokens')} cached={cached}", flush=True)
        except Exception as exc:
            print(f"warmup: {name} failed: {exc}", flush=True)
            return False
    return True


def _warmup_loop():
    while not _loyal_ready():
        time.sleep(3)
    first = True
    while True:
        _warm_once(first)
        first = False
        if WARMUP_INTERVAL <= 0:
            return
        time.sleep(WARMUP_INTERVAL)


def main():
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    if WARMUP_ENABLED:
        threading.Thread(target=_warmup_loop, daemon=True).start()
    print(f"loyal-ollama-shim listening on http://{HOST}:{PORT} -> {UPSTREAM}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
