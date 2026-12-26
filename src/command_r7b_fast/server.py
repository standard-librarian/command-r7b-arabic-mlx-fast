"""OpenAI-compatible HTTP daemon for Command R7B Arabic with lazy idle-unload (<1 MB idle GPU RAM)."""

from __future__ import annotations

import json
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .engine import CommandR7BEngine, DEFAULT_SYSTEM_PROMPT


def serve_http(
    model_dir: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 18795,
    idle_unload_s: float = 180.0,
    preload: bool = False,
    vocab_tier: str | None = None,
) -> None:
    engine = CommandR7BEngine(model_dir, vocab_tier=vocab_tier, idle_unload_s=idle_unload_s)
    if preload:
        dt = engine.load()
        print(f"[r7b-server] Preloaded {model_dir} in {dt}s ({engine.status()['active_gpu_mb']} MB GPU)", flush=True)

    stop_evt = threading.Event()

    def _watchdog() -> None:
        while not stop_evt.wait(10.0):
            if engine.maybe_idle_unload():
                print("[r7b-server] Idle timeout reached -> unloaded GPU weights (<1 MB GPU RAM)", flush=True)

    threading.Thread(target=_watchdog, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/status"):
                self._send_json(200, {"ok": True, "service": "command-r7b-arabic-mlx-fast", **engine.status()})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": "command-r7b-arabic-mlx-fast", "object": "model", "owned_by": "local"}],
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return

            if self.path == "/unload":
                unloaded = engine.unload()
                self._send_json(200, {"ok": True, "unloaded": unloaded, **engine.status()})
                return

            if self.path in ("/v1/chat/completions", "/chat"):
                messages = body.get("messages")
                if not messages:
                    prompt = body.get("prompt", "")
                    system = body.get("system", DEFAULT_SYSTEM_PROMPT)
                    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
                max_tokens = int(body.get("max_tokens", 256))
                temperature = float(body.get("temperature", 0.0))
                top_p = float(body.get("top_p", 0.9))

                try:
                    res = engine.chat(messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return

                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": "command-r7b-arabic-mlx-fast",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res.text},
                                "finish_reason": "length" if res.generated_tokens >= max_tokens else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens + res.cached_tokens,
                            "cached_tokens": res.cached_tokens,
                            "completion_tokens": res.generated_tokens,
                            "total_tokens": res.prompt_tokens + res.cached_tokens + res.generated_tokens,
                        },
                        "timings": {
                            "ttft_ms": res.ttft_ms,
                            "gen_ms": res.gen_ms,
                            "wall_s": res.wall_s,
                            "tok_per_s": res.tok_per_s,
                            "active_gpu_mb": res.active_gpu_mb,
                            "peak_gpu_mb": res.peak_gpu_mb,
                        },
                    },
                )
                return

            self._send_json(404, {"error": "not_found"})

    httpd = ThreadingHTTPServer((host, port), Handler)

    def _shutdown(signum, frame):
        stop_evt.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"[r7b-server] Listening on http://{host}:{port} (idle_unload_s={idle_unload_s})", flush=True)
    try:
        httpd.serve_forever()
    finally:
        stop_evt.set()
        engine.unload()
        httpd.server_close()
