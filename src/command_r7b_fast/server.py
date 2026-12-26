"""OpenAI-compatible HTTP daemon for Command R7B Arabic with tool calling, SSE streaming, and lazy idle-unload (<1 MB idle GPU RAM)."""

from __future__ import annotations

import json
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .engine import CommandR7BEngine, DEFAULT_SYSTEM_PROMPT, GenerationResult

MODEL_ID = "command-r7b-arabic-mlx-fast"
DEFAULT_CONTEXT_LENGTH = 65536


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _build_message_and_finish(res: GenerationResult, max_tokens: int) -> tuple[dict[str, Any], str]:
    if res.tool_calls:
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": res.text or None,
            "tool_calls": res.tool_calls,
        }
        return msg, "tool_calls"
    msg = {"role": "assistant", "content": res.text}
    finish = "length" if res.generated_tokens >= max_tokens else "stop"
    return msg, finish


def serve_http(
    model_dir: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 18795,
    idle_unload_s: float = 180.0,
    preload: bool = False,
    vocab_tier: str | None = None,
    kv_bits: int | None = 8,
) -> None:
    engine = CommandR7BEngine(model_dir, vocab_tier=vocab_tier, idle_unload_s=idle_unload_s, kv_bits=kv_bits)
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
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _write_sse(self, payload: dict[str, Any] | str) -> None:
            if isinstance(payload, str):
                chunk = payload.encode("utf-8")
            else:
                chunk = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/status", "/"):
                self._send_json(200, {"ok": True, "service": MODEL_ID, "kv_bits": kv_bits, **engine.status()})
            elif path in ("/v1/models", "/models", "/api/v1/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": MODEL_ID,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "local-mlx",
                                "context_length": DEFAULT_CONTEXT_LENGTH,
                                "max_model_len": DEFAULT_CONTEXT_LENGTH,
                            }
                        ],
                    },
                )
            elif path in ("/props", "/v1/props"):
                self._send_json(
                    200,
                    {
                        "default_generation_settings": {"n_ctx": DEFAULT_CONTEXT_LENGTH},
                        "model_path": MODEL_ID,
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return

            if path == "/unload":
                unloaded = engine.unload()
                self._send_json(200, {"ok": True, "unloaded": unloaded, **engine.status()})
                return

            if path in ("/v1/chat/completions", "/chat", "/chat/completions"):
                messages = body.get("messages")
                if not messages:
                    prompt = body.get("prompt", "")
                    system = body.get("system", DEFAULT_SYSTEM_PROMPT)
                    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
                tools = body.get("tools") or None
                max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
                max_tokens = max(1, min(max_tokens, 2048))
                temperature = float(body.get("temperature", 0.0) or 0.0)
                top_p = float(body.get("top_p", 0.9) or 0.9)
                stream = bool(body.get("stream", False))

                cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                if not stream:
                    try:
                        res = engine.chat(
                            messages,
                            tools=tools,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                        )
                    except Exception as exc:
                        self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                        return

                    msg, finish_reason = _build_message_and_finish(res, max_tokens)
                    print(
                        f"[r7b-server] POST {path} stream=False tools={len(tools or [])} "
                        f"prompt={res.prompt_tokens}+{res.cached_tokens}c gen={res.generated_tokens} "
                        f"ttft={res.ttft_ms:.0f}ms tps={res.tok_per_s} finish={finish_reason} "
                        f"gpu={res.peak_gpu_mb}MB",
                        flush=True,
                    )
                    self._send_json(
                        200,
                        {
                            "id": cmpl_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": res.prompt_tokens + res.cached_tokens,
                                "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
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

                # SSE streaming mode: send keepalive comments during prefill so clients never drop
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                box: dict[str, Any] = {}
                done_evt = threading.Event()

                def _worker() -> None:
                    try:
                        box["res"] = engine.chat(
                            messages,
                            tools=tools,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                        )
                    except Exception as exc:
                        box["err"] = exc
                    finally:
                        done_evt.set()

                threading.Thread(target=_worker, daemon=True).start()
                try:
                    while not done_evt.wait(2.0):
                        self._write_sse(": keepalive\n\n")

                    if "err" in box:
                        self._write_sse({"error": {"message": str(box["err"]), "type": "server_error"}})
                        self._write_sse("data: [DONE]\n\n")
                        return

                    res: GenerationResult = box["res"]
                    msg, finish_reason = _build_message_and_finish(res, max_tokens)
                    print(
                        f"[r7b-server] POST {path} stream=True tools={len(tools or [])} "
                        f"prompt={res.prompt_tokens}+{res.cached_tokens}c gen={res.generated_tokens} "
                        f"ttft={res.ttft_ms:.0f}ms tps={res.tok_per_s} finish={finish_reason} "
                        f"gpu={res.peak_gpu_mb}MB",
                        flush=True,
                    )

                    if res.tool_calls:
                        indexed_tcs = [
                            {
                                "index": idx,
                                "id": tc["id"],
                                "type": "function",
                                "function": tc["function"],
                            }
                            for idx, tc in enumerate(res.tool_calls)
                        ]
                        self._write_sse({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": None, "tool_calls": indexed_tcs}, "finish_reason": None}],
                        })
                    else:
                        self._write_sse({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": res.text}, "finish_reason": None}],
                        })

                    self._write_sse({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens + res.cached_tokens,
                            "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
                            "completion_tokens": res.generated_tokens,
                            "total_tokens": res.prompt_tokens + res.cached_tokens + res.generated_tokens,
                        },
                    })
                    self._write_sse("data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self._send_json(404, {"error": "not_found"})

    httpd = ReusableThreadingHTTPServer((host, port), Handler)

    def _shutdown(signum, frame):
        stop_evt.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"[r7b-server] Listening on http://{host}:{port} (idle_unload_s={idle_unload_s}, kv_bits={kv_bits})", flush=True)
    try:
        httpd.serve_forever()
    finally:
        stop_evt.set()
        engine.unload()
        httpd.server_close()
