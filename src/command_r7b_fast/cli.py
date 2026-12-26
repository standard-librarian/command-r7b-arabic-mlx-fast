"""CLI entry point (`r7b-fast`) for Command R7B Arabic MLX & Metal inference engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .convert import PROFILES, convert_gguf_to_mlx
from .engine import CommandR7BEngine, DEFAULT_SYSTEM_PROMPT
from .server import serve_http

DEFAULT_PACKED_DIR = Path.home() / ".cache/huggingface/hub/local-mlx/command-r7b-arabic-fast"
DEFAULT_GGUF_PATH = Path.home() / ".cache/huggingface/hub/local-gguf/C4AI-Command-R7B-Arabic-02-2025-q4_k_s.gguf"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="r7b-fast", description="Extreme Apple Silicon MLX engine for Command R7B Arabic")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert local Command R7B Arabic GGUF to pre-fused packed MLX format")
    p_conv.add_argument("--gguf", default=str(DEFAULT_GGUF_PATH))
    p_conv.add_argument("--out", default=str(DEFAULT_PACKED_DIR))
    p_conv.add_argument("--profile", choices=list(PROFILES.keys()), default="balanced")
    p_conv.add_argument("--recipe", default=None, help="Override quant recipe (e.g. q4_g128, q3_g64, q3_g128, q4_g64)")
    p_conv.add_argument("--vocab-tier", default=None, help="Override vocab tier (full, ar_en_full, ar_en_64k)")
    p_conv.add_argument("--no-pack", action="store_true", help="Write standard unfused MLX safetensors instead of pre-packed")

    p_chat = sub.add_parser("chat", help="Run a single chat turn")
    p_chat.add_argument("prompt", help="User prompt")
    p_chat.add_argument("--model-dir", default=str(DEFAULT_PACKED_DIR))
    p_chat.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)
    p_chat.add_argument("--max-tokens", type=int, default=256)
    p_chat.add_argument("--temp", type=float, default=0.0)
    p_chat.add_argument("--json", action="store_true")

    p_srv = sub.add_parser("serve", help="Run OpenAI-compatible HTTP server with lazy idle-unload")
    p_srv.add_argument("--model-dir", default=str(DEFAULT_PACKED_DIR))
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=18795)
    p_srv.add_argument("--idle-unload", type=float, default=180.0)
    p_srv.add_argument("--kv-bits", type=int, default=8, help="KV cache bits (8=lossless half-RAM, 4, or 0 for FP16)")
    p_srv.add_argument("--preload", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "convert":
        prof = PROFILES[args.profile]
        recipe = args.recipe or prof["recipe"]
        vocab_tier = args.vocab_tier or prof["vocab_tier"]
        stats = convert_gguf_to_mlx(
            Path(args.gguf),
            Path(args.out),
            recipe=recipe,
            vocab_tier=vocab_tier,
            pack_fused=not args.no_pack,
        )
        print(json.dumps(stats, indent=2))
        return 0

    if args.cmd == "chat":
        eng = CommandR7BEngine(args.model_dir, idle_unload_s=0)
        load_s = eng.load()
        res = eng.chat(
            [{"role": "system", "content": args.system}, {"role": "user", "content": args.prompt}],
            max_tokens=args.max_tokens,
            temperature=args.temp,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "text": res.text,
                        "load_s": load_s,
                        "ttft_ms": res.ttft_ms,
                        "gen_ms": res.gen_ms,
                        "wall_s": res.wall_s,
                        "tokens": res.generated_tokens,
                        "prompt_tokens": res.prompt_tokens + res.cached_tokens,
                        "cached_tokens": res.cached_tokens,
                        "tok_per_s": res.tok_per_s,
                        "active_gpu_mb": res.active_gpu_mb,
                        "peak_gpu_mb": res.peak_gpu_mb,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(res.text)
            print(
                f"\n[r7b-fast] load={load_s:.2f}s | ttft={res.ttft_ms:.0f}ms | "
                f"{res.generated_tokens} tok @ {res.tok_per_s:.2f} tok/s | GPU={res.active_gpu_mb:.0f} MB",
                file=sys.stderr,
            )
        eng.unload()
        return 0

    if args.cmd == "serve":
        serve_http(
            args.model_dir,
            host=args.host,
            port=args.port,
            idle_unload_s=args.idle_unload,
            preload=args.preload,
            kv_bits=(args.kv_bits if args.kv_bits and args.kv_bits > 0 else None),
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
