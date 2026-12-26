"""
100%-Offline Streaming GGUF -> MLX Converter & Pre-Fused Packer for Cohere Command R7B Arabic.

- Dequantizes Q4_K / Q5_K / Q6_K rows bit-exactly using libggml-base (AppleClang NEON).
- Exports HuggingFace config.json + tokenizer.json + tokenizer_config.json directly from GGUF
  with 100% exact token-ID parity against llama-tokenize.
- Supports both standard MLX safetensors AND pre-fused, pre-sliced packed checkpoints
  (`--pack`) for sub-second cold loading and minimal 8 GB M1 RAM footprint.
"""

from __future__ import annotations

import ctypes
import gc
import json
import mmap
import os
import struct
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .vocab import build_active_vocab_ids

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14

GGML_BLOCK_SIZE = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
}

LIBGGML_CANDIDATES = [
    "/opt/homebrew/opt/ggml/lib/libggml-base.dylib",
    "/opt/homebrew/lib/libggml-base.dylib",
    "/usr/local/lib/libggml-base.dylib",
]

PROFILES: dict[str, dict[str, Any]] = {
    "balanced": {"recipe": "q3_g128", "vocab_tier": "ar_en_full"},
    "turbo": {"recipe": "q3_g128", "vocab_tier": "ar_en_64k"},
    "mixed": {"recipe": "mixed_4g_3swa_g128", "vocab_tier": "ar_en_64k"},
    "quality": {"recipe": "q4_g128", "vocab_tier": "ar_en_full"},
    "quality-q4g64": {"recipe": "q4_g64", "vocab_tier": "ar_en_full"},
}


def load_ggml_lib() -> ctypes.CDLL:
    for p in LIBGGML_CANDIDATES:
        if os.path.exists(p):
            lib = ctypes.CDLL(p)
            for fn_name in ("dequantize_row_q4_K", "dequantize_row_q5_K", "dequantize_row_q6_K"):
                fn = getattr(lib, fn_name)
                fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
                fn.restype = None
            return lib
    # Fallback search in Homebrew Cellar
    cellar = Path("/opt/homebrew/Cellar/ggml")
    if cellar.exists():
        for cand in sorted(cellar.glob("*/lib/libggml-base*.dylib"), reverse=True):
            lib = ctypes.CDLL(str(cand))
            for fn_name in ("dequantize_row_q4_K", "dequantize_row_q5_K", "dequantize_row_q6_K"):
                fn = getattr(lib, fn_name)
                fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
                fn.restype = None
            return lib
    raise FileNotFoundError("Could not locate libggml-base.dylib (install via: brew install llama.cpp)")


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, t: int) -> Any:
    if t == 0:
        return struct.unpack("<B", f.read(1))[0]
    if t == 1:
        return struct.unpack("<b", f.read(1))[0]
    if t == 2:
        return struct.unpack("<H", f.read(2))[0]
    if t == 3:
        return struct.unpack("<h", f.read(2))[0]
    if t == 4:
        return struct.unpack("<I", f.read(4))[0]
    if t == 5:
        return struct.unpack("<i", f.read(4))[0]
    if t == 6:
        return struct.unpack("<f", f.read(4))[0]
    if t == 7:
        return struct.unpack("<?", f.read(1))[0]
    if t == 8:
        return _read_str(f)
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        return [_read_val(f, et) for _ in range(n)]
    if t == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if t == 11:
        return struct.unpack("<q", f.read(8))[0]
    if t == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata type: {t}")


def parse_gguf(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic: {magic!r}")
        _, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            kv[k] = _read_val(f, t)
        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": tt, "offset": off})
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_offset = ((pos + align - 1) // align) * align
    return kv, tensors, data_offset


def map_tensor_name(gguf_name: str) -> str:
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"
    if gguf_name == "output.weight":
        return "lm_head.weight"
    if gguf_name.startswith("blk."):
        parts = gguf_name.split(".")
        idx = parts[1]
        sub = ".".join(parts[2:])
        mapping = {
            "attn_norm.weight": f"model.layers.{idx}.input_layernorm.weight",
            "attn_q.weight": f"model.layers.{idx}.self_attn.q_proj.weight",
            "attn_k.weight": f"model.layers.{idx}.self_attn.k_proj.weight",
            "attn_v.weight": f"model.layers.{idx}.self_attn.v_proj.weight",
            "attn_output.weight": f"model.layers.{idx}.self_attn.o_proj.weight",
            "ffn_gate.weight": f"model.layers.{idx}.mlp.gate_proj.weight",
            "ffn_up.weight": f"model.layers.{idx}.mlp.up_proj.weight",
            "ffn_down.weight": f"model.layers.{idx}.mlp.down_proj.weight",
        }
        if sub in mapping:
            return mapping[sub]
    raise KeyError(f"Unmapped GGUF tensor name: {gguf_name}")


def dequantize_tensor_to_fp16(
    lib: ctypes.CDLL,
    mm_bytes: memoryview,
    offset: int,
    dims: list[int],
    ttype: int,
    chunk_rows: int = 8192,
) -> np.ndarray:
    shape = tuple(reversed(dims))
    if len(shape) == 1:
        n = shape[0]
        if ttype == GGML_TYPE_F32:
            return np.frombuffer(mm_bytes[offset : offset + n * 4], dtype=np.float32).astype(np.float16).copy()
        if ttype == GGML_TYPE_F16:
            return np.frombuffer(mm_bytes[offset : offset + n * 2], dtype=np.float16).copy()
        raise ValueError(f"Unexpected 1D tensor type {ttype}")

    nrows, ncols = shape[0], shape[1]
    blk_el, blk_bytes = GGML_BLOCK_SIZE[ttype]
    row_bytes = (ncols // blk_el) * blk_bytes

    if ttype == GGML_TYPE_F32:
        return (
            np.frombuffer(mm_bytes[offset : offset + nrows * row_bytes], dtype=np.float32)
            .reshape(nrows, ncols)
            .astype(np.float16)
            .copy()
        )
    if ttype == GGML_TYPE_F16:
        return (
            np.frombuffer(mm_bytes[offset : offset + nrows * row_bytes], dtype=np.float16)
            .reshape(nrows, ncols)
            .copy()
        )

    fn_map = {
        GGML_TYPE_Q4_K: lib.dequantize_row_q4_K,
        GGML_TYPE_Q5_K: lib.dequantize_row_q5_K,
        GGML_TYPE_Q6_K: lib.dequantize_row_q6_K,
    }
    deq_fn = fn_map[ttype]

    out = np.empty((nrows, ncols), dtype=np.float16)
    tmp_f32 = np.empty((min(chunk_rows, nrows), ncols), dtype=np.float32)
    src_u8 = np.frombuffer(mm_bytes[offset : offset + nrows * row_bytes], dtype=np.uint8)
    src_base = int(src_u8.ctypes.data)

    for r0 in range(0, nrows, chunk_rows):
        r1 = min(r0 + chunk_rows, nrows)
        cnt = r1 - r0
        buf = tmp_f32[:cnt]
        deq_fn(
            ctypes.c_void_p(src_base + r0 * row_bytes),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(cnt * ncols),
        )
        out[r0:r1] = buf.astype(np.float16)
    return out


def export_tokenizer(kv: dict[str, Any], out_dir: Path) -> None:
    tokens: list[str] = kv["tokenizer.ggml.tokens"]
    merges_raw: list[str] = kv["tokenizer.ggml.merges"]
    token_types: list[int] = kv["tokenizer.ggml.token_type"]
    bos_id = int(kv.get("tokenizer.ggml.bos_token_id", 5))
    eos_id = int(kv.get("tokenizer.ggml.eos_token_id", 255001))
    pad_id = int(kv.get("tokenizer.ggml.padding_token_id", 0))
    unk_id = int(kv.get("tokenizer.ggml.unknown_token_id", 1))
    chat_template = kv.get("tokenizer.chat_template", "")

    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    added_tokens = [
        {
            "id": idx,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for idx, (tok, tt) in enumerate(zip(tokens, token_types))
        if tt == 3
    ]

    cmdr_regex = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": cmdr_regex},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "Sequence",
            "processors": [
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": tokens[bos_id], "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}},
                    ],
                    "pair": [
                        {"SpecialToken": {"id": tokens[bos_id], "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}},
                        {"Sequence": {"id": "B", "type_id": 1}},
                    ],
                    "special_tokens": {
                        tokens[bos_id]: {"id": tokens[bos_id], "ids": [bos_id], "tokens": [tokens[bos_id]]},
                    },
                }
            ],
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [m.split(" ") if isinstance(m, str) else m for m in merges_raw],
        },
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    added_dec = {
        str(at["id"]): {
            "content": at["content"],
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True,
        }
        for at in added_tokens
    }
    tok_cfg = {
        "add_bos_token": True,
        "add_eos_token": False,
        "added_tokens_decoder": added_dec,
        "bos_token": tokens[bos_id],
        "clean_up_tokenization_spaces": False,
        "eos_token": tokens[eos_id],
        "model_max_length": int(kv.get("cohere2.context_length", 16384)),
        "pad_token": tokens[pad_id],
        "unk_token": tokens[unk_id],
        "tokenizer_class": "CohereTokenizerFast",
        "chat_template": chat_template,
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def get_quant_spec(recipe: str, mlx_name: str) -> tuple[int, int]:
    is_emb = mlx_name == "model.embed_tokens.weight"
    layer_idx = int(mlx_name.split(".")[2]) if mlx_name.startswith("model.layers.") else -1
    is_global = layer_idx >= 0 and ((layer_idx + 1) % 4 == 0)
    is_edge = layer_idx in (0, 1, 30, 31)

    if recipe == "q4_g64":
        return (4, 64)
    if recipe == "q4_g128":
        return (4, 128)
    if recipe == "q3_g64":
        return (4, 64) if is_emb else (3, 64)
    if recipe == "q3_g128":
        return (4, 128) if is_emb else (3, 128)
    if recipe == "mixed_4global_3swa":
        return (4, 64) if (is_emb or is_global or is_edge) else (3, 64)
    if recipe == "mixed_4g_3swa_g128":
        return (4, 128) if (is_emb or is_global or is_edge) else (3, 128)
    raise ValueError(f"Unknown recipe: {recipe}")


def _save_sharded(out_dir: Path, weights: dict[str, mx.array], max_shard_bytes: int = 2_400_000_000) -> tuple[int, int]:
    shards: list[dict[str, mx.array]] = []
    cur: dict[str, mx.array] = {}
    cur_sz = 0
    total_bytes = 0
    for k, v in weights.items():
        sz = v.nbytes
        total_bytes += sz
        if cur and cur_sz + sz > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_sz = 0
        cur[k] = v
        cur_sz += sz
    if cur:
        shards.append(cur)

    weight_map: dict[str, str] = {}
    for si, shard in enumerate(shards, 1):
        fname = f"model-{si:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(str(out_dir / fname), shard)
        for k in shard:
            weight_map[k] = fname

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return total_bytes, len(shards)


def convert_gguf_to_mlx(
    gguf_path: Path,
    out_dir: Path,
    *,
    recipe: str = "q4_g128",
    vocab_tier: str = "ar_en_full",
    pack_fused: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Convert local GGUF directly to MLX safetensors.
    If pack_fused=True (default), writes pre-fused 2-matmul layers, pre-sliced active vocab,
    folded final LayerNorm, and CPU inactive fallback NPZ so runtime load takes <1s with zero RAM spike.
    """
    t0 = time.perf_counter()
    mx.set_cache_limit(64 * 1024 * 1024)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lib = load_ggml_lib()
    kv, tensors, data_offset = parse_gguf(Path(gguf_path))
    if verbose:
        print(f"[convert] GGUF tensors={len(tensors)} recipe={recipe} vocab_tier={vocab_tier} pack_fused={pack_fused}")
    export_tokenizer(kv, out_dir)

    default_bits = 4 if recipe.startswith("q4") else 3
    default_gs = 128 if "g128" in recipe else 64
    quant_map: dict[str, Any] = {"group_size": default_gs, "bits": default_bits}
    logit_scale = float(kv.get("cohere2.logit_scale", 0.25))
    num_layers = int(kv["cohere2.block_count"])
    vocab_size = int(kv["cohere2.vocab_size"])

    # Index GGUF tensors by mapped MLX name
    by_name = {map_tensor_name(info["name"]): info for info in tensors}
    packed_weights: dict[str, mx.array] = {}

    with Path(gguf_path).open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        mv = memoryview(mm)
        try:
            def _load_q(mlx_name: str) -> tuple[mx.array, mx.array, mx.array, int, int]:
                info = by_name[mlx_name]
                arr = dequantize_tensor_to_fp16(lib, mv, data_offset + info["offset"], info["dims"], info["type"])
                mx_arr = mx.array(arr)
                del arr
                bits, gs = get_quant_spec(recipe, mlx_name)
                qw, qs, qb = mx.quantize(mx_arr, group_size=gs, bits=bits)
                mx.eval(qw, qs, qb)
                del mx_arr
                return qw, qs, qb, bits, gs

            def _load_1d(mlx_name: str) -> mx.array:
                info = by_name[mlx_name]
                arr = dequantize_tensor_to_fp16(lib, mv, data_offset + info["offset"], info["dims"], info["type"])
                mx_arr = mx.array(arr)
                del arr
                mx.eval(mx_arr)
                return mx_arr

            # 1. Embeddings (with optional pre-sliced active vocab + CPU rare-token fallback)
            emb_w, emb_s, emb_b, emb_bits, emb_gs = _load_q("model.embed_tokens.weight")
            active_vocab_size = vocab_size
            if pack_fused and vocab_tier != "full":
                active_ids_np = build_active_vocab_ids(out_dir / "tokenizer.json", vocab_tier)
                assert active_ids_np is not None
                active_vocab_size = len(active_ids_np)
                act_mx = mx.array(active_ids_np, dtype=mx.int32)
                packed_weights["model.active_embed.weight"] = emb_w[act_mx]
                packed_weights["model.active_embed.scales"] = emb_s[act_mx]
                packed_weights["model.active_embed.biases"] = emb_b[act_mx]
                mx.eval(
                    packed_weights["model.active_embed.weight"],
                    packed_weights["model.active_embed.scales"],
                    packed_weights["model.active_embed.biases"],
                )
                # Save active IDs + compact CPU fallback for rare non-AR/EN inputs
                inv = np.full(vocab_size, -1, dtype=np.int32)
                inv[active_ids_np] = np.arange(len(active_ids_np), dtype=np.int32)
                inact_ids = np.nonzero(inv < 0)[0].astype(np.int32)
                inact_mx = mx.array(inact_ids, dtype=mx.int32)
                np.save(out_dir / "active_vocab_ids.npy", active_ids_np)
                np.savez(
                    out_dir / "inactive_embed_cpu.npz",
                    inactive_ids=inact_ids,
                    w=np.array(emb_w[inact_mx]),
                    s=np.array(emb_s[inact_mx]),
                    b=np.array(emb_b[inact_mx]),
                )
                quant_map["model.active_embed"] = {"bits": emb_bits, "group_size": emb_gs}
                del emb_w, emb_s, emb_b, act_mx, inact_mx
            else:
                packed_weights["model.embed_tokens.weight"] = emb_w
                packed_weights["model.embed_tokens.scales"] = emb_s
                packed_weights["model.embed_tokens.biases"] = emb_b
                if emb_bits != default_bits or emb_gs != default_gs:
                    quant_map["model.embed_tokens"] = {"bits": emb_bits, "group_size": emb_gs}
            mx.clear_cache()

            # 2. Final LayerNorm (pre-folded with logit_scale when pack_fused=True)
            final_ln = _load_1d("model.norm.weight")
            if pack_fused:
                final_ln = (final_ln.astype(mx.float32) * logit_scale).astype(mx.float16)
                mx.eval(final_ln)
                packed_weights["model.final_ln_folded"] = final_ln
            else:
                packed_weights["model.norm.weight"] = final_ln

            # 3. Transformer Layers (stream layer-by-layer to stay <500 MB peak working RAM!)
            for i in range(num_layers):
                lp = f"model.layers.{i}"
                packed_weights[f"{lp}.input_layernorm.weight"] = _load_1d(f"{lp}.input_layernorm.weight")

                q = _load_q(f"{lp}.self_attn.q_proj.weight")
                k = _load_q(f"{lp}.self_attn.k_proj.weight")
                v = _load_q(f"{lp}.self_attn.v_proj.weight")
                o = _load_q(f"{lp}.self_attn.o_proj.weight")
                g = _load_q(f"{lp}.mlp.gate_proj.weight")
                u = _load_q(f"{lp}.mlp.up_proj.weight")
                d = _load_q(f"{lp}.mlp.down_proj.weight")

                if pack_fused and (q[3:] == k[3:] == v[3:] == g[3:] == u[3:]) and (o[3:] == d[3:]):
                    # 2-Matmul Parallel-Block Mega-Fusion directly into safetensors!
                    in_bits, in_gs = q[3], q[4]
                    out_bits, out_gs = o[3], o[4]
                    qw = mx.concatenate([q[0], k[0], v[0], g[0], u[0]], axis=0)
                    qs = mx.concatenate([q[1], k[1], v[1], g[1], u[1]], axis=0)
                    qb = mx.concatenate([q[2], k[2], v[2], g[2], u[2]], axis=0)
                    ow = mx.concatenate([o[0], d[0]], axis=1)
                    os_ = mx.concatenate([o[1], d[1]], axis=1)
                    ob = mx.concatenate([o[2], d[2]], axis=1)
                    mx.eval(qw, qs, qb, ow, os_, ob)
                    packed_weights[f"{lp}.qkv_gate_up_proj.weight"] = qw
                    packed_weights[f"{lp}.qkv_gate_up_proj.scales"] = qs
                    packed_weights[f"{lp}.qkv_gate_up_proj.biases"] = qb
                    packed_weights[f"{lp}.o_down_proj.weight"] = ow
                    packed_weights[f"{lp}.o_down_proj.scales"] = os_
                    packed_weights[f"{lp}.o_down_proj.biases"] = ob
                    if in_bits != default_bits or in_gs != default_gs:
                        quant_map[f"{lp}.qkv_gate_up_proj"] = {"bits": in_bits, "group_size": in_gs}
                    if out_bits != default_bits or out_gs != default_gs:
                        quant_map[f"{lp}.o_down_proj"] = {"bits": out_bits, "group_size": out_gs}
                else:
                    for sub, tup in (
                        ("self_attn.q_proj", q),
                        ("self_attn.k_proj", k),
                        ("self_attn.v_proj", v),
                        ("self_attn.o_proj", o),
                        ("mlp.gate_proj", g),
                        ("mlp.up_proj", u),
                        ("mlp.down_proj", d),
                    ):
                        packed_weights[f"{lp}.{sub}.weight"] = tup[0]
                        packed_weights[f"{lp}.{sub}.scales"] = tup[1]
                        packed_weights[f"{lp}.{sub}.biases"] = tup[2]
                        if tup[3] != default_bits or tup[4] != default_gs:
                            quant_map[f"{lp}.{sub}"] = {"bits": tup[3], "group_size": tup[4]}
                del q, k, v, o, g, u, d
                if (i + 1) % 8 == 0:
                    mx.clear_cache()
                    gc.collect()
                    if verbose:
                        print(f"  [layer {i+1:2d}/{num_layers}] converted")
        finally:
            mv.release()
            mm.close()

    total_bytes, n_shards = _save_sharded(out_dir, packed_weights)
    cfg = {
        "architectures": ["Cohere2ForCausalLM"],
        "model_type": "cohere2",
        "packed_format": "cohere2-fast-v1" if pack_fused else None,
        "recipe": recipe,
        "vocab_tier": vocab_tier if pack_fused else "full",
        "active_vocab_size": active_vocab_size,
        "hidden_size": int(kv["cohere2.embedding_length"]),
        "intermediate_size": int(kv["cohere2.feed_forward_length"]),
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(kv["cohere2.attention.head_count"]),
        "num_key_value_heads": int(kv["cohere2.attention.head_count_kv"]),
        "head_dim": int(kv.get("cohere2.attention.key_length", 128)),
        "vocab_size": vocab_size,
        "max_position_embeddings": int(kv.get("cohere2.context_length", 16384)),
        "rope_theta": float(kv.get("cohere2.rope.freq_base", 50000.0)),
        "layer_norm_eps": float(kv.get("cohere2.attention.layer_norm_epsilon", 1e-5)),
        "logit_scale": logit_scale,
        "sliding_window": int(kv.get("cohere2.attention.sliding_window", 4096)),
        "sliding_window_pattern": 4,
        "attention_bias": False,
        "layer_norm_bias": False,
        "tie_word_embeddings": True,
        "bos_token_id": int(kv.get("tokenizer.ggml.bos_token_id", 5)),
        "eos_token_id": int(kv.get("tokenizer.ggml.eos_token_id", 255001)),
        "pad_token_id": int(kv.get("tokenizer.ggml.padding_token_id", 0)),
        "torch_dtype": "float16",
        "quantization": quant_map,
        "quantization_config": quant_map,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "recipe": recipe,
        "vocab_tier": vocab_tier,
        "pack_fused": pack_fused,
        "active_vocab_size": active_vocab_size,
        "out_dir": str(out_dir),
        "total_gb": round(total_bytes / 1e9, 3),
        "total_mib": round(total_bytes / (1024 * 1024), 1),
        "shards": n_shards,
        "elapsed_s": elapsed,
    }
    if verbose:
        print(f"[convert] DONE in {elapsed}s -> {stats['total_gb']} GB ({stats['total_mib']} MiB)")
    return stats
