"""FastCohere2Model & CommandR7BEngine with lazy idle-unload, prefix KV caching, and async eval."""

from __future__ import annotations

import copy
import gc
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import KVCache, QuantizedKVCache, RotatingKVCache
from transformers import AutoTokenizer

from .kernels import fast_add_layernorm, fast_layernorm, fast_swiglu_cat, fast_swiglu_only
from .tools_protocol import format_cohere2_messages, parse_cohere2_output
from .vocab import build_active_vocab_ids

DEFAULT_SYSTEM_PROMPT = (
    "أنت مساعد شخصي ذكي ومختصر. لو السؤال بالعربي أو المصري جاوب بنفس اللغة والأسلوب بشكل واضح وطبيعي ومباشر بدون حشو. "
    "لو السؤال بالإنجليزي جاوب بإنجليزي واضح ومختصر."
)


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    cached_tokens: int
    generated_tokens: int
    ttft_ms: float
    gen_ms: float
    wall_s: float
    tok_per_s: float
    active_gpu_mb: float
    peak_gpu_mb: float
    raw_text: str = ""
    thinking: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _make_qlinear(w: mx.array, s: mx.array, b: mx.array, bits: int, group_size: int) -> nn.QuantizedLinear:
    out_dim, packed_in = w.shape
    in_dim = packed_in * 32 // bits
    ql = nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=group_size, bits=bits)
    ql.weight = w
    ql.scales = s
    ql.biases = b
    return ql


def _concat_qlinear(layers: list[tuple[mx.array, mx.array, mx.array]], axis: int, bits: int, group_size: int) -> nn.QuantizedLinear:
    w = mx.concatenate([x[0] for x in layers], axis=axis)
    s = mx.concatenate([x[1] for x in layers], axis=axis)
    b = mx.concatenate([x[2] for x in layers], axis=axis)
    mx.eval(w, s, b)
    return _make_qlinear(w, s, b, bits, group_size)


class FastCohere2Layer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        cfg: dict[str, Any],
        lw: dict[str, mx.array],
        qspecs: dict[str, tuple[int, int]],
        *,
        use_metal_kernels: bool = True,
        use_mega_fusion: bool = True,
        fp16_sdpa: bool = True,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", 128))
        self.scale = self.head_dim ** -0.5
        self.sliding_window = int(cfg.get("sliding_window", 4096))
        self.use_sliding_window = (layer_idx + 1) % int(cfg.get("sliding_window_pattern", 4)) != 0
        self.use_metal_kernels = use_metal_kernels
        self.fp16_sdpa = fp16_sdpa
        self.eps = float(cfg.get("layer_norm_eps", 1e-5))
        self.ln_weight = lw["input_layernorm.weight"].astype(mx.float16)
        self.rope = nn.RoPE(self.head_dim, traditional=True, base=float(cfg.get("rope_theta", 50000.0)))

        # Pre-packed 2-matmul fast path (zero runtime concat!)
        if "qkv_gate_up_proj.weight" in lw and "o_down_proj.weight" in lw:
            self.mega_fused = True
            self.split_fused = False
            in_b, in_gs = qspecs["qkv_gate_up_proj"]
            out_b, out_gs = qspecs["o_down_proj"]
            self.qkv_gate_up_proj = _make_qlinear(
                lw["qkv_gate_up_proj.weight"], lw["qkv_gate_up_proj.scales"], lw["qkv_gate_up_proj.biases"], in_b, in_gs
            )
            self.o_down_proj = _make_qlinear(
                lw["o_down_proj.weight"], lw["o_down_proj.scales"], lw["o_down_proj.biases"], out_b, out_gs
            )
            return

        def _t(sub: str) -> tuple[mx.array, mx.array, mx.array]:
            return (lw[f"{sub}.weight"], lw[f"{sub}.scales"], lw[f"{sub}.biases"])

        q_s, k_s, v_s, o_s = (
            qspecs["self_attn.q_proj"],
            qspecs["self_attn.k_proj"],
            qspecs["self_attn.v_proj"],
            qspecs["self_attn.o_proj"],
        )
        g_s, u_s, d_s = qspecs["mlp.gate_proj"], qspecs["mlp.up_proj"], qspecs["mlp.down_proj"]

        self.mega_fused = use_mega_fusion and (q_s == k_s == v_s == g_s == u_s) and (o_s == d_s)
        if self.mega_fused:
            self.split_fused = False
            self.qkv_gate_up_proj = _concat_qlinear(
                [_t("self_attn.q_proj"), _t("self_attn.k_proj"), _t("self_attn.v_proj"), _t("mlp.gate_proj"), _t("mlp.up_proj")],
                axis=0,
                bits=q_s[0],
                group_size=q_s[1],
            )
            self.o_down_proj = _concat_qlinear(
                [_t("self_attn.o_proj"), _t("mlp.down_proj")], axis=1, bits=o_s[0], group_size=o_s[1]
            )
        elif use_mega_fusion and (q_s == k_s == v_s) and (g_s == u_s):
            self.split_fused = True
            self.qkv_proj = _concat_qlinear(
                [_t("self_attn.q_proj"), _t("self_attn.k_proj"), _t("self_attn.v_proj")], axis=0, bits=q_s[0], group_size=q_s[1]
            )
            self.gate_up_proj = _concat_qlinear(
                [_t("mlp.gate_proj"), _t("mlp.up_proj")], axis=0, bits=g_s[0], group_size=g_s[1]
            )
            self.o_proj = _make_qlinear(*_t("self_attn.o_proj"), bits=o_s[0], group_size=o_s[1])
            self.down_proj = _make_qlinear(*_t("mlp.down_proj"), bits=d_s[0], group_size=d_s[1])
        else:
            self.split_fused = False
            self.q_proj = _make_qlinear(*_t("self_attn.q_proj"), bits=q_s[0], group_size=q_s[1])
            self.k_proj = _make_qlinear(*_t("self_attn.k_proj"), bits=k_s[0], group_size=k_s[1])
            self.v_proj = _make_qlinear(*_t("self_attn.v_proj"), bits=v_s[0], group_size=v_s[1])
            self.o_proj = _make_qlinear(*_t("self_attn.o_proj"), bits=o_s[0], group_size=o_s[1])
            self.gate_proj = _make_qlinear(*_t("mlp.gate_proj"), bits=g_s[0], group_size=g_s[1])
            self.up_proj = _make_qlinear(*_t("mlp.up_proj"), bits=u_s[0], group_size=u_s[1])
            self.down_proj = _make_qlinear(*_t("mlp.down_proj"), bits=d_s[0], group_size=d_s[1])

    def _sdpa(self, q: mx.array, k: mx.array, v: mx.array, mask: Any, cache: Any) -> mx.array:
        if isinstance(cache, QuantizedKVCache):
            from mlx_lm.models.base import quantized_scaled_dot_product_attention
            return quantized_scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask, group_size=cache.group_size, bits=cache.bits
            )
        if self.fp16_sdpa:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k, v, scale=self.scale, mask=mask).astype(q.dtype)

    def forward_normed(self, h: mx.array, mask: Any, cache: Any) -> mx.array:
        B, L, _ = h.shape
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        if self.mega_fused:
            qkv_gu = self.qkv_gate_up_proj(h)
            q = qkv_gu[..., :q_dim].reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = qkv_gu[..., q_dim : q_dim + kv_dim].reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = qkv_gu[..., q_dim + kv_dim : q_dim + 2 * kv_dim].reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

            if self.use_sliding_window:
                off = cache.offset if cache is not None else 0
                q = self.rope(q, offset=off)
                k = self.rope(k, offset=off)
            if cache is not None:
                k, v = cache.update_and_fetch(k, v)

            attn_out = self._sdpa(q, k, v, mask, cache).transpose(0, 2, 1, 3).reshape(B, L, q_dim)
            if self.use_metal_kernels:
                cat_in = fast_swiglu_cat(attn_out, qkv_gu)
            else:
                gate = qkv_gu[..., q_dim + 2 * kv_dim : q_dim + 2 * kv_dim + 14336]
                up = qkv_gu[..., q_dim + 2 * kv_dim + 14336 :]
                cat_in = mx.concatenate([attn_out, nn.silu(gate) * up], axis=-1)
            return self.o_down_proj(cat_in)

        if self.split_fused:
            qkv = self.qkv_proj(h)
            q = qkv[..., :q_dim].reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = qkv[..., q_dim : q_dim + kv_dim].reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = qkv[..., q_dim + kv_dim :].reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if self.use_sliding_window:
                off = cache.offset if cache is not None else 0
                q = self.rope(q, offset=off)
                k = self.rope(k, offset=off)
            if cache is not None:
                k, v = cache.update_and_fetch(k, v)
            attn_out = self._sdpa(q, k, v, mask, cache).transpose(0, 2, 1, 3).reshape(B, L, q_dim)
            gu = self.gate_up_proj(h)
            mlp_act = fast_swiglu_only(gu) if self.use_metal_kernels else (nn.silu(gu[..., :14336]) * gu[..., 14336:])
            return self.o_proj(attn_out) + self.down_proj(mlp_act)

        q = self.q_proj(h).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.use_sliding_window:
            off = cache.offset if cache is not None else 0
            q = self.rope(q, offset=off)
            k = self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        attn_out = self._sdpa(q, k, v, mask, cache).transpose(0, 2, 1, 3).reshape(B, L, q_dim)
        return self.o_proj(attn_out) + self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h))


class FastCohere2Model(nn.Module):
    def __init__(
        self,
        model_dir: Path | str,
        *,
        vocab_tier: str | None = None,
        use_metal_kernels: bool = True,
        use_mega_fusion: bool = True,
        fp16_sdpa: bool = True,
        fold_logit_scale: bool = True,
        cache_limit_mb: int = 64,
    ):
        super().__init__()
        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)
        self.model_dir = Path(model_dir)
        self.cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.is_packed = self.cfg.get("packed_format") == "cohere2-fast-v1"
        self.vocab_tier = vocab_tier or self.cfg.get("vocab_tier", "ar_en_full")
        self.use_metal_kernels = use_metal_kernels
        self.use_mega_fusion = use_mega_fusion
        self.fp16_sdpa = fp16_sdpa
        self.fold_logit_scale = fold_logit_scale
        self.logit_scale = float(self.cfg.get("logit_scale", 0.25))
        self.eps = float(self.cfg.get("layer_norm_eps", 1e-5))
        self.sliding_window = int(self.cfg.get("sliding_window", 4096))
        self.sliding_window_pattern = int(self.cfg.get("sliding_window_pattern", 4))
        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.vocab_size = int(self.cfg["vocab_size"])

        qcfg = self.cfg.get("quantization", {"bits": 4, "group_size": 128})
        default_bits = int(qcfg.get("bits", 4))
        default_gs = int(qcfg.get("group_size", 128))

        def _spec(prefix: str) -> tuple[int, int]:
            sub = qcfg.get(prefix)
            if isinstance(sub, dict):
                return int(sub.get("bits", default_bits)), int(sub.get("group_size", default_gs))
            return default_bits, default_gs

        index_path = self.model_dir / "model.safetensors.index.json"
        raw_weights: dict[str, mx.array] = {}
        if index_path.exists():
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
            for sf in sorted(set(idx_data["weight_map"].values())):
                raw_weights.update(mx.load(str(self.model_dir / sf)))
        else:
            raw_weights.update(mx.load(str(self.model_dir / "model.safetensors")))

        # Embeddings (pre-packed active vocab OR runtime slice)
        if self.is_packed and "model.active_embed.weight" in raw_weights:
            self.emb_bits, self.emb_gs = _spec("model.active_embed")
            self.embed_w = raw_weights.pop("model.active_embed.weight")
            self.embed_s = raw_weights.pop("model.active_embed.scales")
            self.embed_b = raw_weights.pop("model.active_embed.biases")
            self.active_ids_np = np.load(self.model_dir / "active_vocab_ids.npy")
            self.active_ids_mx = mx.array(self.active_ids_np, dtype=mx.int32)
            inv = np.full(self.vocab_size, -1, dtype=np.int32)
            inv[self.active_ids_np] = np.arange(len(self.active_ids_np), dtype=np.int32)
            self.inv_map_np = inv
            self.inv_map_mx = mx.array(inv, dtype=mx.int32)
            self.active_vocab_size = len(self.active_ids_np)

            # Lazy-load CPU rare-token fallback only if an out-of-active input token is ever seen!
            self._cpu_fallback_path = self.model_dir / "inactive_embed_cpu.npz"
            self._cpu_fallback_loaded = False
            self.inactive_inv_np = None
            self._cpu_inact_w = None
            self._cpu_inact_s = None
            self._cpu_inact_b = None
        else:
            self.emb_bits, self.emb_gs = _spec("model.embed_tokens")
            full_w = raw_weights.pop("model.embed_tokens.weight")
            full_s = raw_weights.pop("model.embed_tokens.scales")
            full_b = raw_weights.pop("model.embed_tokens.biases")
            active_ids_np = build_active_vocab_ids(self.model_dir / "tokenizer.json", self.vocab_tier)
            self._cpu_fallback_path = None
            if active_ids_np is not None:
                self.active_ids_np = active_ids_np
                self.active_ids_mx = mx.array(active_ids_np, dtype=mx.int32)
                inv = np.full(self.vocab_size, -1, dtype=np.int32)
                inv[active_ids_np] = np.arange(len(active_ids_np), dtype=np.int32)
                self.inv_map_np = inv
                self.inv_map_mx = mx.array(inv, dtype=mx.int32)
                self.embed_w = full_w[self.active_ids_mx]
                self.embed_s = full_s[self.active_ids_mx]
                self.embed_b = full_b[self.active_ids_mx]
                mx.eval(self.embed_w, self.embed_s, self.embed_b)

                inact_ids = np.nonzero(inv < 0)[0].astype(np.int32)
                inact_inv = np.full(self.vocab_size, -1, dtype=np.int32)
                inact_inv[inact_ids] = np.arange(len(inact_ids), dtype=np.int32)
                self.inactive_inv_np = inact_inv
                inact_mx = mx.array(inact_ids, dtype=mx.int32)
                self._cpu_inact_w = np.array(full_w[inact_mx])
                self._cpu_inact_s = np.array(full_s[inact_mx])
                self._cpu_inact_b = np.array(full_b[inact_mx])
                self._cpu_fallback_loaded = True
                del full_w, full_s, full_b, inact_mx
                mx.clear_cache()
                self.active_vocab_size = len(active_ids_np)
            else:
                self.active_ids_np = None
                self.active_ids_mx = None
                self.inv_map_np = None
                self.inv_map_mx = None
                self.embed_w, self.embed_s, self.embed_b = full_w, full_s, full_b
                self.active_vocab_size = self.vocab_size
                self._cpu_fallback_loaded = True

        # Final LayerNorm
        if self.is_packed and "model.final_ln_folded" in raw_weights:
            self.final_ln_weight = raw_weights.pop("model.final_ln_folded").astype(mx.float16)
            self.fold_logit_scale = True
        else:
            fln = raw_weights.pop("model.norm.weight").astype(mx.float16)
            if self.fold_logit_scale:
                fln = (fln.astype(mx.float32) * self.logit_scale).astype(mx.float16)
            mx.eval(fln)
            self.final_ln_weight = fln

        # Layers
        self.layers: list[FastCohere2Layer] = []
        for i in range(self.num_layers):
            prefix = f"model.layers.{i}."
            lw = {k[len(prefix) :]: raw_weights.pop(k) for k in list(raw_weights.keys()) if k.startswith(prefix)}
            qspecs = {
                sub: _spec(f"model.layers.{i}.{sub}")
                for sub in (
                    "qkv_gate_up_proj",
                    "o_down_proj",
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                )
            }
            self.layers.append(
                FastCohere2Layer(
                    i,
                    self.cfg,
                    lw,
                    qspecs,
                    use_metal_kernels=use_metal_kernels,
                    use_mega_fusion=use_mega_fusion,
                    fp16_sdpa=fp16_sdpa,
                )
            )
            del lw
        gc.collect()
        mx.clear_cache()

    def _ensure_cpu_fallback(self) -> None:
        if self._cpu_fallback_loaded:
            return
        if self._cpu_fallback_path and self._cpu_fallback_path.exists():
            npz = np.load(self._cpu_fallback_path)
            inact_ids = npz["inactive_ids"]
            inact_inv = np.full(self.vocab_size, -1, dtype=np.int32)
            inact_inv[inact_ids] = np.arange(len(inact_ids), dtype=np.int32)
            self.inactive_inv_np = inact_inv
            self._cpu_inact_w = npz["w"]
            self._cpu_inact_s = npz["s"]
            self._cpu_inact_b = npz["b"]
        self._cpu_fallback_loaded = True

    def embed_input(self, token_ids: mx.array) -> mx.array:
        if self.active_ids_mx is None:
            return mx.dequantize(
                self.embed_w[token_ids],
                self.embed_s[token_ids],
                self.embed_b[token_ids],
                group_size=self.emb_gs,
                bits=self.emb_bits,
            ).astype(mx.float16)

        mapped = self.inv_map_mx[token_ids]
        if token_ids.shape[-1] == 1:
            return mx.dequantize(
                self.embed_w[mapped],
                self.embed_s[mapped],
                self.embed_b[mapped],
                group_size=self.emb_gs,
                bits=self.emb_bits,
            ).astype(mx.float16)

        mapped_np = np.array(mapped)
        if np.all(mapped_np >= 0):
            return mx.dequantize(
                self.embed_w[mapped],
                self.embed_s[mapped],
                self.embed_b[mapped],
                group_size=self.emb_gs,
                bits=self.emb_bits,
            ).astype(mx.float16)

        self._ensure_cpu_fallback()
        safe_mapped = mx.maximum(mapped, 0)
        out = mx.dequantize(
            self.embed_w[safe_mapped],
            self.embed_s[safe_mapped],
            self.embed_b[safe_mapped],
            group_size=self.emb_gs,
            bits=self.emb_bits,
        ).astype(mx.float16)
        toks_np = np.array(token_ids)
        out_np = np.array(out)
        for coord in np.argwhere(mapped_np < 0):
            full_id = int(toks_np[tuple(coord)])
            in_idx = int(self.inactive_inv_np[full_id])
            row_f16 = mx.dequantize(
                mx.array(self._cpu_inact_w[in_idx : in_idx + 1]),
                mx.array(self._cpu_inact_s[in_idx : in_idx + 1]),
                mx.array(self._cpu_inact_b[in_idx : in_idx + 1]),
                group_size=self.emb_gs,
                bits=self.emb_bits,
            ).astype(mx.float16)
            out_np[tuple(coord)] = np.array(row_f16)[0]
        return mx.array(out_np, dtype=mx.float16)

    def make_cache(self, kv_bits: int | None = None, kv_group_size: int = 64) -> list[Any]:
        caches = []
        for i in range(self.num_layers):
            is_global = (i + 1) % self.sliding_window_pattern == 0
            if kv_bits is not None:
                caches.append(QuantizedKVCache(group_size=kv_group_size, bits=kv_bits))
            elif is_global:
                caches.append(KVCache())
            else:
                caches.append(RotatingKVCache(max_size=self.sliding_window, keep=0))
        return caches

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None, last_only: bool = False) -> mx.array:
        x = self.embed_input(inputs)
        _, L, _ = x.shape
        if cache is None:
            cache = [None] * self.num_layers

        if L == 1:
            full_mask = swa_mask = None
        else:
            full_mask = "causal"
            cur_off = cache[0].offset if cache[0] is not None else 0
            if L + cur_off <= self.sliding_window:
                swa_mask = "causal"
            else:
                from mlx_lm.models.base import create_attention_mask
                swa_mask = create_attention_mask(x, cache[0], window_size=self.sliding_window)

        if self.use_metal_kernels:
            h = fast_layernorm(x, self.layers[0].ln_weight)
            for i, layer in enumerate(self.layers):
                is_global = (i + 1) % self.sliding_window_pattern == 0
                delta = layer.forward_normed(h, full_mask if is_global else swa_mask, cache[i])
                if i + 1 < self.num_layers:
                    x, h = fast_add_layernorm(x, delta, self.layers[i + 1].ln_weight)
                else:
                    if last_only and L > 1:
                        _, h = fast_add_layernorm(x[:, -1:, :], delta[:, -1:, :], self.final_ln_weight)
                    else:
                        _, h = fast_add_layernorm(x, delta, self.final_ln_weight)
        else:
            for i, (layer, c) in enumerate(zip(self.layers, cache)):
                is_global = (i + 1) % self.sliding_window_pattern == 0
                h = mx.fast.layer_norm(x, layer.ln_weight, None, self.eps)
                x = x + layer.forward_normed(h, full_mask if is_global else swa_mask, c)
            if last_only and L > 1:
                x = x[:, -1:, :]
            h = mx.fast.layer_norm(x, self.final_ln_weight, None, self.eps)

        logits = mx.quantized_matmul(
            h, self.embed_w, self.embed_s, self.embed_b, transpose=True, group_size=self.emb_gs, bits=self.emb_bits
        )
        if not self.fold_logit_scale:
            logits = logits * self.logit_scale
        return logits

    def map_active_to_full(self, active_tok_id: int) -> int:
        return active_tok_id if self.active_ids_np is None else int(self.active_ids_np[active_tok_id])


def clone_cache(cache: list[Any]) -> list[Any]:
    cloned = []
    for c in cache:
        nc = copy.copy(c)
        if hasattr(c, "keys") and c.keys is not None:
            if isinstance(c.keys, tuple):
                nc.keys = tuple(mx.array(t) for t in c.keys)
                nc.values = tuple(mx.array(t) for t in c.values)
            else:
                nc.keys = mx.array(c.keys)
                nc.values = mx.array(c.values)
        cloned.append(nc)
    return cloned


def format_cohere_chat(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    role_map = {
        "system": "<|SYSTEM_TOKEN|>",
        "user": "<|USER_TOKEN|>",
        "assistant": "<|CHATBOT_TOKEN|>",
    }
    for m in messages:
        role = role_map.get(m.get("role", "user"), "<|USER_TOKEN|>")
        parts.append(f"<|START_OF_TURN_TOKEN|>{role}{m.get('content', '')}<|END_OF_TURN_TOKEN|>")
    parts.append("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>")
    return "".join(parts)


class CommandR7BEngine:
    """High-level inference engine with prefix KV cache and lazy idle-unload (<1 MB idle GPU RAM)."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        vocab_tier: str | None = None,
        idle_unload_s: float = 180.0,
        kv_bits: int | None = None,
        use_prefix_cache: bool = True,
    ):
        self.model_dir = Path(model_dir)
        self.vocab_tier = vocab_tier
        self.idle_unload_s = idle_unload_s
        self.kv_bits = kv_bits
        self.use_prefix_cache = use_prefix_cache

        self._lock = threading.Lock()
        self._model: FastCohere2Model | None = None
        self._tok: Any = None
        self._eos_ids: set[int] = {255001, 255000}
        self._end_action_id: int = 255024
        self._prefix_key: str | None = None
        self._prefix_cache: tuple[list[int], list[Any]] | None = None
        self._last_used = 0.0
        self._load_s = 0.0
        self.prefill_step_size: int = 512

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> float:
        with self._lock:
            return self._ensure_loaded_locked()

    def _ensure_loaded_locked(self) -> float:
        if self._model is not None:
            self._last_used = time.monotonic()
            return 0.0
        t0 = time.perf_counter()
        self._tok = AutoTokenizer.from_pretrained(str(self.model_dir))
        self._model = FastCohere2Model(self.model_dir, vocab_tier=self.vocab_tier)
        self._eos_ids = {int(self._tok.eos_token_id), 255001, 255000}
        end_act = self._tok.convert_tokens_to_ids("<|END_ACTION|>")
        self._end_action_id = int(end_act) if isinstance(end_act, int) and end_act >= 0 else 255024
        self._load_s = round(time.perf_counter() - t0, 3)
        self._last_used = time.monotonic()
        return self._load_s

    def unload(self) -> bool:
        with self._lock:
            if self._model is None:
                return False
            self._prefix_cache = None
            self._prefix_key = None
            self._model = None
            self._tok = None
            gc.collect()
            mx.clear_cache()
            return True

    def maybe_idle_unload(self) -> bool:
        if self.idle_unload_s <= 0 or self._model is None:
            return False
        if (time.monotonic() - self._last_used) >= self.idle_unload_s:
            return self.unload()
        return False

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._model is not None,
            "model_dir": str(self.model_dir),
            "active_vocab_size": self._model.active_vocab_size if self._model else None,
            "last_load_s": self._load_s,
            "idle_unload_s": self.idle_unload_s,
            "active_gpu_mb": round(mx.get_active_memory() / (1024 * 1024), 1),
            "peak_gpu_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
        }

    def _prefill_chunks_locked(self, token_ids: list[int], cache: list[Any], *, need_logits: bool) -> mx.array | None:
        assert self._model is not None
        step = max(64, int(self.prefill_step_size))
        logits = None
        n = len(token_ids)
        for off in range(0, n, step):
            chunk = token_ids[off : off + step]
            is_last = (off + step) >= n
            out = self._model(mx.array([chunk], dtype=mx.int32), cache=cache, last_only=True)
            if is_last and need_logits:
                logits = out[:, -1, :]
            else:
                for c in cache:
                    if hasattr(c, "keys") and c.keys is not None:
                        mx.eval(c.keys, c.values)
                del out
                mx.clear_cache()
        return logits

    def _get_prefix_cache_locked(self, prefix_text: str) -> tuple[list[int], list[Any]] | None:
        if not self.use_prefix_cache or not prefix_text:
            return None
        if self._prefix_key == prefix_text and self._prefix_cache is not None:
            return self._prefix_cache
        # Release previous prefix cache before allocating a new one (8 GB RAM safety)
        self._prefix_cache = None
        self._prefix_key = None
        mx.clear_cache()
        pfx_ids = self._tok.encode(prefix_text)
        pfx_kv = self._model.make_cache(kv_bits=self.kv_bits)
        self._prefill_chunks_locked(pfx_ids, pfx_kv, need_logits=False)
        for c in pfx_kv:
            if hasattr(c, "keys") and c.keys is not None:
                mx.eval(c.keys, c.values)
        mx.clear_cache()
        self._prefix_key = prefix_text
        self._prefix_cache = (pfx_ids, pfx_kv)
        return self._prefix_cache

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
    ) -> GenerationResult:
        with self._lock:
            self._ensure_loaded_locked()
            assert self._model is not None and self._tok is not None
            mx.reset_peak_memory()

            has_tools = bool(tools)
            prefix_text, full_prompt = format_cohere2_messages(messages, tools=tools)
            pfx_cache = self._get_prefix_cache_locked(prefix_text)
            prompt_ids = self._tok.encode(full_prompt)

            t0 = time.perf_counter()
            if pfx_cache is not None and len(prompt_ids) > len(pfx_cache[0]) and prompt_ids[: len(pfx_cache[0])] == pfx_cache[0]:
                cache = clone_cache(pfx_cache[1])
                rem_ids = prompt_ids[len(pfx_cache[0]) :]
                cached_n = len(pfx_cache[0])
            else:
                cache = self._model.make_cache(kv_bits=self.kv_bits)
                rem_ids = prompt_ids
                cached_n = 0

            def _sample(logits_1d: mx.array) -> mx.array:
                if temperature <= 0.0:
                    return mx.argmax(logits_1d, axis=-1)
                scaled = logits_1d / temperature
                if 0.0 < top_p < 1.0:
                    probs = mx.softmax(scaled, axis=-1)
                    sorted_idx = mx.argsort(probs, axis=-1)[..., ::-1]
                    sorted_probs = mx.take_along_axis(probs, sorted_idx, axis=-1)
                    cum_probs = mx.cumsum(sorted_probs, axis=-1)
                    keep = (cum_probs - sorted_probs) <= top_p
                    filtered = mx.where(keep, sorted_probs, 0.0)
                    filtered = filtered / mx.sum(filtered, axis=-1, keepdims=True)
                    pick = mx.random.categorical(mx.log(filtered + 1e-10))
                    return mx.take_along_axis(sorted_idx, pick[..., None], axis=-1)[..., 0]
                return mx.random.categorical(scaled)

            # Chunked prefill (512-token chunks keep peak GPU RAM flat on 8 GB M1)
            logits = self._prefill_chunks_locked(rem_ids, cache, need_logits=True)
            assert logits is not None
            cur_act = _sample(logits)
            mx.eval(cur_act)
            ttft_s = time.perf_counter() - t0

            # Async pipelined decode
            t_g = time.perf_counter()
            out_ids: list[int] = []
            for step in range(max_tokens):
                full_id = self._model.map_active_to_full(int(cur_act.item()))
                if full_id in self._eos_ids:
                    break
                out_ids.append(full_id)
                if has_tools and full_id == self._end_action_id:
                    break
                if step + 1 >= max_tokens:
                    break
                nxt_logits = self._model(mx.array([[full_id]], dtype=mx.int32), cache=cache, last_only=True)[:, -1, :]
                cur_act = _sample(nxt_logits)
                mx.async_eval(cur_act)
            gen_s = time.perf_counter() - t_g

            self._last_used = time.monotonic()
            raw_text = self._tok.decode(out_ids, skip_special_tokens=False)
            if has_tools:
                parsed = parse_cohere2_output(raw_text)
                text = parsed.content
                thinking = parsed.thinking
                tool_calls = parsed.tool_calls
            else:
                text = self._tok.decode(out_ids, skip_special_tokens=True).strip()
                thinking = None
                tool_calls = []
            active_mb = round(mx.get_active_memory() / (1024 * 1024), 1)
            peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
            del cache
            mx.clear_cache()

            n_gen = len(out_ids)
            dec_toks = max(1, n_gen - 1) if n_gen > 1 else n_gen
            tok_per_s = round(dec_toks / gen_s, 2) if gen_s > 0 and n_gen > 1 else 0.0
            return GenerationResult(
                text=text,
                token_ids=out_ids,
                prompt_tokens=len(rem_ids),
                cached_tokens=cached_n,
                generated_tokens=n_gen,
                ttft_ms=round(ttft_s * 1000.0, 1),
                gen_ms=round(gen_s * 1000.0, 1),
                wall_s=round(ttft_s + gen_s, 3),
                tok_per_s=tok_per_s,
                active_gpu_mb=active_mb,
                peak_gpu_mb=peak_mb,
                raw_text=raw_text,
                thinking=thinking,
                tool_calls=tool_calls,
            )
