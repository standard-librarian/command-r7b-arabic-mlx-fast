"""Unit & numerical-equivalence tests for custom Metal kernels and 2-matmul parallel-block fusions."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from command_r7b_fast.kernels import fast_add_layernorm, fast_layernorm, fast_swiglu_cat, fast_swiglu_only


def test_layernorm_kernel_parity() -> None:
    mx.random.seed(42)
    for seq_len in (1, 17, 64):
        x = mx.random.normal((1, seq_len, 4096)).astype(mx.float16)
        w = (mx.random.normal((4096,)) * 0.1 + 1.0).astype(mx.float16)
        ref = mx.fast.layer_norm(x, w, None, 1e-5)
        got = fast_layernorm(x, w)
        mx.eval(ref, got)
        err = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        assert err < 1e-2, f"L={seq_len}: max err {err}"


def test_add_layernorm_kernel_parity() -> None:
    mx.random.seed(7)
    for seq_len in (1, 13):
        x = mx.random.normal((1, seq_len, 4096)).astype(mx.float16)
        delta = mx.random.normal((1, seq_len, 4096)).astype(mx.float16) * 0.25
        w = (mx.random.normal((4096,)) * 0.1 + 1.0).astype(mx.float16)
        ref_x = x + delta
        ref_h = mx.fast.layer_norm(ref_x, w, None, 1e-5)
        got_x, got_h = fast_add_layernorm(x, delta, w)
        mx.eval(ref_x, ref_h, got_x, got_h)
        assert float(mx.max(mx.abs(ref_x.astype(mx.float32) - got_x.astype(mx.float32))).item()) < 1e-3
        assert float(mx.max(mx.abs(ref_h.astype(mx.float32) - got_h.astype(mx.float32))).item()) < 1e-2


def test_swiglu_cat_and_only_kernels() -> None:
    mx.random.seed(99)
    attn_out = mx.random.normal((1, 5, 4096)).astype(mx.float16)
    qkv_gu = mx.random.normal((1, 5, 34816)).astype(mx.float16) * 0.5
    gate = qkv_gu[..., 6144 : 6144 + 14336]
    up = qkv_gu[..., 6144 + 14336 :]

    ref_sw = (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(mx.float16)
    ref_cat = mx.concatenate([attn_out, ref_sw], axis=-1)

    got_cat = fast_swiglu_cat(attn_out, qkv_gu)
    got_sw = fast_swiglu_only(qkv_gu[..., 6144:])
    mx.eval(ref_cat, got_cat, ref_sw, got_sw)

    assert float(mx.max(mx.abs(ref_cat.astype(mx.float32) - got_cat.astype(mx.float32))).item()) < 5e-3
    assert float(mx.max(mx.abs(ref_sw.astype(mx.float32) - got_sw.astype(mx.float32))).item()) < 5e-3


def test_parallel_block_o_down_fusion_exact() -> None:
    """Verify [W_o | W_down] @ [attn_out; mlp_act] == W_o @ attn_out + W_down @ mlp_act under MLX quantization."""
    mx.random.seed(123)
    attn_out = mx.random.normal((1, 3, 256)).astype(mx.float16)
    mlp_act = mx.random.normal((1, 3, 512)).astype(mx.float16)

    wo = mx.random.normal((256, 256)).astype(mx.float16) * 0.05
    wd = mx.random.normal((256, 512)).astype(mx.float16) * 0.05

    qo_w, qo_s, qo_b = mx.quantize(wo, group_size=128, bits=4)
    qd_w, qd_s, qd_b = mx.quantize(wd, group_size=128, bits=4)

    ref = mx.quantized_matmul(attn_out, qo_w, qo_s, qo_b, transpose=True, group_size=128, bits=4) + mx.quantized_matmul(
        mlp_act, qd_w, qd_s, qd_b, transpose=True, group_size=128, bits=4
    )

    fused_w = mx.concatenate([qo_w, qd_w], axis=1)
    fused_s = mx.concatenate([qo_s, qd_s], axis=1)
    fused_b = mx.concatenate([qo_b, qd_b], axis=1)
    cat_x = mx.concatenate([attn_out, mlp_act], axis=-1)
    got = mx.quantized_matmul(cat_x, fused_w, fused_s, fused_b, transpose=True, group_size=128, bits=4)
    mx.eval(ref, got)

    err = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
    assert err < 2e-2, f"o_down fusion max err {err}"
