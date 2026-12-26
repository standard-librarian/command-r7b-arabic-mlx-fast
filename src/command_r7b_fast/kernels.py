"""Zero-recompile custom Apple Silicon Metal kernels for Cohere2 (fp16, register-cached)."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

_KERNEL_CACHE: dict[str, Any] = {}


def _get_add_layernorm_kernel():
    """Fused (x_out = x + delta, h_out = LayerNorm_no_bias(x_out, weight)) for D=4096."""
    if "add_ln" not in _KERNEL_CACHE:
        source = """
            constexpr int D = 4096;
            constexpr int TG = 256;
            constexpr int EPT = 16;

            uint row = threadgroup_position_in_grid.y;
            uint tid = thread_position_in_threadgroup.x;
            uint simd_lane = thread_index_in_simdgroup;
            uint simd_id = simdgroup_index_in_threadgroup;

            uint base = row * D;
            float reg[EPT];
            float local_sum = 0.0f;

            #pragma unroll
            for (int k = 0; k < EPT; ++k) {
                uint col = tid + k * TG;
                float v = float(x[base + col]) + float(delta[base + col]);
                x_out[base + col] = half(v);
                reg[k] = v;
                local_sum += v;
            }

            threadgroup float sg_buf[8];
            float sg_sum = simd_sum(local_sum);
            if (simd_lane == 0) sg_buf[simd_id] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0) {
                float v = (simd_lane < 8) ? sg_buf[simd_lane] : 0.0f;
                float total = simd_sum(v);
                if (simd_lane == 0) sg_buf[0] = total / float(D);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mean = sg_buf[0];

            float local_var = 0.0f;
            #pragma unroll
            for (int k = 0; k < EPT; ++k) {
                float diff = reg[k] - mean;
                reg[k] = diff;
                local_var += diff * diff;
            }

            float sg_var = simd_sum(local_var);
            if (simd_lane == 0) sg_buf[simd_id] = sg_var;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0) {
                float v = (simd_lane < 8) ? sg_buf[simd_lane] : 0.0f;
                float total_var = simd_sum(v);
                if (simd_lane == 0) sg_buf[0] = rsqrt(total_var / float(D) + 1e-5f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_std = sg_buf[0];

            #pragma unroll
            for (int k = 0; k < EPT; ++k) {
                uint col = tid + k * TG;
                h_out[base + col] = half(reg[k] * inv_std * float(weight[col]));
            }
        """
        _KERNEL_CACHE["add_ln"] = mx.fast.metal_kernel(
            name="cohere2_add_layernorm_f16",
            input_names=["x", "delta", "weight"],
            output_names=["x_out", "h_out"],
            source=source,
        )
    return _KERNEL_CACHE["add_ln"]


def _get_layernorm_kernel():
    """Single-pass register-cached bias-free LayerNorm for D=4096."""
    if "ln" not in _KERNEL_CACHE:
        source = """
            constexpr int D = 4096;
            constexpr int TG = 256;
            constexpr int EPT = 16;

            uint row = threadgroup_position_in_grid.y;
            uint tid = thread_position_in_threadgroup.x;
            uint simd_lane = thread_index_in_simdgroup;
            uint simd_id = simdgroup_index_in_threadgroup;

            uint base = row * D;
            float reg[EPT];
            float local_sum = 0.0f;

            #pragma unroll
            for (int k = 0; k < EPT; ++k) {
                uint col = tid + k * TG;
                float v = float(x[base + col]);
                reg[k] = v;
                local_sum += v;
            }

            threadgroup float sg_buf[8];
            float sg_sum = simd_sum(local_sum);
            if (simd_lane == 0) sg_buf[simd_id] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0) {
                float v = (simd_lane < 8) ? sg_buf[simd_lane] : 0.0f;
                float total = simd_sum(v);
                if (simd_lane == 0) sg_buf[0] = total / float(D);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mean = sg_buf[0];

            float local_var = 0.0f;
            #pragma unroll
            for (int k = 0; k < EPT; ++k) {
                float diff = reg[k] - mean;
                reg[k] = diff;
                local_var += diff * diff;
            }

            float sg_var = simd_sum(local_var);
            if (simd_lane == 0) sg_buf[simd_id] = sg_var;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0) {
                float v = (simd_lane < 8) ? sg_buf[simd_lane] : 0.0f;
                float total_var = simd_sum(v);
                if (simd_lane == 0) sg_buf[0] = rsqrt(total_var / float(D) + 1e-5f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_std = sg_buf[0];

            #pragma unroll
            for (int k = 0; k < EPT; ++k) {
                uint col = tid + k * TG;
                h_out[base + col] = half(reg[k] * inv_std * float(weight[col]));
            }
        """
        _KERNEL_CACHE["ln"] = mx.fast.metal_kernel(
            name="cohere2_layernorm_f16",
            input_names=["x", "weight"],
            output_names=["h_out"],
            source=source,
        )
    return _KERNEL_CACHE["ln"]


def _get_swiglu_cat_kernel():
    """Fused SwiGLU(gate, up) + concat([attn_out, mlp_act]) directly from qkv_gate_up tail."""
    if "swiglu_cat" not in _KERNEL_CACHE:
        source = """
            constexpr int D_ATTN = 4096;
            constexpr int D_MLP = 14336;
            constexpr int D_OUT = 18432;
            constexpr int QKV_OFF = 6144;
            constexpr int QKV_GU_STRIDE = 34816;

            uint col = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            if (col >= D_OUT) return;

            uint out_idx = row * D_OUT + col;
            if (col < D_ATTN) {
                out[out_idx] = attn_out[row * D_ATTN + col];
            } else {
                uint j = col - D_ATTN;
                uint gu_base = row * QKV_GU_STRIDE + QKV_OFF;
                float g = float(qkv_gu[gu_base + j]);
                float u = float(qkv_gu[gu_base + D_MLP + j]);
                out[out_idx] = half((g / (1.0f + exp(-g))) * u);
            }
        """
        _KERNEL_CACHE["swiglu_cat"] = mx.fast.metal_kernel(
            name="cohere2_fused_swiglu_cat_f16",
            input_names=["attn_out", "qkv_gu"],
            output_names=["out"],
            source=source,
        )
    return _KERNEL_CACHE["swiglu_cat"]


def _get_swiglu_only_kernel():
    """Single-pass SwiGLU directly from fused [gate, up] buffer (N, 28672) -> (N, 14336)."""
    if "swiglu_only" not in _KERNEL_CACHE:
        source = """
            constexpr int D_MLP = 14336;
            uint col = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            if (col >= D_MLP) return;
            uint base = row * (2 * D_MLP);
            float g = float(gate_up[base + col]);
            float u = float(gate_up[base + D_MLP + col]);
            out[row * D_MLP + col] = half((g / (1.0f + exp(-g))) * u);
        """
        _KERNEL_CACHE["swiglu_only"] = mx.fast.metal_kernel(
            name="cohere2_fused_swiglu_f16",
            input_names=["gate_up"],
            output_names=["out"],
            source=source,
        )
    return _KERNEL_CACHE["swiglu_only"]


def fast_layernorm(x: mx.array, weight: mx.array) -> mx.array:
    orig_shape = x.shape
    nrows = int(x.size // orig_shape[-1])
    (h_out,) = _get_layernorm_kernel()(
        inputs=[x, weight],
        grid=(256, nrows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[mx.float16],
    )
    return h_out


def fast_add_layernorm(x: mx.array, delta: mx.array, weight: mx.array) -> tuple[mx.array, mx.array]:
    orig_shape = x.shape
    nrows = int(x.size // orig_shape[-1])
    x_out, h_out = _get_add_layernorm_kernel()(
        inputs=[x, delta, weight],
        grid=(256, nrows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[orig_shape, orig_shape],
        output_dtypes=[mx.float16, mx.float16],
    )
    return x_out, h_out


def fast_swiglu_cat(attn_out: mx.array, qkv_gu: mx.array) -> mx.array:
    B, L, _ = attn_out.shape
    (out,) = _get_swiglu_cat_kernel()(
        inputs=[attn_out, qkv_gu],
        grid=(18432, B * L, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, 18432)],
        output_dtypes=[mx.float16],
    )
    return out


def fast_swiglu_only(gate_up: mx.array) -> mx.array:
    B, L, _ = gate_up.shape
    (out,) = _get_swiglu_only_kernel()(
        inputs=[gate_up],
        grid=(14336, B * L, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, 14336)],
        output_dtypes=[mx.float16],
    )
    return out
