# command-r7b-arabic-mlx-fast

**Extreme Apple Silicon MLX & Metal inference engine for Cohere [`c4ai-command-r7b-arabic-02-2025`](https://huggingface.co/CohereForAI/c4ai-command-r7b-arabic-02-2025) (8.03B parameters) — engineered to fly on a base 8 GB M1 Mac.**

Sibling project to [`cohere-transcribe-mlx-fast`](https://github.com/standard-librarian/cohere-transcribe-mlx-fast).

Out of the box on a base **Apple M1 (8 GB unified RAM, 5.33 GB Metal working-set limit)**, `C4AI-Command-R7B-Arabic-02-2025-q4_k_s.gguf` (4.83 GB) either **crashes with `kIOGPUCommandBufferCallbackErrorOutOfMemory`** (`-ngl 99`), crawls at **3.03 tok/s** (`-fit on`), or hits a **9-million-swapout thrashing spiral** under stock `mlx-lm`.

`command-r7b-arabic-mlx-fast` fixes all three from first principles — pushing **Command R7B Arabic (8B)** on the exact same 8 GB M1 Mac to:
- **15.13–15.54 tok/s** decode (**5.0x–5.13x faster** than stock `llama-completion -fit on`, **1.9x faster** than tuned `llama-server -ngl 32`)
- **87.2–90.4 tok/s** prefill & **~715 ms** average TTFT (**2.3x faster** than `llama-server`)
- **0.44 s** cold load time (**25.6x faster** than stock `llama-completion`, **17.4x faster** than `llama-server`)
- **3.04 GiB** weights / **3.46 GiB** peak Metal GPU RAM (**<1 MB idle** with lazy unload — **zero swap** even with desktop apps running!)
- **7/8 (87.5%)** on our bilingual Arabic/Egyptian/English/Math/Code/JSON benchmark suite (beating `llama.cpp Q4_K_S`'s `6/8`)

---

## Highlights & Engineering Techniques

1. **100%-Offline Bit-Exact GGUF -> MLX Streaming Converter (`libggml-base` NEON)**:
   - Stream-dequantizes `Q4_K` / `Q5_K` / `Q6_K` tensors directly from the local GGUF via AppleClang NEON `dequantize_row_q*_K` kernels (`<500 MB` peak conversion RAM).
   - Exports `config.json`, `tokenizer.json`, and `tokenizer_config.json` directly from GGUF metadata with **100.00% exact token-ID parity** against `llama-tokenize` on Arabic, Egyptian dialect, Arabizi, digits, and Python code.

2. **Parallel-Block 2-Matmul Mega-Fusion (224 -> 64 Matmuls)**:
   - Cohere2 computes Attention and MLP **in parallel** over the exact same LayerNorm output (`h = LayerNorm(x); out = x + attn(h) + mlp(h)`).
   - **Input Mega-Fusion**: concatenates `q_proj + k_proj + v_proj + gate_proj + up_proj` along axis 0 into **1 single `QuantizedLinear(4096 -> 34816)`** per layer.
   - **Output Mega-Fusion**: exploits `[W_o | W_down] @ [attn_out; mlp_act] == W_o @ attn_out + W_down @ mlp_act` along axis 1 into **1 single `QuantizedLinear(18432 -> 4096)`** per layer.
   - Cuts **7 matmul kernel launches per layer down to 2** across all 32 layers (**224 -> 64**).

3. **4 Zero-Recompile Custom Metal Kernels (`mx.fast.metal_kernel`)**:
   - `cohere2_add_layernorm_f16`: single-pass register-cached fused `ResidualAdd + Bias-free LayerNorm` (16 floats/thread in registers, SIMD-group reduction, **zero global re-read** of `x + delta`).
   - `cohere2_layernorm_f16`: single-pass register-cached LayerNorm for layer 0.
   - `cohere2_fused_swiglu_cat_f16`: computes `SwiGLU(gate, up)` directly from the tail of `qkv_gate_up` and writes straight into the pre-concatenated `[attn_out | mlp_act]` buffer (eliminating `split`, intermediate 14,336-wide SwiGLU tensor, and `concatenate`).
   - `cohere2_fused_swiglu_f16`: single-pass SwiGLU for split-fused layers.

4. **Active Bilingual Vocabulary `lm_head` Slicing + Zero-GPU-RAM Fallback**:
   - Command R7B's tied `embed_tokens`/`lm_head` has **256,000 tokens (1.05B params = 860 MB in GGUF `Q6_K`!)** covering 23 languages — consuming 18% of the model and causing `-ngl 33` OOM crashes on 8 GB M1.
   - `ar_en_full` (**162,862 tokens**, default `balanced` profile): keeps **100% of ALL Arabic, ALL ASCII/English/Code, ALL special tokens, ALL symbols/emojis, and <=2-byte fragments**, dropping only unused CJK/Cyrillic/Greek/Thai/Latin-Ext (**-36.4% `lm_head` RAM & bandwidth, 100.00% bilingual coverage**).
   - `ar_en_64k` (**65,536 tokens**, `turbo` profile): keeps **100% of ALL Arabic** + top 57.5k highest-frequency English/code tokens (**-74.4% `lm_head` RAM & bandwidth**).
   - **Full 256k input support preserved**: rare non-AR/EN input tokens are lazily looked up from a compact CPU-side NPZ fallback (0 MB GPU RAM until actually hit).

5. **Pre-Fused & Pre-Sliced Packed Checkpoints (`cohere2-fast-v1`) + Exact `logit_scale` Folding**:
   - Folds Cohere2's `logit_scale = 0.25` directly into the final LayerNorm weight (exact fp16 exponent shift — eliminates a 163k-element multiply kernel per token).
   - Writes pre-fused, pre-sliced safetensors to disk (`3.04 GiB` vs `4.49 GiB` GGUF), cutting cold load time from **11.25 s -> 0.44 s (25.6x faster)** with zero startup RAM spike.

6. **8 GB Swap-Shield + Native M1 `float16` Flash SDPA + `mx.async_eval` + Prefix KV Cache + Lazy Idle-Unload**:
   - Caps MLX's Metal allocator cache (`mx.set_cache_limit(64 MB)`) to prevent macOS unified-RAM swap spirals.
   - Uses native M1 `float16` `mx.fast.scaled_dot_product_attention` (`mask="causal"` on prefill, `mask=None` on `L=1` decode).
   - Overlaps GPU step `t+1` with CPU EOS check via `mx.async_eval`, caches the system-prompt KV prefix across turns, and auto-unloads Metal GPU memory to **<1 MB** after idle timeout.

---

## Benchmarks (Apple Silicon M1, 8 GB Unified RAM, macOS 26.1, MLX 0.33.0)

Evaluated on an 8-prompt bilingual suite (Egyptian Arabic Q&A, Arabizi/English KV-cache tech explanation, 2 WhatsApp Front-Desk JSON triage prompts, MSA numeric summary, Python `moving_average` codegen with AST+unit tests, Egyptian step-by-step arithmetic, and EN->Egyptian translation) plus a held-out 498-token bilingual/code perplexity passage.

### Engine & Profile Matrix (Local vs Cloud `Gemini Neon Low`)

| Engine / Profile | Weights / Peak GPU | Cold Load | Avg TTFT | Prefill | Decode | 8-Prompt Wall | Bilingual Grade |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock `local-ai` (`llama-completion -ngl 99`, Q4_K_S) | 4.83 GB / >5.4 GB | **OOM Crash** | — | — | 0.0 tok/s | CRASH | 0/8 |
| Stock `llama-completion -fit on` (`Q4_K_S`) | 4.83 GB / CPU spill | 11.25 s | 1,446 ms | 31.8 tok/s | 3.03 tok/s | ~285 s | — |
| `llama-server` Q4_K_S (`-ngl 28`, KV `q8_0`, warm) | 4.83 GB / 3.79 GB RSS | 6.16 s | 2,342 ms | 27.7 tok/s | 4.80 tok/s | 180.5 s | 6/8 (75.0%) |
| `llama-server` Q4_K_S ceiling (`-ngl 32`, KV `q4_0`, warm) | 4.83 GB / CPU `lm_head` | 7.66 s | 1,628 ms | 39.9 tok/s | 8.14 tok/s | 107.4 s | 6/8 (75.0%) |
| Stock `mlx-lm` (`q4_g64`, 256k vocab) | 4.52 GB / Swap spiral | 3.9 s | — | — | ~0.2 tok/s | >360 s | — |
| Stock `mlx-lm` (`q3_g64`, 256k vocab) | 3.64 GB / 3.92 GB | 2.42 s | 1,507 ms | 83.5 tok/s | 12.96 tok/s | 69.7 s | 6/8 (75.0%) |
| **`quality`** (`q4_g128` + `163k` lossless, low-app RAM) | 4.06 GB / 4.23 GB | 3.21 s | **695 ms** | **90.4 tok/s** | 13.35 tok/s | 55.3 s | 6/8 (75.0%) |
| **`balanced` (Default — 8 GB Mac, pre-packed `q3_g128` + `163k`)** | **3.19 GB / 3.46 GB** | **0.44 s** | **721 ms** | **87.2 tok/s** | **15.13 tok/s** | **55.0 s** | **7/8 (87.5%)** |
| **`turbo`** (Pre-packed `q3_g128` + `64k` AR/EN) | **2.98 GB / 3.26 GB** | **0.48 s** | **717 ms** | **87.7 tok/s** | **15.54 tok/s** | **51.5 s** | **7/8 (87.5%)** |
| *Cloud Reference: `Gemini Neon (Low)`* | *Cloud (0 MB local)* | *—* | *~2.75 s RT* | *—* | *Cloud* | *~22.0 s* | *8/8 (100%)* |

### What We Tested & Rejected (Why Not Default)
- **4-bit `q4_g64` / `q4_g128` as 8 GB default**: works at `13.35 tok/s` when desktop apps are closed, but at `3.87–4.10 GiB` active GPU it sits right on the 8 GB macOS physical RAM edge — opening a browser or IDE pushes it into swap thrashing. Available as `--profile quality` for 16 GB+ Macs.
- **3-bit `group_size=32` (`q3_g32`)**: doubled scale/bias metadata bandwidth and stalled Apple M1 prefill (`87 -> 55 tok/s`) and decode (`15.1 -> 11.7 tok/s`) compared to `g128`/`g64`.
- **32k vocabulary slice (`ar_en_32k`)**: dropped bilingual coverage to `93.96%` and degraded eval grade to `3/8` (missing common English/code tokens). `ar_en_full` (162,862 tokens) keeps **100.00% coverage** of Arabic, English, and code.
- **Intra-layer mixed-bit (4-bit `v_proj` inside 3-bit SWA layers)**: broke 2-matmul `qkv_gate_up_proj` fusion and fell back to 7 matmuls/layer, costing ~1.5 tok/s. Layer-uniform quantization keeps full 2-matmul fusion across all 32 layers.

---

## Installation

Requires macOS on Apple Silicon (M1/M2/M3/M4), Python 3.11+, and `llama.cpp` (`brew install llama.cpp`, for `libggml-base.dylib` during one-time GGUF conversion).

```bash
pip install -e .
```

## Usage

### 1. Convert & Pack from Local GGUF (One-Time, 100% Offline, ~35s)
```bash
# Default 8 GB M1 champion (3.04 GiB, 100% lossless AR+EN+Code vocab, 0.44s load, 15.1 tok/s)
r7b-fast convert \
  --gguf ~/.cache/huggingface/hub/local-gguf/C4AI-Command-R7B-Arabic-02-2025-q4_k_s.gguf \
  --profile balanced \
  --out ~/.cache/huggingface/hub/local-mlx/command-r7b-arabic-fast

# Ultra-compact Turbo profile (2.84 GiB, 15.5 tok/s) or 16 GB+ Quality profile (4-bit g128)
r7b-fast convert --profile turbo --out ~/.cache/huggingface/hub/local-mlx/command-r7b-arabic-turbo
r7b-fast convert --profile quality --out ~/.cache/huggingface/hub/local-mlx/command-r7b-arabic-quality
```

### 2. CLI Chat
```bash
r7b-fast chat "إزاي الـ KV cache بيوفر وقت في الـ LLMs؟ اشرحلي بالمصري في 3 نقط."
```

### 3. OpenAI-Compatible Local HTTP Daemon (with Lazy Idle-Unload to <1 MB GPU RAM)
```bash
r7b-fast serve --port 18795 --idle-unload 180
```

```bash
curl http://127.0.0.1:18795/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "أنت مساعد شخصي مصري ذكي ومختصر."},
      {"role": "user", "content": "قولي في جملتين إيه الفرق بين الرام والهارد ديسك."}
    ],
    "max_tokens": 128,
    "temperature": 0.0
  }'
```

### 4. Tests & Benchmarks
```bash
pytest tests/test_kernels_and_fusions.py
python benchmarks/benchmark.py --model-dir ~/.cache/huggingface/hub/local-mlx/command-r7b-arabic-fast
```
