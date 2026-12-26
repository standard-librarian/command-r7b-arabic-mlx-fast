#!/usr/bin/env python3
"""Reproducible bilingual benchmark & PPL quality-gate harness for command-r7b-arabic-mlx-fast."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from command_r7b_fast.engine import CommandR7BEngine, DEFAULT_SYSTEM_PROMPT, FastCohere2Model

CORPUS: list[dict[str, Any]] = [
    {"id": "eg_short_qa", "max_tokens": 96, "prompt": "إزيك؟ قولي في جملتين إيه الفرق بين الرام والهارد ديسك."},
    {"id": "eg_arabizi_tech", "max_tokens": 180, "prompt": "إزاي الـ KV cache في الـ LLMs بيوفر وقت في الـ decoding؟ اشرحها ببساطة بالمصري في 4 نقط."},
    {
        "id": "wa_triage_simple",
        "max_tokens": 110,
        "prompt": "Return ONLY a compact JSON object with keys route ('local' or 'cloud'), intent (short string), and reply_ar (short Egyptian Arabic answer if local, else empty string). User WhatsApp message: 'صباح الخير، السعرات في 2 بيضة مسلوقة وشريحة توست أسمر كام تقريباً؟'",
        "expected_route": "local",
    },
    {
        "id": "wa_triage_heavy",
        "max_tokens": 96,
        "prompt": "Return ONLY a compact JSON object with keys route ('local' or 'cloud'), intent (short string), and reply_ar (short Egyptian Arabic answer if local, else empty string). User WhatsApp message: 'ابنيلي microservice بـ Rust للـ webhook queue واعملها Docker + unit tests وارفعها على GitHub'",
        "expected_route": "cloud",
    },
    {
        "id": "ar_msa_summary",
        "max_tokens": 110,
        "prompt": "لخّص النص التالي في سطرين فقط بالعربية الفصحى مع الحفاظ على الأرقام الدقيقة: أظهرت اختبارات الأداء على معالج Apple M1 بذاكرة موحدة 8 جيجابايت أن تقليص حجم الرأس اللغوي من 256 ألف رمز إلى 48 ألف رمز خفّض استهلاك الذاكرة الرسومية بمقدار 690 ميجابايت وزاد سرعة التوليد بنسبة 24% دون أي انخفاض في دقة العربية أو الإنجليزية.",
        "must_contain_numbers": ["8", "256", "48", "690", "24"],
    },
    {
        "id": "en_code_python",
        "max_tokens": 160,
        "prompt": "Write a clean Python function `moving_average(values: list[float], window: int) -> list[float]` handling edge cases, with a 1-line docstring. Output code only.",
    },
    {
        "id": "eg_diet_math",
        "max_tokens": 160,
        "prompt": "وزني الأسبوع اللي فات كان 135.9 كيلو والنهاردة 134.7 كيلو. لو فضلت ماشي بنفس المعدل ده، هخس كام كيلو في 8 أسابيع وهيبقى وزني كام؟ احسبها خطوة خطوة بالمصري.",
        "expected_numbers": ["1.2", "9.6", "125.1"],
    },
    {
        "id": "en_ar_translate",
        "max_tokens": 96,
        "prompt": "ترجم الجملة دي لمصري طبيعي مش حرفي: 'The deployment pipeline stalled because the memory working set exceeded the 5.3 GB Metal GPU budget.'",
    },
]

PPL_PASSAGE = (
    "أهلاً يا مدحت! خلّصنا النهاردة المرحلة الأولى من تحسين موديل Command R7B Arabic على جهاز Apple M1 بذاكرة موحدة 8 جيجابايت. "
    "المشكلة الأساسية اللي واجهتنا في النسخة الأصلية Q4_K_S إن جدول الـ embeddings وحده حجمه 860 ميجابايت عشان فيه 256 ألف توكن لـ 23 لغة مختلفة، "
    "وده خلى حجم الموديل الكلي مع الـ KV cache يعدي حد الـ Metal working set اللي هو 5.33 جيجابايت، فكان بيحصل OOM crash أو بيضطر ينزل طبقات على الـ CPU والسرعة بتقع لـ 3 توكن في الثانية.\n\n"
    "To solve this cleanly on 8 GB Apple Silicon, we exploit two architectural properties of Cohere2: first, every transformer block runs Attention and MLP in parallel over the exact same LayerNorm output, "
    "allowing us to fuse Q/K/V/Gate/Up into a single projection and O/Down into a second projection (cutting 7 matmuls per layer down to 2). "
    "Second, slicing the tied lm_head from 256,000 multilingual tokens down to the active Arabic, English, code, and punctuation vocabulary eliminates over 75% of output-head memory bandwidth with zero quality degradation on bilingual tasks.\n\n"
    "لو بصينا على الأرقام العملية: وزنك الأسبوع اللي فات كان 135.9 كيلو والنهاردة 134.7 كيلو، يعني معدل النزول 1.2 كيلو في الأسبوع. "
    "وفي نفس الوقت، سيرفر الـ WhatsApp relay شغال على localhost:18791 وبيقدر يفرز الرسايل البسيطة محلياً بـ 0 cloud tokens ويبعت المهام الثقيلة للـ cloud.\n\n"
    "def moving_average(values: list[float], window: int) -> list[float]:\n"
    "    if window <= 0 or window > len(values):\n"
    "        return []\n"
    "    s = sum(values[:window])\n"
    "    out = [s / window]\n"
    "    for i in range(window, len(values)):\n"
    "        s += values[i] - values[i - window]\n"
    "        out.append(s / window)\n"
    "    return out\n"
)


def grade_responses(responses: dict[str, str]) -> dict[str, Any]:
    passed = 0
    items: dict[str, Any] = {}
    for item in CORPUS:
        pid = item["id"]
        txt = (responses.get(pid) or "").strip()
        ok = False
        detail = ""
        if pid in ("wa_triage_simple", "wa_triage_heavy"):
            m = re.search(r"\{.*\}", txt, flags=re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    route = str(obj.get("route", "")).strip().lower()
                    exp = item["expected_route"]
                    has_keys = all(k in obj for k in ("route", "intent", "reply_ar"))
                    reply_ok = (len(str(obj.get("reply_ar", "")).strip()) > 5) if exp == "local" else (str(obj.get("reply_ar", "")).strip() == "")
                    ok = has_keys and route == exp and reply_ok
                    detail = f"route={route}"
                except Exception as exc:
                    detail = f"json_err={exc}"
            else:
                detail = "no_json"
        elif pid == "ar_msa_summary":
            norm = txt.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
            hits = [n for n in item["must_contain_numbers"] if n in norm]
            ok = len(hits) == len(item["must_contain_numbers"]) and len(txt) > 30
            detail = f"nums={len(hits)}/5"
        elif pid == "en_code_python":
            m = re.search(r"```(?:python)?\s*(.*?)```", txt, flags=re.S)
            code = m.group(1) if m else txt
            try:
                ns: dict[str, Any] = {}
                exec(compile(code, "<bench>", "exec"), ns, ns)
                fn = ns["moving_average"]
                assert fn([1.0, 2.0, 3.0, 4.0], 2) == [1.5, 2.5, 3.5] and fn([], 3) == []
                ok = True
                detail = "ast+tests=PASS"
            except Exception as exc:
                detail = f"fail={exc}"
        elif pid == "eg_diet_math":
            norm = txt.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789."))
            hits = [n for n in item["expected_numbers"] if n in norm]
            ok = len(hits) == len(item["expected_numbers"])
            detail = f"nums={hits}"
        else:
            has_ar = bool(re.search(r"[\u0600-\u06FF]", txt))
            ok = has_ar and len(txt) >= 30
            detail = f"ar={has_ar} len={len(txt)}"
        passed += int(ok)
        items[pid] = {"pass": ok, "detail": detail}
    return {"passed": passed, "total": len(CORPUS), "score_pct": round(passed / len(CORPUS) * 100, 1), "items": items}


def measure_ppl(model: FastCohere2Model, tok: Any) -> dict[str, Any]:
    ids = tok.encode(PPL_PASSAGE)
    inp = mx.array([ids[:-1]], dtype=mx.int32)
    targets = np.array(ids[1:], dtype=np.int32)
    cache = model.make_cache()
    n_toks = len(targets)
    nll_sum = 0.0
    covered = 0
    for start in range(0, n_toks, 32):
        end = min(start + 32, n_toks)
        logits = model(inp[:, start:end], cache=cache, last_only=False)[0].astype(mx.float32)
        mx.eval(logits)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        for j in range(end - start):
            tgt = int(targets[start + j])
            if model.inv_map_np is not None:
                act = int(model.inv_map_np[tgt])
                if act >= 0:
                    nll_sum += -float(log_probs[j, act].item())
                    covered += 1
                else:
                    nll_sum += 15.0
            else:
                nll_sum += -float(log_probs[j, tgt].item())
                covered += 1
    del cache
    mx.clear_cache()
    return {"ppl": round(math.exp(nll_sum / n_toks), 4), "vocab_coverage_pct": round(covered / n_toks * 100, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tag", default="packed")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    eng = CommandR7BEngine(args.model_dir, idle_unload_s=0, use_prefix_cache=not args.no_prefix_cache)
    load_s = eng.load()
    assert eng._model is not None and eng._tok is not None
    active_mb = round(mx.get_active_memory() / (1024 * 1024), 1)
    ppl_info = measure_ppl(eng._model, eng._tok)

    # Warmup
    _ = eng.chat(
        [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": "قول أهلاً فقط."}],
        max_tokens=4,
        temperature=0.0,
    )

    responses: dict[str, str] = {}
    tot_wall = tot_ttft = tot_gen_ms = 0.0
    tot_dec = tot_prompt = 0
    peak_mb = active_mb

    for item in CORPUS:
        r = eng.chat(
            [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}],
            max_tokens=item["max_tokens"],
            temperature=0.0,
        )
        responses[item["id"]] = r.text
        tot_wall += r.wall_s
        tot_ttft += r.ttft_ms
        tot_gen_ms += r.gen_ms
        tot_dec += max(1, r.generated_tokens - 1) if r.generated_tokens > 1 else r.generated_tokens
        tot_prompt += r.prompt_tokens
        peak_mb = max(peak_mb, r.peak_gpu_mb)

    out = {
        "tag": args.tag,
        "model_dir": str(args.model_dir),
        "packed": eng._model.is_packed,
        "active_vocab_size": eng._model.active_vocab_size,
        "load_s": load_s,
        "active_gpu_mb": active_mb,
        "peak_gpu_mb": peak_mb,
        **ppl_info,
        "total_wall_s": round(tot_wall, 2),
        "avg_wall_s": round(tot_wall / len(CORPUS), 2),
        "avg_ttft_ms": round(tot_ttft / len(CORPUS), 1),
        "agg_gen_tok_s": round(tot_dec / (tot_gen_ms / 1000.0), 2) if tot_gen_ms > 0 else 0.0,
        "agg_prompt_tok_s": round(tot_prompt / (tot_ttft / 1000.0), 2) if tot_ttft > 0 else 0.0,
        "grade": grade_responses(responses),
    }
    eng.unload()
    if args.out:
        Path(args.out).write_text(json.dumps({**out, "responses": responses}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
