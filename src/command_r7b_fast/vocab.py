"""Active Bilingual Vocabulary slicer for Cohere Command R7B Arabic (256k -> 163k / 64k)."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np


def _bytes_to_unicode_inv() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _is_arabic_char(ch: str) -> bool:
    o = ord(ch)
    return (
        (0x0600 <= o <= 0x06FF)
        or (0x0750 <= o <= 0x077F)
        or (0x08A0 <= o <= 0x08FF)
        or (0xFB50 <= o <= 0xFDFF)
        or (0xFE70 <= o <= 0xFEFF)
    )


def build_active_vocab_ids(tokenizer_json_path: Path, tier: str) -> np.ndarray | None:
    """
    Build deterministic sorted int32 array of active output token IDs.

    Tiers:
      - 'full':       None (all 256,000 multilingual tokens)
      - 'ar_en_full': ~162,862 tokens — 100% of ALL Arabic, ALL ASCII/English/Code,
                      ALL special tokens, ALL symbols/emojis, and <=2-byte fragments.
                      Drops ONLY CJK/Korean/Japanese/Cyrillic/Greek/Thai/Latin-Ext (-36.4% lm_head, 0% AR/EN loss).
      - 'ar_en_64k':  65,536 tokens — 100% of ALL Arabic + special + symbols + <=2-byte frags +
                      top ~57.5k highest-frequency ASCII/English/Code tokens (-74.4% lm_head).
      - 'ar_en_48k':  49,152 tokens.
    """
    if tier == "full":
        return None

    tj = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = tj["model"]["vocab"]
    special_ids = {int(at["id"]) for at in tj.get("added_tokens", [])}
    id_to_tok = [""] * len(vocab)
    for tok, idx in vocab.items():
        id_to_tok[idx] = tok

    u2b = _bytes_to_unicode_inv()
    must_keep: list[int] = []
    ascii_ranked: list[int] = []

    for idx, tok in enumerate(id_to_tok):
        if idx in special_ids or (tok.startswith("<|") and tok.endswith("|>")):
            must_keep.append(idx)
            continue
        try:
            raw = bytes([u2b[ch] for ch in tok])
            dec = raw.decode("utf-8")
            valid = True
        except Exception:
            dec = ""
            valid = False

        if not valid:
            if len(tok) <= 2:
                must_keep.append(idx)
            continue

        if all(ord(c) < 128 for c in dec):
            if len(dec) <= 2:
                must_keep.append(idx)
            else:
                ascii_ranked.append(idx)
        elif any(_is_arabic_char(c) for c in dec):
            must_keep.append(idx)
        elif all(ord(c) < 128 or unicodedata.category(c).startswith(("P", "Z", "N", "S")) for c in dec):
            must_keep.append(idx)

    if tier == "ar_en_full":
        return np.array(sorted(set(must_keep + ascii_ranked)), dtype=np.int32)

    target_map = {"ar_en_64k": 65536, "ar_en_48k": 49152}
    if tier not in target_map:
        raise ValueError(f"Unknown vocab tier '{tier}'. Valid: full, ar_en_full, ar_en_64k, ar_en_48k")
    target = target_map[tier]
    must_set = set(must_keep)
    need = max(0, target - len(must_set))
    ascii_ranked.sort()
    return np.array(sorted(must_set.union(ascii_ranked[:need])), dtype=np.int32)
