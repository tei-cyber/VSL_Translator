#!/usr/bin/env python3
"""
gloss_to_vi.py -- Stage 2 Gloss-Sequence -> Natural Vietnamese Sentence translator.

Uses a 3-shot prompt on a local Ollama model (default: qwen2.5:3b) with Top-3 candidate
disambiguation, and falls back gracefully to a zero-dependency rule-based Vietnamese
formatter if Ollama is unavailable or model='offline'.
"""
import json
import re
import time
import urllib.request

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = (
    "Bạn là bộ dịch Ngôn ngữ Ký hiệu Việt Nam (VSL) sang tiếng Việt tự nhiên.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ trả về DUY NHẤT 1 câu tiếng Việt tự nhiên, hoàn chỉnh, có dấu câu.\n"
    "2. KHÔNG giải thích, KHÔNG ghi chú, KHÔNG dùng dấu ngoặc đơn như (vật)/(người).\n"
    "3. Nếu một vị trí có nhiều từ ứng viên dạng [A / B], hãy chọn ĐÚNG 1 từ hợp ngữ cảnh nhất.\n"
    "4. Giữ đầy đủ ý nghĩa của các ký hiệu, chỉ thêm từ nối tối thiểu (và, ở, trên, vào, bị, nên...) cho tự nhiên."
)

FEW_SHOT = [
    ("Chuỗi ký hiệu: Hôm nay | Bố | Đi | Công ty | Làm việc",
     "Hôm nay bố đi làm việc ở công ty."),
    ("Chuỗi ký hiệu (chọn 1 từ trong [...] hợp ngữ cảnh): Em | [Cái ghế / Uống] | Sữa | Buổi sáng",
     "Buổi sáng em uống sữa."),
    ("Chuỗi ký hiệu (chọn 1 từ trong [...] hợp ngữ cảnh): Con mèo | [Ngủ / Xe tải] | Giường",
     "Con mèo ngủ trên giường."),
]

SYSTEM_PROMPT_EN = (
    "You translate Vietnamese Sign Language (VSL) gloss sequences into natural English.\n"
    "Strict rules:\n"
    "1. Return ONLY ONE natural, complete English sentence with proper punctuation.\n"
    "2. NO explanations, NO notes, NO parentheses or Vietnamese text.\n"
    "3. If a slot has candidate options like [A / B], pick the ONE word that best fits context.\n"
    "4. Preserve the full meaning of all signs, adding only minimal grammar words (articles, prepositions) for fluency."
)

FEW_SHOT_EN = [
    ("VSL glosses: Hôm nay | Bố | Đi | Công ty | Làm việc",
     "Today, Dad goes to work at the company."),
    ("VSL glosses (pick 1 option from [...] by context): Em | [Cái ghế / Uống] | Sữa | Buổi sáng",
     "In the morning, I drink milk."),
    ("VSL glosses (pick 1 option from [...] by context): Con mèo | [Ngủ / Xe tải] | Giường",
     "The cat is sleeping on the bed."),
]

TAG_RE = re.compile(r"\s*\([^)]*\)")


def clean_gloss(word: str) -> str:
    """Strip dataset disambiguation tags like 'Đẹp (vật)' -> 'Đẹp'."""
    return TAG_RE.sub("", str(word)).strip()


def normalize_slots(items, conf_high=0.85, alt_min=0.12, max_alts=3):
    """Accepts either list[str] or list[dict(word, conf, top3/top5)].
    Returns list of candidate lists: e.g. [['Em'], ['Ăn', 'Khóc'], ['Phở']]."""
    slots = []
    for it in items:
        if isinstance(it, str):
            w = clean_gloss(it)
            if w and w != "no_sign" and w != "(no_sign)":
                slots.append([w])
            continue
        w1 = clean_gloss(it.get("word", ""))
        if not w1 or w1 in ("no_sign", "(no_sign)"):
            continue
        conf = float(it.get("conf", 1.0))
        cands = it.get("top3") or it.get("top5") or []
        if conf < conf_high and cands:
            picked = [w1]
            for cw, cp in cands:
                cw_c = clean_gloss(cw)
                if cw_c and cw_c not in ("no_sign", "(no_sign)") and cw_c not in picked and float(cp) >= alt_min:
                    picked.append(cw_c)
                if len(picked) >= max_alts:
                    break
            slots.append(picked)
        else:
            slots.append([w1])
    return slots


def rule_based_vi(slots) -> str:
    """Offline fallback: cleans parenthetical tags, removes adjacent duplicates, capitalizes, adds period."""
    words = []
    for s in slots:
        if isinstance(s, dict):
            w = clean_gloss(s.get("word", ""))
        elif isinstance(s, str):
            w = clean_gloss(s)
        else:
            w = clean_gloss(s[0]) if s else ""
        if w and w not in ("no_sign", "(no_sign)") and (not words or words[-1].lower() != w.lower()):
            words.append(w)
    if not words:
        return ""
    sent = " ".join(w if i == 0 else w.lower() for i, w in enumerate(words))
    # Preserve common Vietnamese proper nouns / acronyms
    for prop in ("Việt Nam", "Hàn Quốc", "Nhật Bản", "Trung Quốc", "Thái Lan", "Mỹ", "Tết Âm lịch",
                 "Ngày Nhà giáo Việt Nam", "Ngày Quốc tế Lao động", "Ngày Quốc tế Phụ nữ", "Ngày Quốc tế Thiếu nhi"):
        sent = re.sub(re.escape(prop.lower()), prop, sent, flags=re.IGNORECASE)
    sent = sent[0].upper() + sent[1:]
    if sent[-1] not in ".?!":
        sent += "."
    return sent


def format_user_prompt(slots, lang: str = "vi") -> str:
    has_ambig = any(len(s) > 1 for s in slots)
    parts = [s[0] if len(s) == 1 else "[" + " / ".join(s) + "]" for s in slots]
    if lang == "en":
        if has_ambig:
            return "VSL glosses (pick 1 option from [...] by context): " + " | ".join(parts)
        return "VSL glosses: " + " | ".join(parts)
    if has_ambig:
        return "Chuỗi ký hiệu (chọn 1 từ trong [...] hợp ngữ cảnh): " + " | ".join(parts)
    return "Chuỗi ký hiệu: " + " | ".join(parts)


def translate_sequence(items, model: str = "qwen2.5:3b", timeout: float = 15.0, lang: str = "vi") -> dict:
    """Translate a gloss sequence (strings or segment dicts) into natural Vietnamese ('vi') or English ('en')."""
    lang = "en" if str(lang).lower().startswith("en") else "vi"
    slots = normalize_slots(items)
    if not slots:
        return {"sentence": "", "backend": "none", "latency_ms": 0.0, "fallback": False, "slots": [], "lang": lang}
    if lang == "vi" and len(slots) == 1 and len(slots[0]) == 1:
        # Single unambiguous Vietnamese word doesn't need an LLM round-trip
        return {"sentence": rule_based_vi(slots), "backend": "direct", "latency_ms": 0.0, "fallback": False, "slots": slots, "lang": lang}

    if not model or model in ("offline", "none", "rule"):
        return {"sentence": rule_based_vi(slots), "backend": "offline", "latency_ms": 0.0, "fallback": False, "slots": slots, "lang": lang}

    prompt = format_user_prompt(slots, lang=lang)
    sys_p = SYSTEM_PROMPT_EN if lang == "en" else SYSTEM_PROMPT
    shots = FEW_SHOT_EN if lang == "en" else FEW_SHOT
    msgs = [{"role": "system", "content": sys_p}]
    for u, a in shots:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": model,
        "messages": msgs,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 96},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        text = (data.get("message", {}).get("content") or "").strip().splitlines()[0].strip()
        text = clean_gloss(text).strip("\"' ")
        if text:
            return {"sentence": text, "backend": model, "latency_ms": ms, "fallback": False, "slots": slots, "lang": lang}
    except Exception:
        pass
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {"sentence": rule_based_vi(slots), "backend": "offline", "latency_ms": ms, "fallback": True, "slots": slots, "lang": lang}


if __name__ == "__main__":
    sample = [{"word": "Em", "conf": 0.95}, {"word": "Khóc", "conf": 0.55, "top3": [["Khóc", 0.55], ["Ăn", 0.40]]}, {"word": "Phở", "conf": 0.92}]
    print("offline:", translate_sequence(sample, model="offline"))
    print("qwen2.5:3b:", translate_sequence(sample, model="qwen2.5:3b"))
