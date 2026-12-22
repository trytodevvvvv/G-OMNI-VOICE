"""
OmniVoice Auto-QA 2-Layer Quality Gate (Acoustic Silence Glitch + Whisper ASR Word Verifier).

Detects the two primary NAR diffusion defects on Vietnamese broadcast/news speech:
1. Layer 1 (Acoustic Gate, ~1ms/clip): Unnatural mid-phrase silent pauses (>= 0.28s)
   exceeding punctuation boundaries or hard stops (>= 0.32s in comma-free sentences / >= 0.45s in single sentences).
2. Layer 2 (Whisper ASR Gate, ~150ms/clip on GPU):
   - Consecutive word stuttering/hallucination (e.g. "Sunday Sunday").
   - Dropped critical Vietnamese numeric markers ("phẩy" in decimals, "trăm" in 3-digit numbers).
   - Low Vietnamese content-word recall (swallowed/garbled Vietnamese syllables), while staying tolerant
     of foreign club/player proper names that Whisper may spell differently.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Dict, List, Optional

import numpy as np


_VN_DIACRITIC_RE = re.compile(
    r"[àáảãạăằẳẵắặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]"
)
_VN_NUM_WORDS = {
    "không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm",
    "sáu", "bảy", "tám", "chín", "mười", "mươi", "linh", "trăm", "nghìn", "ngàn", "phẩy",
}
_VN_COMMON_ASCII = {
    "va", "cua", "cho", "voi", "khi", "sau", "trong", "tren", "duoi", "tai",
    "ban", "tran", "thang", "thua", "hoa", "phut", "giay", "ngay", "thang", "nam",
}

# Major international football clubs / leagues / landmarks that Whisper reliably recognizes
# when pronounced cleanly; if OmniVoice swallows or garbles these (e.g. "Arsenal" -> "Asnon",
# "Tottenham" -> "tốt Ammoud", "Euro" -> "URZO"), Layer 2 catches and forces a retry.
_QA_KEY_PROPER_TERMS = {
    "arsenal", "tottenham", "manchester", "united", "city", "liverpool", "chelsea",
    "barcelona", "madrid", "bayern", "munich", "leipzig", "lipezig", "milan", "napoli", "juventus", "inter",
    "everton", "brentford", "newcastle", "sunderland", "atletico", "sevilla", "valencia",
    "benfica", "porto", "ajax", "lazio", "atalanta", "roma", "fiorentina", "celtic",
    "london", "paris", "euro", "champions", "bundesliga", "serie", "liga", "emirates",
    "etihad", "anfield", "wembley", "bernabeu", "maradona",
}
_QA_PROPER_ALIASES = {
    "arsenal": ("arsenal", "asenan", "acenal", "axenan", "arxenal"),
    "etihad": ("etihad", "ê ti hát", "e ti hat", "etihat", "e ti hát", "ê ti hat"),
    "everton": ("everton", "e vơ tơn", "evoton", "e vo ton", "evertơn", "e vơ tân"),
    "manchester": ("manchester", "man chet tơ", "man che x tơ", "manches tơ"),
    "liverpool": ("liverpool", "li vơ pun", "liverpun", "li vo pun"),
    "chelsea": ("chelsea", "chen xi", "chelsi", "chel si"),
    "newcastle": ("newcastle", "niu cat xo", "niu cas tồ", "new casto"),
    "emirates": ("emirates", "e mi ret", "emirates"),
    "anfield": ("anfield", "an phiu", "an fiu"),
    "wembley": ("wembley", "uem bli", "wem bli"),
    "bernabeu": ("bernabeu", "bec na beu", "bernabeo"),
    "stamford": ("stamford", "xtam phot", "stam phot"),
    "premier": ("premier", "pre mia", "prơ mia"),
    "champions": ("champions", "cham pi on", "chăm pi ôn"),
    "brentford": ("brentford", "brandfort", "brenford", "brenfort"),
    "sunderland": ("sunderland", "sanderlund", "sanderland"),
    "madrid": ("madrid", "madrit", "madid", "madit"),
    "euro": ("euro", "ơ rô", "ơ-rô", "ơro"),
    "london": ("london", "lân đơn", "lần đơn", "luân đôn"),
    "bayern": ("bayern", "bayen", "ba yen"),
    "milan": ("milan", "mi lan"),
    "tottenham": ("tottenham", "totenham", "tottnum", "totnum", "totnem", "tót ten ham", "tót nâm"),
    "tottnum": ("tottenham", "totenham", "tottnum", "totnum", "totnem", "tót ten ham", "tót nâm"),
    "derby": ("derby", "darby", "daby", "dabi", "đơ bi", "đơ-bi"),
    "darby": ("derby", "darby", "daby", "dabi", "đơ bi", "đơ-bi"),
    "leipzig": ("leipzig", "lipezig", "laipzig", "laipzich", "lép xích", "lai xích", "laip xích"),
    "lipezig": ("leipzig", "lipezig", "laipzig", "laipzich", "lép xích", "lai xích", "laip xích"),
}
_QA_DRAW_SCORE_MAP = {
    "không": ("không", "0"),
    "một": ("một", "1"),
    "hai": ("hai", "2"),
    "ba": ("ba", "3"),
    "bốn": ("bốn", "4"),
    "năm": ("năm", "5"),
}


def _strip_accents(s: str) -> str:
    decomposed = unicodedata.normalize("NFKD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _tokenize_words(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r"[0-9a-zA-ZÀ-ỹ]+", text.lower())


def detect_internal_silence_glitches(
    audio: np.ndarray,
    sr: int,
    text: str,
    min_gap_s: float = 0.33,
) -> Dict[str, object]:
    """
    Layer 1: Inspect waveform RMS envelope for unnatural mid-sentence pauses.
    Returns dict with keys: passed, gap_count, max_gap, allowed_gaps, penalty, reason.
    """
    if audio is None or audio.size == 0 or sr <= 0:
        return {
            "passed": False,
            "gap_count": 0,
            "max_gap": 0.0,
            "allowed_gaps": 0,
            "penalty": 0.50,
            "reason": "empty_audio",
        }

    mono = np.mean(audio, axis=0) if audio.ndim > 1 else audio
    mono = np.asarray(mono, dtype=np.float32)
    hop = max(1, int(0.010 * sr))
    flen = max(1, int(0.020 * sr))
    n_frames = (len(mono) - flen) // hop
    if n_frames <= 20:
        return {
            "passed": True,
            "gap_count": 0,
            "max_gap": 0.0,
            "allowed_gaps": 1,
            "penalty": 0.0,
            "reason": "",
        }

    rms = np.array(
        [np.sqrt(np.mean(mono[i * hop : i * hop + flen] ** 2)) for i in range(n_frames)],
        dtype=np.float32,
    )
    p95 = float(np.percentile(rms, 95))
    thresh = max(0.008, p95 * 0.10)
    is_sil = rms < thresh

    # Ignore leading 50ms and trailing 150ms buffers
    lead_cut = min(n_frames - 1, int(0.050 * sr / hop))
    trail_cut = max(lead_cut + 1, n_frames - int(0.150 * sr / hop))

    # Narrow to actual speech span so trailing silence never triggers a false mid-pause
    active_idx = np.where(~is_sil)[0]
    if active_idx.size < 5:
        return {
            "passed": False,
            "gap_count": 0,
            "max_gap": 0.0,
            "allowed_gaps": 0,
            "penalty": 0.50,
            "reason": "mostly_silent",
        }
    span_start = max(lead_cut, int(active_idx[0]))
    span_end = min(trail_cut, int(active_idx[-1]))

    gaps: List[float] = []
    micro_gaps: List[float] = []
    st: Optional[int] = None
    for i in range(span_start, span_end + 1):
        if is_sil[i] and st is None:
            st = i
        elif not is_sil[i] and st is not None:
            gd = (i - st) * 0.010
            if gd >= 0.17:
                micro_gaps.append(round(gd, 3))
            if gd >= min_gap_s:
                gaps.append(round(gd, 3))
            st = None

    clean_t = (text or "").strip()
    sent_parts = [p.strip() for p in re.split(r"[.!?…。！？]+(?=\s+|$)", clean_t) if p.strip()]
    mid_sents = max(0, len(sent_parts) - 1)
    clause_cnt = sum(1 for c in clean_t if c in ",;:—–、，；：")
    allowed_gaps = clause_cnt + mid_sents + 1

    max_gap = max(gaps) if gaps else (max(micro_gaps) if micro_gaps else 0.0)
    gap_count = len(gaps)
    micro_count = len(micro_gaps)

    passed = True
    reason = ""
    penalty = 0.0

    if gap_count > allowed_gaps:
        passed = False
        reason = f"excess_internal_pauses({gap_count}>{allowed_gaps})"
        penalty = min(0.45, 0.15 * (gap_count - allowed_gaps))
    elif mid_sents == 0 and clause_cnt == 0 and max_gap >= 0.30:
        passed = False
        reason = f"mid_phrase_pause_no_comma({max_gap:.2f}s)"
        penalty = min(0.40, 0.20 + (max_gap - 0.30))
    elif mid_sents == 0 and clause_cnt == 0 and micro_count >= 3:
        passed = False
        reason = f"choppy_micro_pauses({micro_count})"
        penalty = min(0.35, 0.12 * (micro_count - 1))
    elif mid_sents == 0 and max_gap >= 0.44:
        passed = False
        reason = f"hard_stop_in_sentence({max_gap:.2f}s)"
        penalty = min(0.40, 0.20 + (max_gap - 0.44))

    return {
        "passed": passed,
        "gap_count": gap_count,
        "micro_gap_count": micro_count,
        "max_gap": max_gap,
        "allowed_gaps": allowed_gaps,
        "penalty": round(penalty, 4),
        "reason": reason,
    }


def score_asr_transcript(expected_text: str, asr_text: str) -> Dict[str, object]:
    """
    Layer 2: Compare Whisper ASR output against expected normalized text.
    Catches stuttering repetitions, dropped Vietnamese numeric words ('phẩy', 'trăm'),
    and swallowed Vietnamese content words without falsely rejecting foreign proper names.
    """
    exp_clean = (expected_text or "").strip()
    asr_clean = (asr_text or "").strip()

    if not exp_clean:
        return {"passed": True, "score": 1.0, "vn_recall": 1.0, "reasons": []}
    if not asr_clean:
        return {"passed": False, "score": 0.0, "vn_recall": 0.0, "reasons": ["empty_asr"]}

    exp_tokens = _tokenize_words(exp_clean)
    asr_tokens = _tokenize_words(asr_clean)
    asr_lower = asr_clean.lower()
    exp_lower = exp_clean.lower()

    reasons: List[str] = []
    penalty = 0.0

    # 1. Consecutive repetition / stutter detector (e.g., "Sunday Sunday", "của của")
    #    Exempt legitimate Vietnamese reduplicated/adjacent homophone words (e.g. "song song"->"xong xong", "ngay ngày"->"ngày ngày")
    exp_consec = {
        exp_tokens[i]
        for i in range(1, len(exp_tokens))
        if exp_tokens[i] == exp_tokens[i - 1]
    }
    exp_consec_plain = {
        _strip_accents(exp_tokens[i]).replace("s", "x")
        for i in range(1, len(exp_tokens))
        if _strip_accents(exp_tokens[i]) == _strip_accents(exp_tokens[i - 1])
    }
    stutters = []
    for i in range(1, len(asr_tokens)):
        w = asr_tokens[i]
        if (
            len(w) >= 2
            and w == asr_tokens[i - 1]
            and w not in exp_consec
            and _strip_accents(w).replace("s", "x") not in exp_consec_plain
            and not w.isdigit()
        ):
            stutters.append(w)
    if stutters:
        reasons.append(f"stutter_repeat({','.join(stutters[:2])})")
        penalty += 0.38

    # 2. Critical Vietnamese decimal marker ('phẩy') check — accept verbal 'phẩy' or decimal digit (7,4 / 7.4)
    if re.search(r"\bphẩy\b", exp_lower):
        has_decimal_in_asr = bool(re.search(r"\bphẩy\b|\d+[.,]\d+", asr_lower))
        if not has_decimal_in_asr:
            reasons.append("missing_decimal_phay")
            penalty += 0.35

    # 3. Critical Vietnamese hundreds marker ('trăm') check — ignore 'phần trăm' (%)
    #    Count-aware: catches swallowed 'chín trăm' (e.g. 1936 -> 'một nghìn ba mươi sáu') even when other years in the same sentence succeed
    exp_no_pct = re.sub(r"\bphần\s+trăm\b", "", exp_lower)
    exp_tram_cnt = len(re.findall(r"\btrăm\b", exp_no_pct))
    if exp_tram_cnt > 0:
        has_split_year_glitch = bool(re.search(r"\b20\d0\s*[-–]\s*\d{2}\b", asr_lower)) and (
            "hai nghìn không trăm" in exp_no_pct
        )
        asr_no_pct = re.sub(r"\bphần\s+trăm\b", "", asr_lower)
        asr_hun_cnt = len(re.findall(r"\btrăm\b", asr_no_pct)) + len(re.findall(r"\b\d{3,}\b", asr_no_pct))
        if has_split_year_glitch or asr_hun_cnt < exp_tram_cnt:
            reasons.append("missing_hundred_tram")
            penalty += 0.30

    # 3a. 202x / 19xx year integrity check (catches '2027' swallowed into '2007' and '1936' swallowed into '1036')
    if "hai nghìn không trăm hai mươi" in exp_lower:
        if re.search(r"\b200\d\b", asr_lower) and not re.search(r"\b202\d\b", asr_lower):
            reasons.append("garbled_year(202x)")
            penalty += 0.34
    if "một nghìn chín trăm" in exp_lower and "một nghìn không trăm" not in exp_lower:
        if re.search(r"\b10\d{2}\b", asr_lower):
            reasons.append("garbled_year(19xx)")
            penalty += 0.34

    # 3b. Draw scoreline anchor check (e.g. 'một đều', 'hai đều', 'không đều') — catches swallowed 'một đều' -> 'Ammoud đều'
    for m_draw in re.finditer(r"\b(không|một|hai|ba|bốn|năm)\s+đều\b", exp_lower):
        num_w = m_draw.group(1)
        valid_nums = _QA_DRAW_SCORE_MAP.get(num_w, (num_w,))
        num_alt = "|".join(re.escape(v) for v in valid_nums)
        # Allow minor ASR punctuation/tone variants like '1, đều', 'một điều', '1-1', '2-2'
        d_digit = valid_nums[-1]
        draw_pat = rf"(?:(?:^|\W)(?:{num_alt})(?:\s*[,.\-]?\s*)(?:đều|điều|đếu)|(?<!\d){re.escape(d_digit)}\s*[-–:]\s*{re.escape(d_digit)}(?!\d))"
        if not re.search(draw_pat, asr_lower):
            reasons.append(f"garbled_score({num_w}_đều)")
            penalty += 0.34
            break

    # 3c. Major international club / landmark anchor check — catches swallowed 'Arsenal'->'Asnon', 'Tottenham'->'tốt Ammoud', 'Euro'->'URZO'
    asr_plain_tokens = [_strip_accents(w) for w in asr_tokens]
    asr_plain_joined = " ".join(asr_plain_tokens)
    asr_plain_bigrams = [
        f"{asr_plain_tokens[i]} {asr_plain_tokens[i + 1]}"
        for i in range(len(asr_plain_tokens) - 1)
    ]
    asr_candidates = asr_plain_tokens + asr_plain_bigrams
    garbled_terms = []
    seen_terms = set()
    for tok in exp_tokens:
        if tok in _QA_KEY_PROPER_TERMS and tok not in seen_terms:
            seen_terms.add(tok)
            aliases = _QA_PROPER_ALIASES.get(tok, (tok,))
            matched = False
            for al in aliases:
                al_p = _strip_accents(al.lower())
                if al_p in asr_plain_joined:
                    matched = True
                    break
            if not matched and asr_candidates:
                best_sim = max(
                    SequenceMatcher(None, tok, cand.replace(" ", "")).ratio()
                    for cand in asr_candidates
                )
                if best_sim >= 0.74:
                    matched = True
            if not matched:
                garbled_terms.append(tok)
    if ("a-xi milan" in exp_lower or "ac milan" in exp_lower) and re.search(r"\bcc\s+milan\b", asr_lower):
        garbled_terms.append("ac_milan")
    if garbled_terms:
        reasons.append(f"garbled_name({','.join(garbled_terms[:2])})")
        penalty += min(0.42, 0.30 + 0.10 * (len(garbled_terms) - 1))

    # 4. Core Vietnamese word recall (skip foreign proper names & numeric words Whisper writes as digits)
    core_vn = [
        w for w in exp_tokens
        if len(w) >= 2
        and w not in _VN_NUM_WORDS
        and not w.isdigit()
        and _VN_DIACRITIC_RE.search(w)
    ]

    vn_recall = 1.0
    if len(core_vn) >= 4:
        asr_set = set(asr_tokens)
        asr_plain_set = {_strip_accents(w) for w in asr_tokens}
        hits = 0.0
        for w in core_vn:
            if w in asr_set:
                hits += 1.0
            elif _strip_accents(w) in asr_plain_set:
                # Minor tone recognition tolerance from Whisper
                hits += 0.75
        vn_recall = hits / float(len(core_vn))
        if vn_recall < 0.78:
            reasons.append(f"low_vn_recall({vn_recall:.2f})")
            penalty += min(0.45, (0.78 - vn_recall) * 1.4 + 0.15)

    score = max(0.0, round(1.0 - penalty, 4))
    passed = len(reasons) == 0
    return {
        "passed": passed,
        "score": score,
        "vn_recall": round(vn_recall, 4),
        "reasons": reasons,
    }


def detect_pitch_spike_glitches(audio: np.ndarray, sr: int) -> Dict[str, object]:
    """
    Layer 1b (Ultra-fast pure-NumPy FFT F0 Pitch-Spike Detector, ~7ms/clip):
    Catches abnormal rollercoaster pitch swings (e.g. sudden F0 jump to >1.72x median
    paired with deep drop <0.72x within 0.65s) or severe sustained high-pitch spikes
    (>1.92x median) without false positives on expressive normal Vietnamese tones.
    """
    if audio is None or sr < 8000:
        return {"passed": True, "penalty": 0.0, "reason": ""}

    y = np.squeeze(audio)
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    y = np.asarray(y, dtype=np.float32)

    hop = max(1, int(0.025 * sr))
    win = max(1, int(0.040 * sr))
    if y.size < win * 12:
        return {"passed": True, "penalty": 0.0, "reason": ""}

    n_f = (y.size - win) // hop + 1
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(n_f, win), strides=(y.strides[0] * hop, y.strides[0])
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p90_rms = float(np.percentile(rms, 90))
    if p90_rms < 1e-3:
        return {"passed": True, "penalty": 0.0, "reason": ""}

    active_idx = np.where(rms >= max(0.025, p90_rms * 0.28))[0]
    if active_idx.size < 10:
        return {"passed": True, "penalty": 0.0, "reason": ""}

    af = frames[active_idx] - np.mean(frames[active_idx], axis=1, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(win * 2)))
    spec = np.fft.rfft(af, n=n_fft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, :win]
    denom = ac[:, 0:1]
    valid_e = denom[:, 0] > 1e-9
    ac[valid_e] /= denom[valid_e]

    min_lag = max(2, int(sr / 380.0))
    max_lag = min(win - 1, int(sr / 75.0))
    if max_lag <= min_lag + 2:
        return {"passed": True, "penalty": 0.0, "reason": ""}

    sub = ac[:, min_lag:max_lag]
    pk_rel = np.argmax(sub, axis=1)
    pk_val = sub[np.arange(sub.shape[0]), pk_rel]
    voiced = valid_e & (pk_val >= 0.58)
    if int(np.sum(voiced)) < 10:
        return {"passed": True, "penalty": 0.0, "reason": ""}

    f0 = sr / (min_lag + pk_rel[voiced]).astype(np.float32)
    times = active_idx[voiced] * (hop / float(sr))

    # 3-point median filter on consecutive voiced frames to suppress 1-frame harmonic artifacts
    f0_s = f0.copy()
    if f0.size >= 3:
        for k in range(1, f0.size - 1):
            if (times[k] - times[k - 1] <= 0.08) and (times[k + 1] - times[k] <= 0.08):
                f0_s[k] = float(np.median(f0[k - 1 : k + 2]))

    med = float(np.median(f0_s))
    if med < 75.0:
        return {"passed": True, "penalty": 0.0, "reason": ""}

    p95 = float(np.percentile(f0_s, 95))
    ratio_p95 = p95 / med

    hi = f0_s > (med * 1.68)
    sustained_hi = sum(
        1 for k in range(f0_s.size - 1)
        if hi[k] and hi[k + 1] and (times[k + 1] - times[k] <= 0.08)
    )

    hi_t = times[f0_s > (med * 1.55)]
    lo_t = times[f0_s < (med * 0.72)]
    swings = 0
    if hi_t.size > 0 and lo_t.size > 0:
        for ht in hi_t:
            if np.any(np.abs(lo_t - ht) <= 0.65):
                swings += 1

    if (ratio_p95 >= 1.72 and sustained_hi >= 3 and swings >= 4) or (
        ratio_p95 >= 1.92 and sustained_hi >= 6
    ):
        return {
            "passed": False,
            "penalty": 0.32,
            "reason": f"pitch_spike(p95={p95:.0f}Hz/{med:.0f}Hz,swings={swings})",
            "median_f0": round(med, 1),
            "p95_f0": round(p95, 1),
            "ratio_p95": round(ratio_p95, 2),
        }

    return {
        "passed": True,
        "penalty": 0.0,
        "reason": "",
        "median_f0": round(med, 1),
        "p95_f0": round(p95, 1),
        "ratio_p95": round(ratio_p95, 2),
    }


def evaluate_audio_qa(
    audio: np.ndarray,
    sr: int,
    expected_text: str,
    asr_text: Optional[str] = None,
) -> Dict[str, object]:
    """
    Unified multi-layer Auto-QA evaluation (Silence Glitches + F0 Pitch Spike + Whisper ASR).
    Returns: passed, score (0..1), retry_hint ('ok' | 'resynthesize'), reasons.
    """
    l1 = detect_internal_silence_glitches(audio, sr, expected_text)
    reasons: List[str] = []
    total_penalty = float(l1["penalty"])
    if not l1["passed"] and l1["reason"]:
        reasons.append(str(l1["reason"]))

    l1b = detect_pitch_spike_glitches(audio, sr)
    if not l1b["passed"] and l1b["reason"]:
        reasons.append(str(l1b["reason"]))
        total_penalty += float(l1b["penalty"])

    vn_recall = 1.0
    if asr_text is not None:
        l2 = score_asr_transcript(expected_text, asr_text)
        vn_recall = float(l2["vn_recall"])
        if not l2["passed"]:
            reasons.extend(l2["reasons"])
            total_penalty += (1.0 - float(l2["score"]))

    score = max(0.0, round(1.0 - total_penalty, 4))
    passed = len(reasons) == 0

    retry_hint = "ok" if passed else "resynthesize"

    return {
        "passed": passed,
        "score": score,
        "vn_recall": vn_recall,
        "retry_hint": retry_hint,
        "reasons": reasons,
        "acoustic": l1,
    }
