"""
Voice processing, morphing, blending, and language detection utilities.
"""
import os
import re
import json
import logging
import numpy as np

EMOTION_INSTRUCT_MAP = {
    "storytelling": {
        "name": "✨ Tự nhiên & Truyền cảm (Storytelling)",
        "instruct": "moderate pitch"
    },
    "broadcast_mc": {
        "name": "🎙️ MC / Phát thanh viên Đài truyền hình (Broadcast MC)",
        "instruct": "moderate pitch"
    },
    "podcast_warm": {
        "name": "☕ Podcast Trầm ấm & Chữa lành (Warm Podcast)",
        "instruct": "low pitch"
    },
    "inspiring": {
        "name": "🔥 Hào hứng & Truyền cảm hứng (Inspiring)",
        "instruct": "high pitch"
    },
    "whisper": {
        "name": "🌙 Thì thầm Tâm tình / ASMR (Whisper)",
        "instruct": "whisper"
    },
    "pure": {
        "name": "🌿 Thuần khiết (Pure Reference)",
        "instruct": ""
    }
}

VALID_OMNIVOICE_INSTRUCTS = {
    'northern vietnamese accent', 'central vietnamese accent', 'southern vietnamese accent',
    'american accent', 'british accent', 'australian accent', 'canadian accent',
    'child', 'teenager', 'young adult', 'middle-aged', 'elderly',
    'female', 'male',
    'very low pitch', 'low pitch', 'medium pitch', 'moderate pitch', 'high pitch', 'very high pitch',
    'whisper',
}

_CLONE_BLOCKED_METADATA_INSTRUCTS = {
    'high pitch', 'very high pitch', 'low pitch', 'very low pitch', 'medium pitch', 'moderate pitch',
    'child', 'teenager', 'young adult', 'middle-aged', 'elderly',
    'male', 'female',
    'northern vietnamese accent', 'central vietnamese accent', 'southern vietnamese accent',
    'american accent', 'australian accent', 'british accent', 'canadian accent',
}


def sanitize_instruct_input(instruct_str):
    if not instruct_str or not isinstance(instruct_str, str):
        return ""
    items = [x.strip().lower() for x in re.split(r'[,，]', instruct_str) if x.strip()]
    valid = [x for x in items if x in VALID_OMNIVOICE_INSTRUCTS]
    return ", ".join(valid)


def filter_clone_metadata_instruct(instruct_str) -> str:
    """Filter auto-loaded sidecar .json instruct metadata so pitch/age/accent overrides
    are never silently forced onto Voice Clone when user left explicit style empty."""
    cleaned = sanitize_instruct_input(instruct_str)
    if not cleaned:
        return ""
    kept = [
        item.strip() for item in cleaned.split(",")
        if item.strip() and item.strip() not in _CLONE_BLOCKED_METADATA_INSTRUCTS
    ]
    return ", ".join(kept)


def morph_audio(waveform_np: np.ndarray, sr: int, pitch_steps: float = 0.0, formant_ratio: float = 1.0) -> np.ndarray:
    """
    Biến đổi cao độ (pitch) và âm sắc vòm họng (formant) cho audio.
    - pitch_steps: số nửa cung (semitones), ví dụ -2 (trầm hơn), +2 (cao hơn).
    - formant_ratio: tỷ lệ vòm họng, ví dụ 0.92 (dày, già hơn), 1.08 (sáng, trẻ hơn).
    """
    if pitch_steps == 0.0 and formant_ratio == 1.0:
        return waveform_np

    import torch
    try:
        import torchaudio.functional as taf
    except ImportError:
        return waveform_np

    # Chuyển sang tensor float32
    if waveform_np.dtype == np.int16:
        tensor = torch.from_numpy(waveform_np.astype(np.float32) / 32767.0)
    else:
        tensor = torch.from_numpy(waveform_np.astype(np.float32))

    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)  # (1, T)

    # 1. Formant Shift: Resample + bù Pitch
    if abs(formant_ratio - 1.0) > 0.01:
        orig_len = tensor.shape[-1]
        target_sr = max(8000, int(sr / formant_ratio))
        resampled = taf.resample(tensor, sr, target_sr)
        compensate_steps = -12.0 * np.log2(formant_ratio)
        shifted = taf.pitch_shift(resampled, target_sr, n_steps=compensate_steps)
        tensor = taf.resample(shifted, target_sr, sr)
        if tensor.shape[-1] > orig_len:
            tensor = tensor[..., :orig_len]
        elif tensor.shape[-1] < orig_len:
            pad = torch.zeros((tensor.shape[0], orig_len - tensor.shape[-1]), dtype=tensor.dtype)
            tensor = torch.cat([tensor, pad], dim=-1)

    # 2. Pitch Shift thuần túy
    if abs(pitch_steps) > 0.05:
        tensor = taf.pitch_shift(tensor, sr, n_steps=pitch_steps)

    out_np = tensor.squeeze().numpy()
    out_np = np.clip(out_np, -1.0, 1.0)
    return (out_np * 32767).astype(np.int16)


def blend_prompts(p_a, p_b, ratio_a: float = 0.5):
    """
    Lai trộn 2 VoiceClonePrompt A và B theo tỷ lệ ratio_a (0.1 đến 0.9) với cân bằng độ dài token
    theo đúng tỷ trọng (tránh tình trạng 1 giọng dài hơn đè bẹp giọng còn lại):
    - Cắt/cân bằng phần đuôi theo ngân sách token tổng <= 380 frames (~15s) dựa theo tỷ lệ A/B.
    - Giữ nguyên câu thoại đồng bộ cho từng giọng để tránh lệch alignment.
    """
    import torch
    from omnivoice.models.config import VoiceClonePrompt

    ratio_a = max(0.1, min(0.9, float(ratio_a)))
    tok_a = p_a.ref_audio_tokens
    tok_b = p_b.ref_audio_tokens
    txt_a = (getattr(p_a, "ref_text", "") or "").strip()
    txt_b = (getattr(p_b, "ref_text", "") or "").strip()

    # Cân bằng độ dài đại diện giữa 2 giọng theo đúng tỷ lệ ratio_a (khi có thể lặp nhẹ giọng ưu thế)
    len_a = int(tok_a.size(-1))
    len_b = int(tok_b.size(-1))

    if ratio_a >= 0.65:
        if (len_b + 2 * len_a) <= 450:
            token_parts = [tok_b, tok_a, tok_a]
            text_parts = [p for p in (txt_b, txt_a, txt_a) if p]
        else:
            token_parts = [tok_b, tok_a]
            text_parts = [p for p in (txt_b, txt_a) if p]
    elif ratio_a <= 0.35:
        if (len_a + 2 * len_b) <= 450:
            token_parts = [tok_a, tok_b, tok_b]
            text_parts = [p for p in (txt_a, txt_b, txt_b) if p]
        else:
            token_parts = [tok_a, tok_b]
            text_parts = [p for p in (txt_a, txt_b) if p]
    else:
        # Vùng cân bằng (36% - 64%): xen kẽ A -> B -> A (hoặc B -> A) sao cho tổng <= 450 tokens
        # để cả 2 chất giọng cùng góp mặt gần vùng sinh mới (phá thế độc tôn recency bias)
        if ratio_a >= 0.5:
            if (2 * len_a + len_b) <= 450 and len_a <= len_b * 1.4:
                token_parts = [tok_a, tok_b, tok_a]
                text_parts = [p for p in (txt_a, txt_b, txt_a) if p]
            else:
                token_parts = [tok_b, tok_a]
                text_parts = [p for p in (txt_b, txt_a) if p]
        else:
            if (2 * len_b + len_a) <= 450 and len_b <= len_a * 1.4:
                token_parts = [tok_b, tok_a, tok_b]
                text_parts = [p for p in (txt_b, txt_a, txt_b) if p]
            else:
                token_parts = [tok_a, tok_b]
                text_parts = [p for p in (txt_a, txt_b) if p]

    tokens = torch.cat(token_parts, dim=-1)
    merged_text = " ".join(text_parts).strip() or "Xin chào"

    rms_a = getattr(p_a, "ref_rms", 0.1)
    rms_b = getattr(p_b, "ref_rms", 0.1)
    merged_rms = float(ratio_a * rms_a + (1.0 - ratio_a) * rms_b)

    return VoiceClonePrompt(
        ref_audio_tokens=tokens,
        ref_text=merged_text,
        ref_rms=merged_rms
    )


def detect_text_language(text: str) -> str:
    """
    Tự động phát hiện ngôn ngữ cốt lõi (Tiếng Việt / Tiếng Anh) từ văn bản:
    - vi: Tiếng Việt (có dấu thanh âm tiếng Việt hoặc ký tự đ)
    - en: Tiếng Anh (ký tự Latinh không dấu)
    """
    if not text or not isinstance(text, str):
        return "vi"
    t = text.strip()
    if not t:
        return "vi"
    vi_pattern = r'[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]'
    if re.search(vi_pattern, t):
        return "vi"
    return "en"


_VOICE_LANG_CACHE = {}
_VOICE_PROMPT_CACHE = {}  # pt_path -> (mtime, prompt_obj)

def load_voice_prompt_cached(pt_path: str):
    """
    Safely and quickly loads a VoiceClonePrompt from a .pt file with in-memory caching.
    Ensures sys.modules stub is active so unpickling takes < 1ms without loading transformers.
    """
    if not pt_path or not os.path.exists(pt_path):
        return None
    try:
        mtime = os.path.getmtime(pt_path)
        if pt_path in _VOICE_PROMPT_CACHE:
            cached_mtime, cached_obj = _VOICE_PROMPT_CACHE[pt_path]
            if cached_mtime == mtime:
                return cached_obj

        # Ensure stub is registered in sys.modules
        from omnivoice.models.config import VoiceClonePrompt
        import torch
        prompt = torch.load(pt_path, map_location="cpu", weights_only=False)
        _VOICE_PROMPT_CACHE[pt_path] = (mtime, prompt)
        return prompt
    except Exception as e:
        logging.debug(f"Failed to load voice prompt from {pt_path}: {e}")
        return None

def detect_voice_language(voice_name: str, voices_dir: str = None) -> tuple:
    """
    Nhận diện ngôn ngữ gốc của voice profile (Tiếng Việt / Tiếng Anh).
    Trả về: (lang_code, lang_display_label), ví dụ: ("vi", "🇻🇳 Tiếng Việt").
    """
    if not voice_name:
        return ("vi", "🇻🇳 Tiếng Việt")
    if voice_name in _VOICE_LANG_CACHE:
        return _VOICE_LANG_CACHE[voice_name]
    if voices_dir is None:
        voices_dir = os.path.join("user_data", "omnivoice", "voices")

    LANG_DISPLAY = {
        "vi": "🇻🇳 Tiếng Việt",
        "en": "🇬🇧 Tiếng Anh",
    }
    detected_code = None

    # Tier 1: Kiểm tra Sidecar JSON
    json_path = os.path.join(voices_dir, f"{voice_name}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                code = meta.get("target_language") or meta.get("language")
                if code:
                    c_low = str(code).lower()
                    if "anh" in c_low or "en" in c_low:
                        detected_code = "en"
                    elif "viet" in c_low or "vi" in c_low:
                        detected_code = "vi"
        except Exception:
            pass

    # Tier 2: Đọc trực tiếp prompt.ref_text từ file .pt
    if not detected_code:
        pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
        p = load_voice_prompt_cached(pt_path)
        if p is not None:
            ref_txt = getattr(p, "ref_text", "")
            if ref_txt:
                detected_code = detect_text_language(ref_txt)

    # Tier 3: Nhận diện từ tên file (Fallback)
    if not detected_code:
        nm = voice_name.lower()
        if any(k in nm for k in ["anh", "eng", "english", "global", "us", "uk"]):
            detected_code = "en"
        else:
            detected_code = "vi"

    detected_code = detected_code if detected_code in ("vi", "en") else "vi"
    display = LANG_DISPLAY[detected_code]
    _VOICE_LANG_CACHE[voice_name] = (detected_code, display)
    return (detected_code, display)


MIX_LANGUAGE_PRESETS = {
    "vi": [
        ("🎙️ BLV Tin Nóng Bóng Đá (Chuẩn 12-15s có cao trào)", "Không thể tin nổi! Ngay tại phút bù giờ cuối cùng, cú sút sấm sét vào góc cao khung thành đã xoay chuyển hoàn toàn cục diện bảng xếp hạng đêm nay!"),
        ("⚽ Thể thao / Bản tin Bóng đá (Sôi động)", "Trận cầu tâm điểm đêm nay đã diễn ra vô cùng kịch tính với những pha bứt tốc ngoạn mục và bàn thắng quyết định ở phút cuối cùng."),
        ("📰 Tin tức / Thời sự (Rõ ràng & Dứt khoát)", "Bản tin hôm nay cập nhật những diễn biến mới nhất cùng các phân tích chuyên sâu và số liệu đáng chú ý trên toàn cầu."),
        ("🌸 Triết lý / Đời sống", "Cuộc đời như một dòng sông, tĩnh lặng trôi qua từng năm tháng, chỉ có tâm an mới thấy lòng nhẹ nhàng."),
        ("📖 Audiobook / Kể chuyện", "Đêm đã về khuya, ánh trăng nghiêng bóng qua song cửa, sương mờ buông phủ khắp lối đi nhỏ."),
    ],
    "en": [
        ("⚽ Football / Sports News", "What an unbelievable finish at the Emirates! A thunderous late strike into the top corner has completely reshaped the Premier League title race tonight."),
        ("📰 News / Documentary", "Science and human curiosity continue to reshape our understanding of the universe and our place within it."),
        ("📖 Audiobook Narration", "The midnight rain fell softly against the windowpane, bringing a quiet stillness to the ancient library."),
        ("🌸 Philosophical Wisdom", "Every journey begins with a single step, and true wisdom comes from quiet reflection and inner peace."),
    ],
}

# ==============================================================================
# VOICE DESIGN PRESETS (100% Độc Quyền — 0% Liên Quan Giọng Gốc)
# ==============================================================================
VOICE_DESIGN_PRESETS = [
    {
        "id": "blv_north_deep",
        "label": "🎙️ BLV Bóng Đá Nam Miền Bắc (Trầm dày, chững chạc)",
        "lang": "vi",
        "gender": "male",
        "age": "middle-aged",
        "pitch": "low pitch",
        "accent": "northern vietnamese accent",
        "style": "",
        "name_hint": "ai_blv_nam_bac_tram",
    },
    {
        "id": "mc_north_energetic",
        "label": "🔥 MC Tin Nóng Trẻ Sắc Nét (Nam Miền Bắc)",
        "lang": "vi",
        "gender": "male",
        "age": "young adult",
        "pitch": "moderate pitch",
        "accent": "northern vietnamese accent",
        "style": "",
        "name_hint": "ai_mc_tin_nong_bac",
    },
    {
        "id": "doc_deep_warm",
        "label": "☕ Giọng Kể Chuyện / Documentary Trầm Sâu",
        "lang": "vi",
        "gender": "male",
        "age": "middle-aged",
        "pitch": "very low pitch",
        "accent": "northern vietnamese accent",
        "style": "",
        "name_hint": "ai_doc_tram_sau",
    },
    {
        "id": "mc_south_warm",
        "label": "🌴 MC Nam Miền Nam Gần Gũi, Tự Nhiên",
        "lang": "vi",
        "gender": "male",
        "age": "young adult",
        "pitch": "moderate pitch",
        "accent": "southern vietnamese accent",
        "style": "",
        "name_hint": "ai_mc_nam_bo",
    },
    {
        "id": "anchor_female_north",
        "label": "👩 Phát Thanh Viên Nữ Miền Bắc Sắc Nét",
        "lang": "vi",
        "gender": "female",
        "age": "young adult",
        "pitch": "moderate pitch",
        "accent": "northern vietnamese accent",
        "style": "",
        "name_hint": "ai_ptv_nu_bac",
    },
    {
        "id": "en_us_pro",
        "label": "🌍 MC Tiếng Anh Mỹ Chuyên Nghiệp (Nam Trầm)",
        "lang": "en",
        "gender": "male",
        "age": "middle-aged",
        "pitch": "low pitch",
        "accent": "american accent",
        "style": "",
        "name_hint": "ai_en_us_anchor",
    },
]

# ==============================================================================
# MIX VOICE 1-CLICK PRESETS (Neural Re-Synthesis + Studio Mastering)
# ==============================================================================
MIX_VOICE_PRESETS = [
    {
        "id": "anonymize_pro",
        "label": "🎭 Ẩn Danh Toàn Diện (Đổi người khác hẳn · Neural Re-Synth)",
        "mode": "morph",
        "pitch": -2.4,
        "formant": 0.90,
        "speed": 1.0,
        "ratio": 50,
        "neural_resynth": True,
        "studio_mastering": True,
        "suffix": "_anon",
    },
    {
        "id": "blv_broadcast_deep",
        "label": "🎙️ BLV Trầm Dày Đài Truyền Hình (Ấm & Sang giọng)",
        "mode": "morph",
        "pitch": -1.8,
        "formant": 0.92,
        "speed": 1.0,
        "ratio": 50,
        "neural_resynth": True,
        "studio_mastering": True,
        "suffix": "_blv_deep",
    },
    {
        "id": "breaking_news_bright",
        "label": "⚡ Tin Nóng Trẻ Sắc Nét (Tươi & Nảy nhịp)",
        "mode": "morph",
        "pitch": 1.6,
        "formant": 1.07,
        "speed": 1.05,
        "ratio": 50,
        "neural_resynth": True,
        "studio_mastering": True,
        "suffix": "_bright",
    },
    {
        "id": "story_warm",
        "label": "📻 Kể Chuyện Trầm Ấm / Documentary",
        "mode": "morph",
        "pitch": -2.0,
        "formant": 0.93,
        "speed": 0.95,
        "ratio": 50,
        "neural_resynth": True,
        "studio_mastering": True,
        "suffix": "_warm",
    },
    {
        "id": "hybrid_50_50",
        "label": "🧪 Lai Trộn Cân Bằng 50/50 Độc Quyền (2 Giọng + Re-Synth)",
        "mode": "blend",
        "pitch": -1.0,
        "formant": 0.95,
        "speed": 1.0,
        "ratio": 50,
        "neural_resynth": True,
        "studio_mastering": True,
        "suffix": "_hybrid",
    },
]
