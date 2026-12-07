#!/usr/bin/env python3
"""
OmniVoice Core Engine Interface for MCP (Model Context Protocol).
Provides headless, robust APIs for Voice Management, Morphing, and Speech Synthesis.
"""

import os
import sys
import re
import json
import time
import tempfile
import logging
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import soundfile as sf


class _LazyTorchProxy:
    def __getattr__(self, name):
        import torch as _real_torch
        globals()["torch"] = _real_torch
        return getattr(_real_torch, name)


class _LazyTafProxy:
    def __getattr__(self, name):
        import torchaudio.functional as _real_taf
        globals()["taf"] = _real_taf
        return getattr(_real_taf, name)


torch = _LazyTorchProxy()
taf = _LazyTafProxy()

# Ensure project root is in sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import types
from dataclasses import dataclass

try:
    from omnivoice.models.config import VoiceClonePrompt, OmniVoiceGenerationConfig
except (ImportError, AttributeError):
    try:
        from omnivoice.models.omnivoice import VoiceClonePrompt, OmniVoiceGenerationConfig
    except (ImportError, AttributeError):
        @dataclass
        class VoiceClonePrompt:
            ref_audio_tokens: Any
            ref_text: str
            ref_rms: float = 0.1
        VoiceClonePrompt.__module__ = 'omnivoice.models.omnivoice'

        @dataclass
        class OmniVoiceGenerationConfig:
            num_step: int = 26
            guidance_scale: float = 2.0
            t_shift: float = 0.1
            layer_penalty_factor: float = 5.0
            position_temperature: float = 5.0
            class_temperature: float = 0.0
            denoise: bool = True
            preprocess_prompt: bool = True
            postprocess_output: bool = True
            audio_chunk_duration: float = 15.0
            audio_chunk_threshold: float = 30.0
        OmniVoiceGenerationConfig.__module__ = 'omnivoice.models.omnivoice'

import omnivoice
import omnivoice.models

if 'omnivoice.models.omnivoice' not in sys.modules:
    _stub_mod = types.ModuleType('omnivoice.models.omnivoice')
    _stub_mod.VoiceClonePrompt = VoiceClonePrompt
    _stub_mod.OmniVoiceGenerationConfig = OmniVoiceGenerationConfig
    sys.modules['omnivoice.models.omnivoice'] = _stub_mod
    omnivoice.models.omnivoice = _stub_mod
else:
    _stub_mod = sys.modules['omnivoice.models.omnivoice']
    if not hasattr(_stub_mod, 'VoiceClonePrompt'):
        setattr(_stub_mod, 'VoiceClonePrompt', VoiceClonePrompt)
    if not hasattr(_stub_mod, 'OmniVoiceGenerationConfig'):
        setattr(_stub_mod, 'OmniVoiceGenerationConfig', OmniVoiceGenerationConfig)

from omnivoice.utils.colab_client import ColabClient
from omnivoice.mcp.audio_pcm import to_pcm16
from omnivoice.utils.studio_constants import STUDIO_EMOTION_MAP
from omnivoice.utils.voice_utils import EMOTION_INSTRUCT_MAP, sanitize_instruct_input, blend_prompts


def resolve_emotion_to_instruct(emotion: str) -> str:
    """Ánh xạ từ khóa hoặc tên cảm xúc (Việt/Anh) sang instruct hợp lệ của OmniVoice."""
    if not emotion or not isinstance(emotion, str):
        return ""
    em = emotion.strip().lower()
    # 1. Tra cứu theo key hoặc name trong EMOTION_INSTRUCT_MAP
    for k, v in EMOTION_INSTRUCT_MAP.items():
        if em == k.lower() or em in v.get("name", "").lower():
            return v.get("instruct", "")
    # 2. Tra cứu trong STUDIO_EMOTION_MAP
    for k, v in STUDIO_EMOTION_MAP.items():
        if em == k.lower() or em in k.lower():
            return v
    # 3. Fallback: sanitize instruct
    return sanitize_instruct_input(emotion)


# ==============================================================================
# 1. PATHS & CONFIGURATION HELPERS
# ==============================================================================

def get_base_dir() -> str:
    return BASE_DIR

def get_user_data_dir() -> str:
    p = os.path.join(BASE_DIR, "user_data", "omnivoice")
    os.makedirs(p, exist_ok=True)
    return p

def get_voices_dir() -> str:
    p = os.path.join(get_user_data_dir(), "voices")
    os.makedirs(p, exist_ok=True)
    return p

def get_outputs_dir() -> str:
    p = os.path.join(get_user_data_dir(), "outputs")
    os.makedirs(p, exist_ok=True)
    return p

def get_previews_dir() -> str:
    p = os.path.join(get_user_data_dir(), "previews")
    os.makedirs(p, exist_ok=True)
    return p

def get_config_path() -> str:
    return os.path.join(get_user_data_dir(), "config.json")

def load_config() -> dict:
    cfg_p = get_config_path()
    if os.path.exists(cfg_p):
        try:
            with open(cfg_p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.warning(f"Failed to read config.json: {e}")
    return {"default_steps": 26, "colab_url": ""}

def save_config(cfg: dict):
    cfg_p = get_config_path()
    try:
        with open(cfg_p, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logging.error(f"Failed to write config.json: {e}")

def get_colab_client(override_url: str = "") -> ColabClient:
    if override_url and override_url.strip():
        return ColabClient(override_url.strip())
    cfg = load_config()
    url = cfg.get("colab_url", "").strip()
    return ColabClient(url)


# ==============================================================================
# 2. LANGUAGE DETECTION & ACOUSTIC DSP
# ==============================================================================

def detect_text_language(text: str) -> str:
    """Detect core language code (vi / en) from text."""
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

def detect_voice_language(voice_name: str) -> Tuple[str, str]:
    """Detect language of a voice profile (vi / en)."""
    if not voice_name:
        return ("vi", "🇻🇳 Tiếng Việt")
    if voice_name in _VOICE_LANG_CACHE:
        return _VOICE_LANG_CACHE[voice_name]

    voices_dir = get_voices_dir()
    LANG_DISPLAY = {
        "vi": "🇻🇳 Tiếng Việt",
        "en": "🇬🇧 Tiếng Anh",
    }
    detected_code = None

    # Tier 1: Check Sidecar JSON
    json_path = os.path.join(voices_dir, f"{voice_name}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                code = meta.get("target_language") or meta.get("language")
                if code:
                    c_low = str(code).lower()
                    if any(k in c_low for k in ["anh", "en"]):
                        detected_code = "en"
                    elif any(k in c_low for k in ["viet", "vi"]):
                        detected_code = "vi"
        except Exception:
            pass

    # Tier 2: Read prompt.ref_text from .pt
    if not detected_code:
        pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
        if os.path.exists(pt_path):
            try:
                import torch
                p = torch.load(pt_path, map_location="cpu", weights_only=False)
                ref_txt = getattr(p, "ref_text", "")
                if ref_txt:
                    detected_code = detect_text_language(ref_txt)
            except Exception:
                pass

    # Tier 3: Heuristic on voice name
    if not detected_code:
        nm = voice_name.lower()
        if any(k in nm for k in ["anh", "eng", "english", "global", "us", "uk"]):
            detected_code = "en"
        else:
            detected_code = "vi"

    detected_code = detected_code if detected_code in ("vi", "en") else "vi"
    disp = LANG_DISPLAY[detected_code]
    _VOICE_LANG_CACHE[voice_name] = (detected_code, disp)
    return (detected_code, disp)


DEFAULT_CALIBRATION_PRESETS = {
    "vi": "Trí tuệ nhân tạo G-OmniVoice tái tạo giọng nói tiếng Việt tự nhiên, sắc nét và giữ trọn vẹn cảm xúc của người nói gốc.",
    "en": "Every journey begins with a single step, and true wisdom comes from quiet reflection and inner peace."
}

def morph_audio(waveform_np: np.ndarray, sr: int, pitch_steps: float = 0.0, formant_ratio: float = 1.0) -> np.ndarray:
    """Acoustic Morphing (DSP Formant shift + Torchaudio Pitch shift)."""
    if abs(pitch_steps) < 0.05 and abs(formant_ratio - 1.0) < 0.01:
        return waveform_np

    import torch
    import torchaudio.functional as taf

    if waveform_np.dtype == np.int16:
        tensor = torch.from_numpy(waveform_np.astype(np.float32) / 32767.0)
    else:
        tensor = torch.from_numpy(waveform_np.astype(np.float32))

    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)

    # 1. Formant Shift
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

    # 2. Pitch Shift
    if abs(pitch_steps) > 0.05:
        tensor = taf.pitch_shift(tensor, sr, n_steps=pitch_steps)

    out_np = tensor.squeeze().numpy()
    out_np = np.clip(out_np, -1.0, 1.0)
    return (out_np * 32767).astype(np.int16)


# ==============================================================================
# 3. CORE API IMPLEMENTATIONS (MCP TOOLS)
# ==============================================================================

def api_list_voices(language_code: Optional[str] = None) -> dict:
    """Liệt kê tất cả các voice profile trong hệ thống kèm ngôn ngữ, dung lượng, preview audio và metadata."""
    voices_dir = get_voices_dir()
    previews_dir = get_previews_dir()
    pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
    try:
        pt_files.sort(key=lambda f: os.path.getmtime(os.path.join(voices_dir, f)), reverse=True)
    except Exception:
        pass

    voices = []
    for f in pt_files:
        name = os.path.splitext(f)[0]
        code, disp = detect_voice_language(name)
        if language_code and language_code.lower() != "all" and code.lower() != language_code.lower():
            continue

        pt_path = os.path.join(voices_dir, f)
        meta_path = os.path.join(voices_dir, f"{name}.json")
        meta = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as jf:
                    meta = json.load(jf)
            except Exception:
                pass

        audio_path = None
        for p in [
            os.path.join(previews_dir, f"{name}.wav"),
            os.path.join(previews_dir, f"{name}.mp3"),
            os.path.join(voices_dir, f"{name}.wav"),
            os.path.join(voices_dir, f"{name}.mp3"),
        ]:
            if os.path.exists(p):
                audio_path = p
                break

        file_size_kb = round(os.path.getsize(pt_path) / 1024, 1) if os.path.exists(pt_path) else 0.0

        voices.append({
            "voice_name": name,
            "language_code": code,
            "language_display": disp,
            "file_size_kb": file_size_kb,
            "audio_path": audio_path,
            "ref_text": meta.get("ref_text", ""),
            "created_at": meta.get("created_at", ""),
            "mix_mode": meta.get("mix_mode", "standard"),
            "instruct": meta.get("instruct", ""),
            "studio_mastering": meta.get("studio_mastering", False)
        })

    return {
        "status": "success",
        "total_voices": len(voices),
        "voices": voices
    }

def api_get_voice_info(voice_name: str) -> dict:
    """Lấy thông tin chi tiết của một voice profile."""
    voices_dir = get_voices_dir()
    pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
    if not os.path.exists(pt_path):
        return {"status": "error", "message": f"Voice profile '{voice_name}' không tồn tại."}

    meta_path = os.path.join(voices_dir, f"{voice_name}.json")
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as jf:
                meta = json.load(jf)
        except Exception:
            pass

    ref_text = ""
    ref_rms = 0.0
    token_shape = []
    try:
        import torch
        p = torch.load(pt_path, map_location="cpu", weights_only=False)
        ref_text = getattr(p, "ref_text", "")
        ref_rms = getattr(p, "ref_rms", 0.0)
        tokens = getattr(p, "ref_audio_tokens", None)
        if tokens is not None:
            token_shape = list(tokens.shape)
    except Exception as e:
        return {"status": "error", "message": f"Không thể đọc file .pt: {e}"}

    lang_code, lang_disp = detect_voice_language(voice_name)

    return {
        "status": "success",
        "voice_name": voice_name,
        "language_code": lang_code,
        "language_display": lang_disp,
        "ref_text": ref_text,
        "ref_rms": ref_rms,
        "token_shape": token_shape,
        "metadata": meta
    }

def api_delete_voice(voice_name: str) -> dict:
    """Xóa hoàn toàn một voice profile (.pt, .json, .wav preview) khỏi Thư Viện Giọng Nói."""
    voice_name = voice_name.strip()
    if not voice_name:
        return {"status": "error", "message": "Tên giọng không được để trống."}

    voices_dir = get_voices_dir()
    previews_dir = get_previews_dir()

    deleted_files = []
    for ext in [".pt", ".json", ".wav", ".mp3"]:
        vp = os.path.join(voices_dir, f"{voice_name}{ext}")
        if os.path.exists(vp):
            try:
                os.remove(vp)
                deleted_files.append(vp)
            except Exception as e:
                logging.warning(f"Failed to delete {vp}: {e}")
        pp = os.path.join(previews_dir, f"{voice_name}{ext}")
        if os.path.exists(pp):
            try:
                os.remove(pp)
                deleted_files.append(pp)
            except Exception:
                pass

    _VOICE_LANG_CACHE.pop(voice_name, None)

    if not deleted_files:
        return {"status": "error", "message": f"Voice profile '{voice_name}' không tồn tại hoặc đã bị xóa trước đó."}

    return {
        "status": "success",
        "voice_name": voice_name,
        "deleted_files_count": len(deleted_files),
        "message": f"Đã xóa hoàn toàn giọng '{voice_name}' và các file đính kèm ({len(deleted_files)} files)."
    }

def api_rename_voice(old_name: str, new_name: str) -> dict:
    """Đổi tên an toàn một profile giọng, đồng bộ file .pt, .json và file âm thanh xem trước."""
    old_name = old_name.strip()
    new_name = new_name.strip()
    if not old_name:
        return {"status": "error", "message": "Tên giọng cũ không được để trống."}
    if not new_name:
        return {"status": "error", "message": "Tên giọng mới không được để trống."}
    if old_name == new_name:
        return {"status": "success", "old_name": old_name, "new_name": new_name, "message": "Tên mới trùng tên cũ, không có thay đổi."}

    if re.search(r'[\\/:*?"<>|]', new_name):
        return {"status": "error", "message": "Tên giọng mới chứa ký tự đặc biệt không hợp lệ."}

    voices_dir = get_voices_dir()
    previews_dir = get_previews_dir()

    old_pt = os.path.join(voices_dir, f"{old_name}.pt")
    if not os.path.exists(old_pt):
        return {"status": "error", "message": f"Voice '{old_name}' không tồn tại."}

    target_pt = os.path.join(voices_dir, f"{new_name}.pt")
    if os.path.exists(target_pt):
        return {"status": "error", "message": f"Voice '{new_name}' đã tồn tại trong thư viện."}

    renamed = []
    for ext in [".pt", ".json", ".wav", ".mp3"]:
        o = os.path.join(voices_dir, f"{old_name}{ext}")
        n = os.path.join(voices_dir, f"{new_name}{ext}")
        if os.path.exists(o):
            try:
                os.rename(o, n)
                renamed.append(ext)
            except Exception as e:
                return {"status": "error", "message": f"Lỗi đổi tên file {ext}: {e}"}

        po = os.path.join(previews_dir, f"{old_name}{ext}")
        pn = os.path.join(previews_dir, f"{new_name}{ext}")
        if os.path.exists(po):
            try:
                os.rename(po, pn)
            except Exception:
                pass

    json_path = os.path.join(voices_dir, f"{new_name}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["voice_name"] = new_name
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    _VOICE_LANG_CACHE.pop(old_name, None)
    return {
        "status": "success",
        "old_name": old_name,
        "new_name": new_name,
        "renamed_extensions": renamed,
        "message": f"Đã đổi tên thành công từ '{old_name}' sang '{new_name}'."
    }

def api_export_voices_zip(voice_names: Optional[List[str]] = None, output_zip_path: Optional[str] = None) -> dict:
    """Đóng gói xuất khẩu danh sách giọng thành file sao lưu .zip chuẩn (gồm .pt, .json và .wav)."""
    import zipfile
    voices_dir = get_voices_dir()
    previews_dir = get_previews_dir()
    outputs_dir = get_outputs_dir()

    if not voice_names:
        pt_files = [f[:-3] for f in os.listdir(voices_dir) if f.endswith(".pt")]
        voice_names = pt_files

    if not voice_names:
        return {"status": "error", "message": "Thư viện giọng nói đang rỗng, không có giọng để xuất."}

    if not output_zip_path or not output_zip_path.strip():
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_zip_path = os.path.join(outputs_dir, f"voice_library_backup_{ts}.zip")

    os.makedirs(os.path.dirname(os.path.abspath(output_zip_path)), exist_ok=True)

    exported_count = 0
    try:
        with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for v in voice_names:
                v = v.strip()
                pt = os.path.join(voices_dir, f"{v}.pt")
                if os.path.exists(pt):
                    zf.write(pt, arcname=f"{v}.pt")
                    exported_count += 1
                js = os.path.join(voices_dir, f"{v}.json")
                if os.path.exists(js):
                    zf.write(js, arcname=f"{v}.json")
                for p in [os.path.join(previews_dir, f"{v}.wav"), os.path.join(voices_dir, f"{v}.wav")]:
                    if os.path.exists(p):
                        zf.write(p, arcname=f"{v}.wav")
                        break
        return {
            "status": "success",
            "exported_count": exported_count,
            "output_zip_path": output_zip_path,
            "message": f"Đã xuất thành công {exported_count} profile giọng vào file zip: {output_zip_path}"
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi đóng gói file zip: {e}"}

def api_import_voices(file_path: str) -> dict:
    """
    Nhập (import) profile giọng từ file .zip sao lưu hoặc file vector .pt vào Thư Viện Giọng Nói.
    Tự động giải nén file vector .pt, file sidecar metadata .json và file âm thanh xem trước .wav.
    """
    import zipfile
    import shutil

    if not file_path or not os.path.exists(file_path):
        return {"status": "error", "message": f"File nguồn không tồn tại: '{file_path}'"}

    voices_dir = get_voices_dir()
    os.makedirs(voices_dir, exist_ok=True)
    imported_voices = []

    if file_path.lower().endswith(".zip"):
        try:
            count = 0
            with zipfile.ZipFile(file_path, "r") as zf:
                for name in zf.namelist():
                    lower_name = name.lower()
                    if lower_name.endswith(".pt") or lower_name.endswith(".json") or lower_name.endswith(".wav"):
                        base_name = os.path.basename(name)
                        if base_name:
                            zf.extract(name, voices_dir)
                            if name != base_name:
                                extracted = os.path.join(voices_dir, name)
                                target = os.path.join(voices_dir, base_name)
                                shutil.move(extracted, target)
                            if base_name.endswith(".pt"):
                                v_name = base_name[:-3]
                                imported_voices.append(v_name)
                                count += 1
            return {
                "status": "success",
                "imported_count": count,
                "imported_voices": imported_voices,
                "message": f"Đã nhập thành công {count} profile giọng từ file zip."
            }
        except Exception as e:
            return {"status": "error", "message": f"Lỗi giải nén zip: {e}"}

    elif file_path.lower().endswith(".pt"):
        try:
            base_name = os.path.basename(file_path)
            target_pt = os.path.join(voices_dir, base_name)
            shutil.copy2(file_path, target_pt)
            v_name = base_name[:-3]
            src_json = os.path.splitext(file_path)[0] + ".json"
            if os.path.exists(src_json):
                shutil.copy2(src_json, os.path.join(voices_dir, f"{v_name}.json"))
            src_wav = os.path.splitext(file_path)[0] + ".wav"
            if os.path.exists(src_wav):
                shutil.copy2(src_wav, os.path.join(voices_dir, f"{v_name}.wav"))
            imported_voices.append(v_name)
            return {
                "status": "success",
                "imported_count": 1,
                "imported_voices": imported_voices,
                "message": f"Đã nhập thành công profile giọng '{v_name}'."
            }
        except Exception as e:
            return {"status": "error", "message": f"Lỗi sao chép file .pt: {e}"}

    return {"status": "error", "message": "Chỉ hỗ trợ file .pt hoặc file gói nén .zip."}

def api_create_voice_standard(
    voice_name: str,
    audio_file_path: str,
    ref_text: str = "",
    auto_transcribe: bool = True,
    smart_trim: bool = True,
    denoise: bool = True,
    rms_normalize: bool = True,
    studio_mastering: bool = True,
    colab_url: str = ""
) -> dict:
    """Trích xuất vector profile giọng mẫu chuẩn từ file audio tham chiếu."""
    if not os.path.exists(audio_file_path):
        return {"status": "error", "message": f"Không tìm thấy file audio: {audio_file_path}"}

    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa được kết nối. Vui lòng thiết lập colab_url qua tool set_colab_url."}

    voices_dir = get_voices_dir()
    out_pt = os.path.join(voices_dir, f"{voice_name}.pt")
    out_json = os.path.join(voices_dir, f"{voice_name}.json")

    try:
        # Nếu chưa có ref_text và auto_transcribe bật
        final_text = ref_text.strip()
        if not final_text and auto_transcribe:
            prep_res = client.smart_prepare_voice(
                audio_file_path,
                ref_text="",
                auto_transcribe=True,
                smart_trim=smart_trim,
                smart_trim_head=smart_trim,
                smart_trim_tail=smart_trim,
                normalize_rms=rms_normalize,
                studio_mastering=studio_mastering
            )
            final_text = prep_res.get("ref_text", "").strip()

        if not final_text:
            return {"status": "error", "message": "Không thể trích xuất văn bản tham chiếu. Vui lòng cung cấp ref_text."}

        name, prompt = client.create_voice(
            ref_audio_path=audio_file_path,
            ref_text=final_text,
            voice_name=voice_name,
            smart_trim=smart_trim,
            smart_trim_head=smart_trim,
            smart_trim_tail=smart_trim,
            normalize_rms=rms_normalize,
            studio_mastering=studio_mastering
        )

        import torch
        torch.save(prompt, out_pt)

        lang_code = detect_text_language(final_text)
        meta = {
            "voice_name": voice_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "studio_mastering": bool(studio_mastering),
            "denoise": bool(denoise),
            "language": lang_code,
            "ref_text": final_text
        }
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, indent=2, ensure_ascii=False)

        # Clear memory cache for language
        _VOICE_LANG_CACHE.pop(voice_name, None)

        return {
            "status": "success",
            "message": f"Đã tạo thành công Voice Profile: '{voice_name}'",
            "voice_name": voice_name,
            "voice_path": out_pt,
            "detected_language": lang_code,
            "ref_text": final_text
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi tạo voice profile: {str(e)}"}

def api_cross_lingual_clone(
    new_voice_name: str,
    source_voice_name: str,
    target_language: str,
    calibration_text: str = "",
    speed: float = 1.0,
    guidance_scale: float = 2.0,
    denoise: bool = True,
    colab_url: str = ""
) -> dict:
    """Chuyển thể voice gốc sang ngôn ngữ khác (Cross-lingual Voice Cloning)."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa được kết nối. Vui lòng cập nhật link qua set_colab_url."}

    voices_dir = get_voices_dir()
    src_pt = os.path.join(voices_dir, f"{source_voice_name}.pt")
    if not os.path.exists(src_pt):
        return {"status": "error", "message": f"Không tìm thấy voice gốc: '{source_voice_name}'."}

    calib = calibration_text.strip()
    if not calib:
        t_low = target_language.lower()
        if "nhat" in t_low or "ja" in t_low: calib = DEFAULT_CALIBRATION_PRESETS["ja"]
        elif "han" in t_low or "ko" in t_low: calib = DEFAULT_CALIBRATION_PRESETS["ko"]
        elif "trung" in t_low or "zh" in t_low: calib = DEFAULT_CALIBRATION_PRESETS["zh"]
        elif "anh" in t_low or "en" in t_low: calib = DEFAULT_CALIBRATION_PRESETS["en"]
        else: calib = DEFAULT_CALIBRATION_PRESETS["vi"]

    try:
        import torch
        prompt_src = torch.load(src_pt, map_location="cpu", weights_only=False)
        gen_config = OmniVoiceGenerationConfig(
            num_step=50,
            guidance_scale=guidance_scale,
            position_temperature=1.0,
            denoise=denoise,
            preprocess_prompt=True
        )
        kwargs = {
            "voice_clone_prompt": prompt_src,
            "generation_config": gen_config,
            "speed": speed,
            "language": target_language if target_language != "Auto" else None
        }

        audio_np, sr = client.generate(calib, **kwargs)
        if len(audio_np.shape) > 1:
            audio_np = audio_np.squeeze()

        raw_wave = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        sf.write(tmp_wav, raw_wave, sr)

        name, new_prompt = client.create_voice(
            ref_audio_path=tmp_wav,
            ref_text=calib,
            voice_name=new_voice_name,
            smart_trim=False,
            normalize_rms=True,
            studio_mastering=False
        )

        out_pt = os.path.join(voices_dir, f"{new_voice_name}.pt")
        out_json = os.path.join(voices_dir, f"{new_voice_name}.json")
        torch.save(new_prompt, out_pt)

        meta = {
            "voice_name": new_voice_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "studio_mastering": True,
            "mix_mode": "cross_lingual",
            "source_voice": source_voice_name,
            "target_language": target_language,
            "ref_text": calib
        }
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, indent=2, ensure_ascii=False)

        _VOICE_LANG_CACHE.pop(new_voice_name, None)
        try: os.remove(tmp_wav)
        except Exception: pass

        return {
            "status": "success",
            "message": f"Đã chuyển thể thành công voice '{source_voice_name}' sang '{target_language}' thành profile '{new_voice_name}'",
            "new_voice_name": new_voice_name,
            "target_language": target_language
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi Cross-lingual: {str(e)}"}

def api_mix_voice_morph(
    new_voice_name: str,
    source_voice_name: str,
    pitch_steps: float = 0.0,
    formant_ratio: float = 1.0,
    instruct: str = "",
    speed: float = 1.0,
    calibration_text: str = "",
    colab_url: str = ""
) -> dict:
    """Biến thể 1 giọng (Mode 1: Voice Morphing) với Pitch, Formant, Instruct."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    voices_dir = get_voices_dir()
    src_pt = os.path.join(voices_dir, f"{source_voice_name}.pt")
    if not os.path.exists(src_pt):
        return {"status": "error", "message": f"Không tìm thấy voice gốc: '{source_voice_name}'."}

    src_lang, _ = detect_voice_language(source_voice_name)
    calib = calibration_text.strip() or DEFAULT_CALIBRATION_PRESETS.get(src_lang, DEFAULT_CALIBRATION_PRESETS["vi"])

    try:
        import torch
        p_src = torch.load(src_pt, map_location="cpu", weights_only=False)
        gen_config = OmniVoiceGenerationConfig(
            num_step=50, guidance_scale=2.0, position_temperature=1.0, denoise=True, preprocess_prompt=True
        )
        kwargs = {
            "voice_clone_prompt": p_src,
            "generation_config": gen_config,
            "speed": speed,
            "language": src_lang
        }
        if instruct and instruct.strip():
            kwargs["instruct"] = resolve_emotion_to_instruct(instruct) if "resolve_emotion_to_instruct" in globals() else instruct.strip()

        audio_np, sr = client.generate(calib, **kwargs)
        if len(audio_np.shape) > 1:
            audio_np = audio_np.squeeze()

        raw_wave = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)
        morphed_wave = morph_audio(raw_wave, sr, pitch_steps=pitch_steps, formant_ratio=formant_ratio)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        sf.write(tmp_wav, morphed_wave, sr)

        name, new_prompt = client.create_voice(
            ref_audio_path=tmp_wav, ref_text=calib, voice_name=new_voice_name,
            smart_trim=False, normalize_rms=True, studio_mastering=False
        )

        out_pt = os.path.join(voices_dir, f"{new_voice_name}.pt")
        out_json = os.path.join(voices_dir, f"{new_voice_name}.json")
        torch.save(new_prompt, out_pt)

        meta = {
            "voice_name": new_voice_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "studio_mastering": True,
            "mix_mode": "morph",
            "source_voice": source_voice_name,
            "pitch_steps": pitch_steps,
            "formant_ratio": formant_ratio,
            "instruct": instruct,
            "language": src_lang,
            "ref_text": calib
        }
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, indent=2, ensure_ascii=False)

        _VOICE_LANG_CACHE.pop(new_voice_name, None)
        try: os.remove(tmp_wav)
        except Exception: pass

        return {
            "status": "success",
            "message": f"Đã tạo thành công biến thể Voice Profile '{new_voice_name}' từ '{source_voice_name}'",
            "new_voice_name": new_voice_name,
            "pitch_steps": pitch_steps,
            "formant_ratio": formant_ratio,
            "language": src_lang
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi Mix Voice Morph: {str(e)}"}

def api_mix_voice_blend(
    new_voice_name: str,
    voice_a_name: str,
    voice_b_name: str,
    blend_ratio: float = 0.5,
    calibration_text: str = "",
    pitch_steps: float = 0.0,
    formant_ratio: float = 1.0,
    speed: float = 1.0,
    colab_url: str = ""
) -> dict:
    """Lai trộn 2 giọng (Mode 2: Voice Fusion) theo tỷ lệ phần trăm."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    voices_dir = get_voices_dir()
    pt_a = os.path.join(voices_dir, f"{voice_a_name}.pt")
    pt_b = os.path.join(voices_dir, f"{voice_b_name}.pt")
    if not os.path.exists(pt_a) or not os.path.exists(pt_b):
        return {"status": "error", "message": f"Không tìm thấy một trong 2 voice gốc: '{voice_a_name}', '{voice_b_name}'."}

    lang_a, _ = detect_voice_language(voice_a_name)
    calib = calibration_text.strip() or DEFAULT_CALIBRATION_PRESETS.get(lang_a, DEFAULT_CALIBRATION_PRESETS["vi"])

    try:
        import torch
        p_a = torch.load(pt_a, map_location="cpu", weights_only=False)
        p_b = torch.load(pt_b, map_location="cpu", weights_only=False)
        blended_prompt = blend_prompts(p_a, p_b, ratio_a=blend_ratio)

        gen_config = OmniVoiceGenerationConfig(
            num_step=50, guidance_scale=2.0, position_temperature=1.0, denoise=True, preprocess_prompt=True
        )
        kwargs = {
            "voice_clone_prompt": blended_prompt,
            "generation_config": gen_config,
            "speed": speed,
            "language": lang_a
        }

        audio_np, sr = client.generate(calib, **kwargs)
        if len(audio_np.shape) > 1:
            audio_np = audio_np.squeeze()

        raw_wave = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)
        morphed_wave = morph_audio(raw_wave, sr, pitch_steps=pitch_steps, formant_ratio=formant_ratio)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        sf.write(tmp_wav, morphed_wave, sr)

        name, new_prompt = client.create_voice(
            ref_audio_path=tmp_wav, ref_text=calib, voice_name=new_voice_name,
            smart_trim=False, normalize_rms=True, studio_mastering=False
        )

        out_pt = os.path.join(voices_dir, f"{new_voice_name}.pt")
        out_json = os.path.join(voices_dir, f"{new_voice_name}.json")
        torch.save(new_prompt, out_pt)

        meta = {
            "voice_name": new_voice_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "studio_mastering": True,
            "mix_mode": "blend",
            "voice_a": voice_a_name,
            "voice_b": voice_b_name,
            "blend_ratio": blend_ratio,
            "language": lang_a,
            "ref_text": calib
        }
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, indent=2, ensure_ascii=False)

        _VOICE_LANG_CACHE.pop(new_voice_name, None)
        try: os.remove(tmp_wav)
        except Exception: pass

        return {
            "status": "success",
            "message": f"Đã lai trộn thành công '{voice_a_name}' ({int(blend_ratio*100)}%) + '{voice_b_name}' ({int((1-blend_ratio)*100)}%) ➔ '{new_voice_name}'",
            "new_voice_name": new_voice_name,
            "blend_ratio": blend_ratio,
            "primary_language": lang_a
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi Mix Voice Blend: {str(e)}"}

def api_synthesize_text(
    text: str,
    voice_name: str,
    output_file_path: str = "",
    speed: float = 1.0,
    instruct: str = "",
    steps: int = 26,
    guidance_scale: float = 2.0,
    language: str = "Auto",
    denoise: bool = True,
    sentence_pause: float = 0.75,
    paragraph_pause: float = 1.05,
    colab_url: str = ""
) -> dict:
    """Tổng hợp âm thanh từ văn bản thuần bằng Colab GPU AI."""
    t_input = text.strip()
    if not t_input:
        return {"status": "error", "message": "Nội dung văn bản (text) không được để trống."}

    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối. Vui lòng thiết lập colab_url qua set_colab_url."}

    voices_dir = get_voices_dir()
    pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
    if not os.path.exists(pt_path):
        return {"status": "error", "message": f"Không tìm thấy voice profile '{voice_name}' trong hệ thống."}

    try:
        prompt = torch.load(pt_path, map_location="cpu", weights_only=False)

        # Quyết định ngôn ngữ
        resolved_lang = None
        if language and language != "Auto":
            resolved_lang = language
        else:
            resolved_lang = detect_text_language(t_input)

        gen_config = OmniVoiceGenerationConfig(
            num_step=steps,
            guidance_scale=guidance_scale,
            denoise=denoise,
            preprocess_prompt=True,
            postprocess_output=True
        )

        kwargs = {
            "voice_clone_prompt": prompt,
            "generation_config": gen_config,
            "speed": speed,
            "language": resolved_lang,
            "sentence_pause": sentence_pause,
            "paragraph_pause": paragraph_pause
        }
        if instruct and instruct.strip():
            kwargs["instruct"] = resolve_emotion_to_instruct(instruct) if "resolve_emotion_to_instruct" in globals() else instruct.strip()

        audio_np, sr = client.generate(t_input, **kwargs)

        final_wave = to_pcm16(audio_np)

        # Output file path
        if not output_file_path or not output_file_path.strip():
            out_dir = get_outputs_dir()
            clean_tag = re.sub(r'[^a-zA-Z0-9_\-]', '_', voice_name)[:15]
            out_path = os.path.join(out_dir, f"mcp_{clean_tag}_{int(time.time())}.wav")
        else:
            out_path = os.path.abspath(output_file_path.strip())
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

        sf.write(out_path, final_wave, sr)
        duration_s = round(len(final_wave) / sr, 2)
        sz_bytes = os.path.getsize(out_path)

        return {
            "status": "success",
            "message": f"Tổng hợp thành công audio ({duration_s}s)",
            "output_file_path": out_path,
            "duration_seconds": duration_s,
            "sample_rate": sr,
            "file_size_bytes": sz_bytes,
            "language_used": resolved_lang,
            "voice_name": voice_name
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi tổng hợp âm thanh: {str(e)}"}

def api_synthesize_srt(
    srt_file_path_or_content: str,
    voice_name: str,
    output_file_path: str = "",
    speed_factor: float = 1.0,
    steps: int = 26,
    language: str = "Auto",
    colab_url: str = ""
) -> dict:
    """Tổng hợp giọng đọc lồng tiếng khớp từng giây theo file phụ đề SRT."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    voices_dir = get_voices_dir()
    pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
    if not os.path.exists(pt_path):
        return {"status": "error", "message": f"Không tìm thấy voice profile '{voice_name}'."}

    # Đọc nội dung SRT
    srt_content = ""
    if os.path.exists(srt_file_path_or_content):
        with open(srt_file_path_or_content, "r", encoding="utf-8", errors="ignore") as f:
            srt_content = f.read()
    else:
        srt_content = srt_file_path_or_content.strip()

    if not srt_content:
        return {"status": "error", "message": "Nội dung SRT không hợp lệ."}

    # Parse SRT blocks directly (compatible with ColabClient.generate_srt_batch)
    blocks = []
    norm_srt = srt_content.replace('\r\n', '\n').replace('\r', '\n')
    for raw_block in norm_srt.strip().split('\n\n'):
        b_lines = [ln.strip() for ln in raw_block.split('\n') if ln.strip()]
        if len(b_lines) >= 3:
            match = re.match(
                r"(\d+):(\d+):(\d+)[,\.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,\.](\d+)",
                b_lines[1],
            )
            if match:
                sh, sm, ss, ms, eh, em, es, ems = map(int, match.groups())
                blocks.append({
                    "start": sh * 3600 + sm * 60 + ss + ms / 1000.0,
                    "end": eh * 3600 + em * 60 + es + ems / 1000.0,
                    "text": " ".join(b_lines[2:]),
                })
    if not blocks:
        return {"status": "error", "message": "Không tìm thấy đoạn phụ đề nào trong nội dung SRT."}

    try:
        prompt = torch.load(pt_path, map_location="cpu", weights_only=False)
        resolved_lang = language if language != "Auto" else None

        gen_config = OmniVoiceGenerationConfig(num_step=steps, preprocess_prompt=True, postprocess_output=True)
        kwargs = {
            "voice_clone_prompt": prompt,
            "generation_config": gen_config,
            "speed": speed_factor,
            "language": resolved_lang
        }

        # Request Colab srt batch
        results = client.generate_srt_batch(blocks, **kwargs)

        # Merge timeline
        sr = 24000
        total_duration = max(b["end"] for b in blocks)
        merged_float = np.zeros(int(total_duration * sr), dtype=np.float32)
        for blk, (aud_arr, aud_sr) in zip(blocks, results):
            if aud_sr:
                sr = aud_sr
            if aud_arr is None or len(aud_arr) == 0:
                continue
            arr = aud_arr.astype(np.float32) / 32768.0 if aud_arr.dtype == np.int16 else np.asarray(aud_arr, dtype=np.float32)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=-1) if arr.shape[-1] <= 2 else np.mean(arr, axis=0)
            st_idx = int(blk["start"] * sr)
            en_idx = st_idx + len(arr)
            if en_idx > len(merged_float):
                merged_float = np.concatenate([merged_float, np.zeros(en_idx - len(merged_float), dtype=np.float32)])
            merged_float[st_idx:en_idx] += arr
        merged_wave = np.clip(merged_float * 32767, -32768, 32767).astype(np.int16)

        if not output_file_path or not output_file_path.strip():
            out_dir = get_outputs_dir()
            out_path = os.path.join(out_dir, f"mcp_srt_{int(time.time())}.wav")
        else:
            out_path = os.path.abspath(output_file_path.strip())
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

        sf.write(out_path, merged_wave, sr)
        duration_s = round(len(merged_wave) / sr, 2)

        return {
            "status": "success",
            "message": f"Tổng hợp hoàn tất audio SRT ({len(blocks)} câu, {duration_s}s)",
            "output_file_path": out_path,
            "total_subtitles": len(blocks),
            "duration_seconds": duration_s
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi tổng hợp SRT: {str(e)}"}

def api_synthesize_dialogue(
    dialogue_script: str,
    speaker_1_voice: str,
    speaker_2_voice: str,
    output_file_path: str = "",
    speaker_pause: float = 0.4,
    steps: int = 26,
    speed: float = 1.0,
    colab_url: str = ""
) -> dict:
    """Tổng hợp hội thoại đối đáp 2 người (Speaker 1 và Speaker 2)."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    voices_dir = get_voices_dir()
    p1 = os.path.join(voices_dir, f"{speaker_1_voice}.pt")
    p2 = os.path.join(voices_dir, f"{speaker_2_voice}.pt")
    if not os.path.exists(p1) or not os.path.exists(p2):
        return {"status": "error", "message": f"Không tìm thấy một trong hai voice: '{speaker_1_voice}', '{speaker_2_voice}'."}

    lines = [line.strip() for line in dialogue_script.strip().splitlines() if line.strip()]
    if not lines:
        return {"status": "error", "message": "Kịch bản hội thoại trống."}

    try:
        prompt_1 = torch.load(p1, map_location="cpu", weights_only=False)
        prompt_2 = torch.load(p2, map_location="cpu", weights_only=False)

        sr = 24000
        pause_samples = int(max(0.1, speaker_pause) * sr)
        pause_arr = np.zeros(pause_samples, dtype=np.int16)

        audio_parts = []
        turn_count = 0

        for line in lines:
            # Parse prefix like '1:' or '2:' or 'A:' or 'B:'
            spk = 1
            content = line
            m = re.match(r'^([12ABab]|Speaker\s*[12]|NV[12])\s*[:\-\.](.+)$', line, re.IGNORECASE)
            if m:
                tag = m.group(1).lower()
                content = m.group(2).strip()
                if "2" in tag or "b" in tag:
                    spk = 2
            elif line.startswith("2:") or line.startswith("B:"):
                spk = 2
                content = line[2:].strip()
            elif line.startswith("1:") or line.startswith("A:"):
                spk = 1
                content = line[2:].strip()

            if not content:
                continue

            active_prompt = prompt_2 if spk == 2 else prompt_1
            gen_config = OmniVoiceGenerationConfig(num_step=steps, preprocess_prompt=True, postprocess_output=True)
            kwargs = {
                "voice_clone_prompt": active_prompt,
                "generation_config": gen_config,
                "speed": speed
            }

            audio_np, cur_sr = client.generate(content, **kwargs)
            if cur_sr: sr = cur_sr

            wave_int16 = to_pcm16(audio_np)
            if audio_parts:
                audio_parts.append(pause_arr)
            audio_parts.append(wave_int16)
            turn_count += 1

        if not audio_parts:
            return {"status": "error", "message": "Không có câu thoại nào được tạo."}

        full_wave = np.concatenate(audio_parts)
        if not output_file_path or not output_file_path.strip():
            out_dir = get_outputs_dir()
            out_path = os.path.join(out_dir, f"mcp_dialogue_{int(time.time())}.wav")
        else:
            out_path = os.path.abspath(output_file_path.strip())
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

        sf.write(out_path, full_wave, sr)
        duration_s = round(len(full_wave) / sr, 2)

        return {
            "status": "success",
            "message": f"Tổng hợp thành công hội thoại ({turn_count} lượt đối đáp, {duration_s}s)",
            "output_file_path": out_path,
            "turns": turn_count,
            "duration_seconds": duration_s
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi tổng hợp hội thoại: {str(e)}"}

def api_synthesize_studio_story(
    story_script: str,
    characters: Optional[List[Dict[str, Any]]] = None,
    output_dir: str = "",
    naming_format: str = "name_turn",
    merge_master: bool = True,
    pause_duration: float = 0.20,
    steps: int = 26,
    guidance_scale: float = 2.0,
    colab_url: str = ""
) -> dict:
    """
    Tổng hợp kịch bản phim, truyện ngắn, đối thoại đa nhân vật không giới hạn (#1, #2, #3, #4...).
    Hỗ trợ xuất các file âm thanh riêng biệt theo từng lượt thoại phục vụ dựng CapCut/Premiere
    và ghép file Master tổng (Full Story Master).
    """
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    lines = [line.strip() for line in story_script.strip().splitlines() if line.strip()]
    if not lines:
        return {"status": "error", "message": "Kịch bản truyện / đối thoại trống."}

    voices_dir = get_voices_dir()
    outputs_dir = get_outputs_dir()
    if not output_dir or not output_dir.strip():
        ts_dir = time.strftime("studio_%Y%m%d_%H%M%S")
        output_dir = os.path.join(outputs_dir, ts_dir)
    else:
        output_dir = os.path.abspath(output_dir.strip())
    os.makedirs(output_dir, exist_ok=True)

    # 1. Bảng phân vai (Roster map)
    roster_by_id = {}
    roster_by_name = {}

    if characters:
        for idx, char in enumerate(characters, 1):
            cid = char.get("id", idx)
            try:
                cid = int(cid)
            except Exception:
                cid = idx
            cname = (char.get("name") or f"Character {cid}").strip()
            vname = (char.get("voice_name") or "").strip()
            speed = float(char.get("speed", 1.0))
            emotion = char.get("emotion") or char.get("instruct", "")
            instruct = resolve_emotion_to_instruct(emotion)

            cinfo = {
                "id": cid,
                "name": cname,
                "voice_name": vname,
                "speed": speed,
                "instruct": instruct
            }
            roster_by_id[cid] = cinfo
            roster_by_name[cname.lower()] = cinfo
    else:
        # Fallback: tự động tạo bảng phân vai từ các voice có sẵn trong user_data
        avail_voices = [f[:-3] for f in os.listdir(voices_dir) if f.endswith(".pt")]
        if not avail_voices:
            return {"status": "error", "message": "Không tìm thấy voice profile nào trong thư viện để phân vai."}
        for i in range(1, 10):
            v = avail_voices[(i - 1) % len(avail_voices)]
            cinfo = {
                "id": i,
                "name": f"Nhân vật {i}",
                "voice_name": v,
                "speed": 1.0,
                "instruct": ""
            }
            roster_by_id[i] = cinfo
            roster_by_name[f"nhân vật {i}"] = cinfo

    # 2. Phân tích kịch bản thành các phân đoạn (segments)
    segments = []
    pattern_num = re.compile(
        r'^(?:\[\s*(?:speaker\s*|spk\s*)?#?(\d+)\s*\]|#(\d+)\s*[:\-]?|(?:speaker\s*|spk\s*)(\d+)\s*[:\-]|(\d+)\s*[:\-])\s*(.*)$',
        re.IGNORECASE
    )
    pattern_named = re.compile(r'^(?:\[([^\]]+)\]|([^:\-]+))\s*[:\-]\s*(.*)$')

    current_speaker = 1
    speaker_turns = {}
    global_seq = 1

    for line in lines:
        spk_found = None
        content = ""

        # Kiểm tra mẫu số (#1, [Speaker 1], 1:)
        m_num = pattern_num.match(line)
        if m_num:
            spk_str = m_num.group(1) or m_num.group(2) or m_num.group(3) or m_num.group(4)
            spk_found = int(spk_str)
            content = m_num.group(5).strip()
        else:
            # Kiểm tra mẫu tên ([Người dẫn chuyện]: ..., Bác Ba: ...)
            m_named = pattern_named.match(line)
            if m_named:
                name_tag = (m_named.group(1) or m_named.group(2) or "").strip().lower()
                if name_tag in roster_by_name:
                    spk_found = roster_by_name[name_tag]["id"]
                    content = m_named.group(3).strip()

        if spk_found is not None:
            current_speaker = spk_found
        else:
            content = line

        if not content:
            continue

        speaker_turns[current_speaker] = speaker_turns.get(current_speaker, 0) + 1
        turn_idx = speaker_turns[current_speaker]

        segments.append({
            "global_seq": global_seq,
            "speaker_id": current_speaker,
            "turn_idx": turn_idx,
            "text": content
        })
        global_seq += 1

    if not segments:
        return {"status": "error", "message": "Không tìm thấy câu thoại hợp lệ trong kịch bản."}

    # 3. Nạp và cache các vector giọng .pt
    import torch
    loaded_prompts = {}
    for seg in segments:
        sid = seg["speaker_id"]
        if sid not in roster_by_id:
            return {"status": "error", "message": f"Nhân vật #{sid} có trong kịch bản nhưng chưa được khai báo trong characters."}
        vname = roster_by_id[sid]["voice_name"]
        if not vname:
            return {"status": "error", "message": f"Nhân vật #{sid} ({roster_by_id[sid]['name']}) chưa được gán voice_name."}
        pt_path = os.path.join(voices_dir, f"{vname}.pt")
        if not os.path.exists(pt_path):
            return {"status": "error", "message": f"Không tìm thấy file vector giọng: '{vname}.pt' cho nhân vật #{sid}."}
        if vname not in loaded_prompts:
            try:
                loaded_prompts[vname] = torch.load(pt_path, map_location="cpu", weights_only=False)
            except Exception as e:
                return {"status": "error", "message": f"Lỗi nạp file giọng '{vname}.pt': {e}"}

    # 4. Sinh âm thanh cho từng phân đoạn
    sr = 24000
    pause_samples = int(max(0.05, pause_duration) * sr)
    pause_arr = np.zeros(pause_samples, dtype=np.int16)
    audio_parts = []
    individual_files = []

    try:
        for seg in segments:
            sid = seg["speaker_id"]
            char_info = roster_by_id[sid]
            vname = char_info["voice_name"]
            prompt = loaded_prompts[vname]
            speed = char_info.get("speed", 1.0)
            instruct = char_info.get("instruct", "")

            gen_config = OmniVoiceGenerationConfig(
                num_step=steps,
                guidance_scale=guidance_scale,
                preprocess_prompt=True,
                postprocess_output=True
            )
            kwargs = {
                "voice_clone_prompt": prompt,
                "generation_config": gen_config,
                "speed": speed
            }
            if instruct:
                kwargs["instruct"] = instruct

            audio_np, cur_sr = client.generate(seg["text"], **kwargs)
            if cur_sr:
                sr = cur_sr
            wave_int16 = to_pcm16(audio_np)

            # Quy ước đặt tên file
            clean_name = re.sub(r'[\/\\:*?"<>|]', '_', char_info["name"]).strip() or f"Speaker_{sid}"
            if naming_format == "seq_name_turn":
                fname = f"{seg['global_seq']:03d}_{clean_name}_{seg['turn_idx']:02d}.wav"
            else:
                fname = f"{clean_name}_{seg['turn_idx']:02d}.wav"

            seg_path = os.path.join(output_dir, fname)
            sf.write(seg_path, wave_int16, sr)
            individual_files.append(seg_path)

            if merge_master:
                if audio_parts:
                    audio_parts.append(pause_arr)
                audio_parts.append(wave_int16)

        master_path = ""
        total_duration = 0.0
        if merge_master and audio_parts:
            full_audio = np.concatenate(audio_parts)
            ts = time.strftime("%Y%m%d_%H%M%S")
            master_path = os.path.join(output_dir, f"full_story_master_{ts}.wav")
            sf.write(master_path, full_audio, sr)
            total_duration = round(len(full_audio) / float(sr), 2)

        return {
            "status": "success",
            "total_segments": len(segments),
            "characters": list(roster_by_id.values()),
            "output_dir": output_dir,
            "individual_files": individual_files,
            "master_audio_path": master_path,
            "total_duration_seconds": total_duration,
            "message": f"Đã sản xuất thành công kịch bản {len(segments)} câu thoại của {len(roster_by_id)} nhân vật."
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi sản xuất kịch bản Studio: {str(e)}"}

def api_get_system_status() -> dict:
    """Kiểm tra trạng thái hệ thống, Colab GPU và số lượng voice."""
    cfg = load_config()
    url = cfg.get("colab_url", "").strip()
    client = ColabClient(url)

    is_online = False
    ping_info = {}
    if client.is_configured():
        try:
            ping_info = client.ping(timeout=10)
            is_online = True
        except Exception as e:
            ping_info = {"error": str(e)}

    voices_dir = get_voices_dir()
    pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]

    return {
        "status": "success",
        "colab_connected": is_online,
        "colab_url": url,
        "gpu_details": ping_info,
        "total_voices_available": len(pt_files),
        "voices_directory": voices_dir,
        "outputs_directory": get_outputs_dir(),
        "default_steps": cfg.get("default_steps", 26)
    }

def api_set_colab_url(colab_url: str) -> dict:
    """Cập nhật link Cloudflare trycloudflare Colab GPU mới."""
    url = colab_url.strip()
    if not url:
        return {"status": "error", "message": "URL không được để trống."}

    cfg = load_config()
    cfg["colab_url"] = url
    save_config(cfg)

    client = ColabClient(url)
    try:
        ping_res = client.ping(timeout=12)
        return {
            "status": "success",
            "message": "Đã cập nhật link Colab URL và kết nối thành công!",
            "colab_url": url,
            "ping_response": ping_res
        }
    except Exception as e:
        return {
            "status": "warning",
            "message": f"Đã lưu URL '{url}' nhưng chưa thể kết nối: {str(e)}",
            "colab_url": url
        }

def api_purge_gpu_cache(colab_url: str = "") -> dict:
    """Dọn dẹp bộ nhớ đệm VRAM trên Colab GPU để tránh tràn RAM."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}
    try:
        ok = client.purge_cache(timeout=10)
        return {"status": "success", "message": "Đã giải phóng bộ nhớ đệm VRAM trên Colab GPU."}
    except Exception as e:
        return {"status": "error", "message": f"Không thể dọn dẹp cache GPU: {str(e)}"}


def api_get_non_verbal_library() -> dict:
    """
    Returns the comprehensive catalog of 13 native OmniVoice paralinguistic tags,
    temporal pause controls, user aliases, inline pronunciation syntax, and scripting guidance.
    """
    from omnivoice.utils.non_verbal import NATIVE_NON_VERBAL_TAGS, PAUSE_PRESETS, TAG_ALIASES

    return {
        "success": True,
        "native_tags": NATIVE_NON_VERBAL_TAGS,
        "pause_presets": [
            {"tag": tag, "description": desc, "seconds": sec} for tag, desc, sec in PAUSE_PRESETS
        ],
        "aliases": TAG_ALIASES,
        "inline_phonetic_syntax": {
            "format": "{từ_gốc|cách_đọc}",
            "description": "Thay thế phiên âm hoặc cách đọc cho từ viết tắt, tiếng Anh hoặc tên riêng.",
            "examples": [
                "Tôi sử dụng {ChatGPT|Chát Gờ Pờ Tê} để hỗ trợ công việc.",
                "Công nghệ {AI|Ây-Ai} phát triển vượt bậc.",
                "Đến thăm {Kyoto|Ki-ô-tô} vào mùa thu."
            ]
        },
        "guidance_for_ai_scriptwriters": (
            "Khi viết kịch bản phim, truyện ngắn hoặc đối thoại podcast, hãy chèn các thẻ này để âm thanh sinh động:\n"
            "- Dùng [laughter] khi nhân vật bật cười, cười khúc khích.\n"
            "- Dùng [sigh] khi nhân vật thở dài mệt mỏi hoặc thở phào nhẹ nhõm.\n"
            "- Dùng [confirmation-en] khi nhân vật gật đầu xác nhận 'ừm', 'ừ', 'uh-huh'.\n"
            "- Dùng [question-ah], [question-oh], [question-en] để tạo ngữ điệu hỏi tự nhiên.\n"
            "- Dùng [surprise-wa], [surprise-oh], [surprise-ah] khi kinh ngạc, trầm trồ.\n"
            "- Dùng [dissatisfaction-hnn] khi nhân vật hậm hực, giận dỗi, khó chịu.\n"
            "- Dùng [pause:0.5s] hoặc [pause:1.0s] để tạo khoảng lặng lắng đọng giữa các ý."
        )
    }


def api_manage_pronunciation_lexicon(
    action: str = "list",
    word: Optional[str] = None,
    reading: Optional[str] = None
) -> dict:
    """
    Manages the global pronunciation lexicon (dictionary of word substitutions).
    - action: 'list' | 'add' | 'delete' | 'clear'
    - word: Original word / acronym (for 'add' or 'delete')
    - reading: Phonetic / alternative reading (for 'add')
    """
    from omnivoice.utils.non_verbal import load_pronunciation_lexicon, save_pronunciation_lexicon

    lexicon = load_pronunciation_lexicon()
    action = action.lower().strip()

    if action == "list":
        return {
            "success": True,
            "count": len(lexicon),
            "lexicon": lexicon
        }

    elif action == "add":
        if not word or not reading:
            return {"success": False, "error": "Cần cung cấp cả 'word' (từ gốc) và 'reading' (cách đọc)."}
        lexicon[word.strip()] = reading.strip()
        save_pronunciation_lexicon(lexicon)
        return {
            "success": True,
            "message": f"Đã thêm '{word}' -> '{reading}' vào từ điển phát âm.",
            "total_words": len(lexicon)
        }

    elif action == "delete":
        if not word:
            return {"success": False, "error": "Cần cung cấp 'word' để xóa."}
        if word in lexicon:
            del lexicon[word]
            save_pronunciation_lexicon(lexicon)
            return {"success": True, "message": f"Đã xóa '{word}' khỏi từ điển phát âm.", "total_words": len(lexicon)}
        else:
            return {"success": False, "error": f"Không tìm thấy từ '{word}' trong từ điển."}

    elif action == "clear":
        save_pronunciation_lexicon({})
        return {"success": True, "message": "Đã xóa toàn bộ từ điển phát âm.", "total_words": 0}

    return {"success": False, "error": f"Hành động '{action}' không hợp lệ. Chọn list, add, delete, hoặc clear."}
