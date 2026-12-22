"""
Voice Creation & Processing Workers:
- VoiceCreateWorker (Studio-grade voice profile extraction)
- VoicePrepareWorker (Smart audio analysis, trimming, Whisper ASR)
- CrossLingualVoiceWorker (Language adaptation and native accent calibration)
- MixVoiceWorker (Voice morphing & 2-voice fusion blending)
"""
import os
import json
import time
import logging
import tempfile
import numpy as np
import soundfile as sf
from PySide6.QtCore import QThread, Signal

from omnivoice.models.config import OmniVoiceGenerationConfig
from omnivoice.utils.voice_utils import (
    morph_audio,
    blend_prompts,
    sanitize_instruct_input,
)


class VoiceCreateWorker(QThread):
    finished = Signal(str, str)
    progress = Signal(int, str, str)

    def __init__(self, ref_audio, ref_text, voice_name, colab_client, smart_trim=True, smart_trim_head=True, smart_trim_tail=True, normalize_rms=True, studio_mastering=True, separate_vocals=True, emotion_meta=None):
        super().__init__()
        self.ref_audio = ref_audio
        self.ref_text = ref_text
        self.voice_name = voice_name
        self.colab_client = colab_client
        self.smart_trim = smart_trim
        self.smart_trim_head = smart_trim_head
        self.smart_trim_tail = smart_trim_tail
        self.normalize_rms = normalize_rms
        self.studio_mastering = studio_mastering
        self.separate_vocals = separate_vocals
        self.emotion_meta = emotion_meta or {}

    def run(self):
        try:
            voices_dir = os.path.join("user_data", "omnivoice", "voices")
            os.makedirs(voices_dir, exist_ok=True)
            voice_path = os.path.join(voices_dir, f"{self.voice_name}.pt")
            meta_path = os.path.join(voices_dir, f"{self.voice_name}.json")

            self.progress.emit(25, "Uploading", "Sending audio reference to Colab...")
            self.progress.emit(55, "Extracting", "Colab GPU extracting studio-grade voice clone prompt...")
            name, prompt = self.colab_client.create_voice(
                ref_audio_path=self.ref_audio,
                ref_text=self.ref_text,
                voice_name=self.voice_name,
                smart_trim=self.smart_trim,
                smart_trim_head=self.smart_trim_head,
                smart_trim_tail=self.smart_trim_tail,
                normalize_rms=self.normalize_rms,
                studio_mastering=self.studio_mastering,
                separate_vocals=self.separate_vocals,
            )
            import torch
            torch.save(prompt, voice_path)

            # Save Sidecar JSON with Emotional Archetype and Studio Mastering metadata
            meta_data = {
                "voice_name": self.voice_name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": bool(self.studio_mastering),
                "separate_vocals": bool(self.separate_vocals),
                "emotion_style_id": self.emotion_meta.get("style_id", "storytelling"),
                "emotion_name": self.emotion_meta.get("style_name", "Tự nhiên & Truyền cảm"),
                "instruct": self.emotion_meta.get("instruct", "")
            }
            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)
            except Exception as j_err:
                logging.warning(f"Failed to write sidecar voice metadata: {j_err}")

            self.progress.emit(100, "Done", f"Saved voice: {self.voice_name}")
            self.finished.emit(self.voice_name, "")
        except Exception as e:
            logging.exception("Failed to create voice")
            self.finished.emit("", str(e))


class VoicePrepareWorker(QThread):
    finished = Signal(dict, str)     # (result_dict, error_msg)
    progress = Signal(int, str, str) # (percent, step_title, detail_msg)

    def __init__(self, ref_audio_path, ref_text, auto_transcribe, smart_trim=True, smart_trim_head=True, smart_trim_tail=True, normalize_rms=True, studio_mastering=True, separate_vocals=True, colab_client=None):
        super().__init__()
        self.ref_audio_path = ref_audio_path
        self.ref_text = ref_text
        self.auto_transcribe = auto_transcribe
        self.smart_trim = smart_trim
        self.smart_trim_head = smart_trim_head
        self.smart_trim_tail = smart_trim_tail
        self.normalize_rms = normalize_rms
        self.studio_mastering = studio_mastering
        self.separate_vocals = separate_vocals
        self.colab_client = colab_client

    def run(self):
        try:
            self.progress.emit(20, "Tải âm thanh", "Đang gửi file âm thanh mẫu lên Colab GPU...")
            detail_msg = (
                "AI Demucs tách nhạc nền + Whisper ASR + Studio Mastering..."
                if self.separate_vocals
                else "Whisper AI nhận diện lời thoại & AI Studio Mastering..."
            )
            self.progress.emit(50, "AI Xử lý", detail_msg)
            res = self.colab_client.smart_prepare_voice(
                ref_audio_path=self.ref_audio_path,
                ref_text=self.ref_text,
                auto_transcribe=self.auto_transcribe,
                smart_trim=self.smart_trim,
                smart_trim_head=self.smart_trim_head,
                smart_trim_tail=self.smart_trim_tail,
                normalize_rms=self.normalize_rms,
                studio_mastering=self.studio_mastering,
                separate_vocals=self.separate_vocals,
            )
            self.progress.emit(100, "Hoàn tất", "Đã chuẩn hóa âm thanh phòng thu và khớp lời thoại thành công!")
            self.finished.emit(res, "")
        except Exception as e:
            logging.exception("Failed to prepare voice audio")
            self.finished.emit({}, str(e))


class CrossLingualVoiceWorker(QThread):
    finished = Signal(str, str)                      # (voice_name, error)
    preview_finished = Signal(np.ndarray, int, str)  # (waveform, sampling_rate, error)
    progress = Signal(int, str, str)                 # (percent, step_title, detail_msg)

    def __init__(
        self,
        source_type: str,            # "system" or "file"
        source_voice_name: str,      # name if "system"
        source_audio_path: str,      # file path if "file"
        target_lang: str,            # e.g. "en", "zh", "ja", "ko", etc.
        accent_instruct: str,        # e.g. "american accent", "british accent", etc.
        calib_text: str,             # target language phonetic calibration text
        guidance_scale: float,       # e.g. 2.0
        denoise: bool,               # True
        preprocess: bool,            # True
        new_voice_name: str,         # name for output .pt file
        action: str,                 # "preview" or "save"
        colab_client=None,
        cached_waveform=None,
        cached_sr=24000,
        num_step: int = 60
    ):
        super().__init__()
        self.source_type = source_type
        self.source_voice_name = source_voice_name
        self.source_audio_path = source_audio_path
        self.target_lang = target_lang
        self.accent_instruct = accent_instruct
        self.calib_text = calib_text
        self.guidance_scale = guidance_scale
        self.denoise = denoise
        self.preprocess = preprocess
        self.new_voice_name = new_voice_name
        self.action = action
        self.colab_client = colab_client
        self.cached_waveform = cached_waveform
        self.cached_sr = cached_sr
        self.num_step = int(num_step) if num_step else 60
        self._is_running = True

    def stop(self):
        self._is_running = False

    def run(self):
        import torch
        tmp_wav = None
        try:
            voices_dir = os.path.join("user_data", "omnivoice", "voices")
            os.makedirs(voices_dir, exist_ok=True)

            source_prompt = None
            if self.source_type == "system":
                src_path = os.path.join(voices_dir, f"{self.source_voice_name}.pt")
                if not os.path.exists(src_path):
                    raise FileNotFoundError(f"Không tìm thấy voice gốc: {self.source_voice_name}.pt")
                self.progress.emit(15, "Đọc Giọng Gốc", f"Đang nạp vector giọng '{self.source_voice_name}'...")
                source_prompt = torch.load(src_path, map_location="cpu", weights_only=False)
            else:
                if not os.path.exists(self.source_audio_path):
                    raise FileNotFoundError(f"Không tìm thấy file audio: {self.source_audio_path}")
                self.progress.emit(15, "Trích Xuất Audio", "Đang trích xuất vector giọng từ audio mẫu...")
                _, source_prompt = self.colab_client.create_voice(
                    ref_audio_path=self.source_audio_path,
                    ref_text="",
                    voice_name="temp_source"
                )

            if not self._is_running:
                return

            waveform = self.cached_waveform
            sr = self.cached_sr

            if waveform is None or len(waveform) == 0:
                self.progress.emit(35, "Cross-lingual AI", f"Đang mô phỏng giọng sang {self.target_lang.upper()} (Accent: {self.accent_instruct or 'Chuẩn'})...")
                gen_config = OmniVoiceGenerationConfig(
                    num_step=self.num_step,
                    guidance_scale=self.guidance_scale,
                    position_temperature=1.0,
                    denoise=self.denoise,
                    preprocess_prompt=self.preprocess
                )
                kwargs = {
                    "voice_clone_prompt": source_prompt,
                    "generation_config": gen_config,
                    "language": self.target_lang if self.target_lang != "Auto" else None,
                    "speed": 1.0,
                    "auto_qa": False,
                }
                if self.accent_instruct and self.accent_instruct.strip():
                    kwargs["instruct"] = self.accent_instruct.strip()

                audio_np, sampling_rate = self.colab_client.generate(self.calib_text, **kwargs)
                if sampling_rate:
                    sr = sampling_rate
                if len(audio_np.shape) > 1:
                    audio_np = audio_np.squeeze()
                waveform = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)

            if not self._is_running:
                return

            if self.action == "preview":
                self.progress.emit(100, "Hoàn Thành", "Đã tạo mẫu thành công! Bạn có thể bấm 'Nghe Thử'.")
                self.preview_finished.emit(waveform, sr, "")
                return

            self.progress.emit(70, "Chuẩn Bị Profile", "Đang tinh chỉnh và xuất audio chuẩn...")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = tf.name
            sf.write(tmp_wav, waveform, sr)

            self.progress.emit(85, "Trích Xuất Vector", f"Colab GPU đang trích xuất profile '{self.new_voice_name}'...")
            name, new_prompt = self.colab_client.create_voice(
                ref_audio_path=tmp_wav,
                ref_text=self.calib_text,
                voice_name=self.new_voice_name,
                smart_trim=False,
                normalize_rms=True,
                studio_mastering=False
            )

            out_path = os.path.join(voices_dir, f"{self.new_voice_name}.pt")
            torch.save(new_prompt, out_path)

            # Save Sidecar JSON with Cross-lingual metadata (accent already baked into .pt audio tokens)
            meta_path = os.path.join(voices_dir, f"{self.new_voice_name}.json")
            meta_data = {
                "voice_name": self.new_voice_name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": False,
                "target_language": self.target_lang,
                "emotion_style_id": "cross_lingual",
                "emotion_name": f"Cross-lingual ({self.target_lang.upper()})",
                "accent_used": sanitize_instruct_input(self.accent_instruct) if self.accent_instruct else "",
                "instruct": ""
            }
            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)
            except Exception as j_err:
                logging.warning(f"Failed to write sidecar cross-lingual metadata: {j_err}")

            self.progress.emit(100, "Thành Công", f"Đã lưu thành công voice profile '{self.new_voice_name}'!")
            self.finished.emit(self.new_voice_name, "")
        except Exception as e:
            logging.exception("CrossLingualVoiceWorker error")
            if self.action == "preview":
                self.preview_finished.emit(np.array([]), 24000, str(e))
            else:
                self.finished.emit("", str(e))
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass


class VoiceDesignWorker(QThread):
    """
    Thiết Kế Giọng AI Độc Quyền 100% (Zero-Clone Voice Design):
    - Sinh 1 hoặc 3 biến thể nhân vật AI song song (A / B / C) hoàn toàn từ mô tả instruct
      (gender, age, pitch, accent, style) — 0% liên quan giọng gốc.
    - Khóa & lưu mẫu ưng ý nhất thành Voice Profile (.pt) + AI Vocal Mastering chuẩn phòng thu.
    """
    finished = Signal(str, str)             # (voice_name, error)
    variants_finished = Signal(list, str)   # ([(waveform_int16, sr), ...], error)
    progress = Signal(int, str, str)        # (percent, step_title, detail_msg)

    def __init__(
        self,
        instruct: str,
        calib_text: str,
        target_lang: str = "vi",
        speed: float = 1.0,
        guidance_scale: float = 2.2,
        num_variants: int = 3,
        num_step: int = 32,
        studio_mastering: bool = True,
        new_voice_name: str = "",
        action: str = "preview",            # "preview" or "save"
        colab_client=None,
        selected_waveform=None,
        selected_sr: int = 24000,
    ):
        super().__init__()
        self.instruct = sanitize_instruct_input(instruct)
        self.calib_text = (calib_text or "").strip()
        self.target_lang = target_lang or "vi"
        self.speed = float(speed or 1.0)
        self.guidance_scale = float(guidance_scale or 2.2)
        self.num_variants = max(1, min(3, int(num_variants or 3)))
        self.num_step = int(num_step) if num_step else 32
        self.studio_mastering = bool(studio_mastering)
        self.new_voice_name = (new_voice_name or "").strip()
        self.action = action
        self.colab_client = colab_client
        self.selected_waveform = selected_waveform
        self.selected_sr = int(selected_sr or 24000)
        self._is_running = True

    def stop(self):
        self._is_running = False

    def _to_int16(self, audio_np) -> np.ndarray:
        arr = np.asarray(audio_np)
        if arr.ndim > 1:
            arr = arr.squeeze()
        if arr.dtype == np.int16:
            return arr
        return np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)

    def run(self):
        import torch
        tmp_wav = None
        try:
            voices_dir = os.path.join("user_data", "omnivoice", "voices")
            os.makedirs(voices_dir, exist_ok=True)

            if self.action == "preview":
                self.progress.emit(
                    20,
                    "Voice Design AI",
                    f"Đang sinh song song {self.num_variants} biến thể giọng AI độc quyền ({self.instruct or 'mặc định'})...",
                )
                gen_config = OmniVoiceGenerationConfig(
                    num_step=self.num_step,
                    guidance_scale=self.guidance_scale,
                    position_temperature=1.45,
                    class_temperature=0.15,
                    denoise=True,
                    preprocess_prompt=True,
                )
                variants = []
                # Ưu tiên chạy 1 phát GPU song song qua generate_studio_batch để có 3 mẫu A/B/C chỉ trong ~4-6 giây
                try:
                    batch_items = [
                        {
                            "text": self.calib_text,
                            "voice_key": "",
                            "speed": self.speed,
                            "instruct": self.instruct or None,
                        }
                        for _ in range(self.num_variants)
                    ]
                    batch_res = self.colab_client.generate_studio_batch(
                        items=batch_items,
                        voices_prompts={},
                        generation_config=gen_config,
                        language=self.target_lang,
                        fast_transfer=True,
                        auto_qa=False,
                    )
                    for wav_np, sr_v in batch_res:
                        if wav_np is not None and len(wav_np) > 0:
                            variants.append((self._to_int16(wav_np), int(sr_v or 24000)))
                except Exception as batch_err:
                    logging.warning(f"VoiceDesign batch fallback to sequential generate: {batch_err}")
                    variants = []
                    for idx_v in range(self.num_variants):
                        if not self._is_running:
                            return
                        pct = 25 + int((idx_v / max(1, self.num_variants)) * 65)
                        self.progress.emit(pct, "Voice Design AI", f"Đang sinh biến thể {chr(65 + idx_v)}/{self.num_variants}...")
                        wav_np, sr_v = self.colab_client.generate(
                            self.calib_text,
                            voice_clone_prompt=None,
                            generation_config=gen_config,
                            language=self.target_lang,
                            instruct=self.instruct or None,
                            speed=self.speed,
                            auto_qa=False,
                        )
                        if wav_np is not None and len(wav_np) > 0:
                            variants.append((self._to_int16(wav_np), int(sr_v or 24000)))

                if not self._is_running:
                    return
                if not variants:
                    raise RuntimeError("Không sinh được mẫu giọng AI nào từ máy chủ GPU.")
                self.progress.emit(100, "Hoàn Thành", f"Đã sinh xong {len(variants)} biến thể giọng AI độc quyền!")
                self.variants_finished.emit(variants, "")
                return

            # Action: Save chosen variant into permanent .pt Voice Profile
            waveform = self.selected_waveform
            sr = self.selected_sr
            if waveform is None or len(waveform) == 0:
                self.progress.emit(30, "Voice Design AI", "Đang sinh giọng AI độc quyền trước khi lưu profile...")
                gen_config = OmniVoiceGenerationConfig(
                    num_step=self.num_step,
                    guidance_scale=self.guidance_scale,
                    position_temperature=1.35,
                    class_temperature=0.10,
                    denoise=True,
                    preprocess_prompt=True,
                )
                wav_np, sr_v = self.colab_client.generate(
                    self.calib_text,
                    voice_clone_prompt=None,
                    generation_config=gen_config,
                    language=self.target_lang,
                    instruct=self.instruct or None,
                    speed=self.speed,
                    auto_qa=False,
                )
                waveform = self._to_int16(wav_np)
                sr = int(sr_v or 24000)

            if not self._is_running:
                return

            self.progress.emit(65, "Chuẩn Bị Audio", "Đang xuất âm thanh giọng AI độc quyền để trích xuất vector...")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = tf.name
            sf.write(tmp_wav, waveform, sr)

            self.progress.emit(85, "Khóa Vector (.pt)", f"Colab GPU đang khóa profile độc quyền '{self.new_voice_name}'...")
            _, new_prompt = self.colab_client.create_voice(
                ref_audio_path=tmp_wav,
                ref_text=self.calib_text,
                voice_name=self.new_voice_name,
                smart_trim=False,
                normalize_rms=True,
                studio_mastering=self.studio_mastering,
                separate_vocals=False,
            )

            out_path = os.path.join(voices_dir, f"{self.new_voice_name}.pt")
            torch.save(new_prompt, out_path)

            meta_path = os.path.join(voices_dir, f"{self.new_voice_name}.json")
            meta_data = {
                "voice_name": self.new_voice_name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": bool(self.studio_mastering),
                "target_language": self.target_lang,
                "emotion_style_id": "voice_design",
                "emotion_name": "Voice Design (100% AI Độc Quyền)",
                "design_instruct": self.instruct,
                "instruct": "",
            }
            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)
            except Exception as j_err:
                logging.warning(f"Failed to write sidecar voice design metadata: {j_err}")

            self.progress.emit(100, "Thành Công", f"Đã lưu giọng AI độc quyền '{self.new_voice_name}'!")
            self.finished.emit(self.new_voice_name, "")
        except Exception as e:
            logging.exception("VoiceDesignWorker error")
            if self.action == "preview":
                self.variants_finished.emit([], str(e))
            else:
                self.finished.emit("", str(e))
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass


class MixVoiceWorker(QThread):
    finished = Signal(str, str)                      # (voice_name, error)
    preview_finished = Signal(np.ndarray, int, str)  # (waveform, sampling_rate, error)
    progress = Signal(int, str, str)                 # (percent, step_title, detail_msg)

    def __init__(
        self,
        mode: str,                  # "morph" or "blend"
        source_voice_name: str,     # for morph mode
        voice_a_name: str,          # for blend mode
        voice_b_name: str,          # for blend mode
        blend_ratio: float,         # for blend mode (0.1 to 0.9, weight of voice A)
        pitch_steps: float,         # -5.0 to +5.0
        formant_ratio: float,       # 0.85 to 1.15
        instruct: str,              # e.g. "young adult", "elderly", etc.
        speed: float,               # 0.8 to 1.3
        calib_text: str,            # Calibration text
        guidance_scale: float,      # 2.0
        denoise: bool,              # True
        preprocess: bool,           # True
        new_voice_name: str,        # name for output .pt file
        action: str,                # "preview" or "save"
        colab_client=None,
        cached_waveform=None,
        cached_sr=24000,
        num_step: int = 32,
        target_lang: str = "auto",
        neural_resynth: bool = True,
        studio_mastering: bool = True,
    ):
        super().__init__()
        self.mode = mode
        self.source_voice_name = source_voice_name
        self.voice_a_name = voice_a_name
        self.voice_b_name = voice_b_name
        self.blend_ratio = blend_ratio
        self.pitch_steps = pitch_steps
        self.formant_ratio = formant_ratio
        self.instruct = instruct
        self.speed = speed
        self.calib_text = calib_text
        self.guidance_scale = guidance_scale
        self.denoise = denoise
        self.preprocess = preprocess
        self.new_voice_name = new_voice_name
        self.action = action
        self.colab_client = colab_client
        self.cached_waveform = cached_waveform
        self.cached_sr = cached_sr
        self.num_step = int(num_step) if num_step else 32
        self.target_lang = target_lang
        self.neural_resynth = bool(neural_resynth)
        self.studio_mastering = bool(studio_mastering)
        self._is_running = True

    def stop(self):
        self._is_running = False

    def run(self):
        import torch
        tmp_wav = None
        try:
            voices_dir = os.path.join("user_data", "omnivoice", "voices")
            os.makedirs(voices_dir, exist_ok=True)

            target_prompt = None

            if self.mode == "morph":
                self.progress.emit(10, "Nạp Giọng", f"Đang nạp profile giọng gốc '{self.source_voice_name}'...")
                src_path = os.path.join(voices_dir, f"{self.source_voice_name}.pt")
                if not os.path.exists(src_path):
                    raise FileNotFoundError(f"Không tìm thấy voice gốc: {self.source_voice_name}.pt")
                target_prompt = torch.load(src_path, map_location="cpu", weights_only=False)

            elif self.mode == "blend":
                self.progress.emit(10, "Nạp Giọng", f"Đang nạp Giọng A ({self.voice_a_name}) & Giọng B ({self.voice_b_name})...")
                p_a_path = os.path.join(voices_dir, f"{self.voice_a_name}.pt")
                p_b_path = os.path.join(voices_dir, f"{self.voice_b_name}.pt")
                if not os.path.exists(p_a_path):
                    raise FileNotFoundError(f"Không tìm thấy Giọng A: {self.voice_a_name}.pt")
                if not os.path.exists(p_b_path):
                    raise FileNotFoundError(f"Không tìm thấy Giọng B: {self.voice_b_name}.pt")

                prompt_a = torch.load(p_a_path, map_location="cpu", weights_only=False)
                prompt_b = torch.load(p_b_path, map_location="cpu", weights_only=False)

                self.progress.emit(25, "Hòa Trộn Vector", f"Đang lai trộn âm học ({int(self.blend_ratio*100)}% Giọng A - {int((1-self.blend_ratio)*100)}% Giọng B)...")
                target_prompt = blend_prompts(prompt_a, prompt_b, ratio_a=self.blend_ratio)

            if not self._is_running:
                return

            waveform = self.cached_waveform
            sr = self.cached_sr

            if waveform is None or len(waveform) == 0:
                self.progress.emit(35, "Sinh Âm Thanh", f"Colab GPU đang đọc câu hiệu chuẩn ({self.num_step} steps nhanh)...")

                gen_config = OmniVoiceGenerationConfig(
                    num_step=self.num_step,
                    guidance_scale=self.guidance_scale,
                    position_temperature=1.0,
                    denoise=self.denoise,
                    preprocess_prompt=self.preprocess
                )
                kwargs = {
                    "voice_clone_prompt": target_prompt,
                    "generation_config": gen_config,
                    "speed": self.speed,
                    "auto_qa": False,
                }
                if self.target_lang and self.target_lang != "auto":
                    kwargs["language"] = self.target_lang

                if self.instruct and self.instruct.strip():
                    kwargs["instruct"] = sanitize_instruct_input(self.instruct)

                audio_np, sampling_rate = self.colab_client.generate(self.calib_text, **kwargs)
                if sampling_rate:
                    sr = sampling_rate
                if len(audio_np.shape) > 1:
                    audio_np = audio_np.squeeze()

                has_morph = abs(self.pitch_steps) > 0.05 or abs(self.formant_ratio - 1.0) > 0.01

                # Biến đổi DSP Pitch & Formant nếu có cấu hình
                if has_morph:
                    self.progress.emit(55, "Biến Đổi Âm Học", f"Đang dịch Pitch ({self.pitch_steps:+.1f} st) & Formant ({self.formant_ratio:.2f}x)...")
                    audio_np = morph_audio(audio_np, sr, pitch_steps=self.pitch_steps, formant_ratio=self.formant_ratio)

                # Tái Tổng Hợp Neural 2 Bước (AI Re-Synthesis): xóa sạch tạp âm phase vocoder & dựng dây thanh quản tự nhiên mới
                if self.neural_resynth and (has_morph or self.mode == "blend") and self._is_running:
                    resynth_tmp = None
                    try:
                        self.progress.emit(70, "AI Re-Synthesis", "Đang tái tổng hợp dây thanh quản tự nhiên & AI Vocal Mastering...")
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rtf:
                            resynth_tmp = rtf.name
                        sf.write(resynth_tmp, audio_np, sr)
                        _, shifted_prompt = self.colab_client.create_voice(
                            ref_audio_path=resynth_tmp,
                            ref_text=self.calib_text,
                            voice_name="_tmp_mix_resynth",
                            smart_trim=False,
                            normalize_rms=True,
                            studio_mastering=self.studio_mastering,
                            separate_vocals=False,
                        )
                        re_kwargs = {
                            "voice_clone_prompt": shifted_prompt,
                            "generation_config": gen_config,
                            "speed": self.speed,
                            "auto_qa": False,
                        }
                        if self.target_lang and self.target_lang != "auto":
                            re_kwargs["language"] = self.target_lang
                        audio_re, sr_re = self.colab_client.generate(self.calib_text, **re_kwargs)
                        if sr_re:
                            sr = sr_re
                        if len(audio_re.shape) > 1:
                            audio_re = audio_re.squeeze()
                        audio_np = audio_re
                    except Exception as re_err:
                        logging.warning(f"Neural Re-Synthesis fallback to direct morph: {re_err}")
                    finally:
                        if resynth_tmp and os.path.exists(resynth_tmp):
                            try:
                                os.remove(resynth_tmp)
                            except Exception:
                                pass

                if audio_np.dtype == np.int16:
                    waveform = audio_np
                else:
                    waveform = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)

            if not self._is_running:
                return

            if self.action == "preview":
                self.progress.emit(100, "Hoàn Thành", "Đã tạo mẫu thành công! Bấm 'Nghe Thử Mẫu' để trải nghiệm.")
                self.preview_finished.emit(waveform, sr, "")
                return

            # Action: Save new voice profile
            self.progress.emit(75, "Xuất Audio Chuẩn", "Đang ghi file audio chuẩn hóa ra vùng đệm...")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = tf.name
            sf.write(tmp_wav, waveform, sr)

            self.progress.emit(85, "Trích Xuất Vector", f"Colab GPU đang trích xuất profile mới '{self.new_voice_name}'...")
            name, new_prompt = self.colab_client.create_voice(
                ref_audio_path=tmp_wav,
                ref_text=self.calib_text,
                voice_name=self.new_voice_name,
                smart_trim=False,
                normalize_rms=True,
                studio_mastering=self.studio_mastering,
                separate_vocals=False,
            )

            out_path = os.path.join(voices_dir, f"{self.new_voice_name}.pt")
            torch.save(new_prompt, out_path)

            # Lưu file Sidecar JSON (thuộc tính âm sắc đã được nhúng trực tiếp vào vector .pt)
            meta_path = os.path.join(voices_dir, f"{self.new_voice_name}.json")
            meta_data = {
                "voice_name": self.new_voice_name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": bool(self.studio_mastering),
                "neural_resynth": bool(self.neural_resynth),
                "emotion_style_id": "mix_voice",
                "emotion_name": "Mix Voice (Neural Re-Synth & Fusion)",
                "mode": self.mode,
                "applied_instruct": sanitize_instruct_input(self.instruct) if self.instruct else "",
                "instruct": ""
            }
            if self.mode == "morph":
                meta_data["source_voice"] = self.source_voice_name
                meta_data["pitch_steps"] = self.pitch_steps
                meta_data["formant_ratio"] = self.formant_ratio
            else:
                meta_data["voice_a"] = self.voice_a_name
                meta_data["voice_b"] = self.voice_b_name
                meta_data["blend_ratio_a"] = self.blend_ratio

            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)
            except Exception as j_err:
                logging.warning(f"Failed to write sidecar mix voice metadata: {j_err}")

            self.progress.emit(100, "Thành Công", f"Đã lưu thành công voice profile '{self.new_voice_name}'!")
            self.finished.emit(self.new_voice_name, "")

        except Exception as e:
            logging.exception("MixVoiceWorker error")
            if self.action == "preview":
                self.preview_finished.emit(np.array([], dtype=np.int16), 24000, str(e))
            else:
                self.finished.emit("", str(e))
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass


class VoiceDesignWorker(QThread):
    """
    Thiết Kế Giọng AI Độc Quyền 100% (Zero-Clone Voice Design):
    - Sinh 1 hoặc 3 biến thể nhân vật AI song song (A / B / C) hoàn toàn từ mô tả instruct
      (gender, age, pitch, accent, style) — 0% liên quan giọng gốc.
    - Khóa & lưu mẫu ưng ý nhất thành Voice Profile (.pt) + AI Vocal Mastering chuẩn phòng thu.
    """
    finished = Signal(str, str)             # (voice_name, error)
    variants_finished = Signal(list, str)   # ([(waveform_int16, sr), ...], error)
    progress = Signal(int, str, str)        # (percent, step_title, detail_msg)

    def __init__(
        self,
        instruct: str,
        calib_text: str,
        target_lang: str = "vi",
        speed: float = 1.0,
        guidance_scale: float = 2.2,
        num_variants: int = 3,
        num_step: int = 32,
        studio_mastering: bool = True,
        new_voice_name: str = "",
        action: str = "preview",            # "preview" or "save"
        colab_client=None,
        selected_waveform=None,
        selected_sr: int = 24000,
    ):
        super().__init__()
        self.instruct = sanitize_instruct_input(instruct)
        self.calib_text = (calib_text or "").strip()
        self.target_lang = target_lang or "vi"
        self.speed = float(speed or 1.0)
        self.guidance_scale = float(guidance_scale or 2.2)
        self.num_variants = max(1, min(3, int(num_variants or 3)))
        self.num_step = int(num_step) if num_step else 32
        self.studio_mastering = bool(studio_mastering)
        self.new_voice_name = (new_voice_name or "").strip()
        self.action = action
        self.colab_client = colab_client
        self.selected_waveform = selected_waveform
        self.selected_sr = int(selected_sr or 24000)
        self._is_running = True

    def stop(self):
        self._is_running = False

    def _to_int16(self, audio_np) -> np.ndarray:
        arr = np.asarray(audio_np)
        if arr.ndim > 1:
            arr = arr.squeeze()
        if arr.dtype == np.int16:
            return arr
        return np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)

    def run(self):
        import torch
        tmp_wav = None
        try:
            voices_dir = os.path.join("user_data", "omnivoice", "voices")
            os.makedirs(voices_dir, exist_ok=True)

            if self.action == "preview":
                self.progress.emit(
                    20,
                    "Voice Design AI",
                    f"Đang sinh song song {self.num_variants} biến thể giọng AI độc quyền ({self.instruct or 'mặc định'})...",
                )
                gen_config = OmniVoiceGenerationConfig(
                    num_step=self.num_step,
                    guidance_scale=self.guidance_scale,
                    position_temperature=1.45,
                    class_temperature=0.15,
                    denoise=True,
                    preprocess_prompt=True,
                )
                variants = []
                # Ưu tiên chạy 1 phát GPU song song qua generate_studio_batch để có 3 mẫu A/B/C chỉ trong ~4-6 giây
                try:
                    batch_items = [
                        {
                            "text": self.calib_text,
                            "voice_key": "",
                            "speed": self.speed,
                            "instruct": self.instruct or None,
                        }
                        for _ in range(self.num_variants)
                    ]
                    batch_res = self.colab_client.generate_studio_batch(
                        items=batch_items,
                        voices_prompts={},
                        generation_config=gen_config,
                        language=self.target_lang,
                        fast_transfer=True,
                        auto_qa=False,
                    )
                    for wav_np, sr_v in batch_res:
                        if wav_np is not None and len(wav_np) > 0:
                            variants.append((self._to_int16(wav_np), int(sr_v or 24000)))
                except Exception as batch_err:
                    logging.warning(f"VoiceDesign batch fallback to sequential generate: {batch_err}")
                    variants = []
                    for idx_v in range(self.num_variants):
                        if not self._is_running:
                            return
                        pct = 25 + int((idx_v / max(1, self.num_variants)) * 65)
                        self.progress.emit(pct, "Voice Design AI", f"Đang sinh biến thể {chr(65 + idx_v)}/{self.num_variants}...")
                        wav_np, sr_v = self.colab_client.generate(
                            self.calib_text,
                            voice_clone_prompt=None,
                            generation_config=gen_config,
                            language=self.target_lang,
                            instruct=self.instruct or None,
                            speed=self.speed,
                            auto_qa=False,
                        )
                        if wav_np is not None and len(wav_np) > 0:
                            variants.append((self._to_int16(wav_np), int(sr_v or 24000)))

                if not self._is_running:
                    return
                if not variants:
                    raise RuntimeError("Không sinh được mẫu giọng AI nào từ máy chủ GPU.")
                self.progress.emit(100, "Hoàn Thành", f"Đã sinh xong {len(variants)} biến thể giọng AI độc quyền!")
                self.variants_finished.emit(variants, "")
                return

            # Action: Save chosen variant into permanent .pt Voice Profile
            waveform = self.selected_waveform
            sr = self.selected_sr
            if waveform is None or len(waveform) == 0:
                self.progress.emit(30, "Voice Design AI", "Đang sinh giọng AI độc quyền trước khi lưu profile...")
                gen_config = OmniVoiceGenerationConfig(
                    num_step=self.num_step,
                    guidance_scale=self.guidance_scale,
                    position_temperature=1.35,
                    class_temperature=0.10,
                    denoise=True,
                    preprocess_prompt=True,
                )
                wav_np, sr_v = self.colab_client.generate(
                    self.calib_text,
                    voice_clone_prompt=None,
                    generation_config=gen_config,
                    language=self.target_lang,
                    instruct=self.instruct or None,
                    speed=self.speed,
                    auto_qa=False,
                )
                waveform = self._to_int16(wav_np)
                sr = int(sr_v or 24000)

            if not self._is_running:
                return

            self.progress.emit(65, "Chuẩn Bị Audio", "Đang xuất âm thanh giọng AI độc quyền để trích xuất vector...")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = tf.name
            sf.write(tmp_wav, waveform, sr)

            self.progress.emit(85, "Khóa Vector (.pt)", f"Colab GPU đang khóa profile độc quyền '{self.new_voice_name}'...")
            _, new_prompt = self.colab_client.create_voice(
                ref_audio_path=tmp_wav,
                ref_text=self.calib_text,
                voice_name=self.new_voice_name,
                smart_trim=False,
                normalize_rms=True,
                studio_mastering=self.studio_mastering,
                separate_vocals=False,
            )

            out_path = os.path.join(voices_dir, f"{self.new_voice_name}.pt")
            torch.save(new_prompt, out_path)

            meta_path = os.path.join(voices_dir, f"{self.new_voice_name}.json")
            meta_data = {
                "voice_name": self.new_voice_name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": bool(self.studio_mastering),
                "target_language": self.target_lang,
                "emotion_style_id": "voice_design",
                "emotion_name": "Voice Design (100% AI Độc Quyền)",
                "design_instruct": self.instruct,
                "instruct": "",
            }
            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)
            except Exception as j_err:
                logging.warning(f"Failed to write sidecar voice design metadata: {j_err}")

            self.progress.emit(100, "Thành Công", f"Đã lưu giọng AI độc quyền '{self.new_voice_name}'!")
            self.finished.emit(self.new_voice_name, "")
        except Exception as e:
            logging.exception("VoiceDesignWorker error")
            if self.action == "preview":
                self.variants_finished.emit([], str(e))
            else:
                self.finished.emit("", str(e))
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass
