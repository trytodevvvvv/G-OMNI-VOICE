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
                    "speed": 1.0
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
        num_step: int = 50,
        target_lang: str = "auto"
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
        self.num_step = int(num_step) if num_step else 50
        self.target_lang = target_lang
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
                self.progress.emit(40, "Sinh Âm Thanh", f"Colab GPU đang đọc câu văn hiệu chuẩn ({self.num_step} steps vi phân)...")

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

                # Biến đổi DSP Pitch & Formant nếu có cấu hình
                if abs(self.pitch_steps) > 0.05 or abs(self.formant_ratio - 1.0) > 0.01:
                    self.progress.emit(65, "Biến Đổi DSP", f"Đang dịch Pitch ({self.pitch_steps:+.1f} st) & Formant ({self.formant_ratio:.2f}x)...")
                    audio_np = morph_audio(audio_np, sr, pitch_steps=self.pitch_steps, formant_ratio=self.formant_ratio)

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
                studio_mastering=False
            )

            out_path = os.path.join(voices_dir, f"{self.new_voice_name}.pt")
            torch.save(new_prompt, out_path)

            # Lưu file Sidecar JSON (thuộc tính âm sắc đã được nhúng trực tiếp vào vector .pt)
            meta_path = os.path.join(voices_dir, f"{self.new_voice_name}.json")
            meta_data = {
                "voice_name": self.new_voice_name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": False,
                "emotion_style_id": "mix_voice",
                "emotion_name": "Mix Voice (Voice Morphing & Fusion)",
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
