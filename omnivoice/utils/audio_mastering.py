"""
Broadcast Audio Mastering (-14 LUFS YouTube Standard + De-Esser) & Synced SRT Export.
Pure NumPy + SciPy DSP (zero external binary dependencies).
"""
import os
import math
from typing import List, Dict, Any
import numpy as np

try:
    from scipy import signal as _sp_signal
except Exception:
    _sp_signal = None


def measure_speech_lufs(audio: np.ndarray, sr: int) -> float:
    """Ước lượng độ lớn giọng nói tích hợp (active gated LUFS) chuẩn phát thanh."""
    if audio is None or audio.size == 0 or sr <= 0:
        return -70.0
    mono = np.mean(audio, axis=0) if audio.ndim > 1 else audio
    mono = np.asarray(mono, dtype=np.float64).ravel()
    if mono.size == 0:
        return -70.0

    y = mono
    if _sp_signal is not None and sr >= 8000:
        nyq = 0.5 * sr
        # RLB high-pass ~60Hz tương đương K-weighting đơn giản cho giọng nói
        hp = min(60.0 / nyq, 0.45)
        sos_hp = _sp_signal.butter(2, hp, btype="highpass", output="sos")
        y = _sp_signal.sosfilt(sos_hp, y)

    frame = max(1, int(0.050 * sr))
    n_f = y.size // frame
    if n_f >= 2:
        blocks = y[: n_f * frame].reshape(n_f, frame)
        rms_blocks = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
        p95 = float(np.percentile(rms_blocks, 95))
        gate = max(0.004, p95 * 0.14)
        active = rms_blocks[rms_blocks >= gate]
        mean_sq = float(np.mean(active * active)) if active.size > 0 else float(np.mean(y * y))
    else:
        mean_sq = float(np.mean(y * y))

    if mean_sq <= 1e-12:
        return -70.0
    return float(-0.691 + 10.0 * math.log10(mean_sq))


def apply_youtube_broadcast_mastering(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    peak_ceiling: float = 0.891,
    de_ess: bool = True,
) -> np.ndarray:
    """
    Chuẩn hóa âm thanh phát thanh YouTube (-14 LUFS, -1.0 dBTP True Peak):
    1. Lọc thông cao 68Hz loại bỏ ù trầm/DC offset.
    2. De-esser động nhẹ dải 6.2–8.8kHz giảm chói âm gió 's/x/ch' mà giữ trọn độ sắc nét.
    3. Cân bằng âm lượng đồng đều đúng target_lufs (-14.0 LUFS) giữa mọi câu lẻ.
    4. Giới hạn đỉnh mềm (soft ceiling -1.0 dBTP = 0.891) chống méo/clipping tuyệt đối.
    """
    if audio is None or audio.size == 0 or sr <= 0:
        return audio

    was_int16 = (audio.dtype == np.int16)
    was_1d = (audio.ndim == 1)
    y = audio.astype(np.float64) / 32768.0 if was_int16 else audio.astype(np.float64)
    if not was_1d:
        y = np.squeeze(y)
        if y.ndim > 1:
            y = np.mean(y, axis=0)

    if y.size < 64 or float(np.max(np.abs(y))) < 1e-5:
        out = y.astype(np.float32)
        if not was_1d:
            out = out[np.newaxis, :]
        return (np.clip(out * 32767.0, -32768, 32767).astype(np.int16)) if was_int16 else out

    if _sp_signal is not None and sr >= 16000:
        nyq = 0.5 * sr
        # 1. High-pass 68Hz
        sos_hp = _sp_signal.butter(2, min(68.0 / nyq, 0.45), btype="highpass", output="sos")
        y = _sp_signal.sosfilt(sos_hp, y)

        # 2. Gentle dynamic De-Esser (6.2 - 8.8 kHz)
        if de_ess and nyq > 9200.0:
            lo = 6200.0 / nyq
            hi = min(8800.0 / nyq, 0.94)
            if hi > lo:
                sos_sib = _sp_signal.butter(2, [lo, hi], btype="bandpass", output="sos")
                sib = _sp_signal.sosfilt(sos_sib, y)
                # Envelope RMS của dải sibilance theo cửa sổ 12ms
                win = max(1, int(0.012 * sr))
                kernel = np.ones(win, dtype=np.float64) / float(win)
                sib_env = np.sqrt(np.convolve(sib * sib, kernel, mode="same") + 1e-12)
                full_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
                sib_thresh = max(0.015, full_rms * 0.24)
                excess = np.maximum(0.0, sib_env - sib_thresh)
                attenuation = np.minimum(0.45, excess / (sib_env + 1e-9) * 0.55)
                y = y - sib * attenuation

    # 3. Loudness normalization to -14 LUFS (clamped gain -12dB .. +16dB)
    cur_lufs = measure_speech_lufs(y, sr)
    if cur_lufs > -55.0:
        gain_db = max(-12.0, min(16.0, target_lufs - cur_lufs))
        gain_lin = 10.0 ** (gain_db / 20.0)
        y = y * gain_lin

    # 4. Transparent soft-ceiling limiter at -1.0 dBTP (0.891)
    peak = float(np.max(np.abs(y)))
    if peak > peak_ceiling:
        knee = peak_ceiling * 0.85
        over = np.abs(y) > knee
        if np.any(over):
            sign = np.sign(y[over])
            excess = np.abs(y[over]) - knee
            headroom = max(1e-4, peak_ceiling - knee)
            y[over] = sign * (knee + headroom * np.tanh(excess / headroom))
        y = np.clip(y, -peak_ceiling, peak_ceiling)

    out = y.astype(np.float32)
    if not was_1d:
        out = out[np.newaxis, :]
    if was_int16:
        return np.clip(out * 32767.0, -32768, 32767).astype(np.int16)
    return out


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(ms_total, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_synchronized_srt(
    records: List[Dict[str, Any]],
    srt_path: str,
    pause_sec: float = 0.0,
) -> str:
    """
    Xuất file phụ đề .srt khớp chính xác từng mili-giây theo thời lượng thật của từng file .wav.
    Mỗi phần tử trong records cần có: {'seq': int, 'text': str, 'duration': float}
    và có thể kèm 'pause_after': float (khoảng nghỉ riêng sau câu đó).
    """
    if not records or not srt_path:
        return ""
    os.makedirs(os.path.dirname(os.path.abspath(srt_path)), exist_ok=True)
    lines: List[str] = []
    cursor = 0.0
    total_recs = len(records)
    for idx, rec in enumerate(records, start=1):
        txt = str(rec.get("text", "") or "").strip()
        dur = max(0.05, float(rec.get("duration", 0.0) or 0.0))
        start_s = cursor
        end_s = cursor + dur
        lines.append(str(idx))
        lines.append(f"{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}")
        lines.append(txt)
        lines.append("")
        if idx < total_recs:
            raw_p = rec.get("pause_after", None)
            gap = max(0.0, float(pause_sec or 0.0)) if raw_p is None else max(0.0, float(raw_p))
            cursor = end_s + gap
        else:
            cursor = end_s
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return os.path.abspath(srt_path)


def stitch_master_from_records(
    records: List[Dict[str, Any]],
    master_path: str,
    default_pause_sec: float = 0.35,
) -> str:
    """
    Ghép nối lại file tổng Master (.wav) từ danh sách các file câu đơn đã chuẩn hóa -14 LUFS.
    Dùng khi người dùng vừa tạo xong Master hoặc vừa sửa/tạo lại riêng 1 câu trong QAReviewDialog.
    """
    if not records or not master_path:
        return ""
    import soundfile as sf

    pieces: List[np.ndarray] = []
    target_sr = 24000
    total_recs = len(records)
    for idx, rec in enumerate(records):
        wav_path = str(rec.get("path", "") or "").strip()
        if not wav_path or not os.path.exists(wav_path):
            continue
        arr, sr = sf.read(wav_path, dtype="float32")
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if sr and sr > 0:
            target_sr = int(sr)
        if arr.size > 0:
            pieces.append(arr.astype(np.float32))
        if idx < total_recs - 1:
            raw_p = rec.get("pause_after", None)
            gap = max(0.0, float(default_pause_sec or 0.0)) if raw_p is None else max(0.0, float(raw_p))
            sil_n = int(gap * target_sr)
            if sil_n > 0:
                pieces.append(np.zeros(sil_n, dtype=np.float32))

    if not pieces:
        return ""
    merged = np.concatenate(pieces)
    arr_i16 = np.clip(merged * 32767.0, -32768, 32767).astype(np.int16)
    os.makedirs(os.path.dirname(os.path.abspath(master_path)), exist_ok=True)
    sf.write(master_path, arr_i16, target_sr)
    return os.path.abspath(master_path)
