"""Audio boundary helpers for MCP; no GUI, model or network imports."""

import numpy as np


def to_pcm16(audio: np.ndarray) -> np.ndarray:
    """Preserve PCM16 samples, or quantize normalized floating audio once.

    ColabClient.generate() already decodes WAV data as int16. Multiplying
    those samples by 32767 a second time overflows before clipping.
    Mono and interleaved multichannel arrays use the soundfile convention.
    """
    wave = np.asarray(audio)
    if wave.ndim == 2 and wave.shape[1] == 1:
        wave = wave[:, 0]
    if wave.ndim not in (1, 2) or wave.shape[0] == 0:
        raise ValueError("Audio must contain frames in a mono or channel array.")
    if wave.ndim == 2 and not 1 <= wave.shape[1] <= 8:
        raise ValueError("Unsupported audio channel count.")
    if wave.dtype == np.int16:
        return np.ascontiguousarray(wave)
    if not np.issubdtype(wave.dtype, np.floating):
        raise TypeError("Expected PCM16 or normalized floating-point audio.")
    if not np.isfinite(wave).all():
        raise ValueError("Audio contains NaN or infinite samples.")
    scaled = np.rint(np.clip(wave.astype(np.float64), -1.0, 1.0) * 32768.0)
    return np.ascontiguousarray(np.clip(scaled, -32768, 32767).astype(np.int16))
