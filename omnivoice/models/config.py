"""
Lightweight configuration and data containers for OmniVoice.
Contains zero heavy dependencies (no torch, transformers, or torchaudio)
for ultra-fast startup and memory efficiency.
"""
from dataclasses import dataclass, fields
from typing import Any, Optional


@dataclass
class VoiceClonePrompt:
    ref_audio_tokens: Any  # torch.Tensor or numpy array (C, T)
    ref_text: str
    ref_rms: float = 0.1


# Preserve serialization compatibility with .pt voice profile files
VoiceClonePrompt.__module__ = "omnivoice.models.omnivoice"


@dataclass
class OmniVoiceGenerationConfig:
    num_step: int = 32
    guidance_scale: float = 2.0
    t_shift: float = 0.1
    layer_penalty_factor: float = 5.0
    position_temperature: float = 5.0
    class_temperature: float = 0.0
    denoise: bool = True
    preprocess_prompt: bool = True
    postprocess_output: bool = True
    audio_chunk_duration: float = 300.0
    audio_chunk_threshold: float = 300.0

    @classmethod
    def from_dict(cls, kwargs_dict):
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in kwargs_dict.items() if k in valid_keys}
        return cls(**filtered)


OmniVoiceGenerationConfig.__module__ = "omnivoice.models.omnivoice"


# Ensure sys.modules has an instant stub for omnivoice.models.omnivoice
# so unpickling .pt files takes 0.0009s instead of freezing the GUI for 17s!
import sys
import types

if "omnivoice.models.omnivoice" not in sys.modules:
    _stub = types.ModuleType("omnivoice.models.omnivoice")
    _stub.VoiceClonePrompt = VoiceClonePrompt
    _stub.OmniVoiceGenerationConfig = OmniVoiceGenerationConfig
    sys.modules["omnivoice.models.omnivoice"] = _stub
    try:
        import omnivoice.models
        omnivoice.models.omnivoice = _stub
    except Exception:
        pass
