"""
OmniVoice Studio Background Workers (QThread)
"""
from omnivoice.workers.ping_worker import ColabPingWorker, ColabTestConnectionWorker
from omnivoice.workers.synthesis_workers import SynthesisWorker, SrtSynthesisWorker
from omnivoice.workers.multi_speaker_workers import MultiSpeakerSynthesisWorker, MultiSpeakerStudioWorker
from omnivoice.workers.voice_create_workers import (
    VoiceCreateWorker,
    VoicePrepareWorker,
    CrossLingualVoiceWorker,
    MixVoiceWorker,
    VoiceDesignWorker,
)

__all__ = [
    "ColabPingWorker",
    "ColabTestConnectionWorker",
    "SynthesisWorker",
    "SrtSynthesisWorker",
    "MultiSpeakerSynthesisWorker",
    "MultiSpeakerStudioWorker",
    "VoiceCreateWorker",
    "VoicePrepareWorker",
    "CrossLingualVoiceWorker",
    "MixVoiceWorker",
    "VoiceDesignWorker",
]
