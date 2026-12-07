"""
OmniVoice MCP (Model Context Protocol) Integration Package.
Provides universal agent connectivity for voice cloning, morphing, and multi-lingual TTS.
"""
from .core import (
    api_list_voices,
    api_get_voice_info,
    api_delete_voice,
    api_rename_voice,
    api_export_voices_zip,
    api_import_voices,
    api_create_voice_standard,
    api_cross_lingual_clone,
    api_mix_voice_morph,
    api_mix_voice_blend,
    api_synthesize_text,
    api_synthesize_srt,
    api_synthesize_dialogue,
    api_synthesize_studio_story,
    api_get_system_status,
    api_set_colab_url,
    api_purge_gpu_cache,
    resolve_emotion_to_instruct
)

__all__ = [
    "api_list_voices",
    "api_get_voice_info",
    "api_delete_voice",
    "api_rename_voice",
    "api_export_voices_zip",
    "api_import_voices",
    "api_create_voice_standard",
    "api_cross_lingual_clone",
    "api_mix_voice_morph",
    "api_mix_voice_blend",
    "api_synthesize_text",
    "api_synthesize_srt",
    "api_synthesize_dialogue",
    "api_synthesize_studio_story",
    "api_get_system_status",
    "api_set_colab_url",
    "api_purge_gpu_cache",
    "resolve_emotion_to_instruct"
]
