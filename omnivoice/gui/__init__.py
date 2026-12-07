"""
OmniVoice GUI Components.
"""
from .styles import APP_STYLE
from .voice_library import (
    VoiceLibraryDialog,
    VoiceLibraryManager,
    VoiceCardWidget,
    VoiceBottomPlayerBar,
    VoiceEditDialog,
    detect_voice_language_robust,
)
from .workflow_widget import WorkflowWidget
from .main_window import MainWindow

__all__ = [
    "APP_STYLE",
    "VoiceLibraryDialog",
    "VoiceLibraryManager",
    "VoiceCardWidget",
    "VoiceBottomPlayerBar",
    "VoiceEditDialog",
    "detect_voice_language_robust",
    "WorkflowWidget",
    "MainWindow",
]
