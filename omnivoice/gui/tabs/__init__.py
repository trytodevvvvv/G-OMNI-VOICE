"""
Workflow Tabs module for OmniVoice Studio
"""
from omnivoice.gui.tabs.clone_tab import VoiceCloneTabMixin
from omnivoice.gui.tabs.srt_tab import VoiceSrtTabMixin
from omnivoice.gui.tabs.podcast_tab import PodcastTabMixin
from omnivoice.gui.tabs.studio_tab import StudioTabMixin

__all__ = [
    "VoiceCloneTabMixin",
    "VoiceSrtTabMixin",
    "PodcastTabMixin",
    "StudioTabMixin",
]
