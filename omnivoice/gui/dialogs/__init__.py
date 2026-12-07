"""
OmniVoice Studio Modal Dialogs
"""
from omnivoice.gui.dialogs.about_dialog import AboutDialog
from omnivoice.gui.dialogs.settings_dialog import SettingsDialog
from omnivoice.gui.dialogs.mcp_dialog import McpServerDialog
from omnivoice.gui.dialogs.create_voice_dialog import CreateVoiceDialog
from omnivoice.gui.dialogs.pronunciation_dialog import PronunciationLexiconDialog
from omnivoice.gui.dialogs.qa_review_dialog import QAReviewDialog

__all__ = [
    "AboutDialog",
    "SettingsDialog",
    "McpServerDialog",
    "CreateVoiceDialog",
    "PronunciationLexiconDialog",
    "QAReviewDialog",
]
