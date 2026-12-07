"""
Unit tests for extended MCP tools (smart emotion resolver, voice import, and studio story synthesis).
"""
import os
import io
import re
import time
import shutil
import zipfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import numpy as np
import soundfile as sf

from omnivoice.mcp.core import (
    resolve_emotion_to_instruct,
    api_import_voices,
    api_synthesize_studio_story
)
from omnivoice.mcp.server import mcp


class McpExtendedTests(unittest.TestCase):
    def test_smart_emotion_resolver(self):
        # English preset keys
        self.assertEqual(resolve_emotion_to_instruct("storytelling"), "moderate pitch")
        self.assertEqual(resolve_emotion_to_instruct("podcast_warm"), "low pitch")
        self.assertEqual(resolve_emotion_to_instruct("whisper"), "whisper")
        
        # Vietnamese preset keys
        self.assertEqual(resolve_emotion_to_instruct("Dẫn chuyện"), "Trầm ấm, truyền cảm")
        self.assertEqual(resolve_emotion_to_instruct("Kịch tính"), "Hồi hộp, kịch tính")
        self.assertEqual(resolve_emotion_to_instruct("Vui tươi"), "Vui vẻ, tươi tắn")
        
        # Empty or None
        self.assertEqual(resolve_emotion_to_instruct(""), "")
        self.assertEqual(resolve_emotion_to_instruct(None), "")

    def test_import_voices_zip_and_pt(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            voices_dir = os.path.join(tmp_dir, "voices")
            os.makedirs(voices_dir, exist_ok=True)
            
            with patch("omnivoice.mcp.core.get_voices_dir", return_value=voices_dir):
                # 1. Test single .pt import
                dummy_pt = os.path.join(tmp_dir, "dummy_voice.pt")
                with open(dummy_pt, "wb") as f:
                    f.write(b"PK\x03\x04dummy")
                dummy_json = os.path.join(tmp_dir, "dummy_voice.json")
                with open(dummy_json, "w", encoding="utf-8") as f:
                    f.write('{"voice_name": "dummy_voice", "language": "vi"}')

                res_pt = api_import_voices(dummy_pt)
                self.assertEqual(res_pt["status"], "success")
                self.assertTrue(os.path.exists(os.path.join(voices_dir, "dummy_voice.pt")))
                self.assertTrue(os.path.exists(os.path.join(voices_dir, "dummy_voice.json")))

                # 2. Test .zip archive import
                zip_path = os.path.join(tmp_dir, "voices_bundle.zip")
                with zipfile.ZipFile(zip_path, "w") as zf:
                    zf.writestr("voice_alpha.pt", b"dummy_alpha")
                    zf.writestr("voice_alpha.json", '{"voice_name": "voice_alpha"}')
                    zf.writestr("voice_beta.pt", b"dummy_beta")

                res_zip = api_import_voices(zip_path)
                self.assertEqual(res_zip["status"], "success")
                self.assertEqual(res_zip["imported_count"], 2)
                self.assertTrue(os.path.exists(os.path.join(voices_dir, "voice_alpha.pt")))
                self.assertTrue(os.path.exists(os.path.join(voices_dir, "voice_beta.pt")))

    def test_synthesize_studio_story(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            voices_dir = os.path.join(tmp_dir, "voices")
            out_dir = os.path.join(tmp_dir, "output")
            os.makedirs(voices_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)

            # Create dummy voice files
            with open(os.path.join(voices_dir, "v_narrator.pt"), "wb") as f:
                f.write(b"dummy")
            with open(os.path.join(voices_dir, "v_bacba.pt"), "wb") as f:
                f.write(b"dummy")

            script = """
            [Người dẫn chuyện]: Ngày xửa ngày xưa có một ngôi làng nhỏ.
            [Bác Ba]: Này cháu, trời sắp đổ mưa rồi đấy!
            #1 [Người dẫn chuyện tiếp]: Cơn mưa rào bất chợt ập xuống.
            """

            characters = [
                {"id": 1, "name": "Người dẫn chuyện", "voice_name": "v_narrator", "speed": 1.0, "emotion": "Dẫn chuyện"},
                {"id": 2, "name": "Bác Ba", "voice_name": "v_bacba", "speed": 0.95, "emotion": "podcast_warm"}
            ]

            fake_client = MagicMock()
            fake_client.is_configured.return_value = True
            # Return 0.5s of int16 audio (12000 samples at 24000 Hz)
            fake_client.generate.return_value = (np.zeros(12000, dtype=np.int16), 24000)

            with patch("omnivoice.mcp.core.get_colab_client", return_value=fake_client), \
                 patch("omnivoice.mcp.core.get_voices_dir", return_value=voices_dir), \
                 patch("omnivoice.mcp.core.get_outputs_dir", return_value=out_dir), \
                 patch("torch.load", return_value=SimpleNamespace(ref_text="test", ref_rms=0.1)):

                res = api_synthesize_studio_story(
                    story_script=script,
                    characters=characters,
                    output_dir=out_dir,
                    naming_format="seq_name_turn",
                    merge_master=True,
                    pause_duration=0.20
                )

                self.assertEqual(res["status"], "success")
                self.assertEqual(res["total_segments"], 3)
                self.assertEqual(len(res["individual_files"]), 3)
                self.assertTrue(os.path.exists(res["master_audio_path"]))
                for fpath in res["individual_files"]:
                    self.assertTrue(os.path.exists(fpath))

    def test_mcp_server_has_all_17_tools(self):
        # Ensure fastmcp server registered all 17 tools
        tools = mcp._tool_manager._tools
        self.assertIn("list_voices", tools)
        self.assertIn("get_voice_info", tools)
        self.assertIn("create_voice_standard", tools)
        self.assertIn("cross_lingual_clone", tools)
        self.assertIn("mix_voice_morph", tools)
        self.assertIn("mix_voice_blend", tools)
        self.assertIn("delete_voice", tools)
        self.assertIn("rename_voice", tools)
        self.assertIn("export_voices_zip", tools)
        self.assertIn("import_voices", tools)
        self.assertIn("synthesize_text", tools)
        self.assertIn("synthesize_srt", tools)
        self.assertIn("synthesize_dialogue", tools)
        self.assertIn("synthesize_studio_story", tools)
        self.assertIn("get_non_verbal_library", tools)
        self.assertIn("manage_pronunciation_lexicon", tools)
        self.assertIn("get_system_status", tools)
        self.assertIn("set_colab_url", tools)
        self.assertIn("purge_gpu_cache", tools)
        self.assertEqual(len(tools), 19)


if __name__ == "__main__":
    unittest.main()
