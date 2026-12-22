import os
import sys
import unittest

# Ensure project root is in path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from PySide6.QtWidgets import QApplication
from omnivoice_desktop import MultiSpeakerStudioWorker, WorkflowWidget


class TestMultiSpeakerStudioScriptParser(unittest.TestCase):
    def test_parse_sample_script(self):
        sample_script = """
#1 Most people sleep about eight hours a night. That's one-third of your life gone.
#1 Some rare people, with a lucky gene, feel fine on six.
#1 You? Zero hours of sleep. Not one minute. Ever. So what happens?
#1 Amazing. And awful. Usually both at once.
#1 Your name is Theo. You're sixteen. Tonight, like every night, you're awake.
#3 Goodnight, Theo.
#2 Night, Mia.
#1 She means it. You just nod.
#1 Here's how it works.
#2 It's just hot bean water.
#3 Did you do my math?
#2 It's two a.m. What else would I do?
#5 Fascinating. Could I keep him... for a year?
#4 Absolutely not.
"""
        segments = MultiSpeakerStudioWorker.parse_script(sample_script)
        self.assertEqual(len(segments), 14)

        # Global sequence check
        for idx, seg in enumerate(segments):
            self.assertEqual(seg['global_seq'], idx + 1)

        # First 5 lines belong to speaker 1 with turn_idx 1..5
        for i in range(5):
            self.assertEqual(segments[i]['speaker_id'], 1)
            self.assertEqual(segments[i]['turn_idx'], i + 1)

        # Line 6: #3 Goodnight, Theo. -> Speaker 3, turn 1
        self.assertEqual(segments[5]['speaker_id'], 3)
        self.assertEqual(segments[5]['turn_idx'], 1)
        self.assertEqual(segments[5]['text'], "Goodnight, Theo.")

        # Line 7: #2 Night, Mia. -> Speaker 2, turn 1
        self.assertEqual(segments[6]['speaker_id'], 2)
        self.assertEqual(segments[6]['turn_idx'], 1)
        self.assertEqual(segments[6]['text'], "Night, Mia.")

        # Line 8: #1 She means it. You just nod. -> Speaker 1, turn 6
        self.assertEqual(segments[7]['speaker_id'], 1)
        self.assertEqual(segments[7]['turn_idx'], 6)

        # Line 13: #5 Fascinating... -> Speaker 5, turn 1
        self.assertEqual(segments[12]['speaker_id'], 5)
        self.assertEqual(segments[12]['turn_idx'], 1)

        # Line 14: #4 Absolutely not. -> Speaker 4, turn 1
        self.assertEqual(segments[13]['speaker_id'], 4)
        self.assertEqual(segments[13]['turn_idx'], 1)

    def test_continuation_lines_without_prefix(self):
        text = """
#1 First sentence by speaker 1.
Second sentence continuing speaker 1.
#2 Speaker 2 starts here.
Another line by speaker 2.
"""
        segments = MultiSpeakerStudioWorker.parse_script(text)
        self.assertEqual(len(segments), 4)
        self.assertEqual(segments[0]['speaker_id'], 1)
        self.assertEqual(segments[0]['turn_idx'], 1)
        self.assertEqual(segments[1]['speaker_id'], 1)
        self.assertEqual(segments[1]['turn_idx'], 2)
        self.assertEqual(segments[2]['speaker_id'], 2)
        self.assertEqual(segments[2]['turn_idx'], 1)
        self.assertEqual(segments[3]['speaker_id'], 2)
        self.assertEqual(segments[3]['turn_idx'], 2)

    def test_bracketed_and_colon_syntax(self):
        text = """
[#1] Bracketed format
[Speaker 2] Bracketed speaker format
3: Colon format
#4: Hash and colon format
"""
        segments = MultiSpeakerStudioWorker.parse_script(text)
        self.assertEqual(len(segments), 4)
        self.assertEqual(segments[0]['speaker_id'], 1)
        self.assertEqual(segments[0]['text'], "Bracketed format")
        self.assertEqual(segments[1]['speaker_id'], 2)
        self.assertEqual(segments[1]['text'], "Bracketed speaker format")
        self.assertEqual(segments[2]['speaker_id'], 3)
        self.assertEqual(segments[2]['text'], "Colon format")
        self.assertEqual(segments[3]['speaker_id'], 4)
        self.assertEqual(segments[3]['text'], "Hash and colon format")


class TestMultiSpeakerStudioUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self):
        self.wf = WorkflowWidget(workflow_id=1, workflow_name="Studio Test Session")

    def test_tab_structure_and_navigation(self):
        # Tabs should be 4: Voice clone (0), Voice srt (1), Multi-speaker (2), Multi-speaker-Studio (3)
        self.assertEqual(self.wf.tabs.count(), 4)
        self.assertEqual(self.wf.tabs.tabText(3), "Multi-speaker-Studio")

        # Switching to tab index 3
        self.wf.switch_tab(3)
        self.assertEqual(self.wf.tabs.currentIndex(), 3)
        self.assertTrue(self.wf.btn_tab_studio.isChecked())
        self.assertFalse(self.wf.btn_tab_clone.isChecked())
        self.assertFalse(self.wf.btn_tab_multi.isChecked())

    def test_roster_defaults_and_add_character(self):
        # Table column count should be 5
        self.assertEqual(self.wf.table_studio_roster.columnCount(), 5)
        headers = [self.wf.table_studio_roster.horizontalHeaderItem(i).text() for i in range(5)]
        self.assertEqual(headers, ["ID", "Giọng Mẫu (.pt)", "Tốc Độ", "Cảm Xúc / Phong Cách", "Xóa"])

        # Initial defaults should have 3 rows (#1, #2, #3)
        self.assertEqual(self.wf.table_studio_roster.rowCount(), 3)
        item0 = self.wf.table_studio_roster.item(0, 0)
        self.assertEqual(item0.text(), "#1")

        # Add a character (#4) with custom speed and instruct
        self.wf.add_studio_roster_row(char_id=4, speed=1.1, instruct="Giọng bác sĩ")
        self.assertEqual(self.wf.table_studio_roster.rowCount(), 4)
        item3 = self.wf.table_studio_roster.item(3, 0)
        self.assertEqual(item3.text(), "#4")

        # Verify StudioComboBox and completer disabled (Unikey-safe)
        w_voice = self.wf.table_studio_roster.cellWidget(3, 1)
        w_speed = self.wf.table_studio_roster.cellWidget(3, 2)
        w_inst = self.wf.table_studio_roster.cellWidget(3, 3)
        self.assertIsNone(w_speed.completer())
        self.assertIsNone(w_inst.completer())

        # Verify get_studio_roster_data
        data = self.wf.get_studio_roster_data()
        self.assertEqual(len(data), 4)
        self.assertEqual(data[3]["id"], 4)
        self.assertTrue(len(data[3]["name"]) > 0)
        self.assertAlmostEqual(data[3]["speed"], 1.1, places=2)
        self.assertEqual(data[3]["instruct"], "Giọng bác sĩ")
        # Row 0 default emotion "Mặc định (Tự nhiên)" should resolve to empty instruct
        self.assertEqual(data[0]["instruct"], "")

        # Verify delete row button at col 4
        btn_del = self.wf.table_studio_roster.cellWidget(3, 4)
        self.assertIsNotNone(btn_del)
        self.assertIn(btn_del.text(), ["×", "✕"])
        self.wf.remove_studio_roster_row(3)
        self.assertEqual(self.wf.table_studio_roster.rowCount(), 3)

    def test_realtime_stats_and_missing_warning(self):
        # Script with #1, #2, #5
        self.wf.txt_studio_script.setPlainText("#1 Hello Theo.\n#2 Hey there.\n#5 Unknown character speaking.")
        stats = self.wf.lbl_studio_stats.text()
        self.assertIn("Dòng thoại: 3", stats)
        self.assertIn("#1, #2, #5", stats)
        # Default roster only has #1, #2, #3, so #5 should be flagged as unassigned
        self.assertIn("⚠️ Chưa phân vai: #5", stats)

    def test_serialization_to_dict_and_from_dict(self):
        self.wf.txt_studio_script.setPlainText("#1 Line one\n#2 Line two")
        self.wf.cb_studio_naming.setCurrentIndex(1)
        self.wf.chk_studio_merge.setChecked(False)
        self.wf.spin_studio_pause.setValue(0.75)

        saved_data = self.wf.to_dict()
        # Kịch bản thô không lưu lại trong cấu hình để khi mở app luôn mới tinh
        self.assertEqual(saved_data["studio_script"], "")
        self.assertEqual(saved_data["studio_naming"], 1)
        self.assertEqual(saved_data["studio_merge"], False)
        self.assertEqual(saved_data["studio_pause"], 0.75)
        self.assertIsInstance(saved_data["studio_roster"], list)

        # Restore into a fresh workflow widget (kịch bản được xóa sạch khi mở app)
        wf2 = WorkflowWidget(workflow_id=2, workflow_name="Restored Session")
        wf2.from_dict(saved_data)
        self.assertEqual(wf2.txt_studio_script.toPlainText(), "")
        self.assertEqual(wf2.cb_studio_naming.currentIndex(), 1)
        self.assertEqual(wf2.chk_studio_merge.isChecked(), False)
        self.assertAlmostEqual(wf2.spin_studio_pause.value(), 0.75, places=2)

    def test_studio_ui_splitter_presets_and_emotion_mapping(self):
        # 1. Verify QSplitter layout across all 4 tabs
        self.assertTrue(hasattr(self.wf, "clone_splitter"))
        self.assertEqual(self.wf.clone_splitter.count(), 2)
        self.assertTrue(hasattr(self.wf, "srt_splitter"))
        self.assertEqual(self.wf.srt_splitter.count(), 2)
        self.assertTrue(hasattr(self.wf, "podcast_splitter"))
        self.assertEqual(self.wf.podcast_splitter.count(), 2)
        self.assertTrue(hasattr(self.wf, "studio_splitter"))
        self.assertEqual(self.wf.studio_splitter.count(), 2)
        self.assertTrue(hasattr(self.wf, "studio_right_splitter"))
        self.assertEqual(self.wf.studio_right_splitter.count(), 2)
        self.assertTrue(hasattr(self.wf, "roster_header_frame"))
        self.assertEqual(self.wf.roster_header_frame.height(), 32)
        self.assertFalse(self.wf.table_studio_roster.horizontalHeader().isVisible())
        self.assertTrue(os.path.exists(os.path.join("user_data", "omnivoice", "assets", "chevron_down.png")))

        # Test auto-populate 10 characters from script & 1-click speed sync
        self.wf.reset_studio_roster_defaults()
        cb_sp_0 = self.wf.table_studio_roster.cellWidget(0, 2)
        cb_sp_0.setCurrentText("0.95x")
        script_10 = "\n".join(f"#{i} Dialogue line for speaker {i}." for i in range(1, 11))
        self.wf.txt_studio_script.setPlainText(script_10)
        self.wf.auto_populate_studio_roster_from_script()
        self.assertEqual(self.wf.table_studio_roster.rowCount(), 10)
        self.assertIn("Tổng: 10 giọng", self.wf.lbl_studio_roster_count.text())

        # Change row 1 speed to 1.2x, then sync all from row 0 (0.95x)
        self.wf.table_studio_roster.cellWidget(1, 2).setCurrentText("1.2x")
        self.wf.sync_studio_roster_speed_from_first()
        for r in range(10):
            self.assertEqual(self.wf.table_studio_roster.cellWidget(r, 2).currentText(), "0.95x")

        # 2. Add characters with diverse speeds and legacy/preset emotions
        self.wf.table_studio_roster.setRowCount(0)
        # Char 1: speed 0.8 -> should match "0.8x", emotion "Dẫn chuyện"
        self.wf.add_studio_roster_row(char_id=1, name="Narrator", speed=0.8, instruct="Dẫn chuyện")
        # Char 2: legacy emotion string "Trầm ấm, truyền cảm (Dẫn chuyện)" -> normalized to "Dẫn chuyện"
        self.wf.add_studio_roster_row(char_id=2, name="Hero", speed=1.05, instruct="Trầm ấm, truyền cảm (Dẫn chuyện)")
        # Char 3: emotion "Mặc định" -> should resolve to empty string
        self.wf.add_studio_roster_row(char_id=3, name="Mia", speed=1.2, instruct="Mặc định")

        data = self.wf.get_studio_roster_data()
        self.assertEqual(len(data), 3)

        # Check Char 1
        self.assertAlmostEqual(data[0]["speed"], 0.8, places=2)
        self.assertEqual(data[0]["instruct"], "Dẫn chuyện")

        # Check Char 2 normalized from legacy
        self.assertAlmostEqual(data[1]["speed"], 1.05, places=2)
        self.assertEqual(data[1]["instruct"], "Dẫn chuyện")

        # Check Char 3 default empty
        self.assertAlmostEqual(data[2]["speed"], 1.2, places=2)
        self.assertEqual(data[2]["instruct"], "")

        # Verify combobox widget behavior
        cb_speed_0 = self.wf.table_studio_roster.cellWidget(0, 2)
        cb_inst_0 = self.wf.table_studio_roster.cellWidget(0, 3)
        self.assertFalse(cb_speed_0.isEditable())
        self.assertFalse(cb_inst_0.isEditable())
        self.assertEqual(cb_speed_0.currentText(), "0.8x")
        self.assertEqual(cb_inst_0.currentText(), "Dẫn chuyện")

        # Verify wheelEvent does NOT accidentally change StudioComboBox selection or scroll table_studio_roster
        from PySide6.QtCore import Qt, QPointF
        from PySide6.QtGui import QWheelEvent
        for extra_id in range(4, 10):
            self.wf.add_studio_roster_row(char_id=extra_id, speed=1.0, instruct="", save_config=False)
        self.wf.table_studio_roster.scrollToTop()
        initial_scroll = self.wf.table_studio_roster.verticalScrollBar().value()

        ev = QWheelEvent(
            QPointF(10, 10), QPointF(10, 10),
            QPointF(0, -120).toPoint(), QPointF(0, -120).toPoint(),
            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False
        )
        QApplication.sendEvent(cb_speed_0, ev)
        QApplication.sendEvent(cb_inst_0, ev)
        self.assertEqual(cb_speed_0.currentText(), "0.8x")
        self.assertEqual(cb_inst_0.currentText(), "Dẫn chuyện")
        self.assertFalse(self.wf.table_studio_roster.hasAutoScroll())

        # Verify LiquidMessageBox instantiation across all 4 alert types + clean flat layout
        from omnivoice.gui.styles import LiquidMessageBox, _StatusBadgeWidget
        from PySide6.QtWidgets import QMessageBox, QFrame
        for kind in ("information", "warning", "critical", "question"):
            dlg = LiquidMessageBox(kind, "Test Title", "Test Message Body", parent=self.wf)
            self.assertEqual(dlg.kind, kind)
            self.assertIsNone(dlg.findChild(QFrame, "liquidMsgCard"))
            self.assertIsNotNone(dlg.findChild(QFrame, "studioMsgFooter"))
            self.assertIsNotNone(dlg.findChild(_StatusBadgeWidget))
            dlg.close()
        dlg_succ = LiquidMessageBox(
            "information",
            "🎉 Hoàn Thành · ENGLISH-SPEAK",
            "[ENGLISH-SPEAK] Đã tạo âm thanh thành công!",
            parent=self.wf,
        )
        self.assertEqual(dlg_succ.visual_kind, "success")
        dlg_succ.close()
        dlg_q = LiquidMessageBox("question", "Confirm", "Proceed?", parent=self.wf)
        dlg_q._on_yes()
        self.assertEqual(dlg_q.result_button, QMessageBox.Yes)

    def test_split_and_merge_across_clone_srt_and_podcast_tabs(self):
        import tempfile
        import numpy as np
        from omnivoice_desktop import SynthesisWorker, SrtSynthesisWorker, MultiSpeakerSynthesisWorker

        # 1. Verify strict 1-of-2 mutual exclusion on Voice Clone, Voice SRT, and Multi-speaker
        self.assertTrue(self.wf.chk_clone_merge.isChecked())
        self.assertFalse(self.wf.chk_clone_split.isChecked())
        # Checking split must automatically uncheck merge (never both checked)
        self.wf.chk_clone_split.setChecked(True)
        self.assertTrue(self.wf.chk_clone_split.isChecked())
        self.assertFalse(self.wf.chk_clone_merge.isChecked())
        self.assertTrue(self.wf.cb_clone_naming.isEnabled())
        # Checking merge must automatically uncheck split
        self.wf.chk_clone_merge.setChecked(True)
        self.assertTrue(self.wf.chk_clone_merge.isChecked())
        self.assertFalse(self.wf.chk_clone_split.isChecked())
        self.assertFalse(self.wf.cb_clone_naming.isEnabled())
        # Unchecking merge must automatically check split
        self.wf.chk_clone_merge.setChecked(False)
        self.assertTrue(self.wf.chk_clone_split.isChecked())
        self.assertFalse(self.wf.chk_clone_merge.isChecked())

        self.assertTrue(self.wf.chk_srt_merge.isChecked())
        self.assertFalse(self.wf.chk_srt_split.isChecked())
        self.wf.chk_srt_split.setChecked(True)
        self.assertTrue(self.wf.chk_srt_split.isChecked())
        self.assertFalse(self.wf.chk_srt_merge.isChecked())
        self.assertTrue(self.wf.cb_srt_naming.isEnabled())

        self.assertTrue(self.wf.chk_multi_merge.isChecked())
        self.assertFalse(self.wf.chk_multi_split.isChecked())
        self.wf.chk_multi_split.setChecked(True)
        self.assertTrue(self.wf.chk_multi_split.isChecked())
        self.assertFalse(self.wf.chk_multi_merge.isChecked())
        self.assertTrue(self.wf.cb_multi_naming.isEnabled())

        # Verify serialization round-trip (including clone_split_mode)
        self.wf.cb_clone_split_mode.setCurrentIndex(1)
        self.wf.cb_clone_naming.setCurrentIndex(1)
        self.wf.cb_srt_naming.setCurrentIndex(1)
        self.wf.cb_multi_naming.setCurrentIndex(1)
        saved = self.wf.to_dict()
        self.assertEqual(saved["clone_split_mode"], "line")
        wf_restored = WorkflowWidget(workflow_id=9, workflow_name="Split Restore Test")
        wf_restored.from_dict(saved)
        self.assertFalse(wf_restored.chk_clone_merge.isChecked())
        self.assertTrue(wf_restored.chk_clone_split.isChecked())
        self.assertEqual(wf_restored.cb_clone_split_mode.currentData(), "line")
        self.assertEqual(wf_restored.cb_clone_naming.currentIndex(), 1)
        self.assertFalse(wf_restored.chk_srt_merge.isChecked())
        self.assertTrue(wf_restored.chk_srt_split.isChecked())
        self.assertEqual(wf_restored.cb_srt_naming.currentIndex(), 1)
        self.assertFalse(wf_restored.chk_multi_merge.isChecked())
        self.assertTrue(wf_restored.chk_multi_split.isChecked())
        self.assertEqual(wf_restored.cb_multi_naming.currentIndex(), 1)

        # Verify SynthesisWorker.parse_text_segments sentence vs line mode on multi-paragraph script
        multi_para_script = "Câu một đoạn một. Câu hai đoạn một.\nCâu ba đoạn hai. Câu bốn đoạn hai."
        self.assertEqual(
            SynthesisWorker.parse_text_segments(multi_para_script, split_mode="sentence"),
            ["Câu một đoạn một.", "Câu hai đoạn một.", "Câu ba đoạn hai.", "Câu bốn đoạn hai."],
        )
        self.assertEqual(
            SynthesisWorker.parse_text_segments(multi_para_script, split_mode="line"),
            ["Câu một đoạn một. Câu hai đoạn một.", "Câu ba đoạn hai. Câu bốn đoạn hai."],
        )

        # 2. Verify Workers in Split-Only and Split+Merge modes
        class DummyUnifiedClient:
            def generate(self, text, **kwargs):
                sr = 24000
                return np.zeros(int(0.1 * sr), dtype=np.int16), sr

            def generate_studio_batch(self, items, voices_prompts, **kwargs):
                sr = 24000
                return [(np.zeros(int(0.1 * sr), dtype=np.float32), sr) for _ in items]

            def generate_srt_batch(self, blocks, **kwargs):
                sr = 24000
                return [(np.zeros(int(0.1 * sr), dtype=np.float32), sr) for _ in blocks]

        dummy_client = DummyUnifiedClient()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # A. Voice Clone Worker (Split-only mode, 3 lines)
            clone_dir = os.path.join(tmp_dir, "clone_split")
            w_clone = SynthesisWorker(
                text="First clone sentence.\nSecond clone sentence.\nThird clone sentence.",
                kwargs={"voice_clone_prompt": object()},
                colab_client=dummy_client,
                split_files=True,
                merge_master=False,
                output_dir=clone_dir,
                naming_format="seq_name_turn",
                voice_name="nu-1-en",
            )
            res_clone = {}
            w_clone.finished.connect(lambda wav, sr, err: res_clone.update({"wav": wav, "sr": sr, "err": err}))
            w_clone.run()
            self.assertEqual(res_clone["err"], "")
            self.assertEqual(len(res_clone["wav"]), 0)  # No master audio in split-only mode
            self.assertEqual(len(w_clone.generated_files), 3)
            self.assertTrue(os.path.basename(w_clone.generated_files[0]).startswith("001_nu-1-en_1.wav"))

            # B. Voice SRT Worker (Split + Merge mode, 2 SRT blocks)
            srt_dir = os.path.join(tmp_dir, "srt_split")
            srt_sample = (
                "1\n00:00:00,000 --> 00:00:01,000\nHello subtitle one.\n\n"
                "2\n00:00:01,500 --> 00:00:02,500\nHello subtitle two.\n"
            )
            w_srt = SrtSynthesisWorker(
                srt_text=srt_sample,
                voice_clone_prompt=object(),
                kwargs={},
                colab_client=dummy_client,
                split_files=True,
                merge_master=True,
                output_dir=srt_dir,
                naming_format="name_turn",
                voice_name="nam-1-en",
            )
            res_srt = {}
            w_srt.finished.connect(lambda wav, sr, err: res_srt.update({"wav": wav, "sr": sr, "err": err}))
            w_srt.run()
            self.assertEqual(res_srt["err"], "")
            self.assertGreater(len(res_srt["wav"]), 0)  # Master audio also generated
            self.assertEqual(len(w_srt.generated_files), 2)
            self.assertEqual(os.path.basename(w_srt.generated_files[0]), "nam-1-en_1.wav")
            self.assertEqual(os.path.basename(w_srt.generated_files[1]), "nam-1-en_2.wav")

            # C. Multi-speaker Podcast Worker (Split-only mode, 3 turns across 2 speakers)
            pod_dir = os.path.join(tmp_dir, "pod_split")
            import torch
            p1_file = os.path.join(tmp_dir, "nu-2-en.pt")
            p2_file = os.path.join(tmp_dir, "nam-2-en.pt")
            torch.save({"dummy": 1}, p1_file)
            torch.save({"dummy": 2}, p2_file)
            w_pod = MultiSpeakerSynthesisWorker(
                text="[Speaker 1] Welcome to the show.\n[Speaker 2] Thanks for having me.\n[Speaker 1] Let us begin.",
                spk1_path=p1_file,
                spk2_path=p2_file,
                pause_duration=0.3,
                kwargs={},
                colab_client=dummy_client,
                split_files=True,
                merge_master=False,
                output_dir=pod_dir,
                naming_format="seq_name_turn",
                spk1_name="nu-2-en",
                spk2_name="nam-2-en",
            )
            res_pod = {}
            w_pod.finished.connect(lambda wav, sr, err: res_pod.update({"wav": wav, "sr": sr, "err": err}))
            w_pod.run()
            self.assertEqual(res_pod["err"], "")
            self.assertEqual(len(res_pod["wav"]), 0)
            self.assertEqual(len(w_pod.generated_files), 3)
            self.assertEqual(os.path.basename(w_pod.generated_files[0]), "001_nu-2-en_1.wav")
            self.assertEqual(os.path.basename(w_pod.generated_files[1]), "002_nam-2-en_1.wav")
            self.assertEqual(os.path.basename(w_pod.generated_files[2]), "003_nu-2-en_2.wav")

    def test_studio_worker_batch_16_execution(self):
        import tempfile
        import numpy as np

        class DummyBatchClient:
            def __init__(self):
                self.batch_calls = []

            def generate_studio_batch(self, items, voices_prompts, **kwargs):
                self.batch_calls.append(len(items))
                sr = 24000
                return [(np.zeros(int(0.1 * sr), dtype=np.float32), sr) for _ in items]

        # Build a 70-line script across #1, #2, #3 (where #2 and #3 share the same voice name to test collision protection)
        lines = []
        for i in range(70):
            spk = (i % 3) + 1
            lines.append(f"#{spk} Dialogue line number {i + 1}.")
        script_text = "\n".join(lines)

        roster = [
            {"id": 1, "name": "nu-1-en", "voice": "nu-1-en", "voice_path": "", "speed": 0.95, "instruct": ""},
            {"id": 2, "name": "nam-1-en", "voice": "nam-1-en", "voice_path": "", "speed": 0.95, "instruct": "Vui tươi"},
            {"id": 3, "name": "nam-1-en", "voice": "nam-1-en", "voice_path": "", "speed": 0.95, "instruct": "Dẫn chuyện"},
        ]
        client = DummyBatchClient()
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = MultiSpeakerStudioWorker(
                text=script_text,
                roster=roster,
                output_dir=tmp_dir,
                naming_format="name_turn",
                merge_full=True,
                pause_duration=0.2,
                kwargs={},
                colab_client=client,
            )
            results_holder = {}
            worker.finished.connect(lambda files, master, err: results_holder.update({"files": files, "master": master, "err": err}))
            worker.run()

            self.assertEqual(results_holder.get("err"), "")
            # 70 lines with studio_batch_size=64 -> should make exactly 2 batch calls: [64, 6]
            self.assertEqual(client.batch_calls, [64, 6])
            # All 70 files should have unique filenames without overwriting even though #2 and #3 share 'nam-1-en'
            gen_files = results_holder.get("files", [])
            self.assertEqual(len(gen_files), 70)
            self.assertEqual(len(set(gen_files)), 70)
            self.assertTrue(os.path.exists(results_holder.get("master", "")))

    def test_create_voice_dialog_layout_and_fast_workflow_init(self):
        from omnivoice.gui.dialogs.create_voice_dialog import CreateVoiceDialog
        from omnivoice.gui.workflow_widget import WorkflowWidget

        # 1. Verify lazy QMediaPlayer initialization on WorkflowWidget
        wf = WorkflowWidget(99, "Fast_WF")
        self.assertIsNone(wf.studio_player)
        self.assertFalse(wf._is_initializing)
        self.assertIsNotNone(wf._cached_voice_names)

        # 2. Verify CreateVoiceDialog 3D Liquid Glass Pill Tab Navigation (4 tabs including Voice Design), zero-jump layout & MixVoice presets
        dlg = CreateVoiceDialog()
        self.assertTrue(hasattr(dlg, "btn_subtab_std"))
        self.assertTrue(hasattr(dlg, "btn_subtab_cross"))
        self.assertTrue(hasattr(dlg, "btn_subtab_mix"))
        self.assertTrue(hasattr(dlg, "btn_subtab_design"))
        self.assertFalse(dlg.subtabs.tabBar().isVisible())
        self.assertTrue(dlg._centered_once)
        self.assertFalse(dlg.txt_log.isVisible())

        dlg.switch_subtab(2)
        self.assertEqual(dlg.subtabs.currentIndex(), 2)
        self.assertTrue(dlg.btn_subtab_mix.isChecked())
        self.assertFalse(dlg.btn_subtab_std.isChecked())
        self.assertLessEqual(dlg.mix_widget.txt_calib_text.maximumHeight(), 85)
        self.assertTrue(dlg.mix_widget.chk_neural_resynth.isChecked())
        self.assertTrue(dlg.mix_widget.chk_studio_mastering.isChecked())
        self.assertEqual(dlg.mix_widget.src_stack.height(), 106)
        # Apply 1-click Anonymize preset -> switches smoothly with zero height jump
        idx_anon = dlg.mix_widget.cb_mix_preset.findData("anonymize_pro")
        self.assertGreater(idx_anon, 0)
        dlg.mix_widget.cb_mix_preset.setCurrentIndex(idx_anon)
        self.assertEqual(dlg.mix_widget.slider_pitch.value(), -24)
        self.assertEqual(dlg.mix_widget.slider_formant.value(), 90)
        self.assertEqual(dlg.mix_widget.src_stack.height(), 106)

        # Verify Tab 3: Voice Design AI (100% original voice)
        dlg.switch_subtab(3)
        self.assertEqual(dlg.subtabs.currentIndex(), 3)
        self.assertTrue(dlg.btn_subtab_design.isChecked())
        inst_str = dlg.design_widget.build_instruct_string()
        self.assertIn("male", inst_str)
        self.assertIn("northern vietnamese accent", inst_str)
        self.assertEqual(len(dlg.design_widget.btn_sel_vars), 3)

        # Verify Collapsible Log drawer toggles cleanly (without requiring visible window)
        self.assertTrue(dlg.txt_log.isHidden())
        dlg.btn_toggle_log.setChecked(True)
        dlg.toggle_log_drawer()
        self.assertFalse(dlg.txt_log.isHidden())
        dlg.btn_toggle_log.setChecked(False)
        dlg.toggle_log_drawer()
        self.assertTrue(dlg.txt_log.isHidden())
        dlg.close()

        # 3. Verify 6-voice and 10-voice Character Roster never clips #5, #6, or #10 at minimum window height (760px)
        wf.resize(1260, 520)
        wf.show()
        wf.switch_tab(3)
        for cid in range(4, 7):
            wf.add_studio_roster_row(char_id=cid, voice="nu-1-en", speed=0.95, instruct="Nghiêm nghị")
        QApplication.processEvents()

        tbl = wf.table_studio_roster
        roster_card = tbl.parentWidget()
        self.assertEqual(tbl.rowCount(), 6)
        # Table must NEVER overflow the bottom of roster_card
        self.assertLessEqual(tbl.geometry().bottom(), roster_card.rect().bottom())

        # Scroll to max bottom and verify Row #5 (index 4) and Row #6 (index 5) are 100% inside viewport
        sb = tbl.verticalScrollBar()
        sb.setValue(sb.maximum())
        QApplication.processEvents()

        rect_row5 = tbl.visualRect(tbl.model().index(4, 1))
        rect_row6 = tbl.visualRect(tbl.model().index(5, 1))
        vp_h = tbl.viewport().height()
        self.assertGreaterEqual(rect_row5.top(), 0)
        self.assertLessEqual(rect_row5.bottom(), vp_h)
        self.assertGreaterEqual(rect_row6.top(), 0)
        self.assertLessEqual(rect_row6.bottom(), vp_h)
        wf.close()

        # 4. Verify ColabClient HTML 530/1033 error translation, dynamic port script, and bounded LiquidMessageBox
        from omnivoice.utils.colab_client import ColabClient, load_colab_run_script, load_kaggle_run_script
        from omnivoice.gui.styles import LiquidMessageBox

        raw_cf_530 = (
            "<!doctype html><!--[if lt IE 7]> <html class='no-js'> <![endif]-->"
            "<head><title>Cloudflare Tunnel error | quiet-thank.trycloudflare.com | Cloudflare</title></head>"
            "<script>(function(){var a={properties:{errorCode: 1033}};})();</script>"
        )
        clean_err = ColabClient.format_colab_http_error(530, raw_cf_530)
        self.assertNotIn("<!doctype html", clean_err.lower())
        self.assertNotIn("<script", clean_err.lower())
        self.assertIn("530", clean_err)
        self.assertIn("1033", clean_err)

        self.assertIn("_find_available_port(8000)", load_colab_run_script())
        self.assertIn("_find_available_port(8000)", load_kaggle_run_script())

        msg_dlg = LiquidMessageBox("critical", "Lỗi kết nối", clean_err)
        self.assertLessEqual(msg_dlg.maximumHeight(), 440)
        msg_dlg.close()

        # 5. Verify Vietnamese compound verb 'đã khép lại' is never split with a comma by chunk_text_punctuation
        from omnivoice.utils.text import chunk_text_punctuation, _guide_vietnamese_prosody
        sample_fb = (
            "Kết quả đáng chú ý nhất của bản tin hôm nay là U17 Việt Nam đã khép lại hành trình tại World Cup sau trận thua Mali."
        )
        self.assertEqual(_guide_vietnamese_prosody(sample_fb), sample_fb)
        chunks_fb = chunk_text_punctuation(sample_fb, chunk_len=300)
        self.assertEqual(len(chunks_fb), 1)
        self.assertIn("đã khép lại hành trình", chunks_fb[0])
        self.assertNotIn("đã khép, lại", chunks_fb[0])

        # Verify English multi-line sentences (e.g. 71 chars + 92 chars) are never merged into one chunk
        en_morning = (
            "Let us begin with the most dangerous thirty minutes of your entire day.\n"
            "Because the way you enter the morning quietly decides who controls your mind until midnight."
        )
        en_chunks = chunk_text_punctuation(en_morning, chunk_len=300)
        self.assertEqual(len(en_chunks), 2)
        self.assertEqual(en_chunks[0], "Let us begin with the most dangerous thirty minutes of your entire day.")
        self.assertEqual(en_chunks[1], "Because the way you enter the morning quietly decides who controls your mind until midnight.")

        # 6. Verify Pro Studio Carbon Dark & Warm Daylight theme switcher, tokens, assets, and dialogs
        from omnivoice.gui.styles import (
            get_theme_stylesheet, get_theme_tokens, get_status_badge_stylesheet,
            ensure_ui_assets, STUDIO_DARK_STYLE, STUDIO_LIGHT_STYLE
        )
        from omnivoice.gui.dialogs import (
            AboutDialog, SettingsDialog, McpServerDialog, CreateVoiceDialog, PronunciationLexiconDialog
        )
        from omnivoice.gui.voice_library import VoiceLibraryDialog

        ensure_ui_assets(force=True)
        for fname in ("switch_off.png", "switch_off_light.png", "switch_on.png", "chevron_down.png", "chevron_down_light.png"):
            self.assertTrue(os.path.exists(os.path.join("user_data", "omnivoice", "assets", fname)))

        self.assertEqual(get_theme_stylesheet("dark"), STUDIO_DARK_STYLE)
        dark_tok = get_theme_tokens()
        self.assertFalse(dark_tok["is_light"])

        self.assertEqual(get_theme_stylesheet("light"), STUDIO_LIGHT_STYLE)
        light_tok = get_theme_tokens()
        self.assertTrue(light_tok["is_light"])
        self.assertEqual(light_tok["bg_window"], "#f1f5f9")
        self.assertEqual(light_tok["surface"], "#ffffff")
        self.assertIn("QTabBar::tab", STUDIO_LIGHT_STYLE)
        self.assertIn("QDoubleSpinBox", STUDIO_LIGHT_STYLE)
        self.assertIn("switch_off_light.png", STUDIO_LIGHT_STYLE)
        self.assertIn("#f1f5f9", get_status_badge_stylesheet("disconnected"))

        # Live refresh & dialog instantiation under Light Theme (zero dark background leakage)
        self.wf.refresh_theme_styles()
        self.assertIn("#f1f5f9", self.wf.lbl_colab_badge.styleSheet())
        for dlg_cls, args in [
            (AboutDialog, (self.wf,)),
            (SettingsDialog, ({}, self.wf)),
            (McpServerDialog, (self.wf,)),
            (CreateVoiceDialog, (self.wf,)),
            (PronunciationLexiconDialog, (self.wf,)),
            (VoiceLibraryDialog, ("", None, self.wf)),
        ]:
            dlg = dlg_cls(*args)
            dlg.close()

        get_theme_stylesheet("dark")

        # 7. Verify ColabClient DoH (DNS-over-HTTPS) resolution & urllib3 fallback hook
        import socket
        import urllib3.util.connection as u3_conn
        from unittest.mock import patch, MagicMock
        import omnivoice.utils.colab_client as cc_mod

        test_host = "fresh-tunnel-test.trycloudflare.com"
        ColabClient.invalidate_doh_cache(test_host)
        mock_doh_resp = MagicMock()
        mock_doh_resp.status_code = 200
        mock_doh_resp.json.return_value = {
            "Status": 0,
            "Answer": [{"name": test_host, "type": 1, "TTL": 300, "data": "104.16.230.132"}],
        }
        with patch.object(cc_mod.requests, "get", return_value=mock_doh_resp) as m_get:
            resolved_ip = ColabClient.resolve_host_via_doh(test_host)
            self.assertEqual(resolved_ip, "104.16.230.132")
            self.assertEqual(ColabClient.get_cached_doh_ip(test_host), "104.16.230.132")
            # Cached lookup should not trigger another HTTP request
            self.assertEqual(ColabClient.resolve_host_via_doh(test_host), "104.16.230.132")
            self.assertEqual(m_get.call_count, 1)

        # Verify urllib3 hook transparently retries via DoH IP on socket.gaierror
        ColabClient.invalidate_doh_cache(test_host)
        cc_mod._DOH_HOOK_INSTALLED = False
        fake_sock = MagicMock()
        seen_addrs = []

        def _fake_orig_conn(address, *args, **kwargs):
            seen_addrs.append(address)
            if address[0] == test_host:
                raise socket.gaierror(11001, "getaddrinfo failed")
            return fake_sock

        orig_ref = u3_conn.create_connection
        try:
            u3_conn.create_connection = _fake_orig_conn
            cc_mod._ensure_doh_urllib3_hook()
            with patch.object(cc_mod.requests, "get", return_value=mock_doh_resp):
                sock = u3_conn.create_connection((test_host, 443))
                self.assertIs(sock, fake_sock)
                self.assertEqual(seen_addrs, [(test_host, 443), ("104.16.230.132", 443)])
        finally:
            u3_conn.create_connection = orig_ref
            cc_mod._DOH_HOOK_INSTALLED = False
            ColabClient.invalidate_doh_cache(test_host)

        # 8. Verify Voice Clone clean prosody presets, defaults & workflow persistence
        self.assertEqual(self.wf.slider_pos_temp.value(), 15)
        self.assertEqual(self.wf.lbl_pos_temp.text(), "1.50")
        self.assertEqual(self.wf.slider_class_temp.value(), 0)
        self.assertEqual(self.wf.lbl_class_temp.text(), "0.00")
        self.assertEqual(self.wf.slider_steps.value(), 32)
        self.assertEqual(self.wf.slider_guidance.value(), 20)

        idx_doc = self.wf.cb_prosody_preset.findData("documentary")
        self.assertGreaterEqual(idx_doc, 0)
        self.wf.cb_prosody_preset.setCurrentIndex(idx_doc)
        self.assertEqual(self.wf.slider_pos_temp.value(), 16)
        self.assertEqual(self.wf.slider_class_temp.value(), 0)
        idx_sports = self.wf.cb_prosody_preset.findData("sports_news")
        self.wf.cb_prosody_preset.setCurrentIndex(idx_sports)
        self.assertEqual(self.wf.slider_pos_temp.value(), 30)
        self.assertEqual(self.wf.slider_class_temp.value(), 0)
        self.assertEqual(self.wf.slider_speed.value(), 105)

        saved_dict = self.wf.to_dict()
        self.assertEqual(saved_dict["pos_temp"], 3.0)
        self.assertEqual(saved_dict["class_temp"], 0.0)
        self.assertEqual(saved_dict["guidance"], 2.0)

        # High-pitch metadata instruct must NOT be silently forced on Voice Clone when txt_instruct is empty
        self.wf.txt_instruct.setText("")
        import json as _json
        import tempfile as _tf
        with _tf.TemporaryDirectory() as td:
            with open(os.path.join(td, "test_v.json"), "w", encoding="utf-8") as jf:
                _json.dump({"instruct": "high pitch"}, jf)
            kw_clean = self.wf._build_clone_synthesis_kwargs(td, "test_v")
            self.assertNotIn("instruct", kw_clean)

            with open(os.path.join(td, "test_whisper.json"), "w", encoding="utf-8") as jf:
                _json.dump({"instruct": "whisper"}, jf)
            kw_whisper = self.wf._build_clone_synthesis_kwargs(td, "test_whisper")
            self.assertEqual(kw_whisper.get("instruct"), "whisper")

        # Auto language (None) keeps payload['language'] as None for server-side per-chunk routing,
        # while explicit language='Vietnamese' forwards 'Vietnamese' in the payload
        cc_lang = ColabClient("https://dummy.trycloudflare.com")
        captured_payloads = []

        def _post_capture(url, json=None, timeout=None):
            captured_payloads.append((url, json))
            r = MagicMock()
            r.status_code = 200
            if url.endswith("/submit_studio_batch"):
                r.json.return_value = {"task_id": "t1"}
            elif url.endswith("/task_clear/t1"):
                r.json.return_value = {"ok": True}
            else:
                r.json.return_value = {"success": True, "results": [{"audio_base64": ""}], "sampling_rate": 24000}
            return r

        def _get_status(url, timeout=None):
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {"status": "completed", "result": {"results": [{"audio_base64": ""}], "sampling_rate": 24000}}
            return r

        with patch.object(cc_mod.requests, "post", side_effect=_post_capture), \
             patch.object(cc_mod.requests, "get", side_effect=_get_status):
            cc_lang.generate_studio_batch(
                [{"text": "Bản tin bóng đá hôm nay rất hấp dẫn.", "voice_key": "k1", "speed": 1.0}],
                {},
                language="Vietnamese",
            )
            cc_lang.generate_studio_batch(
                [{"text": "Welcome to today football news.", "voice_key": "k1", "speed": 1.0}],
                {},
                language=None,
            )

        submit_payloads = [p for u, p in captured_payloads if u.endswith("/submit_studio_batch")]
        self.assertEqual(len(submit_payloads), 2)
        self.assertEqual(submit_payloads[0]["language"], "Vietnamese")
        self.assertIsNone(submit_payloads[1]["language"])

        # Colab & Kaggle run scripts use g-group-ai-lab/g-omnivoice, single-breath chunking (350/230), Adaptive Batch 64 + OOM Safeguard, Fast ASR Dataset + v15 Watchdog & Voice Design
        from omnivoice.utils.colab_client import EXPECTED_SERVER_VERSION, get_colab_batch_size, ColabClient
        colab_src = load_colab_run_script()
        kaggle_src = load_kaggle_run_script()
        self.assertEqual(EXPECTED_SERVER_VERSION, "2026.12.23-gomnivoice-vn-en-v15")
        self.assertEqual(get_colab_batch_size(), 64)
        self.assertIn(f'SERVER_BUILD_VERSION = "{EXPECTED_SERVER_VERSION}"', colab_src)
        self.assertIn(f'SERVER_BUILD_VERSION = "{EXPECTED_SERVER_VERSION}"', kaggle_src)
        self.assertIn("def _keep_alive_tunnel_watchdog", colab_src)
        self.assertIn("def _keep_alive_tunnel_watchdog", kaggle_src)
        self.assertIn("TCPKeepAlive=yes", colab_src)
        self.assertIn("TCPKeepAlive=yes", kaggle_src)
        self.assertIn("prompts if any(p is not None for p in prompts) else None", colab_src)
        self.assertIn("prompts if any(p is not None for p in prompts) else None", kaggle_src)
        # Serveo 502 error message names Serveo accurately instead of blaming Cloudflare
        err_serveo = ColabClient.format_colab_http_error(502, "", "https://abc123.serveousercontent.com")
        self.assertIn("Serveo", err_serveo)
        self.assertNotIn("trycloudflare.com", err_serveo)
        # VoiceDesignWorker batch preview runs 3 variants in 1 parallel GPU call (voice_clone_prompt=None / voices_prompts={})
        import numpy as np
        from omnivoice.workers.voice_create_workers import VoiceDesignWorker
        fake_client = MagicMock()
        fake_client.generate_studio_batch.return_value = [
            (np.zeros(2400, dtype=np.float32), 24000),
            (np.zeros(2400, dtype=np.float32), 24000),
            (np.zeros(2400, dtype=np.float32), 24000),
        ]
        vd_worker = VoiceDesignWorker(
            instruct="male, middle-aged, low pitch, northern vietnamese accent",
            calib_text="Xin chào quý vị khán giả.",
            target_lang="vi",
            num_variants=3,
            action="preview",
            colab_client=fake_client,
        )
        got_vars = []
        vd_worker.variants_finished.connect(lambda vs, err: got_vars.append((vs, err)))
        vd_worker.run()
        self.assertEqual(len(got_vars), 1)
        self.assertEqual(got_vars[0][1], "")
        self.assertEqual(len(got_vars[0][0]), 3)
        self.assertTrue(fake_client.generate_studio_batch.called)
        self.assertEqual(fake_client.generate_studio_batch.call_args.kwargs.get("voices_prompts"), {})
        self.assertFalse(fake_client.generate_studio_batch.call_args.kwargs.get("auto_qa"))
        self.assertIn("_VN_NUMBER_CHAIN_WORDS", colab_src)
        self.assertIn("_VN_NUMBER_CHAIN_WORDS", kaggle_src)
        self.assertIn("_VN_NON_INITIAL_PREV_WORDS", colab_src)
        self.assertIn("_VN_NON_INITIAL_PREV_WORDS", kaggle_src)
        self.assertIn('garbled_year(19xx)', colab_src)
        self.assertIn('garbled_year(19xx)', kaggle_src)
        self.assertIn('"ai", "va",', colab_src)
        self.assertIn('"ai", "va",', kaggle_src)
        self.assertIn("min_lead_samples = int(min(pre_buffer_s, 0.035) * sr)", colab_src)
        self.assertIn("min_lead_samples = int(min(pre_buffer_s, 0.035) * sr)", kaggle_src)
        self.assertIn("position_temperature=1.15,", colab_src)
        self.assertIn("position_temperature=1.15,", kaggle_src)
        self.assertIn("def _start_ssh_fallback_tunnel", colab_src)
        self.assertIn("def _start_ssh_fallback_tunnel", kaggle_src)
        self.assertIn("def _start_public_tunnel", colab_src)
        self.assertIn("def _start_public_tunnel", kaggle_src)
        self.assertIn("nokey@localhost.run", colab_src)
        self.assertIn("nokey@localhost.run", kaggle_src)
        self.assertIn('h_data.get("status") == "ready"', colab_src)
        self.assertIn('h_data.get("status") == "ready"', kaggle_src)
        self.assertIn("_install_fast_iterative_patch", colab_src)
        self.assertIn("_install_fast_iterative_patch", kaggle_src)
        self.assertIn('attn_implementation="sdpa"', colab_src)
        self.assertIn('attn_implementation="sdpa"', kaggle_src)
        self.assertIn("whisper_candidates =", colab_src)
        self.assertIn("whisper_candidates =", kaggle_src)
        self.assertIn("perf_summary", colab_src)
        self.assertIn("perf_summary", kaggle_src)
        self.assertIn("_AsrMemDataset", colab_src)
        self.assertIn("_AsrMemDataset", kaggle_src)
        self.assertIn("for cap in (64, 32, 16, 8):", colab_src)
        self.assertIn("for cap in (64, 32, 16, 8):", kaggle_src)
        self.assertIn("[Auto-QA Whisper] OOM", colab_src)
        self.assertIn("[Auto-QA Whisper] OOM", kaggle_src)
        self.assertIn("char_budget = 14500", colab_src)
        self.assertIn("char_budget = 14500", kaggle_src)
        self.assertIn("[GPU Batch]", colab_src)
        self.assertIn("[GPU Batch]", kaggle_src)
        self.assertIn("sau 10 lần thử Cloudflare + 3 kênh dự phòng", colab_src)
        self.assertIn("sau 10 lần thử Cloudflare + 3 kênh dự phòng", kaggle_src)
        self.assertIn("429 Too Many Requests từ Cloudflare", colab_src)
        self.assertIn("429 Too Many Requests từ Cloudflare", kaggle_src)
        self.assertIn("min_gap_s: float = 0.33", colab_src)
        self.assertIn("min_gap_s: float = 0.33", kaggle_src)
        self.assertIn("_release_cuda_vram", colab_src)
        self.assertIn("_release_cuda_vram", kaggle_src)
        self.assertIn("_pack_adaptive_gpu_batches", colab_src)
        self.assertIn("_pack_adaptive_gpu_batches", kaggle_src)
        self.assertIn("studio_batch_size = 64", colab_src)
        self.assertIn("studio_batch_size = 64", kaggle_src)
        self.assertIn("demucs", colab_src)
        self.assertIn("demucs", kaggle_src)
        self.assertIn("_separate_vocals_from_music", colab_src)
        self.assertIn("_separate_vocals_from_music", kaggle_src)
        self.assertIn("pre_buffer_s=0.075", colab_src)
        self.assertIn("pre_buffer_s=0.075", kaggle_src)
        self.assertIn("_qa_detect_pitch_glitches", colab_src)
        self.assertIn("_qa_detect_pitch_glitches", kaggle_src)
        self.assertIn('"g-group-ai-lab/g-omnivoice"', colab_src)
        self.assertIn('"g-group-ai-lab/g-omnivoice"', kaggle_src)
        self.assertNotIn('"k2-fsa/OmniVoice"', colab_src)
        self.assertNotIn('"k2-fsa/OmniVoice"', kaggle_src)
        self.assertEqual(self.wf.cb_lang.currentText(), "Auto")
        self.assertIn("mid_sil=260", colab_src)
        self.assertIn("mid_sil=260", kaggle_src)
        self.assertIn("keep_mid_sil=135", colab_src)
        self.assertIn("keep_mid_sil=135", kaggle_src)
        self.assertIn("_qa_evaluate_clip", colab_src)
        self.assertIn("_qa_evaluate_clip", kaggle_src)
        self.assertIn('"qa_warnings"', colab_src)
        self.assertIn('"qa_warnings"', kaggle_src)
        self.assertNotIn("tighten_duration", colab_src)
        self.assertNotIn("tighten_duration", kaggle_src)
        self.assertIn("short_lim = 350 if is_vi_t else 230", colab_src)
        self.assertIn("short_lim = 350 if is_vi_t else 230", kaggle_src)
        self.assertIn("p_buf, f_out = 0.035, 0.010", colab_src)
        self.assertIn("p_buf, f_out = 0.035, 0.010", kaggle_src)

        # Verify QA Review state resets cleanly on new script and updates from any SynthesisWorker (direct or queue)
        fake_w = MagicMock()
        fake_w.generated_records = [{"seq": 1, "text": "Câu mới.", "path": "a.wav", "duration": 2.0, "qa_score": 0.68, "qa_reasons": ["pitch_spike"]}]
        fake_w.kwargs = {"speed": 1.05}
        fake_w.synced_srt_path = "a.srt"
        fake_w.pause_duration = 0.2
        fake_w.qa_warnings = [{"seq": 1, "score": 0.68, "reasons": ["pitch_spike"]}]
        self.wf._update_qa_review_from_worker(fake_w)
        self.assertTrue(self.wf.btn_qa_review.isEnabled())
        self.assertIn("1 Câu QA", self.wf.btn_qa_review.text())
        self.wf._reset_qa_review_state()
        self.assertFalse(self.wf.btn_qa_review.isEnabled())
        self.assertEqual(self.wf._last_generated_records, [])

        # Verify Auto-QA UI toggle default & workflow persistence
        self.assertTrue(self.wf.chk_auto_qa.isChecked())
        self.wf.chk_auto_qa.setChecked(False)
        saved_qa = self.wf.to_dict()
        self.assertFalse(saved_qa["auto_qa"])
        wf_qa = WorkflowWidget(workflow_id=12, workflow_name="QA Restore Test")
        wf_qa.from_dict(saved_qa)
        self.assertFalse(wf_qa.chk_auto_qa.isChecked())
        self.wf.chk_auto_qa.setChecked(True)

        # 9. Verify Voice Lab (Create Standard, Cross-lingual, Mix Voice) & SRT/Multi-speaker consistency
        import torch
        from omnivoice.models.config import VoiceClonePrompt
        from omnivoice.utils.voice_utils import (
            blend_prompts, filter_clone_metadata_instruct, VALID_OMNIVOICE_INSTRUCTS
        )
        from omnivoice.gui.dialogs.create_voice_dialog import CreateVoiceDialog, MixVoiceWidget

        # blend_prompts never truncates mid-word and interleaves balanced 50/50 voices (A -> B -> A) in v15
        p_a = VoiceClonePrompt(ref_audio_tokens=torch.ones((8, 100), dtype=torch.long), ref_text="Câu mẫu giọng thứ nhất.", ref_rms=0.08)
        p_b = VoiceClonePrompt(ref_audio_tokens=torch.zeros((8, 80), dtype=torch.long), ref_text="Câu mẫu giọng thứ hai.", ref_rms=0.12)
        blended_eq = blend_prompts(p_a, p_b, ratio_a=0.5)
        self.assertEqual(blended_eq.ref_text, "Câu mẫu giọng thứ nhất. Câu mẫu giọng thứ hai. Câu mẫu giọng thứ nhất.")
        self.assertEqual(blended_eq.ref_audio_tokens.shape[-1], 280)
        blended_dom = blend_prompts(p_a, p_b, ratio_a=0.8)
        self.assertEqual(blended_dom.ref_text, "Câu mẫu giọng thứ hai. Câu mẫu giọng thứ nhất. Câu mẫu giọng thứ nhất.")
        self.assertEqual(blended_dom.ref_audio_tokens.shape[-1], 280)

        # filter_clone_metadata_instruct blocks pitch/age/accent overrides, preserves non-pitch style like whisper
        self.assertEqual(filter_clone_metadata_instruct("high pitch"), "")
        self.assertEqual(filter_clone_metadata_instruct("moderate pitch, middle-aged"), "")
        self.assertEqual(filter_clone_metadata_instruct("british accent"), "")
        self.assertEqual(filter_clone_metadata_instruct("whisper"), "whisper")

        # MixVoiceWidget INSTRUCT_OPTIONS has only supported OmniVoice instructs (no invalid 'calm')
        for _lbl, inst_val in MixVoiceWidget.INSTRUCT_OPTIONS:
            if inst_val:
                self.assertIn(inst_val, VALID_OMNIVOICE_INSTRUCTS)

        # CreateVoiceDialog defaults emotion style to 'pure' and separates vocals via Demucs by default
        dlg_cv = CreateVoiceDialog()
        self.assertEqual(dlg_cv.cb_emotion_style.currentData(), "pure")
        self.assertTrue(hasattr(dlg_cv, "chk_separate_vocals"))
        self.assertTrue(dlg_cv.chk_separate_vocals.isChecked())
        dlg_cv.close()

        # SRT and Multi-speaker tabs default Pos Temp to 3.00 and Class Temp to 0.00 (clean k2-fsa default)
        self.wf.ensure_tab_built(1)
        self.wf.ensure_tab_built(2)
        self.assertEqual(self.wf.slider_srt_pos_temp.value(), 30)
        self.assertEqual(self.wf.slider_srt_class_temp.value(), 0)
        self.assertEqual(self.wf.slider_multi_pos_temp.value(), 30)
        self.assertEqual(self.wf.slider_multi_class_temp.value(), 0)

        # 10. Verify progressive DNS retry in ColabClient.ping(), DoH rotation, and tunnel readiness probe
        import requests as _req
        rot_urls = []

        def _fake_doh_rot(url, **kw):
            rot_urls.append(url)
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {"Answer": [{"type": 1, "TTL": 300, "data": "104.16.231.132"}]}
            return r

        ColabClient.invalidate_doh_cache("rot-test.trycloudflare.com")
        with patch.object(cc_mod.requests, "get", side_effect=_fake_doh_rot):
            ip_rot = ColabClient.resolve_host_via_doh("rot-test.trycloudflare.com", rotate_offset=2)
        self.assertEqual(ip_rot, "104.16.231.132")
        self.assertEqual(rot_urls, ["https://dns.google/resolve"])
        ColabClient.invalidate_doh_cache("rot-test.trycloudflare.com")

        ping_client = ColabClient("https://delayed-tunnel.trycloudflare.com")
        ping_calls = {"n": 0}
        sleep_calls = []

        def _fake_ping_get(url, timeout=None):
            ping_calls["n"] += 1
            if ping_calls["n"] < 3:
                raise _req.exceptions.ConnectionError("Failed to resolve 'delayed-tunnel.trycloudflare.com' ([Errno 11001] getaddrinfo failed)")
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {"status": "ready"}
            return r

        with patch.object(cc_mod.requests, "get", side_effect=_fake_ping_get), \
             patch.object(cc_mod.time, "sleep", side_effect=lambda s: sleep_calls.append(s)):
            res_ping = ping_client.ping(timeout=10)
        self.assertEqual(res_ping, {"status": "ready"})
        self.assertEqual(ping_calls["n"], 3)
        self.assertEqual(sleep_calls, [1.5, 2.5])

        self.assertIn("_wait_for_tunnel_ready", load_colab_run_script())
        self.assertIn("_wait_for_tunnel_ready", load_kaggle_run_script())

    def test_v7_master_sentence_first_qa_and_vocal_isolation_payloads(self):
        import tempfile
        import numpy as np
        import soundfile as sf
        from unittest.mock import MagicMock, patch
        import omnivoice.utils.colab_client as cc_mod
        from omnivoice.utils.colab_client import ColabClient
        from omnivoice.utils.audio_mastering import stitch_master_from_records
        from omnivoice.workers.synthesis_workers import SynthesisWorker

        # 1. Verify ColabClient.smart_prepare_voice and create_voice send separate_vocals=True
        with tempfile.TemporaryDirectory() as tmpd:
            ref_wav = os.path.join(tmpd, "ref.wav")
            sf.write(ref_wav, np.zeros(24000, dtype=np.float32), 24000)

            client = ColabClient("https://unit-test.trycloudflare.com")
            captured = []

            def _fake_post(url, json=None, timeout=None):
                captured.append((url, json))
                r = MagicMock()
                r.status_code = 200
                if url.endswith("/smart_prepare_voice"):
                    r.json.return_value = {
                        "success": True,
                        "ref_text": "Alo một hai ba",
                        "clean_audio_base64": "",
                        "original_duration": 1.0,
                        "trimmed_duration": 0.9,
                        "cutoff_removed_sec": 0.1,
                        "word_count": 4,
                        "vocals_separated": True,
                    }
                else:
                    import torch, io, base64
                    buf = io.BytesIO()
                    torch.save({"ok": True}, buf)
                    r.json.return_value = {
                        "success": True,
                        "voice_name": "test_v",
                        "prompt_base64": base64.b64encode(buf.getvalue()).decode("utf-8"),
                    }
                return r

            with patch.object(cc_mod.requests, "post", side_effect=_fake_post):
                prep = client.smart_prepare_voice(ref_wav, separate_vocals=True)
                self.assertTrue(prep["vocals_separated"])
                client.create_voice(ref_wav, voice_name="test_v", separate_vocals=True)
            self.assertEqual(len(captured), 2)
            self.assertTrue(captured[0][1]["separate_vocals"])
            self.assertTrue(captured[1][1]["separate_vocals"])

            # 2. Verify Sentence-First Master SynthesisWorker routes paragraphs per-sentence through generate_studio_batch
            import torch
            pt_path = os.path.join(tmpd, "demo.pt")
            torch.save({"dummy_prompt": True}, pt_path)
            out_dir = os.path.join(tmpd, "master_out")
            os.makedirs(out_dir, exist_ok=True)
            fake_client = MagicMock()
            fake_client.is_configured.return_value = True
            batch_calls = []

            def _fake_studio_batch(items, voices_dict, **kw):
                batch_calls.append(items)
                fake_client.last_batch_qa_warnings = [{"index": 1, "score": 0.72, "reasons": ["pitch_spike"]}]
                res = []
                for i, _it in enumerate(items):
                    sig = np.full(24000, 0.12 if i == 0 else -0.12, dtype=np.float32)
                    res.append((sig, 24000))
                return res

            fake_client.generate_studio_batch.side_effect = _fake_studio_batch
            script = "Không ai ngờ cậu bé ấy đã vượt qua. Mẹ làm đầu bếp kiêm lao công nuôi bốn người con."
            units = SynthesisWorker.parse_master_units(script, sentence_pause=0.35)
            self.assertEqual(len(units), 2)

            w = SynthesisWorker(
                text=script,
                kwargs={"auto_qa": True, "preprocess": False, "postprocess": False},
                colab_client=fake_client,
                voice_path=pt_path,
                split_files=False,
                merge_master=True,
                output_dir=out_dir,
                voice_name="demo",
                pause_duration=0.35,
                split_mode="sentence",
            )
            results = []
            w.finished.connect(lambda wav, sr, err: results.append((wav, sr, err)))
            w.run()

            self.assertEqual(len(batch_calls), 1)
            self.assertEqual(len(batch_calls[0]), 2)
            fake_client.generate.assert_not_called()
            self.assertEqual(len(results), 1)
            wav_master, sr_master, err_msg = results[0]
            self.assertEqual(err_msg, "")
            self.assertEqual(sr_master, 24000)
            self.assertGreater(len(wav_master), 48000)
            self.assertEqual(len(w.generated_files), 0)
            self.assertEqual(len(w.generated_records), 2)
            self.assertEqual(len(w.qa_warnings), 1)
            self.assertTrue(os.path.exists(w.synced_srt_path))
            self.assertTrue(all(".qa_master_parts" in r["path"] for r in w.generated_records))
            root_wavs = [f for f in os.listdir(out_dir) if f.lower().endswith(".wav")]
            self.assertEqual(root_wavs, [])

            # 3. Verify stitch_master_from_records re-renders master cleanly after QA segment replacement
            master_wav = os.path.join(out_dir, "clone_master.wav")
            sf.write(master_wav, wav_master, sr_master)
            new_seg = np.ones(12000, dtype=np.float32) * 0.25
            sf.write(w.generated_records[0]["path"], new_seg, 24000)
            w.generated_records[0]["duration"] = 0.5
            re_path = stitch_master_from_records(w.generated_records, master_wav, default_pause_sec=0.35)
            self.assertEqual(re_path, master_wav)
            re_wav, re_sr = sf.read(master_wav)
            self.assertEqual(re_sr, 24000)
            self.assertEqual(len(re_wav), int(12000 + round(0.35 * 24000) + 24000))

    def test_ui_layout_no_header_truncation_and_collapsible_drawers(self):
        from unittest.mock import patch
        from omnivoice.gui.main_window import MainWindow

        # Isolate test from mutating user's real user_data/omnivoice/workflows.json on disk
        with (
            patch.object(MainWindow, "save_workflows_config", lambda _self: None),
            patch.object(MainWindow, "schedule_save_workflows_config", lambda _self: None),
        ):
            win = MainWindow()
            win.resize(1260, 760)
            win.show()
            self.app.processEvents()

            # 1. All header buttons retain full sizeHint width (no truncated text at min width 1260px)
            for btn in (
                win.btn_toggle_sidebar,
                win.btn_voice_lib_top,
                win.btn_create_voice_top,
                win.btn_lexicon_top,
                win.btn_theme_toggle,
                win.btn_hf_key_badge,
                win.btn_more_menu,
            ):
                self.assertGreaterEqual(
                    btn.width(),
                    btn.sizeHint().width(),
                    f"Header button clipped: {btn.text()} ({btn.width()} < {btn.sizeHint().width()})",
                )

            # 2. Sidebar collapses/expands cleanly
            self.assertTrue(win.sidebar_widget.isVisible())
            win.btn_toggle_sidebar.click()
            self.app.processEvents()
            self.assertFalse(win.sidebar_widget.isVisible())
            win.btn_toggle_sidebar.click()
            self.app.processEvents()
            self.assertTrue(win.sidebar_widget.isVisible())

            # 3. Workflow telemetry log & advanced settings drawers are collapsible and do not clip naming combo
            wf = win.workflows[0]
            self.assertFalse(wf.log_console.isVisible())
            wf.btn_toggle_logs.click()
            self.app.processEvents()
            self.assertTrue(wf.log_console.isVisible())
            wf.btn_toggle_logs.click()

            self.assertFalse(wf.clone_adv_container.isVisible())
            wf.btn_clone_adv_toggle.click()
            self.app.processEvents()
            self.assertTrue(wf.clone_adv_container.isVisible())

            orig_split = wf.chk_clone_split.isChecked()
            wf.chk_clone_split.setChecked(True)
            self.app.processEvents()
            self.assertTrue(wf.clone_naming_row_widget.isVisible())
            self.assertGreaterEqual(wf.cb_clone_naming.width(), 180)
            wf.chk_clone_merge.setChecked(not orig_split)
            wf.chk_clone_split.setChecked(orig_split)

            win.close()

    def test_v8_queue_next_to_source_output_and_duplicate_filename_display(self):
        # Verify batch queue defaults to saving next to each source file (preventing overwrites across duplicate filenames)
        wf = self.wf
        self.assertTrue(wf.chk_queue_next_to_source.isChecked())
        item_a = {"file_path": r"D:\PROJECTS\Ep01\02-VOICE-OVER.txt", "filename": "02-VOICE-OVER.txt", "char_count": 100, "status": "pending"}
        item_b = {"file_path": r"D:\PROJECTS\Ep02\02-VOICE-OVER.txt", "filename": "02-VOICE-OVER.txt", "char_count": 200, "status": "pending"}
        queue_list = [item_a, item_b]

        # Duplicate filename display appends parent folder name cleanly
        self.assertEqual(wf._format_queue_display_name(queue_list, item_a), "02-VOICE-OVER.txt · [Ep01]")
        self.assertEqual(wf._format_queue_display_name(queue_list, item_b), "02-VOICE-OVER.txt · [Ep02]")

        # With next_to_source=True, each episode saves into its own folder (both Master & Split)
        root_a, dir_a_split, wav_a = wf._resolve_queue_output_paths(item_a, r"D:\FALLBACK", True, True)
        root_b, dir_b_master, wav_b = wf._resolve_queue_output_paths(item_b, r"D:\FALLBACK", True, False)
        self.assertEqual(root_a, r"D:\PROJECTS\Ep01")
        self.assertEqual(dir_a_split, r"D:\PROJECTS\Ep01\02-VOICE-OVER")
        self.assertEqual(wav_a, r"D:\PROJECTS\Ep01\02-VOICE-OVER.wav")
        self.assertEqual(root_b, r"D:\PROJECTS\Ep02")
        self.assertEqual(dir_b_master, r"D:\PROJECTS\Ep02")
        self.assertEqual(wav_b, r"D:\PROJECTS\Ep02\02-VOICE-OVER.wav")

        # With next_to_source=False, falls back to the configured common output folder
        root_fb, dir_fb, wav_fb = wf._resolve_queue_output_paths(item_a, r"D:\FALLBACK", False, True)
        self.assertEqual(root_fb, r"D:\FALLBACK")
        self.assertEqual(dir_fb, r"D:\FALLBACK\02-VOICE-OVER")
        self.assertEqual(wav_fb, r"D:\FALLBACK\02-VOICE-OVER.wav")

        # Ensure SRT and Multi-speaker tabs also expose the source-adjacent toggle and default True
        wf.ensure_tab_built(1)
        wf.ensure_tab_built(2)
        self.assertTrue(wf.chk_srt_queue_next_to_source.isChecked())
        self.assertTrue(wf.chk_multi_queue_next_to_source.isChecked())

        # Persistence roundtrip preserves toggle state
        wf.chk_queue_next_to_source.setChecked(False)
        saved = wf.to_dict()
        self.assertFalse(saved["clone_queue_next_to_source"])
        wf2 = WorkflowWidget(workflow_id=99, workflow_name="Queue Persist")
        wf2.from_dict(saved)
        self.assertFalse(wf2.chk_queue_next_to_source.isChecked())
        wf.chk_queue_next_to_source.setChecked(True)

    def test_v9_multi_file_queue_qa_retention_and_parallel_batch_regen(self):
        import tempfile
        import types
        import numpy as np
        import soundfile as sf
        from omnivoice.gui.workflow_widget import WorkflowWidget
        from omnivoice.gui.dialogs.qa_review_dialog import _BatchSegmentRegenWorker

        wf = WorkflowWidget(workflow_id=98, workflow_name="QA Queue Retention")
        wf._reset_qa_review_state()

        # File 1 finishes with 1 QA warning
        w1 = types.SimpleNamespace(
            generated_records=[
                {"seq": 1, "text": "Câu một ổn.", "path": "ep1_1.wav", "duration": 2.0, "speaker": "BLV", "qa_passed": True, "qa_reasons": []},
                {"seq": 2, "text": "Cần đọc lại Etihad.", "path": "ep1_2.wav", "duration": 2.5, "speaker": "BLV", "qa_passed": False, "qa_reasons": ["garbled_name(etihad)"]},
            ],
            synced_srt_path=r"D:\TEMP\ep1\subtitles_synced.srt",
            pause_sec=0.35,
            synth_kwargs={"speed": 1.0},
        )
        wf._update_qa_review_from_worker(w1, master_wav_path=r"D:\TEMP\ep1\02-VOICE-OVER.wav", append=True, source_label="ep1.txt")

        # File 2 finishes cleanly (0 warnings) -> File 1 warnings MUST NOT be wiped
        w2 = types.SimpleNamespace(
            generated_records=[
                {"seq": 1, "text": "Câu tập hai sạch.", "path": "ep2_1.wav", "duration": 2.1, "speaker": "BLV", "qa_passed": True, "qa_reasons": []},
            ],
            synced_srt_path=r"D:\TEMP\ep2\subtitles_synced.srt",
            pause_sec=0.35,
            synth_kwargs={"speed": 1.0},
        )
        wf._update_qa_review_from_worker(w2, master_wav_path=r"D:\TEMP\ep2\02-VOICE-OVER.wav", append=True, source_label="ep2.txt")

        self.assertEqual(len(wf._last_generated_records), 3)
        self.assertEqual(wf._last_generated_records[1]["source_label"], "ep1.txt")
        self.assertEqual(wf._last_generated_records[2]["source_label"], "ep2.txt")
        self.assertIn("1 Câu QA", wf.btn_qa_review.text())
        self.assertIn("2 file", wf.btn_qa_review.text())

        # Parallel batch segment regeneration uses generate_studio_batch with auto_qa=False
        batch_calls = []

        class _FakeClient:
            def generate_studio_batch(self, items, voices_prompts, **kwargs):
                batch_calls.append((items, dict(voices_prompts), kwargs))
                sr = 24000
                t = np.arange(int(1.2 * sr)) / sr
                tone = (0.15 * np.sin(2.0 * np.pi * 210.0 * t)).astype(np.float32)
                return [(tone, sr) for _ in items]

        with tempfile.TemporaryDirectory() as td:
            p1 = os.path.join(td, "seg1.wav")
            p2 = os.path.join(td, "seg2.wav")
            prompt_obj = {"ref_code": "dummy"}
            jobs = [
                {"row_key": 0, "seq": 2, "text": "Sân nhà Etihad đón khách.", "out_path": p1, "synth_kwargs": {"voice_clone_prompt": prompt_obj, "speed": 1.0}},
                {"row_key": 5, "seq": 4, "text": "Everton quyết tâm giành điểm.", "out_path": p2, "synth_kwargs": {"voice_clone_prompt": prompt_obj, "speed": 1.05}},
            ]
            bw = _BatchSegmentRegenWorker(jobs=jobs, colab_client=_FakeClient(), synth_kwargs={"voice_clone_prompt": prompt_obj})
            results = []
            bw.batch_finished.connect(lambda ok, fail, cancel: results.append((ok, fail, cancel)))
            bw.run()

            self.assertEqual(len(batch_calls), 1)
            self.assertEqual(len(batch_calls[0][0]), 2)
            self.assertFalse(batch_calls[0][2]["auto_qa"])
            self.assertEqual(results, [(2, 0, False)])
            self.assertTrue(os.path.isfile(p1) and os.path.isfile(p2))
            d1, sr1 = sf.read(p1)
            self.assertEqual(sr1, 24000)
            self.assertGreater(len(d1), 12000)

    def test_v10_nested_script_folder_disambiguation_and_multifile_qa_dialog_filter(self):
        import tempfile
        import types
        from omnivoice.gui.workflow_widget import WorkflowWidget
        from omnivoice.gui.dialogs.qa_review_dialog import QAReviewDialog

        wf = WorkflowWidget(workflow_id=97, workflow_name="QA Multi-File UI")
        wf._reset_qa_review_state()

        # 1. Nested duplicate directories (e.g. .../epX/script/02-VOICE-OVER.txt) must be disambiguated automatically
        q_items = [
            {"file_path": r"D:\YT\short-2026-12-ep1\script\02-VOICE-OVER.txt", "filename": "02-VOICE-OVER.txt", "char_count": 100, "status": "done"},
            {"file_path": r"D:\YT\short-2026-12-ep2\script\02-VOICE-OVER.txt", "filename": "02-VOICE-OVER.txt", "char_count": 120, "status": "done"},
            {"file_path": r"D:\YT\short-2026-12-ep3\script\02-VOICE-OVER.txt", "filename": "02-VOICE-OVER.txt", "char_count": 110, "status": "done"},
            {"file_path": r"D:\YT\short-2026-12-ep4\script\02-VOICE-OVER.txt", "filename": "02-VOICE-OVER.txt", "char_count": 130, "status": "done"},
        ]
        self.assertEqual(wf._format_queue_display_name(q_items, q_items[0]), "02-VOICE-OVER.txt · [short-2026-12-ep1/script]")
        self.assertEqual(wf._format_queue_display_name(q_items, q_items[3]), "02-VOICE-OVER.txt · [short-2026-12-ep4/script]")

        with tempfile.TemporaryDirectory() as td:
            # Files 1..3 clean, File 4 has 1 warning
            for idx, it in enumerate(q_items, start=1):
                recs = [
                    {"seq": 1, "text": f"Tập {idx} câu 1.", "path": os.path.join(td, f"ep{idx}_1.wav"), "duration": 2.0, "qa_passed": True, "qa_reasons": []},
                    {"seq": 2, "text": f"Tập {idx} câu 2.", "path": os.path.join(td, f"ep{idx}_2.wav"), "duration": 2.2, "qa_passed": (idx != 4), "qa_reasons": ([] if idx != 4 else ["near_stutter(da_danh)"])},
                ]
                w = types.SimpleNamespace(
                    generated_records=recs,
                    synced_srt_path=os.path.join(td, f"ep{idx}.srt"),
                    pause_duration=0.35,
                    kwargs={"speed": 1.0},
                )
                wf._update_qa_review_from_worker(
                    w,
                    master_wav_path=os.path.join(td, f"ep{idx}.wav"),
                    append=True,
                    source_label=wf._format_queue_display_name(q_items, it),
                    source_key=wf._queue_source_key(it),
                )

            self.assertIn("1 Câu QA (4 file)", wf.btn_qa_review.text())

            # Retaining done_keys keeps files 1..3 even when running a newly queued file 4
            done_keys = {wf._queue_source_key(it) for it in q_items[:3]}
            wf._retain_qa_review_sources(done_keys)
            self.assertEqual(len(wf._last_generated_records), 6)
            self.assertIn("3 file", wf.btn_qa_review.text())

            # Re-add File 4 cleanly -> total 8 records across 4 distinct files
            w4 = types.SimpleNamespace(
                generated_records=[
                    {"seq": 1, "text": "Tập 4 câu 1.", "path": os.path.join(td, "ep4_1.wav"), "duration": 2.0, "qa_passed": True, "qa_reasons": []},
                    {"seq": 2, "text": "Tập 4 câu 2.", "path": os.path.join(td, "ep4_2.wav"), "duration": 2.2, "qa_passed": False, "qa_reasons": ["near_stutter(da_danh)"]},
                ],
                synced_srt_path=os.path.join(td, "ep4.srt"),
                pause_duration=0.35,
                kwargs={"speed": 1.0},
            )
            wf._update_qa_review_from_worker(
                w4,
                master_wav_path=os.path.join(td, "ep4.wav"),
                append=True,
                source_label=wf._format_queue_display_name(q_items, q_items[3]),
                source_key=wf._queue_source_key(q_items[3]),
            )
            self.assertEqual(len(wf._last_generated_records), 8)

            # Open QA Review Dialog & verify multi-file ComboBox + dedicated 'Kịch bản' column + clean-file browsing
            dlg = QAReviewDialog(records=wf._last_generated_records, colab_client=wf.colab_client, synth_kwargs=wf._last_synth_kwargs)
            dlg.records_updated.connect(wf._refresh_qa_review_button)
            self.assertEqual(dlg.cb_source_filter.count(), 5)  # All + 4 files
            self.assertEqual(dlg.table.columnCount(), 6)
            self.assertEqual(dlg.table.rowCount(), 1)  # Default: only warning row (from File 4)
            self.assertTrue(dlg.table.item(0, 1).text().startswith("[4]"))

            # Selecting clean File 1 auto-reveals all 2 sentences of File 1 instead of blanking out
            dlg.cb_source_filter.setCurrentIndex(1)
            self.assertEqual(dlg.table.rowCount(), 2)
            self.assertFalse(dlg.chk_only_warnings.isChecked())
            self.assertTrue(dlg.table.item(0, 1).text().startswith("[1]"))

            # Switching back to All restores only-warnings view cleanly
            dlg.cb_source_filter.setCurrentIndex(0)
            self.assertEqual(dlg.table.rowCount(), 1)
            self.assertTrue(dlg.chk_only_warnings.isChecked())

            # Fixing warning updates parent WorkflowWidget QA button immediately via signal
            rk = next(iter(dlg._row_widgets.keys()))
            dlg._on_regen_finished(rk, os.path.join(td, "ep4_2.wav"), 2.15, "")
            wf._last_generated_records = list(dlg.records)
            wf._refresh_qa_review_button()
            self.assertIn("Duyệt 8 Câu (4 file)", wf.btn_qa_review.text())
            self.assertTrue(os.path.isfile(os.path.join(td, "ep4.srt")))
            dlg.close()

    def test_v10_single_shot_full_script_dispatch_above_64_sentences(self):
        import tempfile
        import numpy as np
        from omnivoice.workers.synthesis_workers import SynthesisWorker

        # 93 sentences should be dispatched in 1 unified studio batch (up to 256 in MP3 fast_transfer) so QA runs once at the end
        script_93 = "\n".join(f"Câu bản tin số {i} diễn biến hấp dẫn tại Ngoại hạng Anh." for i in range(1, 94))
        dispatched_sizes = []

        class _FakeStudioClient:
            last_batch_qa_warnings = []

            def generate_studio_batch(self, items, voices_prompts, **kwargs):
                dispatched_sizes.append(len(items))
                sr = 24000
                clip = (0.1 * np.sin(2.0 * np.pi * 200.0 * (np.arange(int(0.4 * sr)) / sr))).astype(np.float32)
                return [(clip, sr) for _ in items]

        with tempfile.TemporaryDirectory() as td:
            wk = SynthesisWorker(
                text=script_93,
                kwargs={"voice_clone_prompt": {"ref": 1}, "fast_transfer": True, "auto_qa": True},
                colab_client=_FakeStudioClient(),
                split_files=True,
                merge_master=False,
                output_dir=td,
                voice_name="blv",
                split_mode="sentence",
            )
            wk.run()
            self.assertEqual(dispatched_sizes, [93])
            self.assertEqual(len(wk.generated_files), 93)
            self.assertEqual(len(wk.generated_records), 93)

    def test_v11_fast_iterative_patch_bit_exact_equivalence(self):
        import ast
        import math
        import types
        import pathlib
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from omnivoice.models.config import OmniVoiceGenerationConfig

        # Extract the exact _install_fast_iterative_patch function from colab/colab_run_script.py
        colab_src = pathlib.Path("colab/colab_run_script.py").read_text(encoding="utf-8")
        clean_py = "\n".join(ln for ln in colab_src.splitlines() if not ln.lstrip().startswith("!"))
        tree = ast.parse(clean_py)
        fn_node = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_install_fast_iterative_patch"
        )
        ns = {"torch": torch}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<colab_patch>", "exec"), ns)
        _install_fast_iterative_patch = ns["_install_fast_iterative_patch"]

        # Extract exact upstream OmniVoice methods directly from omnivoice/models/omnivoice.py (no heavy transformers stub conflict)
        ov_src = pathlib.Path("omnivoice/models/omnivoice.py").read_text(encoding="utf-8")
        ov_tree = ast.parse(ov_src)
        ov_cls = next(n for n in ov_tree.body if isinstance(n, ast.ClassDef) and n.name == "OmniVoice")
        wanted_funcs = {"_get_time_steps", "_gumbel_sample", "_filter_top_k"}
        wanted_methods = {"_prepare_embed_inputs", "_generate_iterative", "_predict_tokens_with_scoring"}
        ov_nodes = [n for n in ov_tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted_funcs]
        ov_nodes += [n for n in ov_cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted_methods]
        ov_ns = {
            "torch": torch,
            "F": F,
            "math": math,
            "List": list,
            "GenerationTask": object,
            "OmniVoiceGenerationConfig": OmniVoiceGenerationConfig,
            "logger": types.SimpleNamespace(debug=lambda *a, **k: None),
        }
        exec(compile(ast.Module(body=ov_nodes, type_ignores=[]), "<ov_ref>", "exec"), ov_ns)

        # Deterministic tiny OmniVoice-compatible model with real masked self-attention
        torch.manual_seed(42)
        C, V, H = 4, 32, 16
        pad_id = V - 1

        class _TinyLLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.q = nn.Linear(H, H, bias=False)
                self.k = nn.Linear(H, H, bias=False)
                self.v = nn.Linear(H, H, bias=False)
                self.seen_shapes = []

            def forward(self, inputs_embeds, attention_mask=None, return_dict=True, position_ids=None):
                self.seen_shapes.append(tuple(inputs_embeds.shape))
                Q = self.q(inputs_embeds)
                K = self.k(inputs_embeds)
                Val = self.v(inputs_embeds)
                scores = torch.matmul(Q, K.transpose(-2, -1)) / (H ** 0.5)
                if attention_mask is not None:
                    scores = scores.masked_fill(~attention_mask[:, 0, :, :], -1e9)
                attn = F.softmax(scores, dim=-1)
                return (torch.matmul(attn, Val),)

        class _DummyOmniVoice(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(
                    num_audio_codebook=C,
                    audio_vocab_size=V,
                    audio_mask_id=pad_id,
                )
                self.device = torch.device("cpu")
                self.llm = _TinyLLM()
                self.text_emb = nn.Embedding(64, H)
                self.audio_embeddings = nn.Embedding(C * V, H)
                self.register_buffer("codebook_layer_offsets", torch.arange(C) * V)
                self.audio_heads = nn.Linear(H, C * V, bias=False)

            def get_input_embeddings(self):
                return self.text_emb

            def _prepare_embed_inputs(self, input_ids, audio_mask):
                return ov_ns["_prepare_embed_inputs"](self, input_ids, audio_mask)

            def _predict_tokens_with_scoring(self, c_logits, u_logits, gen_config):
                return ov_ns["_predict_tokens_with_scoring"](self, c_logits, u_logits, gen_config)

            def _prepare_inference_inputs(self, text, target_len, ref_text, ref_audio_tokens, lang, instruct, denoise):
                prefix_len = len(text) + (ref_audio_tokens.size(-1) if ref_audio_tokens is not None else 0)
                total = prefix_len + target_len
                ids = torch.full((1, C, total), pad_id, dtype=torch.long)
                for p in range(len(text)):
                    ids[:, :, p] = (ord(text[p]) % 50) + 1
                if ref_audio_tokens is not None:
                    ids[:, :, len(text):prefix_len] = ref_audio_tokens.unsqueeze(0)
                amask = torch.zeros((1, total), dtype=torch.bool)
                amask[:, len(text):] = True
                return {"input_ids": ids, "audio_mask": amask}

            def forward(self, input_ids, audio_mask, attention_mask=None):
                emb = self._prepare_embed_inputs(input_ids, audio_mask)
                h = self.llm(inputs_embeds=emb, attention_mask=attention_mask, return_dict=True)[0]
                B_f, S_f, _ = h.shape
                logits = self.audio_heads(h).view(B_f, S_f, C, V).permute(0, 2, 1, 3)
                return types.SimpleNamespace(logits=logits)

        m = _DummyOmniVoice()
        m._generate_iterative = ov_ns["_generate_iterative"].__get__(m, _DummyOmniVoice)
        task = types.SimpleNamespace(
            batch_size=3,
            texts=["hello", "world-extra", "hi"],
            target_lens=[6, 9, 4],
            ref_texts=["r", "r", "r"],
            ref_audio_tokens=[torch.randint(0, V - 2, (C, 8)) for _ in range(3)],
            langs=["en", "en", "en"],
            instructs=[None, None, None],
        )
        cfg = OmniVoiceGenerationConfig(
            num_step=5,
            guidance_scale=2.0,
            t_shift=0.1,
            layer_penalty_factor=5.0,
            class_temperature=0.0,
            position_temperature=0.0,
            denoise=True,
        )

        with torch.inference_mode():
            orig_out = m._generate_iterative(task, cfg)

        # Install v11 fast iterative patch and verify bit-exact equivalence + tighter uncond sequence length
        m.llm.seen_shapes.clear()
        head_token_counts = []
        m.audio_heads.register_forward_hook(lambda _mod, inp, _out: head_token_counts.append(inp[0].shape[0]))
        self.assertTrue(_install_fast_iterative_patch(m))

        with torch.inference_mode():
            fast_out = m._generate_iterative(task, cfg)

        self.assertEqual(len(orig_out), len(fast_out))
        for i, (o_t, f_t) in enumerate(zip(orig_out, fast_out)):
            self.assertTrue(
                torch.equal(o_t, f_t),
                f"Mismatch on item {i}: orig={o_t} vs fast={f_t}",
            )

        # Confirm split-CFG ran uncond at compact max_u_len=9 instead of max_c_len=28!
        uncond_seq_lens = [sh[1] for sh in m.llm.seen_shapes[1::2]]
        cond_seq_lens = [sh[1] for sh in m.llm.seen_shapes[0::2]]
        self.assertTrue(all(u == 9 for u in uncond_seq_lens), f"Expected uncond len 9, got {uncond_seq_lens}")
        self.assertTrue(all(c == 28 for c in cond_seq_lens), f"Expected cond len 28, got {cond_seq_lens}")
        # Confirm audio_heads only projected target tokens (sum(u_lens)=19) per pass instead of 3*28=84!
        self.assertTrue(all(cnt == 19 for cnt in head_token_counts), f"Expected 19 target tokens per head pass, got {head_token_counts}")

    def test_v12_tunnel_rejects_nxdomain_and_falls_back_to_ssh(self):
        import ast
        import pathlib
        from omnivoice.utils.colab_client import ColabClient

        colab_src = pathlib.Path("colab/colab_run_script.py").read_text(encoding="utf-8")
        clean_py = "\n".join(ln for ln in colab_src.splitlines() if not ln.lstrip().startswith("!"))
        tree = ast.parse(clean_py)
        fn_node = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_start_public_tunnel"
        )
        calls = []

        def _fake_cf(port, protocols=None, verify_wait_s=25.0):
            calls.append(("cf", len(protocols or [])))
            return None, None  # Simulate Cloudflare NXDOMAIN / 429 failure

        def _fake_ssh(port):
            calls.append(("ssh", port))
            return "dummy_proc", "https://demo-live.lhr.life", "localhost.run"

        ns = {
            "_start_cloudflare_tunnel": _fake_cf,
            "_start_ssh_fallback_tunnel": _fake_ssh,
        }
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<tunnel_test>", "exec"), ns)
        proc, url, prov = ns["_start_public_tunnel"](8000)
        self.assertEqual((proc, url, prov), ("dummy_proc", "https://demo-live.lhr.life", "localhost.run"))
        self.assertEqual(calls, [("cf", 4), ("ssh", 8000)])

        # Verify Desktop client supports fallback tunnel URLs and adds Pinggy header only when needed
        c_lhr = ColabClient("https://demo-live.lhr.life")
        self.assertIsNone(c_lhr._tunnel_headers())
        c_pinggy = ColabClient("https://abc123.a.free.pinggy.link")
        self.assertEqual(c_pinggy._tunnel_headers(), {"X-Pinggy-No-Screen": "1"})


if __name__ == "__main__":
    unittest.main()
