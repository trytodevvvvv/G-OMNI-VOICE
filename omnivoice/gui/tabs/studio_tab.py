"""
Multi-Speaker Studio Tab Mixin (N-character Script Production)
"""
import os
import re
import json
import time
import soundfile as sf
import numpy as np

from PySide6.QtCore import Qt, QUrl, QTimer
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QLineEdit, QTextEdit, QPlainTextEdit, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QFileDialog, QMessageBox, QGroupBox,
    QSplitter, QListWidget, QListWidgetItem, QCheckBox, QDoubleSpinBox,
    QComboBox, QApplication, QFrame, QSizePolicy
)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput

from omnivoice.gui.widgets.studio_combo_box import StudioComboBox
from omnivoice.gui.styles import apply_elevated_shadow, apply_neon_button_glow, get_theme_tokens
from omnivoice.utils.studio_constants import (
    STUDIO_SPEED_PRESETS, STUDIO_EMOTION_MAP, STUDIO_EMOTION_PRESETS
)
from omnivoice.workers import MultiSpeakerStudioWorker
from omnivoice.models.config import OmniVoiceGenerationConfig
from omnivoice.utils.voice_utils import sanitize_instruct_input


class RosterTableWidget(QTableWidget):
    """
    Bảng phân vai nhân vật chống tràn khung và tự động đảm bảo phạm vi cuộn dọc (scroll range)
    luôn hiển thị trọn vẹn 100% dòng cuối cùng (#6, #10, #N) ở mọi kích thước màn hình.
    """
    def updateGeometries(self):
        super().updateGeometries()
        sb = self.verticalScrollBar()
        if sb is not None and self.rowCount() > 0:
            total_h = self.verticalHeader().length()
            vp_h = self.viewport().height()
            if vp_h > 0:
                needed_max = max(0, total_h - vp_h + 14)
                if self.verticalScrollMode() == QAbstractItemView.ScrollPerPixel and sb.maximum() < needed_max:
                    sb.setRange(0, needed_max)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.updateGeometries()

    def showEvent(self, event):
        super().showEvent(event)
        self.updateGeometries()


class StudioTabMixin:
    """Mixin containing all UI building and logic for Multi-speaker-Studio Tab."""
    def create_multi_speaker_studio_tab(self):
        tab = QWidget()
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        tab_layout.setSpacing(0)

        self.studio_splitter = QSplitter(Qt.Horizontal)
        self.studio_splitter.setHandleWidth(6)
        self.studio_splitter.setChildrenCollapsible(False)

        # ---------------------------------------------------------------------
        # LEFT PANE: Script Editor & Output Options
        # ---------------------------------------------------------------------
        left_widget = QWidget()
        left_widget.setMinimumWidth(340)
        left_col = QVBoxLayout(left_widget)
        left_col.setContentsMargins(4, 4, 6, 4)
        left_col.setSpacing(8)

        # 1. 3D Floating Glass Studio Script Card
        studio_editor_card = QFrame()
        studio_editor_card.setObjectName("editorCard")
        apply_elevated_shadow(studio_editor_card, blur_radius=32, offset_y=7, alpha=170)
        studio_editor_layout = QVBoxLayout(studio_editor_card)
        studio_editor_layout.setContentsMargins(12, 10, 12, 10)
        studio_editor_layout.setSpacing(8)

        script_header = QHBoxLayout()
        script_header.setSpacing(6)
        lbl_script = QLabel("🎭 Kịch Bản Đa Nhân Vật (#1, #2, #3...)")
        lbl_script.setStyleSheet("font-weight: 700; font-size: 13px;")
        script_header.addWidget(lbl_script)
        script_header.addStretch()
        studio_editor_layout.addLayout(script_header)

        # 2. Script Text Edit
        self.txt_studio_script = QPlainTextEdit()
        self.txt_studio_script.setPlaceholderText(
            "#1 Most people sleep about eight hours a night. That's one-third of your life gone.\n"
            "#1 Some rare people, with a lucky gene, feel fine on six.\n"
            "#1 You? Zero hours of sleep. Not one minute. Ever.\n"
            "#3 Goodnight, Theo.\n"
            "#2 Night, Mia.\n"
            "#1 She means it. You just nod.\n"
            "#5 Theo. I have something new. One tablet.\n"
            "#2 Would I... dream?\n"
            "#4 Absolutely not.\n\n"
            "Cú pháp: Tiền tố #1, #2, #3... trước mỗi câu thoại.\n"
            "Dòng tiếp theo không có tiền tố sẽ tự động kế thừa nhân vật của dòng trước đó."
        )
        self.txt_studio_script.textChanged.connect(self.update_studio_stats)
        studio_editor_layout.addWidget(self.txt_studio_script, stretch=1)

        # 3. Realtime Stats Bar
        stats_layout = QHBoxLayout()
        self.lbl_studio_stats = QLabel("Ký tự: 0 | Dòng thoại: 0 | Nhân vật nhận diện: Chưa có")
        self.lbl_studio_stats.setStyleSheet(f"color: {get_theme_tokens()['accent_text']}; font-size: 11px; font-weight: 600;")
        stats_layout.addWidget(self.lbl_studio_stats)
        stats_layout.addStretch()
        studio_editor_layout.addLayout(stats_layout)
        left_col.addWidget(studio_editor_card, stretch=1)

        # 4. Output & Naming Group Box
        opt_box = QGroupBox("⚙️ Định Dạng Tên File && Tùy Chọn Xuất")
        apply_elevated_shadow(opt_box, blur_radius=30, offset_y=6, alpha=165)
        opt_layout = QVBoxLayout(opt_box)
        opt_layout.setContentsMargins(10, 10, 10, 10)
        opt_layout.setSpacing(10)

        # Row 1: Naming format
        row_naming = QHBoxLayout()
        lbl_naming = QLabel("Quy tắc đặt tên file:")
        lbl_naming.setStyleSheet("font-weight: bold; font-size: 12px;")
        row_naming.addWidget(lbl_naming)

        self.cb_studio_naming = QComboBox()
        self.cb_studio_naming.addItem("[Tên Giọng]_[Lượt].wav (vd: nu-1-en_1.wav, nu-1-en_2.wav, nam-1-en_1.wav)")
        self.cb_studio_naming.addItem("[STT Tổng]_[Tên Giọng]_[Lượt].wav (vd: 001_nu-1-en_1.wav, 002_nam-1-en_1.wav)")
        self.cb_studio_naming.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_studio_naming.setMinimumContentsLength(18)
        self.cb_studio_naming.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.cb_studio_naming.currentIndexChanged.connect(lambda _: self.save_parent_workflows())
        row_naming.addWidget(self.cb_studio_naming, stretch=1)
        opt_layout.addLayout(row_naming)

        # Row 2: Merge master option
        row_merge = QHBoxLayout()
        self.chk_studio_merge = QCheckBox("Ghép toàn bộ kịch bản thành 1 file tổng (Full Story Master)")
        self.chk_studio_merge.setChecked(True)
        self.chk_studio_merge.toggled.connect(lambda _: self.save_parent_workflows())
        row_merge.addWidget(self.chk_studio_merge)
        row_merge.addStretch()
        opt_layout.addLayout(row_merge)

        # Row 3: Pause duration setting
        row_pause = QHBoxLayout()
        lbl_pause = QLabel("Khoảng lặng giữa các câu thoại:")
        lbl_pause.setStyleSheet("font-size: 12px;")
        row_pause.addWidget(lbl_pause)

        self.spin_studio_pause = QDoubleSpinBox()
        self.spin_studio_pause.setRange(0.00, 5.00)
        self.spin_studio_pause.setSingleStep(0.05)
        self.spin_studio_pause.setValue(0.40)
        self.spin_studio_pause.setSuffix(" s")
        self.spin_studio_pause.setMinimumWidth(100)
        self.spin_studio_pause.valueChanged.connect(lambda _: self.save_parent_workflows())
        row_pause.addWidget(self.spin_studio_pause)
        row_pause.addStretch()
        opt_layout.addLayout(row_pause)

        # Row 4: Output folder row
        row_out = QHBoxLayout()
        lbl_out = QLabel("Thư mục xuất:")
        lbl_out.setStyleSheet("font-weight: bold; font-size: 12px;")
        row_out.addWidget(lbl_out)

        self.txt_studio_output_wav = QLineEdit()
        self.txt_studio_output_wav.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.txt_studio_output_wav.setMinimumWidth(140)
        self.txt_studio_output_wav.setText(self.txt_output_wav.text().strip() or self.default_output_dir)
        self.txt_studio_output_wav.editingFinished.connect(self.on_studio_output_dir_edited)
        row_out.addWidget(self.txt_studio_output_wav, stretch=1)

        self.btn_studio_output_browse = QPushButton("📁 Chọn")
        self.btn_studio_output_browse.setProperty("class", "btnSecondary")
        self.btn_studio_output_browse.clicked.connect(self.browse_studio_output)
        row_out.addWidget(self.btn_studio_output_browse)

        self.btn_studio_open_folder = QPushButton("📂 Mở")
        self.btn_studio_open_folder.setProperty("class", "btnSecondary")
        self.btn_studio_open_folder.clicked.connect(self.open_studio_output_folder)
        row_out.addWidget(self.btn_studio_open_folder)
        opt_layout.addLayout(row_out)

        left_col.addWidget(opt_box)

        # 5. Main Action Buttons
        btn_bar = QHBoxLayout()
        self.btn_studio_generate = QPushButton("▶️ Xuất Toàn Bộ Audio Kịch Bản")
        self.btn_studio_generate.setProperty("class", "btnPrimaryAction")
        self.btn_studio_generate.setToolTip("Gửi toàn bộ kịch bản tới GPU Colab để tạo từng file audio và file Master")
        self.btn_studio_generate.clicked.connect(self.generate_multi_speaker_studio)
        apply_neon_button_glow(self.btn_studio_generate)
        btn_bar.addWidget(self.btn_studio_generate, stretch=3)

        self.btn_studio_stop = QPushButton("⏹️ Dừng")
        self.btn_studio_stop.setProperty("class", "btnDanger")
        self.btn_studio_stop.setEnabled(False)
        self.btn_studio_stop.clicked.connect(self.stop_multi_speaker_studio)
        btn_bar.addWidget(self.btn_studio_stop, stretch=1)

        left_col.addLayout(btn_bar)
        self.studio_splitter.addWidget(left_widget)

        # ---------------------------------------------------------------------
        # RIGHT PANE: Vertical Splitter (Character Roster Card + Output Audio List Card)
        # ---------------------------------------------------------------------
        self.studio_right_splitter = QSplitter(Qt.Vertical)
        self.studio_right_splitter.setMinimumWidth(460)
        self.studio_right_splitter.setHandleWidth(6)
        self.studio_right_splitter.setChildrenCollapsible(False)

        # 1. Character Roster 3D Glass Card (QFrame#editorCard prevents QGroupBox QSS padding overflow!)
        roster_card = QFrame()
        roster_card.setObjectName("editorCard")
        apply_elevated_shadow(roster_card, blur_radius=32, offset_y=7, alpha=170)
        roster_layout = QVBoxLayout(roster_card)
        roster_layout.setContentsMargins(10, 8, 10, 10)
        roster_layout.setSpacing(6)

        # Row 1: Card Title + Utility Buttons + Total Voices Pill Badge
        roster_bar_row1 = QHBoxLayout()
        roster_bar_row1.setSpacing(6)

        lbl_roster_title = QLabel("🎭 Bảng Phân Vai Nhân Vật")
        lbl_roster_title.setStyleSheet("font-weight: 700; font-size: 13px;")
        roster_bar_row1.addWidget(lbl_roster_title)
        roster_bar_row1.addStretch()

        self.btn_studio_open_lib = QPushButton("🎙️ Thư Viện Giọng")
        self.btn_studio_open_lib.setProperty("class", "btnSecondary")
        self.btn_studio_open_lib.setToolTip("Mở Thư Viện Giọng Mẫu để nghe thử toàn bộ kho giọng")
        self.btn_studio_open_lib.clicked.connect(lambda: self.open_voice_library_modal())
        roster_bar_row1.addWidget(self.btn_studio_open_lib)

        self.btn_studio_reset_chars = QPushButton("🔄 Mặc Định (3)")
        self.btn_studio_reset_chars.setProperty("class", "btnSecondary")
        self.btn_studio_reset_chars.setToolTip("Khôi phục danh sách phân vai về 3 nhân vật mặc định (#1, #2, #3)")
        self.btn_studio_reset_chars.clicked.connect(self.reset_studio_roster_defaults)
        roster_bar_row1.addWidget(self.btn_studio_reset_chars)

        self.btn_studio_refresh_voices = QPushButton("🔄 Tải Lại")
        self.btn_studio_refresh_voices.setProperty("class", "btnSecondary")
        self.btn_studio_refresh_voices.setToolTip("Làm mới danh sách file giọng .pt từ ổ cứng")
        self.btn_studio_refresh_voices.clicked.connect(self.refresh_created_voices)
        roster_bar_row1.addWidget(self.btn_studio_refresh_voices)

        self.lbl_studio_roster_count = QLabel("Tổng: 3 giọng")
        self.lbl_studio_roster_count.setProperty("pill", "true")
        self.lbl_studio_roster_count.setAlignment(Qt.AlignCenter)
        roster_bar_row1.addWidget(self.lbl_studio_roster_count)
        roster_layout.addLayout(roster_bar_row1)

        # Row 2: Primary Character Action Buttons
        roster_bar_row2 = QHBoxLayout()
        roster_bar_row2.setSpacing(6)

        self.btn_studio_add_char = QPushButton("➕ Thêm Nhân Vật (#ID)")
        self.btn_studio_add_char.setProperty("class", "btnSecondary")
        self.btn_studio_add_char.setToolTip("Thêm một nhân vật mới với ID tiếp theo vào bảng phân vai")
        self.btn_studio_add_char.clicked.connect(lambda: self.add_studio_roster_row())
        roster_bar_row2.addWidget(self.btn_studio_add_char)

        self.btn_studio_auto_detect = QPushButton("⚡ Tự Động Thêm #ID")
        self.btn_studio_auto_detect.setProperty("class", "btnSecondary")
        self.btn_studio_auto_detect.setToolTip("Quét kịch bản bên trái và tự động tạo đầy đủ các nhân vật #1, #2...#N còn thiếu vào bảng")
        self.btn_studio_auto_detect.clicked.connect(self.auto_populate_studio_roster_from_script)
        roster_bar_row2.addWidget(self.btn_studio_auto_detect)

        self.btn_studio_sync_speed = QPushButton("⚡ Đồng Bộ Tốc Độ")
        self.btn_studio_sync_speed.setProperty("class", "btnSecondary")
        self.btn_studio_sync_speed.setToolTip("Áp dụng nhanh tốc độ đọc của nhân vật #1 cho toàn bộ các nhân vật trong bảng")
        self.btn_studio_sync_speed.clicked.connect(self.sync_studio_roster_speed_from_first)
        roster_bar_row2.addWidget(self.btn_studio_sync_speed)

        roster_bar_row2.addStretch()
        roster_layout.addLayout(roster_bar_row2)

        # Dedicated External Header Bar (Physically separated from QTableWidget viewport -> 0% overlap on #1 or #6!)
        roster_table_container = QVBoxLayout()
        roster_table_container.setContentsMargins(0, 0, 0, 0)
        roster_table_container.setSpacing(0)

        self.roster_header_frame = QFrame()
        self.roster_header_frame.setObjectName("rosterHeaderFrame")
        self.roster_header_frame.setFixedHeight(32)
        hdr_layout = QHBoxLayout(self.roster_header_frame)
        hdr_layout.setContentsMargins(2, 0, 12, 0)
        hdr_layout.setSpacing(0)

        lbl_h_id = QLabel("ID")
        lbl_h_id.setFixedWidth(54)
        lbl_h_id.setAlignment(Qt.AlignCenter)
        hdr_layout.addWidget(lbl_h_id)

        lbl_h_voice = QLabel("Giọng Mẫu (.pt)")
        lbl_h_voice.setAlignment(Qt.AlignCenter)
        hdr_layout.addWidget(lbl_h_voice, stretch=1)

        lbl_h_speed = QLabel("Tốc Độ")
        lbl_h_speed.setFixedWidth(100)
        lbl_h_speed.setAlignment(Qt.AlignCenter)
        hdr_layout.addWidget(lbl_h_speed)

        lbl_h_inst = QLabel("Cảm Xúc / Phong Cách")
        lbl_h_inst.setAlignment(Qt.AlignCenter)
        hdr_layout.addWidget(lbl_h_inst, stretch=1)

        lbl_h_del = QLabel("Xóa")
        lbl_h_del.setFixedWidth(48)
        lbl_h_del.setAlignment(Qt.AlignCenter)
        hdr_layout.addWidget(lbl_h_del)

        roster_table_container.addWidget(self.roster_header_frame)

        # Table: RosterTableWidget guarantees exact viewport height & full scroll range for #5, #6..#N
        self.table_studio_roster = RosterTableWidget()
        self.table_studio_roster.setObjectName("rosterTable")
        self.table_studio_roster.setColumnCount(5)
        self.table_studio_roster.setHorizontalHeaderLabels([
            "ID", "Giọng Mẫu (.pt)", "Tốc Độ", "Cảm Xúc / Phong Cách", "Xóa"
        ])
        header = self.table_studio_roster.horizontalHeader()
        header.setVisible(False)
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        self.table_studio_roster.setColumnWidth(0, 54)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        self.table_studio_roster.setColumnWidth(2, 100)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Fixed)
        self.table_studio_roster.setColumnWidth(4, 48)

        v_header = self.table_studio_roster.verticalHeader()
        v_header.setVisible(False)
        v_header.setDefaultSectionSize(38)

        self.table_studio_roster.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_studio_roster.setSelectionMode(QAbstractItemView.NoSelection)
        self.table_studio_roster.setFocusPolicy(Qt.NoFocus)
        self.table_studio_roster.setAutoScroll(False)
        self.table_studio_roster.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table_studio_roster.verticalScrollBar().setSingleStep(19)
        self.table_studio_roster.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table_studio_roster.setMinimumHeight(110)

        roster_table_container.addWidget(self.table_studio_roster, stretch=1)
        roster_layout.addLayout(roster_table_container, stretch=1)
        self.studio_right_splitter.addWidget(roster_card)

        # 2. Output Files List Card (Compact 1-row header + list gives +70px more height to Roster!)
        files_card = QFrame()
        files_card.setObjectName("editorCard")
        apply_elevated_shadow(files_card, blur_radius=32, offset_y=7, alpha=170)
        files_layout = QVBoxLayout(files_card)
        files_layout.setContentsMargins(10, 8, 10, 8)
        files_layout.setSpacing(6)

        header_files_row = QHBoxLayout()
        header_files_row.setSpacing(8)
        self.lbl_studio_files_header = QLabel("📁 Danh Sách File Audio Xuất Ra (0 files)")
        self.lbl_studio_files_header.setStyleSheet("font-weight: 700; font-size: 12.5px;")
        header_files_row.addWidget(self.lbl_studio_files_header)

        lbl_hint = QLabel("💡 Nhấp đúp để nghe thử")
        lbl_hint.setStyleSheet("color: #64748b; font-size: 11px;")
        header_files_row.addWidget(lbl_hint)
        header_files_row.addStretch()

        btn_open_files_dir = QPushButton("📂 Mở Thư Mục Chứa File")
        btn_open_files_dir.setProperty("class", "btnSecondary")
        btn_open_files_dir.clicked.connect(self.open_studio_output_folder)
        header_files_row.addWidget(btn_open_files_dir)
        files_layout.addLayout(header_files_row)

        self.list_studio_files = QListWidget()
        self.list_studio_files.setMinimumHeight(65)
        self.list_studio_files.itemDoubleClicked.connect(self.play_studio_generated_file)
        self.list_studio_files.itemClicked.connect(self.play_studio_generated_file)
        files_layout.addWidget(self.list_studio_files, stretch=1)

        self.studio_right_splitter.addWidget(files_card)
        self.studio_right_splitter.setStretchFactor(0, 4)
        self.studio_right_splitter.setStretchFactor(1, 1)
        self.studio_right_splitter.setSizes([460, 115])

        self.studio_splitter.addWidget(self.studio_right_splitter)
        self.studio_splitter.setStretchFactor(0, 38)
        self.studio_splitter.setStretchFactor(1, 62)
        self.studio_splitter.setSizes([440, 740])

        tab_layout.addWidget(self.studio_splitter)

        self.tabs.addTab(tab, "Multi-speaker-Studio")
        self.reset_studio_roster_defaults()

    def insert_studio_speaker_tag(self, spk_num: int):
        cursor = self.txt_studio_script.textCursor()
        tag = f"\n#{spk_num} " if cursor.position() > 0 and not cursor.atBlockStart() else f"#{spk_num} "
        cursor.insertText(tag)
        self.txt_studio_script.setTextCursor(cursor)
        self.txt_studio_script.setFocus()

    def update_studio_stats(self):
        if hasattr(self, 'table_studio_roster') and hasattr(self, 'lbl_studio_roster_count'):
            self.lbl_studio_roster_count.setText(f"Tổng: {self.table_studio_roster.rowCount()} giọng")
        if not hasattr(self, 'txt_studio_script') or not hasattr(self, 'lbl_studio_stats'):
            return
        text = self.txt_studio_script.toPlainText().strip()
        chars = len(text)
        if not text:
            self.lbl_studio_stats.setText("Ký tự: 0 | Dòng thoại: 0 | Nhân vật nhận diện: Chưa có")
            return
        segments = MultiSpeakerStudioWorker.parse_script(text)
        detected_ids = sorted(list(set(s['speaker_id'] for s in segments)))
        roster_ids = set()
        if hasattr(self, 'table_studio_roster'):
            for r in range(self.table_studio_roster.rowCount()):
                it = self.table_studio_roster.item(r, 0)
                if it:
                    try:
                        roster_ids.add(int(it.text().replace("#", "").strip()))
                    except ValueError:
                        pass

        missing = [f"#{cid}" for cid in detected_ids if cid not in roster_ids]
        id_tags = [f"#{cid}" for cid in detected_ids]
        stats_str = f"Ký tự: {chars:,} | Dòng thoại: {len(segments)} | Nhân vật: {', '.join(id_tags) if id_tags else 'Chưa có'}"
        if missing:
            stats_str += f" | ⚠️ Chưa phân vai: {', '.join(missing)}"
        self.lbl_studio_stats.setText(stats_str)

    def browse_studio_output(self):
        base_dir = self.txt_studio_output_wav.text().strip() if hasattr(self, 'txt_studio_output_wav') else self.txt_output_wav.text().strip()
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất âm thanh Multi-speaker Studio", base_dir)
        if dir_path:
            if hasattr(self, 'txt_studio_output_wav'):
                self.txt_studio_output_wav.setText(dir_path)
            if hasattr(self, 'txt_output_wav'):
                self.txt_output_wav.setText(dir_path)
            if hasattr(self, 'txt_srt_output_wav'):
                self.txt_srt_output_wav.setText(dir_path)
            if hasattr(self, 'txt_multi_output_wav'):
                self.txt_multi_output_wav.setText(dir_path)
            self.save_parent_workflows()

    def open_studio_output_folder(self):
        folder = self.txt_studio_output_wav.text().strip() if hasattr(self, 'txt_studio_output_wav') else self.txt_output_wav.text().strip()
        if os.path.exists(folder):
            os.startfile(folder)
        else:
            QMessageBox.warning(self, "Thư mục không tồn tại", f"Chưa tìm thấy thư mục xuất:\n{folder}")

    def preview_studio_voice(self, voice_name: str):
        if not voice_name:
            return
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        wav_path = os.path.join(voices_dir, f"{voice_name}.wav")
        mp3_path = os.path.join(voices_dir, f"{voice_name}.mp3")
        target_audio = wav_path if os.path.exists(wav_path) else (mp3_path if os.path.exists(mp3_path) else "")
        if target_audio:
            player = self.ensure_studio_player() if hasattr(self, 'ensure_studio_player') else getattr(self, 'studio_player', None)
            if player is not None:
                if player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                    player.stop()
                player.setSource(QUrl.fromLocalFile(target_audio))
                player.play()
                self.log(f"🎧 [Studio] Đang phát mẫu nghe thử giọng: {voice_name}")
        else:
            self.log(f"ℹ️ [Studio] Giọng '{voice_name}' chưa có file âm thanh mẫu (.wav). Mở Thư Viện Giọng (🎧) để nghe hoặc tạo mẫu.")

    def play_studio_generated_file(self, item):
        if not item:
            return
        file_path = item.data(Qt.UserRole)
        if file_path and os.path.exists(file_path):
            player = self.ensure_studio_player() if hasattr(self, 'ensure_studio_player') else getattr(self, 'studio_player', None)
            if player is not None:
                if player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                    player.stop()
                player.setSource(QUrl.fromLocalFile(file_path))
                player.play()
                self.log(f"▶️ [Studio] Đang phát file: {os.path.basename(file_path)}")

    def get_available_voice_names(self) -> list:
        if getattr(self, "_is_initializing", False) and getattr(self, "_cached_voice_names", None) is not None:
            return list(self._cached_voice_names)
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        os.makedirs(voices_dir, exist_ok=True)
        pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
        try:
            pt_files.sort(key=lambda f: os.path.getmtime(os.path.join(voices_dir, f)), reverse=True)
        except Exception:
            pass
        voices = [os.path.splitext(f)[0] for f in pt_files]
        self._cached_voice_names = list(voices)
        return voices

    def add_studio_roster_row(self, char_id=None, name="", voice="", speed=1.0, instruct="", save_config: bool = True):
        if char_id is None:
            max_id = 0
            for r in range(self.table_studio_roster.rowCount()):
                it = self.table_studio_roster.item(r, 0)
                if it:
                    try:
                        cid = int(it.text().replace("#", "").strip())
                        if cid > max_id:
                            max_id = cid
                    except ValueError:
                        pass
            char_id = max_id + 1

        if not name:
            name = f"Nhân vật #{char_id}"

        voices = self.get_available_voice_names()
        if not voice and voices:
            voice = voices[(char_id - 1) % len(voices)]

        row = self.table_studio_roster.rowCount()
        self.table_studio_roster.insertRow(row)
        self.table_studio_roster.setRowHeight(row, 38)

        # Col 0: ID (Calm Studio Blue Badge)
        lbl_id = QLabel(f"#{char_id}")
        lbl_id.setAlignment(Qt.AlignCenter)
        lbl_id.setStyleSheet("""
            QLabel {
                color: #ffffff;
                background-color: #2563eb;
                border: 1px solid #3b82f6;
                border-radius: 6px;
                font-weight: 700;
                font-size: 11px;
                padding: 2px 4px;
                margin: 5px 5px;
            }
        """)
        self.table_studio_roster.setCellWidget(row, 0, lbl_id)
        dummy_id = QTableWidgetItem(f"#{char_id}")
        dummy_id.setTextAlignment(Qt.AlignCenter)
        self.table_studio_roster.setItem(row, 0, dummy_id)

        # Col 1: Voice ComboBox (StudioComboBox with Chevron)
        cb_voice = StudioComboBox(editable=False)
        cb_voice.addItems(voices)
        if voice in voices:
            cb_voice.setCurrentText(voice)
        cb_voice.currentTextChanged.connect(lambda _: self.save_parent_workflows())
        self.table_studio_roster.setCellWidget(row, 1, cb_voice)

        # Col 2: Speed ComboBox (StudioComboBox with Presets, clean dropdown)
        cb_speed = StudioComboBox(STUDIO_SPEED_PRESETS, editable=False)
        try:
            sp_val = float(speed)
        except Exception:
            sp_val = 1.0
        best_idx = 5  # default 1.0x
        min_diff = 999.0
        for i, preset in enumerate(STUDIO_SPEED_PRESETS):
            try:
                preset_num = float(preset.replace("x", "").strip())
                diff = abs(sp_val - preset_num)
                if diff < min_diff:
                    min_diff = diff
                    best_idx = i
            except Exception:
                pass
        cb_speed.setCurrentIndex(best_idx)
        cb_speed.currentTextChanged.connect(lambda _: self.save_parent_workflows())
        self.table_studio_roster.setCellWidget(row, 2, cb_speed)

        # Col 3: Instruct / Emotion ComboBox (StudioComboBox with Presets, clean dropdown)
        cb_inst = StudioComboBox(STUDIO_EMOTION_PRESETS, editable=False)
        inst_str = str(instruct).strip() if instruct else ""
        if inst_str:
            # Map legacy or case variants to concise preset name if possible
            normalized_inst = None
            for p in STUDIO_EMOTION_PRESETS:
                if inst_str.lower() == p.lower():
                    normalized_inst = p
                    break
            if not normalized_inst:
                for k, v in STUDIO_EMOTION_MAP.items():
                    if (k.lower() in inst_str.lower()) or (v and (v.lower() in inst_str.lower() or inst_str.lower() in v.lower())):
                        normalized_inst = k
                        break

            target_inst = normalized_inst or inst_str
            idx = cb_inst.findText(target_inst)
            if idx >= 0:
                cb_inst.setCurrentIndex(idx)
            else:
                cb_inst.addItem(target_inst)
                cb_inst.setCurrentIndex(cb_inst.count() - 1)
        else:
            cb_inst.setCurrentIndex(0)

        cb_inst.setToolTip(STUDIO_EMOTION_MAP.get(cb_inst.currentText(), cb_inst.currentText()))
        cb_inst.currentTextChanged.connect(lambda t: cb_inst.setToolTip(STUDIO_EMOTION_MAP.get(t, t)))
        cb_inst.currentTextChanged.connect(lambda _: self.save_parent_workflows())
        self.table_studio_roster.setCellWidget(row, 3, cb_inst)

        # Col 4: Delete row button (Sleek Studio Action)
        btn_del = QPushButton("✕")
        btn_del.setToolTip("Xóa nhân vật này khỏi bảng phân vai")
        btn_del.setCursor(Qt.PointingHandCursor)
        btn_del.setProperty("class", "btnDanger")
        btn_del.setStyleSheet("font-size: 13px; font-weight: bold; padding: 0px; margin: 3px; min-height: 24px;")
        btn_del.clicked.connect(self.remove_studio_roster_sender)
        self.table_studio_roster.setCellWidget(row, 4, btn_del)
        self.table_studio_roster.updateGeometries()

        self.update_studio_stats()
        if save_config:
            self.save_parent_workflows()

    def refresh_studio_theme_styles(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_studio_stats"):
            self.lbl_studio_stats.setStyleSheet(f"color: {t['accent_text']}; font-size: 11px; font-weight: 600;")
        if hasattr(self, "table_studio_roster"):
            for r in range(self.table_studio_roster.rowCount()):
                for c in (1, 2, 3):
                    w = self.table_studio_roster.cellWidget(r, c)
                    if w is not None and hasattr(w, "refresh_theme_style"):
                        w.refresh_theme_style()

    def remove_studio_roster_row(self, row_idx: int):
        if 0 <= row_idx < self.table_studio_roster.rowCount():
            self.table_studio_roster.removeRow(row_idx)
            self.table_studio_roster.updateGeometries()
            self.update_studio_stats()
            self.save_parent_workflows()

    def remove_studio_roster_sender(self):
        button = self.sender()
        if not button:
            return
        for r in range(self.table_studio_roster.rowCount()):
            if self.table_studio_roster.cellWidget(r, 4) == button:
                self.remove_studio_roster_row(r)
                break

    def open_studio_row_library(self):
        self.open_voice_library_modal()

    def preview_studio_row_voice(self):
        pass

    def auto_populate_studio_roster_from_script(self):
        """
        Tự động quét kịch bản bên trái để tìm tất cả các mã nhân vật (#1, #2, ... #N)
        và thêm ngay các nhân vật còn thiếu vào Bảng Phân Vai (kế thừa tốc độ của dòng #1).
        """
        text = self.txt_studio_script.toPlainText().strip() if hasattr(self, 'txt_studio_script') else ""
        if not text:
            QMessageBox.information(self, "Thông báo", "Vui lòng dán kịch bản có đánh số #1, #2, #3... vào khung kịch bản bên trái trước!")
            return

        segments = MultiSpeakerStudioWorker.parse_script(text)
        detected_ids = sorted(list(set(s['speaker_id'] for s in segments)))
        if not detected_ids:
            QMessageBox.information(self, "Thông báo", "Không tìm thấy mã nhân vật (#1, #2...) nào trong kịch bản.")
            return

        existing_ids = set()
        base_speed = 1.0
        for r in range(self.table_studio_roster.rowCount()):
            it = self.table_studio_roster.item(r, 0)
            if it:
                try:
                    existing_ids.add(int(it.text().replace("#", "").strip()))
                except ValueError:
                    pass
            if r == 0:
                w_sp = self.table_studio_roster.cellWidget(0, 2)
                if isinstance(w_sp, QComboBox):
                    try:
                        base_speed = float(w_sp.currentText().replace("x", "").strip())
                    except ValueError:
                        base_speed = 1.0

        added_count = 0
        for cid in detected_ids:
            if cid not in existing_ids:
                self.add_studio_roster_row(char_id=cid, speed=base_speed, instruct="", save_config=False)
                added_count += 1

        self.update_studio_stats()
        self.save_parent_workflows()
        if added_count > 0:
            self.log(f"⚡ [Studio] Đã tự động nhận diện và thêm {added_count} nhân vật mới vào Bảng Phân Vai (Tổng: {self.table_studio_roster.rowCount()} giọng).")
        else:
            self.log(f"✅ [Studio] Toàn bộ {len(detected_ids)} nhân vật trong kịch bản đã có đầy đủ trong Bảng Phân Vai.")

    def sync_studio_roster_speed_from_first(self):
        """
        Đồng bộ nhanh tốc độ đọc của nhân vật đầu tiên (#1) cho toàn bộ các nhân vật trong Bảng Phân Vai.
        """
        row_cnt = self.table_studio_roster.rowCount()
        if row_cnt <= 1:
            return
        w_first = self.table_studio_roster.cellWidget(0, 2)
        if not isinstance(w_first, QComboBox):
            return
        target_speed_text = w_first.currentText()
        for r in range(1, row_cnt):
            w_sp = self.table_studio_roster.cellWidget(r, 2)
            if isinstance(w_sp, QComboBox):
                idx = w_sp.findText(target_speed_text)
                if idx >= 0:
                    w_sp.blockSignals(True)
                    w_sp.setCurrentIndex(idx)
                    w_sp.blockSignals(False)
        self.save_parent_workflows()
        self.log(f"⚡ [Studio] Đã đồng bộ tốc độ '{target_speed_text}' cho toàn bộ {row_cnt} nhân vật trong Bảng Phân Vai.")

    def reset_studio_roster_defaults(self):
        self.table_studio_roster.setRowCount(0)
        available_voices = self.get_available_voice_names()
        v1 = available_voices[0] if len(available_voices) > 0 else ""
        v2 = available_voices[1] if len(available_voices) > 1 else v1
        v3 = available_voices[2] if len(available_voices) > 2 else v1
        self.add_studio_roster_row(char_id=1, voice=v1, speed=1.0, instruct="", save_config=False)
        self.add_studio_roster_row(char_id=2, voice=v2, speed=1.0, instruct="", save_config=False)
        self.add_studio_roster_row(char_id=3, voice=v3, speed=1.0, instruct="", save_config=False)
        self.table_studio_roster.scrollToTop()
        self.update_studio_stats()
        self.save_parent_workflows()

    def get_studio_roster_data(self) -> list:
        roster = []
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        for row in range(self.table_studio_roster.rowCount()):
            item_id = self.table_studio_roster.item(row, 0)
            id_str = item_id.text().replace("#", "").strip() if item_id else str(row + 1)
            try:
                char_id = int(id_str)
            except ValueError:
                char_id = row + 1

            # Col 1: Voice
            w_voice = self.table_studio_roster.cellWidget(row, 1)
            voice_val = w_voice.currentText().strip() if isinstance(w_voice, QComboBox) else ""
            voice_path = os.path.join(voices_dir, f"{voice_val}.pt") if voice_val else ""
            name_val = voice_val if voice_val else f"Speaker_{char_id}"

            # Col 2: Speed
            w_speed = self.table_studio_roster.cellWidget(row, 2)
            speed_val = 1.0
            if isinstance(w_speed, QComboBox):
                speed_text = w_speed.currentText().strip()
                cleaned_speed = speed_text.split()[0].replace("x", "").replace("X", "").strip()
                try:
                    speed_val = float(cleaned_speed)
                except ValueError:
                    speed_val = 1.0
            elif isinstance(w_speed, QDoubleSpinBox):
                speed_val = float(w_speed.value())

            # Col 3: Instruct / Emotion
            w_inst = self.table_studio_roster.cellWidget(row, 3)
            inst_val = ""
            if isinstance(w_inst, QComboBox):
                raw_inst = w_inst.currentText().strip()
                if raw_inst.startswith("Mặc định"):
                    inst_val = ""
                else:
                    inst_val = raw_inst
            elif isinstance(w_inst, QLineEdit):
                inst_val = w_inst.text().strip()

            roster.append({
                "id": char_id,
                "name": name_val,
                "voice": voice_val,
                "voice_path": voice_path,
                "speed": speed_val,
                "instruct": inst_val,
            })
        return roster

    def refresh_studio_roster_voices(self, voices: list):
        if not hasattr(self, 'table_studio_roster'):
            return
        for row in range(self.table_studio_roster.rowCount()):
            w_voice = self.table_studio_roster.cellWidget(row, 1)
            if isinstance(w_voice, QComboBox):
                cur_voice = w_voice.currentText()
                w_voice.blockSignals(True)
                w_voice.clear()
                w_voice.addItems(voices)
                if cur_voice in voices:
                    w_voice.setCurrentText(cur_voice)
                elif voices and not cur_voice:
                    w_voice.setCurrentIndex(min(row, len(voices) - 1))
                w_voice.blockSignals(False)

    def generate_multi_speaker_studio(self):
        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối' cho {self.workflow_name} trước khi tạo Multi-speaker Studio.")
            return

        text = self.txt_studio_script.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng nhập nội dung kịch bản đa nhân vật với cú pháp #1, #2, #3... trước khi xuất audio.")
            return

        roster = self.get_studio_roster_data()
        if not roster:
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng thêm ít nhất một nhân vật vào Bảng phân vai!")
            return

        for char in roster:
            if not char["voice"]:
                QMessageBox.warning(self, "Thiếu giọng mẫu", f"Nhân vật #{char['id']} chưa được chọn giọng mẫu!")
                return
            if not os.path.exists(char["voice_path"]):
                QMessageBox.warning(self, "File giọng không tồn tại", f"Không tìm thấy file giọng mẫu của nhân vật #{char['id']}:\n{char['voice_path']}")
                return

        out_dir = self.txt_studio_output_wav.text().strip()
        if not out_dir:
            out_dir = self.txt_output_wav.text().strip() or self.default_output_dir
            self.txt_studio_output_wav.setText(out_dir)

        os.makedirs(out_dir, exist_ok=True)

        naming_fmt = "name_turn" if self.cb_studio_naming.currentIndex() == 0 else "seq_name_turn"
        merge_full = self.chk_studio_merge.isChecked()
        pause_sec = float(self.spin_studio_pause.value())

        gen_config = OmniVoiceGenerationConfig(
            num_step=self.slider_steps.value() if hasattr(self, 'slider_steps') else 26,
            guidance_scale=self.slider_guidance.value() / 10.0 if hasattr(self, 'slider_guidance') else 2.0,
            t_shift=self.slider_t_shift.value() / 100.0 if hasattr(self, 'slider_t_shift') else 0.1,
            layer_penalty_factor=self.slider_layer_penalty.value() / 10.0 if hasattr(self, 'slider_layer_penalty') else 5.0,
            class_temperature=self.slider_class_temp.value() / 100.0 if hasattr(self, 'slider_class_temp') else 0.0,
            position_temperature=self.slider_pos_temp.value() / 10.0 if hasattr(self, 'slider_pos_temp') else 1.0,
            denoise=self.chk_denoise.isChecked() if hasattr(self, 'chk_denoise') else True,
            preprocess_prompt=self.chk_preprocess.isChecked() if hasattr(self, 'chk_preprocess') else True,
            postprocess_output=self.chk_postprocess.isChecked() if hasattr(self, 'chk_postprocess') else True,
        )
        kwargs = {
            "generation_config": gen_config,
            "fast_transfer": self.chk_fast_transfer.isChecked() if hasattr(self, 'chk_fast_transfer') else True,
            "auto_qa": self.chk_auto_qa.isChecked() if hasattr(self, 'chk_auto_qa') else True,
        }

        self.set_controls_enabled(False)
        self.btn_studio_stop.setEnabled(True)
        self.list_studio_files.clear()
        self.lbl_studio_files_header.setText("Danh Sách File Audio Xuất Ra (0 files)")

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        self.lbl_overall.setText("Overall: Generating Multi-speaker Studio Audio (Colab GPU)...")
        self.progress_overall.setValue(0)
        self.lbl_overall_val.setText("0%")
        self.status_updated.emit(self.workflow_id, "running", "Generating Studio Audio...")
        self.log(f"🎭 [Studio] Bắt đầu sản xuất kịch bản đa nhân vật... ({len(roster)} nhân vật trong bảng phân vai)")

        self.studio_worker = MultiSpeakerStudioWorker(
            text=text,
            roster=roster,
            output_dir=out_dir,
            naming_format=naming_fmt,
            merge_full=merge_full,
            pause_duration=pause_sec,
            kwargs=kwargs,
            colab_client=self.colab_client,
        )
        self.studio_worker.progress.connect(self.on_synth_progress)
        self.studio_worker.segment_done.connect(self.on_studio_segment_done)
        self.studio_worker.finished.connect(self.on_studio_synth_finished)
        self.studio_worker.start()

    def stop_multi_speaker_studio(self):
        if hasattr(self, 'studio_worker') and self.studio_worker and self.studio_worker.isRunning():
            self.log("🛑 Đang gửi tín hiệu dừng tới Multi-speaker Studio...")
            self.studio_worker.stop()
            self.btn_studio_stop.setEnabled(False)

    def on_studio_segment_done(self, global_seq: int, file_path: str):
        fname = os.path.basename(file_path)
        item = QListWidgetItem(f"🔊 [{global_seq:02d}] {fname}")
        item.setData(Qt.UserRole, file_path)
        self.list_studio_files.addItem(item)
        self.list_studio_files.scrollToBottom()
        cnt = self.list_studio_files.count()
        self.lbl_studio_files_header.setText(f"Danh Sách File Audio Xuất Ra ({cnt} files)")
        self.log(f"✅ [Studio] Đoạn {global_seq:02d} hoàn thành -> {fname}")

    def on_studio_synth_finished(self, generated_files: list, master_path: str, error: str):
        self.elapsed_timer.stop()
        self.set_controls_enabled(True)
        if hasattr(self, 'btn_studio_stop'):
            self.btn_studio_stop.setEnabled(False)
        self.progress_overall.setValue(100)
        self.lbl_overall_val.setText("100%")
        self.lbl_overall.setText("Overall: Idle")
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if error:
            if error != "Quá trình đã dừng bởi người dùng.":
                self.log(f"❌ [Studio] Lỗi tạo Multi-speaker Studio: {error}")
                self.status_updated.emit(self.workflow_id, "error", str(error))
                QMessageBox.critical(self.window(), f"❌ Thất Bại · {self.workflow_name}", f"[{self.workflow_name}] Lỗi kịch bản Multi-speaker Studio:\n{error}")
            else:
                self.log("🛑 [Studio] Đã dừng theo yêu cầu của người dùng.")
        else:
            if master_path:
                master_name = os.path.basename(master_path)
                m_item = QListWidgetItem(f"⭐ [Master] {master_name}")
                m_item.setData(Qt.UserRole, master_path)
                self.list_studio_files.insertItem(0, m_item)
                self.last_output_path = master_path
            elif generated_files:
                self.last_output_path = generated_files[0]

            total_cnt = len(generated_files)
            info_msg = f"Đã xuất thành công {total_cnt} file audio kịch bản!"
            if master_path:
                info_msg += f"\nFile tổng Master: {os.path.basename(master_path)}"
            self.log(f"🎉 [Studio] {info_msg}")
            self.status_updated.emit(self.workflow_id, "done", f"{total_cnt} files")
            QMessageBox.information(
                self.window(),
                f"🎉 Hoàn Thành · {self.workflow_name}",
                f"[{self.workflow_name}] {info_msg}\n\n📁 Thư mục lưu:\n{self.txt_studio_output_wav.text().strip()}"
            )

