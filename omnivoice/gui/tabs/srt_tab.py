"""
Voice SRT Tab Mixin (Subtitle Audio Dubbing)
"""
import os
import re
import json
import time
import soundfile as sf
import numpy as np

from PySide6.QtCore import Qt, QUrl, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QLineEdit, QTextEdit, QPlainTextEdit, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QFileDialog, QMessageBox, QGroupBox,
    QSplitter, QSlider, QComboBox, QCheckBox, QApplication, QFormLayout, QFrame
)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput

from omnivoice.workers import SrtSynthesisWorker
from omnivoice.models.config import OmniVoiceGenerationConfig
from omnivoice.utils.voice_utils import sanitize_instruct_input, filter_clone_metadata_instruct
from omnivoice.gui.styles import apply_elevated_shadow, apply_neon_button_glow


class VoiceSrtTabMixin:
    """Mixin containing all UI building and logic for Voice SRT Tab."""
    def create_voice_srt_tab(self):
        tab = QWidget()
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        tab_layout.setSpacing(0)

        self.srt_splitter = QSplitter(Qt.Horizontal)
        self.srt_splitter.setHandleWidth(6)
        self.srt_splitter.setChildrenCollapsible(False)

        # =====================================================================
        # LEFT PANE: SRT Input, Voice Card, Export Mode & Action Bar
        # =====================================================================
        left_widget = QWidget()
        left_col = QVBoxLayout(left_widget)
        left_col.setContentsMargins(4, 4, 6, 4)
        left_col.setSpacing(8)

        # 1. 3D Floating Glass SRT Editor Card
        srt_editor_card = QFrame()
        srt_editor_card.setObjectName("editorCard")
        apply_elevated_shadow(srt_editor_card, blur_radius=32, offset_y=7, alpha=170)
        srt_editor_layout = QVBoxLayout(srt_editor_card)
        srt_editor_layout.setContentsMargins(12, 10, 12, 10)
        srt_editor_layout.setSpacing(8)

        srt_header = QHBoxLayout()
        lbl_srt = QLabel("📝 Nội Dung Phụ Đề SRT (Subtitle Script)")
        lbl_srt.setStyleSheet("font-weight: 700; font-size: 13px;")
        srt_header.addWidget(lbl_srt)
        srt_header.addStretch()

        btn_browse_srt = QPushButton("📂 Nạp File SRT...")
        btn_browse_srt.setProperty("class", "btnSecondary")
        self.btn_browse_srt = btn_browse_srt
        btn_browse_srt.clicked.connect(self.browse_srt_file)
        srt_header.addWidget(btn_browse_srt)
        srt_editor_layout.addLayout(srt_header)

        self.txt_srt_content = QTextEdit()
        self.txt_srt_content.setPlaceholderText("Dán nội dung phụ đề SRT hoặc bấm '📂 Nạp File SRT...' để tải file phụ đề vào đây...")
        srt_editor_layout.addWidget(self.txt_srt_content, stretch=1)
        left_col.addWidget(srt_editor_card, stretch=1)

        # 3. Voice Selection Card
        srt_voice_card = QGroupBox("🎙️ Chọn Giọng Đọc Phụ Đề SRT")
        apply_elevated_shadow(srt_voice_card, blur_radius=30, offset_y=6, alpha=165)
        srt_voice_layout = QHBoxLayout(srt_voice_card)
        srt_voice_layout.setContentsMargins(10, 8, 10, 8)
        srt_voice_layout.setSpacing(6)

        cv_lbl = QLabel("Giọng mẫu (.pt):")
        cv_lbl.setMinimumWidth(100)
        cv_lbl.setStyleSheet("font-weight: 600;")
        srt_voice_layout.addWidget(cv_lbl)
        self.cb_srt_created_voice = QComboBox()
        self.cb_srt_created_voice.activated.connect(self.on_srt_voice_selected)
        srt_voice_layout.addWidget(self.cb_srt_created_voice, stretch=1)

        self.btn_srt_refresh_voice = QPushButton("🔄 Refresh")
        self.btn_srt_refresh_voice.clicked.connect(self.refresh_created_voices)
        srt_voice_layout.addWidget(self.btn_srt_refresh_voice)

        self.btn_srt_open_lib = QPushButton("🎧 Thư Viện...")
        self.btn_srt_open_lib.setProperty("class", "btnSecondary")
        self.btn_srt_open_lib.setToolTip("Mở Thư Viện Giọng Nói để xem trực quan, nghe thử và chọn giọng lồng tiếng SRT")
        self.btn_srt_open_lib.clicked.connect(lambda: self.open_voice_library_modal(self.cb_srt_created_voice))
        srt_voice_layout.addWidget(self.btn_srt_open_lib)
        left_col.addWidget(srt_voice_card)

        # 4. Output Mode & Naming Options (1-of-2 Mutually Exclusive)
        srt_opt_box = QGroupBox("⚙️ Tùy Chọn Xuất Audio SRT (Ghép Tổng / Tách Lẻ Từng Câu)")
        apply_elevated_shadow(srt_opt_box, blur_radius=30, offset_y=6, alpha=165)
        self.grp_srt_export_opts = srt_opt_box
        srt_opt_layout = QVBoxLayout(srt_opt_box)
        srt_opt_layout.setContentsMargins(10, 6, 10, 8)
        srt_opt_layout.setSpacing(8)

        srt_chk_row = QHBoxLayout()
        srt_chk_row.setSpacing(18)
        self.chk_srt_merge = QCheckBox("Ghép 1 file tổng chuẩn Timeline (Full Master)")
        self.chk_srt_merge.setChecked(True)
        self.chk_srt_split = QCheckBox("Tách lẻ từng câu phụ đề (CapCut / Premiere)")
        self.chk_srt_split.setChecked(False)
        self.chk_srt_merge.toggled.connect(self._on_srt_merge_toggled)
        self.chk_srt_split.toggled.connect(self._on_srt_split_toggled)
        srt_chk_row.addWidget(self.chk_srt_merge)
        srt_chk_row.addWidget(self.chk_srt_split)
        srt_chk_row.addStretch()
        srt_opt_layout.addLayout(srt_chk_row)

        srt_naming_row = QHBoxLayout()
        lbl_srt_naming = QLabel("Quy tắc đặt tên file lẻ:")
        lbl_srt_naming.setStyleSheet("font-weight: 600; font-size: 12px;")
        srt_naming_row.addWidget(lbl_srt_naming)
        self.cb_srt_naming = QComboBox()
        self.cb_srt_naming.addItem("[Tên Giọng]_[Lượt].wav")
        self.cb_srt_naming.addItem("[STT]_[Tên Giọng]_[Lượt].wav")
        self.cb_srt_naming.setToolTip(
            "Quy tắc đặt tên file lẻ:\n"
            "• [Tên Giọng]_[Lượt].wav (vd: nu-1-en_1.wav, nu-1-en_2.wav)\n"
            "• [STT]_[Tên Giọng]_[Lượt].wav (vd: 001_nu-1-en_1.wav, 002_nam-1-en_2.wav)"
        )
        self.cb_srt_naming.setEnabled(False)
        self.cb_srt_naming.currentIndexChanged.connect(lambda _: self.save_parent_workflows())
        srt_naming_row.addWidget(self.cb_srt_naming, stretch=1)
        srt_opt_layout.addLayout(srt_naming_row)

        output_layout = QHBoxLayout()
        output_layout.setSpacing(6)
        out_lbl = QLabel("Thư mục xuất:")
        out_lbl.setMinimumWidth(100)
        out_lbl.setStyleSheet("font-weight: 600;")
        output_layout.addWidget(out_lbl)
        self.txt_srt_output_wav = QLineEdit()
        self.txt_srt_output_wav.setText(self.default_output_dir)
        self.txt_srt_output_wav.editingFinished.connect(self.on_srt_output_dir_edited)
        output_layout.addWidget(self.txt_srt_output_wav, stretch=1)

        btn_output_browse = QPushButton("📁 Chọn...")
        self.btn_srt_output_browse = btn_output_browse
        self.btn_output_browse = btn_output_browse
        btn_output_browse.clicked.connect(self.browse_srt_output)
        output_layout.addWidget(btn_output_browse)
        srt_opt_layout.addLayout(output_layout)

        left_col.addWidget(srt_opt_box)

        # 5. Primary Action Buttons Bar
        btn_action_layout = QHBoxLayout()
        btn_action_layout.setSpacing(8)
        self.btn_srt_open_folder = QPushButton("📂 Mở Thư Mục")
        self.btn_srt_open_folder.setProperty("class", "btnSecondary")
        self.btn_srt_open_folder.clicked.connect(self.open_srt_output_folder)
        self.btn_srt_open_last = QPushButton("🔊 Nghe File Cuối")
        self.btn_srt_open_last.setProperty("class", "btnSecondary")
        self.btn_srt_open_last.clicked.connect(self.open_srt_last_output)
        self.btn_srt_generate = QPushButton("✨ Generate SRT Audio")
        self.btn_srt_generate.setProperty("class", "btnPrimaryAction")
        self.btn_srt_generate.clicked.connect(self.generate_srt)
        apply_neon_button_glow(self.btn_srt_generate)
        self.btn_srt_stop = QPushButton("⏹️ Stop")
        self.btn_srt_stop.setProperty("class", "btnDanger")
        self.btn_srt_stop.clicked.connect(self.stop_srt_synth)
        self.btn_srt_stop.setEnabled(False)

        btn_action_layout.addWidget(self.btn_srt_open_folder)
        btn_action_layout.addWidget(self.btn_srt_open_last)
        btn_action_layout.addWidget(self.btn_srt_generate, stretch=2)
        btn_action_layout.addWidget(self.btn_srt_stop)
        left_col.addLayout(btn_action_layout)

        self.srt_splitter.addWidget(left_widget)

        # =====================================================================
        # RIGHT PANE: SRT Generation Settings & Batch Queue
        # =====================================================================
        right_widget = QWidget()
        right_col = QVBoxLayout(right_widget)
        right_col.setContentsMargins(6, 4, 4, 4)
        right_col.setSpacing(8)

        # 1. SRT Generation Settings Card (Clean Essentials + Collapsible Advanced Sliders)
        gen_box = QFrame()
        gen_box.setObjectName("editorCard")
        apply_elevated_shadow(gen_box, blur_radius=32, offset_y=7, alpha=170)
        self.grp_srt_settings = gen_box
        gen_main_layout = QVBoxLayout(gen_box)
        gen_main_layout.setContentsMargins(12, 9, 12, 9)
        gen_main_layout.setSpacing(7)

        srt_hdr_row = QHBoxLayout()
        srt_hdr_row.setSpacing(8)
        lbl_srt_gen_hdr = QLabel("🎛️ SRT Generation Settings (Thông Số AI)")
        lbl_srt_gen_hdr.setStyleSheet("font-weight: 700; font-size: 12.5px;")
        srt_hdr_row.addWidget(lbl_srt_gen_hdr)
        srt_hdr_row.addStretch()

        self.chk_srt_fast_transfer = QCheckBox("⚡ Tải siêu tốc")
        self.chk_srt_fast_transfer.setChecked(True)
        self.chk_srt_fast_transfer.setToolTip(
            "Nén các phân đoạn phụ đề SRT siêu tốc khi truyền tải qua Cloudflare."
        )
        srt_hdr_row.addWidget(self.chk_srt_fast_transfer)

        self.btn_srt_adv_toggle = QPushButton("⚙️ Nâng cao ▸")
        self.btn_srt_adv_toggle.setProperty("class", "btnSecondary")
        self.btn_srt_adv_toggle.setCheckable(True)
        self.btn_srt_adv_toggle.setChecked(False)
        self.btn_srt_adv_toggle.setStyleSheet("QPushButton { padding: 3px 10px; font-size: 11.5px; }")
        self.btn_srt_adv_toggle.setToolTip("Mở / Thu gọn các thanh trượt AI chuyên sâu (Steps, Guidance, t_shift, Layer Pen, Temp)")
        self.btn_srt_adv_toggle.clicked.connect(self._toggle_srt_advanced_settings)
        srt_hdr_row.addWidget(self.btn_srt_adv_toggle)
        gen_main_layout.addLayout(srt_hdr_row)

        top_row1 = QHBoxLayout()
        top_row1.setSpacing(10)

        lbl_lang = QLabel("Language:")
        lbl_lang.setStyleSheet("font-weight: 600; font-size: 12px;")
        top_row1.addWidget(lbl_lang)

        self.cb_srt_lang = QComboBox()
        self.cb_srt_lang.addItems(["Auto", "Vietnamese", "English"])
        self.cb_srt_lang.setCurrentText("Auto")
        self.cb_srt_lang.setMinimumWidth(115)
        self.cb_srt_lang.setToolTip(
            "• Auto (Khuyên dùng): Tự động định tuyến từng dòng phụ đề (Thuần Việt / Thuần Anh / Song ngữ Việt-Anh mượt).\n"
            "• Vietnamese / English: Khóa cố định 1 ngôn ngữ."
        )
        top_row1.addWidget(self.cb_srt_lang)
        top_row1.addStretch()

        self.chk_srt_denoise = QCheckBox("Denoise")
        self.chk_srt_denoise.setChecked(True)
        self.chk_srt_preprocess = QCheckBox("Preprocess")
        self.chk_srt_preprocess.setChecked(True)
        self.chk_srt_postprocess = QCheckBox("Postprocess")
        self.chk_srt_postprocess.setChecked(True)

        top_row1.addWidget(self.chk_srt_denoise)
        top_row1.addWidget(self.chk_srt_preprocess)
        top_row1.addWidget(self.chk_srt_postprocess)
        gen_main_layout.addLayout(top_row1)

        # Essential Slider: Speed
        srt_speed_row = QHBoxLayout()
        srt_speed_row.setSpacing(8)
        lbl_srt_sp = QLabel("Speed:")
        lbl_srt_sp.setStyleSheet("font-weight: 600; font-size: 12px;")
        lbl_srt_sp.setMinimumWidth(52)
        self.slider_srt_speed = QSlider(Qt.Horizontal)
        self.slider_srt_speed.setRange(50, 150)
        self.slider_srt_speed.setValue(100)
        self.lbl_srt_speed = QLabel("1.00")
        self.lbl_srt_speed.setProperty("pill", "true")
        self.lbl_srt_speed.setAlignment(Qt.AlignCenter)
        self.lbl_srt_speed.setMinimumWidth(40)
        self.slider_srt_speed.valueChanged.connect(self.on_srt_speed_value_changed)
        self.slider_srt_speed.sliderReleased.connect(self.save_parent_workflows)
        srt_speed_row.addWidget(lbl_srt_sp)
        srt_speed_row.addWidget(self.slider_srt_speed, stretch=1)
        srt_speed_row.addWidget(self.lbl_srt_speed)
        gen_main_layout.addLayout(srt_speed_row)

        # Collapsible Advanced Sliders
        self.srt_adv_container = QWidget()
        sliders_layout = QHBoxLayout(self.srt_adv_container)
        sliders_layout.setContentsMargins(0, 4, 0, 0)
        sliders_layout.setSpacing(12)

        # Left Column Sliders
        col1_form = QFormLayout()
        col1_form.setVerticalSpacing(4)
        col1_form.setHorizontalSpacing(6)
        col1_form.setContentsMargins(0, 0, 0, 0)

        # Steps
        self.slider_srt_steps = QSlider(Qt.Horizontal)
        self.slider_srt_steps.setRange(4, 64)
        self.slider_srt_steps.setValue(26)
        self.lbl_srt_steps = QLabel("26")
        self.lbl_srt_steps.setProperty("pill", "true")
        self.lbl_srt_steps.setAlignment(Qt.AlignCenter)
        self.lbl_srt_steps.setMinimumWidth(36)
        self.slider_srt_steps.valueChanged.connect(self.on_srt_steps_value_changed)
        self.slider_srt_steps.sliderReleased.connect(self.save_parent_workflows)
        h_steps = QHBoxLayout()
        h_steps.addWidget(self.slider_srt_steps)
        h_steps.addWidget(self.lbl_srt_steps)
        col1_form.addRow("Steps", h_steps)

        # Guidance
        self.slider_srt_guidance = QSlider(Qt.Horizontal)
        self.slider_srt_guidance.setRange(0, 40)
        self.slider_srt_guidance.setValue(20)
        self.lbl_srt_guidance = QLabel("2.0")
        self.lbl_srt_guidance.setProperty("pill", "true")
        self.lbl_srt_guidance.setAlignment(Qt.AlignCenter)
        self.lbl_srt_guidance.setMinimumWidth(36)
        self.slider_srt_guidance.valueChanged.connect(lambda v: self.lbl_srt_guidance.setText(f"{v/10:.1f}"))
        h_guidance = QHBoxLayout()
        h_guidance.addWidget(self.slider_srt_guidance)
        h_guidance.addWidget(self.lbl_srt_guidance)
        col1_form.addRow("Guidance", h_guidance)

        # t_shift
        self.slider_srt_t_shift = QSlider(Qt.Horizontal)
        self.slider_srt_t_shift.setRange(0, 100)
        self.slider_srt_t_shift.setValue(10)
        self.lbl_srt_t_shift = QLabel("0.10")
        self.lbl_srt_t_shift.setProperty("pill", "true")
        self.lbl_srt_t_shift.setAlignment(Qt.AlignCenter)
        self.lbl_srt_t_shift.setMinimumWidth(36)
        self.slider_srt_t_shift.valueChanged.connect(lambda v: self.lbl_srt_t_shift.setText(f"{v/100:.2f}"))
        h_ts = QHBoxLayout()
        h_ts.addWidget(self.slider_srt_t_shift)
        h_ts.addWidget(self.lbl_srt_t_shift)
        col1_form.addRow("t_shift", h_ts)

        sliders_layout.addLayout(col1_form, stretch=1)

        # Right Column Sliders
        col2_form = QFormLayout()
        col2_form.setVerticalSpacing(4)
        col2_form.setHorizontalSpacing(6)
        col2_form.setContentsMargins(0, 0, 0, 0)

        # Layer Penalty
        self.slider_srt_layer_penalty = QSlider(Qt.Horizontal)
        self.slider_srt_layer_penalty.setRange(0, 100)
        self.slider_srt_layer_penalty.setValue(50)
        self.lbl_srt_layer_penalty = QLabel("5.00")
        self.lbl_srt_layer_penalty.setProperty("pill", "true")
        self.lbl_srt_layer_penalty.setAlignment(Qt.AlignCenter)
        self.lbl_srt_layer_penalty.setMinimumWidth(36)
        self.slider_srt_layer_penalty.valueChanged.connect(lambda v: self.lbl_srt_layer_penalty.setText(f"{v/10:.2f}"))
        h_lp = QHBoxLayout()
        h_lp.addWidget(self.slider_srt_layer_penalty)
        h_lp.addWidget(self.lbl_srt_layer_penalty)
        col2_form.addRow("Layer Pen", h_lp)

        # Pos Temp
        self.slider_srt_pos_temp = QSlider(Qt.Horizontal)
        self.slider_srt_pos_temp.setRange(0, 100)
        self.slider_srt_pos_temp.setValue(30)
        self.lbl_srt_pos_temp = QLabel("3.00")
        self.lbl_srt_pos_temp.setProperty("pill", "true")
        self.lbl_srt_pos_temp.setAlignment(Qt.AlignCenter)
        self.lbl_srt_pos_temp.setMinimumWidth(36)
        self.slider_srt_pos_temp.setToolTip(
            "Độ linh hoạt đường cong ngữ điệu (khuyến nghị 3.00–4.50 cho thuyết minh có cảm xúc)."
        )
        self.slider_srt_pos_temp.valueChanged.connect(lambda v: self.lbl_srt_pos_temp.setText(f"{v/10:.2f}"))
        h_pt = QHBoxLayout()
        h_pt.addWidget(self.slider_srt_pos_temp)
        h_pt.addWidget(self.lbl_srt_pos_temp)
        col2_form.addRow("Pos Temp", h_pt)

        # Class Temp
        self.slider_srt_class_temp = QSlider(Qt.Horizontal)
        self.slider_srt_class_temp.setRange(0, 100)
        self.slider_srt_class_temp.setValue(0)
        self.lbl_srt_class_temp = QLabel("0.00")
        self.lbl_srt_class_temp.setProperty("pill", "true")
        self.lbl_srt_class_temp.setAlignment(Qt.AlignCenter)
        self.lbl_srt_class_temp.setMinimumWidth(36)
        self.slider_srt_class_temp.valueChanged.connect(lambda v: self.lbl_srt_class_temp.setText(f"{v/100:.2f}"))
        h_ct = QHBoxLayout()
        h_ct.addWidget(self.slider_srt_class_temp)
        h_ct.addWidget(self.lbl_srt_class_temp)
        col2_form.addRow("Class Temp", h_ct)

        sliders_layout.addLayout(col2_form, stretch=1)
        self.srt_adv_container.setVisible(False)
        gen_main_layout.addWidget(self.srt_adv_container)

        right_col.addWidget(gen_box)

        # 2. Batch Subtitle Queue Box (.srt)
        srt_queue_box = QGroupBox("📋 Hàng Chờ File Phụ Đề Hàng Loạt (.srt)")
        apply_elevated_shadow(srt_queue_box, blur_radius=32, offset_y=7, alpha=170)
        self.grp_srt_batch_queue = srt_queue_box
        srt_queue_layout = QVBoxLayout(srt_queue_box)
        srt_queue_layout.setContentsMargins(10, 10, 10, 10)
        srt_queue_layout.setSpacing(6)

        # Action Button Toolbar
        srt_btn_bar = QHBoxLayout()
        srt_btn_bar.setSpacing(6)

        self.btn_add_srt_queue_files = QPushButton("➕ Thêm File (.srt)")
        self.btn_add_srt_queue_files.setProperty("class", "btnSecondary")
        self.btn_add_srt_queue_files.setToolTip("Chọn 1 hoặc nhiều file phụ đề .srt")
        self.btn_add_srt_queue_files.clicked.connect(self.add_srt_queue_files)
        srt_btn_bar.addWidget(self.btn_add_srt_queue_files)

        self.btn_add_srt_queue_folder = QPushButton("📁 Thêm Thư Mục")
        self.btn_add_srt_queue_folder.setProperty("class", "btnSecondary")
        self.btn_add_srt_queue_folder.setToolTip("Quét tất cả file .srt trong một thư mục")
        self.btn_add_srt_queue_folder.clicked.connect(self.add_srt_queue_folder)
        srt_btn_bar.addWidget(self.btn_add_srt_queue_folder)

        self.btn_remove_srt_queue_selected = QPushButton("🗑️ Xóa")
        self.btn_remove_srt_queue_selected.setProperty("class", "btnSecondary")
        self.btn_remove_srt_queue_selected.setToolTip("Xóa các file phụ đề đang chọn khỏi hàng chờ")
        self.btn_remove_srt_queue_selected.clicked.connect(self.remove_srt_queue_selected)
        srt_btn_bar.addWidget(self.btn_remove_srt_queue_selected)

        self.btn_clear_srt_queue = QPushButton("🧹 Xóa Hết")
        self.btn_clear_srt_queue.setProperty("class", "btnSecondary")
        self.btn_clear_srt_queue.setToolTip("Làm sạch toàn bộ hàng chờ phụ đề")
        self.btn_clear_srt_queue.clicked.connect(self.clear_srt_queue)
        srt_btn_bar.addWidget(self.btn_clear_srt_queue)

        srt_queue_layout.addLayout(srt_btn_bar)

        # Table of SRT Queue Items
        self.tbl_srt_queue = QTableWidget(0, 4)
        self.tbl_srt_queue.setHorizontalHeaderLabels(["#", "Tên File Phụ Đề", "Số câu (Cues)", "Trạng thái"])
        self.tbl_srt_queue.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_srt_queue.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tbl_srt_queue.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_srt_queue.verticalHeader().setVisible(False)
        self.tbl_srt_queue.setShowGrid(False)
        self.tbl_srt_queue.setAlternatingRowColors(True)
        self.tbl_srt_queue.horizontalHeader().setStretchLastSection(True)
        self.tbl_srt_queue.setColumnWidth(0, 36)
        self.tbl_srt_queue.setColumnWidth(1, 210)
        self.tbl_srt_queue.setColumnWidth(2, 85)
        self.tbl_srt_queue.itemDoubleClicked.connect(self.on_srt_queue_item_double_clicked)
        srt_queue_layout.addWidget(self.tbl_srt_queue, stretch=1)

        # Separate Bottom Control Frame (Prevent Overlap 100%)
        srt_opt_bar = QHBoxLayout()
        srt_opt_bar.setContentsMargins(2, 0, 2, 0)
        srt_opt_bar.setSpacing(8)
        self.chk_srt_queue_next_to_source = QCheckBox("📂 Lưu cạnh file gốc")
        self.chk_srt_queue_next_to_source.setChecked(True)
        self.chk_srt_queue_next_to_source.setToolTip(
            "Bật (Khuyên dùng): Xuất âm thanh SRT ngay cạnh file .srt gốc (chống ghi đè khi chạy nhiều thư mục).\n"
            "Tắt: Xuất tập trung về ô 'Thư mục xuất:' bên trái."
        )
        self.chk_srt_queue_next_to_source.toggled.connect(lambda _: self.save_parent_workflows())
        srt_opt_bar.addWidget(self.chk_srt_queue_next_to_source)
        srt_opt_bar.addStretch()

        self.btn_open_srt_queue_dir = QPushButton("📂 Mở Đích")
        self.btn_open_srt_queue_dir.setProperty("class", "btnSecondary")
        self.btn_open_srt_queue_dir.setToolTip("Mở thư mục kết quả của file .srt đang chọn (hoặc file vừa hoàn tất)")
        self.btn_open_srt_queue_dir.clicked.connect(
            lambda: self._open_queue_item_folder(
                self.srt_queue,
                self.tbl_srt_queue,
                self.txt_srt_output_wav.text().strip() or self.default_output_dir,
            )
        )
        srt_opt_bar.addWidget(self.btn_open_srt_queue_dir)
        srt_queue_layout.addLayout(srt_opt_bar)

        srt_ctrl_frame = QFrame()
        srt_ctrl_bar = QHBoxLayout(srt_ctrl_frame)
        srt_ctrl_bar.setContentsMargins(4, 2, 4, 4)
        srt_ctrl_bar.setSpacing(10)

        self.lbl_srt_queue_status = QLabel("Hàng chờ: 0 file phụ đề")
        self.lbl_srt_queue_status.setStyleSheet("font-size: 11.5px; font-weight: 700;")
        srt_ctrl_bar.addWidget(self.lbl_srt_queue_status, stretch=1)

        self.btn_start_srt_queue = QPushButton("▶️ Chạy Hàng Chờ")
        self.btn_start_srt_queue.setProperty("class", "btnPrimaryAction")
        self.btn_start_srt_queue.setToolTip("Xử lý lần lượt từng file phụ đề trong hàng chờ")
        self.btn_start_srt_queue.clicked.connect(self.start_srt_queue)
        srt_ctrl_bar.addWidget(self.btn_start_srt_queue)

        self.btn_stop_srt_queue = QPushButton("⏹️ Dừng Hàng Chờ")
        self.btn_stop_srt_queue.setProperty("class", "btnDanger")
        self.btn_stop_srt_queue.setEnabled(False)
        self.btn_stop_srt_queue.setToolTip("Dừng quá trình xử lý hàng chờ phụ đề")
        self.btn_stop_srt_queue.clicked.connect(self.stop_srt_queue)
        srt_ctrl_bar.addWidget(self.btn_stop_srt_queue)

        srt_queue_layout.addWidget(srt_ctrl_frame)

        right_col.addWidget(srt_queue_box, stretch=1)
        self.srt_splitter.addWidget(right_widget)
        self.srt_splitter.setSizes([640, 480])

        tab_layout.addWidget(self.srt_splitter)

        self.tabs.addTab(tab, "Voice srt")

    def _toggle_srt_advanced_settings(self, checked: bool = False):
        vis = bool(checked)
        if hasattr(self, "srt_adv_container"):
            self.srt_adv_container.setVisible(vis)
        if hasattr(self, "btn_srt_adv_toggle"):
            self.btn_srt_adv_toggle.setChecked(vis)
            self.btn_srt_adv_toggle.setText("⚙️ Nâng cao ▾" if vis else "⚙️ Nâng cao ▸")

    def _on_srt_merge_toggled(self, checked: bool):
        if hasattr(self, 'chk_srt_split'):
            self.chk_srt_split.blockSignals(True)
            self.chk_srt_split.setChecked(not checked)
            self.chk_srt_split.blockSignals(False)
        if hasattr(self, 'cb_srt_naming') and hasattr(self, 'chk_srt_split'):
            self.cb_srt_naming.setEnabled(self.chk_srt_split.isChecked())
        self.save_parent_workflows(immediate=True)

    def _on_srt_split_toggled(self, checked: bool):
        if hasattr(self, 'chk_srt_merge'):
            self.chk_srt_merge.blockSignals(True)
            self.chk_srt_merge.setChecked(not checked)
            self.chk_srt_merge.blockSignals(False)
        if hasattr(self, 'cb_srt_naming'):
            self.cb_srt_naming.setEnabled(checked)
        self.save_parent_workflows(immediate=True)

    def add_srt_queue_files(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn file phụ đề .srt vào hàng chờ",
            "",
            "Subtitle Files (*.srt);;All Files (*)"
        )
        if not file_paths:
            return
        self._append_to_srt_queue(file_paths)

    def add_srt_queue_folder(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa file phụ đề .srt", "")
        if not dir_path:
            return
        srt_files = []
        for root, _, files in os.walk(dir_path):
            for f in sorted(files):
                if f.lower().endswith(".srt"):
                    srt_files.append(os.path.join(root, f))
        if not srt_files:
            QMessageBox.information(self, "Thông báo", "Không tìm thấy file .srt nào trong thư mục đã chọn.")
            return
        self._append_to_srt_queue(srt_files)

    def _append_to_srt_queue(self, file_paths):
        added = 0
        existing_paths = {item["file_path"] for item in self.srt_queue}
        for path in file_paths:
            if path in existing_paths:
                continue
            cue_count = self._count_srt_cues(path)
            self.srt_queue.append({
                "file_path": path,
                "filename": os.path.basename(path),
                "cue_count": cue_count,
                "status": "pending",  # pending, running, done, error
                "error_msg": "",
                "out_file": ""
            })
            existing_paths.add(path)
            added += 1

        self.refresh_srt_queue_table()
        if added > 0:
            self.log(f"📋 [Hàng Chờ SRT] Đã thêm {added} file phụ đề vào hàng chờ ({len(self.srt_queue)} tổng cộng).")
            self.save_parent_workflows()

    def _count_srt_cues(self, file_path):
        try:
            text = self._read_file_text(file_path)
            if not text:
                return 0
            cues = len(re.findall(r'\d{2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,\.]\d{3}', text))
            if cues > 0:
                return cues
            return len(re.findall(r'(?m)^\d+\s*$', text))
        except Exception:
            return 0

    def remove_srt_queue_selected(self):
        selected_rows = sorted(set(idx.row() for idx in self.tbl_srt_queue.selectedIndexes()), reverse=True)
        if not selected_rows:
            return
        for r in selected_rows:
            if 0 <= r < len(self.srt_queue):
                if self.is_srt_queue_running and r == self.srt_queue_current_index:
                    QMessageBox.warning(self, "Cảnh báo", "Không thể xóa file phụ đề đang được xử lý!")
                    continue
                del self.srt_queue[r]
        self.refresh_srt_queue_table()
        self.save_parent_workflows()

    def clear_srt_queue(self):
        if self.is_srt_queue_running:
            reply = QMessageBox.question(
                self,
                "Xác nhận",
                "Hàng chờ phụ đề đang chạy. Bạn có chắc muốn dừng và xóa toàn bộ hàng chờ không?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
            self.stop_srt_queue()
        self.srt_queue.clear()
        self.refresh_srt_queue_table()
        self.save_parent_workflows()

    def on_srt_queue_item_double_clicked(self, item):
        row = item.row()
        if 0 <= row < len(self.srt_queue):
            file_path = self.srt_queue[row]["file_path"]
            if os.path.exists(file_path):
                text = self._read_file_text(file_path)
                if text:
                    self.txt_srt_content.setPlainText(text)
                    self.log(f"👁️ [Hàng Chờ SRT] Đã nạp nội dung '{os.path.basename(file_path)}' vào ô nhập SRT để xem nhanh.")

    def refresh_srt_queue_table(self):
        self.tbl_srt_queue.setRowCount(len(self.srt_queue))
        done_cnt = 0
        for i, item in enumerate(self.srt_queue):
            # STT
            stt_item = QTableWidgetItem(str(i + 1))
            stt_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_srt_queue.setItem(i, 0, stt_item)

            # Filename
            disp_name = self._format_queue_display_name(self.srt_queue, item)
            fn_item = QTableWidgetItem(disp_name)
            fn_tip = f"Nguồn: {item['file_path']}"
            if item.get("out_dir"):
                fn_tip += f"\nĐích: {item['out_dir']}"
            fn_item.setToolTip(fn_tip)
            self.tbl_srt_queue.setItem(i, 1, fn_item)

            # Cues
            cues_str = f"{item['cue_count']:,} câu" if item.get("cue_count", 0) > 0 else "0 câu"
            cue_item = QTableWidgetItem(cues_str)
            cue_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_srt_queue.setItem(i, 2, cue_item)

            # Status
            status = item.get("status", "pending")
            status_item = QTableWidgetItem()
            if status == "pending":
                status_item.setText("⏳ Chờ chạy")
                status_item.setForeground(QColor("#94a3b8"))
            elif status == "running":
                status_item.setText("🔄 Đang tạo...")
                status_item.setForeground(QColor("#38bdf8"))
            elif status == "done":
                done_cnt += 1
                status_item.setText("✅ Hoàn thành")
                status_item.setForeground(QColor("#10b981"))
                if item.get("out_file"):
                    status_item.setToolTip(f"Đã lưu tại: {item['out_file']}")
            elif status == "error":
                status_item.setText("❌ Lỗi")
                status_item.setForeground(QColor("#ef4444"))
                if item.get("error_msg"):
                    status_item.setToolTip(item["error_msg"])
            status_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_srt_queue.setItem(i, 3, status_item)

        total = len(self.srt_queue)
        if total == 0:
            self.lbl_srt_queue_status.setText("Hàng chờ: 0 file phụ đề")
        else:
            self.lbl_srt_queue_status.setText(f"Tiến độ: {done_cnt}/{total} ({int(done_cnt/total*100) if total else 0}%)")

    def start_srt_queue(self):
        if not self.srt_queue:
            QMessageBox.information(self, "Thông báo", "Hàng chờ phụ đề đang rỗng! Vui lòng bấm '➕ Thêm File (.srt)' hoặc '📁 Thêm Thư Mục' để thêm file.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối' cho {self.workflow_name} trước khi chạy hàng chờ SRT.")
            return

        voice_name = self.cb_srt_created_voice.currentText().strip()
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        voice_path = os.path.join(voices_dir, f"{voice_name}.pt")
        if not os.path.exists(voice_path):
            QMessageBox.warning(self, "Cảnh báo", f"Không tìm thấy profile giọng '{voice_name}'.")
            return

        pending_items = [it for it in self.srt_queue if it["status"] != "done"]
        if not pending_items:
            reply = QMessageBox.question(
                self,
                "Khởi động lại",
                "Tất cả file phụ đề trong hàng chờ đã hoàn thành. Bạn có muốn đặt lại trạng thái và chạy lại từ đầu không?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                for it in self.srt_queue:
                    it["status"] = "pending"
                    it["error_msg"] = ""
                self.refresh_srt_queue_table()
            else:
                return

        self.is_srt_queue_running = True
        self.set_controls_enabled(False)
        self.btn_stop_srt_queue.setEnabled(True)
        self.log(f"🚀 [Hàng Chờ SRT] Bắt đầu xử lý hàng chờ phụ đề ({len(self.srt_queue)} file)...")
        self.process_next_srt_queue_item()

    def process_next_srt_queue_item(self):
        if not self.is_srt_queue_running:
            self._on_srt_queue_finished_all(stopped=True)
            return

        next_idx = -1
        for idx, item in enumerate(self.srt_queue):
            if item["status"] == "pending":
                next_idx = idx
                break

        if next_idx == -1:
            self._on_srt_queue_finished_all(stopped=False)
            return

        self.srt_queue_current_index = next_idx
        item = self.srt_queue[next_idx]
        item["status"] = "running"
        self.refresh_srt_queue_table()

        srt_text = self._read_file_text(item["file_path"])
        if not srt_text:
            item["status"] = "error"
            item["error_msg"] = "File rỗng hoặc không đọc được nội dung."
            self.log(f"⚠️ [Hàng Chờ SRT] File '{item['filename']}' rỗng, tự động bỏ qua sang file kế tiếp.")
            self.refresh_srt_queue_table()
            QTimer.singleShot(200, self.process_next_srt_queue_item)
            return

        voice_name = self.cb_srt_created_voice.currentText().strip()
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        voice_path = os.path.join(voices_dir, f"{voice_name}.pt")

        lang = self.cb_srt_lang.currentText()
        kwargs = {
            'language': None if lang == "Auto" else lang,
            'denoise': self.chk_srt_denoise.isChecked(),
            'preprocess_prompt': self.chk_srt_preprocess.isChecked(),
            'postprocess_output': self.chk_srt_postprocess.isChecked(),
            'fast_transfer': self.chk_srt_fast_transfer.isChecked() if hasattr(self, 'chk_srt_fast_transfer') else True,
            'generation_config': OmniVoiceGenerationConfig(
                num_step=self.slider_srt_steps.value(),
                guidance_scale=self.slider_srt_guidance.value() / 10.0,
                t_shift=self.slider_srt_t_shift.value() / 100.0,
                layer_penalty_factor=self.slider_srt_layer_penalty.value() / 10.0,
                class_temperature=self.slider_srt_class_temp.value() / 100.0,
                position_temperature=self.slider_srt_pos_temp.value() / 10.0,
                denoise=self.chk_srt_denoise.isChecked(),
            ),
            'speed': self.slider_srt_speed.value() / 100.0,
        }

        meta_path = os.path.join(voices_dir, f"{voice_name}.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta_info = json.load(f)
                    inst = filter_clone_metadata_instruct(meta_info.get("instruct", ""))
                    if inst:
                        kwargs["instruct"] = inst
            except Exception:
                pass

        self.lbl_overall.setText(f"SRT Queue [{next_idx + 1}/{len(self.srt_queue)}]: {item['filename']}...")
        self.progress_overall.setValue(5)
        self.status_updated.emit(self.workflow_id, "running", f"SRT Queue {next_idx + 1}/{len(self.srt_queue)}")

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        split_files = self.chk_srt_split.isChecked() if hasattr(self, 'chk_srt_split') else False
        merge_master = self.chk_srt_merge.isChecked() if hasattr(self, 'chk_srt_merge') else True
        naming_fmt = (
            "seq_name_turn"
            if (hasattr(self, 'cb_srt_naming') and self.cb_srt_naming.currentIndex() == 1)
            else "name_turn"
        )
        out_folder = self.txt_srt_output_wav.text().strip() or self.default_output_dir
        next_to_source = (
            self.chk_srt_queue_next_to_source.isChecked()
            if hasattr(self, "chk_srt_queue_next_to_source")
            else True
        )
        base_root, split_out_dir, _ = self._resolve_queue_output_paths(
            item, out_folder, next_to_source, split_files
        )
        item["out_dir"] = split_out_dir

        self.srt_queue_worker = SrtSynthesisWorker(
            srt_text,
            None,
            kwargs,
            colab_client=self.colab_client,
            voice_path=voice_path,
            split_files=split_files,
            merge_master=merge_master,
            output_dir=split_out_dir,
            naming_format=naming_fmt,
            voice_name=voice_name,
        )
        self.srt_queue_worker.progress.connect(self.on_synth_progress)
        self.srt_queue_worker.segment_done.connect(
            lambda seq, fp: self.log(f"✅ [Hàng Chờ SRT] Câu {seq:02d} -> {os.path.basename(fp)}")
        )
        self.srt_queue_worker.finished.connect(self.on_srt_queue_item_finished)
        self.srt_queue_worker.start()

    def on_srt_queue_item_finished(self, waveform, sr, error):
        self.elapsed_timer.stop()
        if self.srt_queue_current_index < 0 or self.srt_queue_current_index >= len(self.srt_queue):
            return

        item = self.srt_queue[self.srt_queue_current_index]
        if error:
            item["status"] = "error"
            item["error_msg"] = str(error)
            self.log(f"❌ [Hàng Chờ SRT] Lỗi file phụ đề '{item['filename']}': {error}")
        else:
            out_folder = self.txt_srt_output_wav.text().strip() or self.default_output_dir
            next_to_source = (
                self.chk_srt_queue_next_to_source.isChecked()
                if hasattr(self, "chk_srt_queue_next_to_source")
                else True
            )
            split_files = self.chk_srt_split.isChecked() if hasattr(self, 'chk_srt_split') else False
            base_root, worker_dir, out_file = self._resolve_queue_output_paths(
                item, out_folder, next_to_source, split_files
            )
            gen_files = getattr(self.srt_queue_worker, "generated_files", []) if hasattr(self, "srt_queue_worker") else []
            try:
                os.makedirs(base_root, exist_ok=True)
                if len(waveform) > 0:
                    sf.write(out_file, waveform, sr)
                    item["out_file"] = out_file
                    item["out_dir"] = worker_dir if gen_files else base_root
                    self.last_output_path = out_file
                elif gen_files:
                    item["out_file"] = gen_files[0]
                    item["out_dir"] = os.path.dirname(gen_files[0])
                    self.last_output_path = gen_files[0]
                item["status"] = "done"
                if gen_files and len(waveform) > 0:
                    self.log(f"✅ [Hàng Chờ SRT] Hoàn tất ({self.srt_queue_current_index + 1}/{len(self.srt_queue)}): '{item['filename']}' -> {len(gen_files)} file lẻ tại '{item['out_dir']}' + '{os.path.basename(out_file)}'")
                elif gen_files:
                    self.log(f"✅ [Hàng Chờ SRT] Hoàn tất ({self.srt_queue_current_index + 1}/{len(self.srt_queue)}): '{item['filename']}' -> {len(gen_files)} file lẻ tại: {item['out_dir']}")
                else:
                    self.log(f"✅ [Hàng Chờ SRT] Hoàn tất ({self.srt_queue_current_index + 1}/{len(self.srt_queue)}): '{item['filename']}' -> '{out_file}'")
            except Exception as e:
                item["status"] = "error"
                item["error_msg"] = f"Lỗi lưu file: {e}"
                self.log(f"❌ [Hàng Chờ SRT] Lỗi ghi file '{out_file}': {e}")

        # Kích hoạt dọn sạch VRAM GPU trên Google Colab ngay sau mỗi file phụ đề
        try:
            if hasattr(self, 'colab_client') and self.colab_client.is_configured():
                self.colab_client.purge_cache()
        except Exception:
            pass

        self.refresh_srt_queue_table()

        if self.is_srt_queue_running:
            # Nghỉ đệm 800ms (Breathing Interval) để VRAM xả hoàn toàn trước khi nạp file tiếp theo
            QTimer.singleShot(800, self.process_next_srt_queue_item)

    def stop_srt_queue(self):
        self.is_srt_queue_running = False
        if hasattr(self, 'srt_queue_worker') and self.srt_queue_worker.isRunning():
            self.srt_queue_worker.stop()
            self.srt_queue_worker.wait()

        if 0 <= self.srt_queue_current_index < len(self.srt_queue):
            curr_item = self.srt_queue[self.srt_queue_current_index]
            if curr_item["status"] == "running":
                curr_item["status"] = "pending"
                curr_item["error_msg"] = "Đã dừng bởi người dùng"
            self.refresh_srt_queue_table()

        self._on_srt_queue_finished_all(stopped=True)
        self.log("⏹️ [Hàng Chờ SRT] Đã dừng xử lý hàng chờ phụ đề.")

    def _on_srt_queue_finished_all(self, stopped=False):
        self.is_srt_queue_running = False
        self.srt_queue_current_index = -1
        self.elapsed_timer.stop()

        self.set_controls_enabled(True)

        self.lbl_overall.setText("Overall: Idle")
        self.lbl_overall_val.setText("0%")
        self.progress_overall.setValue(0)
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if not stopped and self.srt_queue:
            done_cnt = sum(1 for it in self.srt_queue if it["status"] == "done")
            total = len(self.srt_queue)
            QMessageBox.information(
                self.window(),
                f"🎉 Hoàn Thành Hàng Chờ SRT · {self.workflow_name}",
                f"[{self.workflow_name}] Đã xử lý xong hàng chờ file phụ đề SRT!\n\n"
                f"📊 Kết quả: {done_cnt}/{total} file hoàn tất thành công.\n"
                f"📁 File audio đã được lưu tại thư mục:\n{self.txt_srt_output_wav.text()}"
            )

    # ==============================================================================
    # BATCH MULTI-SPEAKER QUEUE METHODS (.TXT BATCH PROCESSING)
    # ==============================================================================
    def browse_srt_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Chọn file phụ đề SRT", "", "Subtitle Files (*.srt)")
        if file_path:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    self.txt_srt_content.setPlainText(f.read())
            except UnicodeDecodeError:
                try:
                    with open(file_path, "r", encoding="utf-8-sig") as f:
                        self.txt_srt_content.setPlainText(f.read())
                except Exception as e:
                    QMessageBox.critical(self, "Error", f"Lỗi đọc file SRT: {e}")

    def browse_srt_output(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất âm thanh SRT", self.txt_srt_output_wav.text())
        if dir_path:
            self.txt_srt_output_wav.setText(dir_path)
            if hasattr(self, 'txt_output_wav'):
                self.txt_output_wav.setText(dir_path)
            self.save_parent_workflows()

    def open_srt_output_folder(self):
        folder = self.txt_srt_output_wav.text()
        if os.path.exists(folder):
            os.startfile(folder)
        else:
            QMessageBox.warning(self, "Warning", "Thư mục output chưa tồn tại.")

    def open_srt_last_output(self):
        self.open_last_output()

    def generate_srt(self):
        srt_text = self.txt_srt_content.toPlainText().strip()
        if not srt_text:
            QMessageBox.warning(self, "Warning", "Vui lòng nhập hoặc chọn file SRT.")
            return

        voice_name = self.cb_srt_created_voice.currentText()
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        voice_path = os.path.join(voices_dir, f"{voice_name}.pt")

        if not os.path.exists(voice_path):
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng '{voice_name}'.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối' cho {self.workflow_name} trước khi tạo SRT audio.")
            return

        lang = self.cb_srt_lang.currentText()
        kwargs = {
            'language': None if lang == "Auto" else lang,
            'denoise': self.chk_srt_denoise.isChecked(),
            'preprocess_prompt': self.chk_srt_preprocess.isChecked(),
            'postprocess_output': self.chk_srt_postprocess.isChecked(),
            'fast_transfer': self.chk_srt_fast_transfer.isChecked() if hasattr(self, 'chk_srt_fast_transfer') else True,
            'generation_config': OmniVoiceGenerationConfig(
                num_step=self.slider_srt_steps.value(),
                guidance_scale=self.slider_srt_guidance.value() / 10.0,
                t_shift=self.slider_srt_t_shift.value() / 100.0,
                layer_penalty_factor=self.slider_srt_layer_penalty.value() / 10.0,
                class_temperature=self.slider_srt_class_temp.value() / 100.0,
                position_temperature=self.slider_srt_pos_temp.value() / 10.0,
                denoise=self.chk_srt_denoise.isChecked(),
            ),
            'speed': self.slider_srt_speed.value() / 100.0,
        }

        meta_path = os.path.join(voices_dir, f"{voice_name}.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta_info = json.load(f)
                    inst = filter_clone_metadata_instruct(meta_info.get("instruct", ""))
                    if inst:
                        kwargs["instruct"] = inst
            except Exception:
                pass

        self.set_controls_enabled(False)
        self.btn_srt_stop.setEnabled(True)

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        self.lbl_overall.setText("Overall: Generating SRT blocks (Colab GPU)...")
        self.progress_overall.setValue(0)
        self.lbl_overall_val.setText("0%")
        self.status_updated.emit(self.workflow_id, "running", "Generating SRT...")

        split_files = self.chk_srt_split.isChecked() if hasattr(self, 'chk_srt_split') else False
        merge_master = self.chk_srt_merge.isChecked() if hasattr(self, 'chk_srt_merge') else True
        naming_fmt = (
            "seq_name_turn"
            if (hasattr(self, 'cb_srt_naming') and self.cb_srt_naming.currentIndex() == 1)
            else "name_turn"
        )
        out_dir = self.txt_srt_output_wav.text().strip() or self.default_output_dir

        self.srt_worker = SrtSynthesisWorker(
            srt_text,
            None,
            kwargs,
            colab_client=self.colab_client,
            voice_path=voice_path,
            split_files=split_files,
            merge_master=merge_master,
            output_dir=out_dir,
            naming_format=naming_fmt,
            voice_name=voice_name,
        )
        self.srt_worker.progress.connect(self.on_synth_progress)
        self.srt_worker.segment_done.connect(
            lambda seq, fp: self.log(f"✅ [Voice SRT] Câu {seq:02d} hoàn thành -> {os.path.basename(fp)}")
        )
        self.srt_worker.finished.connect(self.on_srt_synth_finished)
        self.srt_worker.start()

    def stop_srt_synth(self):
        if getattr(self, 'is_srt_queue_running', False):
            self.stop_srt_queue()
            return
        if hasattr(self, 'srt_worker') and self.srt_worker.isRunning():
            self.srt_worker.stop()
            self.srt_worker.wait()
            self.on_srt_synth_finished(np.array([]), 24000, "Stopped by user")

    def on_srt_synth_finished(self, waveform, sampling_rate, error):
        self.elapsed_timer.stop()
        self.set_controls_enabled(True)
        self.btn_srt_stop.setEnabled(False)
        self.progress_overall.setValue(100)
        self.lbl_overall_val.setText("100%")
        self.lbl_overall.setText("Overall: Idle")
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if error:
            if error != "Stopped by user":
                self.log(f"Lỗi tạo SRT: {error}")
                self.status_updated.emit(self.workflow_id, "error", str(error))
                QMessageBox.critical(self.window(), f"❌ Thất Bại · {self.workflow_name}", f"[{self.workflow_name}] Lỗi tạo audio phụ đề SRT:\n{error}")
        else:
            gen_files = getattr(self.srt_worker, "generated_files", []) if hasattr(self, "srt_worker") else []
            out_dir = self.txt_srt_output_wav.text().strip() or self.default_output_dir
            try:
                os.makedirs(out_dir, exist_ok=True)
                out_path = ""
                out_filename = ""
                if len(waveform) > 0:
                    out_filename = f"srt_synth_{int(time.time())}.wav"
                    out_path = os.path.join(out_dir, out_filename)
                    sf.write(out_path, waveform, sampling_rate)
                    self.last_output_path = out_path
                elif gen_files:
                    self.last_output_path = gen_files[0]

                if gen_files and out_path:
                    self.log(f"✅ Tạo SRT thành công! Đã tách {len(gen_files)} file lẻ và lưu file tổng: {out_path}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files + Master")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã xuất thành công {len(gen_files)} file phụ đề tách lẻ và 1 file tổng Master!\n\n"
                        f"📁 File Master:\n{out_path}"
                    )
                elif gen_files:
                    self.log(f"✅ Tách lẻ SRT thành công ({len(gen_files)} files) tại: {out_dir}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tách lẻ thành công {len(gen_files)} file audio phụ đề SRT!\n\n"
                        f"📁 Thư mục lưu:\n{out_dir}"
                    )
                elif out_path:
                    self.log(f"✅ Tạo SRT thành công! Đã lưu: {out_path}")
                    self.status_updated.emit(self.workflow_id, "done", out_filename)
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã xuất audio phụ đề SRT thành công!\n\n"
                        f"📁 File đã lưu tại:\n{out_path}"
                    )
            except Exception as e:
                self.log(f"Lỗi lưu file SRT: {e}")
                QMessageBox.critical(self.window(), f"❌ Lỗi Lưu File · {self.workflow_name}", f"[{self.workflow_name}] Lỗi lưu file SRT:\n{e}")

