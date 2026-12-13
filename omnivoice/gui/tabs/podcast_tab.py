"""
Multi-Speaker Podcast Tab Mixin (2-speaker Dialogue Synthesis)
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

from omnivoice.workers import MultiSpeakerSynthesisWorker
from omnivoice.models.config import OmniVoiceGenerationConfig
from omnivoice.utils.voice_utils import sanitize_instruct_input
from omnivoice.gui.styles import apply_elevated_shadow, apply_neon_button_glow, get_theme_tokens


class PodcastTabMixin:
    """Mixin containing all UI building and logic for Multi-speaker Podcast Tab."""
    def create_multi_speaker_tab(self):
        tab = QWidget()
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        tab_layout.setSpacing(0)

        self.podcast_splitter = QSplitter(Qt.Horizontal)
        self.podcast_splitter.setHandleWidth(6)
        self.podcast_splitter.setChildrenCollapsible(False)

        # =====================================================================
        # LEFT PANE: Dialogue Script, Speaker Voices, Export Mode & Action Bar
        # =====================================================================
        left_widget = QWidget()
        left_col = QVBoxLayout(left_widget)
        left_col.setContentsMargins(4, 4, 6, 4)
        left_col.setSpacing(8)

        # 1. 3D Floating Glass Podcast Editor Card
        pod_editor_card = QFrame()
        pod_editor_card.setObjectName("editorCard")
        apply_elevated_shadow(pod_editor_card, blur_radius=32, offset_y=7, alpha=170)
        pod_editor_layout = QVBoxLayout(pod_editor_card)
        pod_editor_layout.setContentsMargins(12, 10, 12, 10)
        pod_editor_layout.setSpacing(8)

        script_header = QHBoxLayout()
        lbl_script = QLabel("👥 Kịch Bản Hội Thoại Multi-speaker (Podcast 2 Người)")
        lbl_script.setStyleSheet("font-weight: 700; font-size: 13px;")
        script_header.addWidget(lbl_script)
        script_header.addStretch()

        self.btn_insert_spk1 = QPushButton("➕ [Speaker 1]")
        self.btn_insert_spk1.setProperty("class", "btnSecondary")
        self.btn_insert_spk1.clicked.connect(lambda: self.insert_speaker_tag(1))
        script_header.addWidget(self.btn_insert_spk1)

        self.btn_insert_spk2 = QPushButton("➕ [Speaker 2]")
        self.btn_insert_spk2.setProperty("class", "btnSecondary")
        self.btn_insert_spk2.clicked.connect(lambda: self.insert_speaker_tag(2))
        script_header.addWidget(self.btn_insert_spk2)

        pod_editor_layout.addLayout(script_header)

        self.txt_multi_content = QTextEdit()
        self.txt_multi_content.setPlaceholderText(
            "Nhập kịch bản hội thoại Podcast giữa 2 người nói...\n\n"
            "Ví dụ:\n"
            "[Speaker 1] Xin chào quý vị khán giả, chào mừng đến với podcast công nghệ hôm nay.\n"
            "[Speaker 2] Chào anh! Rất vui được gặp lại mọi người và thảo luận chủ đề thú vị này.\n"
            "[Speaker 1] Hôm nay chúng ta sẽ cùng phân tích mô hình tạo giọng AI mới nhất."
        )
        self.txt_multi_content.textChanged.connect(self.update_multi_stats)
        pod_editor_layout.addWidget(self.txt_multi_content, stretch=1)

        stats_layout = QHBoxLayout()
        self.lbl_multi_stats = QLabel("Ký tự: 0 | Đoạn thoại: 0 (Spk 1: 0, Spk 2: 0)")
        self.lbl_multi_stats.setStyleSheet("font-size: 11.5px; font-weight: 600;")
        stats_layout.addWidget(self.lbl_multi_stats)
        stats_layout.addStretch()
        pod_editor_layout.addLayout(stats_layout)
        left_col.addWidget(pod_editor_card, stretch=1)

        # 4. Speaker Voice Selection Group
        spk_box = QGroupBox("🎙️ Chọn Profile Giọng Cho Từng Người Nói")
        apply_elevated_shadow(spk_box, blur_radius=30, offset_y=6, alpha=165)
        spk_layout = QHBoxLayout(spk_box)
        spk_layout.setContentsMargins(10, 8, 10, 8)
        spk_layout.setSpacing(10)

        # Speaker 1
        spk1_vbox = QVBoxLayout()
        lbl_spk1 = QLabel("Giọng Speaker 1:")
        lbl_spk1.setStyleSheet("font-weight: 700;")
        self.cb_multi_speaker_1 = QComboBox()
        self.cb_multi_speaker_1.activated.connect(self.on_multi_spk1_selected)
        spk1_vbox.addWidget(lbl_spk1)
        spk1_vbox.addWidget(self.cb_multi_speaker_1)
        spk_layout.addLayout(spk1_vbox, stretch=1)

        # Speaker 2
        spk2_vbox = QVBoxLayout()
        lbl_spk2 = QLabel("Giọng Speaker 2:")
        lbl_spk2.setStyleSheet("font-weight: 700;")
        self.cb_multi_speaker_2 = QComboBox()
        self.cb_multi_speaker_2.activated.connect(self.on_multi_spk2_selected)
        spk2_vbox.addWidget(lbl_spk2)
        spk2_vbox.addWidget(self.cb_multi_speaker_2)
        spk_layout.addLayout(spk2_vbox, stretch=1)

        # Refresh button
        ref_vbox = QVBoxLayout()
        lbl_ref_spacer = QLabel(" ")
        lbl_ref_spacer.setStyleSheet("font-size: 11px;")
        self.btn_multi_refresh_voice = QPushButton("🔄 Refresh")
        self.btn_multi_refresh_voice.setToolTip("Làm mới danh sách voice từ thư mục user_data/omnivoice/voices")
        self.btn_multi_refresh_voice.setProperty("class", "btnSecondary")
        self.btn_multi_refresh_voice.clicked.connect(self.refresh_created_voices)
        ref_vbox.addWidget(lbl_ref_spacer)
        ref_vbox.addWidget(self.btn_multi_refresh_voice)
        spk_layout.addLayout(ref_vbox)

        # Open Library button
        lib_vbox = QVBoxLayout()
        lbl_lib_spacer = QLabel(" ")
        lbl_lib_spacer.setStyleSheet("font-size: 11px;")
        self.btn_multi_open_lib = QPushButton("🎧 Thư Viện...")
        self.btn_multi_open_lib.setToolTip("Mở Thư Viện Giọng Nói để xem trực quan và nghe thử trước khi chọn giọng")
        self.btn_multi_open_lib.setProperty("class", "btnSecondary")
        self.btn_multi_open_lib.clicked.connect(lambda: self.open_voice_library_modal())
        lib_vbox.addWidget(lbl_lib_spacer)
        lib_vbox.addWidget(self.btn_multi_open_lib)
        spk_layout.addLayout(lib_vbox)

        left_col.addWidget(spk_box)

        # 5. Output Mode & Naming Options (1-of-2 Mutually Exclusive)
        multi_opt_box = QGroupBox("⚙️ Tùy Chọn Xuất Audio Hội Thoại (Ghép Tổng / Tách Lẻ File Voice)")
        apply_elevated_shadow(multi_opt_box, blur_radius=30, offset_y=6, alpha=165)
        self.grp_multi_export_opts = multi_opt_box
        multi_opt_layout = QVBoxLayout(multi_opt_box)
        multi_opt_layout.setContentsMargins(10, 6, 10, 8)
        multi_opt_layout.setSpacing(8)

        multi_chk_row = QHBoxLayout()
        multi_chk_row.setSpacing(18)
        self.chk_multi_merge = QCheckBox("Ghép 1 file tổng (Full Podcast Master)")
        self.chk_multi_merge.setChecked(True)
        self.chk_multi_split = QCheckBox("Tách lẻ từng lượt thoại (CapCut / Premiere)")
        self.chk_multi_split.setChecked(False)
        self.chk_multi_merge.toggled.connect(self._on_multi_merge_toggled)
        self.chk_multi_split.toggled.connect(self._on_multi_split_toggled)
        multi_chk_row.addWidget(self.chk_multi_merge)
        multi_chk_row.addWidget(self.chk_multi_split)
        multi_chk_row.addStretch()
        multi_opt_layout.addLayout(multi_chk_row)

        multi_naming_row = QHBoxLayout()
        lbl_multi_naming = QLabel("Quy tắc đặt tên file lẻ:")
        lbl_multi_naming.setStyleSheet("font-weight: bold; font-size: 12px;")
        multi_naming_row.addWidget(lbl_multi_naming)
        self.cb_multi_naming = QComboBox()
        self.cb_multi_naming.addItem("[Tên Giọng]_[Lượt].wav")
        self.cb_multi_naming.addItem("[STT]_[Tên Giọng]_[Lượt].wav")
        self.cb_multi_naming.setToolTip(
            "Quy tắc đặt tên file lẻ:\n"
            "• [Tên Giọng]_[Lượt].wav (vd: nu-1-en_1.wav, nam-1-en_1.wav)\n"
            "• [STT]_[Tên Giọng]_[Lượt].wav (vd: 001_nu-1-en_1.wav, 002_nam-1-en_1.wav)"
        )
        self.cb_multi_naming.setEnabled(False)
        self.cb_multi_naming.currentIndexChanged.connect(lambda _: self.save_parent_workflows())
        multi_naming_row.addWidget(self.cb_multi_naming, stretch=1)
        multi_opt_layout.addLayout(multi_naming_row)

        output_layout = QHBoxLayout()
        output_layout.setSpacing(6)
        out_lbl = QLabel("Thư mục xuất:")
        out_lbl.setMinimumWidth(100)
        out_lbl.setStyleSheet("font-weight: 700;")
        output_layout.addWidget(out_lbl)
        self.txt_multi_output_wav = QLineEdit()
        self.txt_multi_output_wav.setText(self.default_output_dir)
        self.txt_multi_output_wav.editingFinished.connect(self.on_multi_output_dir_edited)
        output_layout.addWidget(self.txt_multi_output_wav, stretch=1)

        btn_output_browse = QPushButton("📁 Chọn...")
        self.btn_multi_output_browse = btn_output_browse
        btn_output_browse.clicked.connect(self.browse_multi_output)
        output_layout.addWidget(btn_output_browse)
        multi_opt_layout.addLayout(output_layout)

        left_col.addWidget(multi_opt_box)

        # 6. Action Buttons
        btn_action_layout = QHBoxLayout()
        btn_action_layout.setSpacing(8)
        self.btn_multi_open_folder = QPushButton("📂 Mở Thư Mục")
        self.btn_multi_open_folder.setProperty("class", "btnSecondary")
        self.btn_multi_open_folder.clicked.connect(self.open_multi_output_folder)

        self.btn_multi_open_last = QPushButton("🔊 Nghe File Cuối")
        self.btn_multi_open_last.setProperty("class", "btnSecondary")
        self.btn_multi_open_last.clicked.connect(self.open_multi_last_output)

        self.btn_multi_generate = QPushButton("✨ Generate Multi-speaker")
        self.btn_multi_generate.setProperty("class", "btnPrimaryAction")
        self.btn_multi_generate.clicked.connect(self.generate_multi_speaker)
        apply_neon_button_glow(self.btn_multi_generate)

        self.btn_multi_stop = QPushButton("⏹️ Stop")
        self.btn_multi_stop.setProperty("class", "btnDanger")
        self.btn_multi_stop.clicked.connect(self.stop_multi_speaker_synth)
        self.btn_multi_stop.setEnabled(False)

        btn_action_layout.addWidget(self.btn_multi_open_folder)
        btn_action_layout.addWidget(self.btn_multi_open_last)
        btn_action_layout.addWidget(self.btn_multi_generate, stretch=2)
        btn_action_layout.addWidget(self.btn_multi_stop)
        left_col.addLayout(btn_action_layout)

        self.podcast_splitter.addWidget(left_widget)

        # =====================================================================
        # RIGHT PANE: Multi-speaker Generation Settings & Batch Queue
        # =====================================================================
        right_widget = QWidget()
        right_col = QVBoxLayout(right_widget)
        right_col.setContentsMargins(6, 4, 4, 4)
        right_col.setSpacing(8)

        # 1. Multi-speaker Generation Settings Card (Clean Essentials + Collapsible Advanced Sliders)
        gen_box = QFrame()
        gen_box.setObjectName("editorCard")
        apply_elevated_shadow(gen_box, blur_radius=32, offset_y=7, alpha=170)
        self.grp_multi_settings = gen_box
        gen_main_layout = QVBoxLayout(gen_box)
        gen_main_layout.setContentsMargins(12, 9, 12, 9)
        gen_main_layout.setSpacing(7)

        multi_hdr_row = QHBoxLayout()
        multi_hdr_row.setSpacing(8)
        lbl_multi_gen_hdr = QLabel("🎛️ Multi-speaker Generation Settings (Thông Số AI)")
        lbl_multi_gen_hdr.setStyleSheet("font-weight: 700; font-size: 12.5px;")
        multi_hdr_row.addWidget(lbl_multi_gen_hdr)
        multi_hdr_row.addStretch()

        self.btn_multi_adv_toggle = QPushButton("⚙️ Nâng cao ▸")
        self.btn_multi_adv_toggle.setProperty("class", "btnSecondary")
        self.btn_multi_adv_toggle.setCheckable(True)
        self.btn_multi_adv_toggle.setChecked(False)
        self.btn_multi_adv_toggle.setStyleSheet("QPushButton { padding: 3px 10px; font-size: 11.5px; }")
        self.btn_multi_adv_toggle.setToolTip("Mở / Thu gọn các thanh trượt AI chuyên sâu (Steps, Guidance, t_shift, Layer Pen, Temp)")
        self.btn_multi_adv_toggle.clicked.connect(self._toggle_multi_advanced_settings)
        multi_hdr_row.addWidget(self.btn_multi_adv_toggle)
        gen_main_layout.addLayout(multi_hdr_row)

        # Top row 1: Language + Pause Slider
        top_row1 = QHBoxLayout()
        top_row1.setSpacing(8)

        self.lbl_multi_lang_hdr = QLabel("Language:")
        self.lbl_multi_lang_hdr.setStyleSheet(f"font-weight: 700; color: {get_theme_tokens()['accent_text']}; font-size: 11.5px;")
        top_row1.addWidget(self.lbl_multi_lang_hdr)

        self.cb_multi_lang = QComboBox()
        self.cb_multi_lang.addItems(["Auto", "Vietnamese", "English"])
        self.cb_multi_lang.setCurrentText("Auto")
        self.cb_multi_lang.setMinimumWidth(88)
        self.cb_multi_lang.setToolTip(
            "• Auto (Khuyên dùng): Tự động định tuyến từng câu thoại (Thuần Việt / Thuần Anh / Song ngữ Việt-Anh mượt)."
        )
        top_row1.addWidget(self.cb_multi_lang)

        self.lbl_multi_pause_hdr = QLabel("Pause:")
        self.lbl_multi_pause_hdr.setStyleSheet(f"font-weight: 700; color: {get_theme_tokens()['accent_text']}; font-size: 11.5px;")
        top_row1.addWidget(self.lbl_multi_pause_hdr)

        self.slider_multi_pause = QSlider(Qt.Horizontal)
        self.slider_multi_pause.setRange(0, 30)  # 0.0s to 3.0s (step 0.1s)
        self.slider_multi_pause.setValue(4)      # default 0.4s
        self.lbl_multi_pause = QLabel("0.4s")
        self.lbl_multi_pause.setProperty("pill", "true")
        self.lbl_multi_pause.setAlignment(Qt.AlignCenter)
        self.lbl_multi_pause.setMinimumWidth(36)
        self.slider_multi_pause.valueChanged.connect(self.on_multi_pause_value_changed)
        self.slider_multi_pause.sliderReleased.connect(self.save_parent_workflows)
        top_row1.addWidget(self.slider_multi_pause)
        top_row1.addWidget(self.lbl_multi_pause)

        gen_main_layout.addLayout(top_row1)

        # Top row 2: 3 Checkboxes
        top_row2 = QHBoxLayout()
        top_row2.setSpacing(14)
        self.chk_multi_denoise = QCheckBox("Denoise")
        self.chk_multi_denoise.setChecked(True)
        self.chk_multi_preprocess = QCheckBox("Preprocess")
        self.chk_multi_preprocess.setChecked(True)
        self.chk_multi_postprocess = QCheckBox("Postprocess")
        self.chk_multi_postprocess.setChecked(True)

        top_row2.addWidget(self.chk_multi_denoise)
        top_row2.addWidget(self.chk_multi_preprocess)
        top_row2.addWidget(self.chk_multi_postprocess)
        top_row2.addStretch()
        gen_main_layout.addLayout(top_row2)

        # Essential Slider: Speed
        multi_speed_row = QHBoxLayout()
        multi_speed_row.setSpacing(8)
        lbl_multi_sp = QLabel("Speed:")
        lbl_multi_sp.setStyleSheet("font-weight: 600; font-size: 12px;")
        lbl_multi_sp.setMinimumWidth(52)
        self.slider_multi_speed = QSlider(Qt.Horizontal)
        self.slider_multi_speed.setRange(50, 150)
        self.slider_multi_speed.setValue(100)
        self.lbl_multi_speed = QLabel("1.00")
        self.lbl_multi_speed.setProperty("pill", "true")
        self.lbl_multi_speed.setAlignment(Qt.AlignCenter)
        self.lbl_multi_speed.setMinimumWidth(40)
        self.slider_multi_speed.valueChanged.connect(self.on_multi_speed_value_changed)
        self.slider_multi_speed.sliderReleased.connect(self.save_parent_workflows)
        multi_speed_row.addWidget(lbl_multi_sp)
        multi_speed_row.addWidget(self.slider_multi_speed, stretch=1)
        multi_speed_row.addWidget(self.lbl_multi_speed)
        gen_main_layout.addLayout(multi_speed_row)

        # Collapsible Advanced Sliders
        self.multi_adv_container = QWidget()
        sliders_layout = QHBoxLayout(self.multi_adv_container)
        sliders_layout.setContentsMargins(0, 4, 0, 0)
        sliders_layout.setSpacing(12)

        # Left Column Sliders
        col1_form = QFormLayout()
        col1_form.setVerticalSpacing(4)
        col1_form.setHorizontalSpacing(6)
        col1_form.setContentsMargins(0, 0, 0, 0)

        # Steps
        self.slider_multi_steps = QSlider(Qt.Horizontal)
        self.slider_multi_steps.setRange(4, 64)
        self.slider_multi_steps.setValue(26)
        self.lbl_multi_steps = QLabel("26")
        self.lbl_multi_steps.setProperty("pill", "true")
        self.lbl_multi_steps.setAlignment(Qt.AlignCenter)
        self.lbl_multi_steps.setMinimumWidth(36)
        self.slider_multi_steps.valueChanged.connect(self.on_multi_steps_value_changed)
        self.slider_multi_steps.sliderReleased.connect(self.save_parent_workflows)
        h_steps = QHBoxLayout()
        h_steps.addWidget(self.slider_multi_steps)
        h_steps.addWidget(self.lbl_multi_steps)
        col1_form.addRow("Steps", h_steps)

        # Guidance
        self.slider_multi_guidance = QSlider(Qt.Horizontal)
        self.slider_multi_guidance.setRange(0, 40)
        self.slider_multi_guidance.setValue(20)
        self.lbl_multi_guidance = QLabel("2.0")
        self.lbl_multi_guidance.setProperty("pill", "true")
        self.lbl_multi_guidance.setAlignment(Qt.AlignCenter)
        self.lbl_multi_guidance.setMinimumWidth(36)
        self.slider_multi_guidance.valueChanged.connect(lambda v: self.lbl_multi_guidance.setText(f"{v/10:.1f}"))
        h_guidance = QHBoxLayout()
        h_guidance.addWidget(self.slider_multi_guidance)
        h_guidance.addWidget(self.lbl_multi_guidance)
        col1_form.addRow("Guidance", h_guidance)

        # t_shift
        self.slider_multi_t_shift = QSlider(Qt.Horizontal)
        self.slider_multi_t_shift.setRange(0, 100)
        self.slider_multi_t_shift.setValue(10)
        self.lbl_multi_t_shift = QLabel("0.10")
        self.lbl_multi_t_shift.setProperty("pill", "true")
        self.lbl_multi_t_shift.setAlignment(Qt.AlignCenter)
        self.lbl_multi_t_shift.setMinimumWidth(36)
        self.slider_multi_t_shift.valueChanged.connect(lambda v: self.lbl_multi_t_shift.setText(f"{v/100:.2f}"))
        h_ts = QHBoxLayout()
        h_ts.addWidget(self.slider_multi_t_shift)
        h_ts.addWidget(self.lbl_multi_t_shift)
        col1_form.addRow("t_shift", h_ts)

        sliders_layout.addLayout(col1_form, stretch=1)

        # Right Column Sliders
        col2_form = QFormLayout()
        col2_form.setVerticalSpacing(4)
        col2_form.setHorizontalSpacing(6)
        col2_form.setContentsMargins(0, 0, 0, 0)

        # Layer Penalty
        self.slider_multi_layer_penalty = QSlider(Qt.Horizontal)
        self.slider_multi_layer_penalty.setRange(0, 100)
        self.slider_multi_layer_penalty.setValue(50)
        self.lbl_multi_layer_penalty = QLabel("5.00")
        self.lbl_multi_layer_penalty.setProperty("pill", "true")
        self.lbl_multi_layer_penalty.setAlignment(Qt.AlignCenter)
        self.lbl_multi_layer_penalty.setMinimumWidth(36)
        self.slider_multi_layer_penalty.valueChanged.connect(lambda v: self.lbl_multi_layer_penalty.setText(f"{v/10:.2f}"))
        h_lp = QHBoxLayout()
        h_lp.addWidget(self.slider_multi_layer_penalty)
        h_lp.addWidget(self.lbl_multi_layer_penalty)
        col2_form.addRow("Layer Pen", h_lp)

        # Pos Temp
        self.slider_multi_pos_temp = QSlider(Qt.Horizontal)
        self.slider_multi_pos_temp.setRange(0, 100)
        self.slider_multi_pos_temp.setValue(30)
        self.lbl_multi_pos_temp = QLabel("3.00")
        self.lbl_multi_pos_temp.setProperty("pill", "true")
        self.lbl_multi_pos_temp.setAlignment(Qt.AlignCenter)
        self.lbl_multi_pos_temp.setMinimumWidth(36)
        self.slider_multi_pos_temp.setToolTip(
            "Độ linh hoạt đường cong ngữ điệu (khuyến nghị 3.00–4.50 cho hội thoại truyền cảm, tự nhiên)."
        )
        self.slider_multi_pos_temp.valueChanged.connect(lambda v: self.lbl_multi_pos_temp.setText(f"{v/10:.2f}"))
        h_pt = QHBoxLayout()
        h_pt.addWidget(self.slider_multi_pos_temp)
        h_pt.addWidget(self.lbl_multi_pos_temp)
        col2_form.addRow("Pos Temp", h_pt)

        # Class Temp
        self.slider_multi_class_temp = QSlider(Qt.Horizontal)
        self.slider_multi_class_temp.setRange(0, 100)
        self.slider_multi_class_temp.setValue(0)
        self.lbl_multi_class_temp = QLabel("0.00")
        self.lbl_multi_class_temp.setProperty("pill", "true")
        self.lbl_multi_class_temp.setAlignment(Qt.AlignCenter)
        self.lbl_multi_class_temp.setMinimumWidth(36)
        self.slider_multi_class_temp.valueChanged.connect(lambda v: self.lbl_multi_class_temp.setText(f"{v/100:.2f}"))
        h_ct = QHBoxLayout()
        h_ct.addWidget(self.slider_multi_class_temp)
        h_ct.addWidget(self.lbl_multi_class_temp)
        col2_form.addRow("Class Temp", h_ct)

        sliders_layout.addLayout(col2_form, stretch=1)
        self.multi_adv_container.setVisible(False)
        gen_main_layout.addWidget(self.multi_adv_container)

        right_col.addWidget(gen_box)

        # 2. Batch Script Queue Box (.txt)
        multi_queue_box = QGroupBox("📋 Hàng Chờ Kịch Bản Hội Thoại (.txt)")
        apply_elevated_shadow(multi_queue_box, blur_radius=32, offset_y=7, alpha=170)
        self.grp_multi_batch_queue = multi_queue_box
        multi_queue_layout = QVBoxLayout(multi_queue_box)
        multi_queue_layout.setContentsMargins(10, 10, 10, 10)
        multi_queue_layout.setSpacing(6)

        # Action Button Toolbar
        multi_btn_bar = QHBoxLayout()
        multi_btn_bar.setSpacing(6)

        self.btn_add_multi_queue_files = QPushButton("➕ Thêm File (.txt)")
        self.btn_add_multi_queue_files.setProperty("class", "btnSecondary")
        self.btn_add_multi_queue_files.setToolTip("Chọn 1 hoặc nhiều file kịch bản hội thoại .txt")
        self.btn_add_multi_queue_files.clicked.connect(self.add_multi_queue_files)
        multi_btn_bar.addWidget(self.btn_add_multi_queue_files)

        self.btn_add_multi_queue_folder = QPushButton("📁 Thêm Thư Mục")
        self.btn_add_multi_queue_folder.setProperty("class", "btnSecondary")
        self.btn_add_multi_queue_folder.setToolTip("Quét tất cả file .txt trong một thư mục")
        self.btn_add_multi_queue_folder.clicked.connect(self.add_multi_queue_folder)
        multi_btn_bar.addWidget(self.btn_add_multi_queue_folder)

        self.btn_remove_multi_queue_selected = QPushButton("🗑️ Xóa")
        self.btn_remove_multi_queue_selected.setProperty("class", "btnSecondary")
        self.btn_remove_multi_queue_selected.setToolTip("Xóa các kịch bản đang chọn khỏi hàng chờ")
        self.btn_remove_multi_queue_selected.clicked.connect(self.remove_multi_queue_selected)
        multi_btn_bar.addWidget(self.btn_remove_multi_queue_selected)

        self.btn_clear_multi_queue = QPushButton("🧹 Xóa Hết")
        self.btn_clear_multi_queue.setProperty("class", "btnSecondary")
        self.btn_clear_multi_queue.setToolTip("Làm sạch toàn bộ hàng chờ kịch bản hội thoại")
        self.btn_clear_multi_queue.clicked.connect(self.clear_multi_queue)
        multi_btn_bar.addWidget(self.btn_clear_multi_queue)

        multi_queue_layout.addLayout(multi_btn_bar)

        # Table of Multi Queue Items
        self.tbl_multi_queue = QTableWidget(0, 4)
        self.tbl_multi_queue.setHorizontalHeaderLabels(["#", "Tên Kịch Bản Podcast", "Ký tự", "Trạng thái"])
        self.tbl_multi_queue.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_multi_queue.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tbl_multi_queue.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_multi_queue.verticalHeader().setVisible(False)
        self.tbl_multi_queue.setShowGrid(False)
        self.tbl_multi_queue.setAlternatingRowColors(True)
        self.tbl_multi_queue.horizontalHeader().setStretchLastSection(True)
        self.tbl_multi_queue.setColumnWidth(0, 36)
        self.tbl_multi_queue.setColumnWidth(1, 210)
        self.tbl_multi_queue.setColumnWidth(2, 65)
        self.tbl_multi_queue.itemDoubleClicked.connect(self.on_multi_queue_item_double_clicked)
        multi_queue_layout.addWidget(self.tbl_multi_queue, stretch=1)

        # Separate Bottom Control Frame (Prevent Overlap 100%)
        multi_opt_bar = QHBoxLayout()
        multi_opt_bar.setContentsMargins(2, 0, 2, 0)
        multi_opt_bar.setSpacing(8)
        self.chk_multi_queue_next_to_source = QCheckBox("📂 Lưu cạnh file gốc")
        self.chk_multi_queue_next_to_source.setChecked(True)
        self.chk_multi_queue_next_to_source.setToolTip(
            "Bật (Khuyên dùng): Xuất audio ngay trong thư mục chứa file kịch bản hội thoại gốc.\n"
            "Tắt: Xuất tập trung về ô 'Thư mục xuất:' bên trái."
        )
        self.chk_multi_queue_next_to_source.toggled.connect(lambda _: self.save_parent_workflows())
        multi_opt_bar.addWidget(self.chk_multi_queue_next_to_source)
        multi_opt_bar.addStretch()

        self.btn_open_multi_queue_dir = QPushButton("📂 Mở Đích")
        self.btn_open_multi_queue_dir.setProperty("class", "btnSecondary")
        self.btn_open_multi_queue_dir.setToolTip("Mở thư mục kết quả của kịch bản đang chọn (hoặc vừa hoàn tất)")
        self.btn_open_multi_queue_dir.clicked.connect(
            lambda: self._open_queue_item_folder(
                self.multi_queue,
                self.tbl_multi_queue,
                self.txt_multi_output_wav.text().strip() or self.default_output_dir,
            )
        )
        multi_opt_bar.addWidget(self.btn_open_multi_queue_dir)
        multi_queue_layout.addLayout(multi_opt_bar)

        multi_ctrl_frame = QFrame()
        multi_ctrl_bar = QHBoxLayout(multi_ctrl_frame)
        multi_ctrl_bar.setContentsMargins(4, 2, 4, 4)
        multi_ctrl_bar.setSpacing(10)

        self.lbl_multi_queue_status = QLabel("Hàng chờ: 0 kịch bản")
        self.lbl_multi_queue_status.setStyleSheet("font-size: 11.5px; font-weight: 700;")
        multi_ctrl_bar.addWidget(self.lbl_multi_queue_status, stretch=1)

        self.btn_start_multi_queue = QPushButton("▶️ Chạy Hàng Chờ")
        self.btn_start_multi_queue.setProperty("class", "btnPrimaryAction")
        self.btn_start_multi_queue.setToolTip("Xử lý lần lượt từng kịch bản podcast trong hàng chờ")
        self.btn_start_multi_queue.clicked.connect(self.start_multi_queue)
        multi_ctrl_bar.addWidget(self.btn_start_multi_queue)

        self.btn_stop_multi_queue = QPushButton("⏹️ Dừng Hàng Chờ")
        self.btn_stop_multi_queue.setProperty("class", "btnDanger")
        self.btn_stop_multi_queue.setEnabled(False)
        self.btn_stop_multi_queue.setToolTip("Dừng quá trình xử lý hàng chờ podcast")
        self.btn_stop_multi_queue.clicked.connect(self.stop_multi_queue)
        multi_ctrl_bar.addWidget(self.btn_stop_multi_queue)

        multi_queue_layout.addWidget(multi_ctrl_frame)

        right_col.addWidget(multi_queue_box, stretch=1)
        self.podcast_splitter.addWidget(right_widget)
        self.podcast_splitter.setSizes([640, 480])

        tab_layout.addWidget(self.podcast_splitter)

        self.tabs.addTab(tab, "Multi-speaker")

    def refresh_podcast_theme_styles(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_multi_lang_hdr"):
            self.lbl_multi_lang_hdr.setStyleSheet(f"font-weight: 700; color: {t['accent_text']}; font-size: 11px;")
        if hasattr(self, "lbl_multi_pause_hdr"):
            self.lbl_multi_pause_hdr.setStyleSheet(f"font-weight: 700; color: {t['accent_text']}; font-size: 11px;")

    def _toggle_multi_advanced_settings(self, checked: bool = False):
        vis = bool(checked)
        if hasattr(self, "multi_adv_container"):
            self.multi_adv_container.setVisible(vis)
        if hasattr(self, "btn_multi_adv_toggle"):
            self.btn_multi_adv_toggle.setChecked(vis)
            self.btn_multi_adv_toggle.setText("⚙️ Nâng cao ▾" if vis else "⚙️ Nâng cao ▸")

    def _on_multi_merge_toggled(self, checked: bool):
        if hasattr(self, 'chk_multi_split'):
            self.chk_multi_split.blockSignals(True)
            self.chk_multi_split.setChecked(not checked)
            self.chk_multi_split.blockSignals(False)
        if hasattr(self, 'cb_multi_naming') and hasattr(self, 'chk_multi_split'):
            self.cb_multi_naming.setEnabled(self.chk_multi_split.isChecked())
        self.save_parent_workflows(immediate=True)

    def _on_multi_split_toggled(self, checked: bool):
        if hasattr(self, 'chk_multi_merge'):
            self.chk_multi_merge.blockSignals(True)
            self.chk_multi_merge.setChecked(not checked)
            self.chk_multi_merge.blockSignals(False)
        if hasattr(self, 'cb_multi_naming'):
            self.cb_multi_naming.setEnabled(checked)
        self.save_parent_workflows(immediate=True)

    # =========================================================================
    # MULTI-SPEAKER-STUDIO TAB (Index 3)
    # =========================================================================
    def insert_speaker_tag(self, spk_num: int):
        cursor = self.txt_multi_content.textCursor()
        tag = f"\n[Speaker {spk_num}] " if cursor.position() > 0 else f"[Speaker {spk_num}] "
        cursor.insertText(tag)
        self.txt_multi_content.setTextCursor(cursor)
        self.txt_multi_content.setFocus()

    def update_multi_stats(self):
        text = self.txt_multi_content.toPlainText()
        chars = len(text)
        segments = MultiSpeakerSynthesisWorker.parse_dialogue(text)
        spk1_count = sum(1 for s in segments if s['speaker'] == 1)
        spk2_count = sum(1 for s in segments if s['speaker'] == 2)
        self.lbl_multi_stats.setText(f"Ký tự: {chars} | Đoạn thoại: {len(segments)} (Spk 1: {spk1_count}, Spk 2: {spk2_count})")

    def browse_multi_output(self):
        base_dir = self.txt_multi_output_wav.text() if hasattr(self, 'txt_multi_output_wav') else self.txt_output_wav.text()
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất âm thanh Podcast", base_dir)
        if dir_path:
            if hasattr(self, 'txt_multi_output_wav'):
                self.txt_multi_output_wav.setText(dir_path)
            if hasattr(self, 'txt_output_wav'):
                self.txt_output_wav.setText(dir_path)
            if hasattr(self, 'txt_srt_output_wav'):
                self.txt_srt_output_wav.setText(dir_path)
            self.save_parent_workflows()

    def open_multi_output_folder(self):
        folder = self.txt_multi_output_wav.text() if hasattr(self, 'txt_multi_output_wav') else self.txt_output_wav.text()
        if os.path.exists(folder):
            os.startfile(folder)
        else:
            QMessageBox.information(self, "Thông báo", f"Thư mục không tồn tại: {folder}")

    def open_multi_last_output(self):
        last_file = getattr(self, 'last_multi_output_path', None) or getattr(self, 'last_output_path', None)
        if last_file and os.path.exists(last_file):
            os.startfile(last_file)
        else:
            QMessageBox.information(self, "Thông báo", "Chưa có file âm thanh Multi-speaker nào được tạo trong phiên này.")

    def generate_multi_speaker(self):
        text = self.txt_multi_content.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Warning", "Vui lòng nhập nội dung kịch bản hội thoại.")
            return

        spk1_name = self.cb_multi_speaker_1.currentText().strip()
        spk2_name = self.cb_multi_speaker_2.currentText().strip()
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        spk1_path = os.path.join(voices_dir, f"{spk1_name}.pt")
        spk2_path = os.path.join(voices_dir, f"{spk2_name}.pt")

        if not os.path.exists(spk1_path):
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng cho Speaker 1: '{spk1_name}'.")
            return
        if not os.path.exists(spk2_path):
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng cho Speaker 2: '{spk2_name}'.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối' cho {self.workflow_name} trước khi tạo Multi-speaker audio.")
            return

        lang = self.cb_multi_lang.currentText()
        pause_sec = self.slider_multi_pause.value() / 10.0
        kwargs = {
            'language': None if lang == "Auto" else lang,
            'denoise': self.chk_multi_denoise.isChecked(),
            'preprocess_prompt': self.chk_multi_preprocess.isChecked(),
            'postprocess_output': self.chk_multi_postprocess.isChecked(),
            'generation_config': OmniVoiceGenerationConfig(
                num_step=self.slider_multi_steps.value(),
                guidance_scale=self.slider_multi_guidance.value() / 10.0,
                t_shift=self.slider_multi_t_shift.value() / 100.0,
                layer_penalty_factor=self.slider_multi_layer_penalty.value() / 10.0,
                class_temperature=self.slider_multi_class_temp.value() / 100.0,
                position_temperature=self.slider_multi_pos_temp.value() / 10.0,
                denoise=self.chk_multi_denoise.isChecked(),
            ),
            'speed': self.slider_multi_speed.value() / 100.0,
        }

        self.set_controls_enabled(False)
        self.btn_multi_stop.setEnabled(True)

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        self.lbl_overall.setText("Overall: Generating Multi-speaker Podcast (Colab GPU)...")
        self.progress_overall.setValue(0)
        self.lbl_overall_val.setText("0%")
        self.status_updated.emit(self.workflow_id, "running", "Generating Multi-speaker...")

        split_files = self.chk_multi_split.isChecked() if hasattr(self, 'chk_multi_split') else False
        merge_master = self.chk_multi_merge.isChecked() if hasattr(self, 'chk_multi_merge') else True
        naming_fmt = (
            "seq_name_turn"
            if (hasattr(self, 'cb_multi_naming') and self.cb_multi_naming.currentIndex() == 1)
            else "name_turn"
        )
        out_dir = self.txt_multi_output_wav.text().strip() or self.txt_output_wav.text().strip() or self.default_output_dir

        self.multi_worker = MultiSpeakerSynthesisWorker(
            text=text,
            spk1_path=spk1_path,
            spk2_path=spk2_path,
            pause_duration=pause_sec,
            kwargs=kwargs,
            colab_client=self.colab_client,
            split_files=split_files,
            merge_master=merge_master,
            output_dir=out_dir,
            naming_format=naming_fmt,
            spk1_name=spk1_name,
            spk2_name=spk2_name,
        )
        self.multi_worker.progress.connect(self.on_synth_progress)
        self.multi_worker.segment_done.connect(
            lambda seq, fp: self.log(f"✅ [Multi-speaker] Đoạn {seq:02d} hoàn thành -> {os.path.basename(fp)}")
        )
        self.multi_worker.finished.connect(self.on_multi_synth_finished)
        self.multi_worker.start()

    def stop_multi_speaker_synth(self):
        if getattr(self, 'is_multi_queue_running', False):
            self.stop_multi_queue()
            return
        if hasattr(self, 'multi_worker') and self.multi_worker.isRunning():
            self.multi_worker.stop()
            self.log("🛑 Đang dừng tạo Multi-speaker...")
            self.btn_multi_stop.setEnabled(False)

    def on_multi_synth_finished(self, waveform, sampling_rate, error):
        self.elapsed_timer.stop()
        self.set_controls_enabled(True)
        self.btn_multi_stop.setEnabled(False)
        self.progress_overall.setValue(100)
        self.lbl_overall_val.setText("100%")
        self.lbl_overall.setText("Overall: Idle")
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if error:
            if error != "Stopped by user":
                self.log(f"Lỗi tạo Multi-speaker: {error}")
                self.status_updated.emit(self.workflow_id, "error", str(error))
                QMessageBox.critical(self.window(), f"❌ Thất Bại · {self.workflow_name}", f"[{self.workflow_name}] Lỗi tạo audio Multi-speaker:\n{error}")
        else:
            gen_files = getattr(self.multi_worker, "generated_files", []) if hasattr(self, "multi_worker") else []
            out_folder = self.txt_multi_output_wav.text().strip() or self.txt_output_wav.text().strip() or self.default_output_dir
            try:
                os.makedirs(out_folder, exist_ok=True)
                out_file = ""
                out_filename = ""
                if len(waveform) > 0:
                    out_filename = f"podcast_dialogue_{int(time.time())}.wav"
                    out_file = os.path.join(out_folder, out_filename)
                    sf.write(out_file, waveform, sampling_rate)
                    self.last_multi_output_path = out_file
                    self.last_output_path = out_file
                elif gen_files:
                    self.last_multi_output_path = gen_files[0]
                    self.last_output_path = gen_files[0]

                if gen_files and out_file:
                    self.log(f"🎉 Tạo Multi-speaker thành công! Đã tách {len(gen_files)} file lẻ và lưu file tổng: {out_file}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files + Master")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã xuất thành công {len(gen_files)} file thoại tách lẻ và 1 file tổng Podcast Master!\n\n"
                        f"📁 File Master:\n{out_file}"
                    )
                elif gen_files:
                    self.log(f"🎉 Tách lẻ Multi-speaker thành công ({len(gen_files)} files) tại: {out_folder}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tách lẻ thành công {len(gen_files)} file thoại Speaker 1 & 2!\n\n"
                        f"📁 Thư mục lưu:\n{out_folder}"
                    )
                elif out_file:
                    self.log(f"🎉 Tạo Multi-speaker thành công! Đã lưu: {out_file}")
                    self.status_updated.emit(self.workflow_id, "done", out_filename)
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tạo âm thanh hội thoại Podcast thành công!\n\n"
                        f"📁 File đã lưu tại:\n{out_file}"
                    )
            except Exception as e:
                self.log(f"Lỗi lưu file: {e}")
                QMessageBox.critical(self.window(), f"❌ Lỗi Lưu File · {self.workflow_name}", f"[{self.workflow_name}] Lỗi lưu file:\n{e}")


    def add_multi_queue_files(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn file kịch bản hội thoại .txt vào hàng chờ",
            "",
            "Text Files (*.txt);;All Files (*)"
        )
        if not file_paths:
            return
        self._append_to_multi_queue(file_paths)

    def add_multi_queue_folder(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa file kịch bản hội thoại .txt", "")
        if not dir_path:
            return
        txt_files = []
        for root, _, files in os.walk(dir_path):
            for f in sorted(files):
                if f.lower().endswith(".txt"):
                    txt_files.append(os.path.join(root, f))
        if not txt_files:
            QMessageBox.information(self, "Thông báo", "Không tìm thấy file .txt nào trong thư mục đã chọn.")
            return
        self._append_to_multi_queue(txt_files)

    def _append_to_multi_queue(self, file_paths):
        added = 0
        existing_paths = {item["file_path"] for item in self.multi_queue}
        for path in file_paths:
            if path in existing_paths:
                continue
            char_count = self._count_file_chars(path)
            self.multi_queue.append({
                "file_path": path,
                "filename": os.path.basename(path),
                "char_count": char_count,
                "status": "pending",  # pending, running, done, error
                "error_msg": "",
                "out_file": ""
            })
            existing_paths.add(path)
            added += 1

        self.refresh_multi_queue_table()
        if added > 0:
            self.log(f"📋 [Hàng Chờ Podcast] Đã thêm {added} file kịch bản hội thoại vào hàng chờ ({len(self.multi_queue)} tổng cộng).")
            self.save_parent_workflows()

    def remove_multi_queue_selected(self):
        selected_rows = sorted(set(idx.row() for idx in self.tbl_multi_queue.selectedIndexes()), reverse=True)
        if not selected_rows:
            return
        for r in selected_rows:
            if 0 <= r < len(self.multi_queue):
                if self.is_multi_queue_running and r == self.multi_queue_current_index:
                    QMessageBox.warning(self, "Cảnh báo", "Không thể xóa kịch bản đang được xử lý!")
                    continue
                del self.multi_queue[r]
        self.refresh_multi_queue_table()
        self.save_parent_workflows()

    def clear_multi_queue(self):
        if self.is_multi_queue_running:
            reply = QMessageBox.question(
                self,
                "Xác nhận",
                "Hàng chờ kịch bản hội thoại đang chạy. Bạn có chắc muốn dừng và xóa toàn bộ hàng chờ không?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
            self.stop_multi_queue()
        self.multi_queue.clear()
        self.refresh_multi_queue_table()
        self.save_parent_workflows()

    def on_multi_queue_item_double_clicked(self, item):
        row = item.row()
        if 0 <= row < len(self.multi_queue):
            file_path = self.multi_queue[row]["file_path"]
            if os.path.exists(file_path):
                text = self._read_file_text(file_path)
                if text:
                    self.txt_multi_content.setPlainText(text)
                    self.log(f"👁️ [Hàng Chờ Podcast] Đã nạp kịch bản '{os.path.basename(file_path)}' vào ô nhập hội thoại để xem nhanh.")

    def refresh_multi_queue_table(self):
        self.tbl_multi_queue.setRowCount(len(self.multi_queue))
        done_cnt = 0
        for i, item in enumerate(self.multi_queue):
            # STT
            stt_item = QTableWidgetItem(str(i + 1))
            stt_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_multi_queue.setItem(i, 0, stt_item)

            # Filename
            disp_name = self._format_queue_display_name(self.multi_queue, item)
            fn_item = QTableWidgetItem(disp_name)
            fn_tip = f"Nguồn: {item['file_path']}"
            if item.get("out_dir"):
                fn_tip += f"\nĐích: {item['out_dir']}"
            fn_item.setToolTip(fn_tip)
            self.tbl_multi_queue.setItem(i, 1, fn_item)

            # Chars
            chars_str = f"{item['char_count']:,}" if item.get("char_count", 0) > 0 else "0"
            char_item = QTableWidgetItem(chars_str)
            char_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_multi_queue.setItem(i, 2, char_item)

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
            self.tbl_multi_queue.setItem(i, 3, status_item)

        total = len(self.multi_queue)
        if total == 0:
            self.lbl_multi_queue_status.setText("Hàng chờ: 0 kịch bản")
        else:
            self.lbl_multi_queue_status.setText(f"Tiến độ: {done_cnt}/{total} ({int(done_cnt/total*100) if total else 0}%)")

    def start_multi_queue(self):
        if not self.multi_queue:
            QMessageBox.information(self, "Thông báo", "Hàng chờ kịch bản hội thoại đang rỗng! Vui lòng bấm '➕ Thêm File (.txt)' hoặc '📁 Thêm Thư Mục' để thêm file.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối' cho {self.workflow_name} trước khi chạy hàng chờ Podcast.")
            return

        spk1_name = self.cb_multi_speaker_1.currentText().strip()
        spk2_name = self.cb_multi_speaker_2.currentText().strip()
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        spk1_path = os.path.join(voices_dir, f"{spk1_name}.pt")
        spk2_path = os.path.join(voices_dir, f"{spk2_name}.pt")

        if not os.path.exists(spk1_path):
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng cho Speaker 1: '{spk1_name}'.")
            return
        if not os.path.exists(spk2_path):
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng cho Speaker 2: '{spk2_name}'.")
            return

        pending_items = [it for it in self.multi_queue if it["status"] != "done"]
        if not pending_items:
            reply = QMessageBox.question(
                self,
                "Khởi động lại",
                "Tất cả kịch bản hội thoại trong hàng chờ đã hoàn thành. Bạn có muốn đặt lại trạng thái và chạy lại từ đầu không?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                for it in self.multi_queue:
                    it["status"] = "pending"
                    it["error_msg"] = ""
                self.refresh_multi_queue_table()
            else:
                return

        self.is_multi_queue_running = True
        self.set_controls_enabled(False)
        self.btn_stop_multi_queue.setEnabled(True)
        self.log(f"🚀 [Hàng Chờ Podcast] Bắt đầu xử lý hàng chờ kịch bản ({len(self.multi_queue)} file)...")
        self.process_next_multi_queue_item()

    def process_next_multi_queue_item(self):
        if not self.is_multi_queue_running:
            self._on_multi_queue_finished_all(stopped=True)
            return

        next_idx = -1
        for idx, item in enumerate(self.multi_queue):
            if item["status"] == "pending":
                next_idx = idx
                break

        if next_idx == -1:
            self._on_multi_queue_finished_all(stopped=False)
            return

        self.multi_queue_current_index = next_idx
        item = self.multi_queue[next_idx]
        item["status"] = "running"
        self.refresh_multi_queue_table()

        text = self._read_file_text(item["file_path"])
        if not text:
            item["status"] = "error"
            item["error_msg"] = "File rỗng hoặc không đọc được nội dung."
            self.log(f"⚠️ [Hàng Chờ Podcast] File '{item['filename']}' rỗng, tự động bỏ qua sang file kế tiếp.")
            self.refresh_multi_queue_table()
            QTimer.singleShot(200, self.process_next_multi_queue_item)
            return

        spk1_name = self.cb_multi_speaker_1.currentText().strip()
        spk2_name = self.cb_multi_speaker_2.currentText().strip()
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        spk1_path = os.path.join(voices_dir, f"{spk1_name}.pt")
        spk2_path = os.path.join(voices_dir, f"{spk2_name}.pt")

        lang = self.cb_multi_lang.currentText()
        pause_sec = self.slider_multi_pause.value() / 10.0
        kwargs = {
            'language': None if lang == "Auto" else lang,
            'denoise': self.chk_multi_denoise.isChecked(),
            'preprocess_prompt': self.chk_multi_preprocess.isChecked(),
            'postprocess_output': self.chk_multi_postprocess.isChecked(),
            'generation_config': OmniVoiceGenerationConfig(
                num_step=self.slider_multi_steps.value(),
                guidance_scale=self.slider_multi_guidance.value() / 10.0,
                t_shift=self.slider_multi_t_shift.value() / 100.0,
                layer_penalty_factor=self.slider_multi_layer_penalty.value() / 10.0,
                class_temperature=self.slider_multi_class_temp.value() / 100.0,
                position_temperature=self.slider_multi_pos_temp.value() / 10.0,
                denoise=self.chk_multi_denoise.isChecked(),
            ),
            'speed': self.slider_multi_speed.value() / 100.0,
        }

        self.lbl_overall.setText(f"Podcast Queue [{next_idx + 1}/{len(self.multi_queue)}]: {item['filename']}...")
        self.progress_overall.setValue(5)
        self.status_updated.emit(self.workflow_id, "running", f"Podcast Queue {next_idx + 1}/{len(self.multi_queue)}")

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        split_files = self.chk_multi_split.isChecked() if hasattr(self, 'chk_multi_split') else False
        merge_master = self.chk_multi_merge.isChecked() if hasattr(self, 'chk_multi_merge') else True
        naming_fmt = (
            "seq_name_turn"
            if (hasattr(self, 'cb_multi_naming') and self.cb_multi_naming.currentIndex() == 1)
            else "name_turn"
        )
        out_folder = self.txt_multi_output_wav.text().strip() or self.default_output_dir
        next_to_source = (
            self.chk_multi_queue_next_to_source.isChecked()
            if hasattr(self, "chk_multi_queue_next_to_source")
            else True
        )
        base_root, split_out_dir, _ = self._resolve_queue_output_paths(
            item, out_folder, next_to_source, split_files
        )
        item["out_dir"] = split_out_dir

        self.multi_queue_worker = MultiSpeakerSynthesisWorker(
            text=text,
            spk1_path=spk1_path,
            spk2_path=spk2_path,
            pause_duration=pause_sec,
            kwargs=kwargs,
            colab_client=self.colab_client,
            split_files=split_files,
            merge_master=merge_master,
            output_dir=split_out_dir,
            naming_format=naming_fmt,
            spk1_name=spk1_name,
            spk2_name=spk2_name,
        )
        self.multi_queue_worker.progress.connect(self.on_synth_progress)
        self.multi_queue_worker.segment_done.connect(
            lambda seq, fp: self.log(f"✅ [Hàng Chờ Podcast] Đoạn {seq:02d} -> {os.path.basename(fp)}")
        )
        self.multi_queue_worker.finished.connect(self.on_multi_queue_item_finished)
        self.multi_queue_worker.start()

    def on_multi_queue_item_finished(self, waveform, sr, error):
        self.elapsed_timer.stop()
        if self.multi_queue_current_index < 0 or self.multi_queue_current_index >= len(self.multi_queue):
            return

        item = self.multi_queue[self.multi_queue_current_index]
        if error:
            item["status"] = "error"
            item["error_msg"] = str(error)
            self.log(f"❌ [Hàng Chờ Podcast] Lỗi kịch bản '{item['filename']}': {error}")
        else:
            out_folder = self.txt_multi_output_wav.text().strip() or self.default_output_dir
            next_to_source = (
                self.chk_multi_queue_next_to_source.isChecked()
                if hasattr(self, "chk_multi_queue_next_to_source")
                else True
            )
            split_files = self.chk_multi_split.isChecked() if hasattr(self, 'chk_multi_split') else False
            base_root, worker_dir, out_file = self._resolve_queue_output_paths(
                item, out_folder, next_to_source, split_files
            )
            gen_files = getattr(self.multi_queue_worker, "generated_files", []) if hasattr(self, "multi_queue_worker") else []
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
                    self.log(f"✅ [Hàng Chờ Podcast] Hoàn tất ({self.multi_queue_current_index + 1}/{len(self.multi_queue)}): '{item['filename']}' -> {len(gen_files)} file lẻ tại '{item['out_dir']}' + '{os.path.basename(out_file)}'")
                elif gen_files:
                    self.log(f"✅ [Hàng Chờ Podcast] Hoàn tất ({self.multi_queue_current_index + 1}/{len(self.multi_queue)}): '{item['filename']}' -> {len(gen_files)} file lẻ tại: {item['out_dir']}")
                else:
                    self.log(f"✅ [Hàng Chờ Podcast] Hoàn tất ({self.multi_queue_current_index + 1}/{len(self.multi_queue)}): '{item['filename']}' -> '{out_file}'")
            except Exception as e:
                item["status"] = "error"
                item["error_msg"] = f"Lỗi lưu file: {e}"
                self.log(f"❌ [Hàng Chờ Podcast] Lỗi ghi file '{out_file}': {e}")

        # Kích hoạt dọn sạch VRAM GPU trên Google Colab ngay sau mỗi kịch bản hội thoại
        try:
            if hasattr(self, 'colab_client') and self.colab_client.is_configured():
                self.colab_client.purge_cache()
        except Exception:
            pass

        self.refresh_multi_queue_table()

        if self.is_multi_queue_running:
            # Nghỉ đệm 800ms (Breathing Interval) để VRAM xả hoàn toàn trước khi nạp kịch bản tiếp theo
            QTimer.singleShot(800, self.process_next_multi_queue_item)

    def stop_multi_queue(self):
        self.is_multi_queue_running = False
        if hasattr(self, 'multi_queue_worker') and self.multi_queue_worker.isRunning():
            self.multi_queue_worker.stop()
            self.multi_queue_worker.wait()

        if 0 <= self.multi_queue_current_index < len(self.multi_queue):
            curr_item = self.multi_queue[self.multi_queue_current_index]
            if curr_item["status"] == "running":
                curr_item["status"] = "pending"
                curr_item["error_msg"] = "Đã dừng bởi người dùng"
            self.refresh_multi_queue_table()

        self._on_multi_queue_finished_all(stopped=True)
        self.log("⏹️ [Hàng Chờ Podcast] Đã dừng xử lý hàng chờ kịch bản hội thoại.")

    def _on_multi_queue_finished_all(self, stopped=False):
        self.is_multi_queue_running = False
        self.multi_queue_current_index = -1
        self.elapsed_timer.stop()

        self.set_controls_enabled(True)

        self.lbl_overall.setText("Overall: Idle")
        self.lbl_overall_val.setText("0%")
        self.progress_overall.setValue(0)
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if not stopped and self.multi_queue:
            done_cnt = sum(1 for it in self.multi_queue if it["status"] == "done")
            total = len(self.multi_queue)
            QMessageBox.information(
                self.window(),
                f"🎉 Hoàn Thành Hàng Chờ Podcast · {self.workflow_name}",
                f"[{self.workflow_name}] Đã xử lý xong hàng chờ kịch bản hội thoại!\n\n"
                f"📊 Kết quả: {done_cnt}/{total} kịch bản hoàn tất thành công.\n"
                f"📁 File audio đã được lưu tại thư mục:\n{self.txt_multi_output_wav.text()}"
            )

