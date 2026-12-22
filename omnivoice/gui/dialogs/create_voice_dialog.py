"""
Create Voice Dialog & Sub-studios (Vocal Mastering, Cross-lingual, Mix Voice)
"""
import os
import io
import re
import sys
import json
import time
import requests
import numpy as np
import soundfile as sf

try:
    import winsound
except ImportError:
    winsound = None

from PySide6.QtCore import Qt, Signal, QTimer, QUrl, QObject, QEvent
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QGuiApplication
from PySide6.QtWidgets import (
    QApplication, QWidget, QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit, QComboBox, QSlider, QCheckBox,
    QProgressBar, QTabWidget, QScrollArea, QFileDialog, QMessageBox, QFrame,
    QGroupBox, QButtonGroup, QAbstractItemView, QSizePolicy, QStackedWidget
)

from omnivoice.gui.styles import (
    paint_aurora_backdrop, apply_elevated_shadow, apply_neon_button_glow,
    get_theme_tokens, get_status_badge_stylesheet
)

from omnivoice.utils.colab_client import (
    ColabClient, load_colab_run_script, COLAB_RUN_SCRIPT,
    load_kaggle_run_script, KAGGLE_RUN_SCRIPT, get_colab_batch_size,
    get_saved_hf_token, get_auto_inject_hf_token, mask_hf_token
)
from omnivoice.workers import (
    VoiceCreateWorker, VoicePrepareWorker, CrossLingualVoiceWorker,
    MixVoiceWorker, VoiceDesignWorker, ColabPingWorker
)
from omnivoice.utils.voice_utils import (
    morph_audio, blend_prompts, detect_text_language, detect_voice_language,
    MIX_LANGUAGE_PRESETS, EMOTION_INSTRUCT_MAP, load_voice_prompt_cached,
    VOICE_DESIGN_PRESETS, MIX_VOICE_PRESETS, sanitize_instruct_input
)


class _DialogWheelGuard(QObject):
    """Khóa lăn chuột làm đổi nhầm giá trị QComboBox / QSlider trong hộp thoại Tạo Giọng."""
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel:
            event.ignore()
            return True
        return super().eventFilter(obj, event)


def _single_line_status(msg: str, max_chars: int = 118) -> str:
    """Rút gọn thông báo lỗi/trạng thái về đúng 1 dòng sạch để không bao giờ đẩy vỡ khung UI."""
    first = next((ln.strip() for ln in (msg or "").splitlines() if ln.strip()), "")
    if len(first) > max_chars:
        return first[: max_chars - 1].rstrip() + "…"
    return first

TARGET_LANGUAGES = [
    ("Vietnamese (Tiếng Việt - Core)", "vi"),
    ("English (Tiếng Anh)", "en"),
]

LANGUAGE_ACCENTS = {
    "vi": [
        ("Mặc định / Giữ nguyên giọng mẫu (Khuyên dùng)", ""),
        ("Northern Vietnamese Accent (Giọng Bắc)", "northern vietnamese accent"),
        ("Central Vietnamese Accent (Giọng Trung)", "central vietnamese accent"),
        ("Southern Vietnamese Accent (Giọng Nam)", "southern vietnamese accent"),
    ],
    "en": [
        ("American Accent (Mỹ - Khuyên dùng)", "american accent"),
        ("British Accent (Anh)", "british accent"),
        ("Australian Accent (Úc)", "australian accent"),
        ("Canadian Accent (Canada)", "canadian accent"),
        ("Neutral / Standard (Không ép accent)", ""),
    ],
}

GOLDEN_PHONETIC_SENTENCES = {
    "vi": "Trí tuệ nhân tạo G-OmniVoice tái tạo giọng nói tiếng Việt tự nhiên, sắc nét và giữ trọn vẹn cảm xúc của người nói gốc.",
    "en": "The quick brown fox jumps over the lazy dog. Pristine sound quality, vocal timbre, and natural emotion are seamlessly preserved across languages.",
}


class CompactComboBox(QComboBox):
    """QComboBox with constrained minimumSizeHint to prevent wide content from inflating layout width."""
    def minimumSizeHint(self):
        sz = super().minimumSizeHint()
        sz.setWidth(100)
        return sz

    def sizeHint(self):
        sz = super().sizeHint()
        sz.setWidth(min(sz.width(), 260))
        return sz


class CrossLingualVoiceWidget(QWidget):
    voice_profile_saved = Signal(str)

    def __init__(self, colab_client_getter, log_func=None, progress_func=None, parent=None):
        super().__init__(parent)
        self.colab_client_getter = colab_client_getter
        self.log_func = log_func or (lambda msg: None)
        self.progress_func = progress_func or (lambda pct, msg="": None)
        self.worker = None
        self.cached_waveform = None
        self.cached_sr = 24000
        self.preview_wav_path = None
        self.is_playing = False
        self.is_playing_source = False
        self.init_ui()

    def get_client(self):
        if callable(self.colab_client_getter):
            return self.colab_client_getter()
        return self.colab_client_getter

    def get_cross_lingual_steps(self) -> int:
        p = self.parent()
        while p:
            if hasattr(p, "app_config") and isinstance(p.app_config, dict):
                return int(p.app_config.get("cross_lingual_steps", 60))
            p = p.parent()
        cfg_path = os.path.join("user_data", "omnivoice", "config.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict) and "cross_lingual_steps" in data:
                        return int(data["cross_lingual_steps"])
            except Exception:
                pass
        return 60

    def log(self, msg):
        self.log_func(msg)

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(6, 6, 6, 6)

        # 2-Column Responsive Dashboard Layout
        cols_layout = QHBoxLayout()
        cols_layout.setSpacing(14)

        # =========================================================================
        # LEFT COLUMN: Source Voice Selection & Phonetic Calibration Text
        # =========================================================================
        left_col = QVBoxLayout()
        left_col.setSpacing(8)

        # 1. Source Voice Group Box
        src_box = QGroupBox("1. Giọng Gốc Cần Chuyển Ngữ (Source Voice)")
        src_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        src_layout = QVBoxLayout(src_box)
        src_layout.setContentsMargins(10, 4, 10, 6)
        src_layout.setSpacing(6)

        # Segmented mode toggle buttons (fixes unstyled black box artifacts)
        mode_layout = QHBoxLayout()
        mode_layout.setSpacing(8)

        self.btn_group_source = QButtonGroup(self)
        self.btn_group_source.setExclusive(True)

        self.btn_src_system = QPushButton("📁 Voice Trong Hệ Thống")
        self.btn_src_system.setProperty("segmented", "true")
        self.btn_src_system.setCheckable(True)
        self.btn_src_system.setChecked(True)
        self.btn_src_system.setMinimumWidth(50)
        self.btn_src_system.setCursor(Qt.PointingHandCursor)

        self.btn_src_file = QPushButton("🎙️ Tải File Âm Thanh Ngoài")
        self.btn_src_file.setProperty("segmented", "true")
        self.btn_src_file.setCheckable(True)
        self.btn_src_file.setMinimumWidth(50)
        self.btn_src_file.setCursor(Qt.PointingHandCursor)

        self.btn_group_source.addButton(self.btn_src_system, 0)
        self.btn_group_source.addButton(self.btn_src_file, 1)

        self.btn_src_system.toggled.connect(self.on_source_mode_changed)

        mode_layout.addWidget(self.btn_src_system)
        mode_layout.addWidget(self.btn_src_file)
        mode_layout.addStretch()
        src_layout.addLayout(mode_layout)

        # Aliases for backward compatibility
        self.rad_system = self.btn_src_system
        self.rad_file = self.btn_src_file

        # System voice row
        self.sys_row = QHBoxLayout()
        lbl_sys = QLabel("Voice nguồn:")
        lbl_sys.setMinimumWidth(85)
        lbl_sys.setStyleSheet("font-weight: 600; color: #94a3b8;")
        self.sys_row.addWidget(lbl_sys)
        self.cb_source_voice = CompactComboBox()
        self.cb_source_voice.currentIndexChanged.connect(self.on_source_voice_changed)
        self.sys_row.addWidget(self.cb_source_voice, stretch=1)
        btn_refresh_src = QPushButton("🔄")
        btn_refresh_src.setToolTip("Làm mới danh sách voice trong hệ thống")
        btn_refresh_src.clicked.connect(self.refresh_source_voices)
        self.sys_row.addWidget(btn_refresh_src)
        src_layout.addLayout(self.sys_row)

        # File upload row
        self.file_row_widget = QWidget()
        file_layout = QHBoxLayout(self.file_row_widget)
        file_layout.setContentsMargins(0, 0, 0, 0)
        lbl_file = QLabel("File audio:")
        lbl_file.setMinimumWidth(85)
        lbl_file.setStyleSheet("font-weight: 600; color: #94a3b8;")
        file_layout.addWidget(lbl_file)
        self.txt_ref_audio = QLineEdit()
        self.txt_ref_audio.setPlaceholderText("Chọn file audio mẫu (.wav, .mp3, .m4a)...")
        file_layout.addWidget(self.txt_ref_audio, stretch=1)
        btn_browse = QPushButton("📁 Browse...")
        btn_browse.clicked.connect(self.browse_audio)
        file_layout.addWidget(btn_browse)
        self.file_row_widget.hide()
        src_layout.addWidget(self.file_row_widget)

        # Source preview & timbre info row in src_box
        src_info_row = QHBoxLayout()
        self.btn_play_source = QPushButton("▶ Nghe Voice Gốc")
        self.btn_play_source.setProperty("class", "btnSecondary")
        self.btn_play_source.setToolTip("Nghe lại âm thanh mẫu của Voice nguồn đã chọn")
        self.btn_play_source.clicked.connect(self.toggle_play_source)
        src_info_row.addWidget(self.btn_play_source)

        self.lbl_src_info = QLabel("📊 Vector âm học: Đã sẵn sàng (.pt) · Tần số 24kHz")
        self.lbl_src_info.setStyleSheet("color: #64748b; font-size: 11px;")
        src_info_row.addWidget(self.lbl_src_info, stretch=1)
        src_layout.addLayout(src_info_row)

        left_col.addWidget(src_box, 0)

        # 3. Phonetic Calibration Text Box
        calib_box = QGroupBox("3. Câu Mẫu Chuẩn Ngữ Âm (Phonetic Calibration Text)")
        calib_layout = QVBoxLayout(calib_box)
        calib_layout.setSpacing(8)
        lbl_calib_hint = QLabel("Hệ thống tự động điền câu chuẩn âm theo từng ngôn ngữ để trích xuất khẩu hình tự nhiên nhất:")
        lbl_calib_hint.setStyleSheet("font-size: 11px; color: #64748b;")
        lbl_calib_hint.setWordWrap(True)
        lbl_calib_hint.setMinimumWidth(50)
        calib_layout.addWidget(lbl_calib_hint)

        self.txt_calib_text = QTextEdit()
        self.txt_calib_text.setMinimumHeight(85)
        self.txt_calib_text.setMaximumHeight(105)
        calib_layout.addWidget(self.txt_calib_text, stretch=1)

        # Phonetic Guide Badge (fills space and provides high-value user context)
        t = get_theme_tokens()
        guide_box = QFrame()
        guide_box.setStyleSheet(f"""
            QFrame {{
                background-color: {t['accent_bg']};
                border: 1px solid {t['accent_border']};
                border-radius: 6px;
                padding: 4px 8px;
            }}
        """)
        guide_lay = QVBoxLayout(guide_box)
        guide_lay.setContentsMargins(6, 6, 6, 6)
        guide_lay.setSpacing(3)
        lbl_guide_title = QLabel("💡 Tiêu chuẩn ngữ âm bản xứ:")
        lbl_guide_title.setStyleSheet(f"font-weight: bold; color: {t['accent_text']}; font-size: 11px;")
        guide_lay.addWidget(lbl_guide_title)

        lbl_guide_desc = QLabel("Câu mẫu tự động điền đã bao quát đầy đủ 44 âm vị (Phonemes) của ngôn ngữ đích, giúp Colab GPU trích xuất ngữ điệu mượt mà, loại bỏ triệt để phát âm lơ lớ.")
        lbl_guide_desc.setWordWrap(True)
        lbl_guide_desc.setStyleSheet(f"color: {t['text_muted']}; font-size: 11px;")
        guide_lay.addWidget(lbl_guide_desc)
        calib_layout.addWidget(guide_box)

        left_col.addWidget(calib_box, 1)

        # =========================================================================
        # RIGHT COLUMN: Target Language, AI Enhancers & Audition/Save Profile
        # =========================================================================
        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        # 2. Target Language & Native Accent Group Box
        lang_box = QGroupBox("2. Ngôn Ngữ Đích && Ngữ Điệu Bản Xứ (Target Language && Accent)")
        lang_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        lang_layout = QVBoxLayout(lang_box)
        lang_layout.setContentsMargins(10, 4, 10, 6)
        lang_layout.setSpacing(6)

        grid = QGridLayout()
        grid.setSpacing(6)

        # Target language combo
        lbl_target_lang = QLabel("Ngôn ngữ đích:")
        lbl_target_lang.setMinimumWidth(110)
        lbl_target_lang.setStyleSheet("font-weight: 600; color: #94a3b8;")
        grid.addWidget(lbl_target_lang, 0, 0)
        self.cb_target_lang = CompactComboBox()
        for label, code in TARGET_LANGUAGES:
            self.cb_target_lang.addItem(label, code)
        self.cb_target_lang.currentIndexChanged.connect(self.on_target_lang_changed)
        grid.addWidget(self.cb_target_lang, 0, 1)

        # Accent combo
        lbl_accent = QLabel("Ngữ điệu bản xứ:")
        lbl_accent.setStyleSheet("font-weight: 600; color: #94a3b8;")
        grid.addWidget(lbl_accent, 1, 0)
        self.cb_accent = CompactComboBox()
        grid.addWidget(self.cb_accent, 1, 1)

        # Enhancer Checkboxes
        enhancers_layout = QHBoxLayout()
        enhancers_layout.setSpacing(12)
        self.chk_denoise = QCheckBox("AI Denoise && Clean Reverb")
        self.chk_denoise.setToolTip("Lọc tạp âm phòng và tiếng vang")
        self.chk_denoise.setChecked(True)
        enhancers_layout.addWidget(self.chk_denoise)

        self.chk_preprocess = QCheckBox("Loudness Leveling (RMS)")
        self.chk_preprocess.setToolTip("Chuẩn hóa độ lớn âm lượng RMS tương đồng")
        self.chk_preprocess.setChecked(True)
        enhancers_layout.addWidget(self.chk_preprocess)
        grid.addLayout(enhancers_layout, 2, 0, 1, 2)

        # Speed slider (0.8x to 1.5x)
        lbl_speed = QLabel("Tốc độ đọc (Speed):")
        lbl_speed.setStyleSheet("font-weight: 600; color: #94a3b8;")
        grid.addWidget(lbl_speed, 3, 0)
        speed_row = QHBoxLayout()
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(8, 15)
        self.slider_speed.setValue(10)
        self.lbl_speed_val = QLabel("1.0x")
        self.lbl_speed_val.setStyleSheet(f"font-weight: bold; color: {get_theme_tokens()['accent_text']}; min-width: 35px;")
        self.slider_speed.valueChanged.connect(lambda v: self.lbl_speed_val.setText(f"{v/10.0:.1f}x"))
        speed_row.addWidget(self.slider_speed, stretch=1)
        speed_row.addWidget(self.lbl_speed_val)
        grid.addLayout(speed_row, 3, 1)

        # Guidance slider
        lbl_guidance = QLabel("Độ bám Guidance:")
        lbl_guidance.setStyleSheet("font-weight: 600; color: #94a3b8;")
        grid.addWidget(lbl_guidance, 4, 0)
        guidance_row = QHBoxLayout()
        self.slider_guidance = QSlider(Qt.Horizontal)
        self.slider_guidance.setRange(10, 35)
        self.slider_guidance.setValue(20)
        self.lbl_guidance_val = QLabel("2.0")
        self.lbl_guidance_val.setStyleSheet(f"font-weight: bold; color: {get_theme_tokens()['accent_text']}; min-width: 35px;")
        self.slider_guidance.valueChanged.connect(lambda v: self.lbl_guidance_val.setText(f"{v/10.0:.1f}"))
        guidance_row.addWidget(self.slider_guidance, stretch=1)
        guidance_row.addWidget(self.lbl_guidance_val)
        grid.addLayout(guidance_row, 4, 1)

        lang_layout.addLayout(grid)
        right_col.addWidget(lang_box, 0)

        # 4. Audition & Save Profile Box (Console layout filling height)
        out_box = QGroupBox("4. Kiểm Thử Mẫu && Lưu Voice Profile Đa Ngữ")
        out_box.setMinimumHeight(215)
        out_layout = QVBoxLayout(out_box)
        out_layout.setContentsMargins(10, 6, 10, 10)
        out_layout.setSpacing(8)

        # Preview action row
        prev_row = QHBoxLayout()
        self.btn_preview = QPushButton("🎧 Tạo Mẫu && Nghe Thử")
        self.btn_preview.setProperty("class", "btnSecondary")
        self.btn_preview.setMinimumHeight(32)
        self.btn_preview.setMinimumWidth(165)
        self.btn_preview.clicked.connect(self.start_preview)
        prev_row.addWidget(self.btn_preview)

        self.btn_play = QPushButton("▶ Nghe Thử")
        self.btn_play.setProperty("class", "btnSecondary")
        self.btn_play.setMinimumHeight(32)
        self.btn_play.setMinimumWidth(98)
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.toggle_play_preview)
        prev_row.addWidget(self.btn_play)

        self.lbl_preview_status = QLabel("Chưa tạo mẫu")
        self.lbl_preview_status.setStyleSheet("color: #64748b; font-size: 11px;")
        prev_row.addWidget(self.lbl_preview_status, stretch=1)
        out_layout.addLayout(prev_row)

        # Audition info badge
        self.lbl_audition_info = QLabel("⏱️ Trạng thái: Sẵn sàng thử giọng đa ngữ · 24000Hz PCM")
        self.lbl_audition_info.setStyleSheet(f"color: {get_theme_tokens()['accent_text']}; font-size: 11px; margin-top: 2px;")
        out_layout.addWidget(self.lbl_audition_info)

        # Save profile name row
        save_name_row = QHBoxLayout()
        lbl_new_name = QLabel("Tên Profile Mới:")
        lbl_new_name.setMinimumWidth(100)
        lbl_new_name.setStyleSheet("font-weight: 600; color: #94a3b8;")
        save_name_row.addWidget(lbl_new_name)

        self.txt_new_name = QLineEdit()
        self.txt_new_name.setPlaceholderText("Ví dụ: Korean_Voice_EN, MC_Hoang_English...")
        self.txt_new_name.setMinimumHeight(30)
        save_name_row.addWidget(self.txt_new_name, stretch=1)
        out_layout.addLayout(save_name_row)

        # Save & Stop button row
        save_btn_row = QHBoxLayout()
        self.btn_save = QPushButton("💾 TẠO && LƯU VOICE PROFILE MỚI")
        self.btn_save.setProperty("class", "btnPrimaryAction")
        self.btn_save.setMinimumHeight(38)
        self.btn_save.setStyleSheet("font-size: 13px; font-weight: bold;")
        self.btn_save.clicked.connect(self.start_save)
        save_btn_row.addWidget(self.btn_save, stretch=1)

        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_stop.setProperty("class", "btnDanger")
        self.btn_stop.setMinimumHeight(38)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_worker)
        save_btn_row.addWidget(self.btn_stop)
        out_layout.addLayout(save_btn_row)

        # Feedback (fixed 1-line height -> 0 layout jump; progress routed to unified dialog bar)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.hide()

        self.lbl_feedback = QLabel("Sẵn sàng chuyển ngữ giọng mẫu.")
        self.lbl_feedback.setFixedHeight(28)
        self.lbl_feedback.setStyleSheet("color: #64748b; font-weight: 600; font-size: 11px;")
        out_layout.addWidget(self.lbl_feedback)
        out_layout.addStretch()

        right_col.addWidget(out_box, 1)

        # Add both columns to main horizontal layout
        cols_layout.addLayout(left_col, stretch=1)
        cols_layout.addLayout(right_col, stretch=1)
        main_layout.addLayout(cols_layout)

        # Initialize defaults
        self.refresh_source_voices()
        self.on_target_lang_changed()

    def on_source_mode_changed(self):
        is_sys = self.btn_src_system.isChecked()
        self.cb_source_voice.setEnabled(is_sys)
        self.file_row_widget.setVisible(not is_sys)
        self.cached_waveform = None
        self.lbl_preview_status.setText("Chưa tạo mẫu")
        self.btn_play.setEnabled(False)
        self.auto_suggest_name()

    def refresh_source_voices(self, newly_created_voice=""):
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        os.makedirs(voices_dir, exist_ok=True)
        pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
        try:
            pt_files.sort(key=lambda f: os.path.getmtime(os.path.join(voices_dir, f)), reverse=True)
        except Exception:
            pass
        voices = [os.path.splitext(f)[0] for f in pt_files]
        if newly_created_voice and newly_created_voice in voices:
            voices.remove(newly_created_voice)
            voices.insert(0, newly_created_voice)
        cur = self.cb_source_voice.currentText()
        self.cb_source_voice.blockSignals(True)
        self.cb_source_voice.clear()
        self.cb_source_voice.addItems(voices)
        if cur in voices:
            self.cb_source_voice.setCurrentText(cur)
        elif voices:
            self.cb_source_voice.setCurrentIndex(0)
        self.cb_source_voice.blockSignals(False)
        self.auto_suggest_name()

    def on_target_lang_changed(self):
        code = self.cb_target_lang.currentData() or "en"
        self.cached_waveform = None
        self.lbl_preview_status.setText("Chưa tạo mẫu")
        self.btn_play.setEnabled(False)

        self.cb_accent.clear()
        if code in LANGUAGE_ACCENTS:
            for lbl, val in LANGUAGE_ACCENTS[code]:
                self.cb_accent.addItem(lbl, val)
        else:
            self.cb_accent.addItem("Chuẩn bản xứ (Native Standard)", "")

        calib = GOLDEN_PHONETIC_SENTENCES.get(code, GOLDEN_PHONETIC_SENTENCES["en"])
        self.txt_calib_text.setText(calib)
        self.auto_suggest_name()

    def on_source_voice_changed(self):
        self.cached_waveform = None
        self.lbl_preview_status.setText("Chưa tạo mẫu")
        self.btn_play.setEnabled(False)
        self.auto_suggest_name()

    def auto_suggest_name(self):
        lang_code = self.cb_target_lang.currentData() or "en"
        if self.btn_src_system.isChecked():
            src_name = self.cb_source_voice.currentText().strip()
            if src_name:
                self.txt_new_name.setText(f"{src_name}_{lang_code.upper()}")

    def browse_audio(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file âm thanh mẫu", "", "Audio Files (*.wav *.mp3 *.m4a *.flac *.ogg)"
        )
        if file_path:
            self.txt_ref_audio.setText(file_path)
            self.cached_waveform = None
            self.lbl_preview_status.setText("Chưa tạo mẫu")
            self.btn_play.setEnabled(False)

    def show_feedback(self, msg, error=False):
        color = "#f43f5e" if error else "#34d399"
        self.lbl_feedback.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 11px;")
        self.lbl_feedback.setText(_single_line_status(msg))
        self.lbl_feedback.setToolTip(msg or "")
        self.log(msg)

    def start_preview(self):
        client = self.get_client()
        if not client or not client.is_configured():
            self.show_feedback("❌ Vui lòng kết nối Google Colab GPU trước khi tạo mẫu.", error=True)
            return

        source_type = "system" if self.btn_src_system.isChecked() else "file"
        source_voice_name = self.cb_source_voice.currentText().strip()
        source_audio_path = self.txt_ref_audio.text().strip()

        if source_type == "system" and not source_voice_name:
            self.show_feedback("❌ Vui lòng chọn một voice gốc trong hệ thống.", error=True)
            return
        if source_type == "file" and (not source_audio_path or not os.path.exists(source_audio_path)):
            self.show_feedback("❌ Vui lòng chọn file âm thanh mẫu hợp lệ.", error=True)
            return

        calib_text = self.txt_calib_text.toPlainText().strip()
        if not calib_text:
            self.show_feedback("❌ Vui lòng nhập câu mẫu chuẩn ngữ âm.", error=True)
            return

        self.btn_preview.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_func(20, "Cross-lingual: Đang sinh âm thanh mẫu...")
        self.lbl_preview_status.setText("⏳ Đang sinh mẫu trên Colab GPU...")
        self.show_feedback("⏳ Đang sinh âm thanh mẫu đa ngữ...")

        target_lang = self.cb_target_lang.currentData() or "en"
        accent_val = self.cb_accent.currentData() or ""
        guidance = self.slider_guidance.value() / 10.0

        self.worker = CrossLingualVoiceWorker(
            source_type=source_type,
            source_voice_name=source_voice_name,
            source_audio_path=source_audio_path,
            target_lang=target_lang,
            accent_instruct=accent_val,
            calib_text=calib_text,
            guidance_scale=guidance,
            denoise=self.chk_denoise.isChecked(),
            preprocess=self.chk_preprocess.isChecked(),
            new_voice_name="",
            action="preview",
            colab_client=client,
            num_step=self.get_cross_lingual_steps()
        )
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.preview_finished.connect(self.on_preview_finished)
        self.worker.start()

    def on_worker_progress(self, percent, step, msg):
        self.progress_func(percent, f"[Cross-lingual] {step}: {msg}")
        self.lbl_preview_status.setText(_single_line_status(f"⏳ {step}: {msg}", 52))
        self.log(f"[Cross-lingual] {step}: {msg}")

    def on_preview_finished(self, waveform, sr, error):
        self.btn_preview.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_func(0 if error else 100, "Lỗi tạo mẫu" if error else "Đã tạo mẫu Cross-lingual")

        if error:
            self.lbl_preview_status.setText("❌ Lỗi tạo mẫu")
            self.show_feedback(f"❌ Lỗi tạo mẫu: {error}", error=True)
        else:
            if len(waveform) > 0:
                self.cached_waveform = waveform
                self.cached_sr = sr
                prev_dir = os.path.join("user_data", "omnivoice", "previews")
                os.makedirs(prev_dir, exist_ok=True)
                self.preview_wav_path = os.path.join(prev_dir, f"preview_cross_{int(time.time())}.wav")
                sf.write(self.preview_wav_path, waveform, sr)
                self.btn_play.setEnabled(True)
                dur = len(waveform) / sr
                self.lbl_preview_status.setText(f"✅ Đã tạo mẫu ({dur:.1f}s) - Bấm 'Nghe Thử' để kiểm tra")
                self.show_feedback("✅ Tạo mẫu thành công! Bạn có thể nghe thử trước khi lưu profile.")

    def toggle_play_source(self):
        import winsound
        # Find audio path for source
        audio_path = None
        if not self.btn_src_system.isChecked():
            audio_path = self.txt_ref_audio.text().strip()
        else:
            voice_name = self.cb_source_voice.currentText().strip()
            # check if there is an audio file in raw voices or temp
            possible_paths = [
                os.path.join("user_data", "omnivoice", "voices", f"{voice_name}.wav"),
                os.path.join("user_data", "omnivoice", "voices", f"{voice_name}.mp3"),
                os.path.join("user_data", "omnivoice", "temp", "clean_prepared_sample.wav")
            ]
            for p in possible_paths:
                if os.path.exists(p):
                    audio_path = p
                    break

        if not audio_path or not os.path.exists(audio_path):
            QMessageBox.information(
                self,
                "Thông báo",
                "Voice trong hệ thống hiện đang lưu dưới dạng Vector âm học (.pt). Bấm Tạo Mẫu & Nghe Thử để nghe trực tiếp qua AI GPU!"
            )
            return

        if self.is_playing_source:
            winsound.PlaySound(None, winsound.SND_PURGE)
            self.is_playing_source = False
            self.btn_play_source.setText("▶ Nghe Voice Gốc")
        else:
            winsound.PlaySound(audio_path, winsound.SND_ASYNC | winsound.SND_FILENAME)
            self.is_playing_source = True
            self.btn_play_source.setText("⏹ Dừng Nghe")
            try:
                info = sf.info(audio_path)
                QTimer.singleShot(int((info.duration + 0.5) * 1000), self.on_play_source_finished)
            except Exception:
                pass

    def on_play_source_finished(self):
        self.is_playing_source = False
        self.btn_play_source.setText("▶ Nghe Voice Gốc")

    def toggle_play_preview(self):
        if not self.preview_wav_path or not os.path.exists(self.preview_wav_path):
            return
        import winsound
        if self.is_playing:
            winsound.PlaySound(None, winsound.SND_PURGE)
            self.is_playing = False
            self.btn_play.setText("▶ Nghe Thử")
        else:
            winsound.PlaySound(self.preview_wav_path, winsound.SND_ASYNC | winsound.SND_FILENAME)
            self.is_playing = True
            self.btn_play.setText("⏹ Dừng")

    def start_save(self):
        new_name = self.txt_new_name.text().strip()
        if not new_name:
            self.show_feedback("❌ Vui lòng nhập Tên Profile Mới.", error=True)
            return

        client = self.get_client()
        if not client or not client.is_configured():
            self.show_feedback("❌ Vui lòng kết nối Google Colab GPU trước khi lưu profile.", error=True)
            return

        source_type = "system" if self.btn_src_system.isChecked() else "file"
        source_voice_name = self.cb_source_voice.currentText().strip()
        source_audio_path = self.txt_ref_audio.text().strip()

        if source_type == "system" and not source_voice_name:
            self.show_feedback("❌ Vui lòng chọn một voice gốc trong hệ thống.", error=True)
            return
        if source_type == "file" and (not source_audio_path or not os.path.exists(source_audio_path)):
            self.show_feedback("❌ Vui lòng chọn file âm thanh mẫu hợp lệ.", error=True)
            return

        calib_text = self.txt_calib_text.toPlainText().strip()
        if not calib_text:
            self.show_feedback("❌ Vui lòng nhập câu mẫu chuẩn ngữ âm.", error=True)
            return

        self.btn_preview.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_func(30, f"Cross-lingual: Đang lưu '{new_name}'...")
        self.show_feedback(f"⏳ Đang xử lý và lưu Voice Profile '{new_name}'...")

        target_lang = self.cb_target_lang.currentData() or "en"
        accent_val = self.cb_accent.currentData() or ""
        guidance = self.slider_guidance.value() / 10.0

        self.worker = CrossLingualVoiceWorker(
            source_type=source_type,
            source_voice_name=source_voice_name,
            source_audio_path=source_audio_path,
            target_lang=target_lang,
            accent_instruct=accent_val,
            calib_text=calib_text,
            guidance_scale=guidance,
            denoise=self.chk_denoise.isChecked(),
            preprocess=self.chk_preprocess.isChecked(),
            new_voice_name=new_name,
            action="save",
            colab_client=client,
            cached_waveform=self.cached_waveform,
            cached_sr=self.cached_sr,
            num_step=self.get_cross_lingual_steps()
        )
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.finished.connect(self.on_save_finished)
        self.worker.start()

    def on_save_finished(self, voice_name, error):
        self.btn_preview.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_func(0 if error else 100, "Lỗi lưu profile" if error else f"Đã lưu '{voice_name}'")

        if error:
            self.show_feedback(f"❌ Lỗi lưu profile: {error}", error=True)
        else:
            self.show_feedback(f"✅ Đã tạo & lưu thành công Voice Profile: '{voice_name}'! Voice đã sẵn sàng sử dụng ở tất cả Workflow.")
            self.refresh_source_voices()
            self.voice_profile_saved.emit(voice_name)

    def stop_worker(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.terminate()
            self.worker.wait()
            self.btn_preview.setEnabled(True)
            self.btn_save.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.progress_func(0, "Đã dừng")
            self.show_feedback("⏹ Đã dừng tác vụ bởi người dùng.")




class MixVoiceWidget(QWidget):
    voice_profile_saved = Signal(str)

    MIX_LANGUAGE_PRESETS = MIX_LANGUAGE_PRESETS

    INSTRUCT_OPTIONS = [
        ("(Mặc định / Không đổi)", ""),
        ("Moderate pitch (Giọng vừa tự nhiên)", "moderate pitch"),
        ("Young adult (Thanh niên trẻ trung)", "young adult"),
        ("Middle-aged (Trung niên chững chạc)", "middle-aged"),
        ("Elderly (Cao tuổi ấm áp)", "elderly"),
        ("Low pitch (Tông giọng trầm)", "low pitch"),
        ("High pitch (Tông giọng cao)", "high pitch"),
        ("Whisper (Thì thầm truyền cảm)", "whisper"),
    ]

    def __init__(self, colab_client_getter, log_func=None, progress_func=None, parent=None):
        super().__init__(parent)
        self.colab_client_getter = colab_client_getter
        self.log_func = log_func or (lambda msg: None)
        self.progress_func = progress_func or (lambda pct, msg="": None)
        self.worker = None
        self.cached_waveform = None
        self.cached_sr = 24000
        self.preview_wav_path = None
        self.is_playing = False
        self.is_playing_src = False
        self.current_lang = "vi"
        self.current_lang_label = "🇻🇳 Tiếng Việt"
        self.init_ui()

    def get_client(self):
        if callable(self.colab_client_getter):
            return self.colab_client_getter()
        return self.colab_client_getter

    def log(self, msg):
        self.log_func(msg)

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(6, 6, 6, 6)

        # 2-Column Responsive Dashboard Layout
        cols_layout = QHBoxLayout()
        cols_layout.setSpacing(14)

        # =========================================================================
        # LEFT COLUMN: Chế độ, Nguồn giọng & Tinh chỉnh âm học (Acoustics)
        # =========================================================================
        left_col = QVBoxLayout()
        left_col.setSpacing(8)

        # 1. Mode Switcher Box
        mode_box = QGroupBox("1. Chọn Chế Độ Mix Giọng (Mix Mode)")
        mode_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        mode_layout = QVBoxLayout(mode_box)
        mode_layout.setContentsMargins(10, 4, 10, 6)
        mode_layout.setSpacing(5)

        btn_mode_layout = QHBoxLayout()
        btn_mode_layout.setSpacing(8)

        self.btn_group_mode = QButtonGroup(self)
        self.btn_group_mode.setExclusive(True)

        self.btn_mode_morph = QPushButton("🎭 Biến Thể Âm Sắc (1 Giọng)")
        self.btn_mode_morph.setProperty("segmented", "true")
        self.btn_mode_morph.setCheckable(True)
        self.btn_mode_morph.setChecked(True)
        self.btn_mode_morph.setCursor(Qt.PointingHandCursor)

        self.btn_mode_blend = QPushButton("🧪 Lai Trộn Âm Học (2 Giọng)")
        self.btn_mode_blend.setProperty("segmented", "true")
        self.btn_mode_blend.setCheckable(True)
        self.btn_mode_blend.setCursor(Qt.PointingHandCursor)

        self.btn_group_mode.addButton(self.btn_mode_morph, 0)
        self.btn_group_mode.addButton(self.btn_mode_blend, 1)

        self.btn_mode_morph.toggled.connect(self.on_mode_changed)

        btn_mode_layout.addWidget(self.btn_mode_morph)
        btn_mode_layout.addWidget(self.btn_mode_blend)
        btn_mode_layout.addStretch()
        mode_layout.addLayout(btn_mode_layout)

        # Mode explanation tip + 1-Click Preset Row
        preset_quick_row = QHBoxLayout()
        lbl_qpre = QLabel("⚡ Preset 1-Click:")
        lbl_qpre.setMinimumWidth(98)
        lbl_qpre.setStyleSheet("font-weight: 600; color: #94a3b8; font-size: 11px;")
        preset_quick_row.addWidget(lbl_qpre)

        self.cb_mix_preset = CompactComboBox()
        self.cb_mix_preset.addItem("🎛️ Tùy chỉnh thủ công (Custom)", "")
        for p_item in MIX_VOICE_PRESETS:
            self.cb_mix_preset.addItem(p_item["label"], p_item["id"])
        self.cb_mix_preset.currentIndexChanged.connect(self.apply_mix_preset)
        preset_quick_row.addWidget(self.cb_mix_preset, stretch=1)
        mode_layout.addLayout(preset_quick_row)

        self.lbl_mode_tip = QLabel("🎭 Biến thể Neural: Dịch Pitch/Formant + AI tái tổng hợp dây thanh quản mới (xóa méo giọng).")
        self.lbl_mode_tip.setFixedHeight(18)
        self.lbl_mode_tip.setStyleSheet(f"color: {get_theme_tokens()['accent_text']}; font-size: 11px;")
        mode_layout.addWidget(self.lbl_mode_tip)
        left_col.addWidget(mode_box, 0)

        # 2. Voice Source Box (QStackedWidget fixed height -> ZERO vertical jump when toggling Morph <-> Blend)
        self.src_box = QGroupBox("2. Thiết Lập Giọng Nguồn (Voice Source)")
        self.src_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        src_layout = QVBoxLayout(self.src_box)
        src_layout.setContentsMargins(10, 4, 10, 6)
        src_layout.setSpacing(4)

        self.src_stack = QStackedWidget()
        self.src_stack.setFixedHeight(106)

        # --- Page 0: Morph Source (1 Voice) ---
        self.widget_morph_src = QWidget()
        morph_src_layout = QVBoxLayout(self.widget_morph_src)
        morph_src_layout.setContentsMargins(0, 2, 0, 2)
        morph_src_layout.setSpacing(6)

        morph_row = QHBoxLayout()
        lbl_m_voice = QLabel("Giọng gốc:")
        lbl_m_voice.setMinimumWidth(85)
        lbl_m_voice.setStyleSheet("font-weight: 600; color: #94a3b8;")
        morph_row.addWidget(lbl_m_voice)

        self.cb_morph_voice = CompactComboBox()
        self.cb_morph_voice.currentIndexChanged.connect(self.on_morph_voice_changed)
        morph_row.addWidget(self.cb_morph_voice, stretch=1)

        btn_refresh_m = QPushButton("🔄")
        btn_refresh_m.setFixedWidth(32)
        btn_refresh_m.setToolTip("Làm mới danh sách voice")
        btn_refresh_m.clicked.connect(self.refresh_source_voices)
        morph_row.addWidget(btn_refresh_m)

        self.btn_play_morph_src = QPushButton("▶ Nghe Gốc")
        self.btn_play_morph_src.setMinimumWidth(92)
        self.btn_play_morph_src.setProperty("class", "btnSecondary")
        self.btn_play_morph_src.clicked.connect(lambda: self.toggle_play_voice(self.cb_morph_voice, self.btn_play_morph_src))
        morph_row.addWidget(self.btn_play_morph_src)
        morph_src_layout.addLayout(morph_row)

        instruct_row = QHBoxLayout()
        lbl_inst = QLabel("Phong cách:")
        lbl_inst.setMinimumWidth(85)
        lbl_inst.setStyleSheet("font-weight: 600; color: #94a3b8;")
        instruct_row.addWidget(lbl_inst)

        self.cb_instruct = CompactComboBox()
        for label, val in self.INSTRUCT_OPTIONS:
            self.cb_instruct.addItem(label, val)
        self.cb_instruct.currentIndexChanged.connect(lambda: self.invalidate_cache())
        instruct_row.addWidget(self.cb_instruct, stretch=1)
        morph_src_layout.addLayout(instruct_row)
        morph_src_layout.addStretch()
        self.src_stack.addWidget(self.widget_morph_src)

        # --- Page 1: Blend Source (2 Voices) ---
        self.widget_blend_src = QWidget()
        blend_src_layout = QVBoxLayout(self.widget_blend_src)
        blend_src_layout.setContentsMargins(0, 2, 0, 2)
        blend_src_layout.setSpacing(5)

        # Voice A row
        row_a = QHBoxLayout()
        lbl_a = QLabel("Giọng A (Chủ đạo):")
        lbl_a.setMinimumWidth(110)
        lbl_a.setStyleSheet("font-weight: 600; color: #94a3b8;")
        row_a.addWidget(lbl_a)
        self.cb_voice_a = CompactComboBox()
        self.cb_voice_a.currentIndexChanged.connect(self.on_blend_voice_changed)
        row_a.addWidget(self.cb_voice_a, stretch=1)
        self.btn_play_a = QPushButton("▶ Nghe A")
        self.btn_play_a.setMinimumWidth(84)
        self.btn_play_a.setProperty("class", "btnSecondary")
        self.btn_play_a.clicked.connect(lambda: self.toggle_play_voice(self.cb_voice_a, self.btn_play_a))
        row_a.addWidget(self.btn_play_a)
        blend_src_layout.addLayout(row_a)

        # Voice B row
        row_b = QHBoxLayout()
        lbl_b = QLabel("Giọng B (Pha trộn):")
        lbl_b.setMinimumWidth(110)
        lbl_b.setStyleSheet("font-weight: 600; color: #94a3b8;")
        row_b.addWidget(lbl_b)
        self.cb_voice_b = CompactComboBox()
        self.cb_voice_b.currentIndexChanged.connect(lambda: self.auto_suggest_name())
        row_b.addWidget(self.cb_voice_b, stretch=1)
        self.btn_play_b = QPushButton("▶ Nghe B")
        self.btn_play_b.setMinimumWidth(84)
        self.btn_play_b.setProperty("class", "btnSecondary")
        self.btn_play_b.clicked.connect(lambda: self.toggle_play_voice(self.cb_voice_b, self.btn_play_b))
        row_b.addWidget(self.btn_play_b)
        blend_src_layout.addLayout(row_b)

        # Blend Ratio Slider
        ratio_row = QHBoxLayout()
        lbl_ratio = QLabel("Tỷ lệ lai trộn:")
        lbl_ratio.setMinimumWidth(110)
        lbl_ratio.setStyleSheet("font-weight: 600; color: #94a3b8;")
        ratio_row.addWidget(lbl_ratio)

        self.slider_ratio = QSlider(Qt.Horizontal)
        self.slider_ratio.setRange(10, 90)
        self.slider_ratio.setValue(50)
        self.slider_ratio.valueChanged.connect(self.on_ratio_changed)
        ratio_row.addWidget(self.slider_ratio, stretch=1)

        self.lbl_ratio_val = QLabel("50% A / 50% B")
        self.lbl_ratio_val.setStyleSheet(f"font-weight: bold; color: {get_theme_tokens()['accent_text']}; min-width: 95px;")
        ratio_row.addWidget(self.lbl_ratio_val)
        blend_src_layout.addLayout(ratio_row)

        self.src_stack.addWidget(self.widget_blend_src)
        self.src_stack.setCurrentIndex(0)
        src_layout.addWidget(self.src_stack)
        left_col.addWidget(self.src_box, 0)

        # 3. Acoustic Morphing & DSP Controls Box
        acoustic_box = QGroupBox("3. Tinh Chỉnh Âm Sắc && Cao Độ (Acoustic Morphing)")
        acoustic_box.setMinimumHeight(215)
        acoustic_layout = QVBoxLayout(acoustic_box)
        acoustic_layout.setContentsMargins(10, 6, 10, 10)
        acoustic_layout.setSpacing(8)

        grid_ac = QGridLayout()
        grid_ac.setVerticalSpacing(8)
        grid_ac.setHorizontalSpacing(8)

        # Pitch Shift (-4 to +4 semitones)
        lbl_pitch = QLabel("Cao độ (Pitch):")
        lbl_pitch.setMinimumWidth(110)
        lbl_pitch.setStyleSheet("font-weight: 600; color: #94a3b8;")
        grid_ac.addWidget(lbl_pitch, 0, 0)

        pitch_row = QHBoxLayout()
        self.slider_pitch = QSlider(Qt.Horizontal)
        self.slider_pitch.setRange(-40, 40)
        self.slider_pitch.setValue(0)
        self.slider_pitch.valueChanged.connect(self.on_pitch_changed)
        pitch_row.addWidget(self.slider_pitch, stretch=1)
        self.lbl_pitch_val = QLabel("0.0 (Nguyên bản)")
        self.lbl_pitch_val.setStyleSheet(f"font-weight: bold; color: {get_theme_tokens()['accent_text']}; min-width: 110px;")
        pitch_row.addWidget(self.lbl_pitch_val)
        grid_ac.addLayout(pitch_row, 0, 1)

        # Formant Shift (0.85 to 1.15)
        lbl_formant = QLabel("Âm sắc vòm họng:")
        lbl_formant.setStyleSheet("font-weight: 600; color: #94a3b8;")
        grid_ac.addWidget(lbl_formant, 1, 0)

        formant_row = QHBoxLayout()
        self.slider_formant = QSlider(Qt.Horizontal)
        self.slider_formant.setRange(85, 115)
        self.slider_formant.setValue(100)
        self.slider_formant.valueChanged.connect(self.on_formant_changed)
        formant_row.addWidget(self.slider_formant, stretch=1)
        self.lbl_formant_val = QLabel("1.00 (Chuẩn)")
        self.lbl_formant_val.setStyleSheet(f"font-weight: bold; color: {get_theme_tokens()['accent_text']}; min-width: 110px;")
        formant_row.addWidget(self.lbl_formant_val)
        grid_ac.addLayout(formant_row, 1, 1)

        # Speed Slider (0.8x to 1.4x)
        lbl_speed = QLabel("Tốc độ (Speed):")
        lbl_speed.setStyleSheet("font-weight: 600; color: #94a3b8;")
        grid_ac.addWidget(lbl_speed, 2, 0)

        speed_row = QHBoxLayout()
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(8, 14)
        self.slider_speed.setValue(10)
        self.lbl_speed_val = QLabel("1.0x")
        self.lbl_speed_val.setStyleSheet(f"font-weight: bold; color: {get_theme_tokens()['accent_text']}; min-width: 40px;")
        self.slider_speed.valueChanged.connect(lambda v: (self.lbl_speed_val.setText(f"{v/10.0:.1f}x"), self.invalidate_cache()))
        speed_row.addWidget(self.slider_speed, stretch=1)
        speed_row.addWidget(self.lbl_speed_val)
        grid_ac.addLayout(speed_row, 2, 1)

        # Guidance Slider (1.0 to 3.5)
        lbl_guidance = QLabel("Độ bám Guidance:")
        lbl_guidance.setStyleSheet("font-weight: 600; color: #94a3b8;")
        grid_ac.addWidget(lbl_guidance, 3, 0)

        guidance_row = QHBoxLayout()
        self.slider_guidance = QSlider(Qt.Horizontal)
        self.slider_guidance.setRange(10, 35)
        self.slider_guidance.setValue(20)
        self.lbl_guidance_val = QLabel("2.0")
        self.lbl_guidance_val.setStyleSheet(f"font-weight: bold; color: {get_theme_tokens()['accent_text']}; min-width: 40px;")
        self.slider_guidance.valueChanged.connect(lambda v: (self.lbl_guidance_val.setText(f"{v/10.0:.1f}"), self.invalidate_cache()))
        guidance_row.addWidget(self.slider_guidance, stretch=1)
        guidance_row.addWidget(self.lbl_guidance_val)
        grid_ac.addLayout(guidance_row, 3, 1)

        # Checkboxes (2x2 Grid: Denoise, RMS, Neural Re-Synthesis, Studio Mastering)
        chk_grid = QGridLayout()
        chk_grid.setHorizontalSpacing(10)
        chk_grid.setVerticalSpacing(6)
        self.chk_denoise = QCheckBox("AI Denoise && Clean Reverb")
        self.chk_denoise.setChecked(True)
        chk_grid.addWidget(self.chk_denoise, 0, 0)
        self.chk_preprocess = QCheckBox("Loudness Leveling (RMS)")
        self.chk_preprocess.setChecked(True)
        chk_grid.addWidget(self.chk_preprocess, 0, 1)
        self.chk_neural_resynth = QCheckBox("🧠 AI Neural Re-Synthesis")
        self.chk_neural_resynth.setChecked(True)
        self.chk_neural_resynth.setToolTip("Tái tổng hợp lại dây thanh quản bằng AI sau khi dịch Pitch/Formant -> xóa sạch tiếng méo robot, đổi người tự nhiên.")
        self.chk_neural_resynth.toggled.connect(lambda: self.invalidate_cache())
        chk_grid.addWidget(self.chk_neural_resynth, 1, 0)
        self.chk_studio_mastering = QCheckBox("🌟 AI Studio Mastering")
        self.chk_studio_mastering.setChecked(True)
        self.chk_studio_mastering.setToolTip("Áp dụng EQ ấm lồng ngực + trong giọng chuẩn phòng thu khi tạo & lưu profile mới.")
        self.chk_studio_mastering.toggled.connect(lambda: self.invalidate_cache())
        chk_grid.addWidget(self.chk_studio_mastering, 1, 1)
        grid_ac.addLayout(chk_grid, 4, 0, 1, 2)

        acoustic_layout.addLayout(grid_ac)
        acoustic_layout.addStretch()
        left_col.addWidget(acoustic_box, 1)

        # =========================================================================
        # RIGHT COLUMN: Câu văn mẫu (Calibration) & Audition / Save Profile
        # =========================================================================
        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        # 4. Calibration Text Box
        calib_box = QGroupBox("4. Câu Văn Mẫu Thử Giọng (Calibration Text)")
        calib_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        calib_layout = QVBoxLayout(calib_box)
        calib_layout.setContentsMargins(10, 4, 10, 8)
        calib_layout.setSpacing(6)

        t = get_theme_tokens()
        lang_header_row = QHBoxLayout()
        lbl_lang_t = QLabel("Ngôn ngữ giọng gốc:")
        lbl_lang_t.setMinimumWidth(115)
        lbl_lang_t.setStyleSheet(f"font-weight: 600; color: {t['text_muted']};")
        lang_header_row.addWidget(lbl_lang_t)

        self.lbl_detected_lang = QLabel("🇻🇳 Tiếng Việt (Tự động nhận diện)")
        self.lbl_detected_lang.setStyleSheet(f"""
            background-color: {t['accent_bg']};
            color: {t['accent_text']};
            border: 1px solid {t['accent_border']};
            border-radius: 6px;
            padding: 3px 10px;
            font-weight: bold;
            font-size: 11px;
        """)
        lang_header_row.addWidget(self.lbl_detected_lang)
        lang_header_row.addStretch()
        calib_layout.addLayout(lang_header_row)

        preset_row = QHBoxLayout()
        lbl_pre = QLabel("Thể loại mẫu:")
        lbl_pre.setMinimumWidth(85)
        lbl_pre.setStyleSheet("font-weight: 600; color: #94a3b8;")
        preset_row.addWidget(lbl_pre)

        self.cb_presets = CompactComboBox()
        self.cb_presets.currentIndexChanged.connect(self.on_preset_changed)
        preset_row.addWidget(self.cb_presets, stretch=1)
        calib_layout.addLayout(preset_row)

        self.txt_calib_text = QTextEdit()
        self.txt_calib_text.setPlaceholderText("Nhập câu văn mẫu thử nghiệm...")
        self.txt_calib_text.setMinimumHeight(62)
        self.txt_calib_text.setMaximumHeight(82)
        self.txt_calib_text.textChanged.connect(lambda: self.invalidate_cache())
        calib_layout.addWidget(self.txt_calib_text)

        t_tip = get_theme_tokens()
        tip_box = QFrame()
        tip_box.setStyleSheet(f"background: {t_tip['accent_bg']}; border: 1px solid {t_tip['accent_border']}; border-radius: 6px; padding: 4px;")
        tip_lay = QVBoxLayout(tip_box)
        tip_lay.setContentsMargins(6, 3, 6, 3)
        lbl_tip = QLabel("💡 <i>Hệ thống tự động phát hiện ngôn ngữ của giọng gốc để nạp câu văn mẫu chuẩn bản xứ. Bạn có thể chọn thể loại hoặc tự nhập câu văn mong muốn.</i>")
        lbl_tip.setStyleSheet(f"color: {t_tip['text_muted']}; font-size: 11px;")
        lbl_tip.setWordWrap(True)
        tip_lay.addWidget(lbl_tip)
        calib_layout.addWidget(tip_box)
        right_col.addWidget(calib_box, 0)

        # 5. Audition & Save Profile Box
        out_box = QGroupBox("5. Kiểm Thử Mẫu && Lưu Voice Profile Mới")
        out_box.setMinimumHeight(215)
        out_layout = QVBoxLayout(out_box)
        out_layout.setContentsMargins(10, 6, 10, 10)
        out_layout.setSpacing(8)

        prev_row = QHBoxLayout()
        self.btn_preview = QPushButton("🎧 Tạo Mẫu && Nghe Thử")
        self.btn_preview.setProperty("class", "btnSecondary")
        self.btn_preview.setMinimumHeight(32)
        self.btn_preview.setMinimumWidth(165)
        self.btn_preview.clicked.connect(self.start_preview)
        prev_row.addWidget(self.btn_preview)

        self.btn_play = QPushButton("▶ Nghe Thử")
        self.btn_play.setProperty("class", "btnSecondary")
        self.btn_play.setMinimumHeight(32)
        self.btn_play.setMinimumWidth(98)
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.toggle_play_preview)
        prev_row.addWidget(self.btn_play)

        self.lbl_preview_status = QLabel("Chưa tạo mẫu")
        self.lbl_preview_status.setStyleSheet("color: #64748b; font-size: 11px;")
        prev_row.addWidget(self.lbl_preview_status, stretch=1)
        out_layout.addLayout(prev_row)

        self.lbl_audition_info = QLabel("⏱️ Trạng thái: Sẵn sàng thử nghiệm Mix Voice · 24000Hz PCM")
        self.lbl_audition_info.setStyleSheet(f"color: {get_theme_tokens()['accent_text']}; font-size: 11px; margin-top: 2px;")
        out_layout.addWidget(self.lbl_audition_info)

        save_name_row = QHBoxLayout()
        lbl_name = QLabel("Tên Profile Mới:")
        lbl_name.setMinimumWidth(100)
        lbl_name.setStyleSheet("font-weight: 600; color: #94a3b8;")
        save_name_row.addWidget(lbl_name)

        self.txt_new_name = QLineEdit()
        self.txt_new_name.setPlaceholderText("Ví dụ: voice_mix_deep, voice_hybrid_01...")
        self.txt_new_name.setMinimumHeight(30)
        save_name_row.addWidget(self.txt_new_name, stretch=1)
        out_layout.addLayout(save_name_row)

        save_btn_row = QHBoxLayout()
        self.btn_save = QPushButton("💾 TẠO && LƯU VOICE PROFILE MỚI")
        self.btn_save.setProperty("class", "btnPrimaryAction")
        self.btn_save.setMinimumHeight(38)
        self.btn_save.setStyleSheet("font-size: 13px; font-weight: bold;")
        self.btn_save.clicked.connect(self.start_save)
        save_btn_row.addWidget(self.btn_save, stretch=1)

        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_stop.setProperty("class", "btnDanger")
        self.btn_stop.setMinimumHeight(38)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_worker)
        save_btn_row.addWidget(self.btn_stop)
        out_layout.addLayout(save_btn_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.hide()

        self.lbl_feedback = QLabel("Chọn Preset 1-Click hoặc tinh chỉnh thông số rồi bấm Tạo Mẫu.")
        self.lbl_feedback.setFixedHeight(28)
        self.lbl_feedback.setStyleSheet("color: #64748b; font-weight: 600; font-size: 11px;")
        out_layout.addWidget(self.lbl_feedback)
        out_layout.addStretch()

        right_col.addWidget(out_box, 1)

        # Add both columns to main layout
        cols_layout.addLayout(left_col, stretch=1)
        cols_layout.addLayout(right_col, stretch=1)
        main_layout.addLayout(cols_layout)

        # Initialize defaults
        self.refresh_source_voices()

    def invalidate_cache(self):
        self.cached_waveform = None
        self.lbl_preview_status.setText("Chưa tạo mẫu (Đã thay đổi tham số)")
        self.btn_play.setEnabled(False)

    def update_active_language(self, lang_code, lang_label):
        if not lang_code:
            lang_code = "vi"
        self.current_lang = lang_code
        self.current_lang_label = lang_label
        if hasattr(self, "lbl_detected_lang"):
            self.lbl_detected_lang.setText(f"{lang_label} (Tự động nhận diện)")

        base_presets = list(self.MIX_LANGUAGE_PRESETS.get(lang_code, self.MIX_LANGUAGE_PRESETS.get("vi", [])))
        # Ưu tiên giữ nguyên câu thoại gốc (ref_text) của Giọng nguồn để bảo toàn 100% nhịp điệu & cảm xúc gốc
        active_voice = ""
        if hasattr(self, "btn_mode_morph") and self.btn_mode_morph.isChecked() and hasattr(self, "cb_morph_voice"):
            active_voice = self.cb_morph_voice.currentText().strip()
        elif hasattr(self, "cb_voice_a"):
            active_voice = self.cb_voice_a.currentText().strip()

        if active_voice:
            pt_path = os.path.join("user_data", "omnivoice", "voices", f"{active_voice}.pt")
            p_obj = load_voice_prompt_cached(pt_path)
            orig_ref = getattr(p_obj, "ref_text", "").strip() if p_obj is not None else ""
            if len(orig_ref) >= 15:
                base_presets.insert(0, ("⚡ Giữ nguyên lời thoại & nhịp cảm xúc gốc của Giọng nguồn (Khuyên dùng)", orig_ref))

        self.cb_presets.blockSignals(True)
        self.cb_presets.clear()
        for name, txt in base_presets:
            self.cb_presets.addItem(name, txt)
        self.cb_presets.blockSignals(False)
        if base_presets:
            self.txt_calib_text.setText(base_presets[0][1])
        self.invalidate_cache()

    def apply_mix_preset(self):
        pid = self.cb_mix_preset.currentData() or ""
        if not pid:
            return
        preset = next((p for p in MIX_VOICE_PRESETS if p["id"] == pid), None)
        if not preset:
            return
        if preset["mode"] == "blend":
            self.btn_mode_blend.setChecked(True)
        else:
            self.btn_mode_morph.setChecked(True)
        self.slider_pitch.setValue(int(round(preset["pitch"] * 10)))
        self.slider_formant.setValue(int(round(preset["formant"] * 100)))
        self.slider_speed.setValue(int(round(preset["speed"] * 10)))
        self.slider_ratio.setValue(int(preset.get("ratio", 50)))
        self.chk_neural_resynth.setChecked(bool(preset.get("neural_resynth", True)))
        self.chk_studio_mastering.setChecked(bool(preset.get("studio_mastering", True)))
        base_v = (self.cb_morph_voice.currentText() if preset["mode"] == "morph" else self.cb_voice_a.currentText()).strip()
        if base_v:
            self.txt_new_name.setText(f"{base_v}{preset.get('suffix', '_mix')}")
        self.show_feedback(f"⚡ Đã áp dụng preset: {preset['label']}")

    def on_mode_changed(self):
        is_morph = self.btn_mode_morph.isChecked()
        self.src_stack.setCurrentIndex(0 if is_morph else 1)
        if is_morph:
            self.lbl_mode_tip.setText("🎭 Biến thể Neural: Dịch Pitch/Formant + AI tái tổng hợp dây thanh quản mới (xóa méo giọng).")
            v = self.cb_morph_voice.currentText().strip()
            if v:
                code, disp = detect_voice_language(v)
                self.update_active_language(code, disp)
        else:
            self.lbl_mode_tip.setText("🧪 Lai trộn 2 giọng: Cân bằng tỷ lệ âm học A/B + AI Neural Re-Synthesis ra chất giọng lai mới.")
            va = self.cb_voice_a.currentText().strip()
            if va:
                code, disp = detect_voice_language(va)
                self.update_active_language(code, disp)
        self.invalidate_cache()
        self.auto_suggest_name()

    def on_morph_voice_changed(self):
        if self.btn_mode_morph.isChecked():
            v = self.cb_morph_voice.currentText().strip()
            if v:
                code, disp = detect_voice_language(v)
                self.update_active_language(code, disp)
        self.invalidate_cache()
        self.auto_suggest_name()

    def on_blend_voice_changed(self):
        if not self.btn_mode_morph.isChecked():
            va = self.cb_voice_a.currentText().strip()
            if va:
                code, disp = detect_voice_language(va)
                self.update_active_language(code, disp)
        self.invalidate_cache()
        self.auto_suggest_name()

    def on_preset_changed(self):
        txt = self.cb_presets.currentData() or ""
        if txt:
            self.txt_calib_text.setText(txt)

    def on_pitch_changed(self, val):
        steps = val / 10.0
        if steps == 0.0:
            desc = "0.0 (Nguyên bản)"
        elif steps > 0:
            desc = f"+{steps:.1f} (Thanh thoát)"
        else:
            desc = f"{steps:.1f} (Trầm ấm)"
        self.lbl_pitch_val.setText(desc)
        self.invalidate_cache()
        self.auto_suggest_name()

    def on_formant_changed(self, val):
        ratio = val / 100.0
        if ratio == 1.0:
            desc = "1.00 (Chuẩn)"
        elif ratio > 1.0:
            desc = f"{ratio:.2f} (Sáng & Trẻ)"
        else:
            desc = f"{ratio:.2f} (Dày & Già)"
        self.lbl_formant_val.setText(desc)
        self.invalidate_cache()

    def on_ratio_changed(self, val):
        pct_a = val
        pct_b = 100 - val
        self.lbl_ratio_val.setText(f"{pct_a}% A / {pct_b}% B")
        self.invalidate_cache()
        self.auto_suggest_name()

    def auto_suggest_name(self):
        if self.btn_mode_morph.isChecked():
            v = self.cb_morph_voice.currentText().strip()
            if v:
                p = self.slider_pitch.value() / 10.0
                tag = "_deep" if p <= -1.5 else ("_bright" if p >= 1.5 else "_morph")
                self.txt_new_name.setText(f"{v}{tag}")
        else:
            va = self.cb_voice_a.currentText().strip()
            vb = self.cb_voice_b.currentText().strip()
            if va and vb:
                sa = va[:8].replace(" ", "_").lower()
                sb = vb[:8].replace(" ", "_").lower()
                self.txt_new_name.setText(f"mix_{sa}_{sb}")

    def refresh_source_voices(self, newly_created_voice=""):
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        os.makedirs(voices_dir, exist_ok=True)
        pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
        try:
            pt_files.sort(key=lambda f: os.path.getmtime(os.path.join(voices_dir, f)), reverse=True)
        except Exception:
            pass
        voices = [os.path.splitext(f)[0] for f in pt_files]
        if newly_created_voice and newly_created_voice in voices:
            voices.remove(newly_created_voice)
            voices.insert(0, newly_created_voice)

        for cb in [self.cb_morph_voice, self.cb_voice_a, self.cb_voice_b]:
            cur = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(voices)
            if cur in voices:
                cb.setCurrentText(cur)
            cb.blockSignals(False)

        if len(voices) >= 2 and self.cb_voice_a.currentIndex() == self.cb_voice_b.currentIndex():
            self.cb_voice_b.setCurrentIndex(1)

        # Cập nhật ngôn ngữ và câu mẫu theo voice đang chọn
        if self.btn_mode_morph.isChecked():
            v = self.cb_morph_voice.currentText().strip()
            if v:
                code, disp = detect_voice_language(v)
                self.update_active_language(code, disp)
        else:
            va = self.cb_voice_a.currentText().strip()
            if va:
                code, disp = detect_voice_language(va)
                self.update_active_language(code, disp)

        self.auto_suggest_name()

    def show_feedback(self, msg, error=False):
        self.lbl_feedback.setText(_single_line_status(msg))
        self.lbl_feedback.setToolTip(msg or "")
        self.lbl_feedback.setStyleSheet(f"color: {'#f43f5e' if error else '#34d399'}; font-weight: bold; font-size: 11px;")
        if msg:
            self.log(f"[Mix Voice] {msg}")

    def toggle_play_voice(self, combo, btn):
        import winsound
        v_name = combo.currentText().strip()
        if not v_name:
            return
        audio_path = None
        for ext in [".wav", ".mp3", ".flac"]:
            p = os.path.join("user_data", "omnivoice", "voices", f"{v_name}{ext}")
            if os.path.exists(p):
                audio_path = p
                break
        if not audio_path:
            QMessageBox.information(
                self,
                "Thông báo",
                f"Voice '{v_name}' lưu trữ dưới dạng vector âm học (.pt). Bấm '🎧 Tạo Mẫu & Nghe Thử' để nghe trực tiếp qua AI GPU!"
            )
            return

        if self.is_playing_src:
            winsound.PlaySound(None, winsound.SND_PURGE)
            self.is_playing_src = False
            btn.setText("▶ Nghe")
        else:
            winsound.PlaySound(audio_path, winsound.SND_ASYNC | winsound.SND_FILENAME)
            self.is_playing_src = True
            btn.setText("⏹ Dừng")
            try:
                info = sf.info(audio_path)
                QTimer.singleShot(int((info.duration + 0.5) * 1000), lambda: (setattr(self, 'is_playing_src', False), btn.setText("▶ Nghe")))
            except Exception:
                pass

    def toggle_play_preview(self):
        if not self.preview_wav_path or not os.path.exists(self.preview_wav_path):
            return
        import winsound
        if self.is_playing:
            winsound.PlaySound(None, winsound.SND_PURGE)
            self.is_playing = False
            self.btn_play.setText("▶ Nghe Thử")
        else:
            winsound.PlaySound(self.preview_wav_path, winsound.SND_ASYNC | winsound.SND_FILENAME)
            self.is_playing = True
            self.btn_play.setText("⏹ Dừng")

    def start_preview(self):
        client = self.get_client()
        if not client or not client.is_configured():
            self.show_feedback("❌ Vui lòng kết nối Google Colab GPU trước khi tạo mẫu.", error=True)
            return

        calib_text = self.txt_calib_text.toPlainText().strip()
        if not calib_text:
            self.show_feedback("❌ Vui lòng nhập câu văn mẫu thử giọng.", error=True)
            return

        is_morph = self.btn_mode_morph.isChecked()
        mode = "morph" if is_morph else "blend"
        source_voice = self.cb_morph_voice.currentText().strip()
        voice_a = self.cb_voice_a.currentText().strip()
        voice_b = self.cb_voice_b.currentText().strip()

        if is_morph and not source_voice:
            self.show_feedback("❌ Vui lòng chọn voice gốc trong hệ thống.", error=True)
            return
        if not is_morph and (not voice_a or not voice_b):
            self.show_feedback("❌ Vui lòng chọn đủ cả Giọng A và Giọng B.", error=True)
            return

        self.btn_preview.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_func(15, "Mix Voice: Đang sinh mẫu trên Colab GPU...")
        self.lbl_preview_status.setText("⏳ Đang xử lý Mix Voice...")
        self.show_feedback("⏳ Đang sinh mẫu & AI Neural Re-Synthesis...")

        pitch = self.slider_pitch.value() / 10.0
        formant = self.slider_formant.value() / 100.0
        speed = self.slider_speed.value() / 10.0
        guidance = self.slider_guidance.value() / 10.0
        ratio = self.slider_ratio.value() / 100.0
        instruct_val = self.cb_instruct.currentData() or ""

        text_lang = detect_text_language(calib_text)
        target_lang = text_lang or getattr(self, "current_lang", "auto")

        self.worker = MixVoiceWorker(
            mode=mode,
            source_voice_name=source_voice,
            voice_a_name=voice_a,
            voice_b_name=voice_b,
            blend_ratio=ratio,
            pitch_steps=pitch,
            formant_ratio=formant,
            instruct=instruct_val,
            speed=speed,
            calib_text=calib_text,
            guidance_scale=guidance,
            denoise=self.chk_denoise.isChecked(),
            preprocess=self.chk_preprocess.isChecked(),
            new_voice_name="",
            action="preview",
            colab_client=client,
            num_step=32,
            target_lang=target_lang,
            neural_resynth=self.chk_neural_resynth.isChecked(),
            studio_mastering=self.chk_studio_mastering.isChecked(),
        )
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.preview_finished.connect(self.on_preview_finished)
        self.worker.start()

    def on_worker_progress(self, percent, step, msg):
        self.progress_func(percent, f"[Mix Voice] {step}: {msg}")
        self.lbl_preview_status.setText(_single_line_status(f"⏳ {step}: {msg}", 48))
        self.log(f"[Mix Voice] {step}: {msg}")

    def on_preview_finished(self, waveform, sr, error):
        self.btn_preview.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_func(0 if error else 100, "Mix Voice: Lỗi tạo mẫu" if error else "Mix Voice: Đã tạo mẫu xong")

        if error:
            self.lbl_preview_status.setText("❌ Lỗi tạo mẫu (xem Log)")
            self.show_feedback(f"❌ Lỗi tạo mẫu: {error}", error=True)
        else:
            if len(waveform) > 0:
                self.cached_waveform = waveform
                self.cached_sr = sr
                prev_dir = os.path.join("user_data", "omnivoice", "previews")
                os.makedirs(prev_dir, exist_ok=True)
                self.preview_wav_path = os.path.join(prev_dir, f"preview_mix_{int(time.time())}.wav")
                sf.write(self.preview_wav_path, waveform, sr)
                self.btn_play.setEnabled(True)
                dur = len(waveform) / sr
                self.lbl_preview_status.setText(f"✅ Đã tạo mẫu ({dur:.1f}s) — Bấm Nghe Thử")
                self.show_feedback("✅ Tạo mẫu thành công! Bấm Nghe Thử trước khi lưu profile.")

    def start_save(self):
        new_name = self.txt_new_name.text().strip()
        if not new_name:
            self.show_feedback("❌ Vui lòng nhập Tên Profile Mới.", error=True)
            return

        client = self.get_client()
        if not client or not client.is_configured():
            self.show_feedback("❌ Vui lòng kết nối Google Colab GPU trước khi lưu profile.", error=True)
            return

        calib_text = self.txt_calib_text.toPlainText().strip()
        if not calib_text:
            self.show_feedback("❌ Vui lòng nhập câu văn mẫu thử giọng.", error=True)
            return

        is_morph = self.btn_mode_morph.isChecked()
        mode = "morph" if is_morph else "blend"
        source_voice = self.cb_morph_voice.currentText().strip()
        voice_a = self.cb_voice_a.currentText().strip()
        voice_b = self.cb_voice_b.currentText().strip()

        if is_morph and not source_voice:
            self.show_feedback("❌ Vui lòng chọn voice gốc trong hệ thống.", error=True)
            return
        if not is_morph and (not voice_a or not voice_b):
            self.show_feedback("❌ Vui lòng chọn đủ cả Giọng A và Giọng B.", error=True)
            return

        self.btn_preview.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_func(25, f"Mix Voice: Đang lưu '{new_name}'...")
        self.show_feedback(f"⏳ Đang xử lý và lưu Voice Profile '{new_name}'...")

        pitch = self.slider_pitch.value() / 10.0
        formant = self.slider_formant.value() / 100.0
        speed = self.slider_speed.value() / 10.0
        guidance = self.slider_guidance.value() / 10.0
        ratio = self.slider_ratio.value() / 100.0
        instruct_val = self.cb_instruct.currentData() or ""

        text_lang = detect_text_language(calib_text)
        target_lang = text_lang or getattr(self, "current_lang", "auto")

        self.worker = MixVoiceWorker(
            mode=mode,
            source_voice_name=source_voice,
            voice_a_name=voice_a,
            voice_b_name=voice_b,
            blend_ratio=ratio,
            pitch_steps=pitch,
            formant_ratio=formant,
            instruct=instruct_val,
            speed=speed,
            calib_text=calib_text,
            guidance_scale=guidance,
            denoise=self.chk_denoise.isChecked(),
            preprocess=self.chk_preprocess.isChecked(),
            new_voice_name=new_name,
            action="save",
            colab_client=client,
            cached_waveform=self.cached_waveform,
            cached_sr=self.cached_sr,
            num_step=32,
            target_lang=target_lang,
            neural_resynth=self.chk_neural_resynth.isChecked(),
            studio_mastering=self.chk_studio_mastering.isChecked(),
        )
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.finished.connect(self.on_save_finished)
        self.worker.start()

    def on_save_finished(self, voice_name, error):
        self.btn_preview.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_func(0 if error else 100, "Mix Voice: Lỗi lưu" if error else f"Đã lưu '{voice_name}'")

        if error:
            self.show_feedback(f"❌ Lỗi lưu profile: {error}", error=True)
        else:
            self.show_feedback(f"✅ Đã tạo & lưu thành công Voice Profile: '{voice_name}'!")
            self.refresh_source_voices(newly_created_voice=voice_name)
            self.voice_profile_saved.emit(voice_name)

    def stop_worker(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.terminate()
            self.worker.wait()
            self.btn_preview.setEnabled(True)
            self.btn_save.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.progress_func(0, "Đã dừng")
            self.show_feedback("⏹ Đã dừng tác vụ bởi người dùng.")


# ==============================================================================
# VOICE DESIGN STUDIO (100% ĐỘC QUYỀN — 0% LIÊN QUAN GIỌNG GỐC)
# ==============================================================================

class VoiceDesignWidget(QWidget):
    voice_profile_saved = Signal(str)

    GENDER_OPTIONS = [
        ("Nam (Male)", "male"),
        ("Nữ (Female)", "female"),
    ]
    AGE_OPTIONS = [
        ("Thanh niên trẻ (Young Adult)", "young adult"),
        ("Trung niên chững chạc (Middle-aged)", "middle-aged"),
        ("Cao tuổi ấm áp (Elderly)", "elderly"),
        ("Thiếu niên (Teenager)", "teenager"),
    ]
    PITCH_OPTIONS = [
        ("Rất trầm (Very Low Pitch)", "very low pitch"),
        ("Trầm ấm (Low Pitch)", "low pitch"),
        ("Vừa tự nhiên (Moderate Pitch)", "moderate pitch"),
        ("Cao sáng (High Pitch)", "high pitch"),
        ("Rất cao (Very High Pitch)", "very high pitch"),
    ]
    STYLE_OPTIONS = [
        ("Chuẩn tự nhiên (Standard)", ""),
        ("Thì thầm truyền cảm (Whisper)", "whisper"),
    ]

    def __init__(self, colab_client_getter, log_func=None, progress_func=None, parent=None):
        super().__init__(parent)
        self.colab_client_getter = colab_client_getter
        self.log_func = log_func or (lambda msg: None)
        self.progress_func = progress_func or (lambda pct, msg="": None)
        self.worker = None
        self.variants = []           # [(waveform_int16, sr), ...]
        self.variant_paths = []      # [wav_path_a, wav_path_b, wav_path_c]
        self.selected_idx = 0
        self.playing_idx = -1
        self.init_ui()

    def get_client(self):
        if callable(self.colab_client_getter):
            return self.colab_client_getter()
        return self.colab_client_getter

    def log(self, msg):
        self.log_func(msg)

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(6, 6, 6, 6)

        cols = QHBoxLayout()
        cols.setSpacing(14)

        # ================= LEFT COLUMN: Preset & 5-Dimension Persona =================
        left_col = QVBoxLayout()
        left_col.setSpacing(8)

        preset_box = QGroupBox("1. ⚡ Preset Nhân Vật AI Độc Quyền (1-Click · 0% Giọng Gốc)")
        preset_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        p_lay = QVBoxLayout(preset_box)
        p_lay.setContentsMargins(10, 6, 10, 8)
        p_lay.setSpacing(5)

        self.cb_preset = CompactComboBox()
        for p_item in VOICE_DESIGN_PRESETS:
            self.cb_preset.addItem(p_item["label"], p_item["id"])
        self.cb_preset.currentIndexChanged.connect(self.apply_design_preset)
        p_lay.addWidget(self.cb_preset)

        t = get_theme_tokens()
        lbl_zero = QLabel("✨ Sinh nhân vật hoàn toàn mới bằng AI — không lấy mẫu từ bất kỳ ai, không lo nhận diện hay bản quyền giọng.")
        lbl_zero.setFixedHeight(18)
        lbl_zero.setStyleSheet(f"color: {t['accent_text']}; font-size: 11px;")
        p_lay.addWidget(lbl_zero)
        left_col.addWidget(preset_box)

        dim_box = QGroupBox("2. 🧬 Tùy Chỉnh 5 Chiều Nhân Vật AI (G-OmniVoice Design)")
        dim_lay = QVBoxLayout(dim_box)
        dim_lay.setContentsMargins(10, 8, 10, 10)
        dim_lay.setSpacing(7)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)

        def _mk_lbl(txt):
            lb = QLabel(txt)
            lb.setMinimumWidth(92)
            lb.setStyleSheet("font-weight: 600; color: #94a3b8;")
            return lb

        grid.addWidget(_mk_lbl("Ngôn ngữ:"), 0, 0)
        self.cb_lang = CompactComboBox()
        self.cb_lang.addItem("🇻🇳 Tiếng Việt (Core)", "vi")
        self.cb_lang.addItem("🇬🇧 Tiếng Anh (English)", "en")
        self.cb_lang.currentIndexChanged.connect(self.on_lang_changed)
        grid.addWidget(self.cb_lang, 0, 1)

        grid.addWidget(_mk_lbl("Giới tính:"), 1, 0)
        self.cb_gender = CompactComboBox()
        for lbl, val in self.GENDER_OPTIONS:
            self.cb_gender.addItem(lbl, val)
        self.cb_gender.currentIndexChanged.connect(self.on_param_changed)
        grid.addWidget(self.cb_gender, 1, 1)

        grid.addWidget(_mk_lbl("Độ tuổi:"), 2, 0)
        self.cb_age = CompactComboBox()
        for lbl, val in self.AGE_OPTIONS:
            self.cb_age.addItem(lbl, val)
        self.cb_age.currentIndexChanged.connect(self.on_param_changed)
        grid.addWidget(self.cb_age, 2, 1)

        grid.addWidget(_mk_lbl("Cao độ:"), 3, 0)
        self.cb_pitch = CompactComboBox()
        for lbl, val in self.PITCH_OPTIONS:
            self.cb_pitch.addItem(lbl, val)
        self.cb_pitch.currentIndexChanged.connect(self.on_param_changed)
        grid.addWidget(self.cb_pitch, 3, 1)

        grid.addWidget(_mk_lbl("Vùng miền:"), 4, 0)
        self.cb_accent = CompactComboBox()
        self.cb_accent.currentIndexChanged.connect(self.on_param_changed)
        grid.addWidget(self.cb_accent, 4, 1)

        grid.addWidget(_mk_lbl("Phong cách:"), 5, 0)
        self.cb_style = CompactComboBox()
        for lbl, val in self.STYLE_OPTIONS:
            self.cb_style.addItem(lbl, val)
        self.cb_style.currentIndexChanged.connect(self.on_param_changed)
        grid.addWidget(self.cb_style, 5, 1)

        grid.addWidget(_mk_lbl("Tốc độ đọc:"), 6, 0)
        sp_row = QHBoxLayout()
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(8, 13)
        self.slider_speed.setValue(10)
        self.lbl_speed_val = QLabel("1.0x")
        self.lbl_speed_val.setFixedWidth(40)
        self.lbl_speed_val.setStyleSheet(f"font-weight: bold; color: {t['accent_text']};")
        self.slider_speed.valueChanged.connect(lambda v: self.lbl_speed_val.setText(f"{v/10.0:.1f}x"))
        sp_row.addWidget(self.slider_speed, stretch=1)
        sp_row.addWidget(self.lbl_speed_val)
        grid.addLayout(sp_row, 6, 1)

        self.chk_studio_mastering = QCheckBox("🌟 AI Studio Vocal Mastering khi khóa .pt (Ấm dày chuẩn phòng thu)")
        self.chk_studio_mastering.setChecked(True)
        grid.addWidget(self.chk_studio_mastering, 7, 0, 1, 2)

        dim_lay.addLayout(grid)

        self.lbl_instruct_preview = QLabel("")
        self.lbl_instruct_preview.setFixedHeight(26)
        self.lbl_instruct_preview.setStyleSheet(f"""
            background-color: {t['accent_bg']};
            color: {t['accent_text']};
            border: 1px solid {t['accent_border']};
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 11px;
            font-family: Consolas, monospace;
        """)
        dim_lay.addWidget(self.lbl_instruct_preview)
        dim_lay.addStretch()
        left_col.addWidget(dim_box, 1)

        # ================= RIGHT COLUMN: Calibration & 3 Variants A/B/C =================
        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        calib_box = QGroupBox("3. 📝 Câu Văn Hiệu Chuẩn Khẩu Hình (Calibration Text)")
        calib_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        c_lay = QVBoxLayout(calib_box)
        c_lay.setContentsMargins(10, 6, 10, 8)
        c_lay.setSpacing(6)

        c_pre_row = QHBoxLayout()
        lbl_cp = QLabel("Mẫu câu:")
        lbl_cp.setMinimumWidth(70)
        lbl_cp.setStyleSheet("font-weight: 600; color: #94a3b8;")
        c_pre_row.addWidget(lbl_cp)
        self.cb_calib_preset = CompactComboBox()
        self.cb_calib_preset.currentIndexChanged.connect(self.on_calib_preset_changed)
        c_pre_row.addWidget(self.cb_calib_preset, stretch=1)
        c_lay.addLayout(c_pre_row)

        self.txt_calib_text = QTextEdit()
        self.txt_calib_text.setFixedHeight(78)
        self.txt_calib_text.setPlaceholderText("Nhập câu văn dài 15–30 từ để AI dựng nhân vật giọng mới rõ ràng nhất...")
        c_lay.addWidget(self.txt_calib_text)
        right_col.addWidget(calib_box)

        out_box = QGroupBox("4. 🎲 Sinh 3 Biến Thể AI (A · B · C) && Khóa Profile Độc Quyền")
        o_lay = QVBoxLayout(out_box)
        o_lay.setContentsMargins(10, 8, 10, 10)
        o_lay.setSpacing(8)

        gen_row = QHBoxLayout()
        self.btn_gen_3 = QPushButton("🎲 Sinh 3 Biến Thể AI (A · B · C) Song Song")
        self.btn_gen_3.setProperty("class", "btnPrimaryAction")
        self.btn_gen_3.setMinimumHeight(36)
        self.btn_gen_3.setStyleSheet("font-weight: bold;")
        self.btn_gen_3.clicked.connect(self.start_preview_variants)
        gen_row.addWidget(self.btn_gen_3, stretch=1)

        self.btn_stop = QPushButton("⏹ Dừng")
        self.btn_stop.setProperty("class", "btnDanger")
        self.btn_stop.setMinimumHeight(36)
        self.btn_stop.setMinimumWidth(86)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_worker)
        gen_row.addWidget(self.btn_stop)
        o_lay.addLayout(gen_row)

        # 3 Variant selector + audition cards (fixed widths -> zero jitter)
        var_row = QHBoxLayout()
        var_row.setSpacing(8)
        self.variant_group = QButtonGroup(self)
        self.variant_group.setExclusive(True)
        self.btn_sel_vars = []
        self.btn_play_vars = []
        for idx_v, tag in enumerate(("Mẫu A", "Mẫu B", "Mẫu C")):
            card = QFrame()
            card.setStyleSheet(f"QFrame {{ background: {t['accent_bg']}; border: 1px solid {t['accent_border']}; border-radius: 8px; }}")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 6, 8, 6)
            cl.setSpacing(5)
            b_sel = QPushButton(f"● Chọn {tag}")
            b_sel.setProperty("segmented", "true")
            b_sel.setCheckable(True)
            b_sel.setChecked(idx_v == 0)
            b_sel.setMinimumHeight(28)
            b_sel.setEnabled(False)
            b_sel.clicked.connect(lambda _chk=False, i=idx_v: self.select_variant(i))
            self.variant_group.addButton(b_sel, idx_v)
            cl.addWidget(b_sel)

            b_play = QPushButton(f"▶ Nghe {tag}")
            b_play.setProperty("class", "btnSecondary")
            b_play.setMinimumHeight(28)
            b_play.setEnabled(False)
            b_play.clicked.connect(lambda _chk=False, i=idx_v: self.toggle_play_variant(i))
            cl.addWidget(b_play)

            self.btn_sel_vars.append(b_sel)
            self.btn_play_vars.append(b_play)
            var_row.addWidget(card, stretch=1)
        o_lay.addLayout(var_row)

        name_row = QHBoxLayout()
        lbl_nm = QLabel("Tên Profile Mới:")
        lbl_nm.setMinimumWidth(100)
        lbl_nm.setStyleSheet("font-weight: 600; color: #94a3b8;")
        name_row.addWidget(lbl_nm)
        self.txt_new_name = QLineEdit()
        self.txt_new_name.setPlaceholderText("Ví dụ: ai_blv_nam_bac_01...")
        self.txt_new_name.setMinimumHeight(30)
        name_row.addWidget(self.txt_new_name, stretch=1)
        o_lay.addLayout(name_row)

        self.btn_save = QPushButton("💾 KHÓA && LƯU GIỌNG AI ĐỘC QUYỀN (.PT)")
        self.btn_save.setProperty("class", "btnPrimaryAction")
        self.btn_save.setMinimumHeight(38)
        self.btn_save.setStyleSheet("font-size: 13px; font-weight: bold;")
        self.btn_save.clicked.connect(self.start_save)
        o_lay.addWidget(self.btn_save)

        self.lbl_feedback = QLabel("Bấm '🎲 Sinh 3 Biến Thể AI' để nghe thử 3 giọng mới hoàn toàn rồi chọn lưu.")
        self.lbl_feedback.setFixedHeight(28)
        self.lbl_feedback.setStyleSheet("color: #64748b; font-weight: 600; font-size: 11px;")
        o_lay.addWidget(self.lbl_feedback)
        o_lay.addStretch()

        right_col.addWidget(out_box, 1)

        cols.addLayout(left_col, stretch=1)
        cols.addLayout(right_col, stretch=1)
        main_layout.addLayout(cols)

        # Initialize defaults cleanly
        self.on_lang_changed()
        self.apply_design_preset()

    def build_instruct_string(self) -> str:
        parts = [
            self.cb_gender.currentData() or "",
            self.cb_age.currentData() or "",
            self.cb_pitch.currentData() or "",
            self.cb_accent.currentData() or "",
            self.cb_style.currentData() or "",
        ]
        return sanitize_instruct_input(", ".join(p for p in parts if p))

    def _update_instruct_preview(self):
        inst = self.build_instruct_string()
        self.lbl_instruct_preview.setText(f"Instruct: {inst or '(auto)'}")

    def on_lang_changed(self):
        lang = self.cb_lang.currentData() or "vi"
        self.cb_accent.blockSignals(True)
        self.cb_accent.clear()
        for lbl, val in LANGUAGE_ACCENTS.get(lang, []):
            if val:
                self.cb_accent.addItem(lbl, val)
        self.cb_accent.addItem("Trung tính (Không ép vùng miền)", "")
        self.cb_accent.blockSignals(False)

        self.cb_calib_preset.blockSignals(True)
        self.cb_calib_preset.clear()
        presets = MIX_LANGUAGE_PRESETS.get(lang, MIX_LANGUAGE_PRESETS["vi"])
        for pname, ptxt in presets:
            self.cb_calib_preset.addItem(pname, ptxt)
        self.cb_calib_preset.blockSignals(False)
        if presets:
            self.txt_calib_text.setText(presets[0][1])
        self._update_instruct_preview()

    def on_calib_preset_changed(self):
        txt = self.cb_calib_preset.currentData() or ""
        if txt:
            self.txt_calib_text.setText(txt)

    def on_param_changed(self):
        self._update_instruct_preview()

    def apply_design_preset(self):
        pid = self.cb_preset.currentData() or ""
        preset = next((p for p in VOICE_DESIGN_PRESETS if p["id"] == pid), None)
        if not preset:
            return
        idx_l = self.cb_lang.findData(preset["lang"])
        if idx_l >= 0:
            self.cb_lang.setCurrentIndex(idx_l)
        for cb, key in (
            (self.cb_gender, "gender"),
            (self.cb_age, "age"),
            (self.cb_pitch, "pitch"),
            (self.cb_accent, "accent"),
            (self.cb_style, "style"),
        ):
            idx = cb.findData(preset.get(key, ""))
            if idx >= 0:
                cb.setCurrentIndex(idx)
        self.txt_new_name.setText(preset.get("name_hint", "ai_voice_custom"))
        self._update_instruct_preview()

    def show_feedback(self, msg, error=False):
        self.lbl_feedback.setText(_single_line_status(msg))
        self.lbl_feedback.setToolTip(msg or "")
        self.lbl_feedback.setStyleSheet(f"color: {'#f43f5e' if error else '#34d399'}; font-weight: bold; font-size: 11px;")
        if msg:
            self.log(f"[Voice Design] {msg}")

    def select_variant(self, idx: int):
        if 0 <= idx < len(self.variants):
            self.selected_idx = idx
            tag = chr(65 + idx)
            self.show_feedback(f"✓ Đang chọn Mẫu {tag} — bấm 'Khóa & Lưu' để xuất thành file .pt dùng mãi mãi.")

    def toggle_play_variant(self, idx: int):
        if idx >= len(self.variant_paths) or not os.path.exists(self.variant_paths[idx]):
            return
        import winsound
        tag = f"Mẫu {chr(65 + idx)}"
        if self.playing_idx == idx:
            winsound.PlaySound(None, winsound.SND_PURGE)
            self.playing_idx = -1
            self.btn_play_vars[idx].setText(f"▶ Nghe {tag}")
            return
        if self.playing_idx >= 0 and self.playing_idx < len(self.btn_play_vars):
            winsound.PlaySound(None, winsound.SND_PURGE)
            old_tag = f"Mẫu {chr(65 + self.playing_idx)}"
            self.btn_play_vars[self.playing_idx].setText(f"▶ Nghe {old_tag}")
        winsound.PlaySound(self.variant_paths[idx], winsound.SND_ASYNC | winsound.SND_FILENAME)
        self.playing_idx = idx
        self.btn_play_vars[idx].setText(f"⏹ Dừng {tag}")

    def start_preview_variants(self):
        client = self.get_client()
        if not client or not client.is_configured():
            self.show_feedback("❌ Vui lòng kết nối Google Colab GPU trước khi thiết kế giọng AI.", error=True)
            return
        calib_text = self.txt_calib_text.toPlainText().strip()
        if not calib_text:
            self.show_feedback("❌ Vui lòng nhập câu văn hiệu chuẩn.", error=True)
            return

        self.btn_gen_3.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_stop.setEnabled(True)
        for b_s, b_p in zip(self.btn_sel_vars, self.btn_play_vars):
            b_s.setEnabled(False)
            b_p.setEnabled(False)
        self.progress_func(20, "Voice Design: Đang sinh song song 3 biến thể A · B · C...")
        self.show_feedback("⏳ Đang sinh 3 biến thể giọng AI độc quyền song song trên GPU...")

        self.worker = VoiceDesignWorker(
            instruct=self.build_instruct_string(),
            calib_text=calib_text,
            target_lang=self.cb_lang.currentData() or "vi",
            speed=self.slider_speed.value() / 10.0,
            num_variants=3,
            num_step=32,
            studio_mastering=self.chk_studio_mastering.isChecked(),
            action="preview",
            colab_client=client,
        )
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.variants_finished.connect(self.on_variants_finished)
        self.worker.start()

    def on_worker_progress(self, percent, step, msg):
        self.progress_func(percent, f"[Voice Design] {step}: {msg}")
        self.log(f"[Voice Design] {step}: {msg}")

    def on_variants_finished(self, variants: list, error: str):
        self.btn_gen_3.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_func(0 if error else 100, "Voice Design: Lỗi" if error else "Đã sinh 3 biến thể A · B · C")

        if error or not variants:
            self.show_feedback(f"❌ Lỗi sinh giọng AI: {error or 'Không có dữ liệu'}", error=True)
            return

        self.variants = variants
        self.variant_paths = []
        self.selected_idx = 0
        self.playing_idx = -1
        prev_dir = os.path.join("user_data", "omnivoice", "previews")
        os.makedirs(prev_dir, exist_ok=True)
        ts = int(time.time())
        for i, (wav, sr) in enumerate(variants[:3]):
            tag = chr(65 + i)
            p_wav = os.path.join(prev_dir, f"preview_design_{tag}_{ts}.wav")
            sf.write(p_wav, wav, sr)
            self.variant_paths.append(p_wav)
            dur = len(wav) / float(sr or 24000)
            self.btn_sel_vars[i].setEnabled(True)
            self.btn_sel_vars[i].setText(f"● Mẫu {tag} ({dur:.1f}s)")
            self.btn_sel_vars[i].setChecked(i == 0)
            self.btn_play_vars[i].setEnabled(True)
            self.btn_play_vars[i].setText(f"▶ Nghe Mẫu {tag}")
        self.show_feedback("✅ Đã sinh xong 3 giọng AI độc quyền (A · B · C)! Nghe thử và chọn mẫu ưng ý nhất để lưu.")

    def start_save(self):
        new_name = self.txt_new_name.text().strip()
        if not new_name:
            self.show_feedback("❌ Vui lòng nhập Tên Profile Mới.", error=True)
            return
        client = self.get_client()
        if not client or not client.is_configured():
            self.show_feedback("❌ Vui lòng kết nối Google Colab GPU trước khi lưu.", error=True)
            return
        calib_text = self.txt_calib_text.toPlainText().strip()
        if not calib_text:
            self.show_feedback("❌ Vui lòng nhập câu văn hiệu chuẩn.", error=True)
            return

        sel_wav, sel_sr = (None, 24000)
        if 0 <= self.selected_idx < len(self.variants):
            sel_wav, sel_sr = self.variants[self.selected_idx]

        self.btn_gen_3.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_func(30, f"Voice Design: Đang khóa profile '{new_name}'...")
        self.show_feedback(f"⏳ Đang trích xuất & khóa giọng AI độc quyền '{new_name}'...")

        self.worker = VoiceDesignWorker(
            instruct=self.build_instruct_string(),
            calib_text=calib_text,
            target_lang=self.cb_lang.currentData() or "vi",
            speed=self.slider_speed.value() / 10.0,
            num_step=32,
            studio_mastering=self.chk_studio_mastering.isChecked(),
            new_voice_name=new_name,
            action="save",
            colab_client=client,
            selected_waveform=sel_wav,
            selected_sr=sel_sr,
        )
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.finished.connect(self.on_save_finished)
        self.worker.start()

    def on_save_finished(self, voice_name: str, error: str):
        self.btn_gen_3.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_func(0 if error else 100, "Voice Design: Lỗi lưu" if error else f"Đã lưu '{voice_name}'")

        if error:
            self.show_feedback(f"❌ Lỗi lưu giọng AI: {error}", error=True)
        else:
            self.show_feedback(f"✅ Đã lưu giọng AI độc quyền '{voice_name}'! Sẵn sàng dùng ở mọi Workflow.")
            self.voice_profile_saved.emit(voice_name)

    def stop_worker(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.terminate()
            self.worker.wait()
            self.btn_gen_3.setEnabled(True)
            self.btn_save.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.progress_func(0, "Đã dừng")
            self.show_feedback("⏹ Đã dừng tác vụ bởi người dùng.")


# GLOBAL CREATE VOICE DIALOG (USING SHARED COLAB GPU)
# ==============================================================================

class CreateVoiceDialog(QDialog):
    voice_created_signal = Signal(str)

    def __init__(self, parent=None, default_url="", existing_client=None):
        super().__init__(parent)
        self.main_window = parent
        self.default_url = default_url.strip() if default_url else ""
        self.colab_client = existing_client if (existing_client and existing_client.is_configured()) else ColabClient(self.default_url)
        self.voice_worker = None
        self.prepare_worker = None
        self.prepared_audio_path = None
        self.is_playing_clean = False
        self._centered_once = False
        self._log_count = 0
        self._wheel_guard = _DialogWheelGuard(self)

        self.setWindowTitle("🧬 Trình Tạo Profile Giọng Mẫu · G-OmniVoice Studio (VN · EN)")
        self.resize(1320, 820)
        self.setMinimumSize(1040, 700)
        self.init_ui()
        self._install_wheel_guards()
        self.center_on_screen()
        self._centered_once = True

        # Auto-connect if URL is present
        if self.colab_client.is_configured():
            self.set_badge_status("connected", "Cloud GPU")
        elif self.default_url:
            self.connect_colab(silent=True)

    def _install_wheel_guards(self):
        for w in self.findChildren(QComboBox):
            w.installEventFilter(self._wheel_guard)
        for w in self.findChildren(QSlider):
            w.installEventFilter(self._wheel_guard)

    def center_on_screen(self):
        screen = None
        if self.parent() and hasattr(self.parent(), 'screen'):
            screen = self.parent().screen()
        if not screen:
            screen = QGuiApplication.primaryScreen()
        
        if screen:
            avail = screen.availableGeometry()
            dialog_w = min(self.width(), avail.width() - 40)
            dialog_h = min(self.height(), avail.height() - 40)
            self.resize(dialog_w, dialog_h)
            
            x = avail.x() + max(0, (avail.width() - dialog_w) // 2)
            y = avail.y() + max(0, (avail.height() - dialog_h) // 2)
            self.move(x, y)

    def paintEvent(self, event):
        painter = QPainter(self)
        paint_aurora_backdrop(self, painter)
        painter.end()

    def switch_subtab(self, index: int):
        self.subtabs.setCurrentIndex(index)
        self._sync_subtab_buttons(index)

    def _sync_subtab_buttons(self, index: int):
        if hasattr(self, "btn_subtab_std"):
            self.btn_subtab_std.setChecked(index == 0)
        if hasattr(self, "btn_subtab_cross"):
            self.btn_subtab_cross.setChecked(index == 1)
        if hasattr(self, "btn_subtab_mix"):
            self.btn_subtab_mix.setChecked(index == 2)
        if hasattr(self, "btn_subtab_design"):
            self.btn_subtab_design.setChecked(index == 3)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_centered_once", False):
            self.center_on_screen()
            self._centered_once = True

    def _ensure_hf_token_before_copy(self, platform_name: str):
        auto_inject = get_auto_inject_hf_token()
        tok = get_saved_hf_token()
        if not auto_inject:
            return (True, False, "")
        if tok:
            return (True, True, mask_hf_token(tok))

        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Warning)
        msg_box.setWindowTitle("🔑 Chưa Cài Hugging Face Access Key")
        msg_box.setText(
            f"Bạn chưa thiết lập <b>Hugging Face Access Key</b> để tải model G-OmniVoice trên {platform_name}.\n\n"
            "Chỉ cần dán Key 1 lần trong Cài Đặt — các lần sau hệ thống tự nhúng sẵn."
        )
        btn_open_cfg = msg_box.addButton("⚙️ Mở Cài Đặt nhập Key", QMessageBox.AcceptRole)
        btn_copy_plain = msg_box.addButton("📋 Copy không kèm Key", QMessageBox.DestructiveRole)
        msg_box.addButton("Hủy", QMessageBox.RejectRole)
        msg_box.exec()

        clicked = msg_box.clickedButton()
        if clicked == btn_open_cfg:
            if self.main_window and hasattr(self.main_window, "show_settings"):
                self.main_window.show_settings(silent_confirm=True)
            new_tok = get_saved_hf_token()
            new_auto = get_auto_inject_hf_token()
            if new_tok:
                return (True, new_auto, mask_hf_token(new_tok) if new_auto else "")
            return (False, False, "")
        if clicked == btn_copy_plain:
            return (True, False, "")
        return (False, False, "")

    def quick_copy_colab_code(self):
        proceed, include_tok, masked = self._ensure_hf_token_before_copy("Google Colab")
        if not proceed:
            return
        script_code = load_colab_run_script(include_token=include_tok) or COLAB_RUN_SCRIPT
        batch_val = get_colab_batch_size()
        clipboard = QApplication.clipboard()
        clipboard.setText(script_code.strip())
        if hasattr(self, 'btn_colab_copy'):
            self.btn_colab_copy.setText('✅ Đã Copy Colab!')
            self.btn_colab_copy.setStyleSheet('background: #059669; color: #ffffff; font-weight: bold;')
            QTimer.singleShot(2500, self._restore_copy_button)
        tok_note = f"Đã nhúng HF Key ({masked})" if (include_tok and masked) else "Không nhúng HF Key"
        self.log(f'📋 [CLIPBOARD] Đã sao chép mã nguồn Google Colab (Batch {batch_val} · {tok_note}) vào bộ nhớ tạm!')

    def _restore_copy_button(self):
        if hasattr(self, 'btn_colab_copy'):
            self.btn_colab_copy.setText('📋 Copy Colab')
            self.btn_colab_copy.setStyleSheet('')

    def quick_copy_kaggle_code(self):
        proceed, include_tok, masked = self._ensure_hf_token_before_copy("Kaggle")
        if not proceed:
            return
        script_code = load_kaggle_run_script(include_token=include_tok) or KAGGLE_RUN_SCRIPT
        batch_val = get_colab_batch_size()
        clipboard = QApplication.clipboard()
        clipboard.setText(script_code.strip())
        if hasattr(self, 'btn_kaggle_copy'):
            self.btn_kaggle_copy.setText('✅ Đã Copy Kaggle!')
            self.btn_kaggle_copy.setStyleSheet('background: #059669; color: #ffffff; font-weight: bold;')
            QTimer.singleShot(2500, self._restore_kaggle_copy_button)
        tok_note = f"Đã nhúng HF Key ({masked})" if (include_tok and masked) else "Không nhúng HF Key"
        self.log(f'📋 [CLIPBOARD] Đã sao chép mã nguồn Kaggle Dual-GPU (T4 x2 · Batch {batch_val} · {tok_note}) vào bộ nhớ tạm!')

    def _restore_kaggle_copy_button(self):
        if hasattr(self, 'btn_kaggle_copy'):
            self.btn_kaggle_copy.setText('📋 Copy Kaggle')
            self.btn_kaggle_copy.setStyleSheet('')

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.setContentsMargins(12, 8, 12, 8)

        t = get_theme_tokens()
        # Compact Header Title + Inline Hint (saves vertical space, zero crowding)
        top_row = QHBoxLayout()
        top_row.setSpacing(10)
        header_lbl = QLabel(f"🧬 TẠO PROFILE GIỌNG MẪU · <span style='color: {t['purple_text']};'>G-OMNIVOICE GPU</span>")
        header_lbl.setStyleSheet(f"font-size: 15px; font-weight: 800; color: {t['accent_text']}; letter-spacing: 0.4px;")
        top_row.addWidget(header_lbl)
        desc_lbl = QLabel("Trích xuất vector (.pt) dùng chung cho toàn bộ Workflow · Hỗ trợ 100% Voice Design AI độc quyền")
        desc_lbl.setStyleSheet(f"color: {t['text_muted']}; font-size: 11px;")
        top_row.addWidget(desc_lbl)
        top_row.addStretch()
        layout.addLayout(top_row)

        # Compact Colab Connection Strip
        colab_box = QGroupBox("☁️ Kết nối Google Colab / Kaggle GPU")
        colab_box_layout = QVBoxLayout(colab_box)
        colab_box_layout.setContentsMargins(10, 4, 10, 6)
        colab_box_layout.setSpacing(4)

        colab_row = QHBoxLayout()
        colab_row.setSpacing(6)
        lbl_url = QLabel("Cloud URL:")
        lbl_url.setStyleSheet("font-weight: bold; font-size: 12px;")
        colab_row.addWidget(lbl_url)

        self.txt_colab_url = QLineEdit()
        self.txt_colab_url.setPlaceholderText("Dán link Cloudflare / Serveo / Localhost.run từ Colab...")
        self.txt_colab_url.setText(self.default_url)
        self.txt_colab_url.setMinimumHeight(30)
        colab_row.addWidget(self.txt_colab_url, stretch=1)

        self.btn_connect = QPushButton("🔗 Kết nối")
        self.btn_connect.setProperty("class", "btnConnect")
        self.btn_connect.setMinimumHeight(30)
        self.btn_connect.setMinimumWidth(92)
        self.btn_connect.clicked.connect(lambda: self.connect_colab(silent=False))
        colab_row.addWidget(self.btn_connect)

        self.btn_colab_copy = QPushButton("📋 Copy Colab")
        self.btn_colab_copy.setProperty("class", "btnSecondary")
        self.btn_colab_copy.setMinimumHeight(30)
        self.btn_colab_copy.setMinimumWidth(116)
        self.btn_colab_copy.setToolTip(f"Sao chép nhanh toàn bộ mã nguồn Google Colab (Batch {get_colab_batch_size()}) vào bộ nhớ tạm")
        self.btn_colab_copy.clicked.connect(self.quick_copy_colab_code)
        colab_row.addWidget(self.btn_colab_copy)

        self.btn_kaggle_copy = QPushButton("📋 Copy Kaggle")
        self.btn_kaggle_copy.setProperty("class", "btnSecondary")
        self.btn_kaggle_copy.setMinimumHeight(30)
        self.btn_kaggle_copy.setMinimumWidth(118)
        self.btn_kaggle_copy.setToolTip(f"Sao chép nhanh toàn bộ mã nguồn Kaggle Dual-GPU (T4 x2 · 2x GPU Song Song · Batch {get_colab_batch_size()}) vào bộ nhớ tạm")
        self.btn_kaggle_copy.clicked.connect(self.quick_copy_kaggle_code)
        colab_row.addWidget(self.btn_kaggle_copy)

        self.lbl_badge = QLabel("● Chưa kết nối Colab")
        self.lbl_badge.setStyleSheet(get_status_badge_stylesheet("disconnected"))
        colab_row.addWidget(self.lbl_badge)
        colab_box_layout.addLayout(colab_row)
        apply_elevated_shadow(colab_box, blur_radius=24, offset_y=4, alpha=145)
        layout.addWidget(colab_box)

        # 3D Liquid Glass Pill Tab Navigation Dock (4 Tabs: Std, Cross-lingual, Mix Voice, Voice Design AI)
        nav_dock = QFrame()
        nav_dock.setObjectName("tabNavDock")
        apply_elevated_shadow(nav_dock, blur_radius=24, offset_y=4, alpha=145)
        nav_layout = QHBoxLayout(nav_dock)
        nav_layout.setContentsMargins(8, 5, 10, 5)
        nav_layout.setSpacing(8)

        self.btn_subtab_std = QPushButton("🎙️ Tạo Voice Chuẩn")
        self.btn_subtab_std.setProperty("class", "tabNavBtn")
        self.btn_subtab_std.setCheckable(True)
        self.btn_subtab_std.setChecked(True)
        self.btn_subtab_std.setCursor(Qt.PointingHandCursor)
        self.btn_subtab_std.clicked.connect(lambda: self.switch_subtab(0))

        self.btn_subtab_cross = QPushButton("🌐 Cross-lingual")
        self.btn_subtab_cross.setProperty("class", "tabNavBtn")
        self.btn_subtab_cross.setCheckable(True)
        self.btn_subtab_cross.setCursor(Qt.PointingHandCursor)
        self.btn_subtab_cross.clicked.connect(lambda: self.switch_subtab(1))

        self.btn_subtab_mix = QPushButton("🎛️ Mix Voice")
        self.btn_subtab_mix.setProperty("class", "tabNavBtn")
        self.btn_subtab_mix.setCheckable(True)
        self.btn_subtab_mix.setCursor(Qt.PointingHandCursor)
        self.btn_subtab_mix.clicked.connect(lambda: self.switch_subtab(2))

        self.btn_subtab_design = QPushButton("✨ Thiết Kế Giọng AI")
        self.btn_subtab_design.setProperty("class", "tabNavBtn")
        self.btn_subtab_design.setCheckable(True)
        self.btn_subtab_design.setCursor(Qt.PointingHandCursor)
        self.btn_subtab_design.setToolTip("Tạo giọng AI độc quyền 100% từ mô tả (0% liên quan giọng gốc) — sinh 3 mẫu A/B/C để chọn")
        self.btn_subtab_design.clicked.connect(lambda: self.switch_subtab(3))

        nav_layout.addWidget(self.btn_subtab_std)
        nav_layout.addWidget(self.btn_subtab_cross)
        nav_layout.addWidget(self.btn_subtab_mix)
        nav_layout.addWidget(self.btn_subtab_design)
        nav_layout.addStretch()

        t_nav = get_theme_tokens()
        lbl_studio_tag = QLabel("<b>VOICE LAB:</b> 24kHz PT VECTOR")
        lbl_studio_tag.setStyleSheet(f"""
            QLabel {{
                color: {t_nav['accent_text']};
                font-size: 11px;
                font-weight: 800;
                background-color: {t_nav['accent_bg']};
                border: 1px solid {t_nav['accent_border']};
                border-radius: 7px;
                padding: 4px 10px;
            }}
        """)
        nav_layout.addWidget(lbl_studio_tag)
        layout.addWidget(nav_dock)

        # Sub-tabs container (hidden tabBar, controlled by 3D Liquid Glass Pill Dock)
        self.subtabs = QTabWidget()
        self.subtabs.tabBar().hide()
        self.subtabs.currentChanged.connect(self._sync_subtab_buttons)

        # Sub-tab 1: Standard Voice (Smart AI Alignment & Precision Trimmer)
        tab_std = QWidget()
        tab_std_layout = QVBoxLayout(tab_std)
        tab_std_layout.setContentsMargins(8, 8, 8, 8)
        tab_std_layout.setSpacing(8)

        # 2-Column Balanced Dashboard Layout (Spacious Studio Layout)
        cols_layout = QHBoxLayout()
        cols_layout.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(8)

        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        # =====================================================================
        # --- LEFT COLUMN: DỮ LIỆU ĐẦU VÀO (1. Audio Mẫu + 2. Lời thoại Ref Text) ---
        # =====================================================================
        # 1. Source Audio Information
        voice_box = QGroupBox("1. Thông tin âm thanh mẫu cần trích xuất")
        voice_box_layout = QVBoxLayout(voice_box)
        voice_box_layout.setContentsMargins(14, 16, 14, 12)
        voice_box_layout.setSpacing(8)

        # Audio File Row
        audio_row = QHBoxLayout()
        lbl_audio = QLabel("File âm thanh:")
        lbl_audio.setMinimumWidth(85)
        lbl_audio.setStyleSheet("font-weight: 600; color: #94a3b8;")
        audio_row.addWidget(lbl_audio)

        self.txt_ref_audio = QLineEdit()
        self.txt_ref_audio.setPlaceholderText("Chọn file âm thanh mẫu (.wav, .mp3, .m4a, .flac)...")
        self.txt_ref_audio.setMinimumHeight(32)
        audio_row.addWidget(self.txt_ref_audio, stretch=1)

        btn_browse = QPushButton("📁 Browse...")
        btn_browse.setProperty("class", "btnSecondary")
        btn_browse.setMinimumHeight(32)
        btn_browse.clicked.connect(self.browse_audio)
        audio_row.addWidget(btn_browse)
        voice_box_layout.addLayout(audio_row)

        # Audio info label row
        info_row = QHBoxLayout()
        info_row.addSpacing(90)
        self.lbl_audio_info = QLabel("Chưa chọn file âm thanh")
        self.lbl_audio_info.setStyleSheet("color: #64748b; font-size: 11px;")
        info_row.addWidget(self.lbl_audio_info, stretch=1)
        voice_box_layout.addLayout(info_row)

        # Voice Name Row
        name_row = QHBoxLayout()
        lbl_name = QLabel("Tên Voice:")
        lbl_name.setMinimumWidth(85)
        lbl_name.setStyleSheet("font-weight: 600; color: #94a3b8;")
        name_row.addWidget(lbl_name)

        self.txt_voice_name = QLineEdit()
        self.txt_voice_name.setPlaceholderText("Ví dụ: voice_mc_nam, giong_ke_chuyen_truyen...")
        self.txt_voice_name.setMinimumHeight(32)
        name_row.addWidget(self.txt_voice_name, stretch=1)
        voice_box_layout.addLayout(name_row)
        left_col.addWidget(voice_box)

        # 2. Reference Text Box (Placed directly below Audio for intuitive workflow)
        text_box = QGroupBox("2. Lời thoại file mẫu (Ref Text - Tự động đồng bộ với audio đã gọt)")
        text_box_layout = QVBoxLayout(text_box)
        text_box_layout.setContentsMargins(14, 12, 14, 10)
        text_box_layout.setSpacing(6)

        self.txt_ref_text = QTextEdit()
        self.txt_ref_text.setPlaceholderText("Văn bản tương ứng với file âm thanh (AI sẽ tự động điền chuẩn xác khi bấm nút AI ở bên phải, bạn cũng có thể chỉnh sửa tự do)...")
        self.txt_ref_text.setMinimumHeight(70)
        self.txt_ref_text.setMaximumHeight(90)
        text_box_layout.addWidget(self.txt_ref_text)
        left_col.addWidget(text_box)
        left_col.addStretch()

        # =====================================================================
        # --- RIGHT COLUMN: TINH CHỈNH AI & PHONG CÁCH (3. Smart AI + 4. Emotion) ---
        # =====================================================================
        # 3. Smart AI Precision Alignment Box (Using && to prevent Qt accelerator hiding '&')
        smart_box = QGroupBox("3. ⚡ AI Cân Chỉnh Âm Học && Khớp Lời Thoại (Smart Alignment)")
        smart_box_layout = QVBoxLayout(smart_box)
        smart_box_layout.setContentsMargins(14, 12, 14, 10)
        smart_box_layout.setSpacing(8)

        smart_btn_row = QHBoxLayout()
        self.btn_smart_prep = QPushButton("⚡ AI Tự Động Khớp Lời && Cắt Gọt Chuẩn")
        self.btn_smart_prep.setProperty("class", "btnPrimaryAction")
        self.btn_smart_prep.setMinimumHeight(34)
        self.btn_smart_prep.setToolTip("Whisper AI sẽ tự nhận diện đúng 100% lời nói và tự động gọt bỏ đoạn ngắt cụt/dở dang ở cuối file")
        self.btn_smart_prep.clicked.connect(self.start_smart_prepare)
        smart_btn_row.addWidget(self.btn_smart_prep)

        self.btn_play_clean = QPushButton("▶ Nghe Thử Âm")
        self.btn_play_clean.setProperty("class", "btnSecondary")
        self.btn_play_clean.setMinimumHeight(34)
        self.btn_play_clean.setMinimumWidth(148)
        self.btn_play_clean.setEnabled(False)
        self.btn_play_clean.clicked.connect(self.toggle_play_clean)
        smart_btn_row.addWidget(self.btn_play_clean)

        smart_btn_row.addStretch()
        smart_box_layout.addLayout(smart_btn_row)

        # Options checkboxes arranged in a clean, spacious 2x2 Grid (Using global 36x19 Liquid Glass Pill Switch)
        grid_opts = QGridLayout()
        grid_opts.setVerticalSpacing(8)
        grid_opts.setHorizontalSpacing(16)

        self.chk_auto_trim_head = QCheckBox("Gọt dở dang đầu (Head Trim)")
        self.chk_auto_trim_head.setChecked(True)
        self.chk_auto_trim_head.setMinimumHeight(24)
        self.chk_auto_trim_head.setToolTip("Tự động nhận diện và gọt bỏ các mảnh từ cụt tàn dư của câu trước hoặc khoảng lặng/tạp âm ở đầu file khi cắt audio ở giữa câu")
        grid_opts.addWidget(self.chk_auto_trim_head, 0, 0)

        self.chk_auto_trim_tail = QCheckBox("Gọt dở dang cuối (Tail Trim)")
        self.chk_auto_trim_tail.setChecked(True)
        self.chk_auto_trim_tail.setMinimumHeight(24)
        self.chk_auto_trim_tail.setToolTip("Tự động cắt gọt đúng tại điểm kết thúc từ hoàn chỉnh cuối cùng, loại bỏ âm giật cụt đuôi")
        grid_opts.addWidget(self.chk_auto_trim_tail, 0, 1)

        # Alias for backward compatibility
        self.chk_auto_trim = self.chk_auto_trim_tail

        self.chk_studio_mastering = QCheckBox("🌟 AI Vocal Mastering")
        self.chk_studio_mastering.setChecked(True)
        self.chk_studio_mastering.setMinimumHeight(24)
        self.chk_studio_mastering.setToolTip("Áp dụng chuỗi lọc âm chuẩn phòng thu: khử rumble, tăng độ ấm lồng ngực 150Hz, lọc méo tiếng 450Hz, tăng độ sáng trong 3.3kHz & lụa 10.5kHz")
        grid_opts.addWidget(self.chk_studio_mastering, 1, 0)

        self.chk_normalize_rms = QCheckBox("Chuẩn hóa RMS (-19 LUFS)")
        self.chk_normalize_rms.setChecked(True)
        self.chk_normalize_rms.setMinimumHeight(24)
        grid_opts.addWidget(self.chk_normalize_rms, 1, 1)

        self.chk_separate_vocals = QCheckBox("🎵 Tách nhạc nền (AI Demucs)")
        self.chk_separate_vocals.setChecked(True)
        self.chk_separate_vocals.setMinimumHeight(24)
        self.chk_separate_vocals.setToolTip(
            "Tự động tách nhạc nền & tạp âm khỏi giọng nói gốc bằng AI Demucs (htdemucs) trước khi trích xuất đặc trưng giọng."
        )
        grid_opts.addWidget(self.chk_separate_vocals, 2, 0, 1, 2)

        smart_box_layout.addLayout(grid_opts)
        smart_box_layout.addSpacing(4)

        # Status badge with beautiful card styling
        t_st = get_theme_tokens()
        self.lbl_smart_status = QLabel("💡 Gợi ý: Bấm '⚡ AI Tự Động Khớp Lời & Cắt Gọt Chuẩn' để Whisper nhận diện đúng 100% lời nói và loại bỏ đoạn cụt dở dang ở cả 2 đầu.")
        self.lbl_smart_status.setWordWrap(True)
        self.lbl_smart_status.setMinimumHeight(34)
        self.lbl_smart_status.setStyleSheet(f"""
            QLabel {{
                color: {t_st['accent_text']};
                font-size: 11px;
                background-color: {t_st['accent_bg']};
                border-left: 3px solid {t_st['accent_bright']};
                border-radius: 6px;
                padding: 5px 10px;
            }}
        """)
        smart_box_layout.addWidget(self.lbl_smart_status)
        right_col.addWidget(smart_box)

        # 4. Emotional Prosody & Soul Archetype Box
        emotion_box = QGroupBox("4. 🎭 Phong cách Biểu cảm (Emotional Prosody)")
        emotion_box_layout = QVBoxLayout(emotion_box)
        emotion_box_layout.setContentsMargins(14, 12, 14, 10)
        emotion_box_layout.setSpacing(8)

        emo_row = QHBoxLayout()
        lbl_emo = QLabel("Phong cách:")
        lbl_emo.setMinimumWidth(85)
        lbl_emo.setStyleSheet("font-weight: 600; color: #94a3b8;")
        emo_row.addWidget(lbl_emo)

        self.cb_emotion_style = QComboBox()
        self.cb_emotion_style.addItem("🌿 Giọng Thuần khiết — Khuyên dùng (Pure Reference)", "pure")
        self.cb_emotion_style.addItem("✨ Truyền cảm & Tự nhiên (Storytelling)", "storytelling")
        self.cb_emotion_style.addItem("🎙️ MC / Phát thanh viên (Broadcast MC)", "broadcast_mc")
        self.cb_emotion_style.addItem("☕ Podcast Trầm ấm (Warm Podcast)", "podcast_warm")
        self.cb_emotion_style.addItem("🔥 Hào hứng & Năng lượng (Inspiring)", "inspiring")
        self.cb_emotion_style.addItem("🌙 Thì thầm Tâm tình (Whisper / ASMR)", "whisper")
        self.cb_emotion_style.setMinimumHeight(32)
        self.cb_emotion_style.setToolTip("Chọn phong cách cảm xúc chủ đạo để AI truyền hồn và nhịp thở vào câu đọc")
        emo_row.addWidget(self.cb_emotion_style, stretch=1)
        emotion_box_layout.addLayout(emo_row)

        t_em = get_theme_tokens()
        self.lbl_emotion_hint = QLabel("💡 <i>Tự động truyền cảm xúc & nhịp thở vào Profile giọng của mọi Workflow.</i>")
        self.lbl_emotion_hint.setWordWrap(True)
        self.lbl_emotion_hint.setMinimumHeight(26)
        self.lbl_emotion_hint.setStyleSheet(f"""
            QLabel {{
                color: {t_em['purple_text']};
                font-size: 11px;
                background-color: {t_em['purple_bg']};
                border-left: 3px solid {t_em['purple_text']};
                border-radius: 6px;
                padding: 5px 10px;
            }}
        """)
        emotion_box_layout.addWidget(self.lbl_emotion_hint)
        right_col.addWidget(emotion_box)
        right_col.addStretch()

        # Add both columns to columns layout
        cols_layout.addLayout(left_col, stretch=1)
        cols_layout.addLayout(right_col, stretch=1)
        tab_std_layout.addLayout(cols_layout)

        # Standard Actions
        std_btn_row = QHBoxLayout()
        self.btn_create = QPushButton("✨ Bắt đầu tạo Voice Profile (Colab GPU)")
        self.btn_create.setProperty("class", "btnPrimaryAction")
        self.btn_create.setMinimumHeight(38)
        self.btn_create.setStyleSheet("font-size: 13px; font-weight: bold;")
        self.btn_create.clicked.connect(self.start_create_voice)
        std_btn_row.addWidget(self.btn_create, stretch=1)

        self.btn_stop = QPushButton("⏹️ Dừng")
        self.btn_stop.setProperty("class", "btnDanger")
        self.btn_stop.setMinimumHeight(38)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_create_voice)
        std_btn_row.addWidget(self.btn_stop)
        tab_std_layout.addLayout(std_btn_row)

        # Sub-tab 1 ScrollArea wrapper (foolproof insurance for any screen scaling)
        scroll_std = QScrollArea()
        scroll_std.setWidgetResizable(True)
        scroll_std.setFrameShape(QFrame.NoFrame)
        scroll_std.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_std.setWidget(tab_std)
        self.subtabs.addTab(scroll_std, "🎙️ Tạo Voice Chuẩn")

        # Sub-tab 2: Cross-lingual Voice Cloning
        self.cross_widget = CrossLingualVoiceWidget(
            colab_client_getter=lambda: self.colab_client,
            log_func=self.log,
            progress_func=self.set_unified_progress,
            parent=self
        )
        self.cross_widget.voice_profile_saved.connect(self.on_dialog_cross_saved)
        scroll_cross = QScrollArea()
        scroll_cross.setWidgetResizable(True)
        scroll_cross.setFrameShape(QFrame.NoFrame)
        scroll_cross.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_cross.setWidget(self.cross_widget)
        self.subtabs.addTab(scroll_cross, "🌐 Cross-lingual")

        # Sub-tab 3: Mix Voice (Neural Re-Synthesis & Fusion Studio)
        self.mix_widget = MixVoiceWidget(
            colab_client_getter=lambda: self.colab_client,
            log_func=self.log,
            progress_func=self.set_unified_progress,
            parent=self
        )
        self.mix_widget.voice_profile_saved.connect(self.on_dialog_mix_saved)
        scroll_mix = QScrollArea()
        scroll_mix.setWidgetResizable(True)
        scroll_mix.setFrameShape(QFrame.NoFrame)
        scroll_mix.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_mix.setWidget(self.mix_widget)
        self.subtabs.addTab(scroll_mix, "🎛️ Mix Voice")

        # Sub-tab 4: Voice Design AI (100% Độc Quyền — 0% Giọng Gốc)
        self.design_widget = VoiceDesignWidget(
            colab_client_getter=lambda: self.colab_client,
            log_func=self.log,
            progress_func=self.set_unified_progress,
            parent=self
        )
        self.design_widget.voice_profile_saved.connect(self.on_dialog_design_saved)
        scroll_design = QScrollArea()
        scroll_design.setWidgetResizable(True)
        scroll_design.setFrameShape(QFrame.NoFrame)
        scroll_design.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_design.setWidget(self.design_widget)
        self.subtabs.addTab(scroll_design, "✨ Thiết Kế Giọng AI")

        self.subtabs.setMinimumHeight(440)
        layout.addWidget(self.subtabs, stretch=1)

        # Collapsible Log Drawer (hidden by default so all 4 tabs stay spacious & uncrushed)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setPlaceholderText("Nhật ký chi tiết xử lý giọng...")
        self.txt_log.setFixedHeight(120)
        self.txt_log.hide()
        layout.addWidget(self.txt_log)

        # Unified Bottom Bar: Progress + 1-line Status + Collapsible Log Toggle + Close
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.setFixedHeight(20)
        bottom_row.addWidget(self.progress_bar)

        self.lbl_bottom_status = QLabel("Sẵn sàng · Chọn tab phía trên để tạo hoặc thiết kế giọng AI")
        self.lbl_bottom_status.setStyleSheet(f"color: {t['text_muted']}; font-size: 11px;")
        bottom_row.addWidget(self.lbl_bottom_status, stretch=1)

        self.btn_toggle_log = QPushButton("📋 Log (0) ▴")
        self.btn_toggle_log.setProperty("class", "btnSecondary")
        self.btn_toggle_log.setCheckable(True)
        self.btn_toggle_log.setMinimumHeight(30)
        self.btn_toggle_log.setMinimumWidth(104)
        self.btn_toggle_log.clicked.connect(self.toggle_log_drawer)
        bottom_row.addWidget(self.btn_toggle_log)

        btn_close = QPushButton("Đóng Hộp Thoại")
        btn_close.setProperty("class", "btnSecondary")
        btn_close.setMinimumHeight(30)
        btn_close.setMinimumWidth(116)
        btn_close.clicked.connect(self.close)
        bottom_row.addWidget(btn_close)
        layout.addLayout(bottom_row)

    def toggle_log_drawer(self):
        show = self.btn_toggle_log.isChecked()
        self.txt_log.setVisible(show)
        arrow = "▾" if show else "▴"
        self.btn_toggle_log.setText(f"📋 Log ({self._log_count}) {arrow}")

    def set_unified_progress(self, percent: int, status_text: str = ""):
        try:
            self.progress_bar.setValue(max(0, min(100, int(percent))))
        except Exception:
            pass
        if status_text and hasattr(self, "lbl_bottom_status"):
            self.lbl_bottom_status.setText(_single_line_status(status_text, 95))

    def on_dialog_design_saved(self, voice_name):
        self.log(f"Profile Voice Design AI độc quyền '{voice_name}' đã được lưu thành công!")
        if self.main_window and hasattr(self.main_window, 'refresh_all_workflows_voices'):
            self.main_window.refresh_all_workflows_voices(newly_created_voice=voice_name)
        if hasattr(self, 'cross_widget'):
            self.cross_widget.refresh_source_voices(newly_created_voice=voice_name)
        if hasattr(self, 'mix_widget'):
            self.mix_widget.refresh_source_voices(newly_created_voice=voice_name)
        self.voice_created_signal.emit(voice_name)

    def on_dialog_cross_saved(self, voice_name):
        self.log(f"Profile đa ngữ '{voice_name}' đã được lưu thành công!")
        if self.main_window and hasattr(self.main_window, 'refresh_all_workflows_voices'):
            self.main_window.refresh_all_workflows_voices(newly_created_voice=voice_name)
        if hasattr(self, 'mix_widget'):
            self.mix_widget.refresh_source_voices(newly_created_voice=voice_name)

    def on_dialog_mix_saved(self, voice_name):
        self.log(f"Profile Mix Voice '{voice_name}' đã được lưu thành công!")
        if self.main_window and hasattr(self.main_window, 'refresh_all_workflows_voices'):
            self.main_window.refresh_all_workflows_voices(newly_created_voice=voice_name)
        if hasattr(self, 'cross_widget'):
            self.cross_widget.refresh_source_voices(newly_created_voice=voice_name)
        if hasattr(self, 'mix_widget'):
            self.mix_widget.refresh_source_voices(newly_created_voice=voice_name)
        self.voice_created_signal.emit(voice_name)

    def log(self, msg):
        self._log_count = getattr(self, "_log_count", 0) + 1
        self.txt_log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        if hasattr(self, "btn_toggle_log"):
            arrow = "▾" if self.btn_toggle_log.isChecked() else "▴"
            self.btn_toggle_log.setText(f"📋 Log ({self._log_count}) {arrow}")

    def set_badge_status(self, status, detail=""):
        if status == "connected":
            gpu_str = f" · {detail}" if detail else ""
            self.lbl_badge.setText(f"● Đã kết nối · GPU sẵn sàng{gpu_str}")
            self.lbl_badge.setStyleSheet(get_status_badge_stylesheet("connected"))
        elif status == "connecting":
            self.lbl_badge.setText("● Đang kết nối...")
            self.lbl_badge.setStyleSheet(get_status_badge_stylesheet("connecting"))
        elif status == "error":
            err_msg = f": {detail}" if detail else ""
            self.lbl_badge.setText(f"● Lỗi kết nối{err_msg}")
            self.lbl_badge.setStyleSheet(get_status_badge_stylesheet("error"))
        else:
            self.lbl_badge.setText("● Chưa kết nối Colab")
            self.lbl_badge.setStyleSheet(get_status_badge_stylesheet("disconnected"))

    def connect_colab(self, silent=False):
        url = self.txt_colab_url.text().strip()
        if not url:
            if not silent:
                QMessageBox.warning(self, "Thông báo", "Vui lòng dán link Cloudflare Colab!")
            return

        self.set_badge_status("connecting")
        self.btn_connect.setEnabled(False)
        self.log(f"Đang kiểm tra kết nối tới: {url}")
        self.colab_client.set_base_url(url)

        self.conn_worker = ColabPingWorker(self.colab_client)
        self.conn_worker.finished.connect(lambda ok, info, err: self.on_connection_tested(ok, info, err, silent))
        self.conn_worker.start()

    def on_connection_tested(self, is_ok, info, error_msg, silent):
        self.btn_connect.setEnabled(True)
        if is_ok:
            gpu_name = info.get("gpu", "Cloud GPU") if isinstance(info, dict) else "Cloud GPU"
            self.set_badge_status("connected", gpu_name)
            self.log(f"Kết nối Colab GPU thành công! GPU: {gpu_name}")
            if not silent:
                QMessageBox.information(self, "Thành công", f"Kết nối Colab thành công!\nPhần cứng: {gpu_name}")
        else:
            self.set_badge_status("error", "Kiểm tra link")
            self.log(f"Lỗi kết nối Colab: {error_msg}")
            if not silent:
                QMessageBox.critical(self, "Lỗi kết nối", f"Không thể kết nối Colab:\n{error_msg}")

    def browse_audio(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file âm thanh mẫu", "", "Audio Files (*.wav *.mp3 *.m4a *.flac *.ogg *.aac);;All Files (*.*)"
        )
        if file_path:
            self.txt_ref_audio.setText(file_path)
            self.prepared_audio_path = None
            self.btn_play_clean.setEnabled(False)
            self.lbl_smart_status.setText("Đã nạp file mới. Hãy bấm '⚡ AI Tự Động Khớp Lời & Cắt Gọt Chuẩn' để chuẩn hóa.")
            self.lbl_smart_status.setStyleSheet(f"color: {get_theme_tokens()['accent_text']}; font-size: 11px;")

            # Measure audio duration locally with soundfile
            try:
                info = sf.info(file_path)
                dur = info.duration
                ch_str = "Stereo" if info.channels > 1 else "Mono"
                self.lbl_audio_info.setText(f"⏱️ Thời lượng gốc: {dur:.2f} giây · {info.samplerate}Hz ({ch_str})")
            except Exception:
                self.lbl_audio_info.setText("Đã nạp file âm thanh")

    def start_smart_prepare(self):
        ref_audio = self.txt_ref_audio.text().strip()
        if not ref_audio or not os.path.exists(ref_audio):
            QMessageBox.warning(self, "Chưa chọn file", "Vui lòng chọn file âm thanh mẫu trước.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối", "Vui lòng kết nối Google Colab GPU trước khi chạy AI.")
            return

        self.btn_smart_prep.setEnabled(False)
        self.btn_create.setEnabled(False)
        self.lbl_smart_status.setText("⏳ Đang gửi file lên Colab GPU... Whisper AI đang nhận diện lời và cắt gọt âm cụt...")
        self.lbl_smart_status.setStyleSheet(f"color: {get_theme_tokens()['accent_text']}; font-size: 11px;")
        self.progress_bar.setValue(25)
        self.log("Bắt đầu chuẩn hóa âm học & nhận diện lời thoại bằng Whisper AI trên Colab...")

        self.prepare_worker = VoicePrepareWorker(
            ref_audio_path=ref_audio,
            ref_text=self.txt_ref_text.toPlainText().strip(),
            auto_transcribe=True,
            smart_trim=(self.chk_auto_trim_head.isChecked() or self.chk_auto_trim_tail.isChecked()),
            smart_trim_head=self.chk_auto_trim_head.isChecked(),
            smart_trim_tail=self.chk_auto_trim_tail.isChecked(),
            normalize_rms=self.chk_normalize_rms.isChecked(),
            studio_mastering=self.chk_studio_mastering.isChecked(),
            separate_vocals=self.chk_separate_vocals.isChecked(),
            colab_client=self.colab_client
        )
        self.prepare_worker.progress.connect(self.on_worker_progress)
        self.prepare_worker.finished.connect(self.on_prepare_finished)
        self.prepare_worker.start()

    def on_prepare_finished(self, res, error):
        self.btn_smart_prep.setEnabled(True)
        self.btn_create.setEnabled(True)

        if error or not res:
            self.progress_bar.setValue(0)
            self.lbl_smart_status.setText(f"❌ Lỗi chuẩn hóa: {error}")
            self.lbl_smart_status.setStyleSheet("color: #ef4444; font-size: 11px;")
            self.log(f"Lỗi chuẩn hóa: {error}")
            QMessageBox.warning(self, "Lỗi chuẩn hóa", f"Không thể xử lý âm thanh tự động: {error}")
            return

        self.progress_bar.setValue(100)
        # 1. Update transcribed text
        ref_text = res.get("ref_text", "").strip()
        if ref_text:
            self.txt_ref_text.setText(ref_text)

        # 2. Save cleaned audio to temp file for preview & creation
        clean_bytes = res.get("clean_audio_bytes", b"")
        if clean_bytes:
            temp_dir = os.path.join("user_data", "omnivoice", "temp")
            os.makedirs(temp_dir, exist_ok=True)
            self.prepared_audio_path = os.path.join(temp_dir, "clean_prepared_sample.wav")
            with open(self.prepared_audio_path, "wb") as f:
                f.write(clean_bytes)
            self.btn_play_clean.setEnabled(True)

        orig_dur = res.get("original_duration", 0.0)
        trim_dur = res.get("trimmed_duration", 0.0)
        cutoff = res.get("cutoff_removed_sec", 0.0)
        cutoff_head = res.get("cutoff_head_sec", 0.0)
        cutoff_tail = res.get("cutoff_tail_sec", 0.0)
        words = res.get("word_count", 0)
        master_applied = res.get("studio_mastering_applied", False)
        vocals_sep = res.get("vocals_separated", False)

        parts = []
        if cutoff_head > 0:
            parts.append(f"{cutoff_head:.2f}s đầu")
        if cutoff_tail > 0:
            parts.append(f"{cutoff_tail:.2f}s đuôi")
        if parts:
            cut_msg = f" · Đã gọt sạch {' + '.join(parts)}"
        elif cutoff > 0:
            cut_msg = f" · Đã gọt sạch {cutoff:.2f}s âm thừa"
        else:
            cut_msg = " · Không có âm cụt dư thừa"

        sep_msg = " · 🎵 Đã tách nhạc nền AI" if vocals_sep else ""
        master_msg = " · 🌟 Studio Mastering phòng thu" if master_applied else ""
        short_hint = ""
        if 0.0 < trim_dur < 5.0:
            short_hint = f" · ⚠️ Mẫu hơi ngắn ({trim_dur:.2f}s < 5s), khuyên dùng 6–12s để giữ nguyên câu chữ tốt hơn"
        success_msg = f"✨ Đã đồng bộ 100%! Nhận diện {words} từ{cut_msg}{sep_msg}{master_msg} (Thời lượng: {trim_dur:.2f}s / Gốc: {orig_dur:.2f}s){short_hint}"
        self.lbl_smart_status.setText(success_msg)
        status_color = "#f59e0b" if (0.0 < trim_dur < 5.0) else get_theme_tokens()['success_text']
        self.lbl_smart_status.setStyleSheet(f"color: {status_color}; font-weight: bold; font-size: 11px;")
        self.log(f"Chuẩn hóa thành công: {words} từ nhận diện, gọt bỏ {cutoff:.2f}s âm thừa{sep_msg}{master_msg}. File mẫu đã sẵn sàng!")

    def toggle_play_clean(self):
        if not self.prepared_audio_path or not os.path.exists(self.prepared_audio_path):
            return

        import winsound
        if self.is_playing_clean:
            winsound.PlaySound(None, winsound.SND_PURGE)
            self.is_playing_clean = False
            self.btn_play_clean.setText("▶ Nghe Thử Âm Đã Xử Lý")
        else:
            winsound.PlaySound(self.prepared_audio_path, winsound.SND_ASYNC | winsound.SND_FILENAME)
            self.is_playing_clean = True
            self.btn_play_clean.setText("⏹ Dừng Nghe")
            try:
                info = sf.info(self.prepared_audio_path)
                QTimer.singleShot(int((info.duration + 0.5) * 1000), self.on_play_clean_finished)
            except Exception:
                pass

    def on_play_clean_finished(self):
        self.is_playing_clean = False
        self.btn_play_clean.setText("▶ Nghe Thử Âm Đã Xử Lý")

    def start_create_voice(self):
        voice_name = self.txt_voice_name.text().strip()
        if not voice_name:
            QMessageBox.warning(self, "Thiếu thông tin", "Vui lòng nhập tên Voice Profile.")
            return

        ref_audio = self.txt_ref_audio.text().strip()
        if not ref_audio or not os.path.exists(ref_audio):
            QMessageBox.warning(self, "Thiếu thông tin", "Vui lòng chọn file âm thanh mẫu hợp lệ.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối", "Vui lòng nhập link Colab URL và bấm 'Kết nối' trước.")
            return

        # Prioritize the AI-cleaned and trimmed audio if available
        final_audio = ref_audio
        if self.prepared_audio_path and os.path.exists(self.prepared_audio_path):
            final_audio = self.prepared_audio_path
            self.log("Sử dụng âm thanh đã được AI làm sạch & cắt gọt chuẩn để tạo profile...")

        ref_text = self.txt_ref_text.toPlainText().strip()

        self.btn_create.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setValue(20)
        self.log(f"Bắt đầu tải âm thanh mẫu lên Colab để trích xuất giọng '{voice_name}'...")

        style_id = self.cb_emotion_style.currentData() or "storytelling"
        style_name = self.cb_emotion_style.currentText()
        emo_meta = {
            "style_id": style_id,
            "style_name": style_name,
            "instruct": EMOTION_INSTRUCT_MAP.get(style_id, {}).get("instruct", "")
        }

        self.voice_worker = VoiceCreateWorker(
            final_audio,
            ref_text,
            voice_name,
            colab_client=self.colab_client,
            smart_trim=(not self.prepared_audio_path and (self.chk_auto_trim_head.isChecked() or self.chk_auto_trim_tail.isChecked())),
            smart_trim_head=self.chk_auto_trim_head.isChecked(),
            smart_trim_tail=self.chk_auto_trim_tail.isChecked(),
            normalize_rms=(not self.prepared_audio_path and self.chk_normalize_rms.isChecked()),
            studio_mastering=(not self.prepared_audio_path and self.chk_studio_mastering.isChecked()),
            separate_vocals=(not self.prepared_audio_path and self.chk_separate_vocals.isChecked()),
            emotion_meta=emo_meta
        )
        self.voice_worker.progress.connect(self.on_worker_progress)
        self.voice_worker.finished.connect(self.on_worker_finished)
        self.voice_worker.start()

    def on_worker_progress(self, percent, step, msg):
        self.progress_bar.setValue(percent)
        self.log(f"{step}: {msg}")

    def stop_create_voice(self):
        if self.voice_worker and self.voice_worker.isRunning():
            self.voice_worker.terminate()
            self.voice_worker.wait()
            self.on_worker_finished("", "Người dùng đã bấm dừng.")

    def on_worker_finished(self, voice_name, error):
        self.btn_create.setEnabled(True)
        self.btn_stop.setEnabled(False)

        if voice_name and not error:
            self.progress_bar.setValue(100)
            self.log(f"Hoàn thành! Đã lưu profile giọng: {voice_name}.pt")
            if self.main_window and hasattr(self.main_window, 'refresh_all_workflows_voices'):
                self.main_window.refresh_all_workflows_voices(newly_created_voice=voice_name)
            if hasattr(self, 'cross_widget'):
                self.cross_widget.refresh_source_voices(newly_created_voice=voice_name)
            if hasattr(self, 'mix_widget'):
                self.mix_widget.refresh_source_voices(newly_created_voice=voice_name)
            style_name = self.cb_emotion_style.currentText()
            master_status = "Đã kích hoạt (Ấm, trong, khử chói)" if self.chk_studio_mastering.isChecked() else "Tắt"
            QMessageBox.information(
                self,
                "Tạo giọng thành công",
                f"Đã tạo profile giọng '{voice_name}' thành công trên Colab GPU!\n\n"
                f"🌟 AI Studio Vocal Mastering: {master_status}\n"
                f"🎭 Phong cách biểu cảm: {style_name}\n\n"
                f"Profile đã được lưu và tự động cập nhật vào danh sách giọng của TẤT CẢ các Workflow."
            )
        else:
            self.progress_bar.setValue(0)
            self.log(f"Lỗi: {error}")
            QMessageBox.critical(self, "Lỗi tạo giọng", f"Không thể tạo profile giọng:\n{error}")


