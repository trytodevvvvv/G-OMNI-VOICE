"""
WorkflowWidget representing an independent pipeline session.
"""
import os
import io
import re
import json
import time
import logging
import soundfile as sf
import numpy as np

from PySide6.QtCore import Qt, Signal, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QLineEdit, QTextEdit, QPlainTextEdit, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QFileDialog, QMessageBox, QGroupBox,
    QSplitter, QSlider, QComboBox, QCheckBox, QProgressBar, QApplication,
    QTabWidget, QFrame
)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput

from omnivoice.gui.styles import (
    APP_STYLE, ensure_ui_assets, apply_elevated_shadow, apply_neon_button_glow,
    get_theme_tokens, get_status_badge_stylesheet
)
from omnivoice.gui.dialogs import AboutDialog, SettingsDialog, McpServerDialog, CreateVoiceDialog, QAReviewDialog
from omnivoice.gui.voice_library import VoiceLibraryDialog
from omnivoice.utils.colab_client import (
    ColabClient, load_colab_run_script, COLAB_RUN_SCRIPT,
    load_kaggle_run_script, KAGGLE_RUN_SCRIPT, get_colab_batch_size,
    get_saved_hf_token, get_auto_inject_hf_token, mask_hf_token
)
from omnivoice.workers import ColabPingWorker
from omnivoice.gui.tabs import VoiceCloneTabMixin, VoiceSrtTabMixin, PodcastTabMixin, StudioTabMixin

class WorkflowWidget(QWidget, VoiceCloneTabMixin, VoiceSrtTabMixin, PodcastTabMixin, StudioTabMixin):
    status_updated = Signal(int, str, str)  # workflow_id, status_code, detail

    _SRT_LAZY_PREFIXES = ("txt_srt_", "cb_srt_", "btn_srt_", "btn_browse_srt", "grp_srt_", "chk_srt_", "slider_srt_", "lbl_srt_", "table_srt_", "btn_start_srt_", "btn_stop_srt_", "btn_add_srt_", "btn_remove_srt_", "btn_clear_srt_", "srt_splitter")
    _MULTI_LAZY_PREFIXES = ("txt_multi_", "cb_multi_", "btn_multi_", "btn_insert_spk", "grp_multi_", "chk_multi_", "slider_multi_", "lbl_multi_", "table_multi_", "btn_start_multi_", "btn_stop_multi_", "btn_add_multi_", "btn_remove_multi_", "btn_clear_multi_", "podcast_splitter")
    _STUDIO_LAZY_PREFIXES = ("txt_studio_", "cb_studio_", "btn_studio_", "chk_studio_", "spin_studio_", "lbl_studio_", "table_studio_", "list_studio_", "studio_splitter", "studio_right_splitter", "roster_header_frame")

    def __init__(self, workflow_id: int, workflow_name: str, parent=None):
        super().__init__(parent)
        self.workflow_id = workflow_id
        self.workflow_name = workflow_name

        self.last_output_path = ""
        self.colab_url = ""
        self.colab_client = ColabClient()
        self.default_output_dir = os.path.abspath(os.path.join("user_data", "omnivoice", "outputs"))

        self.saved_voice_name = ""
        self.saved_speaker_1 = ""
        self.saved_speaker_2 = ""
        self._built_tabs = set()
        self._building_tab = False
        self._pending_tab_data = {}

        self.script_queue = []
        self.is_queue_running = False
        self.queue_current_index = -1

        self.srt_queue = []
        self.is_srt_queue_running = False
        self.srt_queue_current_index = -1

        self.multi_queue = []
        self.is_multi_queue_running = False
        self.multi_queue_current_index = -1

        self.start_time = None
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.timeout.connect(self.update_elapsed)
        self.fake_progress_timer = QTimer(self)
        self.fake_progress_timer.timeout.connect(self.update_fake_progress)
        self.fake_progress_val = 0

        self._is_initializing = True
        self._cached_voice_names = None
        self.studio_player = None
        self.studio_audio_output = None
        self.studio_worker = None

        ensure_ui_assets()
        self.init_ui()
        self.set_colab_badge_status("disconnected")
        self._is_initializing = False

    def __getattr__(self, name: str):
        if name.startswith("_") or self.__dict__.get("_building_tab", False):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        built = self.__dict__.get("_built_tabs")
        if built is not None:
            if 1 not in built and name.startswith(self._SRT_LAZY_PREFIXES):
                self.ensure_tab_built(1)
                if name in self.__dict__:
                    return self.__dict__[name]
            elif 2 not in built and name.startswith(self._MULTI_LAZY_PREFIXES):
                self.ensure_tab_built(2)
                if name in self.__dict__:
                    return self.__dict__[name]
            elif 3 not in built and name.startswith(self._STUDIO_LAZY_PREFIXES):
                self.ensure_tab_built(3)
                if name in self.__dict__:
                    return self.__dict__[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def ensure_studio_player(self):
        """Khởi tạo lười (Lazy-init) QMediaPlayer & QAudioOutput chỉ khi người dùng thực sự phát âm thanh."""
        if self.studio_player is None:
            self.studio_player = QMediaPlayer(self)
            self.studio_audio_output = QAudioOutput(self)
            self.studio_player.setAudioOutput(self.studio_audio_output)
        return self.studio_player

    def save_parent_workflows(self, immediate: bool = False):
        if getattr(self, "_is_initializing", False):
            return
        mw = self.window()
        if immediate and hasattr(mw, 'save_workflows_config'):
            mw.save_workflows_config()
        elif hasattr(mw, 'schedule_save_workflows_config'):
            mw.schedule_save_workflows_config()
        elif hasattr(mw, 'save_workflows_config'):
            mw.save_workflows_config()

    def on_voice_selected(self, index):
        self.saved_voice_name = self.cb_created_voice.currentText().strip()
        if 1 in self._built_tabs and hasattr(self, 'cb_srt_created_voice'):
            idx = self.cb_srt_created_voice.findText(self.saved_voice_name)
            if idx >= 0:
                self.cb_srt_created_voice.blockSignals(True)
                self.cb_srt_created_voice.setCurrentIndex(idx)
                self.cb_srt_created_voice.blockSignals(False)
        self.save_parent_workflows()

    def on_srt_voice_selected(self, index):
        self.saved_voice_name = self.cb_srt_created_voice.currentText().strip()
        if hasattr(self, 'cb_created_voice'):
            idx = self.cb_created_voice.findText(self.saved_voice_name)
            if idx >= 0:
                self.cb_created_voice.blockSignals(True)
                self.cb_created_voice.setCurrentIndex(idx)
                self.cb_created_voice.blockSignals(False)
        self.save_parent_workflows()

    def on_output_dir_edited(self):
        txt = self.txt_output_wav.text().strip()
        if 1 in self._built_tabs and hasattr(self, 'txt_srt_output_wav'):
            self.txt_srt_output_wav.setText(txt)
        if 2 in self._built_tabs and hasattr(self, 'txt_multi_output_wav'):
            self.txt_multi_output_wav.setText(txt)
        if 3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav'):
            self.txt_studio_output_wav.setText(txt)
        self.save_parent_workflows()

    def on_srt_output_dir_edited(self):
        txt = self.txt_srt_output_wav.text().strip()
        if hasattr(self, 'txt_output_wav'):
            self.txt_output_wav.setText(txt)
        if 2 in self._built_tabs and hasattr(self, 'txt_multi_output_wav'):
            self.txt_multi_output_wav.setText(txt)
        if 3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav'):
            self.txt_studio_output_wav.setText(txt)
        self.save_parent_workflows()

    def on_multi_output_dir_edited(self):
        txt = self.txt_multi_output_wav.text().strip()
        if hasattr(self, 'txt_output_wav'):
            self.txt_output_wav.setText(txt)
        if 1 in self._built_tabs and hasattr(self, 'txt_srt_output_wav'):
            self.txt_srt_output_wav.setText(txt)
        if 3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav'):
            self.txt_studio_output_wav.setText(txt)
        self.save_parent_workflows()

    def on_studio_output_dir_edited(self):
        txt = self.txt_studio_output_wav.text().strip() if (3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav')) else ""
        if txt:
            if hasattr(self, 'txt_output_wav'):
                self.txt_output_wav.setText(txt)
            if 1 in self._built_tabs and hasattr(self, 'txt_srt_output_wav'):
                self.txt_srt_output_wav.setText(txt)
            if 2 in self._built_tabs and hasattr(self, 'txt_multi_output_wav'):
                self.txt_multi_output_wav.setText(txt)
            self.save_parent_workflows()

    def on_multi_spk1_selected(self, index):
        self.saved_speaker_1 = self.cb_multi_speaker_1.currentText().strip()
        self.save_parent_workflows()

    def on_multi_spk2_selected(self, index):
        self.saved_speaker_2 = self.cb_multi_speaker_2.currentText().strip()
        self.save_parent_workflows()

    def on_speed_value_changed(self, v):
        self.lbl_speed.setText(f"{v/100:.2f}")
        if 1 in self._built_tabs and hasattr(self, 'slider_srt_speed') and self.slider_srt_speed.value() != v:
            self.slider_srt_speed.blockSignals(True)
            self.slider_srt_speed.setValue(v)
            if hasattr(self, 'lbl_srt_speed'):
                self.lbl_srt_speed.setText(f"{v/100:.2f}")
            self.slider_srt_speed.blockSignals(False)
        if 2 in self._built_tabs and hasattr(self, 'slider_multi_speed') and self.slider_multi_speed.value() != v:
            self.slider_multi_speed.blockSignals(True)
            self.slider_multi_speed.setValue(v)
            if hasattr(self, 'lbl_multi_speed'):
                self.lbl_multi_speed.setText(f"{v/100:.2f}")
            self.slider_multi_speed.blockSignals(False)

    def on_srt_speed_value_changed(self, v):
        self.lbl_srt_speed.setText(f"{v/100:.2f}")
        if hasattr(self, 'slider_speed') and self.slider_speed.value() != v:
            self.slider_speed.blockSignals(True)
            self.slider_speed.setValue(v)
            if hasattr(self, 'lbl_speed'):
                self.lbl_speed.setText(f"{v/100:.2f}")
            self.slider_speed.blockSignals(False)
        if 2 in self._built_tabs and hasattr(self, 'slider_multi_speed') and self.slider_multi_speed.value() != v:
            self.slider_multi_speed.blockSignals(True)
            self.slider_multi_speed.setValue(v)
            if hasattr(self, 'lbl_multi_speed'):
                self.lbl_multi_speed.setText(f"{v/100:.2f}")
            self.slider_multi_speed.blockSignals(False)

    def on_multi_speed_value_changed(self, v):
        self.lbl_multi_speed.setText(f"{v/100:.2f}")
        if hasattr(self, 'slider_speed') and self.slider_speed.value() != v:
            self.slider_speed.blockSignals(True)
            self.slider_speed.setValue(v)
            if hasattr(self, 'lbl_speed'):
                self.lbl_speed.setText(f"{v/100:.2f}")
            self.slider_speed.blockSignals(False)
        if 1 in self._built_tabs and hasattr(self, 'slider_srt_speed') and self.slider_srt_speed.value() != v:
            self.slider_srt_speed.blockSignals(True)
            self.slider_srt_speed.setValue(v)
            if hasattr(self, 'lbl_srt_speed'):
                self.lbl_srt_speed.setText(f"{v/100:.2f}")
            self.slider_srt_speed.blockSignals(False)

    def on_steps_value_changed(self, v):
        self.lbl_steps.setText(str(v))
        if 1 in self._built_tabs and hasattr(self, 'slider_srt_steps') and self.slider_srt_steps.value() != v:
            self.slider_srt_steps.blockSignals(True)
            self.slider_srt_steps.setValue(v)
            if hasattr(self, 'lbl_srt_steps'):
                self.lbl_srt_steps.setText(str(v))
            self.slider_srt_steps.blockSignals(False)
        if 2 in self._built_tabs and hasattr(self, 'slider_multi_steps') and self.slider_multi_steps.value() != v:
            self.slider_multi_steps.blockSignals(True)
            self.slider_multi_steps.setValue(v)
            if hasattr(self, 'lbl_multi_steps'):
                self.lbl_multi_steps.setText(str(v))
            self.slider_multi_steps.blockSignals(False)

    def on_srt_steps_value_changed(self, v):
        self.lbl_steps.setText(str(v))
        if hasattr(self, 'slider_steps') and self.slider_steps.value() != v:
            self.slider_steps.blockSignals(True)
            self.slider_steps.setValue(v)
            if hasattr(self, 'lbl_steps'):
                self.lbl_steps.setText(str(v))
            self.slider_steps.blockSignals(False)
        if 2 in self._built_tabs and hasattr(self, 'slider_multi_steps') and self.slider_multi_steps.value() != v:
            self.slider_multi_steps.blockSignals(True)
            self.slider_multi_steps.setValue(v)
            if hasattr(self, 'lbl_multi_steps'):
                self.lbl_multi_steps.setText(str(v))
            self.slider_multi_steps.blockSignals(False)

    def on_multi_steps_value_changed(self, v):
        self.lbl_multi_steps.setText(str(v))
        if hasattr(self, 'slider_steps') and self.slider_steps.value() != v:
            self.slider_steps.blockSignals(True)
            self.slider_steps.setValue(v)
            if hasattr(self, 'lbl_steps'):
                self.lbl_steps.setText(str(v))
            self.slider_steps.blockSignals(False)
        if 1 in self._built_tabs and hasattr(self, 'slider_srt_steps') and self.slider_srt_steps.value() != v:
            self.slider_srt_steps.blockSignals(True)
            self.slider_srt_steps.setValue(v)
            if hasattr(self, 'lbl_srt_steps'):
                self.lbl_srt_steps.setText(str(v))
            self.slider_srt_steps.blockSignals(False)

    def on_multi_pause_value_changed(self, v):
        self.lbl_multi_pause.setText(f"{v/10:.1f}s")

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 2, 4, 4)
        main_layout.setSpacing(6)

        # Unified Aurora Segmented Tab Navigation Dock + GPU Status Pill
        nav_dock = QFrame()
        nav_dock.setObjectName("tabNavDock")
        tab_buttons_layout = QHBoxLayout(nav_dock)
        tab_buttons_layout.setContentsMargins(8, 5, 10, 5)
        tab_buttons_layout.setSpacing(6)

        self.btn_tab_clone = QPushButton("🎙️ Voice Clone")
        self.btn_tab_clone.setProperty("class", "tabNavBtn")
        self.btn_tab_srt = QPushButton("📝 Voice SRT")
        self.btn_tab_srt.setProperty("class", "tabNavBtn")
        self.btn_tab_multi = QPushButton("👥 Multi-speaker")
        self.btn_tab_multi.setProperty("class", "tabNavBtn")
        self.btn_tab_studio = QPushButton("🎭 Multi-speaker-Studio")
        self.btn_tab_studio.setProperty("class", "tabNavBtn")

        self.btn_tab_clone.setCheckable(True)
        self.btn_tab_srt.setCheckable(True)
        self.btn_tab_multi.setCheckable(True)
        self.btn_tab_studio.setCheckable(True)
        self.btn_tab_clone.setChecked(True)
        
        self.btn_tab_clone.clicked.connect(lambda: self.switch_tab(0))
        self.btn_tab_srt.clicked.connect(lambda: self.switch_tab(1))
        self.btn_tab_multi.clicked.connect(lambda: self.switch_tab(2))
        self.btn_tab_studio.clicked.connect(lambda: self.switch_tab(3))
        
        tab_buttons_layout.addWidget(self.btn_tab_clone)
        tab_buttons_layout.addWidget(self.btn_tab_srt)
        tab_buttons_layout.addWidget(self.btn_tab_multi)
        tab_buttons_layout.addWidget(self.btn_tab_studio)
        tab_buttons_layout.addStretch()

        self.lbl_colab_badge = QLabel("● Chưa kết nối Colab")
        self.set_colab_badge_status("disconnected")
        tab_buttons_layout.addWidget(self.lbl_colab_badge)

        # Workflow Name Studio Badge
        self.lbl_wf_tag = QLabel(f"<b>SESSION:</b> {self.workflow_name}")
        self._apply_wf_tag_style()
        tab_buttons_layout.addWidget(self.lbl_wf_tag)

        main_layout.addWidget(nav_dock)
        apply_elevated_shadow(nav_dock, blur_radius=28, offset_y=5, alpha=160)

        # Compact Cloud GPU Connection Strip (saves vertical space for Script & Queue)
        mode_box = QFrame()
        mode_box.setObjectName("editorCard")
        apply_elevated_shadow(mode_box, blur_radius=30, offset_y=6, alpha=170)
        self.grp_colab_box = mode_box
        mode_box_layout = QVBoxLayout(mode_box)
        mode_box_layout.setContentsMargins(10, 6, 10, 6)
        mode_box_layout.setSpacing(4)

        colab_row = QHBoxLayout()
        colab_row.setSpacing(6)
        lbl_url = QLabel("☁️ Cloud URL:")
        lbl_url.setStyleSheet("font-weight: 700; font-size: 12px;")
        colab_row.addWidget(lbl_url)

        self.txt_colab_url = QLineEdit()
        self.txt_colab_url.setPlaceholderText("Dán link Colab/Kaggle Tunnel (trycloudflare.com / lhr.life / serveo...)")
        self.txt_colab_url.setText(self.colab_url)
        self.txt_colab_url.returnPressed.connect(self.connect_colab)
        colab_row.addWidget(self.txt_colab_url, stretch=1)

        self.btn_colab_connect = QPushButton("🔗 Kết nối GPU")
        self.btn_colab_connect.setProperty("class", "btnConnect")
        self.btn_colab_connect.clicked.connect(self.connect_colab)
        colab_row.addWidget(self.btn_colab_connect)

        self.btn_colab_copy_top = QPushButton("📋 Colab")
        self.btn_colab_copy_top.setProperty("class", "btnSecondary")
        self.btn_colab_copy_top.setToolTip(f"Sao chép toàn bộ mã nguồn Google Colab (Batch {get_colab_batch_size()}) vào clipboard")
        self.btn_colab_copy_top.clicked.connect(self.quick_copy_colab_code)
        colab_row.addWidget(self.btn_colab_copy_top)

        self.btn_kaggle_copy_top = QPushButton("📋 Kaggle")
        self.btn_kaggle_copy_top.setProperty("class", "btnSecondary")
        self.btn_kaggle_copy_top.setToolTip(f"Sao chép toàn bộ mã nguồn Kaggle Dual-GPU (T4 x2 · Batch {get_colab_batch_size()}) vào clipboard")
        self.btn_kaggle_copy_top.clicked.connect(self.quick_copy_kaggle_code)
        colab_row.addWidget(self.btn_kaggle_copy_top)

        self.btn_open_web_top = QPushButton("⚡ Mở Colab")
        self.btn_open_web_top.setProperty("class", "btnSecondary")
        self.btn_open_web_top.setToolTip("Mở Google Colab trong trình duyệt")
        self.btn_open_web_top.clicked.connect(self.open_colab_web)
        colab_row.addWidget(self.btn_open_web_top)

        mode_box_layout.addLayout(colab_row)
        main_layout.addWidget(mode_box)

        # Tab Widget (hidden tab bar to match button switching)
        self.tabs = QTabWidget()
        self.tabs.tabBar().hide()
        main_layout.addWidget(self.tabs, stretch=1)

        # Pre-scan voice list once in RAM so sub-tabs initialize with zero redundant disk I/O
        self._cached_voice_names = self._scan_voices_on_disk()

        # Build Tab 0 (Voice Clone) immediately; Tabs 1..3 use lightweight placeholders and build on demand!
        self.create_voice_clone_tab()
        self._built_tabs.add(0)
        self.tabs.addTab(QWidget(), "Voice SRT")
        self.tabs.addTab(QWidget(), "Multi-speaker")
        self.tabs.addTab(QWidget(), "Multi-speaker-Studio")
        self.refresh_created_voices(use_cached=True)

        # Compact Collapsible Status/Progress Telemetry Footer (Bottom)
        status_box = QFrame()
        status_box.setObjectName("editorCard")
        apply_elevated_shadow(status_box, blur_radius=30, offset_y=6, alpha=175)
        status_layout = QVBoxLayout(status_box)
        status_layout.setContentsMargins(10, 6, 10, 6)
        status_layout.setSpacing(6)

        self.log_console = QPlainTextEdit()
        self.log_console.setObjectName("telemetryConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMinimumHeight(68)
        self.log_console.setMaximumHeight(96)
        self.log_console.setVisible(False)
        self._log_count = 0
        status_layout.addWidget(self.log_console)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        self.lbl_overall = QLabel("Overall: Idle")
        self.lbl_overall.setStyleSheet("font-weight: 600; font-size: 12px;")
        self.progress_overall = QProgressBar()
        self.progress_overall.setTextVisible(False)
        self.progress_overall.setMaximumHeight(10)
        self.lbl_overall_val = QLabel("0%")
        self.lbl_overall_val.setProperty("pill", "true")
        
        self.lbl_elapsed = QLabel("Elapsed: 00:00")
        self.lbl_elapsed.setProperty("pill", "true")

        self.btn_toggle_logs = QPushButton("📡 Log (0) ▸")
        self.btn_toggle_logs.setProperty("class", "btnSecondary")
        self.btn_toggle_logs.setCheckable(True)
        self.btn_toggle_logs.setChecked(False)
        self.btn_toggle_logs.setToolTip("Mở / Thu gọn bảng Telemetry Logs chi tiết")
        self.btn_toggle_logs.clicked.connect(self._toggle_log_console)

        self.btn_qa_review = QPushButton("🛡️ Duyệt Câu Lỗi (QA)")
        self.btn_qa_review.setProperty("class", "btnSecondary")
        self.btn_qa_review.setToolTip("Mở bảng nghe thử & tạo lại riêng từng câu trong ~2 giây mà không cần gen lại cả tập")
        self.btn_qa_review.setEnabled(False)
        self.btn_qa_review.clicked.connect(self.open_qa_review_dialog)
        self._last_generated_records = []
        self._last_synth_kwargs = {}
        self._last_synced_srt_path = ""
        self._last_pause_sec = 0.0
        self._last_master_wav_path = ""

        grid.addWidget(self.lbl_overall, 0, 0)
        grid.addWidget(self.progress_overall, 0, 1)
        grid.addWidget(self.lbl_overall_val, 0, 2)
        grid.addWidget(self.lbl_elapsed, 0, 3)
        grid.addWidget(self.btn_toggle_logs, 0, 4)
        grid.addWidget(self.btn_qa_review, 0, 5)
        grid.setColumnStretch(1, 1)
        
        status_layout.addLayout(grid)
        main_layout.addWidget(status_box)

    def _toggle_log_console(self, checked: bool = False):
        vis = bool(checked)
        if hasattr(self, "log_console"):
            self.log_console.setVisible(vis)
        if hasattr(self, "btn_toggle_logs"):
            cnt = getattr(self, "_log_count", 0)
            self.btn_toggle_logs.setText(f"📡 Log ({cnt}) {'▾' if vis else '▸'}")

    def set_workflow_name(self, name: str):
        self.workflow_name = name
        self.lbl_wf_tag.setText(f"<b>SESSION:</b> {name}")
        if hasattr(self.grp_colab_box, "setTitle"):
            self.grp_colab_box.setTitle(f"☁️ Kết Nối Google Colab / Kaggle GPU Cloud ({name})")

    def _ensure_hf_token_before_copy(self, platform_name: str):
        """
        Kiểm tra nhanh HF Access Key trước khi Copy Colab / Copy Kaggle:
        - Nếu đã có Key (hoặc người dùng tắt tự động nhúng) -> chạy thẳng 1 chạm, không làm phiền.
        - Nếu chưa cài Key -> hỏi nhanh để mở Cài Đặt nhập 1 lần dùng mãi mãi, hoặc Copy không kèm Key.
        Trả về (proceed: bool, include_token: bool, masked_key: str).
        """
        auto_inject = get_auto_inject_hf_token()
        tok = get_saved_hf_token()
        if not auto_inject:
            return (True, False, "")
        if tok:
            return (True, True, mask_hf_token(tok))

        msg_box = QMessageBox(self.window())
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
            win = self.window()
            if win and hasattr(win, "show_settings"):
                win.show_settings(silent_confirm=True)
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
        if hasattr(self, 'btn_colab_copy_top'):
            self.btn_colab_copy_top.setText('✅ Đã Copy Colab!')
            self.btn_colab_copy_top.setStyleSheet('background: #059669; color: #ffffff; font-weight: bold;')
            QTimer.singleShot(2500, self._restore_copy_button)
        tok_note = f"Đã nhúng HF Key ({masked})" if (include_tok and masked) else "Không nhúng HF Key (dùng Colab Secrets)"
        self.log(f'📋 [CLIPBOARD] Đã sao chép mã nguồn G-OmniVoice Google Colab (Batch {batch_val} · {tok_note}) vào bộ nhớ tạm!')

    def _restore_copy_button(self):
        if hasattr(self, 'btn_colab_copy_top'):
            self.btn_colab_copy_top.setText('📋 Copy Colab')
            self.btn_colab_copy_top.setStyleSheet('')

    def quick_copy_kaggle_code(self):
        proceed, include_tok, masked = self._ensure_hf_token_before_copy("Kaggle")
        if not proceed:
            return
        script_code = load_kaggle_run_script(include_token=include_tok) or KAGGLE_RUN_SCRIPT
        batch_val = get_colab_batch_size()
        clipboard = QApplication.clipboard()
        clipboard.setText(script_code.strip())
        if hasattr(self, 'btn_kaggle_copy_top'):
            self.btn_kaggle_copy_top.setText('✅ Đã Copy Kaggle!')
            self.btn_kaggle_copy_top.setStyleSheet('background: #059669; color: #ffffff; font-weight: bold;')
            QTimer.singleShot(2500, self._restore_kaggle_copy_button)
        tok_note = f"Đã nhúng HF Key ({masked})" if (include_tok and masked) else "Không nhúng HF Key (dùng Kaggle Secrets)"
        self.log(f'📋 [CLIPBOARD] Đã sao chép mã nguồn G-OmniVoice Kaggle Dual-GPU (T4 x2 · Batch {batch_val} · {tok_note}) vào bộ nhớ tạm!')

    def _restore_kaggle_copy_button(self):
        if hasattr(self, 'btn_kaggle_copy_top'):
            self.btn_kaggle_copy_top.setText('📋 Copy Kaggle')
            self.btn_kaggle_copy_top.setStyleSheet('')

    def show_about_dialog(self):
        dialog = AboutDialog(self)
        dialog.exec()

    def open_colab_web(self):
        QDesktopServices.openUrl(QUrl("https://colab.research.google.com/"))

    def log(self, msg: str):
        timestamp = time.strftime("[%Y-%m-%d %H:%M:%S]")
        self.log_console.appendPlainText(f"{timestamp} {msg.strip()}")
        scrollbar = self.log_console.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        self._log_count = getattr(self, "_log_count", 0) + 1
        if hasattr(self, "btn_toggle_logs"):
            vis = self.log_console.isVisible()
            self.btn_toggle_logs.setText(f"📡 Log ({self._log_count}) {'▾' if vis else '▸'}")

    def _apply_wf_tag_style(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_wf_tag"):
            self.lbl_wf_tag.setStyleSheet(f"""
                QLabel {{
                    color: {t['accent_text']};
                    font-size: 11px;
                    font-weight: 700;
                    background-color: {t['accent_bg']};
                    border: 1px solid {t['accent_border']};
                    border-radius: 6px;
                    padding: 4px 10px;
                }}
            """)

    def refresh_theme_styles(self):
        self._apply_wf_tag_style()
        self.set_colab_badge_status(getattr(self, "_colab_badge_status", "disconnected"), getattr(self, "_colab_badge_detail", ""))
        if 3 in self._built_tabs and hasattr(self, "refresh_studio_theme_styles"):
            self.refresh_studio_theme_styles()
        if 2 in self._built_tabs and hasattr(self, "refresh_podcast_theme_styles"):
            self.refresh_podcast_theme_styles()

    def set_colab_badge_status(self, status, detail=""):
        self._colab_badge_status = status
        self._colab_badge_detail = detail
        if status == "connected":
            gpu_str = f" · {detail}" if detail else ""
            self.lbl_colab_badge.setText(f"● Đã kết nối Colab · GPU sẵn sàng{gpu_str}")
            self.lbl_colab_badge.setStyleSheet(get_status_badge_stylesheet("connected"))
            self.status_updated.emit(self.workflow_id, "connected", detail)
        elif status == "connecting":
            self.lbl_colab_badge.setText("● Đang kết nối Colab...")
            self.lbl_colab_badge.setStyleSheet(get_status_badge_stylesheet("connecting"))
            self.status_updated.emit(self.workflow_id, "connecting", "")
        elif status == "error":
            err_msg = f": {detail}" if detail else ""
            self.lbl_colab_badge.setText(f"● Lỗi kết nối Colab{err_msg}")
            self.lbl_colab_badge.setStyleSheet(get_status_badge_stylesheet("error"))
            self.status_updated.emit(self.workflow_id, "error", detail)
        else:
            self.lbl_colab_badge.setText("● Chưa kết nối Colab")
            self.lbl_colab_badge.setStyleSheet(get_status_badge_stylesheet("disconnected"))
            self.status_updated.emit(self.workflow_id, "disconnected", "")

    def connect_colab(self, silent=False):
        url = self.txt_colab_url.text().strip()
        if not url:
            if not silent:
                QMessageBox.warning(self, "Cảnh báo", "Vui lòng nhập đường link Cloudflare do Google Colab in ra!")
            return
        
        self.colab_url = url
        self.colab_client.set_base_url(url)
        self.set_colab_badge_status("connecting")
        self.btn_colab_connect.setEnabled(False)
        self.log(f"Đang kiểm tra kết nối tới Colab: {self.colab_client.base_url}")
        
        self.ping_worker = ColabPingWorker(self.colab_client)
        self.ping_worker.finished.connect(lambda ok, info, err: self.on_colab_ping_finished(ok, info, err, silent))
        self.ping_worker.start()

    def on_colab_ping_finished(self, success, info, error_msg, silent=False):
        self.btn_colab_connect.setEnabled(True)
        if success:
            gpu_info = info.get("gpu_info", info.get("gpu", "GPU sẵn sàng"))
            srv_ver = info.get("server_version", "")
            self.log(f"Kết nối Colab thành công: {gpu_info}" + (f" [Server {srv_ver}]" if srv_ver else ""))
            from omnivoice.utils.colab_client import EXPECTED_SERVER_VERSION
            if srv_ver != EXPECTED_SERVER_VERSION:
                self.log(
                    f"⚠️ Lưu ý quan trọng: Server Colab/Kaggle đang chạy phiên bản cũ ({srv_ver or 'pre-v1'}). "
                    f"Hãy bấm 'Copy Colab' hoặc 'Copy Kaggle' và chạy lại cell để dùng G-OmniVoice ({EXPECTED_SERVER_VERSION})!"
                )
            self.set_colab_badge_status("connected", gpu_info)
            # Tinh gọn UX: Không hiện popup khi kết nối thành công, chỉ cập nhật badge xanh và status logs
        else:
            self.log(f"Lỗi kết nối Colab: {error_msg}")
            self.set_colab_badge_status("error", "Kiểm tra link")
            if not silent:
                QMessageBox.critical(self, "Lỗi kết nối", f"Không thể kết nối tới Colab tại:\n{self.colab_client.base_url}\n\nChi tiết lỗi:\n{error_msg}\n\nVui lòng kiểm tra xem bạn đã bấm 'Run all' trên Colab và copy đúng link trycloudflare.com chưa.")

    def ensure_tab_built(self, index: int):
        """Khởi tạo theo yêu cầu (On-demand Lazy Build) cho các Tab 1 (Voice SRT), Tab 2 (Multi-speaker), Tab 3 (Studio)."""
        if index in self._built_tabs or index not in (1, 2, 3) or self._building_tab:
            return
        self._building_tab = True
        was_init = getattr(self, "_is_initializing", False)
        self._is_initializing = True
        try:
            prev_idx = self.tabs.currentIndex()
            if index == 1:
                self.create_voice_srt_tab()
            elif index == 2:
                self.create_multi_speaker_tab()
            elif index == 3:
                self.create_multi_speaker_studio_tab()

            new_pos = self.tabs.count() - 1
            if new_pos > index:
                built_widget = self.tabs.widget(new_pos)
                built_title = self.tabs.tabText(new_pos)
                self.tabs.removeTab(new_pos)
                old_placeholder = self.tabs.widget(index)
                self.tabs.removeTab(index)
                self.tabs.insertTab(index, built_widget, built_title)
                if old_placeholder is not None:
                    old_placeholder.deleteLater()
            self._built_tabs.add(index)
            self.tabs.setCurrentIndex(prev_idx)

            # Sync shared parameters & cached voices to the newly constructed tab
            self.refresh_created_voices(use_cached=True)
            out_txt = self.txt_output_wav.text().strip() if hasattr(self, "txt_output_wav") else self.default_output_dir
            steps_v = self.slider_steps.value() if hasattr(self, "slider_steps") else 26
            speed_v = self.slider_speed.value() if hasattr(self, "slider_speed") else 95

            if index == 1:
                self.txt_srt_output_wav.setText(out_txt)
                self.slider_srt_steps.setValue(steps_v)
                self.lbl_srt_steps.setText(str(steps_v))
                self.slider_srt_speed.setValue(speed_v)
                self.lbl_srt_speed.setText(f"{speed_v/100:.2f}")
            elif index == 2:
                self.txt_multi_output_wav.setText(out_txt)
                self.slider_multi_steps.setValue(steps_v)
                self.lbl_multi_steps.setText(str(steps_v))
                self.slider_multi_speed.setValue(speed_v)
                self.lbl_multi_speed.setText(f"{speed_v/100:.2f}")
            elif index == 3:
                self.txt_studio_output_wav.setText(out_txt)

            if self._pending_tab_data:
                self._apply_pending_tab_data(index, self._pending_tab_data)
        finally:
            self._building_tab = False
            self._is_initializing = was_init

    def _apply_pending_tab_data(self, index: int, data: dict):
        if not data:
            return
        if index == 1:
            if "voice_name" in data and data["voice_name"]:
                idx_srt = self.cb_srt_created_voice.findText(str(data["voice_name"]).strip())
                if idx_srt >= 0:
                    self.cb_srt_created_voice.blockSignals(True)
                    self.cb_srt_created_voice.setCurrentIndex(idx_srt)
                    self.cb_srt_created_voice.blockSignals(False)
            if "srt_split" in data:
                is_split = bool(data["srt_split"])
                self.chk_srt_split.setChecked(is_split)
                self.chk_srt_merge.setChecked(not is_split)
            elif "srt_merge" in data:
                is_merge = bool(data["srt_merge"])
                self.chk_srt_merge.setChecked(is_merge)
                self.chk_srt_split.setChecked(not is_merge)
            if "srt_naming" in data:
                try:
                    self.cb_srt_naming.setCurrentIndex(int(data["srt_naming"]))
                except Exception:
                    pass
            if "srt_queue_next_to_source" in data and hasattr(self, "chk_srt_queue_next_to_source"):
                self.chk_srt_queue_next_to_source.setChecked(bool(data["srt_queue_next_to_source"]))
        elif index == 2:
            if "speaker_1_voice" in data and data["speaker_1_voice"]:
                idx1 = self.cb_multi_speaker_1.findText(str(data["speaker_1_voice"]).strip())
                if idx1 >= 0:
                    self.cb_multi_speaker_1.blockSignals(True)
                    self.cb_multi_speaker_1.setCurrentIndex(idx1)
                    self.cb_multi_speaker_1.blockSignals(False)
            if "speaker_2_voice" in data and data["speaker_2_voice"]:
                idx2 = self.cb_multi_speaker_2.findText(str(data["speaker_2_voice"]).strip())
                if idx2 >= 0:
                    self.cb_multi_speaker_2.blockSignals(True)
                    self.cb_multi_speaker_2.setCurrentIndex(idx2)
                    self.cb_multi_speaker_2.blockSignals(False)
            if "multi_text" in data and data["multi_text"]:
                self.txt_multi_content.setPlainText(str(data["multi_text"]))
            if "speaker_pause" in data:
                try:
                    self.slider_multi_pause.setValue(int(round(float(data["speaker_pause"]) * 10)))
                except Exception:
                    pass
            if "multi_split" in data:
                is_split = bool(data["multi_split"])
                self.chk_multi_split.setChecked(is_split)
                self.chk_multi_merge.setChecked(not is_split)
            elif "multi_merge" in data:
                is_merge = bool(data["multi_merge"])
                self.chk_multi_merge.setChecked(is_merge)
                self.chk_multi_split.setChecked(not is_merge)
            if "multi_naming" in data:
                try:
                    self.cb_multi_naming.setCurrentIndex(int(data["multi_naming"]))
                except Exception:
                    pass
            if "multi_queue_next_to_source" in data and hasattr(self, "chk_multi_queue_next_to_source"):
                self.chk_multi_queue_next_to_source.setChecked(bool(data["multi_queue_next_to_source"]))
        elif index == 3:
            self.txt_studio_script.clear()
            if "studio_roster" in data and isinstance(data["studio_roster"], list) and data["studio_roster"]:
                self.table_studio_roster.setRowCount(0)
                for char in data["studio_roster"]:
                    self.add_studio_roster_row(
                        char_id=char.get("id"),
                        name=char.get("name", ""),
                        voice=char.get("voice", ""),
                        speed=char.get("speed", 1.0),
                        instruct=char.get("instruct", ""),
                        save_config=False
                    )
                self.table_studio_roster.scrollToTop()
            self.update_studio_stats()
            if "studio_naming" in data:
                try:
                    self.cb_studio_naming.setCurrentIndex(int(data["studio_naming"]))
                except Exception:
                    pass
            if "studio_merge" in data:
                self.chk_studio_merge.setChecked(bool(data["studio_merge"]))
            if "studio_pause" in data:
                try:
                    self.spin_studio_pause.setValue(float(data["studio_pause"]))
                except Exception:
                    pass

    def switch_tab(self, index):
        if (hasattr(self, 'synth_worker') and self.synth_worker.isRunning()) or \
           (hasattr(self, 'srt_worker') and self.srt_worker.isRunning()) or \
           (hasattr(self, 'multi_worker') and self.multi_worker.isRunning()) or \
           (hasattr(self, 'studio_worker') and self.studio_worker and self.studio_worker.isRunning()) or \
           getattr(self, 'is_queue_running', False) or \
           getattr(self, 'is_srt_queue_running', False) or \
           getattr(self, 'is_multi_queue_running', False):
            return
        self.ensure_tab_built(index)
        self.tabs.setCurrentIndex(index)
        self.btn_tab_clone.setChecked(index == 0)
        self.btn_tab_srt.setChecked(index == 1)
        self.btn_tab_multi.setChecked(index == 2)
        if hasattr(self, 'btn_tab_studio'):
            self.btn_tab_studio.setChecked(index == 3)

    def open_create_voice_modal(self):
        w = self.window()
        if w and hasattr(w, "open_create_voice_dialog"):
            w.open_create_voice_dialog()

    def open_voice_library_modal(self, target_combo=None):
        w = self.window()
        if w and hasattr(w, "open_voice_library_dialog"):
            w.open_voice_library_dialog(target_combobox=target_combo)

    def apply_voice_from_library(self, voice_name: str):
        if not voice_name:
            return
        self.saved_voice_name = voice_name
        self.refresh_created_voices(newly_created_voice=voice_name)
        if hasattr(self, 'cb_created_voice'):
            self.cb_created_voice.setCurrentText(voice_name)
        if 1 in self._built_tabs and hasattr(self, 'cb_srt_created_voice'):
            self.cb_srt_created_voice.setCurrentText(voice_name)

    def _scan_voices_on_disk(self) -> list:
        voices_dir = os.path.join("user_data", "omnivoice", "voices")
        os.makedirs(voices_dir, exist_ok=True)
        pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
        try:
            pt_files.sort(key=lambda f: os.path.getmtime(os.path.join(voices_dir, f)), reverse=True)
        except Exception:
            pass
        return [os.path.splitext(f)[0] for f in pt_files]

    def refresh_created_voices(self, newly_created_voice="", use_cached: bool = False):
        if isinstance(newly_created_voice, bool):
            newly_created_voice = ""
        if use_cached and getattr(self, "_cached_voice_names", None) is not None:
            voices = list(self._cached_voice_names)
        else:
            voices = self._scan_voices_on_disk()
            self._cached_voice_names = list(voices)
        if newly_created_voice and newly_created_voice in voices:
            voices.remove(newly_created_voice)
            voices.insert(0, newly_created_voice)
        
        cur_cv = self.cb_created_voice.currentText() if hasattr(self, 'cb_created_voice') else ""
        if not cur_cv and hasattr(self, 'saved_voice_name') and self.saved_voice_name:
            cur_cv = self.saved_voice_name

        if hasattr(self, 'cb_created_voice'):
            self.cb_created_voice.blockSignals(True)
            self.cb_created_voice.clear()
            self.cb_created_voice.addItems(voices)
            if cur_cv in voices:
                self.cb_created_voice.setCurrentText(cur_cv)
            elif voices:
                self.cb_created_voice.setCurrentIndex(0)
            self.cb_created_voice.blockSignals(False)

        if 1 in self._built_tabs:
            cur_srt = self.cb_srt_created_voice.currentText() if hasattr(self, 'cb_srt_created_voice') else ""
            if not cur_srt and hasattr(self, 'saved_voice_name') and self.saved_voice_name:
                cur_srt = self.saved_voice_name
            if hasattr(self, 'cb_srt_created_voice'):
                self.cb_srt_created_voice.blockSignals(True)
                self.cb_srt_created_voice.clear()
                self.cb_srt_created_voice.addItems(voices)
                if cur_srt in voices:
                    self.cb_srt_created_voice.setCurrentText(cur_srt)
                elif voices:
                    self.cb_srt_created_voice.setCurrentIndex(0)
                self.cb_srt_created_voice.blockSignals(False)

        if 2 in self._built_tabs:
            cur_spk1 = self.cb_multi_speaker_1.currentText() if hasattr(self, 'cb_multi_speaker_1') else ""
            if not cur_spk1 and hasattr(self, 'saved_speaker_1') and self.saved_speaker_1:
                cur_spk1 = self.saved_speaker_1

            cur_spk2 = self.cb_multi_speaker_2.currentText() if hasattr(self, 'cb_multi_speaker_2') else ""
            if not cur_spk2 and hasattr(self, 'saved_speaker_2') and self.saved_speaker_2:
                cur_spk2 = self.saved_speaker_2

            if hasattr(self, 'cb_multi_speaker_1'):
                self.cb_multi_speaker_1.blockSignals(True)
                self.cb_multi_speaker_1.clear()
                self.cb_multi_speaker_1.addItems(voices)
                if cur_spk1 in voices:
                    self.cb_multi_speaker_1.setCurrentText(cur_spk1)
                elif voices:
                    self.cb_multi_speaker_1.setCurrentIndex(0)
                self.cb_multi_speaker_1.blockSignals(False)

            if hasattr(self, 'cb_multi_speaker_2'):
                self.cb_multi_speaker_2.blockSignals(True)
                self.cb_multi_speaker_2.clear()
                self.cb_multi_speaker_2.addItems(voices)
                if cur_spk2 in voices:
                    self.cb_multi_speaker_2.setCurrentText(cur_spk2)
                elif len(voices) > 1:
                    self.cb_multi_speaker_2.setCurrentIndex(1)
                elif voices:
                    self.cb_multi_speaker_2.setCurrentIndex(0)
                self.cb_multi_speaker_2.blockSignals(False)

        if hasattr(self, 'cross_lingual_widget'):
            self.cross_lingual_widget.refresh_source_voices(newly_created_voice=newly_created_voice)

        if 3 in self._built_tabs and hasattr(self, 'refresh_studio_roster_voices'):
            self.refresh_studio_roster_voices(voices)

    def browse_output(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất âm thanh", self.txt_output_wav.text())
        if dir_path:
            self.txt_output_wav.setText(dir_path)
            if 1 in self._built_tabs and hasattr(self, 'txt_srt_output_wav'):
                self.txt_srt_output_wav.setText(dir_path)
            self.save_parent_workflows()

    def browse_ref_audio(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Chọn file âm thanh mẫu", "", "Audio Files (*.wav *.mp3 *.flac *.ogg *.m4a)")
        if file_path:
            self.txt_ref_audio.setText(file_path)

    def open_output_folder(self):
        folder = self.txt_output_wav.text()
        if os.path.exists(folder):
            os.startfile(folder)
        else:
            QMessageBox.warning(self, "Warning", "Thư mục output chưa tồn tại.")

    def open_last_output(self):
        if self.last_output_path and os.path.exists(self.last_output_path):
            os.startfile(self.last_output_path)
        else:
            QMessageBox.warning(self, "Warning", "Chưa có file output nào được tạo trong session này.")

    def set_action_buttons_enabled(self, enabled: bool):
        if hasattr(self, 'btn_generate'):
            self.btn_generate.setEnabled(enabled)
        if hasattr(self, 'btn_create_voice'):
            self.btn_create_voice.setEnabled(enabled)
        if 1 in self._built_tabs and hasattr(self, 'btn_srt_generate'):
            self.btn_srt_generate.setEnabled(enabled)

        # Multi-speaker tab controls
        if 2 in self._built_tabs:
            if hasattr(self, 'txt_multi_content'):
                self.txt_multi_content.setReadOnly(not enabled)
            if hasattr(self, 'cb_multi_speaker_1'):
                self.cb_multi_speaker_1.setEnabled(enabled)
            if hasattr(self, 'cb_multi_speaker_2'):
                self.cb_multi_speaker_2.setEnabled(enabled)
            if hasattr(self, 'txt_multi_output_wav'):
                self.txt_multi_output_wav.setEnabled(enabled)
            if hasattr(self, 'btn_multi_output_browse'):
                self.btn_multi_output_browse.setEnabled(enabled)
            if hasattr(self, 'grp_multi_settings'):
                self.grp_multi_settings.setEnabled(enabled)
            if hasattr(self, 'grp_multi_export_opts'):
                self.grp_multi_export_opts.setEnabled(enabled)
            if hasattr(self, 'btn_multi_generate'):
                self.btn_multi_generate.setEnabled(enabled)
            if hasattr(self, 'btn_insert_spk1'):
                self.btn_insert_spk1.setEnabled(enabled)
            if hasattr(self, 'btn_insert_spk2'):
                self.btn_insert_spk2.setEnabled(enabled)

    def update_char_count(self):
        cnt = len(self.txt_synth_text.toPlainText())
        self.lbl_char_count.setText(f"Character: {cnt:,}")

    def set_controls_enabled(self, enabled: bool):
        # 0. Tab navigation buttons lock (Prevent switching while running)
        if hasattr(self, 'btn_tab_clone'):
            self.btn_tab_clone.setEnabled(enabled)
        if hasattr(self, 'btn_tab_srt'):
            self.btn_tab_srt.setEnabled(enabled)
        if hasattr(self, 'btn_tab_multi'):
            self.btn_tab_multi.setEnabled(enabled)
        if hasattr(self, 'btn_tab_studio'):
            self.btn_tab_studio.setEnabled(enabled)

        # Voice clone tab controls
        if hasattr(self, 'txt_synth_text'):
            self.txt_synth_text.setReadOnly(not enabled)
        if hasattr(self, 'cb_created_voice'):
            self.cb_created_voice.setEnabled(enabled)
        if hasattr(self, 'btn_refresh_voice'):
            self.btn_refresh_voice.setEnabled(enabled)
        if hasattr(self, 'btn_add_voice_quick'):
            self.btn_add_voice_quick.setEnabled(enabled)
        if hasattr(self, 'txt_instruct'):
            self.txt_instruct.setEnabled(enabled)
        if hasattr(self, 'txt_output_wav'):
            self.txt_output_wav.setEnabled(enabled)
        if hasattr(self, 'btn_output_browse'):
            self.btn_output_browse.setEnabled(enabled)
        if hasattr(self, 'grp_gen_settings'):
            self.grp_gen_settings.setEnabled(enabled)
        if hasattr(self, 'grp_clone_export_opts'):
            self.grp_clone_export_opts.setEnabled(enabled)
        if hasattr(self, 'btn_generate'):
            self.btn_generate.setEnabled(enabled)

        # Batch Script Queue controls
        if hasattr(self, 'btn_start_queue'):
            self.btn_start_queue.setEnabled(enabled and not getattr(self, 'is_queue_running', False))
        if hasattr(self, 'btn_add_queue_files'):
            self.btn_add_queue_files.setEnabled(enabled and not getattr(self, 'is_queue_running', False))
        if hasattr(self, 'btn_add_queue_folder'):
            self.btn_add_queue_folder.setEnabled(enabled and not getattr(self, 'is_queue_running', False))
        if hasattr(self, 'btn_remove_queue_selected'):
            self.btn_remove_queue_selected.setEnabled(enabled and not getattr(self, 'is_queue_running', False))
        if hasattr(self, 'btn_clear_queue'):
            self.btn_clear_queue.setEnabled(enabled and not getattr(self, 'is_queue_running', False))

        # Voice SRT tab controls
        if 1 in self._built_tabs:
            if hasattr(self, 'txt_srt_content'):
                self.txt_srt_content.setReadOnly(not enabled)
            if hasattr(self, 'btn_browse_srt'):
                self.btn_browse_srt.setEnabled(enabled)
            if hasattr(self, 'cb_srt_created_voice'):
                self.cb_srt_created_voice.setEnabled(enabled)
            if hasattr(self, 'btn_srt_refresh_voice'):
                self.btn_srt_refresh_voice.setEnabled(enabled)
            if hasattr(self, 'txt_srt_output_wav'):
                self.txt_srt_output_wav.setEnabled(enabled)
            if hasattr(self, 'btn_srt_output_browse'):
                self.btn_srt_output_browse.setEnabled(enabled)
            if hasattr(self, 'grp_srt_settings'):
                self.grp_srt_settings.setEnabled(enabled)
            if hasattr(self, 'grp_srt_export_opts'):
                self.grp_srt_export_opts.setEnabled(enabled)
            if hasattr(self, 'btn_srt_generate'):
                self.btn_srt_generate.setEnabled(enabled)

            # Batch Subtitle Queue (.srt) controls
            if hasattr(self, 'btn_start_srt_queue'):
                self.btn_start_srt_queue.setEnabled(enabled and not getattr(self, 'is_srt_queue_running', False))
            if hasattr(self, 'btn_add_srt_queue_files'):
                self.btn_add_srt_queue_files.setEnabled(enabled and not getattr(self, 'is_srt_queue_running', False))
            if hasattr(self, 'btn_add_srt_queue_folder'):
                self.btn_add_srt_queue_folder.setEnabled(enabled and not getattr(self, 'is_srt_queue_running', False))
            if hasattr(self, 'btn_remove_srt_queue_selected'):
                self.btn_remove_srt_queue_selected.setEnabled(enabled and not getattr(self, 'is_srt_queue_running', False))
            if hasattr(self, 'btn_clear_srt_queue'):
                self.btn_clear_srt_queue.setEnabled(enabled and not getattr(self, 'is_srt_queue_running', False))

        # Multi-speaker tab controls
        if 2 in self._built_tabs:
            if hasattr(self, 'txt_multi_content'):
                self.txt_multi_content.setReadOnly(not enabled)
            if hasattr(self, 'cb_multi_speaker_1'):
                self.cb_multi_speaker_1.setEnabled(enabled)
            if hasattr(self, 'cb_multi_speaker_2'):
                self.cb_multi_speaker_2.setEnabled(enabled)
            if hasattr(self, 'btn_multi_refresh_voice'):
                self.btn_multi_refresh_voice.setEnabled(enabled)
            if hasattr(self, 'txt_multi_output_wav'):
                self.txt_multi_output_wav.setEnabled(enabled)
            if hasattr(self, 'btn_multi_output_browse'):
                self.btn_multi_output_browse.setEnabled(enabled)
            if hasattr(self, 'grp_multi_settings'):
                self.grp_multi_settings.setEnabled(enabled)
            if hasattr(self, 'grp_multi_export_opts'):
                self.grp_multi_export_opts.setEnabled(enabled)
            if hasattr(self, 'btn_multi_generate'):
                self.btn_multi_generate.setEnabled(enabled)
            if hasattr(self, 'btn_insert_spk1'):
                self.btn_insert_spk1.setEnabled(enabled)
            if hasattr(self, 'btn_insert_spk2'):
                self.btn_insert_spk2.setEnabled(enabled)

            # Batch Multi-speaker Queue (.txt) controls
            if hasattr(self, 'btn_start_multi_queue'):
                self.btn_start_multi_queue.setEnabled(enabled and not getattr(self, 'is_multi_queue_running', False))
            if hasattr(self, 'btn_add_multi_queue_files'):
                self.btn_add_multi_queue_files.setEnabled(enabled and not getattr(self, 'is_multi_queue_running', False))
            if hasattr(self, 'btn_add_multi_queue_folder'):
                self.btn_add_multi_queue_folder.setEnabled(enabled and not getattr(self, 'is_multi_queue_running', False))
            if hasattr(self, 'btn_remove_multi_queue_selected'):
                self.btn_remove_multi_queue_selected.setEnabled(enabled and not getattr(self, 'is_multi_queue_running', False))
            if hasattr(self, 'btn_clear_multi_queue'):
                self.btn_clear_multi_queue.setEnabled(enabled and not getattr(self, 'is_multi_queue_running', False))

        # Multi-speaker Studio controls
        if 3 in self._built_tabs:
            if hasattr(self, 'txt_studio_script'):
                self.txt_studio_script.setReadOnly(not enabled)
            if hasattr(self, 'table_studio_roster'):
                self.table_studio_roster.setEnabled(enabled)
            if hasattr(self, 'btn_studio_add_char'):
                self.btn_studio_add_char.setEnabled(enabled)
            if hasattr(self, 'btn_studio_auto_detect'):
                self.btn_studio_auto_detect.setEnabled(enabled)
            if hasattr(self, 'btn_studio_sync_speed'):
                self.btn_studio_sync_speed.setEnabled(enabled)
            if hasattr(self, 'btn_studio_open_lib'):
                self.btn_studio_open_lib.setEnabled(enabled)
            if hasattr(self, 'btn_studio_reset_chars'):
                self.btn_studio_reset_chars.setEnabled(enabled)
            if hasattr(self, 'btn_studio_refresh_voices'):
                self.btn_studio_refresh_voices.setEnabled(enabled)
            if hasattr(self, 'cb_studio_naming'):
                self.cb_studio_naming.setEnabled(enabled)
            if hasattr(self, 'chk_studio_merge'):
                self.chk_studio_merge.setEnabled(enabled)
            if hasattr(self, 'spin_studio_pause'):
                self.spin_studio_pause.setEnabled(enabled)
            if hasattr(self, 'txt_studio_output_wav'):
                self.txt_studio_output_wav.setEnabled(enabled)
            if hasattr(self, 'btn_studio_output_browse'):
                self.btn_studio_output_browse.setEnabled(enabled)
            if hasattr(self, 'btn_studio_generate'):
                self.btn_studio_generate.setEnabled(enabled)

        # Colab controls
        if hasattr(self, 'txt_colab_url'):
            self.txt_colab_url.setEnabled(enabled)
        if hasattr(self, 'btn_colab_connect'):
            self.btn_colab_connect.setEnabled(enabled)

        # Reset Stop buttons if enabled is True
        if enabled:
            if hasattr(self, 'btn_stop'):
                self.btn_stop.setEnabled(False)
            if hasattr(self, 'btn_stop_queue'):
                self.btn_stop_queue.setEnabled(False)
            if 1 in self._built_tabs and hasattr(self, 'btn_srt_stop'):
                self.btn_srt_stop.setEnabled(False)
            if 1 in self._built_tabs and hasattr(self, 'btn_stop_srt_queue'):
                self.btn_stop_srt_queue.setEnabled(False)
            if 2 in self._built_tabs and hasattr(self, 'btn_multi_stop'):
                self.btn_multi_stop.setEnabled(False)
            if 2 in self._built_tabs and hasattr(self, 'btn_stop_multi_queue'):
                self.btn_stop_multi_queue.setEnabled(False)
            if 3 in self._built_tabs and hasattr(self, 'btn_studio_stop'):
                self.btn_studio_stop.setEnabled(False)

    def update_elapsed(self):
        if self.start_time:
            elapsed = int(time.time() - self.start_time)
            mins, secs = divmod(elapsed, 60)
            self.lbl_elapsed.setText(f"Elapsed: {mins:02d}:{secs:02d}")

    def update_fake_progress(self):
        if self.fake_progress_val < 95:
            increment = max(1, (95 - self.fake_progress_val) // 10)
            self.fake_progress_val += increment
            self.progress_overall.setValue(self.fake_progress_val)
            self.lbl_overall_val.setText(f"{self.fake_progress_val}%")

    def on_synth_progress(self, percent, phase, status_msg):
        self.lbl_overall.setText(f"Overall: {status_msg}")
        self.progress_overall.setValue(percent)
        self.lbl_overall_val.setText(f"{percent}%")
        self.status_updated.emit(self.workflow_id, "running", f"{percent}%")

    def _resolve_queue_output_paths(
        self,
        item: dict,
        fallback_dir: str,
        next_to_source: bool,
        split_files: bool,
    ):
        """Tính thư mục xuất & đường dẫn file Master cho từng kịch bản trong Hàng Chờ."""
        src_path = str(item.get("file_path", "") or "").strip()
        src_dir = os.path.dirname(src_path) if src_path else ""
        base_root = src_dir if (next_to_source and src_dir) else (fallback_dir or self.default_output_dir)
        base_name = os.path.splitext(item.get("filename", "") or "output")[0]
        out_file = os.path.join(base_root, f"{base_name}.wav")
        worker_dir = os.path.join(base_root, base_name) if split_files else base_root
        return base_root, worker_dir, out_file

    def _format_queue_display_name(self, queue_items: list, item: dict) -> str:
        """Hiển thị tên file; tự động lùi thêm cấp thư mục cha nếu trùng tên file lẫn tên thư mục ngay trên nó (VD: .../tap-1/script/02.txt)."""
        fname = str(item.get("filename", "") or "")
        dup_items = [it for it in queue_items if it.get("filename") == fname]
        if len(dup_items) <= 1:
            return fname

        def _parent_parts(fp: str) -> list:
            p_dir = os.path.dirname(os.path.normpath(str(fp or "")))
            parts = []
            while p_dir:
                base = os.path.basename(p_dir)
                if not base:
                    break
                parts.append(base)
                nxt = os.path.dirname(p_dir)
                if nxt == p_dir:
                    break
                p_dir = nxt
            return parts

        cur_parts = _parent_parts(item.get("file_path", ""))
        if not cur_parts:
            return fname

        distinct_dirs = {
            os.path.normcase(os.path.dirname(os.path.normpath(str(it.get("file_path", "") or ""))))
            for it in dup_items
        }
        max_depth = max((len(_parent_parts(it.get("file_path", ""))) for it in dup_items), default=1)
        chosen_depth = 1
        for depth in range(1, min(max_depth, 4) + 1):
            labels_at_depth = {
                "/".join(reversed(_parent_parts(it.get("file_path", ""))[:depth]))
                for it in dup_items
            }
            chosen_depth = depth
            if len(labels_at_depth) >= len(distinct_dirs):
                break

        tag = "/".join(reversed(cur_parts[:chosen_depth]))
        return f"{fname} · [{tag}]" if tag else fname

    def _open_queue_item_folder(self, queue_items: list, table_widget, fallback_dir: str):
        """Mở Explorer đúng thư mục kết quả của dòng đang chọn hoặc dòng hoàn tất gần nhất."""
        target_dir = ""
        if table_widget is not None:
            rows = sorted(set(idx.row() for idx in table_widget.selectedIndexes()))
            if rows and 0 <= rows[0] < len(queue_items):
                sel = queue_items[rows[0]]
                target_dir = sel.get("out_dir") or (
                    os.path.dirname(sel["out_file"]) if sel.get("out_file") else ""
                ) or (os.path.dirname(sel["file_path"]) if sel.get("file_path") else "")
        if not target_dir:
            for it in reversed(queue_items):
                if it.get("out_dir") or it.get("out_file"):
                    target_dir = it.get("out_dir") or os.path.dirname(it["out_file"])
                    break
        if not target_dir and queue_items:
            target_dir = os.path.dirname(str(queue_items[0].get("file_path", "") or ""))
        target_dir = target_dir or fallback_dir or self.default_output_dir
        os.makedirs(target_dir, exist_ok=True)
        os.startfile(target_dir)

    def _reset_qa_review_state(self):
        """Xóa trạng thái QA của kịch bản cũ ngay khi bắt đầu gen kịch bản mới."""
        self._last_generated_records = []
        self._last_synth_kwargs = {}
        self._last_synced_srt_path = ""
        self._last_pause_sec = 0.0
        self._last_master_wav_path = ""
        if hasattr(self, "btn_qa_review"):
            self.btn_qa_review.setEnabled(False)
            self.btn_qa_review.setText("🛡️ Duyệt Câu Lỗi (QA)")
            self.btn_qa_review.setStyleSheet("")

    @staticmethod
    def _record_source_id(rec: dict) -> str:
        return str(rec.get("source_key") or rec.get("source_label") or "").strip()

    def _refresh_qa_review_button(self):
        """Đồng bộ nhãn & màu nút Duyệt Câu Lỗi (QA) theo trạng thái self._last_generated_records."""
        if not hasattr(self, "btn_qa_review"):
            return
        total_recs = len(self._last_generated_records)
        if total_recs == 0:
            self.btn_qa_review.setEnabled(False)
            self.btn_qa_review.setText("🛡️ Duyệt Câu Lỗi (QA)")
            self.btn_qa_review.setStyleSheet("")
            return
        total_warns = sum(1 for r in self._last_generated_records if r.get("qa_reasons"))
        sources = {
            sid for sid in (self._record_source_id(r) for r in self._last_generated_records) if sid
        }
        file_suffix = f" ({len(sources)} file)" if len(sources) > 1 else ""
        self.btn_qa_review.setEnabled(True)
        if total_warns > 0:
            self.btn_qa_review.setText(f"🛡️ Sửa {total_warns} Câu QA{file_suffix}")
            self.btn_qa_review.setStyleSheet(
                "background-color: rgba(245, 158, 11, 0.22); color: #f59e0b; "
                "border: 1px solid rgba(245, 158, 11, 0.6); font-weight: 700;"
            )
        else:
            self.btn_qa_review.setText(f"🛡️ Duyệt {total_recs} Câu{file_suffix}")
            self.btn_qa_review.setStyleSheet("")

    def _retain_qa_review_sources(self, allowed_keys: set):
        """Chỉ giữ lại các record QA thuộc tập nguồn đang hoàn thành trong hàng chờ."""
        if not allowed_keys or not self._last_generated_records:
            self._reset_qa_review_state()
            return
        kept = [r for r in self._last_generated_records if self._record_source_id(r) in allowed_keys]
        if not kept:
            self._reset_qa_review_state()
            return
        self._last_generated_records = kept
        self._refresh_qa_review_button()

    def _update_qa_review_from_worker(
        self,
        worker,
        master_wav_path: str = "",
        append: bool = False,
        source_label: str = "",
        source_key: str = "",
    ):
        """Nạp hoặc tích lũy danh sách câu vừa gen xong (1 file hoặc nhiều file Hàng Chờ) vào nút Duyệt QA."""
        if worker is None:
            return
        gen_records = getattr(worker, "generated_records", []) or []
        synced_srt = getattr(worker, "synced_srt_path", "") or ""
        if not gen_records:
            return
        worker_kwargs = dict(getattr(worker, "kwargs", {}) or {})
        pause_sec = float(getattr(worker, "pause_duration", 0.0) or 0.0)
        eff_key = str(source_key or source_label or master_wav_path or synced_srt or "__single__").strip()
        eff_label = str(source_label or (os.path.basename(master_wav_path) if master_wav_path else "Kịch bản hiện tại")).strip()

        enriched = []
        for rec in gen_records:
            r_copy = dict(rec)
            r_copy["file_synced_srt_path"] = synced_srt
            r_copy["file_master_wav_path"] = master_wav_path or ""
            r_copy["file_pause_sec"] = pause_sec
            r_copy["file_synth_kwargs"] = worker_kwargs
            r_copy["source_key"] = eff_key
            r_copy["source_label"] = eff_label
            enriched.append(r_copy)

        if append and self._last_generated_records:
            # Nếu file này vừa được chạy lại, thay thế bản cũ của đúng file đó và giữ nguyên tất cả file khác
            retained = [r for r in self._last_generated_records if self._record_source_id(r) != eff_key]
            retained.extend(enriched)
            self._last_generated_records = retained
        else:
            self._last_generated_records = list(enriched)
            self._last_synth_kwargs = worker_kwargs
            self._last_synced_srt_path = synced_srt
            self._last_pause_sec = pause_sec
            self._last_master_wav_path = master_wav_path or ""

        if not self._last_synth_kwargs:
            self._last_synth_kwargs = worker_kwargs

        self._refresh_qa_review_button()

    def open_qa_review_dialog(self, checked: bool = False):
        if not self._last_generated_records:
            QMessageBox.information(self, "Duyệt Câu (QA)", "Chưa có danh sách câu tách lẻ nào trong phiên hiện tại.")
            return
        dlg = QAReviewDialog(
            records=self._last_generated_records,
            colab_client=self.colab_client,
            synth_kwargs=self._last_synth_kwargs,
            synced_srt_path=self._last_synced_srt_path,
            pause_sec=self._last_pause_sec,
            master_wav_path=self._last_master_wav_path,
            parent=self.window(),
        )
        if hasattr(dlg, "records_updated"):
            dlg.records_updated.connect(self._refresh_qa_review_button)
        dlg.exec()
        self._last_generated_records = list(dlg.records)
        self._refresh_qa_review_button()

    def on_synth_finished(self, waveform, sr, error):
        self.elapsed_timer.stop()
        self.set_controls_enabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_overall.setValue(100)
        self.lbl_overall_val.setText("100%")
        self.lbl_overall.setText("Overall: Idle")
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if error:
            if error != "Stopped by user":
                self.log(f"Lỗi tạo giọng: {error}")
                self.status_updated.emit(self.workflow_id, "error", str(error))
                QMessageBox.critical(self.window(), f"❌ Thất Bại · {self.workflow_name}", f"[{self.workflow_name}] Gặp lỗi khi tạo giọng:\n{error}")
        else:
            gen_files = getattr(self.synth_worker, "generated_files", []) if hasattr(self, "synth_worker") else []
            gen_records = getattr(self.synth_worker, "generated_records", []) if hasattr(self, "synth_worker") else []
            synced_srt = getattr(self.synth_worker, "synced_srt_path", "") if hasattr(self, "synth_worker") else ""
            qa_warnings = getattr(self.synth_worker, "qa_warnings", []) if hasattr(self, "synth_worker") else []
            if synced_srt:
                self.log(f"📝 [SRT] Đã tự động xuất phụ đề khớp từng mili-giây: {os.path.basename(synced_srt)}")
            qa_summary_note = ""
            total_qa_c = len(gen_files) if gen_files else len(gen_records)
            if qa_warnings:
                warn_items_str = ", ".join(
                    f"#{w['seq']} ({','.join(w.get('reasons', [])[:2])})"
                    for w in qa_warnings[:10]
                )
                if len(qa_warnings) > 10:
                    warn_items_str += f", ... (+{len(qa_warnings) - 10} câu)"
                self.log(f"⚠️ [Auto-QA] Còn {len(qa_warnings)} câu chưa đạt tuyệt đối (bấm '🛡️ Sửa Câu QA' để nghe & gen lại riêng): {warn_items_str}")
                qa_summary_note = (
                    f"\n\n⚠️ Auto-QA gợi ý nghe lại {len(qa_warnings)} câu:\n{warn_items_str}\n"
                    "👉 Bấm nút '🛡️ Sửa Câu QA' ở góc dưới phải để nghe & tạo lại riêng từng câu trong 2 giây!"
                )
            elif total_qa_c and (hasattr(self, "chk_auto_qa") and self.chk_auto_qa.isChecked()):
                self.log(f"🛡️ [Auto-QA] 100% ({total_qa_c}/{total_qa_c}) câu đã vượt qua kiểm duyệt sạch & chuẩn hóa -14 LUFS!")
            out_folder = self.txt_output_wav.text().strip() or self.default_output_dir
            try:
                os.makedirs(out_folder, exist_ok=True)
                out_file = ""
                if len(waveform) > 0:
                    out_file = os.path.join(out_folder, f"clone_{int(time.time())}.wav")
                    sf.write(out_file, waveform, sr)
                    self.last_output_path = out_file
                elif gen_files:
                    self.last_output_path = gen_files[0]

                if hasattr(self, "synth_worker"):
                    for _pm in (getattr(self.synth_worker, "perf_summaries", []) or []):
                        self.log(_pm)
                    self._update_qa_review_from_worker(self.synth_worker, master_wav_path=out_file)

                if gen_files and out_file:
                    self.log(f"✅ Tạo giọng thành công! Đã tách {len(gen_files)} file lẻ và lưu file tổng: {out_file}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files + Master")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã xuất thành công {len(gen_files)} file voice tách lẻ và 1 file tổng Master!\n\n"
                        f"📁 File Master:\n{out_file}{qa_summary_note}"
                    )
                elif gen_files:
                    self.log(f"✅ Tách lẻ giọng thành công ({len(gen_files)} files) tại: {out_folder}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tách lẻ thành công {len(gen_files)} file voice riêng biệt!\n\n"
                        f"📁 Thư mục lưu:\n{out_folder}{qa_summary_note}"
                    )
                elif out_file:
                    detail_msg = (
                        f" (đã xử lý từng câu qua Auto-QA · {len(gen_records)} câu)"
                        if gen_records
                        else ""
                    )
                    self.log(f"✅ Tạo giọng thành công{detail_msg}! Đã lưu: {out_file}")
                    self.status_updated.emit(self.workflow_id, "done", os.path.basename(out_file))
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tạo âm thanh thành công{detail_msg}!\n\n"
                        f"📁 File đã lưu tại:\n{out_file}{qa_summary_note}"
                    )
            except Exception as e:
                self.log(f"Lỗi lưu file: {e}")
                QMessageBox.critical(self.window(), f"❌ Lỗi Lưu File · {self.workflow_name}", f"[{self.workflow_name}] Lỗi lưu file:\n{e}")

    def to_dict(self):
        pending = getattr(self, "_pending_tab_data", {}) or {}
        voice_val = ""
        if hasattr(self, 'cb_created_voice') and self.cb_created_voice.count() > 0:
            voice_val = self.cb_created_voice.currentText().strip()
        elif hasattr(self, 'saved_voice_name') and self.saved_voice_name:
            voice_val = self.saved_voice_name

        if 2 in self._built_tabs:
            spk1_val = self.cb_multi_speaker_1.currentText().strip() if self.cb_multi_speaker_1.count() > 0 else self.saved_speaker_1
            spk2_val = self.cb_multi_speaker_2.currentText().strip() if self.cb_multi_speaker_2.count() > 0 else self.saved_speaker_2
            multi_text_val = self.txt_multi_content.toPlainText()
            pause_val = round(self.slider_multi_pause.value() / 10.0, 2)
            multi_merge_val = self.chk_multi_merge.isChecked()
            multi_split_val = self.chk_multi_split.isChecked()
            multi_naming_val = self.cb_multi_naming.currentIndex()
        else:
            voices = getattr(self, "_cached_voice_names", []) or []
            spk1_val = self.saved_speaker_1 or pending.get("speaker_1_voice", voices[0] if voices else "")
            spk2_val = self.saved_speaker_2 or pending.get("speaker_2_voice", voices[1] if len(voices) > 1 else spk1_val)
            multi_text_val = str(pending.get("multi_text", ""))
            pause_val = float(pending.get("speaker_pause", 0.4))
            multi_split_val = bool(pending.get("multi_split", False))
            multi_merge_val = not multi_split_val if "multi_split" in pending else bool(pending.get("multi_merge", True))
            multi_naming_val = int(pending.get("multi_naming", 0))

        studio_script_val = ""

        if 3 in self._built_tabs:
            studio_roster_val = self.get_studio_roster_data()
            studio_naming_val = self.cb_studio_naming.currentIndex()
            studio_merge_val = self.chk_studio_merge.isChecked()
            studio_pause_val = float(self.spin_studio_pause.value())
        else:
            studio_roster_val = pending.get("studio_roster", [])
            studio_naming_val = int(pending.get("studio_naming", 0))
            studio_merge_val = bool(pending.get("studio_merge", True))
            studio_pause_val = float(pending.get("studio_pause", 0.40))

        clone_merge_val = self.chk_clone_merge.isChecked() if hasattr(self, 'chk_clone_merge') else True
        clone_split_val = self.chk_clone_split.isChecked() if hasattr(self, 'chk_clone_split') else False
        clone_split_mode_val = (
            self.cb_clone_split_mode.currentData()
            if (hasattr(self, 'cb_clone_split_mode') and self.cb_clone_split_mode.currentData() in ("sentence", "line"))
            else "sentence"
        )
        clone_naming_val = self.cb_clone_naming.currentIndex() if hasattr(self, 'cb_clone_naming') else 0

        if 1 in self._built_tabs:
            srt_merge_val = self.chk_srt_merge.isChecked()
            srt_split_val = self.chk_srt_split.isChecked()
            srt_naming_val = self.cb_srt_naming.currentIndex()
        else:
            srt_split_val = bool(pending.get("srt_split", False))
            srt_merge_val = not srt_split_val if "srt_split" in pending else bool(pending.get("srt_merge", True))
            srt_naming_val = int(pending.get("srt_naming", 0))

        return {
            "id": self.workflow_id,
            "name": self.workflow_name,
            "voice_name": voice_val,
            "speaker_1_voice": spk1_val,
            "speaker_2_voice": spk2_val,
            "multi_text": multi_text_val,
            "speaker_pause": pause_val,
            "clone_merge": clone_merge_val,
            "clone_split": clone_split_val,
            "clone_split_mode": clone_split_mode_val,
            "clone_naming": clone_naming_val,
            "srt_merge": srt_merge_val,
            "srt_split": srt_split_val,
            "srt_naming": srt_naming_val,
            "multi_merge": multi_merge_val,
            "multi_split": multi_split_val,
            "multi_naming": multi_naming_val,
            "studio_script": studio_script_val,
            "studio_roster": studio_roster_val,
            "studio_naming": studio_naming_val,
            "studio_merge": studio_merge_val,
            "studio_pause": studio_pause_val,
            "output_dir": self.txt_output_wav.text().strip(),
            "steps": self.slider_steps.value(),
            "speed": round(self.slider_speed.value() / 100.0, 2),
            "guidance": round(self.slider_guidance.value() / 10.0, 2) if hasattr(self, "slider_guidance") else 2.0,
            "t_shift": round(self.slider_t_shift.value() / 100.0, 2) if hasattr(self, "slider_t_shift") else 0.10,
            "layer_penalty": round(self.slider_layer_penalty.value() / 10.0, 2) if hasattr(self, "slider_layer_penalty") else 5.0,
            "pos_temp": round(self.slider_pos_temp.value() / 10.0, 2) if hasattr(self, "slider_pos_temp") else 1.5,
            "class_temp": round(self.slider_class_temp.value() / 100.0, 2) if hasattr(self, "slider_class_temp") else 0.0,
            "auto_qa": self.chk_auto_qa.isChecked() if hasattr(self, "chk_auto_qa") else True,
            "clone_queue_next_to_source": (
                self.chk_queue_next_to_source.isChecked()
                if hasattr(self, "chk_queue_next_to_source")
                else True
            ),
            "srt_queue_next_to_source": (
                self.chk_srt_queue_next_to_source.isChecked()
                if hasattr(self, "chk_srt_queue_next_to_source")
                else bool(pending.get("srt_queue_next_to_source", True))
            ),
            "multi_queue_next_to_source": (
                self.chk_multi_queue_next_to_source.isChecked()
                if hasattr(self, "chk_multi_queue_next_to_source")
                else bool(pending.get("multi_queue_next_to_source", True))
            ),
            "script_queue": [],
            "srt_queue": [],
            "multi_queue": [],
        }

    def from_dict(self, data: dict):
        if not data:
            return
        self._pending_tab_data = dict(data)
        if "voice_name" in data and data["voice_name"]:
            self.saved_voice_name = str(data["voice_name"]).strip()
            if hasattr(self, "cb_created_voice"):
                idx = self.cb_created_voice.findText(self.saved_voice_name)
                if idx >= 0:
                    self.cb_created_voice.blockSignals(True)
                    self.cb_created_voice.setCurrentIndex(idx)
                    self.cb_created_voice.blockSignals(False)

        if "speaker_1_voice" in data and data["speaker_1_voice"]:
            self.saved_speaker_1 = str(data["speaker_1_voice"]).strip()

        if "speaker_2_voice" in data and data["speaker_2_voice"]:
            self.saved_speaker_2 = str(data["speaker_2_voice"]).strip()

        if "clone_split" in data and hasattr(self, "chk_clone_split"):
            is_split = bool(data["clone_split"])
            self.chk_clone_split.setChecked(is_split)
            if hasattr(self, "chk_clone_merge"):
                self.chk_clone_merge.setChecked(not is_split)
        elif "clone_merge" in data and hasattr(self, "chk_clone_merge"):
            is_merge = bool(data["clone_merge"])
            self.chk_clone_merge.setChecked(is_merge)
            if hasattr(self, "chk_clone_split"):
                self.chk_clone_split.setChecked(not is_merge)
        if "clone_split_mode" in data and hasattr(self, "cb_clone_split_mode"):
            try:
                mode_idx = self.cb_clone_split_mode.findData(str(data["clone_split_mode"]))
                if mode_idx >= 0:
                    self.cb_clone_split_mode.setCurrentIndex(mode_idx)
            except Exception:
                pass
        if "clone_naming" in data and hasattr(self, "cb_clone_naming"):
            try:
                self.cb_clone_naming.setCurrentIndex(int(data["clone_naming"]))
            except Exception:
                pass
        if "clone_queue_next_to_source" in data and hasattr(self, "chk_queue_next_to_source"):
            self.chk_queue_next_to_source.setChecked(bool(data["clone_queue_next_to_source"]))

        if "output_dir" in data and data["output_dir"]:
            self.txt_output_wav.setText(data["output_dir"])

        if "steps" in data:
            try:
                self.slider_steps.setValue(int(data["steps"]))
            except Exception:
                pass
        if "speed" in data:
            try:
                s_val = float(data["speed"])
                slider_val = int(round(s_val * 100)) if s_val <= 10 else int(round(s_val))
                self.slider_speed.setValue(slider_val)
            except Exception:
                pass
        if "guidance" in data and hasattr(self, "slider_guidance"):
            try:
                g_val = float(data["guidance"])
                self.slider_guidance.setValue(int(round(g_val * 10)) if g_val <= 4.5 else int(round(g_val)))
            except Exception:
                pass
        if "t_shift" in data and hasattr(self, "slider_t_shift"):
            try:
                ts_val = float(data["t_shift"])
                self.slider_t_shift.setValue(int(round(ts_val * 100)) if ts_val <= 1.0 else int(round(ts_val)))
            except Exception:
                pass
        if "layer_penalty" in data and hasattr(self, "slider_layer_penalty"):
            try:
                lp_val = float(data["layer_penalty"])
                self.slider_layer_penalty.setValue(int(round(lp_val * 10)) if lp_val <= 10.0 else int(round(lp_val)))
            except Exception:
                pass
        if "pos_temp" in data and hasattr(self, "slider_pos_temp"):
            try:
                pt_val = float(data["pos_temp"])
                self.slider_pos_temp.setValue(int(round(pt_val * 10)) if pt_val <= 10.0 else int(round(pt_val)))
            except Exception:
                pass
        if "class_temp" in data and hasattr(self, "slider_class_temp"):
            try:
                ct_val = float(data["class_temp"])
                self.slider_class_temp.setValue(int(round(ct_val * 100)) if ct_val <= 1.0 else int(round(ct_val)))
            except Exception:
                pass
        if "auto_qa" in data and hasattr(self, "chk_auto_qa"):
            try:
                self.chk_auto_qa.setChecked(bool(data["auto_qa"]))
            except Exception:
                pass

        for built_idx in list(self._built_tabs):
            if built_idx in (1, 2, 3):
                self._apply_pending_tab_data(built_idx, data)

        # 3 nút Denoise, Preprocess, Postprocess luôn mặc định là True
        self.chk_denoise.setChecked(True)
        self.chk_preprocess.setChecked(True)
        self.chk_postprocess.setChecked(True)
        if hasattr(self, "chk_srt_denoise"):
            self.chk_srt_denoise.setChecked(True)
        if hasattr(self, "chk_srt_preprocess"):
            self.chk_srt_preprocess.setChecked(True)
        if hasattr(self, "chk_srt_postprocess"):
            self.chk_srt_postprocess.setChecked(True)

        # Reset hoàn toàn các trường dữ liệu phiên làm việc về ban đầu:
        self.txt_colab_url.clear()
        self.colab_url = ""
        self.colab_client.set_base_url("")
        self.set_colab_badge_status("disconnected")
        self.txt_synth_text.clear()
        self.txt_instruct.clear()
        if hasattr(self, "txt_srt_content"):
            self.txt_srt_content.clear()
        if hasattr(self, "txt_studio_script"):
            self.txt_studio_script.clear()
        if hasattr(self, "update_studio_stats"):
            self.update_studio_stats()
        self.update_char_count()


# ==============================================================================
# MAIN WINDOW WITH MULTI-WORKFLOW SIDEBAR
# ==============================================================================

