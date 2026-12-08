"""
MainWindow with Multi-Workflow Sidebar & Top Action Bar
"""
import os
import sys
import json
import logging

from PySide6.QtCore import Qt, QTimer, QObject, QEvent
from PySide6.QtGui import QKeySequence, QShortcut, QPainter
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QLineEdit, QListWidget, QListWidgetItem,
    QStackedWidget, QFileDialog, QMessageBox, QFrame, QInputDialog,
    QAbstractItemView, QSplitter, QDialog, QComboBox, QSlider,
    QAbstractSpinBox, QAbstractScrollArea, QMenu, QSizePolicy
)

from omnivoice.gui.styles import (
    APP_STYLE, ensure_ui_assets, paint_aurora_backdrop,
    apply_elevated_shadow, apply_neon_button_glow,
    scroll_parent_scroll_area, install_liquid_messagebox,
    get_theme_stylesheet, get_theme_tokens
)
from omnivoice.gui.dialogs import (
    AboutDialog, SettingsDialog, McpServerDialog, CreateVoiceDialog, PronunciationLexiconDialog
)
from omnivoice.gui.voice_library import VoiceLibraryDialog
from omnivoice.gui.workflow_widget import WorkflowWidget
from omnivoice.utils.colab_client import mask_hf_token, sync_hf_token_env


class WheelGuardFilter(QObject):
    """
    Bộ lọc toàn cục chống lăn chuột làm nhảy thông số ngoài ý muốn trên mọi
    Dropdown (QComboBox), Thanh trượt (QSlider) và Ô số (QSpinBox / QDoubleSpinBox).
    Nếu widget nằm trong bảng cuộn (như Bảng Phân Vai Nhân Vật), tự động cuộn mượt thanh trượt dọc của bảng.
    """
    def __init__(self, parent=None):
        super().__init__(parent)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and isinstance(obj, (QComboBox, QSlider, QAbstractSpinBox)):
            scroll_parent_scroll_area(obj, event)
            event.accept()
            return True
        return super().eventFilter(obj, event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        ensure_ui_assets(force=True)
        install_liquid_messagebox()
        app = QApplication.instance()
        if app is not None and not hasattr(app, "_omnivoice_wheel_guard"):
            app._omnivoice_wheel_guard = WheelGuardFilter(app)
            app.installEventFilter(app._omnivoice_wheel_guard)
        self.workflows = []
        self.next_workflow_id = 1
        self._standby_workflow = None
        self.default_output_dir = os.path.abspath(os.path.join("user_data", "omnivoice", "outputs"))
        self.app_config = self.load_app_config()
        if app is not None:
            app.setStyleSheet(get_theme_stylesheet(self.app_config.get("ui_theme", "dark")))

        self._save_wf_timer = QTimer(self)
        self._save_wf_timer.setSingleShot(True)
        self._save_wf_timer.setInterval(45)
        self._save_wf_timer.timeout.connect(self.save_workflows_config)

        self.init_ui()
        self.load_workflows_config()
        QTimer.singleShot(220, self._prepare_standby_workflow)
        QTimer.singleShot(600, self._prewarm_runtime_background)

    def _prepare_standby_workflow(self):
        """Dựng sẵn 1 Workflow dự phòng trong bộ nhớ đệm khi rảnh để bấm '+ Thêm WF' hiển thị tức thì (0ms dựng UI)."""
        if self._standby_workflow is not None:
            return
        try:
            wf = WorkflowWidget(0, "Standby", None)
            def_steps = int(self.app_config.get("default_steps", 26))
            wf._is_initializing = True
            wf.slider_steps.setValue(def_steps)
            wf.lbl_steps.setText(str(def_steps))
            wf._is_initializing = False
            self.stack_workflows.addWidget(wf)
            if self.stack_workflows.width() > 50 and self.stack_workflows.height() > 50:
                wf.resize(self.stack_workflows.size())
                if wf.layout() is not None:
                    wf.layout().activate()
                wf.grab()
            self._standby_workflow = wf
        except Exception:
            self._standby_workflow = None

    def schedule_save_workflows_config(self):
        """Gom và trì hoãn nhẹ (debounce 45ms) thao tác ghi workflows.json xuống đĩa để không làm khựng luồng UI."""
        self._save_wf_timer.start()

    def paintEvent(self, event):
        painter = QPainter(self)
        paint_aurora_backdrop(self, painter)
        painter.end()

    def _prewarm_runtime_background(self):
        """Asynchronously pre-warms PyTorch C++ DLLs in a background daemon thread without holding GIL on file loops."""
        import threading
        def _worker():
            try:
                import torch
                from omnivoice.models.config import VoiceClonePrompt
            except Exception:
                pass
        t = threading.Thread(target=_worker, daemon=True, name="OmniVoice-Prewarm")
        t.start()

    def load_app_config(self):
        cfg_path = os.path.join("user_data", "omnivoice", "config.json")
        default_cfg = {
            "default_steps": 26,
            "cross_lingual_steps": 60,
            "auto_inject_hf_token": True,
        }
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        default_cfg.update(data)
            except Exception as e:
                logging.warning(f"Failed to load config.json: {e}")
        sync_hf_token_env(str(default_cfg.get("hf_token", "") or "").strip())
        return default_cfg

    def save_app_config(self, cfg=None):
        if cfg is not None:
            self.app_config = cfg
        cfg_path = os.path.join("user_data", "omnivoice", "config.json")
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        try:
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(self.app_config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logging.warning(f"Failed to save config.json: {e}")
        sync_hf_token_env(str(self.app_config.get("hf_token", "") or "").strip())
        self._update_hf_key_badge()

    def init_ui(self):
        self.setWindowTitle("Đặng Bảo Hưng - 0338484668 - G-OmniVoice Studio (VN · EN · Colab GPU)")
        self.resize(1600, 920)
        self.setMinimumSize(1260, 760)

        # Căn giữa cửa sổ trên màn hình chuẩn 1920x1080
        try:
            screen = QApplication.primaryScreen()
            if screen:
                screen_geo = screen.availableGeometry()
                x = max(0, (screen_geo.width() - 1600) // 2)
                y = max(0, (screen_geo.height() - 920) // 2)
                self.move(x, y)
        except Exception:
            pass

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Top Hero Header Bar: Compact Zero-Truncation Studio Toolbar
        header_frame = QFrame()
        header_frame.setObjectName("heroHeaderFrame")
        top_bar = QHBoxLayout(header_frame)
        top_bar.setContentsMargins(12, 7, 12, 7)
        top_bar.setSpacing(6)

        self.btn_toggle_sidebar = QPushButton("☰")
        self.btn_toggle_sidebar.setProperty("class", "btnSecondary")
        self.btn_toggle_sidebar.setCheckable(True)
        self.btn_toggle_sidebar.setChecked(True)
        self.btn_toggle_sidebar.setFixedSize(38, 30)
        self.btn_toggle_sidebar.setStyleSheet("QPushButton { padding: 4px 6px; font-size: 13px; }")
        self.btn_toggle_sidebar.setToolTip("Ẩn / Hiện danh sách Workflow (Ctrl+B)")
        self.btn_toggle_sidebar.clicked.connect(self.toggle_sidebar)
        top_bar.addWidget(self.btn_toggle_sidebar)

        lbl_app_title = QLabel(
            "🎙️ <span style='color: #3b82f6; font-weight: 800;'>G-OMNIVOICE</span> "
            "<span style='font-weight: 700;'>STUDIO</span>"
        )
        lbl_app_title.setStyleSheet("font-size: 14.5px; letter-spacing: 0.3px; background: transparent;")
        top_bar.addWidget(lbl_app_title)

        self.lbl_edition_badge = QLabel("VN · EN")
        top_bar.addWidget(self.lbl_edition_badge)
        self._apply_main_theme_tokens()

        top_bar.addStretch()

        def _fix_hdr_btn(btn):
            btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            btn.setMinimumHeight(30)
            return btn

        btn_voice_lib_top = _fix_hdr_btn(QPushButton("🎧 Thư Viện"))
        btn_voice_lib_top.setProperty("class", "btnPrimaryAction")
        btn_voice_lib_top.setToolTip("Xem toàn bộ kho giọng nói Tiếng Việt & Tiếng Anh, nghe thử và quản lý (Ctrl+L)")
        btn_voice_lib_top.clicked.connect(self.open_voice_library_dialog)
        self.btn_voice_lib_top = btn_voice_lib_top

        btn_create_voice_top = _fix_hdr_btn(QPushButton("🧬 Tạo Giọng"))
        btn_create_voice_top.setProperty("class", "btnSecondary")
        btn_create_voice_top.setToolTip("Mở phòng thu tạo giọng mẫu mới (tách nhạc nền Demucs, Whisper ASR)")
        btn_create_voice_top.clicked.connect(self.open_create_voice_dialog)
        self.btn_create_voice_top = btn_create_voice_top

        btn_lexicon_top = _fix_hdr_btn(QPushButton("📖 Phiên Âm"))
        btn_lexicon_top.setProperty("class", "btnSecondary")
        btn_lexicon_top.setToolTip("Quản lý Từ điển phát âm toàn cục và 13 Thẻ biểu cảm gốc (Ctrl+P)")
        btn_lexicon_top.clicked.connect(self.open_lexicon_dialog)
        self.btn_lexicon_top = btn_lexicon_top

        self.btn_theme_toggle = _fix_hdr_btn(QPushButton())
        self.btn_theme_toggle.setProperty("class", "btnSecondary")
        self.btn_theme_toggle.setToolTip("Chuyển nhanh Giao diện Tối dịu mắt (Studio Carbon Dark) ↔ Giao diện Sáng (Daylight)")
        self.btn_theme_toggle.clicked.connect(self.toggle_ui_theme)
        self._update_theme_button_label()

        self.btn_hf_key_badge = _fix_hdr_btn(QPushButton())
        self.btn_hf_key_badge.setCursor(Qt.PointingHandCursor)
        self.btn_hf_key_badge.clicked.connect(self.show_settings)
        self._update_hf_key_badge()

        btn_settings = _fix_hdr_btn(QPushButton("⚙️ Cài đặt"))
        btn_settings.setProperty("class", "btnSecondary")
        btn_settings.setToolTip("Cấu hình Token HF, Steps mặc định & xuất Notebook READY")
        btn_settings.clicked.connect(self.show_settings)
        self.btn_settings_top = btn_settings

        self.btn_more_menu = _fix_hdr_btn(QPushButton("⋯"))
        self.btn_more_menu.setProperty("class", "btnSecondary")
        self.btn_more_menu.setFixedWidth(38)
        self.btn_more_menu.setStyleSheet("QPushButton { padding: 4px 6px; font-size: 14px; }")
        self.btn_more_menu.setToolTip("Cổng MCP Server & Thông tin phiên bản (About)")
        more_menu = QMenu(self.btn_more_menu)
        act_mcp = more_menu.addAction("🔌 Cổng kết nối MCP (IDE / Claude)")
        act_mcp.triggered.connect(self.show_mcp_dialog)
        act_about = more_menu.addAction("📖 Giới thiệu & Phiên bản (About)")
        act_about.triggered.connect(self.show_about)
        self.btn_more_menu.setMenu(more_menu)

        top_bar.addWidget(btn_voice_lib_top)
        top_bar.addWidget(btn_create_voice_top)
        top_bar.addWidget(btn_lexicon_top)
        top_bar.addWidget(self.btn_theme_toggle)
        top_bar.addWidget(self.btn_hf_key_badge)
        top_bar.addWidget(btn_settings)
        top_bar.addWidget(self.btn_more_menu)
        apply_elevated_shadow(header_frame, blur_radius=32, offset_y=6, alpha=170)
        main_layout.addWidget(header_frame)

        # Global Shortcuts
        QShortcut(QKeySequence("Ctrl+L"), self, activated=self.open_voice_library_dialog)
        QShortcut(QKeySequence("Ctrl+P"), self, activated=self.open_lexicon_dialog)
        QShortcut(QKeySequence("Ctrl+B"), self, activated=self._trigger_sidebar_shortcut)

        # Horizontal Splitter: Left Sidebar Card + Right Stacked Workflows
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)
        self.main_splitter = splitter

        # Left Sidebar Glass Card
        sidebar_widget = QFrame()
        sidebar_widget.setObjectName("sidebarCard")
        self.sidebar_widget = sidebar_widget
        apply_elevated_shadow(sidebar_widget, blur_radius=36, offset_y=8, alpha=180)
        sidebar_widget.setMinimumWidth(205)
        sidebar_widget.setMaximumWidth(340)
        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.setContentsMargins(10, 10, 10, 10)
        sidebar_layout.setSpacing(8)

        # Compact Workflow Toolbar (+ Thêm WF, Đổi tên F2, Xóa)
        wf_btn_row = QHBoxLayout()
        wf_btn_row.setSpacing(5)
        self.btn_add_wf = QPushButton("➕ Thêm WF")
        self.btn_add_wf.setProperty("class", "btnNewWorkflow")
        self.btn_add_wf.setToolTip("Tạo thêm một Workflow mới với cấu hình mặc định")
        self.btn_add_wf.clicked.connect(self.add_new_workflow)

        self.btn_rename_wf = QPushButton("✏️")
        self.btn_rename_wf.setProperty("class", "btnRenameWorkflow")
        self.btn_rename_wf.setFixedWidth(38)
        self.btn_rename_wf.setStyleSheet("QPushButton { padding: 4px 6px; }")
        self.btn_rename_wf.setToolTip("Đổi tên Workflow đang chọn (Phím tắt: F2 hoặc nhấp đúp chuột)")
        self.btn_rename_wf.clicked.connect(self.rename_current_workflow)

        self.btn_del_wf = QPushButton("🗑️")
        self.btn_del_wf.setProperty("class", "btnDeleteWorkflow")
        self.btn_del_wf.setFixedWidth(38)
        self.btn_del_wf.setStyleSheet("QPushButton { padding: 4px 6px; }")
        self.btn_del_wf.setToolTip("Xóa Workflow đang chọn khỏi danh sách")
        self.btn_del_wf.clicked.connect(self.delete_current_workflow)

        wf_btn_row.addWidget(self.btn_add_wf, stretch=1)
        wf_btn_row.addWidget(self.btn_rename_wf)
        wf_btn_row.addWidget(self.btn_del_wf)
        sidebar_layout.addLayout(wf_btn_row)

        # Label Workflows:
        self.lbl_wf_title = QLabel("DANH SÁCH WORKFLOW")
        self._apply_sidebar_theme_tokens()
        sidebar_layout.addWidget(self.lbl_wf_title)

        # Workflow List (Khóa cuộn ngang, tự động thu gọn dấu ba chấm, tooltip)
        self.list_workflows = QListWidget()
        self.list_workflows.setObjectName("workflowList")
        self.list_workflows.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list_workflows.setTextElideMode(Qt.ElideRight)

        self.list_workflows.currentRowChanged.connect(self.on_workflow_selected)
        self.list_workflows.itemDoubleClicked.connect(self.rename_current_workflow)

        # Phím tắt F2 để đổi tên Workflow nhanh
        shortcut_f2 = QShortcut(QKeySequence(Qt.Key_F2), self.list_workflows)
        shortcut_f2.activated.connect(self.rename_current_workflow)

        sidebar_layout.addWidget(self.list_workflows, stretch=1)

        splitter.addWidget(sidebar_widget)

        # Right Stacked Workflows
        self.stack_workflows = QStackedWidget()
        splitter.addWidget(self.stack_workflows)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([220, 1080])

        main_layout.addWidget(splitter, stretch=1)

    def add_new_workflow(self, name=None, data=None, save_config: bool = True):
        if isinstance(name, bool):
            name = None
        wf_id = self.next_workflow_id
        self.next_workflow_id += 1

        if not name:
            name = f"Workflow {len(self.workflows) + 1}"
        elif str(name).isdigit():
            name = f"Workflow {name}"

        if self._standby_workflow is not None and data is None:
            wf_widget = self._standby_workflow
            self._standby_workflow = None
            wf_widget.workflow_id = wf_id
            wf_widget.set_workflow_name(name)
            def_steps = int(self.app_config.get("default_steps", 26))
            wf_widget._is_initializing = True
            wf_widget.slider_steps.setValue(def_steps)
            wf_widget.lbl_steps.setText(str(def_steps))
            wf_widget._is_initializing = False
            wf_widget.status_updated.connect(self.on_workflow_status_updated)
        else:
            wf_widget = WorkflowWidget(wf_id, name, None)
            wf_widget.status_updated.connect(self.on_workflow_status_updated)
            wf_widget._is_initializing = True
            if data:
                wf_widget.from_dict(data)
            else:
                def_steps = int(self.app_config.get("default_steps", 26))
                wf_widget.slider_steps.setValue(def_steps)
                wf_widget.lbl_steps.setText(str(def_steps))
            wf_widget._is_initializing = False
            self.stack_workflows.addWidget(wf_widget)

        self.workflows.append(wf_widget)

        display_name = f"🎙️ {name}" if not name.startswith("🎙️") else name
        item = QListWidgetItem(display_name)
        item.setData(Qt.UserRole, wf_id)
        item.setToolTip(f"Workflow: {name}")
        self.list_workflows.addItem(item)

        # Select the newly added workflow
        self.list_workflows.setCurrentRow(len(self.workflows) - 1)

        if save_config:
            self.schedule_save_workflows_config()
            QTimer.singleShot(300, self._prepare_standby_workflow)
        return wf_widget

    def delete_current_workflow(self):
        curr_row = self.list_workflows.currentRow()
        if curr_row < 0:
            return

        if len(self.workflows) <= 1:
            QMessageBox.warning(self, "Thông báo", "Phải giữ lại ít nhất 1 Workflow để làm việc!")
            return

        target_wf = self.workflows[curr_row]
        reply = QMessageBox.question(
            self,
            "Xác nhận xóa",
            f"Bạn có chắc chắn muốn xóa '{target_wf.workflow_name}' không?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            # Stop any running workers on this workflow
            if hasattr(target_wf, 'synth_worker') and target_wf.synth_worker.isRunning():
                target_wf.synth_worker.terminate()
            if hasattr(target_wf, 'srt_worker') and target_wf.srt_worker.isRunning():
                target_wf.srt_worker.terminate()
            if hasattr(target_wf, 'voice_worker') and target_wf.voice_worker.isRunning():
                target_wf.voice_worker.terminate()

            self.stack_workflows.removeWidget(target_wf)
            self.workflows.pop(curr_row)
            self.list_workflows.takeItem(curr_row)
            target_wf.deleteLater()

            # Select another workflow
            new_row = min(curr_row, len(self.workflows) - 1)
            self.list_workflows.setCurrentRow(new_row)
            self.save_workflows_config()

    def rename_current_workflow(self):
        curr_row = self.list_workflows.currentRow()
        if curr_row < 0 or curr_row >= len(self.workflows):
            return

        wf = self.workflows[curr_row]
        new_name, ok = QInputDialog.getText(self, "Đổi tên Workflow", "Nhập tên mới cho Workflow:", QLineEdit.Normal, wf.workflow_name)
        if ok and new_name.strip():
            new_name = new_name.strip()
            wf.set_workflow_name(new_name)
            item = self.list_workflows.item(curr_row)
            item.setText(f"🎙️ {new_name}")
            item.setToolTip(f"Workflow: {new_name}")
            self.save_workflows_config()

    def on_workflow_selected(self, index):
        if 0 <= index < len(self.workflows):
            self.stack_workflows.setCurrentWidget(self.workflows[index])

    def on_workflow_status_updated(self, wf_id: int, status_code: str, detail: str):
        for idx, wf in enumerate(self.workflows):
            if wf.workflow_id == wf_id:
                item = self.list_workflows.item(idx)
                if item:
                    base_name = f"🎙️ {wf.workflow_name}"
                    if status_code == "running":
                        item.setText(f"{base_name}  ⏳ {detail}")
                    elif status_code == "done":
                        item.setText(f"{base_name}  ✅ Xong!")
                    elif status_code == "connected":
                        item.setText(f"{base_name}  🟢")
                    elif status_code == "error":
                        item.setText(f"{base_name}  ⚠️")
                    else:
                        item.setText(base_name)
                break

    def load_workflows_config(self):
        cfg_path = os.path.join("user_data", "omnivoice", "workflows.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    wf_list = data.get("workflows", [])
                    if wf_list:
                        for item in wf_list:
                            self.add_new_workflow(name=item.get("name"), data=item, save_config=False)
                        if self.workflows:
                            self.list_workflows.setCurrentRow(0)
                            self.stack_workflows.setCurrentIndex(0)
                        return
            except Exception as e:
                logging.warning(f"Failed to load workflows config: {e}")

        # Default: initialize with 3 workflows as shown in user's UI
        self.add_new_workflow(name="Workflow 1", save_config=False)
        self.add_new_workflow(name="Workflow 2", save_config=False)
        self.add_new_workflow(name="Workflow 3", save_config=False)
        if self.workflows:
            self.list_workflows.setCurrentRow(0)
            self.stack_workflows.setCurrentIndex(0)
        self.save_workflows_config()

    def save_workflows_config(self):
        cfg_path = os.path.join("user_data", "omnivoice", "workflows.json")
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        try:
            data = {
                "workflows": [wf.to_dict() for wf in self.workflows]
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logging.warning(f"Failed to save workflows config: {e}")

    def _trigger_sidebar_shortcut(self):
        if hasattr(self, "btn_toggle_sidebar"):
            new_state = not self.btn_toggle_sidebar.isChecked()
            self.btn_toggle_sidebar.setChecked(new_state)
            self.toggle_sidebar(new_state)

    def toggle_sidebar(self, checked: bool = True):
        if hasattr(self, "sidebar_widget"):
            self.sidebar_widget.setVisible(bool(checked))

    def _update_theme_button_label(self):
        cur = self.app_config.get("ui_theme", "dark")
        if hasattr(self, "btn_theme_toggle"):
            if cur == "light":
                self.btn_theme_toggle.setText("☀️ Sáng")
            else:
                self.btn_theme_toggle.setText("🌙 Tối")

    def _update_hf_key_badge(self):
        if not hasattr(self, "btn_hf_key_badge"):
            return
        hf_tok = str(self.app_config.get("hf_token", "") or "").strip()
        hf_user = str(self.app_config.get("hf_username", "") or "").strip()
        auto_inj = bool(self.app_config.get("auto_inject_hf_token", True))
        if hf_tok:
            masked = mask_hf_token(hf_tok)
            user_str = f" (@{hf_user})" if hf_user else ""
            self.btn_hf_key_badge.setText("🔑 HF Key")
            self.btn_hf_key_badge.setToolTip(
                f"Đã lưu Hugging Face Access Key{user_str}: {masked}\n"
                f"Tự động nhúng khi Copy Colab/Kaggle: {'Bật' if auto_inj else 'Tắt'}\n"
                "Bấm để chỉnh sửa hoặc kiểm tra lại Key trong Cài đặt."
            )
            self.btn_hf_key_badge.setStyleSheet(
                "QPushButton { background-color: rgba(16, 185, 129, 0.16); color: #10b981; "
                "border: 1px solid rgba(16, 185, 129, 0.45); border-radius: 7px; "
                "padding: 5px 10px; font-size: 12px; font-weight: 700; }"
                "QPushButton:hover { background-color: rgba(16, 185, 129, 0.26); }"
            )
        else:
            self.btn_hf_key_badge.setText("🔑 Thiếu HF")
            self.btn_hf_key_badge.setToolTip(
                "Chưa thiết lập Hugging Face Access Key cho G-OmniVoice.\n"
                "Bấm vào đây để nhập 1 lần — các lần sau tự động dùng bình thường."
            )
            self.btn_hf_key_badge.setStyleSheet(
                "QPushButton { background-color: rgba(245, 158, 11, 0.18); color: #f59e0b; "
                "border: 1px solid rgba(245, 158, 11, 0.55); border-radius: 7px; "
                "padding: 5px 10px; font-size: 12px; font-weight: 700; }"
                "QPushButton:hover { background-color: rgba(245, 158, 11, 0.30); }"
            )

    def _apply_main_theme_tokens(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_edition_badge"):
            self.lbl_edition_badge.setStyleSheet(f"""
                QLabel {{
                    background-color: {t['accent_bg']};
                    color: {t['accent_text']};
                    border: 1px solid {t['accent_border']};
                    border-radius: 6px;
                    padding: 2px 8px;
                    font-size: 10px;
                    font-weight: 700;
                    letter-spacing: 0.5px;
                }}
            """)

    def _apply_sidebar_theme_tokens(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_wf_title"):
            self.lbl_wf_title.setStyleSheet(
                f"font-weight: 700; font-size: 11px; color: {t['text_muted']}; letter-spacing: 0.8px; margin-top: 2px;"
            )

    def toggle_ui_theme(self):
        cur = self.app_config.get("ui_theme", "dark")
        new_theme = "light" if cur != "light" else "dark"
        self.app_config["ui_theme"] = new_theme
        self.save_app_config(self.app_config)
        self._update_theme_button_label()
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_theme_stylesheet(new_theme))
        self._apply_main_theme_tokens()
        self._apply_sidebar_theme_tokens()
        self._update_hf_key_badge()
        for wf in getattr(self, "workflows", []):
            if hasattr(wf, "refresh_theme_styles"):
                wf.refresh_theme_styles()
        self.update()

    def show_about(self):
        dialog = AboutDialog(self)
        dialog.exec()

    def show_settings(self, checked: bool = False, *, silent_confirm: bool = False) -> bool:
        dialog = SettingsDialog(self.app_config, self)
        if dialog.exec() == QDialog.Accepted:
            self.app_config = dialog.get_config()
            self.save_app_config(self.app_config)
            if not silent_confirm:
                def_steps = self.app_config.get("default_steps", 26)
                cross_steps = self.app_config.get("cross_lingual_steps", 60)
                hf_tok = str(self.app_config.get("hf_token", "") or "").strip()
                auto_inj = bool(self.app_config.get("auto_inject_hf_token", True))
                tok_status = f"Đã cấu hình ({mask_hf_token(hf_tok)})" if hf_tok else "Chưa nhập"
                QMessageBox.information(
                    self,
                    "⚙️ Cài Đặt Hệ Thống",
                    f"Đã lưu thành công cấu hình hệ thống!\n\n"
                    f"• Hugging Face Access Key: {tok_status}\n"
                    f"• Tự động nhúng khi Copy Colab / Kaggle: {'Bật' if auto_inj else 'Tắt'}\n"
                    f"• Step mặc định Workflow: {def_steps} steps\n"
                    f"• Step tạo giọng chuyển ngữ (Việt/Anh): {cross_steps} steps\n\n"
                    "Lần mở app sau sẽ tự nạp sẵn Key — bạn chỉ cần bấm Copy Colab/Kaggle và dùng bình thường."
                )
            return True
        return False

    def show_mcp_dialog(self):
        dialog = McpServerDialog(self)
        dialog.exec()

    def open_lexicon_dialog(self):
        dialog = PronunciationLexiconDialog(self)
        dialog.exec()

    def open_voice_library_dialog(self, target_combobox=None):
        cur_row = self.list_workflows.currentRow()
        active_client = None
        active_wf = None
        if 0 <= cur_row < len(self.workflows):
            active_wf = self.workflows[cur_row]
            if active_wf.colab_client.is_configured():
                active_client = active_wf.colab_client

        if not active_client:
            for wf in self.workflows:
                if wf.colab_client.is_configured():
                    active_client = wf.colab_client
                    break

        is_picker = (target_combobox is not None)
        dlg = VoiceLibraryDialog(colab_client=active_client, parent=self, picker_mode=is_picker)

        def apply_voice_to_ui(selected_name):
            if target_combobox:
                idx = target_combobox.findText(selected_name)
                if idx >= 0:
                    target_combobox.setCurrentIndex(idx)
                else:
                    target_combobox.addItem(selected_name)
                    target_combobox.setCurrentText(selected_name)
            elif active_wf:
                active_wf.apply_voice_from_library(selected_name)
            self.refresh_all_workflows_voices(newly_created_voice=selected_name)

        dlg.voice_applied.connect(apply_voice_to_ui)
        dlg.exec()

    def open_create_voice_dialog(self):
        cur_row = self.list_workflows.currentRow()
        default_url = ""
        active_client = None
        if 0 <= cur_row < len(self.workflows):
            active_wf = self.workflows[cur_row]
            default_url = active_wf.txt_colab_url.text().strip()
            if active_wf.colab_client.is_configured():
                active_client = active_wf.colab_client

        if not active_client:
            for wf in self.workflows:
                if wf.colab_client.is_configured():
                    active_client = wf.colab_client
                    default_url = wf.txt_colab_url.text().strip()
                    break

        dlg = CreateVoiceDialog(parent=self, default_url=default_url, existing_client=active_client)
        dlg.center_on_screen()
        dlg.exec()

    def refresh_all_workflows_voices(self, newly_created_voice=""):
        for wf in self.workflows:
            wf.refresh_created_voices(newly_created_voice=newly_created_voice)

    def closeEvent(self, event):
        self.save_workflows_config()
        super().closeEvent(event)


