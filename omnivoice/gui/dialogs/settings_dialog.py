"""
System Settings Dialog (Hugging Face Access Key Manager & Generation Defaults)
"""
import os
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox,
    QFormLayout, QSlider, QPushButton, QLineEdit, QCheckBox,
    QApplication, QMessageBox
)
from PySide6.QtCore import Qt, QThread, Signal, QUrl
from PySide6.QtGui import QDesktopServices

from omnivoice.gui.styles import get_theme_tokens
from omnivoice.utils.colab_client import (
    DEFAULT_HF_REPO_ID,
    mask_hf_token,
    sync_hf_token_env,
    verify_hf_token,
    export_notebook_with_token,
)


class _HfTokenVerifyWorker(QThread):
    finished = Signal(dict)

    def __init__(self, token: str, parent=None):
        super().__init__(parent)
        self.token = (token or "").strip()

    def run(self):
        res = verify_hf_token(self.token, repo_id=DEFAULT_HF_REPO_ID, timeout=12)
        self.finished.emit(res)


class SettingsDialog(QDialog):
    def __init__(self, current_config: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️ Cài Đặt Hệ Thống · G-OmniVoice Studio (VN · EN)")
        self.resize(650, 575)
        self.config = dict(current_config) if current_config else {}
        self._verify_worker = None
        self._verified_username = str(self.config.get("hf_username", "") or "").strip()
        self._verified_repo_access = bool(self.config.get("hf_repo_access", False))
        self._verified_token_snapshot = str(self.config.get("hf_token", "") or "").strip()

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(22, 18, 22, 18)

        t = get_theme_tokens()

        # Header Title
        title_lbl = QLabel("⚙️ CÀI ĐẶT HỆ THỐNG G-OMNIVOICE STUDIO (VN · EN)")
        title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {t['accent_text']};")
        layout.addWidget(title_lbl)

        desc_lbl = QLabel(
            "Thiết lập <b>Hugging Face Access Key</b> 1 lần duy nhất cho model <b>g-group-ai-lab/g-omnivoice</b> "
            "— các lần mở app sau tự động nạp và nhúng sẵn, không cần cài thủ công lại.<br>"
            f"<span style='color: {t['text_muted']};'>Key được lưu riêng tại máy bạn (<code>user_data/omnivoice/config.json</code>, đã chặn khỏi Git).</span>"
        )
        desc_lbl.setStyleSheet(f"font-size: 12px; color: {t['text_secondary']}; margin-bottom: 2px;")
        desc_lbl.setWordWrap(True)
        layout.addWidget(desc_lbl)

        # =====================================================================
        # 1. HUGGING FACE ACCESS KEY MANAGER
        # =====================================================================
        hf_box = QGroupBox("🔑 Quản Lý Hugging Face Access Key (Cài 1 lần · Dùng mãi mãi)")
        hf_layout = QVBoxLayout(hf_box)
        hf_layout.setSpacing(8)
        hf_layout.setContentsMargins(14, 14, 14, 14)

        hf_row = QHBoxLayout()
        hf_row.setSpacing(6)
        self.txt_hf_token = QLineEdit()
        self.txt_hf_token.setEchoMode(QLineEdit.Password)
        self.txt_hf_token.setPlaceholderText("Dán Access Key Hugging Face (hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx)...")
        self.txt_hf_token.setText(str(self.config.get("hf_token", "") or "").strip())
        self.txt_hf_token.textChanged.connect(self._on_token_text_changed)
        hf_row.addWidget(self.txt_hf_token, stretch=1)

        self.btn_toggle_token = QPushButton("👁️ Hiện")
        self.btn_toggle_token.setProperty("class", "btnSecondary")
        self.btn_toggle_token.setCheckable(True)
        self.btn_toggle_token.toggled.connect(self._on_toggle_token_visibility)
        hf_row.addWidget(self.btn_toggle_token)

        self.btn_paste_token = QPushButton("📋 Dán")
        self.btn_paste_token.setProperty("class", "btnSecondary")
        self.btn_paste_token.setToolTip("Dán nhanh Access Key từ bộ nhớ tạm (Clipboard)")
        self.btn_paste_token.clicked.connect(self._on_paste_token)
        hf_row.addWidget(self.btn_paste_token)

        self.btn_clear_token = QPushButton("🗑️")
        self.btn_clear_token.setProperty("class", "btnSecondary")
        self.btn_clear_token.setToolTip("Xóa Access Key đang nhập")
        self.btn_clear_token.setFixedWidth(36)
        self.btn_clear_token.clicked.connect(self._on_clear_token)
        hf_row.addWidget(self.btn_clear_token)

        self.btn_verify_token = QPushButton("🔍 Kiểm tra Key")
        self.btn_verify_token.setProperty("class", "btnSecondary")
        self.btn_verify_token.setToolTip("Kiểm tra Key có hợp lệ và đã bấm Agree quyền tải G-OmniVoice hay chưa")
        self.btn_verify_token.clicked.connect(self._on_verify_token)
        hf_row.addWidget(self.btn_verify_token)
        hf_layout.addLayout(hf_row)

        # Status badge row
        self.lbl_hf_status = QLabel()
        self.lbl_hf_status.setWordWrap(True)
        self._refresh_initial_status_label()
        hf_layout.addWidget(self.lbl_hf_status)

        # Auto-inject checkbox
        self.chk_auto_inject_hf = QCheckBox("Tự động nhúng Access Key khi bấm 'Copy Colab' / 'Copy Kaggle' (Khuyên dùng)")
        self.chk_auto_inject_hf.setChecked(bool(self.config.get("auto_inject_hf_token", True)))
        hf_layout.addWidget(self.chk_auto_inject_hf)

        # Quick links & Ready Notebook Export row
        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)

        btn_get_key = QPushButton("🌐 Lấy Access Key HF")
        btn_get_key.setProperty("class", "btnSecondary")
        btn_get_key.setToolTip("Mở trang tạo Access Token (Read) trên Hugging Face")
        btn_get_key.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://huggingface.co/settings/tokens")))
        quick_row.addWidget(btn_get_key)

        btn_agree_repo = QPushButton("🔓 Mở quyền G-OmniVoice")
        btn_agree_repo.setProperty("class", "btnSecondary")
        btn_agree_repo.setToolTip("Mở trang model g-group-ai-lab/g-omnivoice để bấm 'Agree and access repository'")
        btn_agree_repo.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(f"https://huggingface.co/{DEFAULT_HF_REPO_ID}"))
        )
        quick_row.addWidget(btn_agree_repo)

        btn_export_colab = QPushButton("📦 Xuất Notebook Colab")
        btn_export_colab.setProperty("class", "btnSecondary")
        btn_export_colab.setToolTip("Xuất file .ipynb Colab đã gắn sẵn Key vào user_data/omnivoice/exports/ (an toàn Git)")
        btn_export_colab.clicked.connect(lambda: self._on_export_notebook("colab"))
        quick_row.addWidget(btn_export_colab)

        btn_export_kaggle = QPushButton("📦 Xuất Notebook Kaggle")
        btn_export_kaggle.setProperty("class", "btnSecondary")
        btn_export_kaggle.setToolTip("Xuất file .ipynb Kaggle Dual-GPU đã gắn sẵn Key vào user_data/omnivoice/exports/")
        btn_export_kaggle.clicked.connect(lambda: self._on_export_notebook("kaggle"))
        quick_row.addWidget(btn_export_kaggle)

        hf_layout.addLayout(quick_row)
        layout.addWidget(hf_box)

        # =====================================================================
        # 2. DIFFUSION STEPS DEFAULTS
        # =====================================================================
        grp_box = QGroupBox("Cấu hình thông số Step (Diffusion Steps)")
        grp_layout = QFormLayout(grp_box)
        grp_layout.setSpacing(12)
        grp_layout.setContentsMargins(14, 14, 14, 14)

        # 1. Default Workflow Step Setting
        cur_step = int(self.config.get("default_steps", 26))
        self.slider_def_steps = QSlider(Qt.Horizontal)
        self.slider_def_steps.setRange(4, 64)
        self.slider_def_steps.setValue(cur_step)

        self.lbl_step_val = QLabel(str(cur_step))
        self.lbl_step_val.setStyleSheet(f"font-size: 15px; font-weight: bold; color: {t['purple_text']}; min-width: 35px;")
        self.slider_def_steps.valueChanged.connect(lambda v: self.lbl_step_val.setText(str(v)))

        h_step_box = QHBoxLayout()
        h_step_box.addWidget(self.slider_def_steps, stretch=1)
        h_step_box.addWidget(self.lbl_step_val)

        step_field_layout = QVBoxLayout()
        step_field_layout.addLayout(h_step_box)
        step_hint = QLabel("Số bước khuếch tán cho Workflow mới (Khuyến nghị 24 - 32 cho Tesla T4 Colab).")
        step_hint.setStyleSheet(f"font-size: 11px; color: {t['text_muted']};")
        step_field_layout.addWidget(step_hint)

        grp_layout.addRow("Step mặc định Workflow:", step_field_layout)

        # 2. Cross-lingual Voice Step Setting
        cur_cross = int(self.config.get("cross_lingual_steps", 60))
        self.slider_cross_steps = QSlider(Qt.Horizontal)
        self.slider_cross_steps.setRange(10, 64)
        self.slider_cross_steps.setValue(cur_cross)

        self.lbl_cross_step_val = QLabel(str(cur_cross))
        self.lbl_cross_step_val.setStyleSheet(f"font-size: 15px; font-weight: bold; color: {t['purple_text']}; min-width: 35px;")
        self.slider_cross_steps.valueChanged.connect(lambda v: self.lbl_cross_step_val.setText(str(v)))

        h_cross_box = QHBoxLayout()
        h_cross_box.addWidget(self.slider_cross_steps, stretch=1)
        h_cross_box.addWidget(self.lbl_cross_step_val)

        cross_field_layout = QVBoxLayout()
        cross_field_layout.addLayout(h_cross_box)
        cross_hint = QLabel("Số bước vi phân tạo giọng mẫu đa ngữ (Mặc định: 60, khuyến nghị 50 - 64).")
        cross_hint.setStyleSheet(f"font-size: 11px; color: {t['text_muted']};")
        cross_field_layout.addWidget(cross_hint)

        grp_layout.addRow("Step tạo giọng đa ngữ:", cross_field_layout)

        layout.addWidget(grp_box)
        layout.addStretch()

        # Action Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        btn_cancel = QPushButton("Hủy bỏ")
        btn_cancel.setProperty("class", "btnSecondary")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(btn_cancel)

        btn_save = QPushButton("💾 Lưu Cài Đặt")
        btn_save.setProperty("class", "btnPrimaryAction")
        btn_save.clicked.connect(self.save_and_accept)
        btn_layout.addWidget(btn_save)

        layout.addLayout(btn_layout)

    def _set_status_badge(self, text: str, level: str = "muted"):
        t = get_theme_tokens()
        color_map = {
            "ok": "#10b981",
            "warn": "#f59e0b",
            "err": "#ef4444",
            "info": t["accent_text"],
            "muted": t["text_muted"],
        }
        fg = color_map.get(level, t["text_muted"])
        self.lbl_hf_status.setText(text)
        self.lbl_hf_status.setStyleSheet(f"font-size: 11.5px; font-weight: 600; color: {fg}; padding: 2px 0;")

    def _refresh_initial_status_label(self):
        tok = self.txt_hf_token.text().strip()
        if not tok:
            self._set_status_badge(
                "🟡 Chưa cài Access Key. Dán token bắt đầu bằng hf_ rồi bấm 'Kiểm tra Key' và 'Lưu Cài Đặt'.",
                "warn",
            )
        elif self._verified_username and self._verified_repo_access and tok == self._verified_token_snapshot:
            self._set_status_badge(
                f"🟢 Đã xác thực · @{self._verified_username} · Sẵn sàng tải {DEFAULT_HF_REPO_ID} ({mask_hf_token(tok)})",
                "ok",
            )
        else:
            self._set_status_badge(
                f"🔵 Đã lưu Access Key ({mask_hf_token(tok)}). Bấm 'Kiểm tra Key' nếu muốn xác thực quyền tải repo.",
                "info",
            )

    def _on_token_text_changed(self, text: str):
        tok = (text or "").strip()
        if tok != self._verified_token_snapshot:
            self._verified_username = ""
            self._verified_repo_access = False
        if not tok:
            self._set_status_badge("🟡 Chưa nhập Access Key.", "warn")
        elif not tok.startswith("hf_"):
            self._set_status_badge("🟡 Lưu ý: Access Key Hugging Face hợp lệ thường bắt đầu bằng tiền tố 'hf_'.", "warn")
        else:
            self._set_status_badge(
                f"🔵 Đã nhập Key ({mask_hf_token(tok)}) — bấm 'Kiểm tra Key' hoặc 'Lưu Cài Đặt'.",
                "info",
            )

    def _on_toggle_token_visibility(self, checked: bool):
        if checked:
            self.txt_hf_token.setEchoMode(QLineEdit.Normal)
            self.btn_toggle_token.setText("🙈 Ẩn")
        else:
            self.txt_hf_token.setEchoMode(QLineEdit.Password)
            self.btn_toggle_token.setText("👁️ Hiện")

    def _on_paste_token(self):
        clip = QApplication.clipboard().text().strip()
        if clip:
            self.txt_hf_token.setText(clip)

    def _on_clear_token(self):
        self.txt_hf_token.clear()
        self._verified_username = ""
        self._verified_repo_access = False
        self._verified_token_snapshot = ""

    def _on_verify_token(self):
        tok = self.txt_hf_token.text().strip()
        if not tok:
            self._set_status_badge("🔴 Vui lòng dán Hugging Face Access Key trước khi kiểm tra.", "err")
            return
        if self._verify_worker is not None and self._verify_worker.isRunning():
            return
        self.btn_verify_token.setEnabled(False)
        self.btn_verify_token.setText("⏳ Đang kiểm tra...")
        self._set_status_badge("⏳ Đang kết nối Hugging Face API xác thực Access Key và quyền repo...", "info")
        self._verify_worker = _HfTokenVerifyWorker(tok, parent=self)
        self._verify_worker.finished.connect(self._on_verify_finished)
        self._verify_worker.start()

    def _on_verify_finished(self, res: dict):
        self.btn_verify_token.setEnabled(True)
        self.btn_verify_token.setText("🔍 Kiểm tra Key")
        status = res.get("status", "network_error")
        msg = res.get("message", "")
        if status == "ok":
            self._verified_username = str(res.get("username", "") or "")
            self._verified_repo_access = True
            self._verified_token_snapshot = self.txt_hf_token.text().strip()
            self._set_status_badge(f"🟢 {msg}", "ok")
        elif status == "gated":
            self._verified_username = str(res.get("username", "") or "")
            self._verified_repo_access = False
            self._verified_token_snapshot = self.txt_hf_token.text().strip()
            self._set_status_badge(f"🟡 {msg} (Hãy bấm nút 'Mở quyền G-OmniVoice' bên dưới)", "warn")
        elif status == "invalid":
            self._verified_username = ""
            self._verified_repo_access = False
            self._set_status_badge(f"🔴 {msg}", "err")
        else:
            self._set_status_badge(f"🟡 {msg}", "warn")

    def _on_export_notebook(self, target: str):
        tok = self.txt_hf_token.text().strip()
        if not tok:
            QMessageBox.warning(
                self,
                "Chưa có Access Key",
                "Vui lòng nhập Hugging Face Access Key trước khi xuất file Notebook sẵn Key."
            )
            return
        try:
            out_path = export_notebook_with_token(target=target, hf_token=tok)
            label = "Kaggle Dual-GPU" if target == "kaggle" else "Google Colab"
            QMessageBox.information(
                self,
                f"📦 Đã Xuất Notebook {label}",
                f"Đã tạo bản sao Notebook {label} gắn sẵn HF Access Key ({mask_hf_token(tok)}):\n\n"
                f"{out_path}\n\n"
                "Bạn có thể tải thẳng file này lên Colab/Kaggle để chạy ngay.\n"
                "(File gốc trong thư mục colab/ vẫn được giữ sạch để an toàn khi đẩy GitHub.)"
            )
            try:
                out_dir = os.path.dirname(out_path)
                if os.path.isdir(out_dir):
                    os.startfile(out_dir)
            except Exception:
                pass
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi xuất Notebook", f"Không thể xuất file Notebook:\n{exc}")

    def closeEvent(self, event):
        if self._verify_worker is not None and self._verify_worker.isRunning():
            self._verify_worker.wait(1500)
        super().closeEvent(event)

    def save_and_accept(self):
        tok = self.txt_hf_token.text().strip()
        self.config["hf_token"] = tok
        self.config["auto_inject_hf_token"] = bool(self.chk_auto_inject_hf.isChecked())
        if tok and tok == self._verified_token_snapshot:
            self.config["hf_username"] = self._verified_username
            self.config["hf_repo_access"] = self._verified_repo_access
        elif not tok:
            self.config["hf_username"] = ""
            self.config["hf_repo_access"] = False
        self.config["default_steps"] = self.slider_def_steps.value()
        self.config["cross_lingual_steps"] = self.slider_cross_steps.value()
        sync_hf_token_env(tok)
        self.accept()

    def get_config(self):
        return self.config
