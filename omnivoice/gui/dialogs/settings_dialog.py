"""
System Settings Dialog
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox,
    QFormLayout, QSlider, QPushButton, QLineEdit
)
from PySide6.QtCore import Qt
from omnivoice.gui.styles import get_theme_tokens


class SettingsDialog(QDialog):
    def __init__(self, current_config: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️ Cài Đặt Hệ Thống · G-OmniVoice Studio (VN · EN)")
        self.resize(580, 470)
        self.config = dict(current_config) if current_config else {}

        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(22, 20, 22, 20)

        t = get_theme_tokens()

        # Header Title
        title_lbl = QLabel("⚙️ CÀI ĐẶT HỆ THỐNG G-OMNIVOICE STUDIO (VN · EN)")
        title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {t['accent_text']};")
        layout.addWidget(title_lbl)

        desc_lbl = QLabel(
            "Cấu hình thông số mặc định và Hugging Face Access Token cho model <b>g-group-ai-lab/g-omnivoice</b>.<br>"
            f"<span style='color: {t['text_muted']};'>Lưu ý: Không làm ảnh hưởng đến các Workflow cũ hoặc đã tinh chỉnh riêng của bạn.</span>"
        )
        desc_lbl.setStyleSheet(f"font-size: 12px; color: {t['text_secondary']}; margin-bottom: 4px;")
        desc_lbl.setWordWrap(True)
        layout.addWidget(desc_lbl)

        # Hugging Face Token GroupBox
        hf_box = QGroupBox("🔑 Hugging Face Access Token (G-OmniVoice)")
        hf_layout = QVBoxLayout(hf_box)
        hf_layout.setSpacing(8)
        hf_layout.setContentsMargins(14, 14, 14, 14)

        hf_row = QHBoxLayout()
        hf_row.setSpacing(8)
        self.txt_hf_token = QLineEdit()
        self.txt_hf_token.setEchoMode(QLineEdit.Password)
        self.txt_hf_token.setPlaceholderText("hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
        self.txt_hf_token.setText(str(self.config.get("hf_token", "") or "").strip())
        hf_row.addWidget(self.txt_hf_token, stretch=1)

        self.btn_toggle_token = QPushButton("👁️ Hiện")
        self.btn_toggle_token.setProperty("class", "btnSecondary")
        self.btn_toggle_token.setCheckable(True)
        self.btn_toggle_token.toggled.connect(self._on_toggle_token_visibility)
        hf_row.addWidget(self.btn_toggle_token)
        hf_layout.addLayout(hf_row)

        hf_hint = QLabel(
            "Token này sẽ tự động nhúng sẵn khi bạn bấm <b>Copy Colab / Copy Kaggle</b> (lưu cục bộ tại "
            "<code>user_data/omnivoice/config.json</code>). Hãy đảm bảo tài khoản HF đã bấm <b>Agree</b> tại "
            "<code>huggingface.co/g-group-ai-lab/g-omnivoice</code>."
        )
        hf_hint.setWordWrap(True)
        hf_hint.setStyleSheet(f"font-size: 11px; color: {t['text_muted']};")
        hf_layout.addWidget(hf_hint)
        layout.addWidget(hf_box)

        # Settings GroupBox
        grp_box = QGroupBox("Cấu hình thông số Step (Diffusion Steps)")
        grp_layout = QFormLayout(grp_box)
        grp_layout.setSpacing(14)
        grp_layout.setContentsMargins(14, 16, 14, 16)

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
        cross_hint.setStyleSheet("font-size: 11px; color: #64748b;")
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

    def _on_toggle_token_visibility(self, checked: bool):
        if checked:
            self.txt_hf_token.setEchoMode(QLineEdit.Normal)
            self.btn_toggle_token.setText("🙈 Ẩn")
        else:
            self.txt_hf_token.setEchoMode(QLineEdit.Password)
            self.btn_toggle_token.setText("👁️ Hiện")

    def save_and_accept(self):
        self.config["hf_token"] = self.txt_hf_token.text().strip()
        self.config["default_steps"] = self.slider_def_steps.value()
        self.config["cross_lingual_steps"] = self.slider_cross_steps.value()
        self.accept()

    def get_config(self):
        return self.config
