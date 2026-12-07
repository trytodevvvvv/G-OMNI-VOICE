"""
About and Colab Guide Dialog
"""
import os
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QTabWidget,
    QWidget, QTextEdit, QPlainTextEdit, QPushButton,
    QApplication, QMessageBox
)
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from omnivoice.gui.styles import get_theme_tokens


def _get_colab_script() -> str:
    try:
        from omnivoice.utils.colab_client import load_colab_run_script
        script = load_colab_run_script(include_token=True)
        if script:
            return script
    except Exception:
        pass
    cur = os.path.abspath(os.path.dirname(__file__))
    for _ in range(4):
        candidate = os.path.join(cur, "colab", "colab_run_script.py")
        if os.path.exists(candidate):
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except Exception:
                pass
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return ""


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📖 Hướng Dẫn Sử Dụng & Mã Nguồn Colab · G-OmniVoice Studio (VN · EN)")
        self.resize(780, 590)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        t = get_theme_tokens()

        # Header Title
        title_lbl = QLabel(f"🎙️ G-OMNIVOICE STUDIO (VN · EN) · <span style='color: {t['purple_text']};'>HƯỚNG DẪN & CODE COLAB GPU</span>")
        title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {t['accent_text']}; margin-bottom: 2px;")
        layout.addWidget(title_lbl)

        author_lbl = QLabel(
            "<b>Tác giả:</b> Đặng Bảo Hưng &nbsp;|&nbsp; <b>Hotline/Zalo:</b> 0338484668<br>"
            "<b>Model lõi:</b> g-group-ai-lab/g-omnivoice (Tiếng Việt Core + Tiếng Anh · 24kHz) &nbsp;|&nbsp; <b>Hỗ trợ:</b> Google Colab / Kaggle GPU"
        )
        author_lbl.setStyleSheet(f"font-size: 12px; color: {t['text_muted']}; margin-bottom: 6px;")
        layout.addWidget(author_lbl)

        tabs = QTabWidget()

        # Tab 1: Detailed Guide
        tab_guide = QWidget()
        guide_layout = QVBoxLayout(tab_guide)
        txt_guide = QTextEdit()
        txt_guide.setReadOnly(True)
        txt_guide.setStyleSheet(f"""
            QTextEdit {{
                background-color: {t['surface_code']};
                color: {t['text_primary']};
                border: 1px solid {t['border']};
                border-radius: 8px;
                padding: 12px;
                font-size: 13px;
                line-height: 1.6;
            }}
        """)
        txt_guide.setHtml(f"""
            <div style="color: {t['text_primary']}; font-family: Segoe UI, sans-serif;">
                <p><b style="color: {t['accent_text']};">OmniVoice Colab Studio</b> hỗ trợ kết nối <b>Google Colab GPU (Tesla T4 / A100 / L4)</b> hoàn toàn miễn phí qua Cloudflare Tunnel. Bạn có thể tạo giọng, clone voice và tạo audio phụ đề SRT siêu tốc mà <b style="color: {t['success_text']};">không tốn tài nguyên máy tính cá nhân!</b></p>
                
                <h3 style="color: {t['purple_text']}; margin-top: 14px; margin-bottom: 8px;">🚀 CÁC BƯỚC KẾT NỐI COLAB ĐƠN GIẢN:</h3>
                <ol style="line-height: 1.8; color: {t['text_secondary']};">
                    <li><b>Bước 1:</b> Mở trang web <b>Google Colab</b>. Bạn có thể:
                        <ul>
                            <li>Vào tab <b>Upload</b> chọn file <code style="background-color: {t['indigo_bg']}; color: {t['indigo_text']}; padding: 2px 6px; border-radius: 4px;">colab/OmniVoice_Colab_Server.ipynb</code> đi kèm thư mục tool.</li>
                            <li><b>HOẶC:</b> Mở sang tab <b>"💻 Mã Nguồn Chạy Colab (Copy 1-Click)"</b> bên cạnh, bấm nút sao chép code rồi dán thẳng vào ô trống trên Colab!</li>
                        </ul>
                    </li>
                    <li><b>Bước 2:</b> Trên menu Colab: chọn <b>Runtime</b> ➔ <b>Change runtime type</b> ➔ Chọn <b>T4 GPU</b> ➔ Bấm <b>Save</b>.</li>
                    <li><b>Bước 3:</b> Chọn <b>Runtime</b> ➔ <b>Run all</b> (hoặc phím tắt <code style="background-color: {t['indigo_bg']}; color: {t['indigo_text']}; padding: 2px 6px; border-radius: 4px;">Ctrl + F9</code>). Đợi khoảng 2-3 phút, Colab sẽ in ra dòng link:
                        <br><b style="color: {t['success_text']}; font-size: 13px;">👉 LINK COLAB CỦA BẠN: https://xxxx-xxxx.trycloudflare.com</b>
                    </li>
                    <li><b>Bước 4:</b> Sao chép đường link đó và quay lại phần mềm OmniVoice:
                        <ul>
                            <li>Dán đường link vào ô <b>Colab URL</b> của Workflow tương ứng.</li>
                            <li>Bấm nút <b>Kết nối</b>.</li>
                        </ul>
                    </li>
                </ol>
                <div style="background-color: {t['success_bg']}; color: {t['success_text']}; border: 1px solid {t['success_border']}; padding: 8px 16px; border-radius: 6px; font-weight: bold; width: fit-content; margin-top: 10px;">
                    ● Đã kết nối Colab · GPU sẵn sàng
                </div>
                <hr style="border: 0; border-top: 1px solid {t['border']}; margin: 14px 0;">
                <p style="color: {t['text_muted']}; font-size: 12px;">
                    <b style="color: {t['warn_text']};">💡 Mẹo Multi-Workflow:</b> Bạn có thể mở nhiều tab Colab (mỗi tab 1 GPU) để tạo ra nhiều link URL khác nhau, sau đó gắn mỗi URL vào 1 Workflow để chạy song song siêu tốc!
                </p>
            </div>
        """)
        guide_layout.addWidget(txt_guide)
        tabs.addTab(tab_guide, "📖 Hướng Dẫn Kết Nối")

        # Tab 2: Full Colab Code
        tab_code = QWidget()
        code_layout = QVBoxLayout(tab_code)
        
        lbl_code_desc = QLabel("💡 Bạn chỉ cần sao chép toàn bộ đoạn code dưới đây và dán vào 1 ô (cell) trên Google Colab rồi bấm Run:")
        lbl_code_desc.setStyleSheet(f"color: {t['warn_text']}; font-weight: 600; font-size: 12px; margin-bottom: 4px;")
        code_layout.addWidget(lbl_code_desc)

        txt_colab_code = QPlainTextEdit()
        script_code = _get_colab_script()
        txt_colab_code.setPlainText(script_code.strip())
        txt_colab_code.setReadOnly(True)
        txt_colab_code.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        txt_colab_code.setStyleSheet(f"""
            QPlainTextEdit {{
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 12px;
                background-color: {t['surface_code']};
                color: {t['code_fg']};
                border: 1px solid {t['border']};
                border-radius: 8px;
                padding: 10px;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
            }}
        """)
        code_layout.addWidget(txt_colab_code)

        self.btn_copy_code = QPushButton("📋 Sao Chép Toàn Bộ Mã Nguồn Colab (Copy Code)")
        self.btn_copy_code.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #10b981);
                color: #ffffff;
                font-weight: 700;
                padding: 10px;
                font-size: 13px;
                border-radius: 8px;
                border: none;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #34d399);
            }
        """)
        self.btn_copy_code.clicked.connect(self.copy_colab_code)
        code_layout.addWidget(self.btn_copy_code)

        tabs.addTab(tab_code, "💻 Mã Nguồn Chạy Colab (Copy 1-Click)")

        layout.addWidget(tabs)

        # Action Buttons
        btn_layout = QHBoxLayout()
        btn_open_folder = QPushButton("📂 Mở thư mục File Colab (.ipynb)")
        btn_open_folder.clicked.connect(self.open_colab_folder)
        btn_open_web = QPushButton("🌐 Mở Google Colab trên trình duyệt")
        btn_open_web.clicked.connect(self.open_colab_web)
        
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)

        btn_layout.addWidget(btn_open_folder)
        btn_layout.addWidget(btn_open_web)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)

    def copy_colab_code(self):
        script_code = _get_colab_script()
        clipboard = QApplication.clipboard()
        clipboard.setText(script_code.strip())
        if hasattr(self, 'btn_copy_code'):
            self.btn_copy_code.setText("✅ Đã sao chép vào bộ nhớ tạm (Clipboard)!")
            QTimer.singleShot(2500, self._restore_copy_button)

    def _restore_copy_button(self):
        if hasattr(self, 'btn_copy_code'):
            self.btn_copy_code.setText("📋 Sao Chép Toàn Bộ Mã Nguồn Colab (Copy Code)")

    def open_colab_folder(self):
        cur = os.path.abspath(os.path.dirname(__file__))
        for _ in range(4):
            candidate = os.path.join(cur, "colab")
            if os.path.exists(candidate):
                QDesktopServices.openUrl(QUrl.fromLocalFile(candidate))
                return
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        QMessageBox.information(self, "Thông báo", "Không tìm thấy thư mục colab.")

    def open_colab_web(self):
        QDesktopServices.openUrl(QUrl("https://colab.research.google.com/"))
