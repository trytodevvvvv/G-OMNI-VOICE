"""
OmniVoice Studio GUI Design System & QSS Stylesheet
Pro Studio Eye-Comfort Edition (Neutral Carbon Dark & Warm Daylight Themes)
Designed for zero eye strain during long script editing & audio production sessions.
"""
import os
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import (
    QImage, QPainter, QColor, QLinearGradient, QRadialGradient, QPen, QBrush, QPainterPath
)
from PySide6.QtWidgets import (
    QGraphicsDropShadowEffect, QDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame, QMessageBox, QApplication, QAbstractScrollArea,
    QScrollArea, QWidget, QSizePolicy
)

CURRENT_THEME = "dark"  # "dark" (Studio Carbon Dark) or "light" (Studio Warm Daylight)


def get_theme_tokens(theme_name: str = None) -> dict:
    """Bảng token màu chuẩn Pro Studio cho cả Dark (Carbon) và Light (Warm Daylight)."""
    is_light = ((theme_name or CURRENT_THEME) == "light")
    if is_light:
        return {
            "is_light": True,
            "bg_window": "#f1f5f9",
            "surface": "#ffffff",
            "surface_subtle": "#f8fafc",
            "surface_hover": "#f1f5f9",
            "surface_code": "#f8fafc",
            "surface_alt": "#e2e8f0",
            "border": "#cbd5e1",
            "border_subtle": "#e2e8f0",
            "text_primary": "#0f172a",
            "text_secondary": "#334155",
            "text_muted": "#64748b",
            "accent_text": "#1d4ed8",
            "accent_bright": "#2563eb",
            "accent_bg": "#eff6ff",
            "accent_border": "#93c5fd",
            "indigo_text": "#4338ca",
            "indigo_bg": "#eef2ff",
            "indigo_border": "#c7d2fe",
            "purple_text": "#7c3aed",
            "purple_bg": "#f5f3ff",
            "purple_border": "#ddd6fe",
            "success_text": "#047857",
            "success_bg": "#ecfdf5",
            "success_border": "#6ee7b7",
            "warn_text": "#b45309",
            "warn_bg": "#fffbeb",
            "warn_border": "#fcd34d",
            "error_text": "#dc2626",
            "error_bg": "#fef2f2",
            "error_border": "#fca5a5",
            "neutral_bg": "#f1f5f9",
            "neutral_text": "#475569",
            "neutral_border": "#cbd5e1",
            "table_bg": "#ffffff",
            "table_header_bg": "#e2e8f0",
            "table_header_fg": "#0f172a",
            "table_grid": "#e2e8f0",
            "code_fg": "#1e3a8a",
            "code_fg_alt": "#0f766e",
        }
    return {
        "is_light": False,
        "bg_window": "#111318",
        "surface": "#171a21",
        "surface_subtle": "#14171f",
        "surface_hover": "#212632",
        "surface_code": "#0f172a",
        "surface_alt": "#1e293b",
        "border": "#334155",
        "border_subtle": "#262b36",
        "text_primary": "#f3f4f6",
        "text_secondary": "#cbd5e1",
        "text_muted": "#94a3b8",
        "accent_text": "#38bdf8",
        "accent_bright": "#60a5fa",
        "accent_bg": "rgba(56, 189, 248, 0.10)",
        "accent_border": "#0284c7",
        "indigo_text": "#a5b4fc",
        "indigo_bg": "#1e1b4b",
        "indigo_border": "#4338ca",
        "purple_text": "#c084fc",
        "purple_bg": "rgba(168, 85, 247, 0.10)",
        "purple_border": "#7c3aed",
        "success_text": "#34d399",
        "success_bg": "#064e3b",
        "success_border": "#059669",
        "warn_text": "#fbbf24",
        "warn_bg": "#451a03",
        "warn_border": "#d97706",
        "error_text": "#f87171",
        "error_bg": "#450a0a",
        "error_border": "#dc2626",
        "neutral_bg": "#172033",
        "neutral_text": "#94a3b8",
        "neutral_border": "#334155",
        "table_bg": "#0f172a",
        "table_header_bg": "#1e293b",
        "table_header_fg": "#cbd5e1",
        "table_grid": "#1e293b",
        "code_fg": "#38bdf8",
        "code_fg_alt": "#a5f3fc",
    }


def get_status_badge_stylesheet(status: str = "disconnected") -> str:
    """Trả về QSS chuẩn 4 trạng thái kết nối GPU tự động theo theme Sáng / Tối."""
    t = get_theme_tokens()
    if status == "connected":
        bg, fg, bd, fw = t["success_bg"], t["success_text"], t["success_border"], "bold"
    elif status == "connecting":
        bg, fg, bd, fw = t["warn_bg"], t["warn_text"], t["warn_border"], "bold"
    elif status == "error":
        bg, fg, bd, fw = t["error_bg"], t["error_text"], t["error_border"], "bold"
    else:
        bg, fg, bd, fw = t["neutral_bg"], t["neutral_text"], t["neutral_border"], "600"
    return f"""
        QLabel {{
            background-color: {bg};
            color: {fg};
            border: 1px solid {bd};
            border-radius: 6px;
            padding: 6px 14px;
            font-weight: {fw};
            font-size: 12px;
        }}
    """


def scroll_parent_scroll_area(widget, wheel_event) -> bool:
    """
    Khi người dùng lăn chuột trên QComboBox / StudioComboBox nằm trong bảng QTableWidget / QScrollArea:
    - Khóa không cho dropdown tự nhảy giá trị.
    - Trực tiếp điều khiển thanh cuộn dọc của bảng cha trượt mượt mà lên/xuống.
    """
    p = widget.parentWidget() if widget is not None else None
    while p is not None:
        if isinstance(p, QAbstractScrollArea):
            sb = p.verticalScrollBar()
            if sb is not None and sb.maximum() > 0:
                delta = wheel_event.angleDelta().y()
                if delta == 0:
                    delta = wheel_event.pixelDelta().y()
                if delta != 0:
                    if sb.maximum() <= 50 and sb.singleStep() == 1:
                        step = 1
                    else:
                        step = 38 if abs(delta) >= 60 else max(14, abs(delta))
                    if delta > 0:
                        sb.setValue(max(sb.minimum(), sb.value() - step))
                    else:
                        sb.setValue(min(sb.maximum(), sb.value() + step))
            return True
        p = p.parentWidget()
    return False


class _StatusBadgeWidget(QWidget):
    """Vẽ biểu tượng trạng thái vector sắc nét (chống vỡ/nhòe emoji trên Windows DPI)."""

    def __init__(self, visual_kind: str, is_light: bool = False, parent=None):
        super().__init__(parent)
        self.visual_kind = visual_kind
        self.is_light = is_light
        self.setFixedSize(38, 38)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        if self.visual_kind == "success":
            fg = QColor("#059669" if self.is_light else "#34d399")
            bg = QColor(16, 185, 129, 28 if self.is_light else 34)
            ring = QColor(16, 185, 129, 95 if self.is_light else 110)
        elif self.visual_kind == "warning":
            fg = QColor("#d97706" if self.is_light else "#fbbf24")
            bg = QColor(245, 158, 11, 28 if self.is_light else 34)
            ring = QColor(245, 158, 11, 95 if self.is_light else 110)
        elif self.visual_kind == "critical":
            fg = QColor("#dc2626" if self.is_light else "#f87171")
            bg = QColor(220, 38, 38, 26 if self.is_light else 34)
            ring = QColor(220, 38, 38, 95 if self.is_light else 110)
        else:
            fg = QColor("#2563eb" if self.is_light else "#60a5fa")
            bg = QColor(37, 99, 235, 26 if self.is_light else 34)
            ring = QColor(37, 99, 235, 95 if self.is_light else 110)

        rect = QRectF(1.5, 1.5, self.width() - 3.0, self.height() - 3.0)
        painter.setPen(QPen(ring, 1.4))
        painter.setBrush(QBrush(bg))
        painter.drawEllipse(rect)

        pen = QPen(fg, 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(pen)
        cx = self.width() / 2.0
        cy = self.height() / 2.0

        if self.visual_kind == "success":
            path = QPainterPath()
            path.moveTo(cx - 6.5, cy + 0.5)
            path.lineTo(cx - 1.8, cy + 5.2)
            path.lineTo(cx + 7.0, cy - 4.8)
            painter.drawPath(path)
        elif self.visual_kind == "critical":
            painter.drawLine(QPointF(cx - 5.0, cy - 5.0), QPointF(cx + 5.0, cy + 5.0))
            painter.drawLine(QPointF(cx + 5.0, cy - 5.0), QPointF(cx - 5.0, cy + 5.0))
        elif self.visual_kind == "warning":
            painter.drawLine(QPointF(cx, cy - 6.0), QPointF(cx, cy + 1.5))
            painter.setBrush(QBrush(fg))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(cx, cy + 5.8), 1.4, 1.4)
        elif self.visual_kind == "question":
            font = painter.font()
            font.setFamily("Segoe UI")
            font.setPixelSize(18)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter, "?")
        else:
            painter.setBrush(QBrush(fg))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(cx, cy - 5.5), 1.4, 1.4)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx, cy - 1.2), QPointF(cx, cy + 6.0))

        painter.end()


class LiquidMessageBox(QDialog):
    """
    Hộp thoại thông báo chuẩn Pro Studio Eye-Comfort (phẳng liền khối, không lồng khung,
    tự động đồng bộ Dark / Daylight và nhận diện trạng thái Hoàn Thành).
    """
    def __init__(self, kind: str, title: str, text: str, parent=None, buttons=None, default_button=None):
        super().__init__(parent)
        self.kind = kind
        self.result_button = QMessageBox.No if kind == "question" else QMessageBox.Ok

        # Loại bỏ khung lồng & ẩn icon mặc định trống trên thanh tiêu đề Windows
        self.setWindowFlags(
            Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint | Qt.WindowCloseButtonHint
        )
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setMaximumWidth(540)
        self.setMaximumHeight(440)

        raw_title = (title or "Thông báo").strip()
        clean_msg = (text or "").strip()

        # Tự nhận diện thông báo hoàn thành / thành công để dùng badge dấu tích xanh
        visual_kind = kind
        combined_check = f"{raw_title} {clean_msg}".lower()
        if kind == "information" and any(
            kw in combined_check for kw in ("hoàn thành", "thành công", "đã tạo", "đã lưu", "xong", "✅", "🎉")
        ):
            visual_kind = "success"
        self.visual_kind = visual_kind

        os_title_map = {
            "success":     "OmniVoice Studio · Hoàn thành",
            "information": "OmniVoice Studio · Thông báo",
            "warning":     "OmniVoice Studio · Cảnh báo",
            "critical":    "OmniVoice Studio · Lỗi",
            "question":    "OmniVoice Studio · Xác nhận",
        }
        self.setWindowTitle(os_title_map.get(visual_kind, "OmniVoice Studio · Thông báo"))

        is_light = (CURRENT_THEME == "light")
        self._surface_bg = "#ffffff" if is_light else "#181b22"
        footer_bg = "#f8fafc" if is_light else "#12151b"
        footer_border = "#e2e8f0" if is_light else "#262b36"
        title_color = "#0f172a" if is_light else "#f3f4f6"
        body_color = "#475569" if is_light else "#cbd5e1"

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Vùng nội dung chính (phẳng liền khối với cửa sổ, không lồng card bo góc)
        body_container = QWidget(self)
        body_container.setObjectName("studioMsgBody")
        body_container.setStyleSheet("QWidget#studioMsgBody { background: transparent; }")
        body_outer = QVBoxLayout(body_container)
        body_outer.setContentsMargins(22, 20, 22, 18)
        body_outer.setSpacing(0)

        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(14)

        badge_icon = _StatusBadgeWidget(visual_kind, is_light=is_light, parent=body_container)
        body_row.addWidget(badge_icon, alignment=Qt.AlignTop)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 1, 0, 0)
        text_col.setSpacing(6)
        text_col.setAlignment(Qt.AlignTop)

        lbl_title = QLabel(raw_title)
        lbl_title.setTextFormat(Qt.PlainText)
        lbl_title.setWordWrap(True)
        lbl_title.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        lbl_title.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        lbl_title.setStyleSheet(f"""
            QLabel {{
                color: {title_color};
                font-size: 14px;
                font-weight: 700;
                background: transparent;
            }}
        """)
        text_col.addWidget(lbl_title)

        lbl_msg = QLabel(clean_msg)
        lbl_msg.setTextFormat(Qt.PlainText)
        lbl_msg.setWordWrap(True)
        lbl_msg.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        lbl_msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lbl_msg.setStyleSheet(f"""
            QLabel {{
                color: {body_color};
                font-size: 12.5px;
                line-height: 1.45;
                background: transparent;
            }}
        """)

        if len(clean_msg) > 360 or clean_msg.count("\n") > 8:
            msg_scroll = QScrollArea()
            msg_scroll.setWidgetResizable(True)
            msg_scroll.setFrameShape(QFrame.NoFrame)
            msg_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            msg_scroll.setMinimumHeight(110)
            msg_scroll.setMaximumHeight(230)
            msg_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
            msg_container = QWidget()
            msg_container.setStyleSheet("background: transparent;")
            mc_lay = QVBoxLayout(msg_container)
            mc_lay.setContentsMargins(0, 0, 6, 0)
            mc_lay.setSpacing(0)
            mc_lay.addWidget(lbl_msg, alignment=Qt.AlignTop)
            mc_lay.addStretch()
            msg_scroll.setWidget(msg_container)
            text_col.addWidget(msg_scroll)
        else:
            text_col.addWidget(lbl_msg, alignment=Qt.AlignTop)

        body_row.addLayout(text_col, stretch=1)
        body_outer.addLayout(body_row)
        root_layout.addWidget(body_container, stretch=1)

        # Thanh Footer tách tông gọn đẹp chuẩn Pro Studio
        footer_bar = QFrame(self)
        footer_bar.setObjectName("studioMsgFooter")
        footer_bar.setStyleSheet(f"""
            QFrame#studioMsgFooter {{
                background-color: {footer_bg};
                border-top: 1px solid {footer_border};
                border-left: none;
                border-right: none;
                border-bottom: none;
            }}
        """)
        btn_row = QHBoxLayout(footer_bar)
        btn_row.setContentsMargins(20, 11, 20, 11)
        btn_row.setSpacing(10)
        btn_row.addStretch()

        sec_bg = "#ffffff" if is_light else "#232834"
        sec_hover = "#f1f5f9" if is_light else "#2d3342"
        sec_fg = "#334155" if is_light else "#e5e7eb"
        sec_border = "#cbd5e1" if is_light else "#363e52"

        if kind == "question":
            btn_no = QPushButton("Hủy bỏ")
            btn_no.setCursor(Qt.PointingHandCursor)
            btn_no.setMinimumWidth(92)
            btn_no.setFixedHeight(32)
            btn_no.setStyleSheet(f"""
                QPushButton {{
                    background-color: {sec_bg};
                    color: {sec_fg};
                    border: 1px solid {sec_border};
                    border-radius: 6px;
                    padding: 0px 16px;
                    font-weight: 600;
                    font-size: 12.5px;
                }}
                QPushButton:hover {{
                    background-color: {sec_hover};
                    border-color: #3b82f6;
                }}
            """)
            btn_no.clicked.connect(self._on_no)

            btn_yes = QPushButton("Đồng ý")
            btn_yes.setCursor(Qt.PointingHandCursor)
            btn_yes.setMinimumWidth(96)
            btn_yes.setFixedHeight(32)
            btn_yes.setStyleSheet("""
                QPushButton {
                    background-color: #2563eb;
                    color: #ffffff;
                    border: 1px solid #3b82f6;
                    border-radius: 6px;
                    padding: 0px 18px;
                    font-weight: 700;
                    font-size: 12.5px;
                }
                QPushButton:hover {
                    background-color: #1d4ed8;
                }
            """)
            btn_yes.clicked.connect(self._on_yes)
            btn_row.addWidget(btn_no)
            btn_row.addWidget(btn_yes)
            if default_button == QMessageBox.No:
                btn_no.setDefault(True)
            else:
                btn_yes.setDefault(True)
        else:
            btn_ok = QPushButton("OK")
            btn_ok.setCursor(Qt.PointingHandCursor)
            btn_ok.setMinimumWidth(92)
            btn_ok.setFixedHeight(32)
            btn_ok.setDefault(True)
            btn_ok.setStyleSheet("""
                QPushButton {
                    background-color: #2563eb;
                    color: #ffffff;
                    border: 1px solid #3b82f6;
                    border-radius: 6px;
                    padding: 0px 22px;
                    font-weight: 700;
                    font-size: 12.5px;
                }
                QPushButton:hover {
                    background-color: #1d4ed8;
                }
            """)
            btn_ok.clicked.connect(self._on_ok)
            btn_row.addWidget(btn_ok)

        root_layout.addWidget(footer_bar)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(self._surface_bg))
        painter.end()

    def _on_ok(self):
        self.result_button = QMessageBox.Ok
        self.accept()

    def _on_yes(self):
        self.result_button = QMessageBox.Yes
        self.accept()

    def _on_no(self):
        self.result_button = QMessageBox.No
        self.reject()


def install_liquid_messagebox():
    if getattr(QMessageBox, "_liquid_patched", False):
        return

    def _show_liquid(kind: str, parent, title: str, text: str, buttons=None, default_button=None):
        dlg = LiquidMessageBox(kind, title, text, parent=parent, buttons=buttons, default_button=default_button)
        dlg.exec()
        return dlg.result_button

    QMessageBox.information = staticmethod(
        lambda parent, title, text, buttons=QMessageBox.Ok, defaultButton=QMessageBox.NoButton:
            _show_liquid("information", parent, title, text, buttons, defaultButton)
    )
    QMessageBox.warning = staticmethod(
        lambda parent, title, text, buttons=QMessageBox.Ok, defaultButton=QMessageBox.NoButton:
            _show_liquid("warning", parent, title, text, buttons, defaultButton)
    )
    QMessageBox.critical = staticmethod(
        lambda parent, title, text, buttons=QMessageBox.Ok, defaultButton=QMessageBox.NoButton:
            _show_liquid("critical", parent, title, text, buttons, defaultButton)
    )
    QMessageBox.question = staticmethod(
        lambda parent, title, text, buttons=(QMessageBox.Yes | QMessageBox.No), defaultButton=QMessageBox.NoButton:
            _show_liquid("question", parent, title, text, buttons, defaultButton)
    )
    QMessageBox._liquid_patched = True


_UI_ASSETS_READY = False


def ensure_ui_assets(force: bool = False):
    """
    Khởi tạo bộ công tắc gạt Pro Studio dịu mắt (Dark + Light)
    và icon mũi tên dropdown trung tính (Dark + Light).
    """
    global _UI_ASSETS_READY
    assets_dir = os.path.join("user_data", "omnivoice", "assets")
    off_path = os.path.join(assets_dir, "switch_off.png")
    off_light_path = os.path.join(assets_dir, "switch_off_light.png")
    on_path = os.path.join(assets_dir, "switch_on.png")
    chevron_path = os.path.join(assets_dir, "chevron_down.png")
    chevron_light_path = os.path.join(assets_dir, "chevron_down_light.png")

    if (
        not force
        and _UI_ASSETS_READY
        and os.path.exists(off_path)
        and os.path.exists(off_light_path)
        and os.path.exists(on_path)
        and os.path.exists(chevron_path)
        and os.path.exists(chevron_light_path)
    ):
        return

    os.makedirs(assets_dir, exist_ok=True)

    try:
        # 1. Render switch_off.png (34x18) - Dark Neutral Slate Track
        img_off = QImage(34, 18, QImage.Format_ARGB32_Premultiplied)
        img_off.fill(Qt.transparent)
        p = QPainter(img_off)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(QColor("#4b5563"), 1.0))
        p.setBrush(QBrush(QColor("#2b303c")))
        p.drawRoundedRect(QRectF(1.0, 1.0, 32.0, 16.0), 8.0, 8.0)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor("#d1d5db")))
        p.drawEllipse(QRectF(3.2, 2.8, 12.4, 12.4))
        p.end()
        img_off.save(off_path, "PNG")

        # 1b. Render switch_off_light.png (34x18) - Crisp Silver Light Track
        img_off_l = QImage(34, 18, QImage.Format_ARGB32_Premultiplied)
        img_off_l.fill(Qt.transparent)
        pl = QPainter(img_off_l)
        pl.setRenderHint(QPainter.Antialiasing, True)
        pl.setPen(QPen(QColor("#94a3b8"), 1.0))
        pl.setBrush(QBrush(QColor("#cbd5e1")))
        pl.drawRoundedRect(QRectF(1.0, 1.0, 32.0, 16.0), 8.0, 8.0)
        pl.setPen(Qt.NoPen)
        pl.setBrush(QBrush(QColor("#ffffff")))
        pl.drawEllipse(QRectF(3.2, 2.8, 12.4, 12.4))
        pl.end()
        img_off_l.save(off_light_path, "PNG")

        # 2. Render switch_on.png (34x18) - Calm Studio Blue Track (Zero Purple/Neon Glare)
        img_on = QImage(34, 18, QImage.Format_ARGB32_Premultiplied)
        img_on.fill(Qt.transparent)
        p2 = QPainter(img_on)
        p2.setRenderHint(QPainter.Antialiasing, True)
        p2.setPen(QPen(QColor("#3b82f6"), 1.0))
        p2.setBrush(QBrush(QColor("#2563eb")))
        p2.drawRoundedRect(QRectF(1.0, 1.0, 32.0, 16.0), 8.0, 8.0)
        p2.setPen(Qt.NoPen)
        p2.setBrush(QBrush(QColor("#ffffff")))
        p2.drawEllipse(QRectF(18.4, 2.8, 12.4, 12.4))
        p2.end()
        img_on.save(on_path, "PNG")

        # 3. Render chevron_down.png (14x14) - Dark Theme Silver Chevron
        img_chev = QImage(14, 14, QImage.Format_ARGB32_Premultiplied)
        img_chev.fill(Qt.transparent)
        p3 = QPainter(img_chev)
        p3.setRenderHint(QPainter.Antialiasing, True)
        pen_chev = QPen(QColor("#94a3b8"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p3.setPen(pen_chev)
        path = QPainterPath()
        path.moveTo(3.0, 5.0)
        path.lineTo(7.0, 9.2)
        path.lineTo(11.0, 5.0)
        p3.drawPath(path)
        p3.end()
        img_chev.save(chevron_path, "PNG")

        # 3b. Render chevron_down_light.png (14x14) - Light Theme Crisp Slate Chevron
        img_chev_l = QImage(14, 14, QImage.Format_ARGB32_Premultiplied)
        img_chev_l.fill(Qt.transparent)
        p4 = QPainter(img_chev_l)
        p4.setRenderHint(QPainter.Antialiasing, True)
        p4.setPen(QPen(QColor("#475569"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p4.drawPath(path)
        p4.end()
        img_chev_l.save(chevron_light_path, "PNG")

        _UI_ASSETS_READY = True
    except Exception:
        pass


def paint_aurora_backdrop(widget, painter: QPainter):
    """
    Vẽ nền phẳng tĩnh lặng chuẩn Pro Studio (Xám Carbon #111318 hoặc Sáng Daylight #f1f5f9).
    Loại bỏ hoàn toàn các vệt màu loang lổ gây mỏi mắt.
    """
    rect = widget.rect()
    bg_hex = "#f1f5f9" if CURRENT_THEME == "light" else "#111318"
    painter.fillRect(rect, QColor(bg_hex))


def apply_elevated_shadow(widget, blur_radius: int = 20, offset_y: int = 3, alpha: int = 60):
    """Giữ giao diện phẳng, sắc nét, không dùng bóng đổ dày gây nhòe biên chữ."""
    return


def apply_neon_button_glow(widget, color_hex: str = "#2563eb", blur_radius: int = 14, offset_y: int = 2):
    """Tắt hiệu ứng phát sáng neon dưới chân nút để bảo vệ mắt khi làm việc lâu."""
    return


# ==============================================================================
# THEME 1: PRO STUDIO CARBON DARK (DEFAULT - ZERO EYE STRAIN, NEUTRAL SLATE)
# ==============================================================================
STUDIO_DARK_STYLE = """
QWidget {
    background: transparent;
    color: #e5e7eb;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 13px;
}

QMainWindow, QDialog {
    background-color: #111318;
}

QMessageBox, QInputDialog, QFileDialog {
    background-color: #181b22;
}

/* --- STUDIO CARDS & CONTAINERS (NEUTRAL CARBON SLATE, SUBTLE 1PX BORDER) --- */
QFrame#heroHeaderFrame {
    background-color: #171a21;
    border: 1px solid #262b36;
    border-radius: 10px;
}

QFrame#heroHeaderFrame QPushButton {
    padding: 5px 10px;
}

QFrame#sidebarCard {
    background-color: #171a21;
    border: 1px solid #262b36;
    border-radius: 10px;
}

QFrame#tabNavDock {
    background-color: #171a21;
    border: 1px solid #262b36;
    border-radius: 10px;
}

QFrame#editorCard {
    background-color: #171a21;
    border: 1px solid #262b36;
    border-radius: 10px;
}

QGroupBox {
    background-color: #171a21;
    border: 1px solid #262b36;
    border-radius: 10px;
    margin-top: 0px;
    padding-top: 28px;
    padding-left: 10px;
    padding-right: 10px;
    padding-bottom: 9px;
    font-size: 12.5px;
    font-weight: 700;
    color: #f3f4f6;
}

QGroupBox::title {
    subcontrol-origin: padding;
    subcontrol-position: top left;
    left: 12px;
    top: 7px;
    padding: 0px 4px;
    background: transparent;
    border: none;
    color: #e5e7eb;
    font-size: 12.5px;
    font-weight: 700;
}

/* --- LABELS (CLEAN NEUTRAL CONTRAST, NO BOXED PILLS AROUND SLIDER NUMBERS) --- */
QLabel {
    background-color: transparent;
    color: #d1d5db;
    font-size: 12.5px;
}

QLabel[pill="true"] {
    background: transparent;
    color: #f3f4f6;
    border: none;
    padding: 1px 4px;
    font-weight: 700;
    font-size: 12px;
}

/* --- INPUT WELLS (SOFT CHARCOAL #12151B - NO HARSH BLACK HOLES) --- */
QLineEdit {
    background-color: #12151b;
    color: #f3f4f6;
    border: 1px solid #2d3342;
    border-radius: 7px;
    padding: 5px 10px;
    min-height: 22px;
    font-size: 12.5px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}

QTextEdit, QPlainTextEdit {
    background-color: #12151b;
    color: #f3f4f6;
    border: 1px solid #2d3342;
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 13.5px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}

QPlainTextEdit#telemetryConsole {
    background-color: #12151b;
    color: #d1d5db;
    border: 1px solid #262b36;
    border-radius: 7px;
    font-family: 'Consolas', 'JetBrains Mono', monospace;
    font-size: 11.5px;
    padding: 6px 10px;
}

QLineEdit:hover, QTextEdit:hover, QPlainTextEdit:hover {
    border: 1px solid #475569;
}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border: 1px solid #3b82f6;
    background-color: #101318;
}

/* --- COMBOBOX (CLEAN STUDIO DROPDOWN) --- */
QComboBox {
    background-color: #212631;
    color: #f3f4f6;
    border: 1px solid #333a4b;
    border-radius: 7px;
    padding: 4px 10px;
    min-height: 22px;
    font-size: 12.5px;
    font-weight: 600;
}

QComboBox:hover {
    background-color: #282e3d;
    border: 1px solid #4b5563;
}

QComboBox:focus {
    border: 1px solid #3b82f6;
}

QComboBox:disabled {
    background-color: #161920;
    color: #6b7280;
    border: 1px solid #232733;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    border: none;
    width: 24px;
    background: transparent;
}

QComboBox::down-arrow {
    image: url("user_data/omnivoice/assets/chevron_down.png");
    width: 12px;
    height: 12px;
    margin-right: 4px;
}

QComboBox QAbstractItemView {
    background-color: #1c202a;
    color: #f3f4f6;
    border: 1px solid #3b82f6;
    border-radius: 7px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
    padding: 4px;
    outline: none;
}

/* --- PILL TOGGLE SWITCH CHECKBOXES --- */
QCheckBox {
    background-color: transparent;
    color: #e5e7eb;
    font-size: 12.5px;
    font-weight: 600;
    spacing: 7px;
}

QCheckBox::indicator {
    width: 34px;
    height: 18px;
}

QCheckBox::indicator:unchecked {
    image: url("user_data/omnivoice/assets/switch_off.png");
}

QCheckBox::indicator:checked {
    image: url("user_data/omnivoice/assets/switch_on.png");
}

/* --- TABLES & LISTS (CLEAN READABLE ROWS) --- */
QTableWidget {
    background-color: #12151b;
    alternate-background-color: #161a22;
    gridline-color: #222733;
    border: 1px solid #282e3d;
    border-radius: 8px;
    color: #e5e7eb;
    font-size: 12px;
    selection-background-color: #1e3a8a;
    selection-color: #ffffff;
    outline: none;
}

QHeaderView::section {
    background-color: #1d222d;
    color: #e5e7eb;
    font-weight: 700;
    font-size: 11.5px;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #333a4b;
}

QTableWidget::item {
    padding: 4px 6px;
    border-bottom: 1px solid #1e232e;
}

QFrame#rosterHeaderFrame {
    background-color: #1d222d;
    border: 1px solid #2d3342;
    border-bottom: 1px solid #3b82f6;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}

QFrame#rosterHeaderFrame QLabel {
    color: #e5e7eb;
    font-size: 11.5px;
    font-weight: 700;
    background: transparent;
    border: none;
}

QTableWidget#rosterTable {
    background-color: #12151b;
    gridline-color: #1f2430;
    border: 1px solid #2d3342;
    border-top: none;
    border-bottom-left-radius: 8px;
    border-bottom-right-radius: 8px;
    selection-background-color: transparent;
    outline: none;
    padding: 0px;
}

/* --- SLIDERS (CALM STUDIO BLUE TRACK, NO NEON PURPLE) --- */
QSlider {
    background-color: transparent;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #282e3d;
    border: none;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #f8fafc;
    border: 2px solid #2563eb;
    width: 13px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #ffffff;
    border: 2px solid #60a5fa;
}

/* --- PROGRESS BAR --- */
QProgressBar {
    background-color: #12151b;
    border: 1px solid #282e3d;
    border-radius: 6px;
    text-align: center;
    color: #f3f4f6;
    font-weight: bold;
    font-size: 11px;
    height: 12px;
}

QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 5px;
}

/* --- WORKFLOW SIDEBAR LIST --- */
QListWidget {
    background-color: #12151b;
    border: 1px solid #282e3d;
    border-radius: 8px;
    padding: 5px;
    outline: none;
    color: #e5e7eb;
}

QListWidget#workflowList {
    background-color: #13161d;
    border: 1px solid #242936;
    border-radius: 8px;
    padding: 5px;
    outline: none;
}

QListWidget#workflowList::item {
    background-color: #1c202a;
    color: #d1d5db;
    padding: 9px 11px;
    margin: 2px 0px;
    border-radius: 7px;
    border: 1px solid #2a303f;
    font-weight: 600;
    font-size: 12.5px;
}

QListWidget#workflowList::item:hover {
    background-color: #252a37;
    color: #ffffff;
    border: 1px solid #3f475a;
}

QListWidget#workflowList::item:selected {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
    font-weight: 700;
}

/* --- BUTTONS (CLEAR SEPARATION BETWEEN SECONDARY & PRIMARY) --- */
QPushButton {
    background-color: #232834;
    color: #e5e7eb;
    border: 1px solid #343b4d;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 600;
    font-size: 12.5px;
}

QPushButton:hover {
    background-color: #2c3242;
    color: #ffffff;
    border: 1px solid #4b5563;
}

QPushButton:pressed {
    background-color: #1b1f29;
}

QPushButton:disabled {
    background-color: #171a22;
    color: #525b6d;
    border: 1px solid #222631;
}

/* --- SEGMENTED & TAB NAVIGATION BUTTONS --- */
QPushButton[segmented="true"],
QPushButton.tabNavBtn, QPushButton[class="tabNavBtn"] {
    background-color: #1f2430;
    color: #cbd5e1;
    border: 1px solid #2e3545;
    border-radius: 7px;
    padding: 6px 15px;
    font-weight: 600;
    font-size: 12.5px;
}

QPushButton[segmented="true"]:hover,
QPushButton.tabNavBtn:hover, QPushButton[class="tabNavBtn"]:hover {
    background-color: #282f3e;
    color: #ffffff;
    border: 1px solid #475569;
}

QPushButton[segmented="true"]:checked,
QPushButton.tabNavBtn:checked, QPushButton[class="tabNavBtn"]:checked {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
    font-weight: 700;
}

/* --- PRIMARY CTA BUTTONS (SINGLE CALM STUDIO BLUE ACCENT) --- */
QPushButton.btnPrimaryAction, QPushButton[class="btnPrimaryAction"] {
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 700;
    font-size: 13px;
    border: 1px solid #3b82f6;
    border-radius: 8px;
    padding: 7px 18px;
}

QPushButton.btnPrimaryAction:hover, QPushButton[class="btnPrimaryAction"]:hover {
    background-color: #1d4ed8;
    border: 1px solid #60a5fa;
}

QPushButton.btnPrimaryAction:pressed, QPushButton[class="btnPrimaryAction"]:pressed {
    background-color: #1e40af;
}

QPushButton.btnPrimaryAction:disabled, QPushButton[class="btnPrimaryAction"]:disabled {
    background-color: #1a202c;
    color: #4a5568;
    border: 1px solid #2d3748;
}

/* --- COLAB CONNECT & NEW WORKFLOW BUTTONS --- */
QPushButton.btnConnect, QPushButton[class="btnConnect"],
QPushButton.btnNewWorkflow, QPushButton[class="btnNewWorkflow"] {
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 700;
    font-size: 12.5px;
    border: 1px solid #3b82f6;
    border-radius: 7px;
    padding: 6px 14px;
}

QPushButton.btnConnect:hover, QPushButton[class="btnConnect"]:hover,
QPushButton.btnNewWorkflow:hover, QPushButton[class="btnNewWorkflow"]:hover {
    background-color: #1d4ed8;
    border-color: #60a5fa;
}

/* --- DELETE & DANGER BUTTONS --- */
QPushButton.btnDeleteWorkflow, QPushButton[class="btnDeleteWorkflow"],
QPushButton.btnDanger, QPushButton[class="btnDanger"] {
    background-color: #2c1a21;
    color: #fca5a5;
    border: 1px solid #5c2836;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 600;
    font-size: 12.5px;
}

QPushButton.btnDeleteWorkflow:hover, QPushButton[class="btnDeleteWorkflow"]:hover,
QPushButton.btnDanger:hover, QPushButton[class="btnDanger"]:hover {
    background-color: #dc2626;
    color: #ffffff;
    border: 1px solid #f87171;
}

QPushButton.btnDanger:disabled, QPushButton[class="btnDanger"]:disabled {
    background-color: #171a22;
    color: #4b5563;
    border: 1px solid #222631;
}

/* --- RENAME WORKFLOW BUTTON --- */
QPushButton.btnRenameWorkflow, QPushButton[class="btnRenameWorkflow"] {
    background-color: #212632;
    color: #d1d5db;
    border: 1px solid #32394a;
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 600;
}

QPushButton.btnRenameWorkflow:hover, QPushButton[class="btnRenameWorkflow"]:hover {
    background-color: #2a303f;
    color: #ffffff;
    border-color: #4b5563;
}

/* --- TABS, SPINBOXES & SPLITTERS --- */
QTabWidget::pane {
    border: none;
    background: transparent;
}

QTabBar::tab {
    background-color: #171a21;
    color: #9ca3af;
    border: 1px solid #262b36;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 7px 14px;
    margin-right: 4px;
    font-weight: 600;
    font-size: 12px;
}

QTabBar::tab:hover {
    background-color: #212632;
    color: #f3f4f6;
}

QTabBar::tab:selected {
    background-color: #2563eb;
    color: #ffffff;
    border-color: #3b82f6;
    font-weight: 700;
}

QDoubleSpinBox, QSpinBox {
    background-color: #14171f;
    color: #f3f4f6;
    border: 1px solid #2b3140;
    border-radius: 6px;
    padding: 3px 20px 3px 8px;
    font-weight: 700;
    font-size: 12px;
    min-height: 24px;
}

QDoubleSpinBox:hover, QSpinBox:hover {
    border-color: #4b5563;
}

QDoubleSpinBox:focus, QSpinBox:focus {
    border-color: #3b82f6;
    background-color: #1a1e29;
}

QDoubleSpinBox::up-button, QSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    border-left: 1px solid #2b3140;
    border-bottom: 1px solid #2b3140;
    background-color: #1e2330;
    border-top-right-radius: 5px;
}

QDoubleSpinBox::down-button, QSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    border-left: 1px solid #2b3140;
    background-color: #1e2330;
    border-bottom-right-radius: 5px;
}

QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {
    image: none;
    border-left: 3px solid transparent;
    border-right: 3px solid transparent;
    border-bottom: 4px solid #cbd5e1;
    width: 0px;
    height: 0px;
}

QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {
    image: none;
    border-left: 3px solid transparent;
    border-right: 3px solid transparent;
    border-top: 4px solid #cbd5e1;
    width: 0px;
    height: 0px;
}

QToolTip {
    background-color: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11.5px;
}

QPushButton::menu-indicator {
    image: none;
    width: 0px;
}

QMenu {
    background-color: #1c202a;
    color: #e5e7eb;
    border: 1px solid #3b82f6;
    border-radius: 8px;
    padding: 5px;
}

QMenu::item {
    padding: 7px 14px;
    border-radius: 5px;
    font-size: 12.5px;
    font-weight: 600;
}

QMenu::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}

QSplitter::handle {
    background-color: transparent;
}

QSplitter::handle:hover {
    background-color: #3b82f6;
    border-radius: 2px;
}

/* --- SCROLLBARS --- */
QScrollBar:vertical {
    background-color: #14171f;
    width: 9px;
    margin: 0px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background-color: #363d4e;
    border-radius: 4px;
    min-height: 26px;
    margin: 1px;
}

QScrollBar::handle:vertical:hover {
    background-color: #4f5970;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
    border: none;
}

QScrollBar:horizontal {
    background-color: #14171f;
    height: 9px;
    margin: 0px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal {
    background-color: #363d4e;
    border-radius: 4px;
    min-width: 26px;
    margin: 1px;
}
"""


# ==============================================================================
# THEME 2: PRO STUDIO WARM DAYLIGHT (CRISP PAPER LIGHT MODE FOR DAYTIME WORK)
# ==============================================================================
STUDIO_LIGHT_STYLE = """
QWidget {
    background: transparent;
    color: #1e293b;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 13px;
}

QMainWindow, QDialog {
    background-color: #f1f5f9;
}

QMessageBox, QInputDialog, QFileDialog {
    background-color: #ffffff;
}

QFrame#heroHeaderFrame, QFrame#sidebarCard, QFrame#tabNavDock, QFrame#editorCard {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
}

QFrame#heroHeaderFrame QPushButton {
    padding: 5px 10px;
}

QGroupBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    margin-top: 0px;
    padding-top: 28px;
    padding-left: 10px;
    padding-right: 10px;
    padding-bottom: 9px;
    font-size: 12.5px;
    font-weight: 700;
    color: #0f172a;
}

QGroupBox::title {
    subcontrol-origin: padding;
    subcontrol-position: top left;
    left: 12px;
    top: 7px;
    padding: 0px 4px;
    background: transparent;
    border: none;
    color: #0f172a;
    font-size: 12.5px;
    font-weight: 700;
}

QLabel {
    background-color: transparent;
    color: #334155;
    font-size: 12.5px;
}

QLabel[pill="true"] {
    background: transparent;
    color: #0f172a;
    border: none;
    padding: 1px 4px;
    font-weight: 700;
    font-size: 12px;
}

QLineEdit {
    background-color: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 5px 10px;
    min-height: 22px;
    font-size: 12.5px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}

QTextEdit, QPlainTextEdit {
    background-color: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 13.5px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}

QPlainTextEdit#telemetryConsole {
    background-color: #f8fafc;
    color: #334155;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    font-family: 'Consolas', 'JetBrains Mono', monospace;
    font-size: 11.5px;
    padding: 6px 10px;
}

QLineEdit:hover, QTextEdit:hover, QPlainTextEdit:hover {
    border: 1px solid #94a3b8;
}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border: 1px solid #2563eb;
    background-color: #ffffff;
}

QComboBox {
    background-color: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 4px 10px;
    min-height: 22px;
    font-size: 12.5px;
    font-weight: 600;
}

QComboBox:hover {
    background-color: #f1f5f9;
    border: 1px solid #94a3b8;
}

QComboBox:focus {
    border: 1px solid #2563eb;
}

QComboBox:disabled {
    background-color: #e2e8f0;
    color: #94a3b8;
    border: 1px solid #cbd5e1;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    border: none;
    width: 24px;
    background: transparent;
}

QComboBox::down-arrow {
    image: url("user_data/omnivoice/assets/chevron_down_light.png");
    width: 12px;
    height: 12px;
    margin-right: 4px;
}

QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #2563eb;
    border-radius: 7px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
    padding: 4px;
    outline: none;
}

QCheckBox {
    background-color: transparent;
    color: #1e293b;
    font-size: 12.5px;
    font-weight: 600;
    spacing: 7px;
}

QCheckBox::indicator {
    width: 34px;
    height: 18px;
}

QCheckBox::indicator:unchecked {
    image: url("user_data/omnivoice/assets/switch_off_light.png");
}

QCheckBox::indicator:checked {
    image: url("user_data/omnivoice/assets/switch_on.png");
}

QTableWidget {
    background-color: #f8fafc;
    alternate-background-color: #f1f5f9;
    gridline-color: #e2e8f0;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    color: #0f172a;
    font-size: 12px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
    outline: none;
}

QHeaderView::section {
    background-color: #e2e8f0;
    color: #0f172a;
    font-weight: 700;
    font-size: 11.5px;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #cbd5e1;
}

QTableWidget::item {
    padding: 4px 6px;
    border-bottom: 1px solid #e2e8f0;
}

QFrame#rosterHeaderFrame {
    background-color: #e2e8f0;
    border: 1px solid #cbd5e1;
    border-bottom: 1px solid #2563eb;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}

QFrame#rosterHeaderFrame QLabel {
    color: #0f172a;
    font-size: 11.5px;
    font-weight: 700;
    background: transparent;
    border: none;
}

QTableWidget#rosterTable {
    background-color: #f8fafc;
    gridline-color: #e2e8f0;
    border: 1px solid #cbd5e1;
    border-top: none;
    border-bottom-left-radius: 8px;
    border-bottom-right-radius: 8px;
    selection-background-color: transparent;
    outline: none;
    padding: 0px;
}

QSlider {
    background-color: transparent;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #cbd5e1;
    border: none;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #2563eb;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #ffffff;
    border: 2px solid #2563eb;
    width: 13px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 7px;
}

QProgressBar {
    background-color: #e2e8f0;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    text-align: center;
    color: #0f172a;
    font-weight: bold;
    font-size: 11px;
    height: 12px;
}

QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 5px;
}

QListWidget, QListWidget#workflowList {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 5px;
    outline: none;
    color: #0f172a;
}

QListWidget#workflowList::item {
    background-color: #ffffff;
    color: #334155;
    padding: 9px 11px;
    margin: 2px 0px;
    border-radius: 7px;
    border: 1px solid #cbd5e1;
    font-weight: 600;
    font-size: 12.5px;
}

QListWidget#workflowList::item:hover {
    background-color: #e2e8f0;
    color: #0f172a;
}

QListWidget#workflowList::item:selected {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #1d4ed8;
    font-weight: 700;
}

QPushButton {
    background-color: #f1f5f9;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 600;
    font-size: 12.5px;
}

QPushButton:hover {
    background-color: #e2e8f0;
    color: #0f172a;
    border: 1px solid #94a3b8;
}

QPushButton:pressed {
    background-color: #cbd5e1;
}

QPushButton:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
    border: 1px solid #e2e8f0;
}

QPushButton[segmented="true"],
QPushButton.tabNavBtn, QPushButton[class="tabNavBtn"] {
    background-color: #f1f5f9;
    color: #334155;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 6px 15px;
    font-weight: 600;
    font-size: 12.5px;
}

QPushButton[segmented="true"]:hover,
QPushButton.tabNavBtn:hover, QPushButton[class="tabNavBtn"]:hover {
    background-color: #e2e8f0;
    color: #0f172a;
}

QPushButton[segmented="true"]:checked,
QPushButton.tabNavBtn:checked, QPushButton[class="tabNavBtn"]:checked {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #1d4ed8;
    font-weight: 700;
}

QPushButton.btnPrimaryAction, QPushButton[class="btnPrimaryAction"],
QPushButton.btnConnect, QPushButton[class="btnConnect"],
QPushButton.btnNewWorkflow, QPushButton[class="btnNewWorkflow"] {
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 700;
    font-size: 12.5px;
    border: 1px solid #1d4ed8;
    border-radius: 7px;
    padding: 6px 16px;
}

QPushButton.btnPrimaryAction:hover, QPushButton[class="btnPrimaryAction"]:hover,
QPushButton.btnConnect:hover, QPushButton[class="btnConnect"]:hover,
QPushButton.btnNewWorkflow:hover, QPushButton[class="btnNewWorkflow"]:hover {
    background-color: #1d4ed8;
}

QPushButton.btnDeleteWorkflow, QPushButton[class="btnDeleteWorkflow"],
QPushButton.btnDanger, QPushButton[class="btnDanger"] {
    background-color: #fef2f2;
    color: #dc2626;
    border: 1px solid #fecaca;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 600;
    font-size: 12.5px;
}

QPushButton.btnDeleteWorkflow:hover, QPushButton[class="btnDeleteWorkflow"]:hover,
QPushButton.btnDanger:hover, QPushButton[class="btnDanger"]:hover {
    background-color: #dc2626;
    color: #ffffff;
    border: 1px solid #b91c1c;
}

QPushButton.btnRenameWorkflow, QPushButton[class="btnRenameWorkflow"] {
    background-color: #f1f5f9;
    color: #334155;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 600;
}

QTabWidget::pane {
    border: none;
    background: transparent;
}

QTabBar::tab {
    background-color: #e2e8f0;
    color: #475569;
    border: 1px solid #cbd5e1;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 7px 14px;
    margin-right: 4px;
    font-weight: 600;
    font-size: 12px;
}

QTabBar::tab:hover {
    background-color: #f8fafc;
    color: #0f172a;
}

QTabBar::tab:selected {
    background-color: #2563eb;
    color: #ffffff;
    border-color: #1d4ed8;
    font-weight: 700;
}

QDoubleSpinBox, QSpinBox {
    background-color: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 3px 20px 3px 8px;
    font-weight: 700;
    font-size: 12px;
    min-height: 24px;
}

QDoubleSpinBox:hover, QSpinBox:hover {
    border-color: #94a3b8;
}

QDoubleSpinBox:focus, QSpinBox:focus {
    border-color: #2563eb;
    background-color: #ffffff;
}

QDoubleSpinBox::up-button, QSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    border-left: 1px solid #cbd5e1;
    border-bottom: 1px solid #cbd5e1;
    background-color: #f1f5f9;
    border-top-right-radius: 5px;
}

QDoubleSpinBox::down-button, QSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    border-left: 1px solid #cbd5e1;
    background-color: #f1f5f9;
    border-bottom-right-radius: 5px;
}

QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {
    image: none;
    border-left: 3px solid transparent;
    border-right: 3px solid transparent;
    border-bottom: 4px solid #334155;
    width: 0px;
    height: 0px;
}

QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {
    image: none;
    border-left: 3px solid transparent;
    border-right: 3px solid transparent;
    border-top: 4px solid #334155;
    width: 0px;
    height: 0px;
}

QToolTip {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11.5px;
}

QPushButton::menu-indicator {
    image: none;
    width: 0px;
}

QMenu {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 5px;
}

QMenu::item {
    padding: 7px 14px;
    border-radius: 5px;
    font-size: 12.5px;
    font-weight: 600;
}

QMenu::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}

QSplitter::handle {
    background-color: transparent;
}

QSplitter::handle:hover {
    background-color: #2563eb;
    border-radius: 2px;
}

QScrollBar:vertical {
    background-color: #e2e8f0;
    width: 9px;
    margin: 0px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background-color: #94a3b8;
    border-radius: 4px;
    min-height: 26px;
    margin: 1px;
}

QScrollBar::handle:vertical:hover {
    background-color: #64748b;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
    border: none;
}

QScrollBar:horizontal {
    background-color: #e2e8f0;
    height: 9px;
    margin: 0px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal {
    background-color: #94a3b8;
    border-radius: 4px;
    min-width: 26px;
    margin: 1px;
}

QScrollBar::handle:horizontal:hover {
    background-color: #64748b;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
    width: 0px;
    border: none;
}
"""

APP_STYLE = STUDIO_DARK_STYLE


def get_theme_stylesheet(theme_name: str = "dark") -> str:
    global CURRENT_THEME
    CURRENT_THEME = "light" if str(theme_name).lower() == "light" else "dark"
    return STUDIO_LIGHT_STYLE if CURRENT_THEME == "light" else STUDIO_DARK_STYLE
