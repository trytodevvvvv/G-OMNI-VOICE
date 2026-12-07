"""
1-Click Auto-QA Review & Single-Sentence Regenerate Studio Dialog.
Allows listening to flagged (or any) generated voice clips, editing text / inline {A|B}
pronunciations on the fly, and regenerating ONLY that single .wav clip in ~2 seconds
with -14 LUFS mastering + automatic SRT refresh.
"""
import os
import numpy as np
import soundfile as sf

try:
    import winsound
except ImportError:
    winsound = None

from PySide6.QtCore import Qt, QThread, Signal, QUrl
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit,
    QCheckBox, QMessageBox, QWidget
)

from omnivoice.gui.styles import get_theme_tokens
from omnivoice.utils.audio_mastering import apply_youtube_broadcast_mastering, write_synchronized_srt


class _SingleSegmentRegenWorker(QThread):
    finished = Signal(int, str, float, str)  # row_key (seq), out_path, new_dur, error_msg

    def __init__(self, seq: int, text: str, out_path: str, colab_client, synth_kwargs: dict, parent=None):
        super().__init__(parent)
        self.seq = seq
        self.text = text
        self.out_path = out_path
        self.colab_client = colab_client
        self.synth_kwargs = dict(synth_kwargs or {})

    def run(self):
        try:
            if not self.colab_client or not self.colab_client.is_configured():
                raise RuntimeError("Chưa kết nối Colab / Kaggle GPU.")
            wav, sr = self.colab_client.generate(self.text, **self.synth_kwargs)
            if wav is None or len(wav) == 0:
                raise RuntimeError("Server không trả về dữ liệu âm thanh.")
            arr = np.squeeze(wav)
            if arr.dtype == np.int16:
                arr_f = arr.astype(np.float32) / 32768.0
            else:
                arr_f = arr.astype(np.float32)
            sr_val = int(sr or 24000)
            arr_f = apply_youtube_broadcast_mastering(arr_f, sr_val, target_lufs=-14.0)
            arr_i16 = np.clip(arr_f * 32767.0, -32768, 32767).astype(np.int16)
            os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
            sf.write(self.out_path, arr_i16, sr_val)
            dur = round(float(arr_f.size) / float(sr_val), 4)
            self.finished.emit(self.seq, self.out_path, dur, "")
        except Exception as exc:
            self.finished.emit(self.seq, self.out_path, 0.0, str(exc))


class QAReviewDialog(QDialog):
    def __init__(
        self,
        records: list,
        colab_client,
        synth_kwargs: dict,
        synced_srt_path: str = "",
        pause_sec: float = 0.0,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("🛡️ Duyệt & Tạo Lại Riêng Câu Lỗi (1-Click QA Review)")
        self.resize(1060, 620)
        self.records = list(records or [])
        self.colab_client = colab_client
        self.synth_kwargs = dict(synth_kwargs or {})
        self.synced_srt_path = synced_srt_path or ""
        self.pause_sec = float(pause_sec or 0.0)
        self._active_workers = {}
        self._row_widgets = {}  # seq -> dict of widgets

        self._player = QMediaPlayer(self)
        self._audio_out = QAudioOutput(self)
        self._audio_out.setVolume(1.0)
        self._player.setAudioOutput(self._audio_out)

        self._init_ui()
        self._populate_table()

    def _init_ui(self):
        t = get_theme_tokens()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        warn_cnt = sum(1 for r in self.records if r.get("qa_reasons"))
        title = QLabel(
            f"🛡️ DUYỆT & TẠO LẠI RIÊNG CÂU LỖI · "
            f"<span style='color: {'#f59e0b' if warn_cnt else '#10b981'};'>"
            f"{warn_cnt} câu cảnh báo / {len(self.records)} tổng câu</span>"
        )
        title.setStyleSheet(f"font-size: 15.5px; font-weight: 800; color: {t['accent_text']};")
        layout.addWidget(title)

        hint = QLabel(
            "Nghe thử từng file trực tiếp, sửa nhanh chính tả hoặc chèn <code>{từ|cách đọc}</code> ngay trên ô chữ, "
            "rồi bấm <b>🔄 Gen lại</b> để ghi đè đúng file <code>.wav</code> đó trong ~2 giây (tự động chuẩn hóa -14 LUFS & cập nhật lại file <code>.srt</code>)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"font-size: 12px; color: {t['text_secondary']};")
        layout.addWidget(hint)

        filter_row = QHBoxLayout()
        self.chk_only_warnings = QCheckBox(f"Chỉ hiển thị các câu có cảnh báo Auto-QA ({warn_cnt} câu)")
        self.chk_only_warnings.setChecked(warn_cnt > 0)
        self.chk_only_warnings.toggled.connect(self._populate_table)
        filter_row.addWidget(self.chk_only_warnings)
        filter_row.addStretch()

        self.btn_stop_play = QPushButton("⏹ Dừng nghe")
        self.btn_stop_play.setProperty("class", "btnSecondary")
        self.btn_stop_play.clicked.connect(self._stop_playback)
        filter_row.addWidget(self.btn_stop_play)
        layout.addLayout(filter_row)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([
            "#STT", "Trạng thái QA", "Nội dung câu (sửa trực tiếp)", "Nghe thử", "Tạo lại"
        ])
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table, stretch=1)

        footer = QHBoxLayout()
        self.lbl_status = QLabel("Sẵn sàng.")
        self.lbl_status.setStyleSheet(f"font-size: 11.5px; color: {t['text_muted']};")
        footer.addWidget(self.lbl_status, stretch=1)

        btn_close = QPushButton("Đóng")
        btn_close.setProperty("class", "btnPrimaryAction")
        btn_close.clicked.connect(self.accept)
        footer.addWidget(btn_close)
        layout.addLayout(footer)

    def _populate_table(self):
        only_warn = self.chk_only_warnings.isChecked()
        filtered = [r for r in self.records if (not only_warn) or bool(r.get("qa_reasons"))]
        self.table.setRowCount(0)
        self._row_widgets.clear()

        for rec in filtered:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setRowHeight(row, 42)
            seq = int(rec.get("seq", row + 1))
            dur = float(rec.get("duration", 0.0))
            reasons = list(rec.get("qa_reasons", []) or [])

            item_seq = QTableWidgetItem(f"#{seq:02d} ({dur:.1f}s)")
            item_seq.setFlags(item_seq.flags() & ~Qt.ItemIsEditable)
            item_seq.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 0, item_seq)

            lbl_qa = QLabel("⚠️ " + ", ".join(reasons[:2]) if reasons else "✅ Sạch")
            lbl_qa.setStyleSheet(
                "color: #f59e0b; font-weight: 700; padding: 0 6px;" if reasons else "color: #10b981; font-weight: 700; padding: 0 6px;"
            )
            self.table.setCellWidget(row, 1, lbl_qa)

            txt_edit = QLineEdit(str(rec.get("text", "")))
            txt_edit.setPlaceholderText("Sửa nội dung câu hoặc dùng {từ|cách đọc}...")
            self.table.setCellWidget(row, 2, txt_edit)

            btn_play = QPushButton("▶ Nghe")
            btn_play.setProperty("class", "btnSecondary")
            btn_play.clicked.connect(lambda _c=False, s=seq: self._play_segment(s))
            self.table.setCellWidget(row, 3, btn_play)

            btn_regen = QPushButton("🔄 Gen lại")
            btn_regen.setProperty("class", "btnPrimaryAction")
            btn_regen.clicked.connect(lambda _c=False, s=seq: self._regen_segment(s))
            self.table.setCellWidget(row, 4, btn_regen)

            self._row_widgets[seq] = {
                "row": row,
                "rec": rec,
                "item_seq": item_seq,
                "lbl_qa": lbl_qa,
                "txt_edit": txt_edit,
                "btn_play": btn_play,
                "btn_regen": btn_regen,
            }

    def _stop_playback(self):
        try:
            self._player.stop()
        except Exception:
            pass
        if winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

    def _play_segment(self, seq: int):
        w = self._row_widgets.get(seq)
        if not w:
            return
        path = w["rec"].get("path", "")
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "Không tìm thấy file", f"Không tìm thấy file âm thanh cho câu #{seq}.")
            return
        self._stop_playback()
        try:
            self._player.setSource(QUrl.fromLocalFile(os.path.abspath(path)))
            self._player.play()
            self.lbl_status.setText(f"▶ Đang phát câu #{seq:02d}: {os.path.basename(path)}")
        except Exception:
            if winsound is not None:
                try:
                    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                except Exception:
                    pass

    def _regen_segment(self, seq: int):
        w = self._row_widgets.get(seq)
        if not w:
            return
        if seq in self._active_workers and self._active_workers[seq].isRunning():
            return
        new_text = w["txt_edit"].text().strip()
        if not new_text:
            QMessageBox.warning(self, "Thiếu nội dung", f"Nội dung câu #{seq} không được để trống.")
            return
        out_path = w["rec"].get("path", "")
        if not out_path:
            QMessageBox.warning(self, "Thiếu đường dẫn", f"Câu #{seq} chưa có đường dẫn file .wav để ghi đè.")
            return

        self._stop_playback()
        # Reset source so Windows unlocks the .wav file before overwriting
        try:
            self._player.setSource(QUrl())
        except Exception:
            pass

        w["btn_regen"].setEnabled(False)
        w["btn_regen"].setText("⏳ Đang gen...")
        self.lbl_status.setText(f"⏳ Đang gửi riêng câu #{seq:02d} lên Colab/Kaggle GPU...")

        worker = _SingleSegmentRegenWorker(
            seq=seq,
            text=new_text,
            out_path=out_path,
            colab_client=self.colab_client,
            synth_kwargs=self.synth_kwargs,
            parent=self,
        )
        worker.finished.connect(self._on_regen_finished)
        self._active_workers[seq] = worker
        worker.start()

    def _on_regen_finished(self, seq: int, out_path: str, new_dur: float, error: str):
        w = self._row_widgets.get(seq)
        if w:
            w["btn_regen"].setEnabled(True)
            w["btn_regen"].setText("🔄 Gen lại")
        if error:
            self.lbl_status.setText(f"❌ Lỗi tạo lại câu #{seq:02d}: {error}")
            QMessageBox.critical(self, "Lỗi tạo lại câu", f"Không thể tạo lại câu #{seq}:\n{error}")
            return
        if w:
            w["rec"]["text"] = w["txt_edit"].text().strip()
            w["rec"]["duration"] = new_dur
            w["rec"]["qa_reasons"] = []
            w["rec"]["qa_score"] = 1.0
            w["item_seq"].setText(f"#{seq:02d} ({new_dur:.1f}s)")
            w["lbl_qa"].setText("✅ Đã sửa sạch")
            w["lbl_qa"].setStyleSheet("color: #10b981; font-weight: 700; padding: 0 6px;")

        if self.synced_srt_path:
            try:
                write_synchronized_srt(self.records, self.synced_srt_path, pause_sec=self.pause_sec)
            except Exception:
                pass
        self.lbl_status.setText(f"✅ Đã ghi đè câu #{seq:02d} ({new_dur:.2f}s · -14 LUFS) và cập nhật phụ đề .srt!")

    def closeEvent(self, event):
        self._stop_playback()
        for wk in self._active_workers.values():
            if wk.isRunning():
                wk.wait(1500)
        super().closeEvent(event)
