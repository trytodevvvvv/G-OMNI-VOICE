"""
1-Click Auto-QA Review & Single-Sentence Regenerate Studio Dialog.
Allows listening to flagged (or any) generated voice clips, editing text / inline {A|B}
pronunciations on the fly, and regenerating ONLY that single .wav clip in ~2 seconds
with -14 LUFS mastering + automatic SRT refresh.
"""
import os
from concurrent.futures import ThreadPoolExecutor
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
    QCheckBox, QMessageBox, QWidget, QProgressBar
)

from omnivoice.gui.styles import get_theme_tokens
from omnivoice.gui.widgets.studio_combo_box import StudioComboBox
from omnivoice.utils.audio_mastering import (
    apply_youtube_broadcast_mastering,
    write_synchronized_srt,
    stitch_master_from_records,
)


def _save_mastered_clip(wav, sr: int, out_path: str) -> float:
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
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sf.write(out_path, arr_i16, sr_val)
    return round(float(arr_f.size) / float(sr_val), 4)


def _synth_and_save_single(text: str, out_path: str, colab_client, synth_kwargs: dict) -> float:
    if not colab_client or not colab_client.is_configured():
        raise RuntimeError("Chưa kết nối Colab / Kaggle GPU.")
    wav, sr = colab_client.generate(text, **synth_kwargs)
    return _save_mastered_clip(wav, sr, out_path)


class _SingleSegmentRegenWorker(QThread):
    finished = Signal(int, str, float, str)  # row_key, out_path, new_dur, error_msg

    def __init__(self, row_key: int, text: str, out_path: str, colab_client, synth_kwargs: dict, parent=None):
        super().__init__(parent)
        self.row_key = row_key
        self.text = text
        self.out_path = out_path
        self.colab_client = colab_client
        self.synth_kwargs = dict(synth_kwargs or {})

    def run(self):
        try:
            dur = _synth_and_save_single(self.text, self.out_path, self.colab_client, self.synth_kwargs)
            self.finished.emit(self.row_key, self.out_path, dur, "")
        except Exception as exc:
            self.finished.emit(self.row_key, self.out_path, 0.0, str(exc))


class _BatchSegmentRegenWorker(QThread):
    item_started = Signal(int, int, int)         # row_key, index_1based, total
    item_finished = Signal(int, str, float, str) # row_key, out_path, new_dur, error_msg
    batch_finished = Signal(int, int, bool)      # succeeded, failed, cancelled

    def __init__(self, jobs: list, colab_client, synth_kwargs: dict, parent=None):
        super().__init__(parent)
        self.jobs = list(jobs or [])
        self.colab_client = colab_client
        self.synth_kwargs = dict(synth_kwargs or {})
        self._cancel_requested = False

    def request_cancel(self):
        self._cancel_requested = True

    def _run_parallel_batch_jobs(self, batch_jobs: list) -> tuple[int, int, bool]:
        from omnivoice.utils.colab_client import get_colab_batch_size
        from omnivoice.utils.voice_utils import sanitize_instruct_input
        total = len(self.jobs)
        succeeded = 0
        failed = 0
        cancelled = False
        batch_cap = max(16, int(get_colab_batch_size() or 64))

        for start_i in range(0, len(batch_jobs), batch_cap):
            if self._cancel_requested:
                cancelled = True
                break
            chunk = batch_jobs[start_i : start_i + batch_cap]
            for j_offset, job in enumerate(chunk):
                self.item_started.emit(job["row_key"], start_i + j_offset + 1, total)

            voices_prompts = {}
            batch_items = []
            first_kw = dict(chunk[0].get("synth_kwargs") or self.synth_kwargs or {})
            for job in chunk:
                j_kw = dict(job.get("synth_kwargs") or self.synth_kwargs or {})
                p_obj = j_kw.get("voice_clone_prompt")
                v_key = f"v_{id(p_obj)}"
                if v_key not in voices_prompts:
                    voices_prompts[v_key] = p_obj
                raw_inst = j_kw.get("instruct")
                clean_inst = sanitize_instruct_input(raw_inst) if raw_inst else None
                batch_items.append({
                    "text": job["text"],
                    "voice_key": v_key,
                    "speed": float(j_kw.get("speed", 1.0)),
                    "instruct": clean_inst,
                })

            batch_kw = dict(first_kw)
            batch_kw["auto_qa"] = False
            outputs = self.colab_client.generate_studio_batch(
                batch_items, voices_prompts, **batch_kw
            )

            def _save_job(pair):
                job, (wav, sr) = pair
                return job, _save_mastered_clip(wav, sr, job["out_path"]), ""

            pairs = list(zip(chunk, outputs))
            max_w = min(max(1, len(pairs)), 8)
            if max_w > 1:
                with ThreadPoolExecutor(max_workers=max_w) as pool:
                    futs = []
                    for p_item in pairs:
                        def _safe_save(pi=p_item):
                            try:
                                return _save_job(pi)
                            except Exception as exc:
                                return pi[0], 0.0, str(exc)
                        futs.append(pool.submit(_safe_save))
                    saved_res = [f.result() for f in futs]
            else:
                saved_res = []
                for pi in pairs:
                    try:
                        saved_res.append(_save_job(pi))
                    except Exception as exc:
                        saved_res.append((pi[0], 0.0, str(exc)))

            for job, dur, err_str in saved_res:
                if err_str:
                    failed += 1
                else:
                    succeeded += 1
                self.item_finished.emit(job["row_key"], job["out_path"], dur, err_str)

        return succeeded, failed, cancelled

    def run(self):
        total = len(self.jobs)
        if not total:
            self.batch_finished.emit(0, 0, False)
            return

        can_batch = (
            hasattr(self.colab_client, "generate_studio_batch")
            and all(
                (dict(j.get("synth_kwargs") or self.synth_kwargs or {}).get("voice_clone_prompt") is not None)
                for j in self.jobs
            )
        )
        if can_batch:
            try:
                succeeded, failed, cancelled = self._run_parallel_batch_jobs(self.jobs)
                self.batch_finished.emit(succeeded, failed, cancelled)
                return
            except Exception:
                # Fallback gracefully to sequential per-clip regeneration if batch endpoint unavailable
                pass

        succeeded = 0
        failed = 0
        cancelled = False
        for idx, job in enumerate(self.jobs, start=1):
            if self._cancel_requested:
                cancelled = True
                break
            row_key = job["row_key"]
            self.item_started.emit(row_key, idx, total)
            j_kw = dict(job.get("synth_kwargs") or self.synth_kwargs or {})
            try:
                dur = _synth_and_save_single(job["text"], job["out_path"], self.colab_client, j_kw)
                succeeded += 1
                self.item_finished.emit(row_key, job["out_path"], dur, "")
            except Exception as exc:
                failed += 1
                self.item_finished.emit(row_key, job["out_path"], 0.0, str(exc))
        self.batch_finished.emit(succeeded, failed, cancelled)


class QAReviewDialog(QDialog):
    records_updated = Signal()

    def __init__(
        self,
        records: list,
        colab_client,
        synth_kwargs: dict,
        synced_srt_path: str = "",
        pause_sec: float = 0.0,
        master_wav_path: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("🛡️ Duyệt & Tạo Lại Câu Lỗi (1-Click QA Review)")
        self.resize(1120, 660)
        self.records = list(records or [])
        self.colab_client = colab_client
        self.synth_kwargs = dict(synth_kwargs or {})
        self.synced_srt_path = synced_srt_path or ""
        self.pause_sec = float(pause_sec or 0.0)
        self.master_wav_path = master_wav_path or ""
        self._active_workers = {}
        self._batch_worker = None
        self._row_widgets = {}  # row_key (record index) -> dict of widgets
        self._multi_source = False
        self._auto_uncheck_for_clean_source = False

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
        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet(f"font-size: 15.5px; font-weight: 800; color: {t['accent_text']};")
        layout.addWidget(self.lbl_title)

        hint = QLabel(
            "Nghe thử từng file trực tiếp, sửa nhanh chính tả hoặc chèn <code>{từ|cách đọc}</code> ngay trên ô chữ, "
            "rồi bấm <b>🔄 Gen lại</b> từng câu hoặc <b>🔄 Tạo lại toàn bộ</b> để ghi đè hàng loạt các câu đang hiển thị "
            "(tự động chuẩn hóa -14 LUFS & cập nhật lại file <code>.srt</code>)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"font-size: 12px; color: {t['text_secondary']};")
        layout.addWidget(hint)

        filter_row = QHBoxLayout()
        self.source_filter_widget = QWidget()
        source_bar = QHBoxLayout(self.source_filter_widget)
        source_bar.setContentsMargins(0, 0, 8, 0)
        source_bar.setSpacing(6)
        lbl_src_filter = QLabel("📂 Kịch bản:")
        lbl_src_filter.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {t['text_primary']};")
        source_bar.addWidget(lbl_src_filter)
        self.cb_source_filter = StudioComboBox()
        self.cb_source_filter.setMinimumWidth(260)
        self.cb_source_filter.setMaximumWidth(400)
        self.cb_source_filter.currentIndexChanged.connect(self._on_source_filter_changed)
        source_bar.addWidget(self.cb_source_filter)
        filter_row.addWidget(self.source_filter_widget)

        self.chk_only_warnings = QCheckBox(f"Chỉ hiển thị các câu có cảnh báo Auto-QA ({warn_cnt} câu)")
        self.chk_only_warnings.setChecked(warn_cnt > 0)
        self.chk_only_warnings.toggled.connect(self._on_only_warnings_toggled)
        filter_row.addWidget(self.chk_only_warnings)
        filter_row.addStretch()

        self.btn_regen_all = QPushButton("⚡ Tạo lại song song")
        self.btn_regen_all.setProperty("class", "btnPrimaryAction")
        self.btn_regen_all.setToolTip("Gom toàn bộ các câu đang hiển thị gửi song song 1 lượt lên Colab/Kaggle GPU (siêu tốc).")
        self.btn_regen_all.clicked.connect(self._regen_all_displayed)
        filter_row.addWidget(self.btn_regen_all)

        self.btn_cancel_batch = QPushButton("⏹ Dừng tạo hàng loạt")
        self.btn_cancel_batch.setProperty("class", "btnDanger")
        self.btn_cancel_batch.setVisible(False)
        self.btn_cancel_batch.clicked.connect(self._cancel_batch_regen)
        filter_row.addWidget(self.btn_cancel_batch)

        self.btn_stop_play = QPushButton("⏹ Dừng nghe")
        self.btn_stop_play.setProperty("class", "btnSecondary")
        self.btn_stop_play.clicked.connect(self._stop_playback)
        filter_row.addWidget(self.btn_stop_play)
        layout.addLayout(filter_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(20)
        layout.addWidget(self.progress_bar)

        self.table = QTableWidget(0, 5)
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

        self._refresh_source_filter_items()
        self._refresh_header_counts()

    @staticmethod
    def _record_source_id(rec: dict) -> str:
        return str(rec.get("source_key") or rec.get("source_label") or "__single__").strip()

    @staticmethod
    def _format_source_cell(label: str) -> str:
        text = str(label or "").strip()
        if " · [" in text:
            fname, rest = text.split(" · [", 1)
            folder = rest.rstrip("]")
            short_folder = folder if len(folder) <= 28 else ("…" + folder[-27:])
            short_fn = fname if len(fname) <= 24 else (fname[:21] + "…")
            return f"{short_folder}\n{short_fn}"
        return text if len(text) <= 28 else (text[:25] + "…")

    def _collect_file_sources(self) -> list:
        grouped = {}
        order = []
        for rec in self.records:
            fkey = self._record_source_id(rec)
            if fkey not in grouped:
                flabel = str(rec.get("source_label") or os.path.basename(fkey) or f"File #{len(order) + 1}").strip()
                grouped[fkey] = [flabel, 0, 0]
                order.append(fkey)
            grouped[fkey][1] += 1
            if rec.get("qa_reasons"):
                grouped[fkey][2] += 1
        return [(k, grouped[k][0], grouped[k][1], grouped[k][2]) for k in order]

    def _refresh_source_filter_items(self):
        sources = self._collect_file_sources()
        is_multi = len(sources) > 1
        self.source_filter_widget.setVisible(is_multi)
        if not is_multi:
            return
        prev_key = self.cb_source_filter.currentData() or "__ALL__"
        self.cb_source_filter.blockSignals(True)
        try:
            self.cb_source_filter.clear()
            total_c = len(self.records)
            total_w = sum(1 for r in self.records if r.get("qa_reasons"))
            all_badge = f"⚠️ {total_w} QA" if total_w > 0 else "✅ Sạch"
            self.cb_source_filter.addItem(
                f"Tất cả kịch bản ({len(sources)} file · {total_c} câu · {all_badge})",
                "__ALL__",
            )
            for idx, (fkey, flabel, f_tot, f_warn) in enumerate(sources, start=1):
                badge = f"⚠️ {f_warn} QA" if f_warn > 0 else "✅ Sạch"
                short_lbl = flabel if len(flabel) <= 36 else (flabel[:16] + "…" + flabel[-18:])
                self.cb_source_filter.addItem(
                    f"[{idx}] {short_lbl} ({f_tot} câu · {badge})",
                    fkey,
                )
            restored_idx = self.cb_source_filter.findData(prev_key)
            self.cb_source_filter.setCurrentIndex(restored_idx if restored_idx >= 0 else 0)
        finally:
            self.cb_source_filter.blockSignals(False)

    def _on_only_warnings_toggled(self, _checked: bool):
        self._auto_uncheck_for_clean_source = False
        self._populate_table()

    def _on_source_filter_changed(self, _idx: int):
        sel_key = self.cb_source_filter.currentData() or "__ALL__"
        sources = {k: (lbl, tot, w) for k, lbl, tot, w in self._collect_file_sources()}
        if sel_key != "__ALL__" and sel_key in sources:
            flabel, tot_c, warn_c = sources[sel_key]
            if warn_c == 0 and self.chk_only_warnings.isChecked():
                self._auto_uncheck_for_clean_source = True
                self.chk_only_warnings.blockSignals(True)
                self.chk_only_warnings.setChecked(False)
                self.chk_only_warnings.blockSignals(False)
                self.lbl_status.setText(
                    f"📂 Đang hiển thị toàn bộ {tot_c} câu của '{flabel}' (0 cảnh báo QA — bạn vẫn có thể nghe & gen lại từng câu)."
                )
            elif warn_c > 0 and self._auto_uncheck_for_clean_source:
                self._auto_uncheck_for_clean_source = False
                self.chk_only_warnings.blockSignals(True)
                self.chk_only_warnings.setChecked(True)
                self.chk_only_warnings.blockSignals(False)
        elif sel_key == "__ALL__" and self._auto_uncheck_for_clean_source:
            has_any_warns = any(bool(r.get("qa_reasons")) for r in self.records)
            self._auto_uncheck_for_clean_source = False
            if has_any_warns:
                self.chk_only_warnings.blockSignals(True)
                self.chk_only_warnings.setChecked(True)
                self.chk_only_warnings.blockSignals(False)
        self._refresh_header_counts()
        self._populate_table()

    def _refresh_header_counts(self):
        sources = self._collect_file_sources()
        sel_key = self.cb_source_filter.currentData() if (hasattr(self, "cb_source_filter") and len(sources) > 1) else "__ALL__"
        if sel_key and sel_key != "__ALL__":
            scoped = [r for r in self.records if self._record_source_id(r) == sel_key]
        else:
            scoped = self.records
        warn_cnt = sum(1 for r in scoped if r.get("qa_reasons"))
        total_warns = sum(1 for r in self.records if r.get("qa_reasons"))
        src_note = f" · {len(sources)} file" if len(sources) > 1 else ""
        self.lbl_title.setText(
            f"🛡️ DUYỆT & TẠO LẠI CÂU LỖI · "
            f"<span style='color: {'#f59e0b' if total_warns else '#10b981'};'>"
            f"{total_warns} câu cảnh báo / {len(self.records)} tổng câu{src_note}</span>"
        )
        self.chk_only_warnings.setText(f"Chỉ hiển thị các câu có cảnh báo Auto-QA ({warn_cnt} câu)")

    def _update_batch_button_state(self):
        running = self._is_batch_running()
        cnt = len(self._row_widgets)
        if running:
            self.btn_regen_all.setEnabled(False)
            self.btn_regen_all.setText("⏳ Đang tạo song song...")
            self.btn_cancel_batch.setVisible(True)
            self.btn_cancel_batch.setEnabled(True)
            self.chk_only_warnings.setEnabled(False)
            if hasattr(self, "cb_source_filter"):
                self.cb_source_filter.setEnabled(False)
        else:
            self.btn_cancel_batch.setVisible(False)
            self.chk_only_warnings.setEnabled(True)
            if hasattr(self, "cb_source_filter"):
                self.cb_source_filter.setEnabled(True)
            self.btn_regen_all.setEnabled(cnt > 0)
            self.btn_regen_all.setText(f"⚡ Tạo lại song song ({cnt} câu)" if cnt > 0 else "⚡ Tạo lại song song")

    def _is_batch_running(self) -> bool:
        return bool(self._batch_worker is not None and self._batch_worker.isRunning())

    def _format_row_label(self, rec: dict, multi_source: bool = False) -> str:
        seq = int(rec.get("seq", 1))
        dur = float(rec.get("duration", 0.0))
        return f"#{seq:02d} ({dur:.1f}s)"

    def _populate_table(self):
        only_warn = self.chk_only_warnings.isChecked()
        sources = self._collect_file_sources()
        self._multi_source = len(sources) > 1
        sel_key = self.cb_source_filter.currentData() if (self._multi_source and hasattr(self, "cb_source_filter")) else "__ALL__"

        self.table.setRowCount(0)
        self._row_widgets.clear()
        if self._multi_source:
            self.table.setColumnCount(6)
            self.table.setHorizontalHeaderLabels([
                "#STT", "Kịch bản", "Trạng thái QA", "Nội dung câu (sửa trực tiếp)", "Nghe thử", "Tạo lại"
            ])
            hdr = self.table.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(3, QHeaderView.Stretch)
            hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(5, QHeaderView.ResizeToContents)
            c_src, c_qa, c_txt, c_play, c_regen = 1, 2, 3, 4, 5
        else:
            self.table.setColumnCount(5)
            self.table.setHorizontalHeaderLabels([
                "#STT", "Trạng thái QA", "Nội dung câu (sửa trực tiếp)", "Nghe thử", "Tạo lại"
            ])
            hdr = self.table.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(2, QHeaderView.Stretch)
            hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
            c_src, c_qa, c_txt, c_play, c_regen = -1, 1, 2, 3, 4

        src_index_map = {k: idx for idx, (k, _lbl, _t, _w) in enumerate(sources, start=1)}

        for rec_idx, rec in enumerate(self.records):
            fkey = self._record_source_id(rec)
            if sel_key and sel_key != "__ALL__" and fkey != sel_key:
                continue
            if only_warn and not bool(rec.get("qa_reasons")):
                continue
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setRowHeight(row, 48 if self._multi_source else 42)
            seq = int(rec.get("seq", rec_idx + 1))
            reasons = list(rec.get("qa_reasons", []) or [])
            flabel = str(rec.get("source_label", "") or "").strip()

            item_seq = QTableWidgetItem(self._format_row_label(rec, self._multi_source))
            if flabel:
                item_seq.setToolTip(f"File #{src_index_map.get(fkey, 1)}: {flabel} · Câu #{seq}")
            item_seq.setFlags(item_seq.flags() & ~Qt.ItemIsEditable)
            item_seq.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 0, item_seq)

            if self._multi_source and c_src >= 0:
                f_idx = src_index_map.get(fkey, 1)
                src_text = f"[{f_idx}] {self._format_source_cell(flabel)}"
                item_src = QTableWidgetItem(src_text)
                item_src.setToolTip(flabel)
                item_src.setFlags(item_src.flags() & ~Qt.ItemIsEditable)
                item_src.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                self.table.setItem(row, c_src, item_src)

            lbl_qa = QLabel("⚠️ " + ", ".join(reasons[:2]) if reasons else "✅ Sạch")
            lbl_qa.setStyleSheet(
                "color: #f59e0b; font-weight: 700; padding: 0 6px;" if reasons else "color: #10b981; font-weight: 700; padding: 0 6px;"
            )
            self.table.setCellWidget(row, c_qa, lbl_qa)

            txt_edit = QLineEdit(str(rec.get("text", "")))
            txt_edit.setPlaceholderText("Sửa nội dung câu hoặc dùng {từ|cách đọc}...")
            self.table.setCellWidget(row, c_txt, txt_edit)

            btn_play = QPushButton("▶ Nghe")
            btn_play.setProperty("class", "btnSecondary")
            btn_play.clicked.connect(lambda _c=False, k=rec_idx: self._play_segment(k))
            self.table.setCellWidget(row, c_play, btn_play)

            btn_regen = QPushButton("🔄 Gen lại")
            btn_regen.setProperty("class", "btnPrimaryAction")
            btn_regen.clicked.connect(lambda _c=False, k=rec_idx: self._regen_segment(k))
            self.table.setCellWidget(row, c_regen, btn_regen)

            self._row_widgets[rec_idx] = {
                "row": row,
                "row_key": rec_idx,
                "seq": seq,
                "rec": rec,
                "item_seq": item_seq,
                "lbl_qa": lbl_qa,
                "txt_edit": txt_edit,
                "btn_play": btn_play,
                "btn_regen": btn_regen,
            }

        self._update_batch_button_state()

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

    def _play_segment(self, row_key: int):
        w = self._row_widgets.get(row_key)
        if not w:
            return
        seq = w.get("seq", row_key + 1)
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

    def _regen_segment(self, row_key: int):
        if self._is_batch_running():
            return
        w = self._row_widgets.get(row_key)
        if not w:
            return
        seq = w.get("seq", row_key + 1)
        if row_key in self._active_workers and self._active_workers[row_key].isRunning():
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

        job_kw = dict(w["rec"].get("file_synth_kwargs") or self.synth_kwargs or {})
        worker = _SingleSegmentRegenWorker(
            row_key=row_key,
            text=new_text,
            out_path=out_path,
            colab_client=self.colab_client,
            synth_kwargs=job_kw,
            parent=self,
        )
        worker.finished.connect(self._on_regen_finished)
        self._active_workers[row_key] = worker
        worker.start()

    def _regen_all_displayed(self):
        if self._is_batch_running():
            return
        if any(wk.isRunning() for wk in self._active_workers.values()):
            QMessageBox.information(self, "Đang xử lý", "Vui lòng đợi câu đang tạo lẻ hoàn tất trước khi chạy hàng loạt.")
            return
        if not self.colab_client or not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối GPU", "Chưa kết nối Colab / Kaggle GPU để tạo lại hàng loạt.")
            return

        ordered_items = sorted(self._row_widgets.items(), key=lambda kv: kv[1]["row"])
        jobs = []
        skipped = 0
        for row_key, w in ordered_items:
            txt = w["txt_edit"].text().strip()
            out_path = w["rec"].get("path", "")
            if txt and out_path:
                jobs.append({
                    "row_key": row_key,
                    "seq": w.get("seq", row_key + 1),
                    "text": txt,
                    "out_path": out_path,
                    "synth_kwargs": dict(w["rec"].get("file_synth_kwargs") or self.synth_kwargs or {}),
                })
            else:
                skipped += 1

        if not jobs:
            QMessageBox.information(self, "Không có câu hợp lệ", "Không có câu nào trong danh sách hiện tại đủ nội dung và đường dẫn để tạo lại.")
            return

        if len(jobs) >= 15:
            reply = QMessageBox.question(
                self,
                "Xác nhận tạo lại song song",
                f"Bạn sắp tạo lại song song toàn bộ {len(jobs)} câu đang hiển thị và ghi đè file .wav hiện có.\nTiếp tục?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply != QMessageBox.Yes:
                return

        self._stop_playback()
        try:
            self._player.setSource(QUrl())
        except Exception:
            pass

        for _row_key, w in self._row_widgets.items():
            w["btn_regen"].setEnabled(False)
            w["txt_edit"].setReadOnly(True)

        self.progress_bar.setMaximum(len(jobs))
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"Đang xử lý song song %v / {len(jobs)} câu...")
        self.progress_bar.setVisible(True)
        self.lbl_status.setText(
            f"⚡ Đang gửi song song {len(jobs)} câu lên Colab/Kaggle GPU"
            + (f" (bỏ qua {skipped} câu thiếu thông tin)" if skipped else "")
            + "..."
        )

        self._batch_worker = _BatchSegmentRegenWorker(
            jobs=jobs,
            colab_client=self.colab_client,
            synth_kwargs=self.synth_kwargs,
            parent=self,
        )
        self._batch_worker.item_started.connect(self._on_batch_item_started)
        self._batch_worker.item_finished.connect(self._on_batch_item_finished)
        self._batch_worker.batch_finished.connect(self._on_batch_finished)
        self._update_batch_button_state()
        self._batch_worker.start()

    def _cancel_batch_regen(self):
        if self._is_batch_running():
            self._batch_worker.request_cancel()
            self.btn_cancel_batch.setEnabled(False)
            self.lbl_status.setText("⏹ Đang dừng sau khi hoàn tất câu hiện tại...")

    def _sync_touched_outputs(self, touched_keys: list) -> bool:
        """Cập nhật SRT và ghép lại Master .wav đúng từng file (hỗ trợ cả 1 file lẫn nhiều file hàng chờ)."""
        groups = {}
        for rk in touched_keys:
            w = self._row_widgets.get(rk)
            if not w:
                continue
            rec = w["rec"]
            srt_p = rec.get("file_synced_srt_path") if ("file_synced_srt_path" in rec) else self.synced_srt_path
            mst_p = rec.get("file_master_wav_path") if ("file_master_wav_path" in rec) else self.master_wav_path
            p_sec = float(rec.get("file_pause_sec", self.pause_sec))
            src_id = self._record_source_id(rec)
            g_id = (src_id, srt_p or "", mst_p or "", p_sec)
            groups.setdefault(g_id, True)

        if not groups:
            return False

        has_master = False
        for src_id, srt_p, mst_p, p_sec in groups:
            grp_recs = [
                r for r in self.records
                if self._record_source_id(r) == src_id
                and ((r.get("file_synced_srt_path") if ("file_synced_srt_path" in r) else self.synced_srt_path) or "") == srt_p
                and ((r.get("file_master_wav_path") if ("file_master_wav_path" in r) else self.master_wav_path) or "") == mst_p
            ]
            if not grp_recs:
                grp_recs = self.records
            if srt_p:
                try:
                    write_synchronized_srt(grp_recs, srt_p, pause_sec=p_sec)
                except Exception:
                    pass
            if mst_p:
                has_master = True
                try:
                    stitch_master_from_records(grp_recs, mst_p, default_pause_sec=p_sec)
                except Exception:
                    pass
        return has_master

    def _on_batch_item_started(self, row_key: int, idx: int, total: int):
        w = self._row_widgets.get(row_key)
        if w:
            w["btn_regen"].setText("⏳ Đang gen...")
        if idx == 1:
            self.lbl_status.setText(f"⚡ Đang gửi lô song song {total} câu lên Colab/Kaggle GPU...")

    def _on_batch_item_finished(self, row_key: int, out_path: str, new_dur: float, error: str):
        self.progress_bar.setValue(self.progress_bar.value() + 1)
        w = self._row_widgets.get(row_key)
        if w:
            w["btn_regen"].setText("🔄 Gen lại")
        if error:
            if w:
                w["lbl_qa"].setText("❌ Lỗi gen")
                w["lbl_qa"].setToolTip(error)
                w["lbl_qa"].setStyleSheet("color: #ef4444; font-weight: 700; padding: 0 6px;")
            return
        if w:
            w["rec"]["text"] = w["txt_edit"].text().strip()
            w["rec"]["duration"] = new_dur
            w["rec"]["qa_reasons"] = []
            w["rec"]["qa_score"] = 1.0
            w["item_seq"].setText(self._format_row_label(w["rec"], getattr(self, "_multi_source", False)))
            w["lbl_qa"].setText("✅ Đã sửa sạch")
            w["lbl_qa"].setStyleSheet("color: #10b981; font-weight: 700; padding: 0 6px;")
        self._refresh_header_counts()

    def _on_batch_finished(self, succeeded: int, failed: int, cancelled: bool):
        for _rk, w in self._row_widgets.items():
            w["btn_regen"].setEnabled(True)
            w["btn_regen"].setText("🔄 Gen lại")
            w["txt_edit"].setReadOnly(False)
        self.progress_bar.setVisible(False)
        self._refresh_source_filter_items()
        self._refresh_header_counts()
        self._update_batch_button_state()
        has_master = False
        if succeeded > 0:
            has_master = self._sync_touched_outputs(list(self._row_widgets.keys()))
            self.records_updated.emit()
        if cancelled:
            self.lbl_status.setText(
                f"⏹ Đã dừng tạo hàng loạt · Thành công {succeeded} câu"
                + (f", lỗi {failed} câu." if failed else ".")
            )
        elif failed > 0:
            self.lbl_status.setText(f"⚠️ Hoàn tất tạo lại hàng loạt: {succeeded} câu thành công, {failed} câu lỗi (di chuột vào nhãn đỏ để xem lỗi).")
        else:
            extra = " + file Master" if has_master else ""
            self.lbl_status.setText(f"✅ Đã tạo lại song song sạch toàn bộ {succeeded} câu (-14 LUFS) và cập nhật phụ đề .srt{extra}!")

    def _on_regen_finished(self, row_key: int, out_path: str, new_dur: float, error: str):
        w = self._row_widgets.get(row_key)
        seq = w.get("seq", row_key + 1) if w else (row_key + 1)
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
            w["item_seq"].setText(self._format_row_label(w["rec"], getattr(self, "_multi_source", False)))
            w["lbl_qa"].setText("✅ Đã sửa sạch")
            w["lbl_qa"].setStyleSheet("color: #10b981; font-weight: 700; padding: 0 6px;")

        self._refresh_source_filter_items()
        self._refresh_header_counts()
        has_master = self._sync_touched_outputs([row_key])
        self.records_updated.emit()
        extra = " + file Master" if has_master else ""
        self.lbl_status.setText(f"✅ Đã ghi đè câu #{seq:02d} ({new_dur:.2f}s · -14 LUFS) và cập nhật phụ đề .srt{extra}!")

    def closeEvent(self, event):
        self._stop_playback()
        if self._is_batch_running():
            self._batch_worker.request_cancel()
            self._batch_worker.wait(2500)
        for wk in self._active_workers.values():
            if wk.isRunning():
                wk.wait(1500)
        super().closeEvent(event)
