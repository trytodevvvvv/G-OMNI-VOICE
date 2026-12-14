"""
Audio Synthesis Workers (Single/Long text and SRT subtitle batch)
"""
import os
import re
import json
import logging
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
from PySide6.QtCore import QThread, Signal

from omnivoice.utils.text import _split_into_sentences
from omnivoice.utils.non_verbal import split_script_with_pauses
from omnivoice.utils.voice_utils import sanitize_instruct_input
from omnivoice.utils.colab_client import get_colab_batch_size
from omnivoice.utils.audio_mastering import apply_youtube_broadcast_mastering, write_synchronized_srt


class SynthesisWorker(QThread):
    finished = Signal(np.ndarray, int, str)
    progress = Signal(int, str, str)
    segment_done = Signal(int, str)

    def __init__(
        self,
        text,
        kwargs,
        colab_client,
        voice_path=None,
        split_files: bool = False,
        merge_master: bool = True,
        output_dir: str = "",
        naming_format: str = "name_turn",
        voice_name: str = "",
        pause_duration: float = 0.40,
        split_mode: str = "sentence",
        source_tag: str = "",
    ):
        super().__init__()
        self.text = text
        self.kwargs = kwargs
        self.colab_client = colab_client
        self.voice_path = voice_path
        self.split_files = bool(split_files)
        self.merge_master = bool(merge_master)
        self.output_dir = output_dir
        self.naming_format = naming_format
        self.voice_name = voice_name
        self.pause_duration = float(pause_duration)
        self.split_mode = split_mode if split_mode in ("sentence", "line") else "sentence"
        self.source_tag = str(source_tag or "").strip()
        self.generated_files = []
        self.generated_records = []
        self.synced_srt_path = ""
        self.qa_warnings = []
        self.perf_summaries = []
        self._is_running = True

    def stop(self):
        self._is_running = False

    @staticmethod
    def parse_text_segments(text: str, split_mode: str = "sentence") -> list:
        """
        Tách văn bản Voice Clone thành danh sách các câu/đoạn để xuất file lẻ:
        - split_mode == 'sentence' (Mặc định - chuẩn sạch như Multi-speaker-Studio):
          Tách mọi đoạn văn thành từng câu hoàn chỉnh độc lập (1 câu = 1 file .wav, không phải chunk/ghép nối).
        - split_mode == 'line':
          Nếu văn bản có nhiều dòng (theo đoạn), giữ mỗi dòng không rỗng là 1 file audio;
          nếu chỉ có 1 dòng dài thì tự động tách theo câu hoàn chỉnh.
        """
        raw_lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if line.strip()]
        if not raw_lines:
            return []

        cleaned_lines = []
        for line in raw_lines:
            # Loại bỏ tiền tố #1, [1] nếu người dùng dán kịch bản đánh số vào Voice Clone
            m = re.match(r'^(?:\[\s*#?\d+\s*\]|#\d+\s*[:\-]?|\d+\s*[:\-])\s*(.*)$', line)
            content = m.group(1).strip() if m and m.group(1).strip() else line
            if content:
                cleaned_lines.append(content)

        if not cleaned_lines:
            return []

        if split_mode == "line" and len(cleaned_lines) > 1:
            return cleaned_lines

        all_sentences = []
        for ln in cleaned_lines:
            sents = _split_into_sentences(ln)
            if sents:
                all_sentences.extend(sents)
            else:
                all_sentences.append(ln)
        return all_sentences

    @staticmethod
    def parse_master_units(
        text: str,
        split_mode: str = "sentence",
        sentence_pause: float = 0.35,
        paragraph_pause: float = 0.52,
    ) -> list:
        """
        Phân tách kịch bản cho chế độ 'Ghép 1 file tổng (Master)' thành danh sách (câu_đơn, khoảng_nghỉ_sau):
        - Tách từng câu đơn hoàn chỉnh để mỗi câu đi 1 hơi qua Auto-QA 3 lớp (chống dồn chữ & nhảy cao độ).
        - Bảo toàn chính xác thẻ [pause:Xs] và phân biệt nghỉ chuyển đoạn (\n\n) với nghỉ giữa câu.
        """
        if not text or not text.strip():
            return []

        blocks = split_script_with_pauses(text)
        units = []
        for b_idx, (blk_text, blk_pause) in enumerate(blocks):
            if not blk_text or not blk_text.strip():
                if units and blk_pause > 0:
                    prev_t, prev_p = units[-1]
                    units[-1] = (prev_t, round(prev_p + blk_pause, 3))
                continue

            norm_blk = blk_text.replace("\r\n", "\n").replace("\r", "\n")
            paras = [p.strip() for p in re.split(r"\n\s*\n+", norm_blk) if p.strip()]
            if not paras:
                paras = [norm_blk.strip()]

            blk_units = []
            for p_idx, para in enumerate(paras):
                lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
                para_sents = []
                for ln in lines:
                    m = re.match(r'^(?:\[\s*#?\d+\s*\]|#\d+\s*[:\-]?|\d+\s*[:\-])\s*(.*)$', ln)
                    content = m.group(1).strip() if m and m.group(1).strip() else ln
                    if not content:
                        continue
                    if split_mode == "line":
                        para_sents.append(content)
                    else:
                        sents = _split_into_sentences(content)
                        para_sents.extend(sents if sents else [content])
                for s_idx, sent in enumerate(para_sents):
                    is_last_in_para = (s_idx == len(para_sents) - 1)
                    is_last_para = (p_idx == len(paras) - 1)
                    if is_last_in_para and not is_last_para:
                        p_after = float(paragraph_pause)
                    elif not is_last_in_para:
                        p_after = float(sentence_pause)
                    else:
                        p_after = float(sentence_pause)
                    blk_units.append([sent, p_after])

            if blk_units:
                if blk_pause > 0:
                    blk_units[-1][1] = float(blk_pause)
                elif b_idx == len(blocks) - 1:
                    blk_units[-1][1] = 0.0
                units.extend((u_t, u_p) for u_t, u_p in blk_units)
        return units

    def run(self):
        try:
            if self.voice_path and "voice_clone_prompt" not in self.kwargs:
                import torch
                self.progress.emit(5, "Loading Voice", "Đang nạp giọng mẫu...")
                prompt = torch.load(self.voice_path, map_location="cpu", weights_only=False)
                self.kwargs["voice_clone_prompt"] = prompt

            prompt_obj = self.kwargs.get("voice_clone_prompt")
            use_sentence_master = (
                not self.split_files
                and self.merge_master
                and hasattr(self.colab_client, "generate_studio_batch")
                and prompt_obj is not None
            )

            # Chế độ 1 Fallback: Khi chưa có voice_clone_prompt hoặc client cũ chưa hỗ trợ batch câu đơn
            if not self.split_files and not use_sentence_master:
                self.progress.emit(15, "Connecting", "Sending request to Colab GPU...")
                self.progress.emit(35, "Synthesizing", "Colab GPU generating audio...")

                def dl_cb(pct, msg):
                    overall_p = 45 + int(pct * 0.5)
                    self.progress.emit(overall_p, "Downloading", msg)

                waveform, sr = self.colab_client.generate(self.text, progress_callback=dl_cb, **self.kwargs)
                if len(waveform) > 0 and sr > 0:
                    waveform = apply_youtube_broadcast_mastering(waveform, sr, target_lufs=-14.0)
                self.progress.emit(98, "Finalizing", "Hoàn tất giải mã & chuẩn hóa âm thanh (-14 LUFS)...")
                self.finished.emit(waveform, sr, "")
                return

            # Chế độ 2 & Chế độ 1 Nâng Cấp (Sentence-First Master):
            # Mỗi câu đi 1 hơi độc lập qua Auto-QA 3 lớp + Mastering -14 LUFS rồi mới ghép Master sạch!
            if not self.split_files:
                master_units = self.parse_master_units(
                    self.text,
                    split_mode=self.split_mode,
                    sentence_pause=0.35,
                    paragraph_pause=0.52,
                )
                segments = [u[0] for u in master_units]
                segment_pauses = [u[1] for u in master_units]
            else:
                segments = self.parse_text_segments(self.text, split_mode=self.split_mode)
                segment_pauses = [
                    (self.pause_duration if self.merge_master else 0.0)
                    for _ in segments
                ]
                if segment_pauses:
                    segment_pauses[-1] = 0.0

            if not segments:
                raise ValueError("Không tìm thấy nội dung văn bản hợp lệ để tổng hợp.")

            if self.output_dir:
                os.makedirs(self.output_dir, exist_ok=True)
            qa_seg_dir = ""
            safe_tag = re.sub(r"[^\w\-_]", "_", self.source_tag).strip("_") if self.source_tag else ""
            if self.output_dir:
                if self.split_files:
                    qa_seg_dir = self.output_dir
                else:
                    parts_dir = f".qa_master_parts_{safe_tag}" if safe_tag else ".qa_master_parts"
                    qa_seg_dir = os.path.join(self.output_dir, parts_dir)
                    os.makedirs(qa_seg_dir, exist_ok=True)

            raw_vname = self.voice_name.strip() or (
                os.path.splitext(os.path.basename(self.voice_path))[0] if self.voice_path else "voice"
            )
            clean_name = re.sub(r'[^\w\-_\.]', '_', raw_vname.strip()) or "voice"

            voices_prompts = {"clone_voice": prompt_obj} if prompt_obj is not None else {}
            speed_val = float(self.kwargs.get("speed", 1.0))
            base_inst = self.kwargs.get("instruct")
            resolved_inst = sanitize_instruct_input(base_inst) if base_inst else None

            total_segments = len(segments)
            gpu_batch_size = max(16, int(get_colab_batch_size() or 64))
            fast_transfer = bool(self.kwargs.get("fast_transfer", True))
            # Gửi trọn kịch bản (tối đa 256 câu khi nén MP3 / 128 câu khi FLAC) trong 1 phiên lên GPU
            # để server sort độ dài toàn cục, gen xong hết toàn bộ TTS rồi check Auto-QA đúng 1 lượt ở cuối.
            dispatch_cap = max(gpu_batch_size, 256 if fast_transfer else 128)
            sampling_rate = 24000
            audio_pieces = []

            for b_start in range(0, total_segments, dispatch_cap):
                if not self._is_running:
                    self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                    return

                b_end = min(b_start + dispatch_cap, total_segments)
                batch_segs = segments[b_start:b_end]
                pct = int(10 + (b_start / total_segments) * 82)
                first_prev = batch_segs[0][:28] + ("..." if len(batch_segs[0]) > 28 else "")
                if not self.split_files:
                    mode_tag = f"Master {len(batch_segs)} câu · Auto-QA 1 lượt"
                elif b_start == 0 and b_end == total_segments:
                    mode_tag = f"Toàn tập {total_segments} câu · Auto-QA 1 lượt"
                else:
                    mode_tag = f"Lượt {len(batch_segs)} câu"
                self.progress.emit(
                    pct,
                    "Synthesizing",
                    f'[Colab GPU · {mode_tag}] Câu {b_start + 1}..{b_end}/{total_segments}: "{first_prev}"'
                )

                qa_by_seq = {}
                if hasattr(self.colab_client, "generate_studio_batch") and prompt_obj is not None:
                    batch_items = [
                        {
                            "text": seg_text,
                            "voice_key": "clone_voice",
                            "speed": speed_val,
                            "instruct": resolved_inst,
                        }
                        for seg_text in batch_segs
                    ]
                    batch_outputs = self.colab_client.generate_studio_batch(
                        batch_items, voices_prompts, **self.kwargs
                    )
                    perf_msg = str(getattr(self.colab_client, "last_batch_perf_summary", "") or "").strip()
                    if perf_msg:
                        self.perf_summaries.append(perf_msg)
                    batch_qa_warns = getattr(self.colab_client, "last_batch_qa_warnings", []) or []
                    for w_item in batch_qa_warns:
                        rel_idx = int(w_item.get("index", 0))
                        global_seq_w = b_start + rel_idx + 1
                        w_entry = {
                            "seq": global_seq_w,
                            "score": float(w_item.get("score", 0.0)),
                            "reasons": list(w_item.get("reasons", []) or []),
                        }
                        self.qa_warnings.append(w_entry)
                        qa_by_seq[global_seq_w] = w_entry
                else:
                    batch_outputs = []
                    for seg_text in batch_segs:
                        a_np, s_r = self.colab_client.generate(seg_text, **self.kwargs)
                        if a_np.dtype == np.int16:
                            a_np = a_np.astype(np.float32) / 32768.0
                        batch_outputs.append((a_np, s_r))

                # Pre-master all clips in this batch in parallel on CPU threads
                prepared_clips = []
                for offset, (audio_np, sr) in enumerate(batch_outputs):
                    sr_use = sr or sampling_rate
                    if sr:
                        sampling_rate = sr
                    arr = audio_np.squeeze() if len(audio_np.shape) > 1 else audio_np
                    arr_f = (arr.astype(np.float32) / 32768.0) if arr.dtype == np.int16 else arr.astype(np.float32)
                    prepared_clips.append((offset, arr_f, sr_use))

                def _master_one(item):
                    off, arr_f, sr_u = item
                    if arr_f.size > 0 and sr_u > 0:
                        arr_f = apply_youtube_broadcast_mastering(arr_f, sr_u, target_lufs=-14.0)
                    return off, arr_f

                if len(prepared_clips) > 1:
                    with ThreadPoolExecutor(max_workers=min(len(prepared_clips), 8)) as m_pool:
                        mastered_list = list(m_pool.map(_master_one, prepared_clips))
                else:
                    mastered_list = [_master_one(p) for p in prepared_clips]

                for offset, audio_float in mastered_list:
                    if not self._is_running:
                        self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                        return

                    idx = b_start + offset
                    global_seq = idx + 1
                    seg_text_orig = batch_segs[offset] if offset < len(batch_segs) else ""
                    pause_after = float(segment_pauses[idx]) if idx < len(segment_pauses) else 0.0
                    audio_save = np.clip(audio_float * 32767.0, -32768, 32767).astype(np.int16)

                    file_path = ""
                    if qa_seg_dir:
                        if self.split_files and self.naming_format == "seq_name_turn":
                            filename = f"{global_seq:03d}_{clean_name}_{global_seq}.wav"
                        else:
                            filename = f"{clean_name}_{global_seq}.wav"
                        file_path = os.path.join(qa_seg_dir, filename)
                        sf.write(file_path, audio_save, sampling_rate)
                        if self.split_files:
                            self.generated_files.append(file_path)
                            self.segment_done.emit(global_seq, file_path)

                    qa_info = qa_by_seq.get(global_seq)
                    self.generated_records.append({
                        "seq": global_seq,
                        "text": seg_text_orig,
                        "path": file_path,
                        "duration": round(float(audio_float.size) / float(sampling_rate), 4) if sampling_rate > 0 else 0.0,
                        "pause_after": pause_after,
                        "qa_score": float(qa_info["score"]) if qa_info else 1.0,
                        "qa_reasons": list(qa_info["reasons"]) if qa_info else [],
                    })

                    if self.merge_master:
                        audio_pieces.append(audio_float)
                        if idx < total_segments - 1 and pause_after > 0:
                            silence_samples = int(pause_after * sampling_rate)
                            if silence_samples > 0:
                                audio_pieces.append(np.zeros(silence_samples, dtype=np.float32))

            if self.output_dir and self.generated_records:
                try:
                    srt_name = (f"{safe_tag}_synced.srt" if (not self.split_files and safe_tag) else "subtitles_synced.srt")
                    srt_out = os.path.join(self.output_dir, srt_name)
                    self.synced_srt_path = write_synchronized_srt(
                        self.generated_records,
                        srt_out,
                        pause_sec=(self.pause_duration if self.merge_master else 0.0),
                    )
                except Exception as srt_err:
                    logging.warning(f"Failed to write synced SRT: {srt_err}")

            if self.merge_master and audio_pieces:
                self.progress.emit(95, "Stitching Audio", "Đang ghép nối toàn bộ các câu thành file Master...")
                final_audio = np.concatenate(audio_pieces)
                waveform = np.clip(final_audio * 32767, -32768, 32767).astype(np.int16)
            else:
                waveform = np.array([], dtype=np.int16)

            self.progress.emit(98, "Finalizing", "Hoàn tất xuất âm thanh...")
            self.finished.emit(waveform, sampling_rate, "")
        except Exception as e:
            logging.exception("Synthesis error")
            self.finished.emit(np.array([], dtype=np.int16), 0, str(e))


class SrtSynthesisWorker(QThread):
    finished = Signal(np.ndarray, int, str)
    progress = Signal(int, str, str)
    segment_done = Signal(int, str)

    def __init__(
        self,
        srt_text,
        voice_clone_prompt,
        kwargs,
        colab_client,
        voice_path=None,
        split_files: bool = False,
        merge_master: bool = True,
        output_dir: str = "",
        naming_format: str = "name_turn",
        voice_name: str = "",
    ):
        super().__init__()
        self.srt_text = srt_text
        self.voice_clone_prompt = voice_clone_prompt
        self.kwargs = kwargs
        self.colab_client = colab_client
        self.voice_path = voice_path
        self.split_files = bool(split_files)
        self.merge_master = bool(merge_master)
        self.output_dir = output_dir
        self.naming_format = naming_format
        self.voice_name = voice_name
        self.generated_files = []
        self._is_running = True

    def run(self):
        try:
            if self.voice_path and not self.voice_clone_prompt:
                import torch
                self.progress.emit(3, "Loading Voice", "Đang nạp giọng mẫu...")
                self.voice_clone_prompt = torch.load(self.voice_path, map_location="cpu", weights_only=False)
            self.progress.emit(5, "Parsing SRT", "Parsing subtitle blocks...")
            blocks = self.parse_srt(self.srt_text)
            if not blocks:
                raise ValueError("No valid subtitle blocks found in SRT input.")

            if self.split_files and self.output_dir:
                os.makedirs(self.output_dir, exist_ok=True)

            raw_vname = self.voice_name.strip() or (
                os.path.splitext(os.path.basename(self.voice_path))[0] if self.voice_path else "srt_voice"
            )
            clean_name = re.sub(r'[^\w\-_\.]', '_', raw_vname.strip()) or "srt_voice"

            sampling_rate = 24000
            total_duration = blocks[-1]['end']
            total_samples = int(total_duration * sampling_rate)
            final_audio = np.zeros(total_samples, dtype=np.float32) if self.merge_master else None

            total_blocks = len(blocks)
            batch_size = get_colab_batch_size()  # Đồng bộ Batch 64 (Adaptive VRAM + OOM safeguard trên GPU Server)
            total_batches = (total_blocks + batch_size - 1) // batch_size

            for batch_idx in range(total_batches):
                if not self._is_running:
                    self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                    return

                start_i = batch_idx * batch_size
                end_i = min(start_i + batch_size, total_blocks)
                batch_blocks = blocks[start_i:end_i]

                pct = int((batch_idx / total_batches) * 85) + 10
                self.progress.emit(pct, "Synthesizing", f"[Colab GPU] Synthesizing blocks {start_i+1}-{end_i}/{total_blocks}...")

                block_durations = [b['end'] - b['start'] for b in batch_blocks]

                block_kwargs = self.kwargs.copy()
                block_kwargs['duration'] = block_durations
                block_kwargs['voice_clone_prompt'] = self.voice_clone_prompt

                audio_tuples = self.colab_client.generate_srt_batch(batch_blocks, **block_kwargs)
                audio_list = [t[0] for t in audio_tuples]
                if audio_tuples and audio_tuples[0][1]:
                    sampling_rate = audio_tuples[0][1]

                for idx, block in enumerate(batch_blocks):
                    if idx < len(audio_list):
                        global_seq = start_i + idx + 1
                        block_audio = audio_list[idx]
                        if len(block_audio.shape) > 1:
                            block_audio = block_audio.squeeze()
                        if block_audio.dtype == np.int16:
                            block_float = block_audio.astype(np.float32) / 32768.0
                            block_save = block_audio
                        else:
                            block_float = block_audio.astype(np.float32)
                            block_save = np.clip(block_float * 32767, -32768, 32767).astype(np.int16)

                        if self.split_files and self.output_dir and len(block_save) > 0:
                            if self.naming_format == "seq_name_turn":
                                filename = f"{global_seq:03d}_{clean_name}_{global_seq}.wav"
                            else:
                                filename = f"{clean_name}_{global_seq}.wav"
                            file_path = os.path.join(self.output_dir, filename)
                            sf.write(file_path, block_save, sampling_rate)
                            self.generated_files.append(file_path)
                            self.segment_done.emit(global_seq, file_path)

                        if self.merge_master and final_audio is not None:
                            start_idx = int(block['start'] * sampling_rate)
                            end_idx = start_idx + len(block_float)
                            if end_idx > len(final_audio):
                                padding = np.zeros(end_idx - len(final_audio), dtype=np.float32)
                                final_audio = np.concatenate([final_audio, padding])
                            final_audio[start_idx:end_idx] += block_float

            self.progress.emit(95, "Postprocessing", "Converting waveform...")
            if self.merge_master and final_audio is not None:
                waveform = np.clip(final_audio * 32767, -32768, 32767).astype(np.int16)
            else:
                waveform = np.array([], dtype=np.int16)
            self.finished.emit(waveform, sampling_rate, "")

        except Exception as e:
            logging.exception("SRT synthesis error")
            self.finished.emit(np.array([], dtype=np.int16), 0, str(e))

    def stop(self):
        self._is_running = False

    def parse_srt(self, srt_text):
        blocks = []
        srt_text = srt_text.replace('\r\n', '\n').replace('\r', '\n')
        raw_blocks = srt_text.strip().split('\n\n')
        for raw_block in raw_blocks:
            lines = [line.strip() for line in raw_block.split('\n') if line.strip()]
            if len(lines) >= 3:
                timecode = lines[1]
                text = " ".join(lines[2:])
                
                match = re.match(r"(\d+):(\d+):(\d+)[,\.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,\.](\d+)", timecode)
                if match:
                    sh, sm, ss, ms = map(int, match.groups()[:4])
                    eh, em, es, ems = map(int, match.groups()[4:])
                    
                    start_sec = sh * 3600 + sm * 60 + ss + ms / 1000.0
                    end_sec = eh * 3600 + em * 60 + es + ems / 1000.0
                    blocks.append({
                        'start': start_sec,
                        'end': end_sec,
                        'text': text
                    })
        return blocks
