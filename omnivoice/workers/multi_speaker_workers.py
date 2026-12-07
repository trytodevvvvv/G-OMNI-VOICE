"""
Multi-Speaker Synthesis Workers (Podcast 2-speaker & Studio N-character)
"""
import os
import re
import json
import time
import logging
import numpy as np
import soundfile as sf
from PySide6.QtCore import QThread, Signal

from omnivoice.utils.voice_utils import sanitize_instruct_input
from omnivoice.utils.studio_constants import STUDIO_EMOTION_MAP
from omnivoice.utils.colab_client import get_colab_batch_size


class MultiSpeakerSynthesisWorker(QThread):
    finished = Signal(np.ndarray, int, str)
    progress = Signal(int, str, str)
    segment_done = Signal(int, str)

    def __init__(
        self,
        text,
        spk1_path,
        spk2_path,
        pause_duration,
        kwargs,
        colab_client,
        split_files: bool = False,
        merge_master: bool = True,
        output_dir: str = "",
        naming_format: str = "name_turn",
        spk1_name: str = "",
        spk2_name: str = "",
    ):
        super().__init__()
        self.text = text
        self.spk1_path = spk1_path
        self.spk2_path = spk2_path
        self.pause_duration = float(pause_duration)
        self.kwargs = kwargs
        self.colab_client = colab_client
        self.split_files = bool(split_files)
        self.merge_master = bool(merge_master)
        self.output_dir = output_dir
        self.naming_format = naming_format
        self.spk1_name = spk1_name
        self.spk2_name = spk2_name
        self.generated_files = []
        self._is_running = True

    def stop(self):
        self._is_running = False

    @staticmethod
    def parse_dialogue(text: str) -> list:
        pattern = re.compile(
            r'(\[\s*(?:speaker\s*|spk\s*)?[12]\s*\]|^\s*(?:speaker\s*|spk\s*)[12]\s*[:\-])',
            re.IGNORECASE | re.MULTILINE
        )
        parts = pattern.split(text)
        segments = []
        curr_spk = 1
        for part in parts:
            part_str = part.strip()
            if not part_str:
                continue
            m = re.match(r'\[\s*(?:speaker\s*|spk\s*)?([12])\s*\]|^\s*(?:speaker\s*|spk\s*)([12])\s*[:\-]', part_str, re.IGNORECASE)
            if m:
                curr_spk = int(m.group(1) or m.group(2))
            else:
                segments.append({'speaker': curr_spk, 'text': part_str})
        return segments

    def run(self):
        try:
            self.progress.emit(2, "Parsing", "Đang phân tích kịch bản hội thoại...")
            segments = self.parse_dialogue(self.text)
            if not segments:
                raise ValueError("Không tìm thấy đoạn hội thoại hợp lệ. Vui lòng nhập văn bản kèm thẻ [Speaker 1] hoặc [Speaker 2].")

            total_segments = len(segments)
            self.progress.emit(5, "Loading Voices", "Đang nạp profile giọng Speaker 1 & Speaker 2...")

            import torch
            prompt_1 = torch.load(self.spk1_path, map_location="cpu", weights_only=False)
            if self.spk1_path == self.spk2_path:
                prompt_2 = prompt_1
            else:
                prompt_2 = torch.load(self.spk2_path, map_location="cpu", weights_only=False)

            sampling_rate = 24000
            audio_pieces = []
            name_turn_counts = {}

            if self.split_files and self.output_dir:
                os.makedirs(self.output_dir, exist_ok=True)

            raw_spk1_name = self.spk1_name.strip() or (
                os.path.splitext(os.path.basename(self.spk1_path))[0] if self.spk1_path else "Speaker_1"
            )
            raw_spk2_name = self.spk2_name.strip() or (
                os.path.splitext(os.path.basename(self.spk2_path))[0] if self.spk2_path else "Speaker_2"
            )
            clean_spk1 = re.sub(r'[^\w\-_\.]', '_', raw_spk1_name.strip()) or "Speaker_1"
            clean_spk2 = re.sub(r'[^\w\-_\.]', '_', raw_spk2_name.strip()) or "Speaker_2"

            def _load_meta_instruct(path):
                if not path:
                    return ""
                meta_p = os.path.splitext(path)[0] + ".json"
                if os.path.exists(meta_p):
                    try:
                        with open(meta_p, "r", encoding="utf-8") as f:
                            raw = json.load(f).get("instruct", "")
                            return sanitize_instruct_input(raw)
                    except Exception:
                        pass
                return ""

            spk1_instruct = _load_meta_instruct(self.spk1_path)
            spk2_instruct = _load_meta_instruct(self.spk2_path)
            voices_prompts = {"spk1": prompt_1, "spk2": prompt_2}
            batch_size = get_colab_batch_size()

            for b_start in range(0, total_segments, batch_size):
                if not self._is_running:
                    self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                    return

                b_end = min(b_start + batch_size, total_segments)
                batch_segs = segments[b_start:b_end]
                pct = int(10 + (b_start / total_segments) * 80)
                first_prev = batch_segs[0]['text'][:28] + ("..." if len(batch_segs[0]['text']) > 28 else "")
                self.progress.emit(
                    pct,
                    "Synthesizing",
                    f'[Colab GPU · Batch {len(batch_segs)}] Đoạn {b_start + 1}..{b_end}/{total_segments}: "{first_prev}"'
                )

                if hasattr(self.colab_client, "generate_studio_batch"):
                    batch_items = []
                    for seg in batch_segs:
                        spk_num = seg['speaker']
                        base_inst = self.kwargs.get("instruct") or (spk1_instruct if spk_num == 1 else spk2_instruct)
                        batch_items.append({
                            "text": seg['text'],
                            "voice_key": "spk1" if spk_num == 1 else "spk2",
                            "speed": float(self.kwargs.get("speed", 1.0)),
                            "instruct": sanitize_instruct_input(base_inst) if base_inst else None,
                        })
                    batch_outputs = self.colab_client.generate_studio_batch(
                        batch_items, voices_prompts, **self.kwargs
                    )
                else:
                    batch_outputs = []
                    for seg in batch_segs:
                        spk_num = seg['speaker']
                        seg_kwargs = self.kwargs.copy()
                        seg_kwargs['voice_clone_prompt'] = prompt_1 if spk_num == 1 else prompt_2
                        current_instruct = spk1_instruct if spk_num == 1 else spk2_instruct
                        if current_instruct and not seg_kwargs.get("instruct"):
                            seg_kwargs["instruct"] = sanitize_instruct_input(current_instruct)
                        elif seg_kwargs.get("instruct"):
                            seg_kwargs["instruct"] = sanitize_instruct_input(seg_kwargs["instruct"])
                        a_np, s_r = self.colab_client.generate(seg['text'], **seg_kwargs)
                        if a_np.dtype == np.int16:
                            a_np = a_np.astype(np.float32) / 32768.0
                        batch_outputs.append((a_np, s_r))

                for offset, (audio_np, sr) in enumerate(batch_outputs):
                    idx = b_start + offset
                    global_seq = idx + 1
                    spk_num = batch_segs[offset]['speaker']
                    if sr:
                        sampling_rate = sr
                    if len(audio_np.shape) > 1:
                        audio_np = audio_np.squeeze()
                    if audio_np.dtype == np.int16:
                        audio_float = audio_np.astype(np.float32) / 32768.0
                        audio_save = audio_np
                    else:
                        audio_float = audio_np.astype(np.float32)
                        audio_save = np.clip(audio_float * 32767, -32768, 32767).astype(np.int16)

                    if self.split_files and self.output_dir:
                        clean_name = clean_spk1 if spk_num == 1 else clean_spk2
                        name_turn_counts[clean_name] = name_turn_counts.get(clean_name, 0) + 1
                        file_turn_idx = name_turn_counts[clean_name]
                        if self.naming_format == "seq_name_turn":
                            filename = f"{global_seq:03d}_{clean_name}_{file_turn_idx}.wav"
                        else:
                            filename = f"{clean_name}_{file_turn_idx}.wav"
                        file_path = os.path.join(self.output_dir, filename)
                        sf.write(file_path, audio_save, sampling_rate)
                        self.generated_files.append(file_path)
                        self.segment_done.emit(global_seq, file_path)

                    if self.merge_master:
                        audio_pieces.append(audio_float)
                        # Chèn khoảng lặng tự nhiên giữa các lượt nói nếu chưa phải đoạn cuối cùng
                        if idx < total_segments - 1 and self.pause_duration > 0:
                            silence_samples = int(self.pause_duration * sampling_rate)
                            if silence_samples > 0:
                                audio_pieces.append(np.zeros(silence_samples, dtype=np.float32))

            if not self._is_running:
                self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                return

            if self.merge_master and audio_pieces:
                self.progress.emit(95, "Stitching Audio", "Đang ghép nối toàn bộ đoạn hội thoại Podcast...")
                final_audio = np.concatenate(audio_pieces)
                waveform = np.clip(final_audio * 32767, -32768, 32767).astype(np.int16)
            else:
                waveform = np.array([], dtype=np.int16)

            self.progress.emit(100, "Done", f"Đã hoàn thành {total_segments} đoạn hội thoại!")
            self.finished.emit(waveform, sampling_rate, "")

        except Exception as e:
            logging.exception("Multi-speaker synthesis error")
            self.finished.emit(np.array([], dtype=np.int16), 0, str(e))


class MultiSpeakerStudioWorker(QThread):
    finished = Signal(list, str, str)   # (generated_files_list, master_audio_path_or_empty, error_msg)
    progress = Signal(int, str, str)     # (pct, status_code, detail_msg)
    segment_done = Signal(int, str)      # (global_seq, file_path)

    def __init__(self, text: str, roster: list, output_dir: str, naming_format: str,
                 merge_full: bool, pause_duration: float, kwargs: dict, colab_client):
        super().__init__()
        self.text = text
        self.roster = roster
        self.output_dir = output_dir
        self.naming_format = naming_format  # "name_turn" or "seq_name_turn"
        self.merge_full = merge_full
        self.pause_duration = float(pause_duration)
        self.kwargs = kwargs
        self.colab_client = colab_client
        self._is_running = True

    def stop(self):
        self._is_running = False

    @staticmethod
    def parse_script(text: str) -> list:
        """
        Phân tích kịch bản đa nhân vật theo cú pháp:
        #1 [Nội dung...]
        #2 [Nội dung...]
        #3 [Nội dung...]
        Hỗ trợ cú pháp: [#1], [Speaker 1], 1:, #1:...
        Dòng không có tiền tố kế thừa nhân vật gần nhất.
        Trả về danh sách: [{'global_seq': int, 'speaker_id': int, 'turn_idx': int, 'text': str}]
        """
        lines = text.strip().splitlines()
        segments = []
        pattern = re.compile(
            r'^(?:\[\s*(?:speaker\s*|spk\s*)?#?(\d+)\s*\]|#(\d+)\s*[:\-]?|(?:speaker\s*|spk\s*)(\d+)\s*[:\-]|(\d+)\s*[:\-])\s*(.*)$',
            re.IGNORECASE
        )
        current_speaker = 1
        speaker_turns = {}
        global_seq = 1

        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue

            m = pattern.match(line_str)
            if m:
                spk_str = m.group(1) or m.group(2) or m.group(3) or m.group(4)
                current_speaker = int(spk_str)
                content = m.group(5).strip()
            else:
                content = line_str

            if not content:
                continue

            speaker_turns[current_speaker] = speaker_turns.get(current_speaker, 0) + 1
            turn_idx = speaker_turns[current_speaker]

            segments.append({
                'global_seq': global_seq,
                'speaker_id': current_speaker,
                'turn_idx': turn_idx,
                'text': content
            })
            global_seq += 1

        return segments

    def run(self):
        try:
            self.progress.emit(2, "Parsing", "Đang phân tích kịch bản đa nhân vật Multi-speaker Studio...")
            segments = self.parse_script(self.text)
            if not segments:
                raise ValueError("Không tìm thấy kịch bản hợp lệ. Vui lòng nhập văn bản theo cú pháp #1, #2, #3... trước mỗi câu thoại.")

            total_segments = len(segments)

            # Lập bản đồ tra cứu nhân vật từ roster
            roster_map = {}
            for item in self.roster:
                cid = item.get("id")
                if cid is not None:
                    roster_map[cid] = item

            # Kiểm tra xem có nhân vật nào trong kịch bản chưa được phân vai
            missing_ids = set()
            for seg in segments:
                sid = seg['speaker_id']
                if sid not in roster_map:
                    missing_ids.add(f"#{sid}")
            if missing_ids:
                raise ValueError(f"Các nhân vật sau có trong kịch bản nhưng chưa được thêm vào Bảng Phân Vai: {', '.join(sorted(missing_ids))}")

            os.makedirs(self.output_dir, exist_ok=True)

            # Tải trước và cache các profile giọng .pt
            self.progress.emit(5, "Loading Voices", "Đang nạp các file giọng mẫu (.pt)...")
            import torch
            loaded_prompts = {}
            for cid, char_info in roster_map.items():
                vpath = char_info.get("voice_path", "")
                if vpath and os.path.exists(vpath) and vpath not in loaded_prompts:
                    try:
                        loaded_prompts[vpath] = torch.load(vpath, map_location="cpu", weights_only=False)
                    except Exception as e:
                        raise ValueError(f"Không thể đọc file giọng mẫu của nhân vật #{cid} ({char_info.get('name', '')}): {e}")

            def _load_meta_instruct(path):
                if not path:
                    return ""
                meta_p = os.path.splitext(path)[0] + ".json"
                if os.path.exists(meta_p):
                    try:
                        with open(meta_p, "r", encoding="utf-8") as f:
                            raw = json.load(f).get("instruct", "")
                            return sanitize_instruct_input(raw)
                    except Exception:
                        pass
                return ""

            sampling_rate = 24000
            generated_files = []
            audio_pieces = []
            name_turn_counts = {}
            batch_size = get_colab_batch_size()

            for b_start in range(0, total_segments, batch_size):
                if not self._is_running:
                    self.finished.emit(generated_files, "", "Quá trình đã dừng bởi người dùng.")
                    return

                b_end = min(b_start + batch_size, total_segments)
                batch_segs = segments[b_start:b_end]
                pct = int(10 + (b_start / total_segments) * 80)

                first_seg = batch_segs[0]
                first_info = roster_map[first_seg['speaker_id']]
                first_vpath = first_info.get("voice_path", "")
                first_vlabel = first_info.get("voice", "").strip() or (os.path.splitext(os.path.basename(first_vpath))[0] if first_vpath else f"Speaker_{first_seg['speaker_id']}")
                preview = first_seg['text'][:28] + ("..." if len(first_seg['text']) > 28 else "")

                self.progress.emit(
                    pct,
                    "Synthesizing",
                    f'[Colab GPU · Batch {len(batch_segs)}] Câu {b_start + 1}..{b_end}/{total_segments} (#{first_seg["speaker_id"]} {first_vlabel}): "{preview}"'
                )

                batch_items = []
                for seg in batch_segs:
                    spk_id = seg['speaker_id']
                    char_info = roster_map[spk_id]
                    vpath = char_info.get("voice_path", "")
                    char_speed = float(char_info.get("speed", 1.0))
                    char_instruct = char_info.get("instruct", "").strip()

                    resolved_inst = None
                    if char_instruct:
                        prompt_instruct = STUDIO_EMOTION_MAP.get(char_instruct, char_instruct)
                        if prompt_instruct:
                            resolved_inst = sanitize_instruct_input(prompt_instruct)
                    else:
                        meta_inst = _load_meta_instruct(vpath)
                        if meta_inst and not self.kwargs.get("instruct"):
                            resolved_inst = sanitize_instruct_input(meta_inst)
                        elif self.kwargs.get("instruct"):
                            resolved_inst = sanitize_instruct_input(self.kwargs["instruct"])

                    batch_items.append({
                        "text": seg['text'],
                        "voice_key": vpath,
                        "speed": char_speed,
                        "instruct": resolved_inst,
                    })

                if hasattr(self.colab_client, "generate_studio_batch"):
                    batch_outputs = self.colab_client.generate_studio_batch(
                        batch_items, loaded_prompts, **self.kwargs
                    )
                else:
                    batch_outputs = []
                    for seg, b_it in zip(batch_segs, batch_items):
                        seg_kwargs = self.kwargs.copy()
                        vpath = b_it["voice_key"]
                        if vpath in loaded_prompts:
                            seg_kwargs['voice_clone_prompt'] = loaded_prompts[vpath]
                        seg_kwargs['speed'] = b_it["speed"]
                        if b_it["instruct"]:
                            seg_kwargs['instruct'] = b_it["instruct"]
                        a_np, s_r = self.colab_client.generate(seg['text'], **seg_kwargs)
                        if a_np.dtype == np.int16:
                            a_np = a_np.astype(np.float32) / 32768.0
                        batch_outputs.append((a_np, s_r))

                for offset, (seg, (audio_np, sr)) in enumerate(zip(batch_segs, batch_outputs)):
                    if not self._is_running:
                        self.finished.emit(generated_files, "", "Quá trình đã dừng bởi người dùng.")
                        return

                    idx = b_start + offset
                    spk_id = seg['speaker_id']
                    global_seq = seg['global_seq']
                    char_info = roster_map[spk_id]
                    vpath = char_info.get("voice_path", "")
                    voice_label = char_info.get("voice", "").strip() or (os.path.splitext(os.path.basename(vpath))[0] if vpath else "")
                    char_name = voice_label or char_info.get("name", "").strip() or f"Speaker_{spk_id}"

                    if sr:
                        sampling_rate = sr
                    if len(audio_np.shape) > 1:
                        audio_np = audio_np.squeeze()
                    if audio_np.dtype == np.int16:
                        audio_float = audio_np.astype(np.float32) / 32768.0
                        audio_save = audio_np
                    else:
                        audio_float = audio_np.astype(np.float32)
                        audio_save = np.clip(audio_float * 32767, -32768, 32767).astype(np.int16)

                    clean_name = re.sub(r'[^\w\-_\.]', '_', char_name.strip())
                    if not clean_name:
                        clean_name = f"Speaker_{spk_id}"

                    name_turn_counts[clean_name] = name_turn_counts.get(clean_name, 0) + 1
                    file_turn_idx = name_turn_counts[clean_name]

                    if self.naming_format == "seq_name_turn":
                        filename = f"{global_seq:03d}_{clean_name}_{file_turn_idx}.wav"
                    else:
                        filename = f"{clean_name}_{file_turn_idx}.wav"

                    file_path = os.path.join(self.output_dir, filename)
                    sf.write(file_path, audio_save, sampling_rate)

                    generated_files.append(file_path)
                    self.segment_done.emit(global_seq, file_path)

                    if self.merge_full:
                        audio_pieces.append(audio_float)
                        if idx < total_segments - 1 and self.pause_duration > 0:
                            silence_samples = int(self.pause_duration * sampling_rate)
                            if silence_samples > 0:
                                audio_pieces.append(np.zeros(silence_samples, dtype=np.float32))

            if not self._is_running:
                self.finished.emit(generated_files, "", "Quá trình đã dừng bởi người dùng.")
                return

            master_path = ""
            if self.merge_full and audio_pieces:
                self.progress.emit(94, "Stitching Audio", "Đang ghép nối toàn bộ audio thành file Master...")
                final_audio = np.concatenate(audio_pieces)
                waveform = np.clip(final_audio * 32767, -32768, 32767).astype(np.int16)
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                master_filename = f"full_story_master_{timestamp}.wav"
                master_path = os.path.join(self.output_dir, master_filename)
                sf.write(master_path, waveform, sampling_rate)

            self.progress.emit(100, "Done", f"Đã xuất thành công {len(generated_files)} file audio kịch bản!")
            self.finished.emit(generated_files, master_path, "")

        except Exception as e:
            self.finished.emit([], "", str(e))
