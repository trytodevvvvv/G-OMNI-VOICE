# ==============================================================================
# G-OMNIVOICE STUDIO (VN · EN) KAGGLE DUAL-GPU (T4 x2) SERVER - VN CORE + EN
# ==============================================================================
# BƯỚC 1: Cài đặt thư viện AI, FastAPI & Cloudflared (Tối ưu cho Kaggle T4 x2)
# ==============================================================================
!pip install -q -U fastapi uvicorn pydantic nest-asyncio soundfile accelerate "transformers>=5.3.0" scipy huggingface_hub demucs
!pip install -q git+https://github.com/k2-fsa/OmniVoice.git
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
!dpkg -i cloudflared-linux-amd64.deb > /dev/null 2>&1 || (wget -q -nc -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared)

# ==============================================================================
# BƯỚC 2: Khởi tạo Model G-OmniVoice (g-group-ai-lab/g-omnivoice) trên Kaggle GPU
# ==============================================================================
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import io
import time
import base64
import torch
import numpy as np
import soundfile as sf
import re
from scipy import signal
from typing import Optional, List
import sys
import importlib
import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)
importlib.invalidate_caches()
from omnivoice import OmniVoice, OmniVoiceGenerationConfig
try:
    from omnivoice import VoiceClonePrompt
except ImportError:
    from omnivoice.models.omnivoice import VoiceClonePrompt
from omnivoice.utils.audio import (
    cross_fade_chunks,
    remove_silence as _ov_remove_silence,
    fade_and_pad_audio as _ov_fade_and_pad_audio,
    numpy_to_audiosegment as _ov_numpy_to_audiosegment,
    audiosegment_to_numpy as _ov_audiosegment_to_numpy,
    remove_silence_edges as _ov_remove_silence_edges,
)
from pydub import AudioSegment as _PydubAudioSegment
from pydub.silence import split_on_silence as _pydub_split_on_silence

# ==============================================================================
# HIERARCHICAL SENTENCE-FIRST CHUNKER (TIẾNG VIỆT CORE + TIẾNG ANH)
# ==============================================================================
MAJOR_SENTENCE_PUNCTUATION = set(".!?\n\r…")
CLAUSE_PUNCTUATION = set(",;:~·—–")
SPLIT_PUNCTUATION = MAJOR_SENTENCE_PUNCTUATION | CLAUSE_PUNCTUATION
CLOSING_MARKS = {'"', "'", ")", "]", "}", ">", "”", "’"}

ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "rev.", "fr.", "hon.",
    "pres.", "gov.", "capt.", "gen.", "sen.", "rep.", "col.", "maj.", "lt.",
    "cmdr.", "sgt.", "cpl.", "co.", "corp.", "inc.", "ltd.", "est.", "dept.",
    "st.", "ave.", "blvd.", "rd.", "mt.", "ft.", "no.", "jan.", "feb.", "mar.",
    "apr.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.", "i.e.", "e.g.",
    "vs.", "etc.", "al.", "approx.", "fig.", "def.",
    # Tiếng Việt (chức danh, học vị, địa danh, tổ chức)
    "tp.", "tphcm.", "tx.", "tt.", "q.", "h.", "p.",
    "gs.", "pgs.", "ts.", "ths.", "bs.", "ds.", "kts.", "ls.",
    "tbt.", "bt.", "ct.", "ttg.", "ubnd.", "hđnd.", "nxb.", "v.v.", "vv.",
}

def _needs_space(a: str, b: str) -> bool:
    """Returns True if a space should be inserted between two Vietnamese/English text segments."""
    if not a or not b:
        return False
    if a[-1].isspace() or b[0].isspace():
        return False
    return True

def _split_into_sentences(text: str) -> List[str]:
    """Tách văn bản thành các câu hoàn chỉnh dựa trên dấu kết thúc câu."""
    sentences = []
    current = []
    tokens = list(text)
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if not current and sentences and (tok in MAJOR_SENTENCE_PUNCTUATION or tok in CLOSING_MARKS):
            sentences[-1].append(tok)
            i += 1
            continue

        current.append(tok)

        if tok in MAJOR_SENTENCE_PUNCTUATION:
            is_abbrev = False
            if tok == ".":
                # Quy tắc 1: Dấu chấm liền kề chữ cái không có khoảng cách (e.g. openai.com, Ph.D., U.S., v1.0, main.py)
                if i + 1 < n and not tokens[i + 1].isspace() and tokens[i + 1] not in CLOSING_MARKS:
                    is_abbrev = True
                else:
                    # Nhìn trước tới ký tự không phải khoảng trắng tiếp theo
                    j = i + 1
                    while j < n and (tokens[j].isspace() or tokens[j] in CLOSING_MARKS):
                        j += 1
                    next_char = tokens[j] if j < n else None

                    # Quy tắc 2: Trong tiếng Anh/chữ Latin, một câu mới bắt buộc bắt đầu bằng chữ hoa (A-Z).
                    # Nếu từ tiếp theo bắt đầu bằng chữ thường (a-z) hoặc chữ số, 100% không thể là dấu kết thúc câu (e.g. etc. from, a.m. yesterday, i.e. when).
                    if next_char is not None and (next_char.islower() or next_char.isdigit()):
                        is_abbrev = True
                    else:
                        curr_str = "".join(current).strip()
                        if curr_str:
                            words_so_far = curr_str.split()
                            orig_last_w = words_so_far[-1]
                            last_w = orig_last_w.lower()
                            prev_tok_lower = (
                                words_so_far[-2].strip(",.;:!?\"'()").lower()
                                if len(words_so_far) >= 2
                                else ""
                            )
                            # Từ viết tắt liệt kê cuối danh sách (v.v., etc.) khi theo sau bởi chữ hoa là dấu ngắt câu mới
                            if last_w in ("etc.", "v.v.", "vv."):
                                is_abbrev = False
                            # Quy tắc 3: Nằm trong từ điển viết tắt (Dr., Mr., etc.)
                            elif last_w in ABBREVIATIONS:
                                is_abbrev = True
                            # Quy tắc 4: Chữ cái lót tên riêng viết tắt phương Tây (e.g. 'F.' trong 'John F. Kennedy')
                            # Chỉ áp dụng cho ASCII in hoa thuần (A-Z), KHÔNG nhận nhầm 'Đông Nam Á.', 'nước Ý.', 'Serie A.'
                            elif (
                                len(orig_last_w) == 2
                                and orig_last_w[0].isascii()
                                and orig_last_w[0].isupper()
                                and orig_last_w[1] == "."
                                and prev_tok_lower not in _VN_NON_INITIAL_PREV_WORDS
                            ):
                                is_abbrev = True
                            # Quy tắc 5: Từ viết tắt có dấu chấm (e.g. 'u.s.' hoặc 'd.c.' hoặc 'ph.d.')
                            elif re.match(r"^([a-z]+\.){2,}$", last_w):
                                is_abbrev = True

            if not is_abbrev:
                while i + 1 < n and tokens[i + 1] in CLOSING_MARKS:
                    i += 1
                    current.append(tokens[i])
                sentences.append(current)
                current = []
        i += 1

    if current:
        sentences.append(current)

    return ["".join(s).strip() for s in sentences if "".join(s).strip()]

VIETNAMESE_CONJUNCTIONS = [
    "ngay cả khi", "chính là lúc", "không những", "chẳng những",
    "để rồi", "nhưng lại", "thay vì", "khiến cho", "bởi vì", "cho nên",
    "đồng thời", "mặc dù", "thế nhưng", "vậy mà", "do đó", "tuy nhiên",
    "nhờ đó", "thành ra", "hơn nữa", "trái lại", "ngược lại", "sau đó",
    "trước khi", "sau khi", "trong khi", "qua đó", "cho tới", "cho đến",
    "khiến", "nhưng", "song", "còn", "khi", "để", "rồi",
]

VIETNAMESE_SECONDARY_BREAKS = [
    "bởi vì", "nếu như", "dù vậy", "nhờ", "vì", "dù", "nếu", "sau", "và",
]

ENGLISH_CONJUNCTIONS = [
    "even though", "as if", "as though", "so that", "in order that",
    "because", "although", "though", "however", "therefore",
    "meanwhile", "furthermore", "moreover", "whereas", "while",
    "unless", "since", "before", "after", "until", "whenever",
    "wherever", "whether"
]

_VN_NON_INITIAL_PREV_WORDS = {
    "châu", "nam", "bắc", "đông", "tây", "nước", "tuyển", "đội", "bảng", "hạng", "nhóm",
    "serie", "như", "chú", "đúng", "vừa", "theo", "tại", "ở", "của", "về", "sang", "tới",
    "đến", "khu", "vùng", "lô", "cổng", "tòa", "nhà", "phòng", "lớp", "số", "mục", "phần",
    "cỡ", "loại", "hình", "chữ", "điểm", "góc", "mặt", "bên", "phía", "nhánh", "cánh",
    "cấp", "bậc", "đợt", "ca", "kỳ", "mùa", "giải", "vòng", "trận",
}

_VN_NUMBER_CHAIN_WORDS = {
    "từ", "đến", "tới", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm",
    "sáu", "bảy", "tám", "chín", "mười", "mươi", "linh", "lẻ", "trăm", "nghìn",
    "ngàn", "triệu", "tỷ", "tỉ", "phẩy", "chấm", "không", "ngày", "tháng", "mùng",
}

_NO_DANGLING_END_WORDS = {
    "ngày", "tháng", "năm", "phút", "giây", "giờ", "vòng", "hạng", "bảng", "mùa", "lần", "thứ",
    "mùng", "số", "của", "và", "với", "tại", "trong", "trên", "dưới", "cho", "từ", "đến", "tới",
    "khi", "để", "là", "bị", "được", "đã", "đang", "sẽ", "vẫn", "cũng", "chỉ", "các", "những",
    "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "sáu", "bảy", "tám", "chín", "mười", "mươi", "linh", "lẻ",
    "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "phẩy", "chấm", "không",
    "ngoại", "câu", "lạc", "huấn", "luyện", "đội", "thủ", "trung", "tiền", "hậu", "giám", "chủ",
    "toàn", "văn", "phán", "cầu", "dự", "hòa", "đánh", "giải", "bóng", "chiến", "phản", "kháng",
    "cựu", "chấn", "gân", "hợp", "đồng", "công", "bố", "trọng", "kết", "ngả", "bàn", "siêu",
    "manchester", "real", "ac", "a-xi", "inter", "bayern", "borussia", "newcastle", "aston",
    "crystal", "west", "nottingham", "tottenham", "bắc", "nam", "đông", "tây",
}

def _split_oversized_clause_smart(cl_str: str, chunk_len: int) -> List[str]:
    """Tách vế câu quá dài (> chunk_len) thông minh theo liên từ tiếng Việt / tiếng Anh hoặc ranh giới từ an toàn."""
    if len(cl_str) <= chunk_len:
        return [cl_str]

    def _find_best_break(conj_list):
        best = -1
        low_s = cl_str.lower()
        for conj in conj_list:
            pattern = " " + conj + " "
            idx = 0
            while True:
                pos = low_s.find(pattern, idx)
                if pos == -1:
                    break
                split_pos = pos + 1
                tail_chk = low_s[split_pos:split_pos + 10]
                if conj in ("sau", "trước") and tail_chk.startswith(("sau đó", "trước đó", "sau này", "trước đây")):
                    idx = pos + len(pattern)
                    continue
                if conj == "trước":
                    prev_word = low_s[:pos].rstrip().split()[-1] if low_s[:pos].strip() else ""
                    if prev_word in ("mùa", "năm", "tháng", "tuần", "ngày", "trận", "hiệp", "vòng", "lần", "phút", "giây"):
                        idx = pos + len(pattern)
                        continue
                if int(0.28 * chunk_len) <= split_pos <= chunk_len and (len(cl_str) - split_pos) >= 18:
                    if split_pos > best:
                        best = split_pos
                idx = pos + len(pattern)
        return best

    best_pos = _find_best_break(VIETNAMESE_CONJUNCTIONS + ENGLISH_CONJUNCTIONS)
    if best_pos == -1:
        best_pos = _find_best_break(VIETNAMESE_SECONDARY_BREAKS)

    if best_pos != -1:
        part1 = cl_str[:best_pos].strip()
        part2 = cl_str[best_pos:].strip()
        return _split_oversized_clause_smart(part1, chunk_len) + _split_oversized_clause_smart(part2, chunk_len)

    words = cl_str.split(" ")
    if len(words) > 1:
        sub_clauses = []
        idx_w = 0
        total_w = len(words)
        while idx_w < total_w:
            cur_w_chunk = []
            cur_len = 0
            while idx_w < total_w:
                w = words[idx_w]
                w_len = len(w) + (1 if cur_w_chunk else 0)
                if cur_len + w_len <= chunk_len or not cur_w_chunk:
                    if len(w) > chunk_len and not cur_w_chunk:
                        for c_i in range(0, len(w), chunk_len):
                            sub_clauses.append(w[c_i : c_i + chunk_len])
                        idx_w += 1
                        break
                    cur_w_chunk.append(w)
                    cur_len += w_len
                    idx_w += 1
                else:
                    break
            if not cur_w_chunk:
                continue
            if idx_w < total_w and len(cur_w_chunk) > 3:
                backsteps = 0
                while len(cur_w_chunk) > 3:
                    tail_clean = cur_w_chunk[-1].strip(",.;:!?\"'()").lower()
                    next_clean = words[idx_w].strip(",.;:!?\"'()").lower() if idx_w < total_w else ""
                    in_num_chain = (tail_clean in _VN_NUMBER_CHAIN_WORDS) or (
                        next_clean in ("trăm", "nghìn", "ngàn", "mươi", "linh", "lẻ", "mốt", "lăm", "tư", "phẩy", "chấm")
                    )
                    max_back = 40 if in_num_chain else 8
                    if backsteps >= max_back:
                        break
                    if tail_clean in _NO_DANGLING_END_WORDS or in_num_chain:
                        cur_w_chunk.pop()
                        idx_w -= 1
                        backsteps += 1
                    else:
                        break
            sub_clauses.append(" ".join(cur_w_chunk))
        return sub_clauses
    else:
        return [cl_str[idx : idx + chunk_len] for idx in range(0, len(cl_str), chunk_len)]

def _split_oversized_sentence(sentence: str, chunk_len: int) -> List[str]:
    """Chỉ chia nhỏ câu nếu câu đơn vượt quá chunk_len (kết hợp liên từ ngữ pháp)."""
    if len(sentence) <= chunk_len:
        return [sentence]

    clauses = []
    curr = []
    for idx, tok in enumerate(sentence):
        curr.append(tok)
        if tok in CLAUSE_PUNCTUATION:
            if tok == "," and 0 < idx < len(sentence) - 1 and sentence[idx - 1].isdigit() and sentence[idx + 1].isdigit():
                continue
            clauses.append("".join(curr))
            curr = []
    if curr:
        clauses.append("".join(curr))

    sub_clauses = []
    for cl in clauses:
        cl_str = cl.strip()
        if not cl_str:
            continue
        if len(cl_str) <= chunk_len:
            sub_clauses.append(cl_str)
        else:
            sub_clauses.extend(_split_oversized_clause_smart(cl_str, chunk_len))

    merged = []
    curr_c = ""
    for cl in sub_clauses:
        sep = " " if _needs_space(curr_c, cl) else ""
        candidate = (curr_c + sep + cl) if curr_c else cl
        if len(candidate) <= chunk_len:
            curr_c = candidate
        else:
            if curr_c:
                merged.append(curr_c)
            curr_c = cl
    if curr_c:
        merged.append(curr_c)

    min_tail = 40
    if len(merged) > 1 and len(merged[-1]) < min_tail:
        last_piece = merged[-1]
        prev_piece = merged[-2]
        sep = " " if _needs_space(prev_piece, last_piece) else ""
        if len(prev_piece) + len(sep) + len(last_piece) <= int(chunk_len * 1.15):
            merged[-2] = prev_piece + sep + last_piece
            merged.pop()

    return merged

def _guide_vietnamese_prosody(text: str) -> str:
    """
    Bảo toàn 100% dấu câu và cấu trúc từ ghép nguyên bản của kịch bản tiếng Việt.
    Tuyệt đối không tự ý chèn dấu phẩy trước từ 'lại' hay các liên từ để tránh cắt đôi động từ ghép (vd: 'đã khép lại').
    """
    return text


def chunk_text_punctuation(
    text: str,
    chunk_len: int,
    min_chunk_len: Optional[int] = None,
) -> List[str]:
    """
    Chia văn bản Tiếng Việt / Tiếng Anh theo cụm hơi tối ưu cho đọc diễn cảm (Sentence & Breath-Unit Chunking):
    - Tôn trọng tuyệt đối ranh giới xuống dòng (\n): Không bao giờ gộp hai dòng riêng biệt vào chung 1 chunk.
    - Câu quá dài (> chunk_len, mặc định ~108 ký tự Việt / ~185 ký tự Anh) được tách thông minh theo dấu phẩy
      hoặc liên từ để bảo toàn ngữ nghĩa và chống rè/vỡ alignment.
    - Các câu chốt ngắn (< 85 ký tự) nằm trên cùng dòng sẽ được gộp tự nhiên vào cụm kế trước/sau nếu tổng <= chunk_len.
    """
    if not text or not text.strip():
        return []

    text = _guide_vietnamese_prosody(text)
    short_merge_thresh = 85

    raw_lines = [ln.strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    if not raw_lines:
        return []

    all_line_chunks: List[str] = []

    for line_str in raw_lines:
        raw_sentences = _split_into_sentences(line_str)
        atomic_units = []
        for s in raw_sentences:
            if len(s) > chunk_len:
                atomic_units.extend(_split_oversized_sentence(s, chunk_len))
            else:
                atomic_units.append(s)

        line_merged: List[str] = []
        current_chunk = ""
        for unit in atomic_units:
            if not current_chunk:
                current_chunk = unit
                continue

            sep = " " if _needs_space(current_chunk, unit) else ""
            candidate = current_chunk + sep + unit
            if len(candidate) <= chunk_len and (len(current_chunk) < short_merge_thresh or len(unit) < short_merge_thresh):
                current_chunk = candidate
            else:
                line_merged.append(current_chunk)
                current_chunk = unit

        if current_chunk:
            line_merged.append(current_chunk)

        if min_chunk_len is not None and len(line_merged) > 1:
            final_line = []
            i = 0
            while i < len(line_merged):
                ch = line_merged[i]
                if len(ch) < min_chunk_len:
                    prev_ends_sent = bool(final_line and final_line[-1].rstrip()[-1:] in MAJOR_SENTENCE_PUNCTUATION)
                    cur_ends_sent = bool(ch.rstrip()[-1:] in MAJOR_SENTENCE_PUNCTUATION)
                    if (i == 0 or (prev_ends_sent and not cur_ends_sent)) and i + 1 < len(line_merged):
                        sep = " " if _needs_space(ch, line_merged[i + 1]) else ""
                        line_merged[i + 1] = ch + sep + line_merged[i + 1]
                        i += 1
                        continue
                    if final_line:
                        sep = " " if _needs_space(final_line[-1], ch) else ""
                        final_line[-1] = final_line[-1] + sep + ch
                        i += 1
                        continue
                final_line.append(ch)
                i += 1
            line_merged = final_line

        all_line_chunks.extend(c.strip() for c in line_merged if c.strip())

    return all_line_chunks

# Ghi đè namespace để toàn bộ OmniVoice sử dụng thuật toán chunking theo câu hoàn chỉnh
try:
    _ov_text_mod = sys.modules.get("omnivoice.utils.text") or importlib.import_module("omnivoice.utils.text")
    _ov_text_mod.chunk_text_punctuation = chunk_text_punctuation
except Exception:
    pass
try:
    _ov_model_mod = sys.modules.get("omnivoice.models.omnivoice") or importlib.import_module("omnivoice.models.omnivoice")
    _ov_model_mod.chunk_text_punctuation = chunk_text_punctuation
    _ov_root = sys.modules.get("omnivoice")
    _ov_models_pkg = sys.modules.get("omnivoice.models") or importlib.import_module("omnivoice.models")
    if _ov_root is not None and _ov_models_pkg is not None:
        setattr(_ov_root, "models", _ov_models_pkg)
        setattr(_ov_models_pkg, "omnivoice", _ov_model_mod)
except Exception:
    pass

try:
    if hasattr(torch.serialization, 'add_safe_globals') and VoiceClonePrompt is not None:
        torch.serialization.add_safe_globals([VoiceClonePrompt])
except Exception:
    pass

# Cross-compatibility mapping for VoiceClonePrompt across module namespaces
try:
    if "__main__" in sys.modules and VoiceClonePrompt is not None:
        sys.modules["__main__"].VoiceClonePrompt = VoiceClonePrompt
except Exception:
    pass

from concurrent.futures import ThreadPoolExecutor

NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
DEVICE = "cuda:0" if NUM_GPUS > 0 else "cpu"

def patched_estimate_target_tokens(self, text, ref_text=None, num_ref_audio_tokens=None, speed=1.0):
    if num_ref_audio_tokens is None or ref_text is None or len(ref_text) == 0:
        ref_text = "Nice to meet you."
        num_ref_audio_tokens = 25
    frame_rate = getattr(self.audio_tokenizer.config, 'frame_rate', 25.0)
    ref_duration_sec = num_ref_audio_tokens / frame_rate
    est_sec = self.duration_estimator.estimate_duration(text, ref_text, ref_duration_sec, low_threshold=None)
    if speed is not None and speed > 0 and speed != 1.0:
        est_sec = est_sec / speed
    return max(1, int(round(est_sec * frame_rate)))

def _clean_remove_silence(audio: np.ndarray, sampling_rate: int, mid_sil: int = 260, keep_mid_sil: int = 135, lead_sil: int = 70, trail_sil: int = 150) -> np.ndarray:
    """Nén các khoảng lặng quá dài (>= mid_sil ms) về đúng ~keep_mid_sil ms tổng (chia đôi cho 2 mép pydub, tránh nhân đôi)."""
    wave = _ov_numpy_to_audiosegment(audio, sampling_rate)
    if mid_sil > 0:
        per_side = max(35, keep_mid_sil // 2)
        non_silent_segs = _pydub_split_on_silence(
            wave,
            min_silence_len=mid_sil,
            silence_thresh=-50,
            keep_silence=per_side,
            seek_step=10,
        )
        if non_silent_segs:
            wave = _PydubAudioSegment.silent(duration=0)
            for seg in non_silent_segs:
                wave += seg
    wave = _ov_remove_silence_edges(wave, lead_sil, trail_sil, -50)
    return _ov_audiosegment_to_numpy(wave)

def patched_post_process_audio(self, generated_audio, postprocess_output=True, ref_rms=None, gen_config=None, **kwargs):
    do_post = gen_config.postprocess_output if gen_config is not None and hasattr(gen_config, "postprocess_output") else bool(postprocess_output)
    if do_post:
        generated_audio = _clean_remove_silence(
            generated_audio,
            self.sampling_rate,
            mid_sil=260,
            keep_mid_sil=135,
            lead_sil=70,
            trail_sil=150,
        )
    if ref_rms is not None and ref_rms < 0.1:
        generated_audio = generated_audio * ref_rms / 0.1
    elif ref_rms is None:
        peak = np.abs(generated_audio).max()
        if peak > 1e-6:
            generated_audio = generated_audio / peak * 0.5
    generated_audio = _ov_fade_and_pad_audio(
        generated_audio,
        pad_duration=0.15,
        fade_duration=0.020,
        sample_rate=self.sampling_rate,
    )
    return generated_audio

_DUR_VN_DIAC_RE = re.compile(
    r"[àáảãạăằẳẵắặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ"
    r"ÀÁẢÃẠĂẰẲẴẮẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐ]"
)
_DUR_EN_HINT_RE = re.compile(
    r"(?i)(?:[fjwz]|aa|ee|oo|ll|ss|tt|ff|rr|ck|tz|sch|sh|zh|k[aou]|"
    r"(?:[bdfklqrstvxz]|(?<!n)g)$|"
    r"(?:bl|br|cl|cr|dr|fl|fr|gl|gr|pl|pr|sc|sk|sl|sm|sn|sp|st|sw|tw|wr|"
    r"mp|nd|nt|rk|rt|rs|rb|rc|rd|rp|ld|lt|lv|ls|lm|ln|lp|lb|lk|rv|rg|rn|rm))"
)
_DUR_DIGIT_SYL = {1: 3.5, 2: 9.5, 3: 15.5, 4: 22.5}


def _calc_vn_en_syllable_weight(text: str) -> float:
    """Trọng số thời lượng theo ÂM TIẾT Tiếng Việt & tên riêng Tiếng Anh (trị dứt điểm lỗi dư khung gây hụt hơi)."""
    if not text:
        return 0.0
    total = 0.0
    for tok in re.findall(r"[0-9A-Za-zÀ-ỹ]+", text):
        if tok.isdigit():
            k = len(tok)
            total += _DUR_DIGIT_SYL.get(k, k * 5.2)
        elif _DUR_VN_DIAC_RE.search(tok):
            total += 3.0 + min(len(tok), 7) * 0.14
        elif tok.isupper() and len(tok) >= 2:
            v_g = len(re.findall(r"[aeiouy]+", tok.lower()))
            total += (min(len(tok), 5) if v_g == 0 else max(1.4, v_g + 0.4)) * 2.70
        elif len(tok) <= 4 and len(re.findall(r"[aeiouy]+", tok.lower())) == 1 and not _DUR_EN_HINT_RE.search(tok.lower()):
            total += 3.0 + len(tok) * 0.14
        else:
            core = tok.lower()
            if len(core) > 3:
                if core.endswith(("gue", "que")):
                    core = core[:-2]
                elif core.endswith("e") and not core.endswith("le") and core[-2] not in "aeiouy":
                    core = core[:-1]
            total += max(1, len(re.findall(r"[aeiouy]+", core))) * 2.65
    for ch in text:
        if ch in ",;:—–":
            total += 0.30
        elif ch in ".!?…":
            total += 0.55
    return total


def _apply_model_patches(m_inst):
    m_inst._estimate_target_tokens = patched_estimate_target_tokens.__get__(m_inst, type(m_inst))
    if hasattr(m_inst, 'estimate_num_tokens'):
        m_inst.estimate_num_tokens = patched_estimate_target_tokens.__get__(m_inst, type(m_inst))

    def _est_dur(target_text, ref_text, ref_duration, low_threshold=None, boost_strength=3):
        if ref_duration <= 0 or not ref_text:
            return 0.0
        is_vi_pair = bool(_DUR_VN_DIAC_RE.search(ref_text) or (target_text and _DUR_VN_DIAC_RE.search(target_text)))
        if is_vi_pair:
            ref_weight = _calc_vn_en_syllable_weight(ref_text)
            if ref_weight <= 0:
                return 0.0
            raw_speed = ref_weight / ref_duration
            min_sf = 12.2 if ref_duration < 5.0 else 11.2
            max_sf = 17.5 if ref_duration < 5.0 else 18.5
            speed_factor = max(min_sf, min(max_sf, raw_speed))
            target_weight = _calc_vn_en_syllable_weight(target_text)
            est_duration = target_weight / speed_factor
        else:
            ref_weight = m_inst.duration_estimator.calculate_total_weight(ref_text)
            if ref_weight == 0:
                return 0.0
            speed_factor = max(1.0, ref_weight / ref_duration)
            target_weight = m_inst.duration_estimator.calculate_total_weight(target_text)
            est_duration = target_weight / speed_factor
            if target_text and any(c.isascii() and c.isalpha() for c in target_text):
                est_duration = est_duration * 1.03

        if target_text:
            mid_sents = max(0, len(_split_into_sentences(target_text)) - 1)
            clause_cnt = sum(1 for c in target_text if c in ",;:—–")
            word_cnt = len(re.findall(r"[0-9A-Za-zÀ-ỹ]+", target_text))
            end_pad = 0.08 if word_cnt <= 6 else (0.0 if word_cnt <= 11 else 0.02)
            est_duration += (mid_sents * 0.15) + (clause_cnt * 0.03) + end_pad
        return est_duration

    m_inst.duration_estimator.estimate_duration = _est_dur
    m_inst._post_process_audio = patched_post_process_audio.__get__(m_inst, type(m_inst))
    _install_fast_iterative_patch(m_inst)
    return m_inst


def _install_fast_iterative_patch(m_inst):
    """
    Tối ưu lõi _generate_iterative (tương đương toán học 100% bản gốc):
    1. Tách riêng nhánh Cond (max_c_len) & Uncond (max_u_len ngắn hơn >2x) -> triệt tiêu >55% padding thừa & giảm một nửa Peak VRAM.
    2. Chỉ chiếu audio_heads + ép float32 trên đúng vùng token mục tiêu (cắt >60% compute & VRAM logits rác mỗi bước).
    3. Lưu đệm (cache) embedding phần Text + Giọng mẫu 1 lần trước vòng diffusion thay vì tính lại 32 lần.
    4. Vector hóa _predict_tokens_with_scoring toàn batch thay vì gọi rời B lần mỗi bước.
    """
    required_attrs = (
        "_generate_iterative",
        "_prepare_inference_inputs",
        "_prepare_embed_inputs",
        "_predict_tokens_with_scoring",
        "llm",
        "audio_heads",
        "audio_embeddings",
        "codebook_layer_offsets",
        "config",
    )
    if not all(hasattr(m_inst, a) for a in required_attrs):
        return False
    _orig_generate_iterative = m_inst._generate_iterative
    import math as _ov_math

    def _fast_generate_iterative(self, task, gen_config):
        try:
            B = task.batch_size
            if B <= 0:
                return []
            inputs_list = [
                self._prepare_inference_inputs(
                    task.texts[i],
                    task.target_lens[i],
                    task.ref_texts[i],
                    task.ref_audio_tokens[i],
                    task.langs[i],
                    task.instructs[i],
                    gen_config.denoise,
                )
                for i in range(B)
            ]
            c_lens = [inp["input_ids"].size(2) for inp in inputs_list]
            u_lens = [int(x) for x in task.target_lens]
            max_c_len = max(c_lens)
            max_u_len = max(u_lens)
            C = int(self.config.num_audio_codebook)
            V = int(self.config.audio_vocab_size)
            pad_id = int(self.config.audio_mask_id)
            dev = self.device
            use_cfg = float(gen_config.guidance_scale) != 0.0

            cond_input_ids = torch.full((B, C, max_c_len), pad_id, dtype=torch.long, device=dev)
            cond_audio_mask = torch.zeros((B, max_c_len), dtype=torch.bool, device=dev)
            cond_attention_mask = torch.zeros((B, 1, max_c_len, max_c_len), dtype=torch.bool, device=dev)
            cond_target_mask = torch.zeros((B, max_c_len), dtype=torch.bool, device=dev)
            u_target_mask = torch.zeros((B, max_u_len), dtype=torch.bool, device=dev)
            uncond_attention_mask = (
                torch.zeros((B, 1, max_u_len, max_u_len), dtype=torch.bool, device=dev)
                if use_cfg else None
            )

            for i, inp in enumerate(inputs_list):
                c_len, u_len = c_lens[i], u_lens[i]
                cond_input_ids[i, :, :c_len] = inp["input_ids"]
                cond_audio_mask[i, :c_len] = inp["audio_mask"]
                cond_attention_mask[i, :, :c_len, :c_len] = True
                if max_c_len > c_len:
                    pd_c = torch.arange(c_len, max_c_len, device=dev)
                    cond_attention_mask[i, :, pd_c, pd_c] = True
                cond_target_mask[i, c_len - u_len : c_len] = True
                u_target_mask[i, :u_len] = True
                if use_cfg:
                    uncond_attention_mask[i, :, :u_len, :u_len] = True
                    if max_u_len > u_len:
                        pd_u = torch.arange(u_len, max_u_len, device=dev)
                        uncond_attention_mask[i, :, pd_u, pd_u] = True

            cond_embeds_buf = self._prepare_embed_inputs(cond_input_ids, cond_audio_mask)
            del cond_input_ids, cond_audio_mask

            tokens = torch.full((B, C, max_u_len), pad_id, dtype=torch.long, device=dev)
            offsets = self.codebook_layer_offsets.view(1, -1, 1)

            t_lin = torch.linspace(0.0, 1.0, gen_config.num_step + 1)
            t_sh = float(gen_config.t_shift)
            timesteps = (t_sh * t_lin / (1.0 + (t_sh - 1.0) * t_lin)).tolist()
            schedules = []
            for t_len in u_lens:
                total_mask = t_len * C
                rem = total_mask
                sched = []
                for st in range(gen_config.num_step):
                    num = rem if st == gen_config.num_step - 1 else min(_ov_math.ceil(total_mask * (timesteps[st + 1] - timesteps[st])), rem)
                    sched.append(int(num))
                    rem -= int(num)
                schedules.append(sched)

            layer_ids_flat = torch.arange(C, device=dev).view(1, C)
            u_offsets = []
            _acc = 0
            for u_len in u_lens:
                u_offsets.append((_acc, _acc + u_len))
                _acc += u_len

            for step in range(gen_config.num_step):
                target_embeds = self.audio_embeddings(tokens + offsets).sum(dim=1).to(cond_embeds_buf.dtype)
                cond_embeds_buf[cond_target_mask] = target_embeds[u_target_mask]

                cond_hidden = self.llm(
                    inputs_embeds=cond_embeds_buf,
                    attention_mask=cond_attention_mask,
                    return_dict=True,
                )[0]
                c_tgt_h = cond_hidden[cond_target_mask]
                del cond_hidden
                c_logits_flat = self.audio_heads(c_tgt_h).view(-1, C, V).to(torch.float32)
                del c_tgt_h

                if use_cfg:
                    uncond_hidden = self.llm(
                        inputs_embeds=target_embeds,
                        attention_mask=uncond_attention_mask,
                        return_dict=True,
                    )[0]
                    u_tgt_h = uncond_hidden[u_target_mask]
                    del uncond_hidden
                    u_logits_flat = self.audio_heads(u_tgt_h).view(-1, C, V).to(torch.float32)
                    del u_tgt_h
                else:
                    u_logits_flat = None

                pred_flat, scores_flat = self._predict_tokens_with_scoring(
                    c_logits_flat, u_logits_flat, gen_config
                )
                del c_logits_flat, u_logits_flat

                scores_flat = scores_flat - (layer_ids_flat * gen_config.layer_penalty_factor)
                if gen_config.position_temperature > 0.0:
                    scaled_s = scores_flat / float(gen_config.position_temperature)
                    u_noise = torch.rand_like(scaled_s)
                    scores_flat = scaled_s + (-torch.log(-torch.log(u_noise + 1e-10) + 1e-10))

                for i in range(B):
                    k = schedules[i][step]
                    if k <= 0:
                        continue
                    st_o, ed_o = u_offsets[i]
                    t_len = u_lens[i]
                    sc_i = scores_flat[st_o:ed_o].transpose(0, 1).contiguous()
                    pr_i = pred_flat[st_o:ed_o].transpose(0, 1).contiguous()
                    sample_tokens = tokens[i, :, :t_len]
                    sc_i.masked_fill_(sample_tokens != pad_id, -float("inf"))
                    _, topk_idx = torch.topk(sc_i.reshape(-1), k)
                    flat_tok = sample_tokens.reshape(-1)
                    flat_tok[topk_idx] = pr_i.reshape(-1)[topk_idx]
                    tokens[i, :, :t_len] = flat_tok.view(C, t_len)

            return [tokens[i, :, : u_lens[i]] for i in range(B)]
        except Exception as _fast_err:
            if "out of memory" in str(_fast_err).lower():
                raise
            print(f"⚠️ [FastIterative Fallback] Chuyển về lõi gốc do: {_fast_err}")
            return _orig_generate_iterative(task, gen_config)

    m_inst._generate_iterative = _fast_generate_iterative.__get__(m_inst, type(m_inst))
    return True

# Mở rộng whitelist instruct của OmniVoice runtime để hỗ trợ đầy đủ tag vùng miền Tiếng Việt của G-OmniVoice
_G_OMNI_EXTRA_INSTRUCTS = {
    "northern vietnamese accent",
    "central vietnamese accent",
    "southern vietnamese accent",
    "medium pitch",
}
try:
    _ov_vd_mod = importlib.import_module("omnivoice.utils.voice_design")
    _ov_vd_mod._INSTRUCT_ALL_VALID.update(_G_OMNI_EXTRA_INSTRUCTS)
    _ov_vd_mod._INSTRUCT_VALID_EN = frozenset(_ov_vd_mod._INSTRUCT_VALID_EN | _G_OMNI_EXTRA_INSTRUCTS)
    if hasattr(_ov_model_mod, "_INSTRUCT_ALL_VALID"):
        _ov_model_mod._INSTRUCT_ALL_VALID.update(_G_OMNI_EXTRA_INSTRUCTS)
    if hasattr(_ov_model_mod, "_INSTRUCT_VALID_EN"):
        _ov_model_mod._INSTRUCT_VALID_EN = frozenset(_ov_model_mod._INSTRUCT_VALID_EN | _G_OMNI_EXTRA_INSTRUCTS)
except Exception:
    pass

# Xác thực Hugging Face Access Token cho G-OmniVoice (Gated Repo: g-group-ai-lab/g-omnivoice)
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient as _KaggleSecrets
        HF_TOKEN = (_KaggleSecrets().get_secret("HF_TOKEN") or "").strip()
    except Exception:
        pass
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    try:
        from huggingface_hub import login as _hf_login
        _hf_login(token=HF_TOKEN, add_to_git_credential=False)
        print("🔑 Đã xác thực Hugging Face Token thành công cho G-OmniVoice.")
    except Exception as _hf_err:
        print(f"⚠️ Cảnh báo đăng nhập Hugging Face: {_hf_err}")
else:
    print("⚠️ Chưa có HF_TOKEN. Model g-group-ai-lab/g-omnivoice là gated repo — hãy dán token vào Settings của App hoặc Kaggle Secrets.")

MODEL_REPO_ID = "g-group-ai-lab/g-omnivoice"
if NUM_GPUS > 0:
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass
print(f"--> Phát hiện {NUM_GPUS} GPU trên hệ thống Kaggle.")
print(f"--> [GPU 0] Đang nạp model G-OmniVoice Tiếng Việt Core + Tiếng Anh ({MODEL_REPO_ID}) vào {DEVICE} ({torch.cuda.get_device_name(0) if NUM_GPUS > 0 else 'CPU'})...")
try:
    _load_kw0 = dict(
        device_map=DEVICE,
        dtype=torch.float16 if NUM_GPUS > 0 else torch.float32,
        load_asr=True,
    )
    try:
        model_0 = OmniVoice.from_pretrained(MODEL_REPO_ID, attn_implementation="sdpa", **_load_kw0)
    except TypeError:
        model_0 = OmniVoice.from_pretrained(MODEL_REPO_ID, **_load_kw0)
except Exception as _load_err:
    if any(k in str(_load_err).lower() for k in ("401", "403", "gated", "unauthorized", "access")):
        print("❌ LỖI QUYỀN TRUY CẬP GATED REPO: Hãy đăng nhập Hugging Face bằng tài khoản sở hữu HF_TOKEN và bấm 'Agree and access repository' tại: https://huggingface.co/g-group-ai-lab/g-omnivoice")
    raise
_apply_model_patches(model_0)
model = model_0
MODELS = [model_0]

if NUM_GPUS >= 2:
    print(f"--> [GPU 1] Đang nạp model G-OmniVoice song song thứ 2 vào cuda:1 ({torch.cuda.get_device_name(1)})...")
    _load_kw1 = dict(device_map="cuda:1", dtype=torch.float16, load_asr=False)
    try:
        model_1 = OmniVoice.from_pretrained(MODEL_REPO_ID, attn_implementation="sdpa", **_load_kw1)
    except TypeError:
        model_1 = OmniVoice.from_pretrained(MODEL_REPO_ID, **_load_kw1)
    _apply_model_patches(model_1)
    MODELS.append(model_1)
    print("--> 🚀 ĐÃ KÍCH HOẠT CHẾ ĐỘ KAGGLE DUAL-GPU G-OMNIVOICE (2x Tesla T4 Song Song + Fast-Iterative Split-CFG)!")
else:
    print("--> Model G-OmniVoice (Tiếng Việt Core + Tiếng Anh + Fast-Iterative Split-CFG) đã sẵn sàng trên GPU!")

# ==============================================================================
# BƯỚC 3: Xây dựng API Server với FastAPI & Async Task Queue
# ==============================================================================
import nest_asyncio
import uvicorn
import threading
import subprocess
import re
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List

SERVER_BUILD_VERSION = "2026.12.23-gomnivoice-vn-en-v15"
app = FastAPI(title="G-OmniVoice Studio (VN · EN) Kaggle Server")

class SynthesisRequest(BaseModel):
    text: str
    voice_clone_prompt_base64: Optional[str] = ""
    speed: Optional[float] = 1.0
    num_step: Optional[int] = 32
    guidance_scale: Optional[float] = 2.0
    language: Optional[str] = None
    instruct: Optional[str] = None
    duration: Optional[float] = None
    t_shift: Optional[float] = 0.1
    layer_penalty_factor: Optional[float] = 5.0
    class_temperature: Optional[float] = 0.0
    position_temperature: Optional[float] = 1.5
    denoise: Optional[bool] = True
    fast_transfer: Optional[bool] = True
    auto_qa: Optional[bool] = True
    supports_binary_stream: Optional[bool] = True
    sentence_pause: Optional[float] = 0.12
    paragraph_pause: Optional[float] = 0.38
    clause_pause: Optional[float] = 0.02

class SmartPrepareVoiceRequest(BaseModel):
    ref_audio_base64: str
    ref_audio_ext: Optional[str] = "wav"
    ref_text: Optional[str] = ""
    auto_transcribe: Optional[bool] = True
    smart_trim: Optional[bool] = True
    smart_trim_head: Optional[bool] = True
    smart_trim_tail: Optional[bool] = True
    normalize_rms: Optional[bool] = True
    studio_mastering: Optional[bool] = True
    separate_vocals: Optional[bool] = True

class CreateVoiceRequest(BaseModel):
    ref_audio_base64: str
    ref_audio_ext: Optional[str] = "wav"
    ref_text: Optional[str] = ""
    voice_name: Optional[str] = "voice"
    smart_trim: Optional[bool] = True
    smart_trim_head: Optional[bool] = True
    smart_trim_tail: Optional[bool] = True
    normalize_rms: Optional[bool] = True
    studio_mastering: Optional[bool] = True
    separate_vocals: Optional[bool] = True

class SrtBlock(BaseModel):
    text: str
    start: float
    end: float

class SrtBatchRequest(BaseModel):
    blocks: List[SrtBlock]
    voice_clone_prompt_base64: Optional[str] = ""
    speed: Optional[float] = 1.0
    language: Optional[str] = None
    instruct: Optional[str] = None
    num_step: Optional[int] = 32
    guidance_scale: Optional[float] = 2.0
    t_shift: Optional[float] = 0.1
    layer_penalty_factor: Optional[float] = 5.0
    class_temperature: Optional[float] = 0.0
    position_temperature: Optional[float] = 5.0
    denoise: Optional[bool] = True
    fast_transfer: Optional[bool] = True

class StudioBatchItem(BaseModel):
    text: str
    voice_key: str
    speed: Optional[float] = 1.0
    instruct: Optional[str] = None

class StudioBatchRequest(BaseModel):
    items: List[StudioBatchItem]
    voices_base64: dict
    language: Optional[str] = None
    num_step: Optional[int] = 26
    guidance_scale: Optional[float] = 2.0
    t_shift: Optional[float] = 0.1
    layer_penalty_factor: Optional[float] = 5.0
    class_temperature: Optional[float] = 0.0
    position_temperature: Optional[float] = 1.5
    denoise: Optional[bool] = True
    fast_transfer: Optional[bool] = True
    auto_qa: Optional[bool] = True

AUDIO_STORAGE_DIR = "/tmp/omnivoice_audio_tasks"
os.makedirs(AUDIO_STORAGE_DIR, exist_ok=True)

TASKS = {}
TASKS_LOCK = threading.Lock()
GPU_LOCKS = [threading.Lock() for _ in range(max(1, len(MODELS)))]

def _clone_prompt_to_device(prompt_obj, target_device):
    if prompt_obj is None:
        return None
    try:
        tokens = prompt_obj.ref_audio_tokens
        if tokens is not None and str(tokens.device) != str(target_device):
            tokens = tokens.to(target_device)
        return VoiceClonePrompt(
            ref_audio_tokens=tokens,
            ref_text=prompt_obj.ref_text,
            ref_rms=prompt_obj.ref_rms,
        )
    except Exception:
        return prompt_obj

VALID_INSTRUCT_TAGS = {
    'northern vietnamese accent', 'central vietnamese accent', 'southern vietnamese accent',
    'american accent', 'british accent', 'australian accent', 'canadian accent',
    'child', 'teenager', 'young adult', 'middle-aged', 'elderly',
    'female', 'male',
    'very low pitch', 'low pitch', 'medium pitch', 'moderate pitch', 'high pitch', 'very high pitch',
    'whisper',
}

TAG_ALIASES = {
    "laugh": "[laughter]",
    "chuckle": "[laughter]",
    "snicker": "[laughter]",
    "cuoi": "[laughter]",
    "sigh": "[sigh]",
    "tho-dai": "[sigh]",
    "breath": "[sigh]",
    "confirmation-en": "[confirmation-en]",
    "xac-nhan": "[confirmation-en]",
    "uh-huh": "[confirmation-en]",
    "yeah": "[confirmation-en]",
    "question-en": "[question-en]",
    "question-ah": "[question-ah]",
    "question-oh": "[question-oh]",
    "question-ei": "[question-ei]",
    "question-yi": "[question-yi]",
    "hoi": "[question-ah]",
    "surprise-ah": "[surprise-ah]",
    "gasp": "[surprise-ah]",
    "surprise-oh": "[surprise-oh]",
    "surprise-wa": "[surprise-wa]",
    "wow": "[surprise-wa]",
    "surprise-yo": "[surprise-yo]",
    "yo": "[surprise-yo]",
    "dissatisfaction-hnn": "[dissatisfaction-hnn]",
    "displeasure": "[dissatisfaction-hnn]",
    "humph": "[dissatisfaction-hnn]",
    "ham-huc": "[dissatisfaction-hnn]",
}

_ALIAS_PATTERN = re.compile(r"\[([a-zA-Z0-9_\-]+)\]", re.IGNORECASE)
_PAUSE_PATTERN = re.compile(r"\[pause(?::([0-9.]+)s?)?\]", re.IGNORECASE)

def _normalize_script_tags(text: str) -> str:
    if not text or "[" not in text:
        return text
    def _sub(m: re.Match) -> str:
        full = m.group(0)
        inner = m.group(1).lower()
        if inner.startswith("pause"):
            return full
        return TAG_ALIASES.get(inner, full)
    return _ALIAS_PATTERN.sub(_sub, text)

def _sanitize_instruct(instruct_str: Optional[str]) -> Optional[str]:
    if not instruct_str or not isinstance(instruct_str, str):
        return None
    items = [x.strip().lower() for x in re.split(r'[,，]', instruct_str) if x.strip()]
    valid_items = [x for x in items if x in VALID_INSTRUCT_TAGS]
    if valid_items:
        return ", ".join(valid_items)
    return None

def _clean_lead_in_audio(
    audio: np.ndarray,
    sr: int,
    pre_buffer_s: float = 0.060,
    fade_in_s: float = 0.005,
    speech_rms_thresh: float = 0.008,
) -> np.ndarray:
    """
    Cắt bỏ khoảng lặng thừa trước câu và áp dụng micro fade-in chống click.
    Khử sạch tiếng hít thở/lấy hơi (pre-speech inhalation puff) trước câu.
    BẢO TỒN 100% TỪ ĐẦU TIÊN: Tuyệt đối không xóa bỏ block phát âm thật để tránh nuốt từ tiếng Việt lẫn tiếng Anh.
    """
    if audio is None or audio.size == 0:
        return audio

    if audio.ndim > 1:
        mono = np.mean(np.abs(audio), axis=0)
    else:
        mono = np.abs(audio)

    frame_len = int(0.020 * sr)
    hop_len = int(0.010 * sr)
    n_frames = (len(mono) - frame_len) // hop_len

    max_search_frames = min(n_frames, int(4.0 * sr / hop_len))
    if max_search_frames <= 0:
        return audio

    energies = np.array([
        np.sqrt(np.mean(mono[i * hop_len : i * hop_len + frame_len] ** 2))
        for i in range(max_search_frames)
    ])

    is_active = energies > speech_rms_thresh

    # Nhóm thành các khối âm thanh hoạt động liên tục
    raw_blocks = []
    in_block = False
    start_f = 0
    for f in range(len(is_active)):
        if is_active[f] and not in_block:
            in_block = True
            start_f = f
        elif not is_active[f] and in_block:
            in_block = False
            raw_blocks.append((start_f, f - 1))
    if in_block:
        raw_blocks.append((start_f, len(is_active) - 1))

    if not raw_blocks:
        return audio

    # Hợp nhất các khoảng ngắt siêu nhỏ giữa các âm tiết liên tiếp (< 60ms)
    merge_gap_frames = int(0.060 * sr / hop_len)
    blocks = []
    for b in raw_blocks:
        if not blocks:
            blocks.append(b)
        else:
            prev_s, prev_e = blocks[-1]
            if b[0] - prev_e - 1 <= merge_gap_frames:
                blocks[-1] = (prev_s, b[1])
            else:
                blocks.append(b)

    # Loại bỏ tiếng hít thở mở đầu (inhalation transient / breath puff):
    # Đặc tính tiếng thở AI: Năng lượng rất yếu (peak RMS < 0.040), ngắn (<= 280ms),
    # và theo sau là một khoảng lặng kéo dài (gap >= 120ms) trước khi vào giọng nói thật.
    speech_start_frame = None
    b_idx = 0
    while b_idx < len(blocks):
        s, e = blocks[b_idx]
        dur = (e - s + 1) * (hop_len / sr)
        peak_e = np.max(energies[s : e + 1])

        if b_idx + 1 < len(blocks):
            next_s = blocks[b_idx + 1][0]
            gap = (next_s - e - 1) * (hop_len / sr)
            if peak_e < 0.015 and dur <= 0.14 and gap >= 0.22:
                b_idx += 1
                continue
        speech_start_frame = s
        break

    if speech_start_frame is None:
        speech_start_frame = blocks[-1][0]

    speech_start_sample = speech_start_frame * hop_len
    buffer_samples = int(pre_buffer_s * sr)
    cut_idx = max(0, speech_start_sample - buffer_samples)

    if cut_idx > 0:
        if audio.ndim == 1:
            trimmed = audio[cut_idx:].copy()
        else:
            trimmed = audio[:, cut_idx:].copy()
    else:
        trimmed = audio.copy()

    fade_len = min(int(fade_in_s * sr), trimmed.shape[-1])
    if fade_len > 0:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        trimmed[..., :fade_len] *= ramp

    # Nếu câu bắt đầu sát 0.00s (< 35ms), chèn đệm im lặng mượt 35ms để không bị gắt/cụt đầu trên CapCut
    min_lead_samples = int(min(pre_buffer_s, 0.035) * sr)
    remaining_lead = speech_start_sample - cut_idx
    if remaining_lead < min_lead_samples:
        pad_n = min_lead_samples - remaining_lead
        if trimmed.ndim == 1:
            trimmed = np.concatenate([np.zeros(pad_n, dtype=trimmed.dtype), trimmed])
        else:
            trimmed = np.concatenate([np.zeros((trimmed.shape[0], pad_n), dtype=trimmed.dtype), trimmed], axis=-1)

    return trimmed


def _clean_trailing_audio(
    audio: np.ndarray,
    sr: int,
    post_buffer_s: float = 0.220,
    fade_out_s: float = 0.025,
    speech_rms_thresh: float = 0.0025,
) -> np.ndarray:
    """
    Cắt bỏ khoảng lặng thừa quá dài sau câu, giữ đệm âm cuối tự nhiên (post_buffer_s) và micro fade-out chống click.
    BẢO TỒN 100% TỪ CUỐI CÂU & THANH TRẦM TIẾNG VIỆT (huyền/nặng): Tuyệt đối không xóa bỏ bất kỳ âm tiết hay phụ âm cuối nào.
    Đảm bảo luôn có khoảng lặng nhẹ tự nhiên ở cuối file trước khi kết thúc.
    """
    if audio is None or audio.size == 0:
        return audio

    if audio.ndim > 1:
        mono = np.mean(np.abs(audio), axis=0)
    else:
        mono = np.abs(audio)

    frame_len = int(0.020 * sr)
    hop_len = int(0.010 * sr)
    n_frames = (len(mono) - frame_len) // hop_len

    if n_frames <= 0:
        return audio

    energies = np.array([
        np.sqrt(np.mean(mono[i * hop_len : i * hop_len + frame_len] ** 2))
        for i in range(n_frames)
    ])

    is_active = energies > speech_rms_thresh
    active_indices = np.where(is_active)[0]
    if active_indices.size == 0:
        return audio

    speech_end_frame = int(active_indices[-1])
    speech_end_sample = min(len(mono), (speech_end_frame + 1) * hop_len + frame_len)

    # Giữ lại 115ms độ ngân âm cuối tiếng Việt sau ngưỡng RMS 0.0025, chỉ vuốt fade-out ở đuôi ngân
    natural_decay_samples = int(0.115 * sr)
    keep_end_idx = min(len(mono), speech_end_sample + natural_decay_samples)

    if audio.ndim == 1:
        trimmed = audio[:keep_end_idx].copy()
    else:
        trimmed = audio[:, :keep_end_idx].copy()

    # Chỉ áp dụng fade-out trên phần đuôi ngân sau speech_end_sample (tuyệt đối không chạm vào từ cuối)
    tail_len = trimmed.shape[-1] - speech_end_sample
    fade_len = min(int(fade_out_s * sr), max(0, tail_len))
    if fade_len > 0:
        ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        trimmed[..., -fade_len:] *= ramp

    # Đảm bảo luôn có đủ khoảng lặng nhẹ tự nhiên (post_buffer_s) ở cuối file trước khi kết thúc
    target_total_len = speech_end_sample + int(post_buffer_s * sr)
    if trimmed.shape[-1] < target_total_len:
        pad_needed = target_total_len - trimmed.shape[-1]
        if trimmed.ndim == 1:
            pad_zeros = np.zeros(pad_needed, dtype=trimmed.dtype)
            trimmed = np.concatenate([trimmed, pad_zeros], axis=0)
        else:
            pad_zeros = np.zeros((trimmed.shape[0], pad_needed), dtype=trimmed.dtype)
            trimmed = np.concatenate([trimmed, pad_zeros], axis=-1)

    return trimmed


# ==============================================================================
# AUTO-QA 2-LAYER QUALITY GATE (SILENCE GLITCH + WHISPER ASR WORD VERIFIER)
# ==============================================================================
import unicodedata as _qa_unicodedata
from difflib import SequenceMatcher as _QA_SeqMatcher

_QA_VN_DIACRITIC_RE = re.compile(
    r"[àáảãạăằẳẵắặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]"
)
_QA_VN_NUM_WORDS = {
    "không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm",
    "sáu", "bảy", "tám", "chín", "mười", "mươi", "linh", "trăm", "nghìn", "ngàn", "phẩy",
}
_QA_KEY_PROPER_TERMS = {
    "arsenal", "tottenham", "manchester", "united", "city", "liverpool", "chelsea",
    "barcelona", "madrid", "bayern", "munich", "dortmund", "leverkusen", "leipzig", "lipezig",
    "milan", "napoli", "juventus", "inter", "everton", "brentford", "newcastle",
    "sunderland", "brighton", "fulham", "wolverhampton", "nottingham", "atletico",
    "sevilla", "valencia", "villarreal", "benfica", "porto", "ajax", "lazio",
    "atalanta", "roma", "fiorentina", "celtic", "monaco", "lyon", "london", "paris",
    "euro", "champions", "premier", "bundesliga", "serie", "liga", "emirates",
    "etihad", "anfield", "wembley", "bernabeu", "stamford", "trafford", "maradona",
    "gtech", "derby",
}
_QA_PROPER_ALIASES = {
    "arsenal": ("arsenal", "asenan", "acenal", "axenan", "arxenal"),
    "etihad": ("etihad", "ê ti hát", "e ti hat", "etihat", "e ti hát", "ê ti hat"),
    "everton": ("everton", "e vơ tơn", "evoton", "e vo ton", "evertơn", "e vơ tân"),
    "manchester": ("manchester", "man chet tơ", "man che x tơ", "manches tơ"),
    "liverpool": ("liverpool", "li vơ pun", "liverpun", "li vo pun"),
    "chelsea": ("chelsea", "chen xi", "chelsi", "chel si"),
    "newcastle": ("newcastle", "niu cat xo", "niu cas tồ", "new casto"),
    "emirates": ("emirates", "e mi ret", "emirates"),
    "anfield": ("anfield", "an phiu", "an fiu"),
    "wembley": ("wembley", "uem bli", "wem bli"),
    "bernabeu": ("bernabeu", "bec na beu", "bernabeo"),
    "stamford": ("stamford", "xtam phot", "stam phot"),
    "premier": ("premier", "pre mia", "prơ mia"),
    "champions": ("champions", "cham pi on", "chăm pi ôn"),
    "brentford": ("brentford", "brandfort", "brenford", "brenfort"),
    "sunderland": ("sunderland", "sanderlund", "sanderland"),
    "madrid": ("madrid", "madrit", "madid", "madit"),
    "euro": ("euro", "ơ rô", "ơ-rô", "ơro"),
    "london": ("london", "lân đơn", "lần đơn", "luân đôn"),
    "bayern": ("bayern", "bayen", "ba yen"),
    "dortmund": ("dortmund", "dotmund", "dortmun", "docmun"),
    "milan": ("milan", "mi lan"),
    "tottenham": ("tottenham", "totenham", "tottnum", "totnum", "totnem", "tót ten ham", "tót nâm"),
    "tottnum": ("tottenham", "totenham", "tottnum", "totnum", "totnem", "tót ten ham", "tót nâm"),
    "gtech": ("gtech", "g-tech", "g tech", "gi tech", "ghi tech", "ghitech", "gitec", "gitek", "chi tech", "di tech"),
    "derby": ("derby", "darby", "daby", "dabi", "dac bi", "dacbi", "dap bi", "dapbi", "dep bi", "depbi", "đơ bi", "đơ-bi", "đáp bi", "đép bi"),
    "darby": ("derby", "darby", "daby", "dabi", "dac bi", "dacbi", "dap bi", "dapbi", "dep bi", "depbi", "đơ bi", "đơ-bi", "đáp bi", "đép bi"),
    "leipzig": ("leipzig", "lipezig", "laipzig", "laipzich", "lép xích", "lai xích", "laip xích"),
    "lipezig": ("leipzig", "lipezig", "laipzig", "laipzich", "lép xích", "lai xích", "laip xích"),
}
_QA_DRAW_SCORE_MAP = {
    "không": ("không", "0"),
    "một": ("một", "1"),
    "hai": ("hai", "2"),
    "ba": ("ba", "3"),
    "bốn": ("bốn", "4"),
    "năm": ("năm", "5"),
}

def _qa_strip_accents(s: str) -> str:
    decomposed = _qa_unicodedata.normalize("NFKD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if _qa_unicodedata.category(ch) != "Mn")

def _qa_detect_silence_glitches(audio: np.ndarray, sr: int, text: str, min_gap_s: float = 0.33) -> dict:
    if audio is None or audio.size == 0 or sr <= 0:
        return {"passed": False, "gap_count": 0, "max_gap": 0.0, "allowed_gaps": 0, "penalty": 0.50, "reason": "empty_audio"}
    mono = np.mean(audio, axis=0) if audio.ndim > 1 else audio
    mono = np.asarray(mono, dtype=np.float32)
    hop = max(1, int(0.010 * sr))
    flen = max(1, int(0.020 * sr))
    n_frames = (len(mono) - flen) // hop
    if n_frames <= 20:
        return {"passed": True, "gap_count": 0, "max_gap": 0.0, "allowed_gaps": 1, "penalty": 0.0, "reason": ""}
    rms = np.array([np.sqrt(np.mean(mono[i * hop : i * hop + flen] ** 2)) for i in range(n_frames)], dtype=np.float32)
    p95 = float(np.percentile(rms, 95))
    thresh = max(0.008, p95 * 0.10)
    is_sil = rms < thresh
    lead_cut = min(n_frames - 1, int(0.050 * sr / hop))
    trail_cut = max(lead_cut + 1, n_frames - int(0.150 * sr / hop))
    active_idx = np.where(~is_sil)[0]
    if active_idx.size < 5:
        return {"passed": False, "gap_count": 0, "max_gap": 0.0, "allowed_gaps": 0, "penalty": 0.50, "reason": "mostly_silent"}
    span_start = max(lead_cut, int(active_idx[0]))
    span_end = min(trail_cut, int(active_idx[-1]))
    gaps, micro_gaps = [], []
    st = None
    for i in range(span_start, span_end + 1):
        if is_sil[i] and st is None:
            st = i
        elif not is_sil[i] and st is not None:
            gd = (i - st) * 0.010
            if gd >= 0.17:
                micro_gaps.append(round(gd, 3))
            if gd >= min_gap_s:
                gaps.append(round(gd, 3))
            st = None
    clean_t = (text or "").strip()
    sent_parts = [p.strip() for p in re.split(r"[.!?…。！？]+(?=\s+|$)", clean_t) if p.strip()]
    mid_sents = max(0, len(sent_parts) - 1)
    clause_cnt = sum(1 for c in clean_t if c in ",;:—–、，；：")
    allowed_gaps = clause_cnt + mid_sents + 1
    max_gap = max(gaps) if gaps else (max(micro_gaps) if micro_gaps else 0.0)
    gap_count = len(gaps)
    micro_count = len(micro_gaps)
    passed, reason, penalty = True, "", 0.0
    if gap_count > allowed_gaps:
        passed = False
        reason = f"excess_internal_pauses({gap_count}>{allowed_gaps})"
        penalty = min(0.45, 0.16 * (gap_count - allowed_gaps))
    elif mid_sents == 0 and clause_cnt == 0 and max_gap >= 0.30:
        passed = False
        reason = f"mid_phrase_pause_no_comma({max_gap:.2f}s)"
        penalty = min(0.42, 0.22 + (max_gap - 0.30))
    elif mid_sents == 0 and clause_cnt == 0 and micro_count >= 3:
        passed = False
        reason = f"choppy_micro_pauses({micro_count})"
        penalty = min(0.35, 0.12 * (micro_count - 1))
    elif mid_sents == 0 and max_gap >= 0.44:
        passed = False
        reason = f"hard_stop_in_sentence({max_gap:.2f}s)"
        penalty = min(0.42, 0.22 + (max_gap - 0.44))
    return {"passed": passed, "gap_count": gap_count, "micro_gap_count": micro_count, "max_gap": max_gap, "allowed_gaps": allowed_gaps, "penalty": round(penalty, 4), "reason": reason}

def _qa_score_asr(expected_text: str, asr_text: str) -> dict:
    exp_clean = (expected_text or "").strip()
    asr_clean = (asr_text or "").strip()
    if not exp_clean:
        return {"passed": True, "score": 1.0, "vn_recall": 1.0, "reasons": []}
    if not asr_clean:
        return {"passed": False, "score": 0.0, "vn_recall": 0.0, "reasons": ["empty_asr"]}
    exp_tokens = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", exp_clean.lower())
    asr_tokens = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", asr_clean.lower())
    exp_lower, asr_lower = exp_clean.lower(), asr_clean.lower()
    reasons, penalty = [], 0.0
    exp_consec = {exp_tokens[i] for i in range(1, len(exp_tokens)) if exp_tokens[i] == exp_tokens[i - 1]}
    exp_consec_plain = {
        _qa_strip_accents(exp_tokens[i]).replace("s", "x")
        for i in range(1, len(exp_tokens))
        if _qa_strip_accents(exp_tokens[i]) == _qa_strip_accents(exp_tokens[i - 1])
    }
    stutters = [
        asr_tokens[i]
        for i in range(1, len(asr_tokens))
        if len(asr_tokens[i]) >= 2
        and asr_tokens[i] == asr_tokens[i - 1]
        and asr_tokens[i] not in exp_consec
        and _qa_strip_accents(asr_tokens[i]).replace("s", "x") not in exp_consec_plain
        and not asr_tokens[i].isdigit()
    ]
    if stutters:
        reasons.append(f"stutter_repeat({','.join(stutters[:2])})")
        penalty += 0.38
    else:
        # Bắt lỗi lặp âm đầu gần giống không có trong kịch bản (vd: 'quả bỏ bom' khi kịch bản chỉ có 'quả bom')
        exp_token_set = set(exp_tokens)
        exp_plain_set = {_qa_strip_accents(w) for w in exp_tokens}
        for i in range(1, len(asr_tokens)):
            w_prev, w_cur = asr_tokens[i - 1], asr_tokens[i]
            p_prev, p_cur = _qa_strip_accents(w_prev), _qa_strip_accents(w_cur)
            if (
                2 <= len(p_prev) <= 4
                and len(p_cur) >= 2
                and p_prev[0] == p_cur[0]
                and p_prev[:2] == p_cur[:2]
                and w_prev not in exp_token_set
                and p_prev not in exp_plain_set
                and (w_cur in exp_token_set or p_cur in exp_plain_set)
            ):
                reasons.append(f"near_stutter({w_prev}_{w_cur})")
                penalty += 0.36
                break
    if re.search(r"\bphẩy\b", exp_lower) and not re.search(r"\bphẩy\b|\d+[.,]\d+", asr_lower):
        reasons.append("missing_decimal_phay")
        penalty += 0.35
    exp_no_pct = re.sub(r"\bphần\s+trăm\b", "", exp_lower)
    exp_tram_cnt = len(re.findall(r"\btrăm\b", exp_no_pct))
    if exp_tram_cnt > 0:
        has_split_year_glitch = bool(re.search(r"\b20\d0\s*[-–]\s*\d{2}\b", asr_lower)) and (
            "hai nghìn không trăm" in exp_no_pct
        )
        asr_no_pct = re.sub(r"\bphần\s+trăm\b", "", asr_lower)
        asr_hun_cnt = len(re.findall(r"\btrăm\b", asr_no_pct)) + len(re.findall(r"\b\d{3,}\b", asr_no_pct))
        if has_split_year_glitch or asr_hun_cnt < exp_tram_cnt:
            reasons.append("missing_hundred_tram")
            penalty += 0.30
    if "hai nghìn không trăm hai mươi" in exp_lower:
        if re.search(r"\b200\d\b", asr_lower) and not re.search(r"\b202\d\b", asr_lower):
            reasons.append("garbled_year(202x)")
            penalty += 0.34
    if "một nghìn chín trăm" in exp_lower and "một nghìn không trăm" not in exp_lower:
        if re.search(r"\b10\d{2}\b", asr_lower):
            reasons.append("garbled_year(19xx)")
            penalty += 0.34
    for m_draw in re.finditer(r"\b(không|một|hai|ba|bốn|năm)\s+đều\b", exp_lower):
        num_w = m_draw.group(1)
        valid_nums = _QA_DRAW_SCORE_MAP.get(num_w, (num_w,))
        num_alt = "|".join(re.escape(v) for v in valid_nums)
        d_digit = valid_nums[-1]
        draw_pat = rf"(?:(?:^|\W)(?:{num_alt})(?:\s*[,.\-]?\s*)(?:đều|điều|đếu)|(?<!\d){re.escape(d_digit)}\s*[-–:]\s*{re.escape(d_digit)}(?!\d))"
        if not re.search(draw_pat, asr_lower):
            reasons.append(f"garbled_score({num_w}_đều)")
            penalty += 0.34
            break
    asr_plain_tokens = [_qa_strip_accents(w) for w in asr_tokens]
    asr_plain_joined = " ".join(asr_plain_tokens)
    asr_plain_bigrams = [f"{asr_plain_tokens[i]} {asr_plain_tokens[i + 1]}" for i in range(len(asr_plain_tokens) - 1)]
    asr_candidates = asr_plain_tokens + asr_plain_bigrams
    garbled_terms, seen_terms = [], set()
    for tok in exp_tokens:
        if tok in _QA_KEY_PROPER_TERMS and tok not in seen_terms:
            seen_terms.add(tok)
            aliases = _QA_PROPER_ALIASES.get(tok, (tok,))
            matched = any(_qa_strip_accents(al.lower()) in asr_plain_joined for al in aliases)
            if not matched and asr_candidates:
                best_sim = max(_QA_SeqMatcher(None, tok, cand.replace(" ", "")).ratio() for cand in asr_candidates)
                if best_sim >= 0.74:
                    matched = True
            if not matched:
                garbled_terms.append(tok)
    if ("a-xi milan" in exp_lower or "ac milan" in exp_lower) and re.search(r"\bcc\s+milan\b", asr_lower):
        garbled_terms.append("ac_milan")
    if garbled_terms:
        reasons.append(f"garbled_name({','.join(garbled_terms[:2])})")
        penalty += min(0.42, 0.30 + 0.10 * (len(garbled_terms) - 1))
    core_vn = [w for w in exp_tokens if len(w) >= 2 and w not in _QA_VN_NUM_WORDS and not w.isdigit() and _QA_VN_DIACRITIC_RE.search(w)]
    vn_recall = 1.0
    if len(core_vn) >= 4:
        asr_set = set(asr_tokens)
        asr_plain_set = {_qa_strip_accents(w) for w in asr_tokens}
        hits = sum(1.0 if w in asr_set else (0.75 if _qa_strip_accents(w) in asr_plain_set else 0.0) for w in core_vn)
        vn_recall = hits / float(len(core_vn))
        if vn_recall < 0.78:
            reasons.append(f"low_vn_recall({vn_recall:.2f})")
            penalty += min(0.45, (0.78 - vn_recall) * 1.4 + 0.15)
    return {"passed": len(reasons) == 0, "score": max(0.0, round(1.0 - penalty, 4)), "vn_recall": round(vn_recall, 4), "reasons": reasons}

def _qa_transcribe_clip(audio: np.ndarray, sr: int, is_vi: bool) -> Optional[str]:
    asr_pipe = getattr(model, "_asr_pipe", None)
    if asr_pipe is None:
        return None
    try:
        arr = np.squeeze(audio)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=0)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size < int(0.25 * sr):
            return None
        inp = {"array": arr, "sampling_rate": sr}
        with GPU_LOCKS[0]:
            if is_vi:
                try:
                    out = asr_pipe(inp, generate_kwargs={"language": "vietnamese"})
                except TypeError:
                    out = asr_pipe(inp)
            else:
                out = asr_pipe(inp)
        return str((out or {}).get("text", "")).strip()
    except Exception:
        return None

def _qa_transcribe_batch(audios: list, sr: int, is_vi_flags: list, texts: list) -> list:
    """Chạy Whisper ASR theo GPU Batch (nhanh gấp 3-4x và triệt tiêu cảnh báo sequential pipeline)."""
    n = len(audios)
    results = [None] * n
    asr_pipe = getattr(model, "_asr_pipe", None)
    if asr_pipe is None or n == 0:
        return results
    vi_indices = []
    vi_inputs = []
    for idx in range(n):
        if not is_vi_flags[idx] or len((texts[idx] or "").strip()) < 12:
            continue
        aud = audios[idx]
        if aud is None:
            continue
        arr = np.squeeze(aud)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=0)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size < int(0.25 * sr):
            continue
        vi_indices.append(idx)
        vi_inputs.append({"array": arr, "sampling_rate": sr})
    if not vi_inputs:
        return results
    try:
        from torch.utils.data import Dataset as _TorchDataset

        class _AsrMemDataset(_TorchDataset):
            def __init__(self, items):
                self._items = items
            def __len__(self):
                return len(self._items)
            def __getitem__(self, idx):
                return self._items[idx]

        ds = _AsrMemDataset(vi_inputs)
        n_vi = len(vi_inputs)
        if n_vi > 32:
            _release_cuda_vram()
        candidate_bs = []
        for cap in (64, 32, 16, 8):
            val = min(cap, n_vi)
            if val > 0 and val not in candidate_bs:
                candidate_bs.append(val)
        outs = None
        last_err = None
        for asr_bs in candidate_bs:
            try:
                try:
                    outs = list(asr_pipe(ds, batch_size=asr_bs, generate_kwargs={"language": "vietnamese"}))
                except TypeError:
                    outs = list(asr_pipe(ds, batch_size=asr_bs))
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                err_low = str(exc).lower()
                if "out of memory" in err_low or "cuda error" in err_low or "cudnn" in err_low or "cublas" in err_low:
                    print(f"⚠️ [Auto-QA Whisper] OOM ở batch_size={asr_bs}, đang dọn VRAM và hạ batch...")
                    _release_cuda_vram()
                    continue
                raise
        if outs is None:
            raise last_err or RuntimeError("Whisper ASR batch failed")
        if isinstance(outs, dict):
            outs = [outs]
        for idx, o in zip(vi_indices, outs):
            results[idx] = str((o or {}).get("text", "")).strip()
        return results
    except Exception:
        for idx in vi_indices:
            results[idx] = _qa_transcribe_clip(audios[idx], sr, is_vi=True)
        return results

def _qa_detect_pitch_glitches(audio: np.ndarray, sr: int) -> dict:
    """Layer 1b (~7ms/clip): Bắt lỗi nhảy cao độ đột ngột kiểu răng cưa (F0 Pitch Spike)."""
    if audio is None or sr < 8000:
        return {"passed": True, "penalty": 0.0, "reason": ""}
    y = np.squeeze(audio)
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    y = np.asarray(y, dtype=np.float32)
    hop = max(1, int(0.025 * sr))
    win = max(1, int(0.040 * sr))
    if y.size < win * 12:
        return {"passed": True, "penalty": 0.0, "reason": ""}
    n_f = (y.size - win) // hop + 1
    frames = np.lib.stride_tricks.as_strided(y, shape=(n_f, win), strides=(y.strides[0] * hop, y.strides[0]))
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p90_rms = float(np.percentile(rms, 90))
    if p90_rms < 1e-3:
        return {"passed": True, "penalty": 0.0, "reason": ""}
    active_idx = np.where(rms >= max(0.025, p90_rms * 0.28))[0]
    if active_idx.size < 10:
        return {"passed": True, "penalty": 0.0, "reason": ""}
    af = frames[active_idx] - np.mean(frames[active_idx], axis=1, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(win * 2)))
    spec = np.fft.rfft(af, n=n_fft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, :win]
    denom = ac[:, 0:1]
    valid_e = denom[:, 0] > 1e-9
    ac[valid_e] /= denom[valid_e]
    min_lag = max(2, int(sr / 380.0))
    max_lag = min(win - 1, int(sr / 75.0))
    if max_lag <= min_lag + 2:
        return {"passed": True, "penalty": 0.0, "reason": ""}
    sub = ac[:, min_lag:max_lag]
    pk_rel = np.argmax(sub, axis=1)
    pk_val = sub[np.arange(sub.shape[0]), pk_rel]
    voiced = valid_e & (pk_val >= 0.58)
    if int(np.sum(voiced)) < 10:
        return {"passed": True, "penalty": 0.0, "reason": ""}
    f0 = sr / (min_lag + pk_rel[voiced]).astype(np.float32)
    times = active_idx[voiced] * (hop / float(sr))
    f0_s = f0.copy()
    if f0.size >= 3:
        for k in range(1, f0.size - 1):
            if (times[k] - times[k - 1] <= 0.08) and (times[k + 1] - times[k] <= 0.08):
                f0_s[k] = float(np.median(f0[k - 1 : k + 2]))
    med = float(np.median(f0_s))
    if med < 75.0:
        return {"passed": True, "penalty": 0.0, "reason": ""}
    p95 = float(np.percentile(f0_s, 95))
    ratio_p95 = p95 / med
    hi = f0_s > (med * 1.68)
    sustained_hi = sum(1 for k in range(f0_s.size - 1) if hi[k] and hi[k + 1] and (times[k + 1] - times[k] <= 0.08))
    hi_t = times[f0_s > (med * 1.55)]
    lo_t = times[f0_s < (med * 0.72)]
    swings = 0
    if hi_t.size > 0 and lo_t.size > 0:
        for ht in hi_t:
            if np.any(np.abs(lo_t - ht) <= 0.65):
                swings += 1
    if (ratio_p95 >= 1.72 and sustained_hi >= 3 and swings >= 4) or (ratio_p95 >= 1.92 and sustained_hi >= 6):
        return {
            "passed": False,
            "penalty": 0.32,
            "reason": f"pitch_spike(p95={p95:.0f}Hz/{med:.0f}Hz,swings={swings})",
        }
    return {"passed": True, "penalty": 0.0, "reason": ""}

def _qa_evaluate_clip(
    audio: np.ndarray,
    sr: int,
    expected_text: str,
    use_asr: bool = True,
    is_vi: bool = True,
    precomputed_asr: Optional[str] = None,
) -> dict:
    l1 = _qa_detect_silence_glitches(audio, sr, expected_text)
    reasons = [l1["reason"]] if (not l1["passed"] and l1["reason"]) else []
    total_penalty = float(l1["penalty"])
    l1b = _qa_detect_pitch_glitches(audio, sr)
    if not l1b["passed"] and l1b["reason"]:
        reasons.append(l1b["reason"])
        total_penalty += float(l1b["penalty"])
    vn_recall = 1.0
    asr_txt = precomputed_asr
    if use_asr and is_vi and len((expected_text or "").strip()) >= 12:
        if asr_txt is None:
            asr_txt = _qa_transcribe_clip(audio, sr, is_vi=True)
        if asr_txt is not None:
            l2 = _qa_score_asr(expected_text, asr_txt)
            vn_recall = float(l2["vn_recall"])
            if not l2["passed"]:
                reasons.extend(l2["reasons"])
                total_penalty += (1.0 - float(l2["score"]))
    score = max(0.0, round(1.0 - total_penalty, 4))
    passed = len(reasons) == 0
    retry_hint = "ok" if passed else "resynthesize"
    return {"passed": passed, "score": score, "vn_recall": vn_recall, "retry_hint": retry_hint, "reasons": reasons}

def _qa_retry_pos_temp(base_pt: float, retry_round: int, reasons: Optional[list] = None) -> float:
    if any(str(r).startswith("pitch_spike") for r in (reasons or [])):
        return {1: 1.15, 2: 1.0, 3: 0.9}.get(retry_round, 1.0)
    if retry_round == 1:
        return round(max(1.0, min(1.5, base_pt - 0.3)), 2)
    if retry_round == 2:
        return round(max(1.2, min(2.0, base_pt + 0.2)), 2)
    return 1.0


def _qa_is_pause_glitch(reasons: list) -> bool:
    return any(
        str(r).startswith(("excess_internal_pauses", "mid_phrase_pause", "choppy_micro_pauses", "hard_stop_in_sentence"))
        for r in (reasons or [])
    )


def _qa_retry_speed_for_reasons(base_speed: float, reasons: list, retry_round: int) -> float:
    """Khi câu bị lỗi hụt hơi/dư khoảng lặng, siết nhẹ tốc độ để thu gọn khung token và ép đọc liền hơi."""
    if not _qa_is_pause_glitch(reasons):
        return base_speed
    mult = {1: 1.07, 2: 1.12, 3: 1.04}.get(retry_round, 1.06)
    return round(min(1.30, max(0.80, float(base_speed or 1.0) * mult)), 3)


def _smooth_mid_phrase_glitches(audio: np.ndarray, sr: int, text: str) -> np.ndarray:
    """
    Nén mượt các khoảng khựng/hụt hơi bất thường ở giữa câu theo ĐÚNG VỊ TRÍ DẤU CÂU thực tế (v4):
    - Ánh xạ từng vị trí dấu phẩy/chấm nội bộ trong câu sang tỷ lệ trục thời gian audio.
    - Khoảng lặng nằm NGOÀI mọi vùng dấu câu (khựng sau tên CLB/HLV, cắt đôi cụm từ): nén mọi khoảng >= 180ms về ~44ms.
    - Khoảng lặng nằm ĐÚNG vùng có dấu phẩy/chấm: giữ trọn nhịp thở tự nhiên, chỉ nén nếu quá dài >= 300ms về ~130ms.
    """
    if audio is None or audio.size == 0 or sr <= 0:
        return audio
    was_1d = (audio.ndim == 1)
    arr = audio[np.newaxis, :] if was_1d else audio
    n_samples = arr.shape[-1]
    hop = max(1, int(0.010 * sr))
    flen = max(1, int(0.020 * sr))
    n_frames = (n_samples - flen) // hop
    if n_frames <= 25:
        return audio
    mono = np.mean(arr, axis=0) if arr.shape[0] > 1 else arr[0]
    rms = np.array([np.sqrt(np.mean(mono[i * hop : i * hop + flen] ** 2)) for i in range(n_frames)], dtype=np.float32)
    p95 = float(np.percentile(rms, 95))
    if p95 < 1e-4:
        return audio
    thresh = max(0.008, p95 * 0.095)
    is_sil = rms < thresh
    active_idx = np.where(~is_sil)[0]
    if active_idx.size < 8:
        return audio
    span_start, span_end = int(active_idx[0]), int(active_idx[-1])
    span_len = max(1, span_end - span_start)
    clean_t = (text or "").strip()
    t_len = max(1, len(clean_t))
    punct_ratios = []
    for p_idx, ch in enumerate(clean_t[:-1]):
        if ch in ",;:—–、，；：.!?…。！？":
            if ch == "," and p_idx > 0 and clean_t[p_idx - 1].isdigit() and clean_t[p_idx + 1].isdigit():
                continue
            punct_ratios.append((p_idx / float(t_len), ch in ".!?…。！？"))
    cuts = []
    st = None
    for i in range(span_start, span_end + 1):
        if is_sil[i] and st is None:
            st = i
        elif not is_sil[i] and st is not None:
            gap_frames = i - st
            gap_rel = ((st + i) * 0.5 - span_start) / float(span_len)
            near_sent = any(is_s and abs(gap_rel - r) <= 0.070 for r, is_s in punct_ratios)
            near_comma = any((not is_s) and abs(gap_rel - r) <= 0.055 for r, is_s in punct_ratios)
            if near_sent:
                min_f, keep_s = 36, int(0.090 * sr)
            elif near_comma:
                min_f, keep_s = 28, int(0.062 * sr)
            else:
                min_f, keep_s = 14, int(0.018 * sr)
            if gap_frames >= min_f:
                s_samp = st * hop + keep_s
                e_samp = i * hop - keep_s
                if e_samp > s_samp + int(0.020 * sr):
                    cuts.append((s_samp, e_samp))
            st = None
    if not cuts:
        return audio
    xfade = max(1, int(0.010 * sr))
    pieces = []
    cursor = 0
    for s_samp, e_samp in cuts:
        if s_samp > cursor:
            pieces.append(arr[:, cursor:s_samp])
        cursor = e_samp
    if cursor < n_samples:
        pieces.append(arr[:, cursor:])
    if len(pieces) == 1:
        out = pieces[0]
    else:
        out = pieces[0].copy()
        for nxt in pieces[1:]:
            k = min(xfade, out.shape[-1], nxt.shape[-1])
            if k > 2:
                w_out = np.linspace(1.0, 0.0, k, dtype=np.float32)[np.newaxis, :]
                blended = out[:, -k:] * w_out + nxt[:, :k] * (1.0 - w_out)
                out = np.concatenate([out[:, :-k], blended, nxt[:, k:]], axis=-1)
            else:
                out = np.concatenate([out, nxt], axis=-1)
    return out[0] if was_1d else out


_SMART_FOREIGN_HINT_RE = re.compile(
    r"(?i)(?:[fjwz]|aa|ee|oo|ll|ss|tt|ff|rr|ck|tz|sch|sh|zh|ph$|k[aou]|"
    r"(?:[bdfklqrstvxz]|(?<!n)g)$|"
    r"(?:bl|br|cl|cr|dr|fl|fr|gl|gr|pl|pr|sc|sk|sl|sm|sn|sp|st|sw|tw|wr|"
    r"mp|nd|nt|rk|rt|rs|rb|rc|rd|rp|ld|lt|lv|ls|lm|ln|lp|lb|lk|rv|rg|rn|rm))"
)
_SMART_VN_SAFE_PLAIN = {
    "ai", "va",
    "anh", "em", "con", "cha", "me", "ong", "ba", "co", "chu", "bac", "nam", "nu",
    "ngay", "thang", "dem", "sang", "trua", "chieu", "toi", "nay", "mai", "qua", "sau",
    "truoc", "trong", "ngoai", "tren", "duoi", "giua", "ben", "cho", "den", "tu", "tai",
    "voi", "cung", "nhung", "hay", "hoac", "nhu", "la", "khong", "chua", "da", "dang",
    "se", "van", "rat", "mot", "hai", "bon", "bay", "tam", "chin", "muoi", "tram",
    "ban", "cau", "doi", "giai", "tran", "vong", "bang", "diem", "cup", "san", "khach",
    "hang", "top", "sao", "tin", "nong", "moi", "nhat", "thu", "mon", "hau", "ve",
    "tien", "dao", "trung", "canh", "bien", "phi", "gia", "trieu", "ty", "hop", "dong",
    "phut", "hiep", "luot", "pha", "bong", "sut", "chuyen", "ghi", "giu", "mat", "hoa",
}


def _resolve_request_language(lang: Optional[str]) -> Optional[str]:
    raw = (lang or "").strip()
    if not raw or raw.lower() in ("auto", "none"):
        return None
    low = raw.lower()
    if low in ("vi", "vie", "vietnamese", "tiếng việt"):
        return "Vietnamese"
    if low in ("en", "eng", "english", "tiếng anh"):
        return "English"
    return None


def _smart_chunk_language(text: str, requested_lang: Optional[str]) -> Optional[str]:
    """
    Định tuyến ngôn ngữ thông minh theo từng câu/chunk ngay trong cùng 1 batch GPU (Zero Stitching):
    - Nếu người dùng chọn tường minh 'Vietnamese' hoặc 'English' -> giữ nguyên lựa chọn đó.
    - Nếu chọn 'Auto' (requested_lang is None):
      + Câu thuần Tiếng Anh -> 'English'
      + Câu thuần Tiếng Việt (không xen tên nước ngoài) -> 'Vietnamese' (WER 0.0259)
      + Câu Tiếng Việt xen tên CLB/cầu thủ Tiếng Anh/châu Âu -> None (chế độ song ngữ mượt trong 1 hơi đọc)
    """
    if requested_lang is not None:
        return requested_lang
    t = (text or "").strip()
    if not t:
        return "Vietnamese"
    has_vi = bool(_QA_VN_DIACRITIC_RE.search(t))
    if not has_vi:
        if any(c.isascii() and c.isalpha() for c in t):
            return "English"
        return "Vietnamese"
    for tok in re.findall(r"\b[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ\-']+\b", t):
        if _QA_VN_DIACRITIC_RE.search(tok):
            continue
        low = tok.lower()
        if low in _SMART_VN_SAFE_PLAIN:
            continue
        if len(tok) >= 2 and (
            _SMART_FOREIGN_HINT_RE.search(low)
            or tok.isupper()
            or any(len(re.findall(r"[aeiouy]+", part)) >= 2 for part in re.split(r"[-']", low) if part)
        ):
            return None
    return "Vietnamese"


def _release_cuda_vram():
    """Giải phóng triệt để tensor rác & bộ nhớ phân mảnh sau lỗi OOM hoặc sau mỗi batch lớn."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _pack_adaptive_gpu_batches(items_list: list, text_getter, max_batch: int = 64, dev_idx: int = 0) -> list:
    """
    Giữ trần Batch 64 nhưng tự động đóng gói theo ngân sách token/VRAM thực tế của GPU:
    - GPU lớn (>= 20GB): chạy thẳng 64 câu/lô.
    - Kaggle Tesla T4 (15GB): câu ngắn chạy trọn 64 câu/lô/GPU; câu dài tự gom bucket sát độ dài
      để triệt tiêu Padding Waste, vừa nhanh hơn vừa chống chạm trần VRAM.
    """
    if not items_list:
        return []
    sorted_items = sorted(items_list, key=lambda x: len(text_getter(x)))
    total_vram_gb, free_vram_gb = 15.0, 10.0
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            f_b, t_b = torch.cuda.mem_get_info(dev_idx)
            total_vram_gb = t_b / (1024 ** 3)
            free_vram_gb = f_b / (1024 ** 3)
        except Exception:
            pass
    if total_vram_gb >= 20.0:
        batches = [sorted_items[i : i + max_batch] for i in range(0, len(sorted_items), max_batch)]
        if len(items_list) >= 8:
            print(f"📦 [GPU Batch] {len(items_list)} câu -> {len(batches)} lô {[len(b) for b in batches]} | VRAM trống: {free_vram_gb:.1f}/{total_vram_gb:.1f}GB")
        return batches
    char_budget = 14500 if free_vram_gb >= 9.0 else (10500 if free_vram_gb >= 6.8 else 6000)
    batches, cur, cur_max = [], [], 0
    for it in sorted_items:
        t_len = max(32, len(text_getter(it)))
        next_max = max(cur_max, t_len)
        if cur and (len(cur) >= max_batch or (len(cur) + 1) * next_max > char_budget):
            batches.append(cur)
            cur = [it]
            cur_max = t_len
        else:
            cur.append(it)
            cur_max = next_max
    if cur:
        batches.append(cur)
    if len(items_list) >= 8:
        print(f"📦 [GPU Batch] {len(items_list)} câu -> {len(batches)} lô {[len(b) for b in batches]} | VRAM trống: {free_vram_gb:.1f}/{total_vram_gb:.1f}GB (budget={char_budget})")
    return batches


def _execute_generate(req: SynthesisRequest, task_id: Optional[str] = None):
    prompt = None
    if req.voice_clone_prompt_base64:
        buf = io.BytesIO(base64.b64decode(req.voice_clone_prompt_base64))
        prompt = torch.load(buf, map_location=model.device, weights_only=False)

    gen_config = OmniVoiceGenerationConfig(
        num_step=req.num_step,
        guidance_scale=req.guidance_scale,
        t_shift=req.t_shift,
        layer_penalty_factor=req.layer_penalty_factor,
        class_temperature=req.class_temperature,
        position_temperature=req.position_temperature,
        denoise=req.denoise,
        audio_chunk_threshold=300.0,
        audio_chunk_duration=300.0
    )

    resolved_lang = _resolve_request_language(req.language)
    kwargs = {
        "voice_clone_prompt": prompt,
        "speed": req.speed,
        "generation_config": gen_config,
        "language": resolved_lang,
    }
    clean_inst = _sanitize_instruct(req.instruct)
    if clean_inst:
        kwargs["instruct"] = clean_inst

    text_input = req.text if isinstance(req.text, str) else str(req.text)
    text_input = _normalize_script_tags(text_input)

    with torch.inference_mode():
        def _generate_batch_safe(sub_batch):
            """Bảo vệ VRAM: Thoát khỏi except trước khi đệ quy để hủy sạch traceback giữ tensor OOM."""
            oom_hit = False
            try:
                batch_kw = dict(kwargs)
                batch_kw["language"] = [_smart_chunk_language(t, resolved_lang) for t in sub_batch]
                return model.generate(text=sub_batch, **batch_kw)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                if "out of memory" in str(err).lower() and len(sub_batch) > 1:
                    oom_hit = True
                else:
                    raise
            if oom_hit:
                print(f"⚠️ [VRAM Safeguard] OOM với batch={len(sub_batch)}. Đang giải phóng VRAM và chia nhỏ batch...")
                _release_cuda_vram()
                mid = len(sub_batch) // 2
                part1 = _generate_batch_safe(sub_batch[:mid])
                part2 = _generate_batch_safe(sub_batch[mid:])
                return part1 + part2

        def _generate_text_block(block_text: str) -> np.ndarray:
            if not block_text.strip():
                return np.zeros((1, 0), dtype=np.float32)
            is_vi_blk = bool(_QA_VN_DIACRITIC_RE.search(block_text)) or (str(resolved_lang or "").lower() in ("vietnamese", "vi"))
            eff_chunk_len = 300 if is_vi_blk else 210
            short_limit = 350 if is_vi_blk else 230
            if len(block_text) <= short_limit or req.duration is not None:
                local_kwargs = kwargs.copy()
                local_kwargs["language"] = _smart_chunk_language(block_text, resolved_lang)
                if req.duration is not None:
                    local_kwargs["duration"] = req.duration
                audio = model.generate(text=block_text, **local_kwargs)
                raw_audio = audio[0]
                if raw_audio.ndim == 1:
                    raw_audio = raw_audio[np.newaxis, :]
                raw_audio = _smooth_mid_phrase_glitches(raw_audio, model.sampling_rate, block_text)
                cleaned_audio = _clean_lead_in_audio(raw_audio, model.sampling_rate, pre_buffer_s=0.075, fade_in_s=0.008)
                cleaned_audio = _clean_trailing_audio(cleaned_audio, model.sampling_rate, post_buffer_s=0.220, fade_out_s=0.025)
                return cleaned_audio
            else:
                chunks = chunk_text_punctuation(block_text, chunk_len=eff_chunk_len, min_chunk_len=24)
                chunks = [c.strip() for c in chunks if c.strip()]
                if not chunks:
                    chunks = [block_text]
                batch_size = 64  # Adaptive Batch 64 mỗi GPU cho chế độ Ghép 1 file tổng (Master)
                indexed_pairs = list(enumerate(chunks))
                if len(MODELS) >= 2 and len(indexed_pairs) >= 2:
                    gpu_batches = _pack_adaptive_gpu_batches(indexed_pairs, lambda p: p[1], max_batch=batch_size, dev_idx=0)

                    def _run_chunk_batch_on_gpu(b_idx_and_pairs):
                        b_idx, c_pairs = b_idx_and_pairs
                        c_batch = [txt for _oi, txt in c_pairs]
                        gpu_id = b_idx % len(MODELS)
                        m_worker = MODELS[gpu_id]
                        w_kwargs = kwargs.copy()
                        w_kwargs["voice_clone_prompt"] = _clone_prompt_to_device(prompt, m_worker.device)

                        def _gen_on_worker(sub_b):
                            oom_hit = False
                            try:
                                sub_kw = dict(w_kwargs)
                                sub_kw["language"] = [_smart_chunk_language(t, resolved_lang) for t in sub_b]
                                with torch.inference_mode():
                                    return m_worker.generate(text=sub_b, **sub_kw)
                            except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                                if "out of memory" in str(err).lower() and len(sub_b) > 1:
                                    oom_hit = True
                                else:
                                    raise
                            if oom_hit:
                                _release_cuda_vram()
                                mid = len(sub_b) // 2
                                return _gen_on_worker(sub_b[:mid]) + _gen_on_worker(sub_b[mid:])

                        with GPU_LOCKS[gpu_id]:
                            b_auds = _gen_on_worker(c_batch)
                            cleaned_pairs = []
                            for (orig_i, c_t), a in zip(c_pairs, b_auds):
                                if a.ndim == 1:
                                    a = a[np.newaxis, :]
                                a = _smooth_mid_phrase_glitches(a, m_worker.sampling_rate, c_t)
                                a = _clean_lead_in_audio(a, m_worker.sampling_rate, pre_buffer_s=0.070, fade_in_s=0.008)
                                a = _clean_trailing_audio(a, m_worker.sampling_rate, post_buffer_s=0.115, fade_out_s=0.015)
                                cleaned_pairs.append((orig_i, a))
                            return cleaned_pairs

                    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
                        batch_results = list(pool.map(_run_chunk_batch_on_gpu, enumerate(gpu_batches)))
                    audio_chunks = [None] * len(chunks)
                    for sublist in batch_results:
                        for orig_i, a in sublist:
                            audio_chunks[orig_i] = a
                else:
                    gpu_batches = _pack_adaptive_gpu_batches(indexed_pairs, lambda p: p[1], max_batch=batch_size, dev_idx=0)
                    audio_chunks = [None] * len(chunks)
                    for sub_pairs in gpu_batches:
                        chunk_batch = [txt for _oi, txt in sub_pairs]
                        with GPU_LOCKS[0]:
                            batch_audios = _generate_batch_safe(chunk_batch)
                        for (orig_i, c_t), a in zip(sub_pairs, batch_audios):
                            if a.ndim == 1:
                                a = a[np.newaxis, :]
                            a = _smooth_mid_phrase_glitches(a, model.sampling_rate, c_t)
                            a = _clean_lead_in_audio(a, model.sampling_rate, pre_buffer_s=0.070, fade_in_s=0.008)
                            a = _clean_trailing_audio(a, model.sampling_rate, post_buffer_s=0.115, fade_out_s=0.015)
                            audio_chunks[orig_i] = a
                        if len(gpu_batches) > 1:
                            torch.cuda.empty_cache()
                if len(audio_chunks) == 1:
                    return audio_chunks[0]
                sr = model.sampling_rate
                fade_n = int(0.005 * sr)
                w_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[np.newaxis, :]
                w_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[np.newaxis, :]
                all_parts = []
                num_c = len(audio_chunks)
                text_cursor = 0
                for idx, c in enumerate(audio_chunks):
                    c_p = c.copy()
                    if idx < num_c - 1 and fade_n > 0 and c_p.shape[-1] >= fade_n:
                        c_p[..., -fade_n:] *= w_out
                    if idx > 0 and fade_n > 0 and c_p.shape[-1] >= fade_n:
                        c_p[..., :fade_n] *= w_in
                    all_parts.append(c_p)
                    if idx < num_c - 1:
                        cur_text = chunks[idx].rstrip() if idx < len(chunks) else ""
                        last_c = cur_text[-1] if cur_text else ""
                        is_para = False
                        if idx + 1 < len(chunks):
                            pos = block_text.find(chunks[idx], text_cursor)
                            if pos != -1:
                                end_pos = pos + len(chunks[idx])
                                next_pos = block_text.find(chunks[idx + 1], end_pos)
                                if next_pos != -1:
                                    between = block_text[end_pos:next_pos].replace("\r\n", "\n")
                                    if between.count("\n") >= 2:
                                        is_para = True
                                    text_cursor = next_pos
                        if is_para:
                            pause_sec = getattr(req, "paragraph_pause", None) or 0.40
                        elif last_c in {".", "!", "?", "…", "。", "！", "？"}:
                            pause_sec = getattr(req, "sentence_pause", None) or 0.14
                        elif last_c in {",", ";", "、", "，", "—", "–"}:
                            pause_sec = getattr(req, "clause_pause", None) or 0.02
                        else:
                            pause_sec = 0.02
                        pause_samples = int(pause_sec * sr)
                        silence_gap = np.zeros((c_p.shape[0], pause_samples), dtype=np.float32)
                        all_parts.append(silence_gap)
                return np.concatenate(all_parts, axis=-1)

        # Xử lý kịch bản: Hỗ trợ thẻ [pause:Xs] chuẩn xác từng mili-giây
        if _PAUSE_PATTERN.search(text_input):
            segments = []
            last_end = 0
            for match in _PAUSE_PATTERN.finditer(text_input):
                start, end = match.span()
                seg_text = text_input[last_end:start].strip()
                dur_str = match.group(1)
                try:
                    p_dur = float(dur_str) if dur_str else 0.5
                except ValueError:
                    p_dur = 0.5
                p_dur = max(0.05, min(p_dur, 10.0))
                if seg_text:
                    segments.append((seg_text, p_dur))
                elif segments:
                    segments[-1] = (segments[-1][0], segments[-1][1] + p_dur)
                else:
                    segments.append(("", p_dur))
                last_end = end
            if last_end < len(text_input):
                trailing = text_input[last_end:].strip()
                if trailing:
                    segments.append((trailing, 0.0))

            sr = model.sampling_rate
            pause_parts = []
            for s_idx, (s_txt, p_dur) in enumerate(segments):
                if s_txt:
                    seg_aud = _generate_text_block(s_txt)
                    if seg_aud.size > 0:
                        pause_parts.append(seg_aud)
                if p_dur > 0 and (s_idx < len(segments) - 1 or not s_txt):
                    gap_samples = int(p_dur * sr)
                    gap = np.zeros((1, gap_samples), dtype=np.float32)
                    pause_parts.append(gap)

            if not pause_parts:
                merged_audio = np.zeros((1, int(0.1 * sr)), dtype=np.float32)
            else:
                merged_audio = np.concatenate(pause_parts, axis=-1)
        else:
            merged_audio = _generate_text_block(text_input)

        merged_audio = _clean_lead_in_audio(merged_audio, model.sampling_rate, pre_buffer_s=0.04, fade_in_s=0.015)
        merged_audio = _clean_trailing_audio(merged_audio, model.sampling_rate, post_buffer_s=0.220, fade_out_s=0.025)
        waveform = (merged_audio.squeeze() * 32767).astype(np.int16)

    # Tối ưu truyền tải âm thanh: MP3 192k mono siêu tốc (~22MB cho 53 phút) hoặc FLAC Lossless (78MB)
    fast_transfer = getattr(req, "fast_transfer", True)
    audio_format = "MP3" if fast_transfer else "FLAC"
    file_ext = "mp3" if fast_transfer else "flac"

    out_buf = io.BytesIO()
    sf.write(out_buf, waveform, model.sampling_rate, format=audio_format)
    audio_bytes = out_buf.getvalue()
    file_size = len(audio_bytes)

    res = {
        "success": True,
        "format": file_ext,
        "sampling_rate": model.sampling_rate,
        "file_size": file_size,
        "duration": float(len(waveform)) / float(model.sampling_rate),
    }

    if task_id:
        file_path = os.path.join(AUDIO_STORAGE_DIR, f"{task_id}.{file_ext}")
        try:
            with open(file_path, "wb") as f:
                f.write(audio_bytes)
            res["download_url"] = f"/task_download/{task_id}"
            res["_file_path"] = file_path
        except Exception:
            pass

        # Gửi kèm base64 nếu client chưa hỗ trợ binary stream hoặc file nhỏ (< 200KB) hoặc ghi file lỗi
        if not getattr(req, "supports_binary_stream", False) or file_size < 200 * 1024 or "_file_path" not in res:
            res["audio_base64"] = base64.b64encode(audio_bytes).decode("utf-8")
    else:
        res["audio_base64"] = base64.b64encode(audio_bytes).decode("utf-8")

    return res

def _execute_srt_batch(req: SrtBatchRequest):
    prompt = None
    if req.voice_clone_prompt_base64:
        buf = io.BytesIO(base64.b64decode(req.voice_clone_prompt_base64))
        prompt = torch.load(buf, map_location=model.device, weights_only=False)

    gen_config = OmniVoiceGenerationConfig(
        num_step=req.num_step,
        guidance_scale=req.guidance_scale,
        t_shift=req.t_shift,
        layer_penalty_factor=req.layer_penalty_factor,
        class_temperature=req.class_temperature,
        position_temperature=req.position_temperature,
        denoise=req.denoise,
        audio_chunk_threshold=300.0,
        audio_chunk_duration=300.0
    )

    blocks = req.blocks
    batch_size = 64  # Adaptive Batch 64 block phụ đề mỗi GPU (tự chia đôi nếu OOM VRAM)
    total_blocks = len(blocks)
    total_batches = (total_blocks + batch_size - 1) // batch_size
    results = []

    def _generate_srt_safe(sub_blocks, base_kwargs):
        """Bảo vệ VRAM: Thoát khỏi except trước khi đệ quy để hủy sạch tensor OOM SRT."""
        oom_hit = False
        try:
            sub_kwargs = dict(base_kwargs)
            sub_kwargs["text"] = [b.text for b in sub_blocks]
            sub_kwargs["duration"] = [b.end - b.start for b in sub_blocks]
            sub_kwargs["language"] = [_smart_chunk_language(b.text, base_kwargs.get("language")) for b in sub_blocks]
            return model.generate(**sub_kwargs)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            if "out of memory" in str(err).lower() and len(sub_blocks) > 1:
                oom_hit = True
            else:
                raise
        if oom_hit:
            print(f"⚠️ [VRAM Safeguard SRT] OOM với batch={len(sub_blocks)}. Đang giải phóng VRAM và chia nhỏ batch...")
            _release_cuda_vram()
            mid = len(sub_blocks) // 2
            return _generate_srt_safe(sub_blocks[:mid], base_kwargs) + _generate_srt_safe(sub_blocks[mid:], base_kwargs)

    fast_transfer = getattr(req, "fast_transfer", True)
    audio_format = "MP3" if fast_transfer else "FLAC"
    clean_inst = _sanitize_instruct(req.instruct)

    if len(MODELS) >= 2 and total_blocks >= 2:
        eff_step = max(1, (total_blocks + 1) // 2) if total_blocks <= batch_size else batch_size
        srt_slices = [blocks[i : i + eff_step] for i in range(0, total_blocks, eff_step)]

        def _run_srt_slice_on_gpu(s_idx_and_blocks):
            s_idx, sub_blocks = s_idx_and_blocks
            gpu_id = s_idx % len(MODELS)
            m_worker = MODELS[gpu_id]
            w_kwargs = {
                "generation_config": gen_config,
                "voice_clone_prompt": _clone_prompt_to_device(prompt, m_worker.device),
                "language": _resolve_request_language(req.language),
                "speed": req.speed
            }
            if clean_inst:
                w_kwargs["instruct"] = clean_inst

            def _gen_srt_worker(w_blocks):
                oom_hit = False
                try:
                    call_kw = dict(w_kwargs)
                    call_kw["text"] = [b.text for b in w_blocks]
                    call_kw["duration"] = [b.end - b.start for b in w_blocks]
                    call_kw["language"] = [_smart_chunk_language(b.text, w_kwargs.get("language")) for b in w_blocks]
                    with torch.inference_mode():
                        return m_worker.generate(**call_kw)
                except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                    if "out of memory" in str(err).lower() and len(w_blocks) > 1:
                        oom_hit = True
                    else:
                        raise
                if oom_hit:
                    _release_cuda_vram()
                    mid = len(w_blocks) // 2
                    return _gen_srt_worker(w_blocks[:mid]) + _gen_srt_worker(w_blocks[mid:])

            with GPU_LOCKS[gpu_id]:
                aud_list = _gen_srt_worker(sub_blocks)
                encoded_list = []
                for block_audio in aud_list:
                    if len(block_audio.shape) > 1:
                        block_audio = block_audio.squeeze()
                    out_buf = io.BytesIO()
                    sf.write(out_buf, block_audio, m_worker.sampling_rate, format=audio_format)
                    out_buf.seek(0)
                    encoded_list.append({
                        "audio_base64": base64.b64encode(out_buf.read()).decode("utf-8")
                    })
                return encoded_list

        with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
            slice_res = list(pool.map(_run_srt_slice_on_gpu, enumerate(srt_slices)))
        results = [item for sublist in slice_res for item in sublist]
    else:
        with torch.inference_mode():
            for batch_idx in range(total_batches):
                start_i = batch_idx * batch_size
                end_i = min(start_i + batch_size, total_blocks)
                batch_blocks = blocks[start_i:end_i]

                kwargs = {
                    "generation_config": gen_config,
                    "voice_clone_prompt": prompt,
                    "language": _resolve_request_language(req.language),
                    "speed": req.speed
                }
                if clean_inst:
                    kwargs["instruct"] = clean_inst

                with GPU_LOCKS[0]:
                    audio_list = _generate_srt_safe(batch_blocks, kwargs)
                if (batch_idx + 1) % 4 == 0:
                    torch.cuda.empty_cache()

                for idx, block_audio in enumerate(audio_list):
                    if len(block_audio.shape) > 1:
                        block_audio = block_audio.squeeze()
                    out_buf = io.BytesIO()
                    sf.write(out_buf, block_audio, model.sampling_rate, format=audio_format)
                    out_buf.seek(0)
                    results.append({
                        "audio_base64": base64.b64encode(out_buf.read()).decode("utf-8")
                    })

    return {
        "success": True,
        "results": results,
        "sampling_rate": model.sampling_rate
    }

_STUDIO_VOICE_CACHE = {}

def _execute_studio_batch(req: StudioBatchRequest):
    """
    Xử lý song song chuyên biệt cho chế độ Tách lẻ từng câu, Master & Multi-speaker Studio với studio_batch_size = 64.
    """
    prompts_map = {}
    if req.voices_base64:
        for v_key, b64_str in req.voices_base64.items():
            if b64_str:
                cache_sig = (v_key, len(b64_str), b64_str[:48], b64_str[-48:])
                cached_p = _STUDIO_VOICE_CACHE.get(cache_sig)
                if cached_p is None:
                    buf = io.BytesIO(base64.b64decode(b64_str))
                    cached_p = torch.load(buf, map_location=model.device, weights_only=False)
                    if len(_STUDIO_VOICE_CACHE) > 64:
                        _STUDIO_VOICE_CACHE.clear()
                    _STUDIO_VOICE_CACHE[cache_sig] = cached_p
                prompts_map[v_key] = cached_p

    gen_config = OmniVoiceGenerationConfig(
        num_step=req.num_step,
        guidance_scale=req.guidance_scale,
        t_shift=req.t_shift,
        layer_penalty_factor=req.layer_penalty_factor,
        class_temperature=req.class_temperature,
        position_temperature=req.position_temperature,
        denoise=req.denoise,
        audio_chunk_threshold=300.0,
        audio_chunk_duration=300.0
    )

    items = req.items
    studio_batch_size = 64  # Adaptive Batch 64 câu song song trên mỗi GPU (Kaggle 2x T4 lên tới 128)
    total_items = len(items)
    results = [None] * total_items
    fast_transfer = getattr(req, "fast_transfer", True)
    audio_format = "MP3" if fast_transfer else "FLAC"

    def _encode_cleaned_audio(raw_audio: np.ndarray) -> str:
        if raw_audio.ndim == 1:
            raw_audio = raw_audio[np.newaxis, :]
        cleaned = _clean_lead_in_audio(raw_audio, model.sampling_rate, pre_buffer_s=0.075, fade_in_s=0.008)
        cleaned = _clean_trailing_audio(cleaned, model.sampling_rate, post_buffer_s=0.220, fade_out_s=0.025)
        waveform = (cleaned.squeeze() * 32767).astype(np.int16)
        out_buf = io.BytesIO()
        sf.write(out_buf, waveform, model.sampling_rate, format=audio_format)
        out_buf.seek(0)
        return base64.b64encode(out_buf.read()).decode("utf-8")

    def _stitch_subchunks(sub_audios: List[np.ndarray], sub_texts: List[str]) -> np.ndarray:
        sr = model.sampling_rate
        if len(sub_audios) == 1:
            return _smooth_mid_phrase_glitches(sub_audios[0], sr, sub_texts[0] if sub_texts else "")
        fade_n = int(0.015 * sr)
        w_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[np.newaxis, :]
        w_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[np.newaxis, :]
        cleaned_chunks = []
        active_rms_vals = []
        num_sub = len(sub_audios)
        for sub_i, raw_a in enumerate(sub_audios):
            a = raw_a[np.newaxis, :] if raw_a.ndim == 1 else raw_a.copy()
            cur_t = sub_texts[sub_i].rstrip() if sub_i < len(sub_texts) else ""
            a = _smooth_mid_phrase_glitches(a, sr, cur_t)
            a = _clean_lead_in_audio(a, sr, pre_buffer_s=(0.018 if sub_i > 0 else 0.075), fade_in_s=0.008)
            last_c = cur_t[-1] if cur_t else ""
            if sub_i == num_sub - 1:
                p_buf, f_out = 0.140, 0.018
            elif last_c in {".", "!", "?", "…", "。", "！", "？"}:
                p_buf, f_out = 0.115, 0.015
            elif last_c in {",", ";", "—", "–", "、", "，", "；"}:
                p_buf, f_out = 0.035, 0.010
            else:
                p_buf, f_out = 0.018, 0.006
            a = _clean_trailing_audio(a, sr, post_buffer_s=p_buf, fade_out_s=f_out)
            cleaned_chunks.append(a)
            active = np.abs(a) > 0.01
            if np.any(active):
                active_rms_vals.append(float(np.sqrt(np.mean(a[active] ** 2))))
        target_rms = float(np.median(active_rms_vals)) if active_rms_vals else 0.0
        _PIVOT_PREFIXES = (
            "đáng chú ý", "đáng lo", "trong khi đó", "ở chiều ngược lại",
            "phía bên kia", "tuy nhiên", "trái lại", "còn tại", "ở trận đấu",
        )
        parts = []
        num_c = len(cleaned_chunks)
        for idx_c, a in enumerate(cleaned_chunks):
            if target_rms > 1e-4:
                active = np.abs(a) > 0.01
                if np.any(active):
                    cur_rms = float(np.sqrt(np.mean(a[active] ** 2)))
                    if cur_rms > 1e-4:
                        raw_ratio = target_rms / cur_rms
                        blended_gain = 1.0 + 0.65 * (raw_ratio - 1.0)
                        gain = max(0.88, min(1.15, blended_gain))
                        if idx_c == 0 and num_c > 1:
                            gain = min(1.18, gain * 1.06)
                        a = np.clip(a * gain, -0.98, 0.98)
            if idx_c < num_c - 1 and fade_n > 0 and a.shape[-1] >= fade_n:
                a[..., -fade_n:] *= w_out
            if idx_c > 0 and fade_n > 0 and a.shape[-1] >= fade_n:
                a[..., :fade_n] *= w_in
            parts.append(a)
            if idx_c < num_c - 1:
                cur_t = sub_texts[idx_c].rstrip() if idx_c < len(sub_texts) else ""
                next_t = sub_texts[idx_c + 1].lstrip().lower() if (idx_c + 1) < len(sub_texts) else ""
                last_c = cur_t[-1] if cur_t else ""
                if last_c in {".", "!", "?", "…", "。", "！", "？"}:
                    is_pivot = any(next_t.startswith(px) for px in _PIVOT_PREFIXES)
                    pause_sec = 0.16 if is_pivot else 0.08
                elif last_c in {",", ";", "—", "–", "、", "，", "；"}:
                    pause_sec = 0.0
                else:
                    pause_sec = 0.0
                if pause_sec > 0.0:
                    parts.append(np.zeros((a.shape[0], int(pause_sec * sr)), dtype=np.float32))
        return np.concatenate(parts, axis=-1)

    def _generate_studio_safe(sub_units, m_worker=model, cfg_override=None):
        """Bảo vệ VRAM: Thoát khỏi except trước khi đệ quy để hủy sạch tensor OOM (64 -> 32 -> 16)."""
        oom_hit = False
        try:
            texts = [u["text"] for u in sub_units]
            prompts = [_clone_prompt_to_device(prompts_map.get(u["voice_key"]), m_worker.device) for u in sub_units]
            speeds = [u["speed"] for u in sub_units]
            instructs = [u["instruct"] for u in sub_units]
            resolved_st_lang = _resolve_request_language(req.language)
            eff_cfg = cfg_override if cfg_override is not None else gen_config
            if cfg_override is None and texts and all(len(t) <= 45 for t in texts) and float(eff_cfg.position_temperature) > 1.15:
                eff_cfg = OmniVoiceGenerationConfig(
                    num_step=eff_cfg.num_step,
                    guidance_scale=eff_cfg.guidance_scale,
                    t_shift=eff_cfg.t_shift,
                    layer_penalty_factor=eff_cfg.layer_penalty_factor,
                    class_temperature=eff_cfg.class_temperature,
                    position_temperature=1.15,
                    denoise=eff_cfg.denoise,
                    audio_chunk_threshold=eff_cfg.audio_chunk_threshold,
                    audio_chunk_duration=eff_cfg.audio_chunk_duration,
                )
            call_kwargs = {
                "text": texts,
                "voice_clone_prompt": prompts if any(p is not None for p in prompts) else None,
                "speed": speeds,
                "generation_config": eff_cfg,
                "language": [_smart_chunk_language(t, resolved_st_lang) for t in texts],
            }
            if any(x is not None for x in instructs):
                call_kwargs["instruct"] = instructs
            return m_worker.generate(**call_kwargs)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            if "out of memory" in str(err).lower() and len(sub_units) > 1:
                oom_hit = True
            else:
                raise
        if oom_hit:
            print(f"⚠️ [VRAM Safeguard Studio] OOM với batch={len(sub_units)}. Đang giải phóng VRAM và chia nhỏ batch...")
            _release_cuda_vram()
            mid = len(sub_units) // 2
            return _generate_studio_safe(sub_units[:mid], m_worker, cfg_override) + _generate_studio_safe(sub_units[mid:], m_worker, cfg_override)

    with torch.inference_mode():
        flat_units = []
        item_subtexts = {}
        special_indices = []

        for idx, it in enumerate(items):
            norm_t = _normalize_script_tags(it.text or "").strip()
            if not norm_t:
                results[idx] = {"audio_base64": ""}
                continue
            if _PAUSE_PATTERN.search(norm_t):
                special_indices.append(idx)
                continue

            resolved_studio_lang = _resolve_request_language(req.language)
            is_vi_t = bool(_QA_VN_DIACRITIC_RE.search(norm_t)) or (str(resolved_studio_lang or "").lower() in ("vietnamese", "vi"))
            short_lim = 350 if is_vi_t else 230
            eff_c_len = 300 if is_vi_t else 210
            if len(norm_t) <= short_lim:
                chunks = [norm_t]
            else:
                chunks = [c.strip() for c in chunk_text_punctuation(norm_t, chunk_len=eff_c_len, min_chunk_len=22) if c.strip()]
                if not chunks:
                    chunks = [norm_t]

            item_subtexts[idx] = chunks
            sp_val = float(it.speed or 1.0)
            inst_val = _sanitize_instruct(it.instruct)
            for sub_i, ch_txt in enumerate(chunks):
                flat_units.append({
                    "orig_idx": idx,
                    "sub_idx": sub_i,
                    "text": ch_txt,
                    "voice_key": it.voice_key,
                    "speed": sp_val,
                    "instruct": inst_val,
                })

        perf_summary = ""
        if item_subtexts:
            t_req_start = time.time()
            t_tts_sec = 0.0
            t_l1_sec = 0.0
            t_whisper_sec = 0.0
            t_retry_sec = 0.0
            t_encode_sec = 0.0
            item_chunk_audios = {idx: [None] * len(chs) for idx, chs in item_subtexts.items()}
            max_waves = max(len(chs) for chs in item_subtexts.values())

            t0_tts = time.time()
            for wave_i in range(max_waves):
                wave_units = [u for u in flat_units if u["sub_idx"] == wave_i]
                if len(MODELS) >= 2 and len(wave_units) >= 2:
                    unit_slices = _pack_adaptive_gpu_batches(wave_units, lambda u: u["text"], max_batch=studio_batch_size, dev_idx=0)

                    def _run_unit_slice_on_gpu(s_idx_and_units):
                        s_idx, sub_units = s_idx_and_units
                        gpu_id = s_idx % len(MODELS)
                        m_worker = MODELS[gpu_id]
                        with GPU_LOCKS[gpu_id]:
                            aud_list = _generate_studio_safe(sub_units, m_worker)
                            return list(zip(sub_units, aud_list))

                    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
                        slice_outputs = list(pool.map(_run_unit_slice_on_gpu, enumerate(unit_slices)))
                    for pair_list in slice_outputs:
                        for u_info, raw_aud in pair_list:
                            item_chunk_audios[u_info["orig_idx"]][u_info["sub_idx"]] = raw_aud
                else:
                    wave_batches = _pack_adaptive_gpu_batches(wave_units, lambda u: u["text"], max_batch=studio_batch_size, dev_idx=0)
                    for sub_units in wave_batches:
                        with GPU_LOCKS[0]:
                            audio_list = _generate_studio_safe(sub_units, MODELS[0])
                        for u_info, raw_aud in zip(sub_units, audio_list):
                            item_chunk_audios[u_info["orig_idx"]][u_info["sub_idx"]] = raw_aud
                if (wave_i + 1) % 2 == 0:
                    torch.cuda.empty_cache()
            t_tts_sec = time.time() - t0_tts

            # Auto-QA 2 Lớp Tối Ưu: Sàng Layer 1 (Silence + Pitch CPU) TRƯỚC Whisper GPU
            qa_warnings_map = {}
            initial_fail_cnt = 0
            fixed_cnt = 0
            if getattr(req, "auto_qa", True) and flat_units:
                sr_qa = model.sampling_rate
                best_scores = {}
                best_reasons = {}
                failed_queue = []
                init_auds = [item_chunk_audios[u["orig_idx"]][u["sub_idx"]] for u in flat_units]
                init_texts = [u["text"] for u in flat_units]
                init_is_vi = [
                    bool(_QA_VN_DIACRITIC_RE.search(t)) or (str(_resolve_request_language(req.language) or "").lower() in ("vietnamese", "vi"))
                    for t in init_texts
                ]

                t0_l1 = time.time()
                l1_results = [
                    _qa_evaluate_clip(raw_aud, sr_qa, u_info["text"], use_asr=False, is_vi=is_vi_u)
                    for u_info, raw_aud, is_vi_u in zip(flat_units, init_auds, init_is_vi)
                ]
                t_l1_sec = time.time() - t0_l1

                whisper_candidates = [
                    i_u for i_u, l1_r in enumerate(l1_results)
                    if l1_r["passed"] and init_is_vi[i_u] and len((init_texts[i_u] or "").strip()) >= 12
                ]
                init_asrs = [None] * len(flat_units)
                if whisper_candidates:
                    t0_w = time.time()
                    cand_asrs = _qa_transcribe_batch(
                        [init_auds[i_u] for i_u in whisper_candidates],
                        sr_qa,
                        [True] * len(whisper_candidates),
                        [init_texts[i_u] for i_u in whisper_candidates],
                    )
                    for i_u, asr_val in zip(whisper_candidates, cand_asrs):
                        init_asrs[i_u] = asr_val
                    t_whisper_sec = time.time() - t0_w

                for i_u, (u_info, raw_aud, is_vi_u, asr_u) in enumerate(zip(flat_units, init_auds, init_is_vi, init_asrs)):
                    oi, si = u_info["orig_idx"], u_info["sub_idx"]
                    if not l1_results[i_u]["passed"]:
                        qa_res = l1_results[i_u]
                    else:
                        qa_res = _qa_evaluate_clip(raw_aud, sr_qa, u_info["text"], use_asr=(asr_u is not None), is_vi=is_vi_u, precomputed_asr=asr_u)
                    best_scores[(oi, si)] = qa_res["score"]
                    best_reasons[(oi, si)] = list(qa_res.get("reasons", []))
                    if not qa_res["passed"]:
                        failed_queue.append((u_info, qa_res, is_vi_u))

                initial_fail_cnt = len(failed_queue)
                t0_ret = time.time()
                for retry_round in (1, 2):
                    if not failed_queue:
                        break
                    sample_reasons = ", ".join(r["reasons"][0] for _, r, _ in failed_queue[:3] if r["reasons"])
                    print(f"🛡️ [Auto-QA] Vòng {retry_round}: phát hiện {len(failed_queue)} câu lỗi ({sample_reasons}) -> tự động đọc lại...")
                    batch_reasons = [r for _, qa_p, _ in failed_queue for r in qa_p.get("reasons", [])]
                    retry_cfg = OmniVoiceGenerationConfig(
                        num_step=req.num_step,
                        guidance_scale=req.guidance_scale,
                        t_shift=req.t_shift,
                        layer_penalty_factor=req.layer_penalty_factor,
                        class_temperature=0.0,
                        position_temperature=_qa_retry_pos_temp(float(req.position_temperature), retry_round, batch_reasons),
                        denoise=req.denoise,
                        audio_chunk_threshold=300.0,
                        audio_chunk_duration=300.0,
                    )

                    next_failed = []
                    for sub_meta in _pack_adaptive_gpu_batches(failed_queue, lambda m: m[0]["text"], max_batch=studio_batch_size, dev_idx=0):
                        sub_r = [m[0] for m in sub_meta]
                        for m_i, m_item in enumerate(sub_meta):
                            u_copy = dict(m_item[0])
                            u_copy["speed"] = _qa_retry_speed_for_reasons(
                                float(m_item[0].get("speed") or 1.0),
                                m_item[1].get("reasons", []),
                                retry_round,
                            )
                            sub_r[m_i] = u_copy
                        with GPU_LOCKS[0]:
                            retried_auds = _generate_studio_safe(sub_r, MODELS[0], cfg_override=retry_cfg)
                        ret_l1 = [
                            _qa_evaluate_clip(na, sr_qa, m[0]["text"], use_asr=False, is_vi=m[2])
                            for m, na in zip(sub_meta, retried_auds)
                        ]
                        ret_w_idx = [
                            ri for ri, r_l1 in enumerate(ret_l1)
                            if r_l1["passed"] and sub_meta[ri][2] and len((sub_meta[ri][0]["text"] or "").strip()) >= 12
                        ]
                        retried_asrs = [None] * len(sub_meta)
                        if ret_w_idx:
                            r_cands = _qa_transcribe_batch(
                                [retried_auds[ri] for ri in ret_w_idx],
                                sr_qa,
                                [True] * len(ret_w_idx),
                                [sub_meta[ri][0]["text"] for ri in ret_w_idx],
                            )
                            for ri, r_asr in zip(ret_w_idx, r_cands):
                                retried_asrs[ri] = r_asr
                        for ri, ((u_orig, _prev_qa, is_vi_u), new_aud, new_asr) in enumerate(zip(sub_meta, retried_auds, retried_asrs)):
                            oi, si = u_orig["orig_idx"], u_orig["sub_idx"]
                            if not ret_l1[ri]["passed"]:
                                new_qa = ret_l1[ri]
                            else:
                                new_qa = _qa_evaluate_clip(new_aud, sr_qa, u_orig["text"], use_asr=(new_asr is not None), is_vi=is_vi_u, precomputed_asr=new_asr)
                            if new_qa["score"] > best_scores.get((oi, si), -1.0):
                                item_chunk_audios[oi][si] = new_aud
                                best_scores[(oi, si)] = new_qa["score"]
                                best_reasons[(oi, si)] = list(new_qa.get("reasons", []))
                            if new_qa["passed"]:
                                fixed_cnt += 1
                            else:
                                next_failed.append((u_orig, new_qa, is_vi_u))
                    failed_queue = next_failed
                t_retry_sec = (time.time() - t0_ret) if initial_fail_cnt > 0 else 0.0
                for u_orig, _last_qa, _is_vi_u in failed_queue:
                    oi, si = u_orig["orig_idx"], u_orig["sub_idx"]
                    sc = float(best_scores.get((oi, si), 0.0))
                    rs = list(best_reasons.get((oi, si), []))
                    if oi not in qa_warnings_map or sc < qa_warnings_map[oi]["score"]:
                        qa_warnings_map[oi] = {"index": oi, "score": sc, "reasons": rs}
                if initial_fail_cnt > 0:
                    rem_msg = ""
                    if qa_warnings_map:
                        rem_nums = ", ".join(f"#{k + 1}" for k in sorted(qa_warnings_map))
                        rem_msg = f" | Gợi ý nghe lại: {rem_nums}"
                    print(f"✅ [Auto-QA] Hoàn tất kiểm duyệt: đã tự sửa sạch {fixed_cnt}/{initial_fail_cnt} câu lỗi.{rem_msg}")

            t0_enc = time.time()
            enc_keys = list(item_chunk_audios.keys())

            def _stitch_and_encode_one(idx_k):
                stitched = _stitch_subchunks(item_chunk_audios[idx_k], item_subtexts[idx_k])
                return idx_k, {"audio_base64": _encode_cleaned_audio(stitched)}

            if len(enc_keys) > 1:
                with ThreadPoolExecutor(max_workers=min(4, len(enc_keys))) as _epool:
                    for idx_k, res_obj in _epool.map(_stitch_and_encode_one, enc_keys):
                        results[idx_k] = res_obj
            else:
                for idx_k in enc_keys:
                    _, results[idx_k] = _stitch_and_encode_one(idx_k)
            t_encode_sec = time.time() - t0_enc
            t_total_sec = time.time() - t_req_start
            perf_summary = (
                f"⏱️ [Perf · {len(enc_keys)} câu] TTS={t_tts_sec:.1f}s | Layer1={t_l1_sec:.1f}s | "
                f"Whisper={t_whisper_sec:.1f}s | Retry({initial_fail_cnt} câu)={t_retry_sec:.1f}s | "
                f"Encode={t_encode_sec:.1f}s | Tổng={t_total_sec:.1f}s ({t_total_sec / 60.0:.2f} phút)"
            )
            print(perf_summary)

        # 2. Xử lý các câu thoại có thẻ [pause:Xs] đặc biệt
        for orig_i in special_indices:
            it = items[orig_i]
            single_req = SynthesisRequest(
                text=it.text,
                voice_clone_prompt_base64=req.voices_base64.get(it.voice_key, "") if req.voices_base64 else "",
                speed=float(it.speed or 1.0),
                num_step=req.num_step,
                guidance_scale=req.guidance_scale,
                language=_resolve_request_language(req.language),
                instruct=it.instruct,
                t_shift=req.t_shift,
                layer_penalty_factor=req.layer_penalty_factor,
                class_temperature=req.class_temperature,
                position_temperature=req.position_temperature,
                denoise=req.denoise,
                fast_transfer=fast_transfer,
                supports_binary_stream=False,
            )
            single_res = _execute_generate(single_req)
            results[orig_i] = {"audio_base64": single_res.get("audio_base64", "")}

    qa_warnings_list = [qa_warnings_map[k] for k in sorted(qa_warnings_map)] if item_subtexts else []
    return {
        "success": True,
        "results": results,
        "sampling_rate": model.sampling_rate,
        "qa_warnings": qa_warnings_list,
        "perf_summary": perf_summary,
    }

def _run_async_worker(task_id: str, fn, req):
    try:
        import inspect
        sig = inspect.signature(fn)
        if "task_id" in sig.parameters:
            res = fn(req, task_id=task_id)
        else:
            res = fn(req)

        file_path = res.pop("_file_path", None) if isinstance(res, dict) else None
        with TASKS_LOCK:
            TASKS[task_id] = {
                "status": "completed",
                "result": res,
                "file_path": file_path
            }
    except Exception as e:
        with TASKS_LOCK:
            TASKS[task_id] = {"status": "failed", "error": str(e)}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@app.get("/")
@app.get("/health")
def health_check():
    if not torch.cuda.is_available():
        return {"status": "ready", "server_version": SERVER_BUILD_VERSION, "model_id": MODEL_REPO_ID, "gpu_info": "CPU", "sampling_rate": model.sampling_rate}
    if len(MODELS) >= 2:
        g_name = torch.cuda.get_device_name(0)
        f0, t0 = torch.cuda.mem_get_info(0)
        f1, t1 = torch.cuda.mem_get_info(1)
        gpu_str = f"2x {g_name} [Dual-GPU] (GPU0: {f0 / 1024**3:.1f}/{t0 / 1024**3:.1f}GB | GPU1: {f1 / 1024**3:.1f}/{t1 / 1024**3:.1f}GB free)"
    else:
        g_name = torch.cuda.get_device_name(0)
        f0, t0 = torch.cuda.mem_get_info(0)
        gpu_str = f"{g_name} ({f0 / 1024**3:.1f}GB / {t0 / 1024**3:.1f}GB free)"
    return {
        "status": "ready",
        "server_version": SERVER_BUILD_VERSION,
        "model_id": MODEL_REPO_ID,
        "gpu_info": gpu_str,
        "gpu_count": len(MODELS),
        "sampling_rate": model.sampling_rate
    }

@app.post("/submit_generate")
def submit_generate(req: SynthesisRequest):
    task_id = str(uuid.uuid4())
    with TASKS_LOCK:
        TASKS[task_id] = {"status": "processing"}
    threading.Thread(target=_run_async_worker, args=(task_id, _execute_generate, req), daemon=True).start()
    return {"success": True, "task_id": task_id}

@app.post("/submit_srt_batch")
def submit_srt_batch(req: SrtBatchRequest):
    task_id = str(uuid.uuid4())
    with TASKS_LOCK:
        TASKS[task_id] = {"status": "processing"}
    threading.Thread(target=_run_async_worker, args=(task_id, _execute_srt_batch, req), daemon=True).start()
    return {"success": True, "task_id": task_id}

@app.post("/submit_studio_batch")
def submit_studio_batch(req: StudioBatchRequest):
    task_id = str(uuid.uuid4())
    with TASKS_LOCK:
        TASKS[task_id] = {"status": "processing"}
    threading.Thread(target=_run_async_worker, args=(task_id, _execute_studio_batch, req), daemon=True).start()
    return {"success": True, "task_id": task_id}

@app.post("/generate_studio_batch")
def generate_studio_batch_sync(req: StudioBatchRequest):
    try:
        return _execute_studio_batch(req)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

@app.get("/task_status/{task_id}")
def get_task_status(task_id: str):
    with TASKS_LOCK:
        task = TASKS.get(task_id)
    if not task:
        return {"status": "failed", "error": "Task not found"}
    if task["status"] == "completed":
        return {"status": "completed", "result": task["result"]}
    elif task["status"] == "failed":
        return {"status": "failed", "error": task.get("error", "Unknown error")}
    else:
        return {"status": "processing"}

@app.get("/task_download/{task_id}")
def download_task_audio(task_id: str):
    with TASKS_LOCK:
        task = TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    file_path = task.get("file_path")
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio file not ready or not found")
    ext = os.path.splitext(file_path)[1].lstrip(".").lower()
    media_type = "audio/mpeg" if ext == "mp3" else "audio/flac"
    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=f"omnivoice_{task_id}.{ext}"
    )

@app.post("/task_clear/{task_id}")
def clear_task_status(task_id: str):
    with TASKS_LOCK:
        task = TASKS.pop(task_id, None)
    if task:
        file_path = task.get("file_path")
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass
    return {"success": True}

@app.post("/generate")
def generate_audio(req: SynthesisRequest):
    try:
        return _execute_generate(req)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

@app.post("/purge_cache")
def purge_gpu_cache():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    return {"success": True, "message": "GPU VRAM and cache purged successfully."}

def apply_studio_vocal_mastering(data: np.ndarray, sr: int) -> np.ndarray:
    """
    Studio-grade Vocal Chain:
    - 65Hz 2nd order Butterworth highpass (kills sub-rumble, plosives, DC)
    - 150Hz low-shelf (+2.5dB, warmth & chest resonance)
    - 450Hz peaking dip (-1.8dB, Q=1.2, removes room mud & boxiness)
    - 3300Hz peaking presence (+2.2dB, Q=1.1, diction & vocal clarity)
    - 10500Hz high-shelf (+1.8dB, air & silky sparkle)
    - 6800Hz sibilance taming (-1.8dB, Q=2.0)
    - RMS leveling to -19 LUFS (target RMS ~0.085) with tanh analog saturation
    """
    if len(data) == 0:
        return data
    y = data.astype(np.float64)
    nyq = 0.5 * sr

    # 1. High-pass filter 65Hz
    hp_f = min(65.0, nyq * 0.5)
    sos_hp = signal.butter(2, hp_f / nyq, btype='highpass', output='sos')
    y = signal.sosfilt(sos_hp, y)

    def biquad_peaking(x, f0, gain_db, q=1.0):
        if f0 >= nyq * 0.92:
            return x
        w0 = 2 * np.pi * f0 / sr
        alpha = np.sin(w0) / (2 * q)
        A = 10.0 ** (gain_db / 40.0)
        b0 = 1.0 + alpha * A
        b1 = -2.0 * np.cos(w0)
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * np.cos(w0)
        a2 = 1.0 - alpha / A
        return signal.lfilter([b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0], x)

    def biquad_lowshelf(x, f0, gain_db):
        if f0 >= nyq * 0.9:
            return x
        w0 = 2 * np.pi * f0 / sr
        A = 10.0 ** (gain_db / 40.0)
        alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)
        cos_w = np.cos(w0)
        sqrtA2alpha = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cos_w + sqrtA2alpha)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w)
        b2 = A * ((A + 1.0) - (A - 1.0) * cos_w - sqrtA2alpha)
        a0 = (A + 1.0) + (A - 1.0) * cos_w + sqrtA2alpha
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w)
        a2 = (A + 1.0) + (A - 1.0) * cos_w - sqrtA2alpha
        return signal.lfilter([b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0], x)

    def biquad_highshelf(x, f0, gain_db):
        if f0 >= nyq * 0.92:
            return x
        w0 = 2 * np.pi * f0 / sr
        A = 10.0 ** (gain_db / 40.0)
        alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)
        cos_w = np.cos(w0)
        sqrtA2alpha = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w + sqrtA2alpha)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w - sqrtA2alpha)
        a0 = (A + 1.0) - (A - 1.0) * cos_w + sqrtA2alpha
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w)
        a2 = (A + 1.0) - (A - 1.0) * cos_w - sqrtA2alpha
        return signal.lfilter([b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0], x)

    # 2. Warmth & Chest Resonance (+2.5dB at 150Hz)
    y = biquad_lowshelf(y, min(150.0, nyq * 0.4), 2.5)

    # 3. Anti-Mud Scoop (-1.8dB at 450Hz, Q=1.2)
    y = biquad_peaking(y, min(450.0, nyq * 0.5), -1.8, q=1.2)

    # 4. Vocal Diction & Presence (+2.2dB at 3300Hz, Q=1.1)
    y = biquad_peaking(y, min(3300.0, nyq * 0.8), 2.2, q=1.1)

    # 5. Air & Silk (+1.8dB at 10500Hz)
    if nyq > 8000:
        y = biquad_highshelf(y, min(10500.0, nyq * 0.88), 1.8)

    # 6. De-esser sibilance taming (notch at 6800Hz)
    if nyq > 7200:
        y = biquad_peaking(y, 6800.0, -1.8, q=2.0)

    # 7. RMS Normalization & Soft-knee Peak Limiting
    rms = float(np.sqrt(np.mean(y**2)))
    target_rms = 0.085
    if rms > 1e-4:
        y = y * (target_rms / rms)
    max_val = np.max(np.abs(y))
    if max_val > 0.92:
        y = 0.92 * np.tanh(y / 0.92)

    return y.astype(np.float32)

def _separate_vocals_from_music(data: np.ndarray, sr: int):
    """
    Tách giọng nói sạch (Vocal Stem) khỏi nhạc nền / tạp âm trước khi Whisper ASR & Clone Voice.
    - Ưu tiên AI Demucs (htdemucs two-stems) trên GPU Colab/Kaggle.
    - Dự phòng DSP Spectral Gate nếu Demucs chưa sẵn sàng trong runtime.
    """
    y = np.asarray(data, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1).astype(np.float32)
    orig_len = len(y)
    if sr <= 0 or orig_len < int(0.4 * max(1, sr)):
        return y, False

    sep_model = None
    try:
        import math
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        sep_model = get_model("htdemucs")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sep_model.to(device).eval()
        sep_sr = int(getattr(sep_model, "samplerate", 44100))
        num_ch = int(getattr(sep_model, "audio_channels", 2))

        y_work = y
        if sr != sep_sr:
            g = math.gcd(int(sr), sep_sr)
            y_work = signal.resample_poly(y, sep_sr // g, int(sr) // g).astype(np.float32)

        wav_t = torch.from_numpy(y_work).to(device=device, dtype=torch.float32)
        wav_t = wav_t.unsqueeze(0).unsqueeze(0).repeat(1, num_ch, 1)
        with torch.no_grad():
            sources = apply_model(sep_model, wav_t, shifts=1, split=True, overlap=0.25, progress=False)
        vocal_idx = sep_model.sources.index("vocals") if "vocals" in getattr(sep_model, "sources", []) else -1
        vocals_np = sources[0, vocal_idx].mean(dim=0).detach().cpu().numpy().astype(np.float32)

        if sep_sr != sr:
            g = math.gcd(int(sr), sep_sr)
            vocals_np = signal.resample_poly(vocals_np, int(sr) // g, sep_sr // g).astype(np.float32)

        if len(vocals_np) > orig_len:
            vocals_np = vocals_np[:orig_len]
        elif len(vocals_np) < orig_len:
            vocals_np = np.pad(vocals_np, (0, orig_len - len(vocals_np)))

        if float(np.sqrt(np.mean(vocals_np ** 2))) > 1e-4:
            print(f"🎵 [AI Demucs] Đã tách sạch giọng nói khỏi nhạc nền ({orig_len / sr:.2f}s).")
            return vocals_np, True
    except Exception as demucs_err:
        print(f"⚠️ [Demucs Notice] Chuyển sang bộ lọc DSP giảm nhạc nền ({demucs_err}).")
    finally:
        if sep_model is not None:
            del sep_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        nyq = sr * 0.5
        if nyq > 120:
            sos = signal.butter(4, 90.0 / nyq, btype="highpass", output="sos")
            y_hp = signal.sosfiltfilt(sos, y).astype(np.float32)
        else:
            y_hp = y
        nperseg = min(1024, max(256, len(y_hp) // 4))
        _, _, Zxx = signal.stft(y_hp, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        mag = np.abs(Zxx)
        if mag.shape[1] >= 4:
            noise_floor = np.percentile(mag, 18, axis=1, keepdims=True)
            gain = np.clip((mag - 1.35 * noise_floor) / (mag + 1e-8), 0.15, 1.0)
            _, y_clean = signal.istft(Zxx * gain, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
            y_clean = y_clean.astype(np.float32)
            if len(y_clean) > orig_len:
                y_clean = y_clean[:orig_len]
            elif len(y_clean) < orig_len:
                y_clean = np.pad(y_clean, (0, orig_len - len(y_clean)))
            if float(np.sqrt(np.mean(y_clean ** 2))) > 1e-4:
                return y_clean, True
    except Exception:
        pass
    return y, False


def _smart_process_audio_and_align(raw_bytes: bytes, ext: str = "wav", user_text: str = "", smart_trim: bool = True, smart_trim_head: bool = True, smart_trim_tail: bool = True, auto_transcribe: bool = True, normalize_rms: bool = True, studio_mastering: bool = True, separate_vocals: bool = True):
    import tempfile
    tmp_path = None
    asr_tmp_path = None
    try:
        ext = ext or "wav"
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as f:
            f.write(raw_bytes)
            tmp_path = f.name

        data, sr = sf.read(tmp_path)
        if data.ndim > 1:
            data = np.mean(data, axis=1)  # Mono
        orig_duration = float(len(data) / sr)

        vocals_separated = False
        asr_input_path = tmp_path
        if separate_vocals:
            data, vocals_separated = _separate_vocals_from_music(data, sr)
            if vocals_separated:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as vf:
                    asr_tmp_path = vf.name
                sf.write(asr_tmp_path, data.astype(np.float32), sr, format="WAV")
                asr_input_path = asr_tmp_path

        transcribed_text = user_text.strip() if user_text else ""
        cutoff_head_sec = 0.0
        cutoff_tail_sec = 0.0
        first_word_start = 0.0
        last_word_end = orig_duration

        # 1. ASR & Alignment via Whisper on Colab GPU
        if auto_transcribe or not transcribed_text:
            if hasattr(model, '_asr_pipe') and model._asr_pipe is not None:
                try:
                    try:
                        asr_res = model._asr_pipe(asr_input_path, return_timestamps="word", generate_kwargs={"language": "vietnamese"})
                    except TypeError:
                        asr_res = model._asr_pipe(asr_input_path, return_timestamps="word")
                    if isinstance(asr_res, dict):
                        transcribed_text = asr_res.get("text", "").strip()
                        chunks = asr_res.get("chunks", [])
                        if chunks:
                            first_idx = 0
                            # Phát hiện mảnh vụn/âm ngắt cụt tàn dư của câu trước ở đầu file
                            if len(chunks) > 1:
                                ts0 = chunks[0].get("timestamp")
                                ts1 = chunks[1].get("timestamp")
                                if ts0 and ts1 and ts0[0] is not None and ts0[1] is not None and ts1[0] is not None:
                                    dur0 = ts0[1] - ts0[0]
                                    gap01 = ts1[0] - ts0[1]
                                    # Mảnh cụt lọt vào (thời lượng < 0.22s và khoảng ngắt trước câu chính > 0.22s)
                                    if dur0 < 0.22 and gap01 > 0.22:
                                        first_idx = 1

                            ts_first = chunks[first_idx].get("timestamp")
                            if ts_first and ts_first[0] is not None:
                                first_word_start = float(ts_first[0])
                                if first_idx > 0:
                                    transcribed_text = " ".join([c.get("text", "").strip() for c in chunks[first_idx:]]).strip()

                            last_chunk = chunks[-1]
                            ts_last = last_chunk.get("timestamp")
                            if ts_last and len(ts_last) >= 2 and ts_last[1] is not None:
                                last_word_end = float(ts_last[1])
                except Exception as asr_e:
                    print(f"ASR word timestamps notice: {asr_e}")
                    try:
                        transcribed_text = model.transcribe(asr_input_path)
                    except Exception as asr_e2:
                        print(f"ASR fallback notice: {asr_e2}")

        # 2. Smart Boundary Trimming (Đầu & Cuối câu)
        trimmed_data = data
        if orig_duration > 1.0:
            do_head = smart_trim and smart_trim_head
            do_tail = smart_trim and smart_trim_tail

            start_sample = 0
            end_sample = len(trimmed_data)

            # Smart Tail Trim (loại bỏ âm cụt/dở dang cuối câu)
            if do_tail:
                target_end_sec = min(orig_duration, last_word_end + 0.12)
                if target_end_sec < orig_duration - 0.15:
                    end_sample = int(target_end_sec * sr)
                    cutoff_tail_sec = orig_duration - (end_sample / sr)

            # Smart Head Trim (loại bỏ dở dang/tạp âm/mảnh câu trước ở đầu)
            if do_head and first_word_start > 0.15:
                # Giữ lại 60ms thở nhẹ tự nhiên trước phụ âm/nguyên âm đầu
                target_start_sec = max(0.0, first_word_start - 0.06)
                if target_start_sec > 0.10:
                    start_sample = int(target_start_sec * sr)
                    cutoff_head_sec = start_sample / sr

            if start_sample > 0 or end_sample < len(trimmed_data):
                trimmed_data = trimmed_data[start_sample:end_sample]

            # Micro fade-in and fade-out (15ms) chống pop/click
            fade_len = int(0.015 * sr)
            if len(trimmed_data) > fade_len * 2:
                fade_in = np.linspace(0.0, 1.0, fade_len)
                trimmed_data[:fade_len] = trimmed_data[:fade_len] * fade_in
                fade_out = np.linspace(1.0, 0.0, fade_len)
                trimmed_data[-fade_len:] = trimmed_data[-fade_len:] * fade_out

        # 3. AI Studio Vocal Mastering (Warmth, mud scoop, diction clarity, air sparkle, de-essing, limiter)
        if studio_mastering:
            trimmed_data = apply_studio_vocal_mastering(trimmed_data, sr)
        elif normalize_rms:
            rms = float(np.sqrt(np.mean(trimmed_data**2)))
            target_rms = 0.08
            if rms > 1e-4:
                trimmed_data = trimmed_data * (target_rms / rms)
            trimmed_data = np.clip(trimmed_data, -0.99, 0.99)

        final_duration = float(len(trimmed_data) / sr)

        out_buf = io.BytesIO()
        sf.write(out_buf, trimmed_data.astype(np.float32), sr, format="WAV")
        out_buf.seek(0)
        clean_audio_b64 = base64.b64encode(out_buf.read()).decode("utf-8")

        total_cutoff = round(cutoff_head_sec + cutoff_tail_sec, 2)
        return {
            "success": True,
            "ref_text": transcribed_text,
            "clean_audio_base64": clean_audio_b64,
            "original_duration": round(orig_duration, 2),
            "trimmed_duration": round(final_duration, 2),
            "cutoff_removed_sec": total_cutoff,
            "cutoff_head_sec": round(cutoff_head_sec, 2),
            "cutoff_tail_sec": round(cutoff_tail_sec, 2),
            "word_count": len(transcribed_text.split()) if transcribed_text else 0,
            "studio_mastering_applied": bool(studio_mastering),
            "vocals_separated": bool(vocals_separated)
        }
    finally:
        for _p in (tmp_path, asr_tmp_path):
            if _p and os.path.exists(_p):
                try:
                    os.remove(_p)
                except Exception:
                    pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@app.post("/smart_prepare_voice")
def smart_prepare_voice(req: SmartPrepareVoiceRequest):
    try:
        raw_bytes = base64.b64decode(req.ref_audio_base64)
        ext = req.ref_audio_ext or "wav"
        return _smart_process_audio_and_align(
            raw_bytes=raw_bytes,
            ext=ext,
            user_text=req.ref_text or "",
            smart_trim=req.smart_trim if req.smart_trim is not None else True,
            smart_trim_head=req.smart_trim_head if hasattr(req, 'smart_trim_head') and req.smart_trim_head is not None else True,
            smart_trim_tail=req.smart_trim_tail if hasattr(req, 'smart_trim_tail') and req.smart_trim_tail is not None else True,
            auto_transcribe=req.auto_transcribe if req.auto_transcribe is not None else True,
            normalize_rms=req.normalize_rms if req.normalize_rms is not None else True,
            studio_mastering=req.studio_mastering if req.studio_mastering is not None else True,
            separate_vocals=req.separate_vocals if hasattr(req, 'separate_vocals') and req.separate_vocals is not None else True
        )
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/create_voice")
def create_voice(req: CreateVoiceRequest):
    import tempfile
    tmp_path = None
    try:
        raw_bytes = base64.b64decode(req.ref_audio_base64)
        ext = req.ref_audio_ext or "wav"

        final_text = req.ref_text.strip() if req.ref_text and req.ref_text.strip() else None
        do_sep = req.separate_vocals if hasattr(req, 'separate_vocals') and req.separate_vocals is not None else True
        if req.smart_trim or do_sep:
            prep_res = _smart_process_audio_and_align(
                raw_bytes=raw_bytes,
                ext=ext,
                user_text=final_text or "",
                smart_trim=bool(req.smart_trim),
                smart_trim_head=req.smart_trim_head if hasattr(req, 'smart_trim_head') and req.smart_trim_head is not None else True,
                smart_trim_tail=req.smart_trim_tail if hasattr(req, 'smart_trim_tail') and req.smart_trim_tail is not None else True,
                auto_transcribe=(not final_text),
                normalize_rms=req.normalize_rms if req.normalize_rms is not None else True,
                studio_mastering=req.studio_mastering if req.studio_mastering is not None else True,
                separate_vocals=do_sep
            )
            if prep_res.get("success"):
                raw_bytes = base64.b64decode(prep_res["clean_audio_base64"])
                ext = "wav"
                if not final_text and prep_res.get("ref_text"):
                    final_text = prep_res["ref_text"]

        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as f:
            f.write(raw_bytes)
            tmp_path = f.name

        with torch.inference_mode():
            prompt = model.create_voice_clone_prompt(
                ref_audio=tmp_path,
                ref_text=final_text
            )

        out_buf = io.BytesIO()
        torch.save(prompt, out_buf)
        out_buf.seek(0)
        prompt_b64 = base64.b64encode(out_buf.read()).decode("utf-8")

        return {
            "success": True,
            "voice_name": req.voice_name,
            "prompt_base64": prompt_b64,
            "ref_text": final_text or ""
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass

@app.post("/generate_srt_batch")
def generate_srt_batch(req: SrtBatchRequest):
    try:
        return _execute_srt_batch(req)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

# ==============================================================================
# BƯỚC 4: Chạy Server ngầm & Khởi tạo Cloudflare Tunnel (Chống trùng cổng 100%)
# ==============================================================================
import socket
import shutil
import urllib.request

@app.get("/")
def root_status():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return {
        "status": "ready",
        "server_version": SERVER_BUILD_VERSION,
        "model_id": MODEL_REPO_ID,
        "service": "G-OmniVoice Studio (VN · EN) Kaggle Dual-GPU Cloud Server",
        "gpu": f"{len(MODELS)}x {gpu_name}",
        "message": "G-OmniVoice Studio (VN · EN) Kaggle Server đang hoạt động tốt! Hãy dán đường link trycloudflare.com này vào Tool Desktop và bấm 'Kết nối GPU'."
    }

def _find_available_port(start_port: int = 8000, max_tries: int = 50) -> int:
    for p in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

# 1. Dọn dẹp các tiến trình cloudflared cũ tránh xung đột tunnel
try:
    subprocess.run(["pkill", "-9", "-f", "cloudflared"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
except Exception:
    pass

# 2. Tự động chọn cổng trống (tránh 100% lỗi [Errno 98] address already in use khi chạy lại cell)
API_PORT = _find_available_port(8000)
if API_PORT != 8000:
    print(f"ℹ️ Cổng 8000 đang được giữ bởi phiên trước -> Tự động chuyển sang cổng trống: {API_PORT} (Hoạt động bình thường, không xung đột!)")
else:
    print(f"✅ Đã cấp phát cổng máy chủ nội bộ: {API_PORT}")

def run_api():
    nest_asyncio.apply()
    uvicorn.run(app, host="127.0.0.1", port=API_PORT, log_level="warning")

threading.Thread(target=run_api, daemon=True).start()

# 3. Chờ xác nhận máy chủ FastAPI nội bộ phản hồi /health trước khi mở Cloudflare Tunnel
for _ in range(20):
    time.sleep(0.5)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{API_PORT}/health", timeout=2) as r:
            if r.status == 200:
                break
    except Exception:
        pass

def _terminate_tunnel_proc(proc):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _wait_for_tunnel_ready(url: str, max_wait_s: float = 25.0, proc=None) -> bool:
    """Xác thực thực tế bản ghi DNS (1.1.1.1 + dns.google) VÀ phản hồi JSON /health == ready trước khi chấp nhận link."""
    import json as _json
    import urllib.parse as _up
    host = _up.urlparse(url).hostname
    deadline = time.time() + max_wait_s
    time.sleep(1.8)
    doh_urls = (
        f"https://1.1.1.1/dns-query?name={host}&type=A",
        f"https://dns.google/resolve?name={host}&type=A",
    ) if host else ()
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        dns_ready = False
        for d_url in doh_urls:
            try:
                doh_req = urllib.request.Request(d_url, headers={"Accept": "application/dns-json"})
                with urllib.request.urlopen(doh_req, timeout=3) as dr:
                    if dr.status == 200:
                        payload = _json.loads(dr.read().decode("utf-8", errors="ignore"))
                        if any(ans.get("type") in (1, 5, 28) for ans in (payload.get("Answer") or [])):
                            dns_ready = True
                            break
            except Exception:
                continue
        if dns_ready:
            try:
                h_req = urllib.request.Request(
                    f"{url}/health",
                    headers={
                        "X-Pinggy-No-Screen": "1",
                        "User-Agent": "G-OmniVoice-HealthCheck/1.0",
                    },
                )
                with urllib.request.urlopen(h_req, timeout=5) as hr:
                    if hr.status == 200:
                        h_data = _json.loads(hr.read().decode("utf-8", errors="ignore"))
                        if isinstance(h_data, dict) and h_data.get("status") == "ready":
                            return True
            except Exception:
                pass
        time.sleep(1.5)
    return False


def _start_cloudflare_tunnel(port: int, protocols=None, verify_wait_s: float = 25.0):
    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        print("ℹ️ Không tìm thấy cloudflared, đang tải trực tiếp binary dự phòng...")
        try:
            cf_bin = "/usr/local/bin/cloudflared"
            urllib.request.urlretrieve(
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                cf_bin
            )
            os.chmod(cf_bin, 0o755)
        except Exception as dl_err:
            print(f"❌ Không thể tải cloudflared: {dl_err}")
            return None, None

    if protocols is None:
        protocols = ["http2", "http2", "auto", "quic"]
    url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    nxdomain_failures = 0

    for attempt_idx, proto in enumerate(protocols, start=1):
        try:
            subprocess.run(["pkill", "-9", "-f", "cloudflared"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

        for _lf in ("cloudflare.log", "cloudflare_stderr.log"):
            if os.path.exists(_lf):
                try:
                    os.remove(_lf)
                except Exception:
                    pass

        cmd = [
            cf_bin, "tunnel",
            "--no-autoupdate",
            "--protocol", proto,
            "--url", f"http://127.0.0.1:{port}",
            "--logfile", "cloudflare.log",
        ]
        print(f"Đang khởi tạo đường hầm Cloudflare (lần {attempt_idx}/{len(protocols)}, protocol={proto})...")
        err_file = open("cloudflare_stderr.log", "w", encoding="utf-8", errors="ignore")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=err_file
        )

        found_url = None
        for _ in range(70):  # Chờ tối đa 35 giây để nhận URL từ log
            time.sleep(0.5)
            for _lf in ("cloudflare.log", "cloudflare_stderr.log"):
                if os.path.exists(_lf):
                    try:
                        with open(_lf, "r", encoding="utf-8", errors="ignore") as f:
                            matches = url_pattern.findall(f.read())
                            if matches:
                                found_url = matches[0]
                                break
                    except Exception:
                        pass
            if found_url:
                break
            if proc.poll() is not None:
                break

        try:
            err_file.close()
        except Exception:
            pass

        if found_url:
            print(f"⏳ Đang kiểm tra DNS sống & /health cho {found_url} (tối đa {int(verify_wait_s)}s)...")
            if _wait_for_tunnel_ready(found_url, max_wait_s=verify_wait_s, proc=proc):
                return proc, found_url
            nxdomain_failures += 1
            print(f"⚠️ Link Cloudflare '{found_url}' bị NXDOMAIN / chưa phản hồi /health -> hủy link hỏng!")
            _terminate_tunnel_proc(proc)
            if nxdomain_failures >= 2:
                print("⚠️ Cloudflare Quick Tunnel (trycloudflare.com) đang bị lỗi phát hành DNS liên tiếp -> chuyển sang đường hầm dự phòng!")
                break
        else:
            _terminate_tunnel_proc(proc)

        if attempt_idx < len(protocols):
            is_rate_limited = False
            for _lf in ("cloudflare_stderr.log", "cloudflare.log"):
                if os.path.exists(_lf):
                    try:
                        with open(_lf, "r", encoding="utf-8", errors="ignore") as _rf:
                            _txt_low = _rf.read().lower()
                            if "429" in _txt_low or "too many requests" in _txt_low or "tunnelstore request failed" in _txt_low:
                                is_rate_limited = True
                                break
                    except Exception:
                        pass
            if is_rate_limited:
                wait_s = min(20, 6 + (attempt_idx - 1) * 4) + (attempt_idx % 3)
                print(f"⚠️ Lần {attempt_idx}/{len(protocols)} gặp giới hạn 429 Too Many Requests từ Cloudflare, chờ {wait_s} giây để hạ tải rồi thử lại...")
            else:
                wait_s = 3
                print(f"⚠️ Lần {attempt_idx}/{len(protocols)} chưa lấy được link Cloudflare sống, đang thử lại sau {wait_s} giây...")
            time.sleep(wait_s)

    return None, None


def _start_ssh_fallback_tunnel(port: int):
    """Đường hầm HTTPS dự phòng 0 cần tài khoản / 0 token qua SSH (localhost.run -> serveo.net -> pinggy.io)."""
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        print("⚠️ Không tìm thấy lệnh ssh cho đường hầm dự phòng.")
        return None, None, ""

    providers = [
        (
            "localhost.run",
            [
                ssh_bin, "-T",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "TCPKeepAlive=yes",
                "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=4",
                "-o", "ConnectTimeout=12",
                "-o", "ExitOnForwardFailure=yes",
                "-R", f"80:127.0.0.1:{port}",
                "nokey@localhost.run",
            ],
            re.compile(r"https://[a-zA-Z0-9-]+\.lhr\.life"),
        ),
        (
            "serveo.net",
            [
                ssh_bin, "-T",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "TCPKeepAlive=yes",
                "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=4",
                "-o", "ConnectTimeout=12",
                "-o", "ExitOnForwardFailure=yes",
                "-R", f"80:127.0.0.1:{port}",
                "serveo.net",
            ],
            re.compile(r"https://[a-zA-Z0-9-]+\.(?:serveo\.net|serveousercontent\.com)"),
        ),
        (
            "pinggy.io",
            [
                ssh_bin, "-T", "-p", "443",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "TCPKeepAlive=yes",
                "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=4",
                "-o", "ConnectTimeout=12",
                "-o", "ExitOnForwardFailure=yes",
                f"-R0:127.0.0.1:{port}",
                "a.pinggy.io",
            ],
            re.compile(r"https://[a-zA-Z0-9-]+\.a\.free\.pinggy\.link"),
        ),
    ]

    for prov_name, cmd, url_re in providers:
        log_path = f"fallback_{prov_name.replace('.', '_')}.log"
        if os.path.exists(log_path):
            try:
                os.remove(log_path)
            except Exception:
                pass
        print(f"🔄 Đang khởi tạo đường hầm HTTPS dự phòng ({prov_name})...")
        lf = open(log_path, "w", encoding="utf-8", errors="ignore")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        found_url = None
        for _ in range(40):  # Chờ tối đa 20 giây để nhận link
            time.sleep(0.5)
            try:
                with open(log_path, "r", encoding="utf-8", errors="ignore") as rf:
                    matches = url_re.findall(rf.read())
                    if matches:
                        found_url = matches[0]
                        break
            except Exception:
                pass
            if proc.poll() is not None:
                break

        if found_url:
            print(f"⏳ Đang xác thực DNS & /health cho link dự phòng {found_url}...")
            if _wait_for_tunnel_ready(found_url, max_wait_s=20.0, proc=proc):
                proc._keep_log = lf
                return proc, found_url, prov_name
            print(f"⚠️ Link dự phòng '{found_url}' ({prov_name}) chưa phản hồi /health -> thử kênh khác...")
        _terminate_tunnel_proc(proc)
        try:
            lf.close()
        except Exception:
            pass

    return None, None, ""


def _start_public_tunnel(port: int):
    """Khởi tạo đường hầm HTTPS công khai đã xác thực sống 100% (/health == ready): Cloudflare -> SSH Fallbacks -> Cloudflare đợt 2."""
    proc, url = _start_cloudflare_tunnel(port, protocols=["http2", "http2", "auto", "quic"], verify_wait_s=25.0)
    if url:
        return proc, url, "Cloudflare"

    proc, url, prov = _start_ssh_fallback_tunnel(port)
    if url:
        return proc, url, prov

    print("🔄 Đang thử lại Cloudflare Tunnel đợt cuối (6 lượt giãn nhịp)...")
    proc, url = _start_cloudflare_tunnel(port, protocols=["http2", "auto", "quic", "http2", "auto", "auto"], verify_wait_s=28.0)
    if url:
        return proc, url, "Cloudflare"

    return None, None, ""


def _keep_alive_tunnel_watchdog(port: int, proc, cur_url: str, cur_provider: str):
    """
    Watchdog giữ ấm đường hầm (ping /health mỗi 20s) & Tự động hồi sinh link mới nếu Serveo/Localhost.run/Cloudflare
    bị rớt 502 giữa phiên mà KHÔNG phải tải lại GPU T4 x2.
    """
    fail_streak = 0
    while True:
        time.sleep(20)
        alive = False
        if proc is not None and proc.poll() is None:
            try:
                hdrs = {"X-Pinggy-No-Screen": "1"} if "pinggy." in (cur_url or "").lower() else {}
                req_h = urllib.request.Request(f"{cur_url}/health", headers=hdrs)
                with urllib.request.urlopen(req_h, timeout=8) as resp:
                    if getattr(resp, "status", 0) == 200:
                        alive = True
            except Exception:
                alive = False
        if alive:
            fail_streak = 0
            continue
        fail_streak += 1
        if (proc is not None and proc.poll() is not None) or fail_streak >= 3:
            print(f"\n⚠️ [Tunnel Watchdog] Đường hầm [{cur_provider}] ({cur_url}) bị gián đoạn / HTTP 502 -> đang tự khởi tạo link mới (giữ nguyên GPU T4 x2)...")
            _terminate_tunnel_proc(proc)
            new_proc, new_url, new_prov = _start_public_tunnel(port)
            if new_url:
                proc, cur_url, cur_provider = new_proc, new_url, new_prov
                fail_streak = 0
                print("\n" + "=" * 65)
                print(f"♻️ ĐÃ HỒI SINH ĐƯỜNG HẦM THÀNH CÔNG! [{cur_provider}] ({len(MODELS)}x GPU vẫn giữ nguyên)")
                print(f"👉 DÁN LINK MỚI NÀY VÀO TOOL DESKTOP: {cur_url}")
                print("=" * 65 + "\n")
            else:
                print("❌ [Tunnel Watchdog] Chưa khởi tạo được link mới, sẽ tự thử lại sau 20 giây...")
                fail_streak = 0


tunnel_proc, public_url, tunnel_provider = _start_public_tunnel(API_PORT)

if public_url:
    print("\n" + "=" * 65)
    print(f"🚀 ĐÃ KHỞI ĐỘNG G-OMNIVOICE KAGGLE GPU SERVER THÀNH CÔNG [{tunnel_provider}] ({len(MODELS)}x GPU · g-group-ai-lab/g-omnivoice)!")
    print(f"👉 DÁN LINK NÀY VÀO TOOL DESKTOP: {public_url}")
    print("=" * 65 + "\n")
    print("✅ Đường hầm đã vượt qua kiểm tra DNS sống & /health == 200 OK (Watchdog giữ ấm 20s + tự hồi sinh đang bật).")
    print("⏳ Server đang chạy ngầm... Giữ tab Kaggle mở để sử dụng GPU.")
    try:
        _keep_alive_tunnel_watchdog(API_PORT, tunnel_proc, public_url, tunnel_provider)
    except KeyboardInterrupt:
        print("Đã dừng server.")
        _terminate_tunnel_proc(tunnel_proc)
else:
    print("❌ Lỗi: Không thể khởi tạo đường hầm công khai sống sau 10 lần thử Cloudflare + 3 kênh dự phòng (localhost.run / serveo / pinggy).")
    print("📋 Chi tiết log Cloudflare (20 dòng cuối):")
    _has_log = False
    for _lf in ("cloudflare.log", "cloudflare_stderr.log"):
        if os.path.exists(_lf):
            try:
                with open(_lf, "r", encoding="utf-8", errors="ignore") as _f:
                    _lines = [ln.rstrip() for ln in _f.readlines() if ln.strip()]
                if _lines:
                    _has_log = True
                    print(f"--- {_lf} ---")
                    for _ln in _lines[-20:]:
                        print(_ln)
            except Exception:
                pass
    if not _has_log:
        print("(Không ghi nhận được log từ tiến trình cloudflared)")
    print("💡 Gợi ý: Nếu Cloudflare đang báo '429 Too Many Requests' hoặc NXDOMAIN trên IP Kaggle này, hãy bật 'Session options -> Factory reset' trên Kaggle để đổi máy ảo mới rồi chạy lại.")
