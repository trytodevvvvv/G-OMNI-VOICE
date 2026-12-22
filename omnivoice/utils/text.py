import re
#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.        (authors:  Han Zhu)
#
# See ../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Text processing utilities for TTS inference.

Provides:
- ``chunk_text_punctuation()``: Splits long text into model-friendly chunks at
  sentence boundaries, with abbreviation-aware punctuation splitting.
- ``add_punctuation()``: Appends missing end punctuation (Chinese or English).
"""

from typing import List, Optional


MAJOR_SENTENCE_PUNCTUATION = set(".!?。！？\n\r…")
CLAUSE_PUNCTUATION = set(",;:，；：~、·—–")
SPLIT_PUNCTUATION = MAJOR_SENTENCE_PUNCTUATION | CLAUSE_PUNCTUATION
CLOSING_MARKS = {'"', "'", "）", ")", "]", "}", "》", ">", "」", "』", "】", "”", "’", "〉", "〕"}

END_PUNCTUATION = {
    ";",
    ":",
    ",",
    ".",
    "!",
    "?",
    "…",
    ")",
    "]",
    "}",
    '"',
    "'",
    '"',
    "'",
    "；",
    "：",
    "，",
    "。",
    "！",
    "？",
    "、",
    "……",
    "）",
    "】",
    '"',
    "'",
}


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
    """Returns True if a space should be inserted between two text segments."""
    if not a or not b:
        return False
    if a[-1].isspace() or b[0].isspace():
        return False
    c1 = a[-1]
    c2 = b[0]

    # Dấu câu toàn giác CJK (tiếng Trung/tiếng Nhật) đã có độ rộng khoảng cách tự nhiên
    # Lưu ý: KHÔNG đưa '—' / '–' vào đây để tránh dính chữ tiếng Việt (vd: 'Martin Palermo —tác giả')
    fullwidth_cjk_punct = set("。，、！？：；（）「」『』【】《》〈〉〔〕“”‘’…·～")
    if c1 in fullwidth_cjk_punct or c2 in fullwidth_cjk_punct:
        return False

    # Chữ Hán (Hanzi, Hán cổ Ext-A) và chữ Nhật (Kana/Kanji) không dùng dấu cách giữa các từ
    is_cj1 = ('\u4e00' <= c1 <= '\u9fff') or ('\u3400' <= c1 <= '\u4dbf') or ('\u3040' <= c1 <= '\u30ff')
    is_cj2 = ('\u4e00' <= c2 <= '\u9fff') or ('\u3040' <= c2 <= '\u30ff') or ('\u3400' <= c2 <= '\u4dbf')
    if is_cj1 and is_cj2:
        return False
    if (is_cj1 and c2 in fullwidth_cjk_punct) or (c1 in fullwidth_cjk_punct and is_cj2):
        return False

    # Tiếng Hàn (Hangul), tiếng Việt, tiếng Anh và các ngôn ngữ khác bắt buộc phải có dấu cách
    return True


def is_cjk_or_korean(text: str) -> bool:
    """Kiểm tra văn bản có chứa ký tự tiếng Hàn (Hangul), tiếng Trung, hoặc tiếng Nhật."""
    if not text:
        return False
    return any(
        ('\u3040' <= c <= '\u30ff') or  # Japanese Kana
        ('\u4e00' <= c <= '\u9fff') or  # CJK Unified Ideographs (Main)
        ('\u3400' <= c <= '\u4dbf') or  # CJK Unified Ideographs Extension A (Classical/Rare)
        ('\u31f0' <= c <= '\u31ff') or  # Katakana Phonetic Extensions
        ('\uac00' <= c <= '\ud7af') or  # Korean Hangul Syllables
        ('\u1100' <= c <= '\u11ff') or  # Korean Hangul Jamo
        ('\u3130' <= c <= '\u318f')     # Korean Compatibility Jamo
        for c in text
    )


def _split_into_sentences(text: str) -> List[str]:
    """Splits raw text into full sentences based on major sentence boundaries."""
    sentences = []
    current = []
    tokens = list(text)
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        # Attach stray closing marks / punct at start of a block to previous sentence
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
                            # Chỉ áp dụng cho chữ cái ASCII in hoa thuần (A-Z) và không đứng sau từ tiếng Việt / giải đấu
                            # (tránh nhận nhầm 'Đông Nam Á.', 'châu Á.', 'nước Ý.', 'Serie A.', 'bảng A.', 'chú ý.')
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
                # Consume any trailing closing marks or quotes into the current sentence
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


# Các từ đứng trước chữ cái đơn (vd: 'Đông Nam Á.', 'Serie A.', 'bảng B.') xác nhận đó KHÔNG phải tên lót viết tắt kiểu 'John F. Kennedy'
_VN_NON_INITIAL_PREV_WORDS = {
    "châu", "nam", "bắc", "đông", "tây", "nước", "tuyển", "đội", "bảng", "hạng", "nhóm",
    "serie", "như", "chú", "đúng", "vừa", "theo", "tại", "ở", "của", "về", "sang", "tới",
    "đến", "khu", "vùng", "lô", "cổng", "tòa", "nhà", "phòng", "lớp", "số", "mục", "phần",
    "cỡ", "loại", "hình", "chữ", "điểm", "góc", "mặt", "bên", "phía", "nhánh", "cánh",
    "cấp", "bậc", "đợt", "ca", "kỳ", "mùa", "giải", "vòng", "trận",
}

# Các từ thuộc chuỗi số/năm tiếng Việt — khóa nguyên tử khi tách vế dài để TUYỆT ĐỐI không cắt đôi con số (vd: 'hai nghìn không | trăm mười bảy')
_VN_NUMBER_CHAIN_WORDS = {
    "từ", "đến", "tới", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm",
    "sáu", "bảy", "tám", "chín", "mười", "mươi", "linh", "lẻ", "trăm", "nghìn",
    "ngàn", "triệu", "tỷ", "tỉ", "phẩy", "chấm", "không", "ngày", "tháng", "mùng",
}

# Các từ không được nằm chơ vơ ở cuối mảnh khi buộc phải ngắt vế câu quá dài theo khoảng trắng
# (tránh cắt đôi cụm 'ngày sáu tháng | mười hai', 'toàn văn phán | quyết', 'cầu thủ | dự bị', 'một | đều', 'cựu | giám đốc')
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
                split_pos = pos + 1  # Ngắt ngay trước liên từ để bảo toàn trọn vẹn vế câu
                # Tránh tách ngay trước 'sau đó' / 'trước đó' nếu tạo mảnh quá ngắn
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
            # Nếu chưa hết câu và từ cuối bị chơ vơ (vd: 'ngày sáu tháng | mười hai' hoặc cắt đôi chuỗi năm 'hai nghìn không | trăm mười bảy'),
            # lùi về ranh giới tự nhiên; riêng chuỗi từ số tiếng Việt cho phép lùi sâu tới 40 từ để bảo toàn nguyên khối con số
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
    """Splits an oversized single sentence (> chunk_len) by clause punctuation, then conjunctions/words."""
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

    # Tránh rớt lại 1 mảnh đuôi quá ngắn (< 40 ký tự) khi cắt câu dài theo dấu phẩy
    min_tail = 24 if is_cjk_or_korean(sentence) else 40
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
    Chia văn bản theo cụm hơi tối ưu cho đọc diễn cảm (Sentence & Breath-Unit Chunking):
    - Tôn trọng tuyệt đối ranh giới xuống dòng (\\n): Không bao giờ gộp hai dòng riêng biệt vào chung 1 chunk.
    - Câu quá dài (> chunk_len, mặc định ~185 ký tự Latin / ~130 CJK) được tách thông minh theo dấu phẩy
      hoặc liên từ để bảo toàn ngữ nghĩa và chống rè/vỡ alignment khi gen từ mẫu ngắn.
    - Các câu chốt ngắn hoặc câu cảm thán ngắn (< short_merge_thresh: 85 ký tự Latin / 55 CJK) nằm trên
      cùng dòng sẽ được gộp tự nhiên vào cụm kế trước/sau nếu tổng <= chunk_len để tránh cụt hơi & rời rạc.
    """
    if not text or not text.strip():
        return []

    text = _guide_vietnamese_prosody(text)
    is_cjk = is_cjk_or_korean(text)
    short_merge_thresh = 55 if is_cjk else 85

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
                    # Nếu mảnh ngắn là vế mở câu sau (vd: 'Tuy nhiên,', 'Đáng chú ý,') sau một câu trọn vẹn -> ghép vào mảnh SAU thay vì dính đuôi câu trước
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


def add_punctuation(text: str):
    """Add punctuation if there is not in the end of text"""
    text = text.strip()

    if not text:
        return text

    if text[-1] not in END_PUNCTUATION:
        is_chinese = any("\u4e00" <= char <= "\u9fff" for char in text)

        text += "。" if is_chinese else "."

    return text
