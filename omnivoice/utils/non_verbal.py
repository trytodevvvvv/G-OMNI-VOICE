"""
OmniVoice Non-Verbal & Pronunciation Control Studio.

Provides native support for:
1. OmniVoice 13 Native Paralinguistic & Modal Particle Tags:
   [laughter], [sigh], [confirmation-en], [question-en], [question-ah],
   [question-oh], [question-ei], [question-yi], [surprise-ah], [surprise-oh],
   [surprise-wa], [surprise-yo], [dissatisfaction-hnn].
2. User-friendly alias mapping (e.g. [laugh] -> [laughter], [gasp] -> [surprise-ah]).
3. Temporal Pause Controls: [pause:0.5s], [pause:1.0s], [pause], etc.
4. Pronunciation Lexicon & Inline Phonetic Substitution: {từ_gốc|cách_đọc}.
"""

import os
import re
import json
import logging
from typing import Dict, List, Tuple, Any, Optional

# ==============================================================================
# 1. NATIVE TAG CATALOG & METADATA
# ==============================================================================

NATIVE_NON_VERBAL_TAGS: Dict[str, Dict[str, Any]] = {
    "[laughter]": {
        "tag": "[laughter]",
        "name": "Cười tự nhiên (Laughter)",
        "icon": "😂",
        "category": "vocal_gesture",
        "category_name": "Âm thanh biểu cảm",
        "desc": "Bật cười, cười khúc khích, vui vẻ tự nhiên",
        "example": "Chuyện đó vui thật đấy [laughter], tôi không nhịn được.",
    },
    "[sigh]": {
        "tag": "[sigh]",
        "name": "Thở dài / Thở phào (Sigh)",
        "icon": "😮‍💨",
        "category": "vocal_gesture",
        "category_name": "Âm thanh biểu cảm",
        "desc": "Thở dài nhẹ nhõm hoặc thở dài mệt mỏi, buông xuôi",
        "example": "Cuối cùng mọi việc cũng ổn thỏa rồi [sigh].",
    },
    "[confirmation-en]": {
        "tag": "[confirmation-en]",
        "name": "Xác nhận / Gật đầu (Uh-huh/Yeah)",
        "icon": "🤔",
        "category": "agreement",
        "category_name": "Ngữ điệu đồng thuận",
        "desc": "Ngữ điệu xác nhận 'ừm', 'ừ', 'uh-huh', 'yeah'",
        "example": "Tôi hiểu rồi [confirmation-en], chúng ta sẽ tiến hành ngay.",
    },
    "[question-en]": {
        "tag": "[question-en]",
        "name": "Hỏi dứt khoát (Query)",
        "icon": "❓",
        "category": "question",
        "category_name": "Nghi vấn & Dò xét",
        "desc": "Ngữ điệu hỏi truy vấn dứt khoát ('Hử?', 'Sao cơ?')",
        "example": "Bạn nói ai cơ [question-en]?",
    },
    "[question-ah]": {
        "tag": "[question-ah]",
        "name": "Hỏi nghi vấn (Hả? / Á?)",
        "icon": "❓",
        "category": "question",
        "category_name": "Nghi vấn & Dò xét",
        "desc": "Ngữ điệu hỏi ngạc nhiên nghi vấn ('Hả?', 'Á?', 'Thế á?')",
        "example": "Hôm nay có bài kiểm tra sao [question-ah]?",
    },
    "[question-oh]": {
        "tag": "[question-oh]",
        "name": "Hỏi ngỡ ngàng (Ồ? / Thật ư?)",
        "icon": "❓",
        "category": "question",
        "category_name": "Nghi vấn & Dò xét",
        "desc": "Ngữ điệu hỏi ngỡ ngàng ('Ồ?', 'Thật vậy sao?')",
        "example": "Cậu cũng tham gia dự án này à [question-oh]?",
    },
    "[question-ei]": {
        "tag": "[question-ei]",
        "name": "Hỏi tò mò (Hở? / Ế?)",
        "icon": "❓",
        "category": "question",
        "category_name": "Nghi vấn & Dò xét",
        "desc": "Ngữ điệu hỏi dò xét, tò mò ('Hở?', 'Ế?', 'Sao thế?')",
        "example": "Ủa [question-ei], ai vừa gửi tin nhắn thế?",
    },
    "[question-yi]": {
        "tag": "[question-yi]",
        "name": "Hỏi ngờ vực (Dạ? / Sao?)",
        "icon": "❓",
        "category": "question",
        "category_name": "Nghi vấn & Dò xét",
        "desc": "Ngữ điệu hỏi ngờ vực, ngập ngừng ('Dạ?', 'Sao cơ?')",
        "example": "Chuyện đó có thật không [question-yi]?",
    },
    "[surprise-ah]": {
        "tag": "[surprise-ah]",
        "name": "Kinh ngạc / Thảng thốt (Á! / A!)",
        "icon": "😲",
        "category": "surprise",
        "category_name": "Kinh ngạc & Hào hứng",
        "desc": "Ngữ điệu sửng sốt, giật mình thảng thốt ('Á!', 'A!')",
        "example": "Ôi nguy hiểm quá [surprise-ah]!",
    },
    "[surprise-oh]": {
        "tag": "[surprise-oh]",
        "name": "Bất ngờ ngỡ ngàng (Ồ! / Woa!)",
        "icon": "😲",
        "category": "surprise",
        "category_name": "Kinh ngạc & Hào hứng",
        "desc": "Ngữ điệu bất ngờ ngỡ ngàng ('Ồ!', 'Woa!')",
        "example": "Bất ngờ thật đấy [surprise-oh], không ngờ bạn lại làm được!",
    },
    "[surprise-wa]": {
        "tag": "[surprise-wa]",
        "name": "Trầm trồ thán phục (Oa! / Chà!)",
        "icon": "🤩",
        "category": "surprise",
        "category_name": "Kinh ngạc & Hào hứng",
        "desc": "Ngữ điệu trầm trồ thán phục ('Oa!', 'Chà!')",
        "example": "Khung cảnh ở đây đẹp tuyệt vời [surprise-wa]!",
    },
    "[surprise-yo]": {
        "tag": "[surprise-yo]",
        "name": "Hào hứng chào đón (Dô! / Yo!)",
        "icon": "🎉",
        "category": "surprise",
        "category_name": "Kinh ngạc & Hào hứng",
        "desc": "Ngữ điệu hào hứng, phấn khích chào đón ('Dô!', 'Yo!')",
        "example": "Mọi người đã sẵn sàng [surprise-yo], bắt đầu thôi nào!",
    },
    "[dissatisfaction-hnn]": {
        "tag": "[dissatisfaction-hnn]",
        "name": "Bất mãn / Khó chịu (Hừm! / Hứ!)",
        "icon": "😤",
        "category": "emotion",
        "category_name": "Cảm xúc & Hậm hực",
        "desc": "Ngữ điệu bất mãn, hậm hực, khó chịu ('Hừm!', 'Hứ!')",
        "example": "Lại thất bại nữa rồi [dissatisfaction-hnn], bực mình thật.",
    },
}

# Mapping user-friendly aliases to native model tokens
TAG_ALIASES: Dict[str, str] = {
    "laugh": "[laughter]",
    "laughter": "[laughter]",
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

# Standard temporal pause presets
PAUSE_PRESETS: List[Tuple[str, str, float]] = [
    ("[pause:0.3s]", "⏱️ Nghỉ siêu ngắn (0.3s) - Ngắt nhịp nhẹ", 0.3),
    ("[pause:0.5s]", "⏱️ Nghỉ vừa (0.5s) - Dấu câu tự nhiên", 0.5),
    ("[pause:0.8s]", "⏱️ Nghỉ lắng đọng (0.8s) - Triết lý / Chiêm nghiệm", 0.8),
    ("[pause:1.0s]", "⏱️ Nghỉ sâu (1.0s) - Nhấn mạnh trọng tâm", 1.0),
    ("[pause:1.5s]", "⏱️ Nghỉ dài (1.5s) - Đổi mạch suy nghĩ", 1.5),
    ("[pause:2.0s]", "⏱️ Chuyển cảnh (2.0s) - Sang phân cảnh mới", 2.0),
]

_ALIAS_PATTERN = re.compile(
    r"\[([a-zA-Z0-9_\-]+)\]",
    re.IGNORECASE
)

_PAUSE_PATTERN = re.compile(
    r"\[pause(?::([0-9.]+)s?)?\]",
    re.IGNORECASE
)

_INLINE_PHONETIC_PATTERN = re.compile(
    r"\{([^{}|]+)\|([^{}|]+)\}"
)


# ==============================================================================
# 2. SCRIPT PREPROCESSING & NORMALIZATION
# ==============================================================================

def normalize_script_tags(text: str) -> str:
    """
    Replaces user-friendly aliases with native OmniVoice tags.
    Preserves [pause:Xs] untouched.
    """
    if not text or "[" not in text:
        return text

    def _replace_alias(match: re.Match) -> str:
        full_match = match.group(0)
        inner = match.group(1).lower().strip()

        # Don't touch pause tags
        if inner.startswith("pause"):
            return full_match

        if inner in TAG_ALIASES:
            return TAG_ALIASES[inner]

        return full_match

    return _ALIAS_PATTERN.sub(_replace_alias, text)


def parse_inline_pronunciation(text: str) -> str:
    """
    Substitutes inline pronunciation syntax: {từ_gốc|cách_đọc} -> cách_đọc.
    E.g. "{ChatGPT|Chát Gờ Pờ Tê}" -> "Chát Gờ Pờ Tê"
    """
    if not text or "{" not in text or "|" not in text:
        return text

    def _replace_pron(match: re.Match) -> str:
        _orig = match.group(1).strip()
        reading = match.group(2).strip()
        return reading if reading else _orig

    return _INLINE_PHONETIC_PATTERN.sub(_replace_pron, text)


def get_lexicon_file_path(base_dir: Optional[str] = None) -> str:
    """Returns absolute path to pronunciation_lexicon.json."""
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(base_dir, "user_data", "omnivoice", "pronunciation_lexicon.json")


# ==============================================================================
# 5. ENGLISH-NATIVE HYBRID PRONUNCIATION LEXICON FOR VIETNAMESE SCRIPTS
# ==============================================================================
# Nguyên tắc Chuẩn Tiếng Anh Tự Nhiên (English-Native Hybrid):
# - GIỮ NGUYÊN 100% chính tả tiếng Anh / quốc tế cho CLB, sân bãi, giải đấu và cầu thủ phổ thông
#   (Manchester United, Arsenal, Tottenham, Liverpool, Chelsea, Old Trafford, Stamford Bridge,
#   Champions League, Bukayo Saka, Alexander Isak, Andoni Iraola, Romeo Lavia, Moises Caicedo...)
#   để OmniVoice đọc chuẩn tiếng Anh/Âu tự nhiên, sang giọng và liền mạch cảm xúc (không Việt hóa vụn).
# - Tự động khử dấu trọng âm ngoại lai (Roméo -> Romeo, Estêvão -> Estevao, Sangaré -> Sangare,
#   Martínez -> Martinez, Joško -> Joshko, Kovačić -> Kovachich) để tránh đọc lầm thanh sắc tiếng Việt.
# - CHỈ can thiệp tối thiểu vào 3 nhóm thực sự bị hỏng nếu để nguyên:
#   (1) Chữ viết tắt dễ bị đánh vần rời (HLV, CLB, ĐTQG, ĐTVN, VAR, PSG, AFC, UEFA, RB Leipzig, V-League, Ligue 1).
#   (2) Từ trùng mặt chữ tiếng Việt / dễ trượt âm (Antoine -> tránh 'an toàn', Lamothe -> tránh 'La một thê', euro -> tránh 'sơ-rô').
#   (3) Một số tên không theo quy tắc phát âm tiếng Anh (Ba Lan, Hungary, Thổ Nhĩ Kỳ, Ireland, Đức/Pháp đặc biệt, ĐNA)
#       được chuẩn hóa nhẹ theo dạng thân thiện tiếng Anh hoặc âm khẩu ngữ gọn.
DEFAULT_PRONUNCIATION_LEXICON: Dict[str, str] = {
    # --- 1. Chữ viết tắt Tiếng Việt & Đơn vị tiền tệ ---
    "HLV": "huấn luyện viên",
    "CLB": "câu lạc bộ",
    "ĐTQG": "đội tuyển quốc gia",
    "ĐTVN": "đội tuyển Việt Nam",
    "VAR": "va",
    "euro": "ơ-rô",
    "Schalke 04": "Schalke không bốn",

    # --- 2. Tên châu Âu khó (chuẩn hóa nhẹ sang chính tả thân thiện tiếng Anh, tuyệt đối không Việt hóa vụn) ---
    "Bournemouth": "Bournmoth",
    "Gabriel Magalhaes": "Gabriel Magalyes",
    "Gabriel Magalhães": "Gabriel Magalyes",
    "Magalhaes": "Magalyes",
    "Magalhães": "Magalyes",
    "Szoboszlai": "Soboslai",
    "Szczęsny": "Shesny",
    "Szczesny": "Shesny",
    "Çalhanoğlu": "Chalhanoglu",
    "Calhanoglu": "Chalhanoglu",
    "Fenerbahçe": "Fenerbahche",
    "Fenerbahce": "Fenerbahche",
    "Caoimhín Kelleher": "Keevin Kelleher",
    "Caoimhin Kelleher": "Keevin Kelleher",
    "Marc Guéhi": "Marc Gehi",
    "Guéhi": "Gehi",
    "Guehi": "Gehi",
    "Joshua Kimmich": "Joshua Kimmik",
    "Kimmich": "Kimmik",
    "Michael Olise": "Michael Olisay",
    "Olise": "Olisay",
    "Højlund": "Hoylund",
    "Hojlund": "Hoylund",
    "Tchouaméni": "Chuameni",
    "Tchouameni": "Chuameni",
    "Matheus Cunha": "Matheus Cunya",
    "Cunha": "Cunya",
    "Gouiri": "Gweeri",
    "Wirtz": "Virts",
    "Lacroix": "Lacroa",
    "Marseille": "Marsay",
    "Crvena Zvezda": "Zvena Zvezda",
}

_U_TEAM_AGE_MAP: Dict[str, str] = {
    "12": "mười hai",
    "13": "mười ba",
    "14": "mười bốn",
    "15": "mười lăm",
    "16": "mười sáu",
    "17": "mười bảy",
    "18": "mười tám",
    "19": "mười chín",
    "20": "hai mươi",
    "21": "hai mươi mốt",
    "22": "hai mươi hai",
    "23": "hai mươi ba",
}

_GROUP_LETTER_MAP: Dict[str, str] = {
    "A": "A",
    "B": "Bê",
    "C": "Xê",
    "D": "Đê",
    "E": "E",
    "F": "Ép",
    "G": "Gờ",
    "H": "Hát",
    "I": "Y",
    "J": "Giây",
    "K": "Ca",
    "L": "Lờ",
}

_SCORE_NUM_MAP: Dict[int, str] = {
    0: "không",
    1: "một",
    2: "hai",
    3: "ba",
    4: "bốn",
    5: "năm",
    6: "sáu",
    7: "bảy",
    8: "tám",
    9: "chín",
    10: "mười",
    11: "mười một",
    12: "mười hai",
    13: "mười ba",
    14: "mười bốn",
    15: "mười lăm",
}

_U_TEAM_PATTERN = re.compile(r"(?<![^\W_])[Uu]-?(1[2-9]|2[0-3])(?![^\W_])")
_GROUP_LETTER_PATTERN = re.compile(r"(?<![^\W_])([Bb]ảng)\s+([A-L])(?![^\W_])")
_DATE_HYPHEN_PATTERN = re.compile(
    r"(?i)(?<![^\W_])(ngày|đêm|sáng|chiều|tối|hôm)\s+(\d{1,2})\s*[-–/]\s*(\d{1,2})(?![\d\-–/])"
)
_SINGLE_DAY_DATE_PATTERN = re.compile(
    r"(?i)(?<![^\W_])(ngày|đêm|sáng|chiều|tối|hôm)\s+0?([1-9]|10)\s+(tháng)\b"
)
_MATCH_CLOCK_PATTERN = re.compile(
    r"(?i)(?:(?:giây\s+thứ|phút\s+thứ|phút|giây)\s+)?(?<![\d:])\b(\d{1,3}):([0-5]\d)\b(?![\d:])"
)
_INVERTED_MATCH_CLOCK_PATTERN = re.compile(
    r"(?i)(?<![^\W_])giây\s+(?:thứ\s+)?(\d{1,3})\s+phút\s+([0-5]?\d)\b"
)
_ST_PROPER_PREFIX_PATTERN = re.compile(r"\bSt\.?\s+([A-Z][a-z]{2,})")
_ADDED_TIME_PATTERN = re.compile(r"(?<![\d])\b(45|90|105|120)\s*\+\s*(\d{1,2})\b(?![\d])")
_FORMATION_PATTERN = re.compile(r"(?<![\d\-–/])\b([3-5])[-–]([1-5])[-–]([1-5])(?:[-–]([1-3]))?\b(?![\d\-–/])")
_SCORELINE_PATTERN = re.compile(r"(?<![\d\-–/])\b(\d{1,2})\s*[-–]\s*(\d{1,2})\b(?![\d\-–/]|\.\d)")
_VAR_TOKEN_PATTERN = re.compile(r"(?<![^\W_])(?:VAR|Var|var)(?![^\W_])")
_UPPER_AI_TOKEN_PATTERN = re.compile(r"(?<![^\W_])AI(?![^\W_])")
_AI_TECH_PRE_RE = re.compile(
    r"(?i)(?:công\s+nghệ|trí\s+tuệ(?:\s+nhân\s+tạo)?|nhân\s+tạo|hệ\s+thống|mô\s+hình|"
    r"siêu\s+máy\s+tính|phần\s+mềm|ứng\s+dụng|công\s+cụ|thuật\s+toán|nền\s+tảng|"
    r"dữ\s+liệu|camera|cảm\s+biến|chip|model|bot|giọng|video|ảnh|hình\s+ảnh)\s+$"
)
_AI_VN_PRONOUN_PRE_RE = re.compile(
    r"(?i)(?:không|chẳng|chả|chưa|bất\s+cứ|bất\s+kỳ|một|liệu)\s+$"
)
_AI_VN_PRONOUN_POST_RE = re.compile(
    r"(?i)^\s*(?:ngờ|nấy|đó|cũng|dám|thèm|xứng\s+đáng|xứng|biết\s+được)\b"
)
_NON_SCORE_PRE_WORDS = re.compile(r"(?i)(?:từ|khoảng|tầm|cỡ|chừng|ngày|tháng|năm|giai\s+đoạn)\s+$")
_NON_SCORE_POST_WORDS = re.compile(
    r"(?i)^\s*(?:ngày|tháng|năm|giờ|phút|giây|tuần|lần|người|tuổi|km|m|kg|triệu|tỷ|nghìn|ngàn)\b"
)
_BRACKET_TAG_PATTERN = re.compile(r"\[[^\[\]\r\n]+\]")
_DOT_THOUSANDS_PATTERN = re.compile(r"(?<![\w.,])([1-9]\d{0,2})\.(\d{3})(?![\w.,])")
_DOT_DECIMAL_PATTERN = re.compile(r"(?<![\w.,])(\d{1,3})\.(\d{1,2})(?![\w,]|\.\d)")
_DECIMAL_PERCENT_PATTERN = re.compile(r"(?<!\d)(\d{1,4}),(\d{1,2})\s*(?:%|phần\s+trăm\b)")
_DECIMAL_NUMBER_PATTERN = re.compile(r"(?<!\d)(\d{1,4}),(\d{1,2})(?!\d)")
_PERCENT_INT_PATTERN = re.compile(r"(?<!\d)(\d{1,4})\s*%")
_YEAR_RANGE_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\s*[-–]\s*(19\d{2}|20\d{2})\b")
_MONTH_FOUR_PATTERN = re.compile(r"(?i)\b(tháng)\s+4\b(?![.,/\-]\d)")
_MULTI_DIGIT_INT_PATTERN = re.compile(r"(?<![\w\-/:])(?<!\d[.,])([1-9]\d{1,5})(?![\w\-/:%]|[.,]\d)")
_SINGLE_DIGIT_PATTERN = re.compile(r"(?<![\w\-/:])(?<!\d[.,])([0-9])(?![\w\-/:%]|[.,]\d)")

_VN_EXCLUSIVE_WORD_CHARS = re.compile(
    r"(?i)[ăâđơưằẳẵắặầẩẫấậềểễếệồổỗốộờởỡớợừửữứựảạẻẽẹỉĩịỏọủũụỳỷỹỵ]"
)
_NON_VN_EURO_CHARS = re.compile(r"[çÇšŠćĆčČžŽñÑğĞşŞłŁøØåÅäÄöÖüÜßïÏëËîÎûÛ]")
_FOREIGN_ONLY_FINAL_RE = re.compile(r"(?i)[bdfklqrsvxz]$")
_VOWEL_CLUSTER_RE = re.compile(r"(?i)[aeiouyàáâãäåèéêëìíîïòóôõöøùúûüýÿ]+")
_SHORT_ACCENTED_FOREIGN_NAMES: Dict[str, str] = {
    "Théo": "Theo",
    "Léo": "Leo",
    "Matéo": "Mateo",
    "Diégo": "Diego",
    "Tiágo": "Tiago",
    "João": "Joao",
    "Raúl": "Raul",
    "Saúl": "Saul",
    "Paúl": "Paul",
}
_FOREIGN_CHAR_TRANSLIT = str.maketrans({
    "ç": "s", "Ç": "S",
    "š": "sh", "Š": "Sh",
    "ć": "ch", "Ć": "Ch",
    "č": "ch", "Č": "Ch",
    "ž": "zh", "Ž": "Zh",
    "ñ": "nh", "Ñ": "Nh",
    "ğ": "g", "Ğ": "G",
    "ş": "sh", "Ş": "Sh",
    "ł": "l", "Ł": "L",
    "ø": "o", "Ø": "O",
    "å": "a", "Å": "A",
    "ä": "a", "Ä": "A",
    "ö": "o", "Ö": "O",
    "ü": "u", "Ü": "U",
    "ß": "ss",
})

_VN_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")


def _strip_foreign_multisyllable_accents(text: str) -> str:
    """
    Khử dấu trọng âm ngoại lai (é, á, í, ó, ú, ã, ï, ë, ç, š, ć...) trên các tên riêng nước ngoài
    chưa có trong từ điển (vd: Roméo -> Romeo, Théo -> Theo, Léo -> Leo, Raúl -> Raul, Aït-Nouri -> Ait-Nouri,
    Sangaré -> Sangare, Martínez -> Martinez, Vlahović -> Vlahovich) để ngăn TTS đọc lầm thành thanh sắc/ngã tiếng Việt.
    Bảo toàn 100% từ tiếng Việt (vì mọi từ đơn tiếng Việt chỉ có tối đa 1 cụm nguyên âm và không kết thúc bằng l/r/s/d/f/k/v/x/z).
    """
    import unicodedata

    def _clean_tok(m: re.Match) -> str:
        tok = m.group(0)
        if tok.isascii():
            return tok
        if tok in _SHORT_ACCENTED_FOREIGN_NAMES:
            return _SHORT_ACCENTED_FOREIGN_NAMES[tok]
        if _VN_EXCLUSIVE_WORD_CHARS.search(tok):
            return tok
        low = tok.lower()
        has_euro_char = bool(_NON_VN_EURO_CHARS.search(tok)) or ("oã" in low) or ("aõ" in low)
        has_foreign_final = bool(_FOREIGN_ONLY_FINAL_RE.search(low))
        vowel_clusters = _VOWEL_CLUSTER_RE.findall(tok)
        if not has_euro_char and not has_foreign_final and len(vowel_clusters) < 2:
            return tok
        trans = tok.translate(_FOREIGN_CHAR_TRANSLIT)
        decomposed = unicodedata.normalize("NFKD", trans)
        return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")

    return re.sub(r"(?<!\w)[A-Za-zÀ-ỹĀ-ž]{3,}(?!\w)", _clean_tok, text)


def _vn_under_100(n: int) -> str:
    if n < 10:
        return _VN_DIGITS[n]
    if n < 20:
        ones = n % 10
        if ones == 0:
            return "mười"
        if ones == 5:
            return "mười lăm"
        return f"mười {_VN_DIGITS[ones]}"
    tens, ones = divmod(n, 10)
    base = f"{_VN_DIGITS[tens]} mươi"
    if ones == 0:
        return base
    if ones == 1:
        return f"{base} mốt"
    if ones == 4:
        return f"{base} tư"
    if ones == 5:
        return f"{base} lăm"
    return f"{base} {_VN_DIGITS[ones]}"


def _vn_under_1000(n: int) -> str:
    if n < 100:
        return _vn_under_100(n)
    hundreds, rem = divmod(n, 100)
    base = f"{_VN_DIGITS[hundreds]} trăm"
    if rem == 0:
        return base
    if rem < 10:
        return f"{base} linh {_VN_DIGITS[rem]}"
    return f"{base} {_vn_under_100(rem)}"


def _vn_int_to_words(n: int) -> str:
    if n < 0:
        return f"âm {_vn_int_to_words(-n)}"
    if n < 1000:
        return _vn_under_1000(n)
    thousands, rem = divmod(n, 1000)
    base = f"{_vn_under_1000(thousands)} nghìn"
    if rem == 0:
        return base
    if rem < 10:
        return f"{base} không trăm linh {_VN_DIGITS[rem]}"
    if rem < 100:
        return f"{base} không trăm {_vn_under_100(rem)}"
    return f"{base} {_vn_under_1000(rem)}"


def _vn_decimal_to_words(int_str: str, frac_str: str, sep_word: str = "phẩy") -> str:
    int_word = _vn_int_to_words(int(int_str))
    if len(frac_str) == 1:
        frac_word = _VN_DIGITS[int(frac_str)]
    elif len(frac_str) == 2 and frac_str[0] != "0":
        frac_word = _vn_under_100(int(frac_str))
    else:
        frac_word = " ".join(_VN_DIGITS[int(ch)] for ch in frac_str)
    return f"{int_word} {sep_word} {frac_word}"


def _capitalize_if_sentence_start(word: str, full_text: str, start_idx: int) -> str:
    if not word:
        return word
    prefix = full_text[:start_idx].rstrip()
    if not prefix or prefix[-1] in ".!?…\n":
        return word[0].upper() + word[1:]
    return word


def normalize_vietnamese_sports_and_text(text: str) -> str:
    """
    Chuẩn hóa tự động các ký hiệu thể thao, tỷ số bóng đá, sơ đồ chiến thuật, bảng đấu, ngày tháng,
    số hàng nghìn có dấu chấm (1.000), số thập phân (3,8 / 72,7%), chữ số tiếng Việt và tên ngoại đa âm tiết:
    - Đội trẻ: U14..U23 -> 'U mười bốn'..'U hai mươi ba'
    - Bảng đấu: 'bảng G' -> 'bảng Gờ', 'bảng H' -> 'bảng Hát', 'bảng C' -> 'bảng Xê'
    - Ngày tháng gạch ngang: 'ngày 26-11' -> 'ngày hai mươi sáu tháng mười một'
    - Phút bù giờ: '90+3' -> 'chín mươi cộng ba'
    - Sơ đồ chiến thuật: '4-2-3-1' -> 'bốn-hai-ba-một', '4-3-3' -> 'bốn-ba-ba'
    - Tỷ số bóng đá nối gạch ngang chống ngắt hơi/đảo nghĩa: '3-0' -> 'ba-không', '1-1' -> 'một-đều', '1-3' -> 'một-ba'
    - Số hàng nghìn có dấu chấm: '1.000' -> 'một nghìn', '100.000' -> 'một trăm nghìn'
    - Thập phân & %: '3,8' -> 'ba phẩy tám', '72,7%' -> 'bảy mươi hai phẩy bảy phần trăm'
    - Năm/số nguyên & chữ số đơn: '2025' -> 'hai nghìn không trăm hai mươi lăm', 'tháng 4' -> 'tháng tư'
    """
    if not text:
        return text

    # Bảo vệ toàn bộ thẻ [pause:Xs] / [laughter] khỏi chuẩn hóa số
    protected_tags: List[str] = []

    def _mask_tag(m: re.Match) -> str:
        idx = len(protected_tags)
        protected_tags.append(m.group(0))
        return f"__NVTAG_{idx}__"

    result = _BRACKET_TAG_PATTERN.sub(_mask_tag, text)

    # Khử dấu ngoại lai trên tên riêng đa âm tiết chưa có trong từ điển (Roméo -> Romeo, Sangaré -> Sangare)
    result = _strip_foreign_multisyllable_accents(result)

    # 0b. Chuẩn hóa VAR/var -> 'va' và phân biệt thông minh 'ai' (đại từ tiếng Việt) vs 'AI' (Trí tuệ nhân tạo -> 'ây ai')
    result = _VAR_TOKEN_PATTERN.sub("va", result)

    def _repl_upper_ai(m: re.Match) -> str:
        start, end = m.span()
        before = result[max(0, start - 36):start]
        after = result[end:min(len(result), end + 28)]
        if _AI_TECH_PRE_RE.search(before):
            return "ây ai"
        if _AI_VN_PRONOUN_PRE_RE.search(before) or _AI_VN_PRONOUN_POST_RE.search(after):
            return "ai"
        prev_words = re.findall(r"[A-Za-zÀ-ỹ]+", before)
        next_words = re.findall(r"[A-Za-zÀ-ỹ]+", after)
        prev_w = prev_words[-1] if prev_words else ""
        next_w = next_words[0] if next_words else ""
        if (len(prev_w) >= 2 and prev_w.isupper()) and (len(next_w) >= 2 and next_w.isupper()):
            return "ai"
        at_sentence_start = not before.strip() or before.rstrip()[-1] in ".!?…\n:"
        return "Ây ai" if at_sentence_start else "ây ai"

    result = _UPPER_AI_TOKEN_PATTERN.sub(_repl_upper_ai, result)

    # 1. Đội tuyển trẻ U12..U23
    def _repl_u_team(m: re.Match) -> str:
        age = m.group(1)
        return f"U {_U_TEAM_AGE_MAP.get(age, age)}"

    result = _U_TEAM_PATTERN.sub(_repl_u_team, result)

    # 2. Tên bảng đấu (bảng A..bảng L)
    def _repl_group(m: re.Match) -> str:
        prefix = m.group(1)
        letter = m.group(2)
        return f"{prefix} {_GROUP_LETTER_MAP.get(letter, letter)}"

    result = _GROUP_LETTER_PATTERN.sub(_repl_group, result)

    # 3. Ngày tháng viết tắt bằng dấu gạch ngang (ngày 26-11 -> ngày 26 tháng 11)
    def _repl_date(m: re.Match) -> str:
        prefix = m.group(1)
        d_val = int(m.group(2))
        m_val = int(m.group(3))
        if 1 <= d_val <= 31 and 1 <= m_val <= 12:
            return f"{prefix} {d_val} tháng {m_val}"
        return m.group(0)

    result = _DATE_HYPHEN_PATTERN.sub(_repl_date, result)

    # 3b. Ngày mùng 1..10 trước 'tháng' -> thêm chữ 'mùng' tường minh để G-OmniVoice phát âm tròn vành (tránh dính âm 'ngày mù 6/7')
    def _repl_single_day(m: re.Match) -> str:
        prefix = m.group(1)
        d_word = _vn_int_to_words(int(m.group(2)))
        thang = m.group(3)
        return f"{prefix} mùng {d_word} {thang}"

    result = _SINGLE_DAY_DATE_PATTERN.sub(_repl_single_day, result)

    # 3c. Mốc đồng hồ trận đấu MM:SS (vd: 'giây thứ 87:49', 'phút 87:49', '87:49' -> 'phút tám mươi bảy giây bốn mươi chín')
    def _repl_match_clock(m: re.Match) -> str:
        mm = int(m.group(1))
        ss = int(m.group(2))
        if mm > 130:
            return m.group(0)
        return f"phút {_vn_int_to_words(mm)} giây {_vn_int_to_words(ss)}"

    result = _MATCH_CLOCK_PATTERN.sub(_repl_match_clock, result)

    # 3d. Tự động sửa lỗi gõ ngược đồng hồ trong kịch bản ('giây thứ 87 phút 49' -> 'phút tám mươi bảy giây bốn mươi chín')
    def _repl_inverted_clock(m: re.Match) -> str:
        mm = int(m.group(1))
        ss = int(m.group(2))
        if mm > 130:
            return m.group(0)
        return f"phút {_vn_int_to_words(mm)} giây {_vn_int_to_words(ss)}"

    result = _INVERTED_MATCH_CLOCK_PATTERN.sub(_repl_inverted_clock, result)

    # 3e. Bung tiền tố viết tắt tiếng Anh 'St' / 'St.' trước tên sân/địa danh (St James' Park -> Saint James' Park)
    result = _ST_PROPER_PREFIX_PATTERN.sub(r"Saint \1", result)

    # 4. Phút bù giờ / quy tắc cộng (90+5 -> chín mươi cộng năm, 50+1 -> năm mươi cộng một)
    def _repl_added_time(m: re.Match) -> str:
        a = _vn_int_to_words(int(m.group(1)))
        b = _vn_int_to_words(int(m.group(2)))
        return f"{a} cộng {b}"

    result = _ADDED_TIME_PATTERN.sub(_repl_added_time, result)

    # 4b. Sơ đồ chiến thuật (4-2-3-1 -> bốn-hai-ba-một, 4-3-3 -> bốn-ba-ba)
    def _repl_formation(m: re.Match) -> str:
        parts = [_VN_DIGITS[int(g)] for g in m.groups() if g is not None]
        return "-".join(parts)

    result = _FORMATION_PATTERN.sub(_repl_formation, result)

    # 5. Tỷ số bóng đá tự nhiên không gạch nối sát chữ 'đ' ('3-0' -> 'ba không', '1-1' -> 'một đều', tránh lỗi 'một-đều' -> 'một diều')
    def _repl_score(m: re.Match) -> str:
        a = int(m.group(1))
        b = int(m.group(2))
        if a not in _SCORE_NUM_MAP or b not in _SCORE_NUM_MAP:
            return m.group(0)
        start, end = m.span()
        before = result[max(0, start - 20):start]
        after = result[end:min(len(result), end + 20)]
        if _NON_SCORE_PRE_WORDS.search(before):
            return m.group(0)
        if _NON_SCORE_POST_WORDS.search(after) and a != 0 and b != 0 and a < b:
            return m.group(0)
        if a == b:
            return f"{_SCORE_NUM_MAP[a]} đều"
        return f"{_SCORE_NUM_MAP[a]} {_SCORE_NUM_MAP[b]}"

    result = _SCORELINE_PATTERN.sub(_repl_score, result)

    # 6. Số hàng nghìn phân cách bằng dấu chấm trong tiếng Việt (1.000 -> một nghìn, 100.000 -> một trăm nghìn)
    result = _DOT_THOUSANDS_PATTERN.sub(
        lambda m: _capitalize_if_sentence_start(
            _vn_int_to_words(int(m.group(1)) * 1000 + int(m.group(2))),
            result,
            m.start(),
        ),
        result,
    )

    # 6b. Số phiên bản / thập phân dấu chấm kiểu quốc tế (Forward 4.0 -> bốn chấm không, Web 3.0 -> ba chấm không)
    result = _DOT_DECIMAL_PATTERN.sub(
        lambda m: _capitalize_if_sentence_start(
            _vn_decimal_to_words(m.group(1), m.group(2), sep_word="chấm"),
            result,
            m.start(),
        ),
        result,
    )

    # 7. Số thập phân có/không có % (3,8 -> ba phẩy tám; 72,7% -> bảy mươi hai phẩy bảy phần trăm)
    result = _DECIMAL_PERCENT_PATTERN.sub(
        lambda m: f"{_vn_decimal_to_words(m.group(1), m.group(2))} phần trăm",
        result,
    )
    result = _DECIMAL_NUMBER_PATTERN.sub(
        lambda m: _vn_decimal_to_words(m.group(1), m.group(2)),
        result,
    )
    result = _PERCENT_INT_PATTERN.sub(
        lambda m: f"{_vn_int_to_words(int(m.group(1)))} phần trăm",
        result,
    )

    # 8. Khoảng năm mùa giải thông minh:
    #    - Mùa giải liền kề YYYY-(YYYY+1) (2009-2010, 1936-1937, 2026-2027) -> nhịp phẩy mềm
    #      tránh lặp 2-3 chữ 'đến' chồng chéo (vd: 'từ 2009-2010 đến 2017-2018', 'từ đầu mùa 2026-2027 đến nay').
    #    - Khoảng nhiều năm thực sự (2027-2030, 2010-2018) -> giữ chữ 'đến'.
    def _repl_year_range(m: re.Match) -> str:
        y1 = int(m.group(1))
        y2 = int(m.group(2))
        w1 = _capitalize_if_sentence_start(_vn_int_to_words(y1), result, m.start())
        w2 = _vn_int_to_words(y2)
        if y2 == y1 + 1:
            return f"{w1}, {w2}"
        return f"{w1} đến {w2}"

    result = _YEAR_RANGE_PATTERN.sub(_repl_year_range, result)

    # 9. 'tháng 4' -> 'tháng tư' chuẩn tiếng Việt
    result = _MONTH_FOUR_PATTERN.sub(lambda m: f"{m.group(1)} tư", result)

    # 10. Số nguyên nhiều chữ số (10..999999) và chữ số đơn còn lại (0..9) — tự viết hoa khi đứng đầu câu
    result = _MULTI_DIGIT_INT_PATTERN.sub(
        lambda m: _capitalize_if_sentence_start(_vn_int_to_words(int(m.group(1))), result, m.start()),
        result,
    )
    result = _SINGLE_DIGIT_PATTERN.sub(
        lambda m: _capitalize_if_sentence_start(_VN_DIGITS[int(m.group(1))], result, m.start()),
        result,
    )

    # 11. Chuẩn hóa dấu gạch ngang dài '—' giữa câu thành dấu phẩy nghỉ êm (tránh ngắt chết & dính chữ '—tác giả')
    if "—" in result:
        result = re.sub(r"(?<=\S)\s*—\s*(?=\S)", ", ", result)
        result = re.sub(r",\s*,+", ", ", result)

    for idx, orig_tag in enumerate(protected_tags):
        result = result.replace(f"__NVTAG_{idx}__", orig_tag)

    return result


def load_pronunciation_lexicon(base_dir: Optional[str] = None, include_defaults: bool = True) -> Dict[str, str]:
    """
    Loads pronunciation lexicon dictionary from JSON file.
    When include_defaults is True and base_dir is None (app runtime), merges with DEFAULT_PRONUNCIATION_LEXICON
    and auto-initializes pronunciation_lexicon.json if it does not exist yet.
    """
    path = get_lexicon_file_path(base_dir)
    loaded_dict: Dict[str, str] = {}
    file_exists = os.path.exists(path)

    if file_exists:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    loaded_dict = {str(k): str(v) for k, v in data.items()}
        except Exception as e:
            logging.warning(f"Failed to load pronunciation lexicon from {path}: {e}")

    if base_dir is None and include_defaults:
        merged = dict(DEFAULT_PRONUNCIATION_LEXICON)
        merged.update(loaded_dict)
        if not file_exists:
            save_pronunciation_lexicon(merged, base_dir=None)
        return merged

    return loaded_dict


def save_pronunciation_lexicon(lexicon: Dict[str, str], base_dir: Optional[str] = None) -> bool:
    """Saves pronunciation lexicon dictionary to JSON file."""
    path = get_lexicon_file_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(lexicon, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logging.error(f"Failed to save pronunciation lexicon to {path}: {e}")
        return False


def apply_pronunciation_lexicon(text: str, lexicon: Optional[Dict[str, str]] = None, base_dir: Optional[str] = None) -> str:
    """
    Applies global dictionary replacements followed by inline phonetic replacements.
    Uses single-pass longest-match regex boundary matching so multi-word phrases
    (e.g. 'Manchester United') are replaced atomically without double-matching subwords ('United').
    """
    if not text:
        return text

    if lexicon is None:
        lexicon = load_pronunciation_lexicon(base_dir)

    result = text
    if lexicon:
        clean_entries = {k.strip(): v for k, v in lexicon.items() if k and k.strip()}
        if clean_entries:
            lookup_exact = dict(clean_entries)
            lookup_lower = {k.lower(): v for k, v in clean_entries.items()}
            sorted_keys = sorted(clean_entries.keys(), key=len, reverse=True)
            escaped_alternation = "|".join(re.escape(k) for k in sorted_keys)
            combined_pattern = re.compile(rf"(?i)(?<![^\W_])(?:{escaped_alternation})(?![^\W_])")

            def _replace_match(m: re.Match) -> str:
                matched_str = m.group(0)
                if matched_str in lookup_exact:
                    return lookup_exact[matched_str]
                return lookup_lower.get(matched_str.lower(), matched_str)

            result = combined_pattern.sub(_replace_match, result)

    # Apply inline phonetic syntax {original|reading}
    result = parse_inline_pronunciation(result)
    return result


def split_script_with_pauses(text: str) -> List[Tuple[str, float]]:
    """
    Splits text containing [pause:Xs] or [pause] into a list of tuples:
    [(text_segment, pause_duration_after_seconds), ...]

    Example:
        "Xin chào [pause:0.8s] Hôm nay thế nào?"
        -> [("Xin chào", 0.8), ("Hôm nay thế nào?", 0.0)]
    """
    if not text:
        return []

    # If no pause tags, return single block
    if not _PAUSE_PATTERN.search(text):
        return [(text.strip(), 0.0)]

    segments: List[Tuple[str, float]] = []
    last_end = 0

    for match in _PAUSE_PATTERN.finditer(text):
        start, end = match.span()
        seg_text = text[last_end:start].strip()

        # Parse duration
        dur_str = match.group(1)
        if dur_str:
            try:
                pause_dur = float(dur_str)
            except ValueError:
                pause_dur = 0.5
        else:
            pause_dur = 0.5  # default 500ms

        pause_dur = max(0.05, min(pause_dur, 10.0))  # clamp between 50ms and 10s

        if seg_text:
            segments.append((seg_text, pause_dur))
        elif segments:
            # If pause is right after another pause or at start, append to previous pause
            prev_text, prev_dur = segments[-1]
            segments[-1] = (prev_text, prev_dur + pause_dur)
        else:
            # Pause at beginning of script
            segments.append(("", pause_dur))

        last_end = end

    # Trailing text after last pause
    if last_end < len(text):
        trailing_text = text[last_end:].strip()
        if trailing_text:
            segments.append((trailing_text, 0.0))

    return segments


_VIETNAMESE_VOWELS_ACCENTED = re.compile(
    r"[ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]"
)
_VIETNAMESE_UNIQUE_CHARS = re.compile(
    r"(?i)[ăâđơưằẳẵắặầẩẫấậềểễếệồổỗốộờởỡớợừửữứựảạẻẽẹỉĩịỏọủũụỳỷỹýỵ]"
)
_VIETNAMESE_COMMON_WORDS = re.compile(
    r"(?i)(?<![^\W_])(?:và|của|những|các|trong|với|được|không|trận|thắng|thua|hòa|phút|ngày|tháng|bảng|điểm|đội|tuyển)(?![^\W_])"
)
_FOREIGN_STRICT_HINT = re.compile(
    r"(?i)(?:[fjwz]|aa|ee|oo|ll|ss|tt|ff|rr|ck|tz|sch|sh|zh|(?:[bdfklqrstvxz]|(?<!n)g)$|"
    r"(?:bl|br|cl|cr|dr|fl|fr|gl|gr|pl|pr|sc|sk|sl|sm|sn|sp|st|sw|tw|wr|mp|nd|nt|rk|rt|rs|ld|lt|lv|rv|rg|rn|rm))"
)


def is_vietnamese_context(text: str, language: Optional[str] = None) -> bool:
    """
    Xác định ngữ cảnh có phải là Tiếng Việt hay không để chỉ áp dụng Từ điển phiên âm
    & Chuẩn hóa tỷ số tiếng Việt cho kịch bản Tiếng Việt (bảo toàn 100% văn bản Tiếng Anh, Nhật, Hàn, Trung...).
    """
    if language is not None:
        lang_norm = str(language).strip().lower()
        if lang_norm in ("vi", "vie", "vietnamese", "tiếng việt", "tieng viet"):
            return True
        if lang_norm and lang_norm != "auto":
            return False

    if not text:
        return False

    return bool(_VIETNAMESE_UNIQUE_CHARS.search(text) or _VIETNAMESE_COMMON_WORDS.search(text))


def scan_unmapped_foreign_words(text: str, lexicon: Optional[Dict[str, str]] = None) -> List[str]:
    """
    Quét kịch bản để phát hiện các từ tiếng nước ngoài / tên riêng La-tinh chưa có trong từ điển phát âm.
    """
    if not text:
        return []
    if lexicon is None:
        lexicon = load_pronunciation_lexicon()

    stripped = normalize_vietnamese_sports_and_text(text)
    # Xóa các cụm từ đã có trong từ điển khỏi văn bản trước khi quét
    if lexicon:
        clean_keys = sorted([k.strip() for k in lexicon.keys() if k and k.strip()], key=len, reverse=True)
        if clean_keys:
            escaped_alt = "|".join(re.escape(k) for k in clean_keys)
            pat = re.compile(rf"(?i)(?<![^\W_])(?:{escaped_alt})(?![^\W_])")
            stripped = pat.sub(" ", stripped)

    known_lower = {k.lower() for k in (lexicon or {}).keys()}
    candidates: List[str] = []
    seen = set()

    for tok in re.findall(r"\b[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ\-']+\b", stripped):
        low = tok.lower()
        if low in known_lower or low in seen:
            continue
        # Bỏ qua từ có dấu tiếng Việt
        if _VIETNAMESE_VOWELS_ACCENTED.search(low):
            continue
        if "-" in tok or _FOREIGN_STRICT_HINT.search(low):
            seen.add(low)
            candidates.append(tok)

    return candidates


_LONG_CLAUSE_BREAK_RE = re.compile(
    r"(?i)\s+(?=(?:tuy nhiên|trong khi đó|thế nhưng|đồng thời|qua đó|mặc dù)\b)"
)


def insert_soft_breath_commas_vi(text: str, min_words: int = 36, min_side_words: int = 10) -> str:
    """
    Bảo toàn 100% dấu câu nguyên bản của kịch bản trên mọi câu thông thường (< 36 từ).
    TUYỆT ĐỐI không tự ý chèn dấu phẩy giả trước 'để', 'khi', 'sau', 'khiến' (tránh ngắt hơi sai ngữ pháp).
    Chỉ can thiệp tối thiểu trên các câu chạy liền không dấu phẩy cực dài (>= 36 từ) tại đúng liên từ chuyển ý mạnh.
    """
    if not text:
        return text

    parts = re.split(r"([.!?…,:;—–]+(?:\s+|$))", text)
    out: List[str] = []
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        delim = parts[idx + 1] if (idx + 1) < len(parts) else ""
        if not seg or not seg.strip() or "[" in seg:
            out.append(seg + delim)
            continue

        words = re.findall(r"[0-9A-Za-zÀ-ỹ]+", seg)
        if len(words) < min_words:
            out.append(seg + delim)
            continue

        # Tìm các vị trí ứng viên ngay trước liên từ mệnh đề
        candidates: List[int] = []
        for m in _LONG_CLAUSE_BREAK_RE.finditer(seg):
            pos = m.start()
            after_slice = seg[m.end():m.end() + 12].lower()
            if after_slice.startswith(("sau đó", "trước đó", "sau này", "trước đây")):
                continue
            candidates.append(pos)

        if not candidates:
            out.append(seg + delim)
            continue

        chosen: List[int] = []
        last_pos = 0
        for pos in candidates:
            left_w = len(re.findall(r"[0-9A-Za-zÀ-ỹ]+", seg[last_pos:pos]))
            right_w = len(re.findall(r"[0-9A-Za-zÀ-ỹ]+", seg[pos:]))
            if left_w >= min_side_words and right_w >= min_side_words:
                chosen.append(pos)
                last_pos = pos
                if len(chosen) >= 2:
                    break

        if not chosen:
            out.append(seg + delim)
            continue

        rebuilt = []
        prev = 0
        for pos in chosen:
            rebuilt.append(seg[prev:pos].rstrip())
            rebuilt.append(", ")
            prev = pos
            while prev < len(seg) and seg[prev].isspace():
                prev += 1
        rebuilt.append(seg[prev:])
        out.append("".join(rebuilt) + delim)

    return "".join(out)


def preprocess_script_for_tts(
    text: str,
    lexicon: Optional[Dict[str, str]] = None,
    language: Optional[str] = None,
) -> str:
    """
    Smart Multilingual Preprocessing Pipeline (G-OmniVoice VN Core + EN):
    1. Replaces aliases with native tags ([laugh] -> [laughter]).
    2. If explicit language is English -> preserves English spelling & numbers 100% untouched (only inline {A|B}).
    3. If Vietnamese or Auto -> processes line-by-line so pure English lines inside a mixed script
       stay 100% native English, while Vietnamese / bilingual lines run:
       - User pronunciation lexicon & inline phonetic syntax {A|B}.
       - Smart Multilingual Proper-Noun Filter (keeps English clubs/players untouched; respells non-English
         European names like German/French/Italian/Spanish/Polish/Dutch to English-native phonetics + OOV rules).
       - Vietnamese sports & number normalization (scores, dates, decimals, U17, percentages).
       - Soft breath commas on extra-long comma-free Vietnamese clauses.
    Leaves [pause:Xs] intact for splitting during synthesis.
    """
    if not text:
        return ""
    t = normalize_script_tags(text)

    if language is not None:
        lang_norm = str(language).strip().lower()
        if lang_norm in ("en", "eng", "english", "tiếng anh"):
            return parse_inline_pronunciation(t)

    from omnivoice.utils.proper_noun_filter import (
        apply_smart_proper_noun_filter,
        classify_segment_language,
    )

    eff_lex = lexicon if lexicon is not None else load_pronunciation_lexicon()

    def _process_single_line(line: str) -> str:
        if not line.strip():
            return line
        seg_type, _ = classify_segment_language(line)
        # Bảo toàn tuyệt đối các dòng thuần Tiếng Anh nằm xen trong kịch bản hỗn hợp
        if seg_type == "en_pure" and (language is None or str(language).strip().lower() in ("", "auto", "none")):
            return parse_inline_pronunciation(line)
        if not is_vietnamese_context(line, language):
            return parse_inline_pronunciation(line)
        out = apply_smart_proper_noun_filter(line, custom_lexicon=eff_lex)
        out = apply_pronunciation_lexicon(out, eff_lex)
        out = normalize_vietnamese_sports_and_text(out)
        out = insert_soft_breath_commas_vi(out)
        return out

    if "\n" in t:
        return "\n".join(_process_single_line(ln) for ln in t.split("\n"))
    return _process_single_line(t)
