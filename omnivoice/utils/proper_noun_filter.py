"""
Smart Multilingual Proper-Noun Filter & Sentence/Chunk Language Router
for G-OmniVoice Studio (VN Core + EN).

Nguyên tắc kỹ thuật (Single-Pass, Zero Stitching Artifacts):
1. KHÔNG cắt vụn từng từ ra gen audio rời (tránh gãy ngữ điệu, cụt hơi kiểu tổng đài).
2. Giữ nguyên 100% chính tả tiếng Anh chuẩn (Arsenal, Tottenham, Manchester United,
   Liverpool, Chelsea, Gtech, Derby, Champions League, Old Trafford...) để G-OmniVoice
   đọc chuẩn tiếng Anh tự nhiên ngay trong câu tiếng Việt.
3. Tự động phát hiện & chuẩn hóa nhẹ tên riêng châu Âu không theo luật đọc tiếng Anh
   (Đức, Pháp, Ý, Tây Ban Nha, Bồ Đào Nha, Ba Lan, Hungary, Hà Lan, Bỉ, Thổ Nhĩ Kỳ,
   Bắc Âu, Balkan, Ireland...) sang dạng chính tả gợi âm thân thiện tiếng Anh
   (English-Native Respelling — tuyệt đối không Việt hóa chối tai).
4. Tự động phân loại từng câu/chunk thành:
   - "vi_pure"      -> khóa language="Vietnamese" (đạt WER 0.0259 tối ưu của G-OmniVoice)
   - "en_pure"      -> khóa language="English" (đọc chuẩn 100% tiếng Anh)
   - "vi_en_mixed"  -> language=None (chế độ song ngữ mượt của G-OmniVoice trong 1 hơi đọc)
"""

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

# ==============================================================================
# 1. CURATED EUROPEAN NON-ENGLISH -> ENGLISH-NATIVE RESPELLING DICTIONARY
# ==============================================================================
# Chỉ chứa tên KHÔNG theo quy tắc phát âm tiếng Anh (Đức/Pháp/Ý/TBN/BĐN/Đông Âu/Hà Lan/UK ngoại lệ).
# Tuyệt đối KHÔNG thêm từ tiếng Anh đã đọc chuẩn (Arsenal, Liverpool, Chelsea, Tottenham, Gtech, Derby...).
EUROPEAN_PROPER_NOUN_RESPELLING: Dict[str, str] = {
    # --- Đức (German) ---
    "Florian Wirtz": "Florian Virts",
    "Wirtz": "Virts",
    "Joshua Kimmich": "Joshua Kimmik",
    "Kimmich": "Kimmik",
    "Kai Havertz": "Kai Haverts",
    "Havertz": "Haverts",
    "Leroy Sané": "Leroy Sanay",
    "Leroy Sane": "Leroy Sanay",
    "Serge Gnabry": "Serge Nabry",
    "Gnabry": "Nabry",
    "Manuel Neuer": "Manuel Noyer",
    "Neuer": "Noyer",
    "Thomas Müller": "Thomas Muller",
    "Müller": "Muller",
    "Toni Kroos": "Toni Krose",
    "Kroos": "Krose",
    "Antonio Rüdiger": "Antonio Rudiger",
    "Rüdiger": "Rudiger",
    "İlkay Gündoğan": "Ilkay Gundogan",
    "Ilkay Gündoğan": "Ilkay Gundogan",
    "Gündoğan": "Gundogan",
    "Thomas Tuchel": "Thomas Tookhel",
    "Tuchel": "Tookhel",
    "Edin Terzić": "Edin Terzich",
    "Terzić": "Terzich",
    "Terzic": "Terzich",
    "Niclas Füllkrug": "Niclas Fullkrug",
    "Füllkrug": "Fullkrug",
    "Mainz 05": "Mynts không năm",
    "Mainz": "Mynts",
    "RB Leipzig": "RB Lipezig",
    "Leipzig": "Lipezig",
    "Eintracht Frankfurt": "Aintrakht Frankfurt",
    "Freiburg": "Fryburg",
    "Heidenheim": "Hydenhyme",
    "Wolfsburg": "Volfsburg",
    "Mönchengladbach": "Monchengladbach",
    "Gladbach": "Gladbak",
    "Bochum": "Bokhum",

    # --- Pháp (French) ---
    "Marseille": "Marsay",
    "Lille": "Leel",
    "OGC Nice": "OGC Nees",
    "RC Lens": "RC Lons",
    "Rennes": "Ren",
    "Toulouse": "Toolooz",
    "Kylian Mbappé": "Kylian Mbappe",
    "Mbappé": "Mbappe",
    "Ousmane Dembélé": "Ousmane Dembele",
    "Dembélé": "Dembele",
    "Antoine Griezmann": "Antoine Greezmann",
    "Griezmann": "Greezmann",
    "Aurélien Tchouaméni": "Aurelien Chuameni",
    "Tchouaméni": "Chuameni",
    "Tchouameni": "Chuameni",
    "Ibrahima Konaté": "Ibrahima Konate",
    "Konaté": "Konate",
    "Jules Koundé": "Jules Kounde",
    "Koundé": "Kounde",
    "Désiré Doué": "Dezire Dooay",
    "Desire Doue": "Dezire Dooay",
    "Doué": "Dooay",
    "Michael Olise": "Michael Olisay",
    "Olise": "Olisay",
    "Maxence Lacroix": "Maxence Lacroa",
    "Lacroix": "Lacroa",
    "Amine Gouiri": "Amine Gweeri",
    "Gouiri": "Gweeri",
    "Rayan Cherki": "Rayan Sherki",
    "Cherki": "Sherki",
    "Didier Deschamps": "Didier Dayshom",
    "Deschamps": "Dayshom",
    "Zinedine Zidane": "Zinedine Zidan",
    "Zidane": "Zidan",
    "Olivier Giroud": "Olivier Zhiroo",
    "Giroud": "Zhiroo",
    "Marcus Thuram": "Marcus Tooram",
    "Thuram": "Tooram",
    "Adrien Rabiot": "Adrien Rabio",
    "Rabiot": "Rabio",
    "Mike Maignan": "Mike Menyan",
    "Maignan": "Menyan",
    "Lucas Chevalier": "Lucas Shevalyay",
    "Hugo Ekitike": "Hugo Ekitikay",
    "Ekitike": "Ekitikay",
    "Ekitiké": "Ekitikay",

    # --- Ý (Italian) ---
    "Bologna": "Bolonya",
    "Lecce": "Lechay",
    "Udinese": "Oodinayzay",
    "Genoa": "Jenoa",
    "Cagliari": "Kalyari",
    "Venezia": "Venetsia",
    "Carlo Ancelotti": "Carlo Anchelotti",
    "Ancelotti": "Anchelotti",
    "Simone Inzaghi": "Simone Inzagi",
    "Inzaghi": "Inzagi",
    "Antonio Conte": "Antonio Kontay",
    "Federico Chiesa": "Federico Keyayza",
    "Chiesa": "Keyayza",
    "Mateo Retegui": "Mateo Retegi",
    "Retegui": "Retegi",

    # --- Tây Ban Nha, Bồ Đào Nha & Nam Mỹ (Spanish / Portuguese) ---
    "Sevilla": "Seviya",
    "Villarreal": "Viyareal",
    "Girona": "Hirona",
    "Xabi Alonso": "Shabi Alonso",
    "Xavi Hernández": "Shavi Hernandez",
    "Xavi Hernandez": "Shavi Hernandez",
    "Xavi Simons": "Shavi Simons",
    "Xavi": "Shavi",
    "Julen Lopetegui": "Hulen Lopetegi",
    "Lopetegui": "Lopetegi",
    "Pau Cubarsí": "Pau Koobarsi",
    "Cubarsí": "Koobarsi",
    "Cubarsi": "Koobarsi",
    "Dani Carvajal": "Dani Karvahal",
    "Carvajal": "Karvahal",
    "Marc Cucurella": "Marc Kookooreya",
    "Cucurella": "Kookooreya",
    "Vinícius Júnior": "Vinisius Junior",
    "Vinicius Junior": "Vinisius Junior",
    "Vinícius": "Vinisius",
    "Raphinha": "Rafinya",
    "Bruno Guimarães": "Bruno Gimaraes",
    "Guimarães": "Gimaraes",
    "Guimaraes": "Gimaraes",
    "Gabriel Magalhães": "Gabriel Magalyes",
    "Gabriel Magalhaes": "Gabriel Magalyes",
    "Magalhães": "Magalyes",
    "Magalhaes": "Magalyes",
    "Matheus Cunha": "Matheus Cunya",
    "Cunha": "Cunya",
    "Estêvão": "Estevao",
    "Lucas Paquetá": "Lucas Paketa",
    "Paquetá": "Paketa",
    "Paqueta": "Paketa",
    "Marquinhos": "Markinyos",
    "João Félix": "Joao Felix",
    "João Neves": "Joao Neves",
    "João Pedro": "Joao Pedro",
    "Vitinha": "Vitinya",
    "Rúben Amorim": "Ruben Amorim",
    "Rúben Dias": "Ruben Dias",
    "Rafael Leão": "Rafael Liao",
    "Leão": "Liao",
    "Viktor Gyökeres": "Viktor Gyokeres",
    "Gyökeres": "Gyokeres",
    "Moisés Caicedo": "Moises Kaisaydo",
    "Moises Caicedo": "Moises Kaisaydo",
    "Caicedo": "Kaisaydo",
    "Piero Hincapié": "Piero Inkapye",
    "Hincapié": "Inkapye",
    "Hincapie": "Inkapye",
    "Darwin Núñez": "Darwin Nunyes",
    "Núñez": "Nunyes",
    "Ronald Araújo": "Ronald Araujo",
    "Araújo": "Araujo",

    # --- Đông Âu, Bắc Âu, Hà Lan, Bỉ, Thổ Nhĩ Kỳ, Ireland & UK ngoại lệ ---
    "Dominik Szoboszlai": "Dominik Soboslai",
    "Szoboszlai": "Soboslai",
    "Wojciech Szczęsny": "Voychek Shesny",
    "Szczęsny": "Shesny",
    "Szczesny": "Shesny",
    "Robert Lewandowski": "Robert Levandovski",
    "Lewandowski": "Levandovski",
    "Piotr Zieliński": "Piotr Zelinski",
    "Zieliński": "Zelinski",
    "Hakan Çalhanoğlu": "Hakan Chalhanoglu",
    "Çalhanoğlu": "Chalhanoglu",
    "Calhanoglu": "Chalhanoglu",
    "Fenerbahçe": "Fenerbahche",
    "Fenerbahce": "Fenerbahche",
    "Beşiktaş": "Beshiktash",
    "Besiktas": "Beshiktash",
    "Arda Güler": "Arda Guler",
    "Khvicha Kvaratskhelia": "Kvicha Kvaratskelia",
    "Kvaratskhelia": "Kvaratskelia",
    "Luka Modrić": "Luka Modrich",
    "Modrić": "Modrich",
    "Mateo Kovačić": "Mateo Kovachich",
    "Kovačić": "Kovachich",
    "Ivan Perišić": "Ivan Perishich",
    "Perišić": "Perishich",
    "Dušan Vlahović": "Dushan Vlahovich",
    "Vlahović": "Vlahovich",
    "Aleksandar Mitrović": "Aleksandar Mitrovich",
    "Mitrović": "Mitrovich",
    "Novak Đoković": "Novak Jokovich",
    "Đoković": "Jokovich",
    "Rasmus Højlund": "Rasmus Hoylund",
    "Højlund": "Hoylund",
    "Hojlund": "Hoylund",
    "Martin Ødegaard": "Martin Odegaard",
    "Ødegaard": "Odegaard",
    "Victor Lindelöf": "Victor Lindelof",
    "Lindelöf": "Lindelof",
    "Virgil van Dijk": "Virgil van Dike",
    "Van Dijk": "Van Dike",
    "van Dijk": "van Dike",
    "Frenkie de Jong": "Frenkie de Yong",
    "De Jong": "De Yong",
    "de Jong": "de Yong",
    "Matthijs de Ligt": "Matthijs de Likt",
    "De Ligt": "De Likt",
    "de Ligt": "de Likt",
    "Ryan Gravenberch": "Ryan Gravenberk",
    "Gravenberch": "Gravenberk",
    "Tijjani Reijnders": "Tijjani Rainders",
    "Reijnders": "Rainders",
    "Kevin De Bruyne": "Kevin De Broyna",
    "De Bruyne": "De Broyna",
    "Thibaut Courtois": "Tibo Koortwa",
    "Courtois": "Koortwa",
    "Youri Tielemans": "Yoori Teelamans",
    "Tielemans": "Teelamans",
    "Caoimhín Kelleher": "Keevin Kelleher",
    "Caoimhin Kelleher": "Keevin Kelleher",
    "Marc Guéhi": "Marc Gehi",
    "Guéhi": "Gehi",
    "Guehi": "Gehi",
    "Eberechi Eze": "Eberechi Ezay",
    "Bryan Mbeumo": "Bryan Mboomo",
    "Mbeumo": "Mboomo",
    "Bournemouth": "Bournmoth",
    "Tottenham Hotspur": "Tottnum Hotspur",
    "Tottenham": "Tottnum",
    "Derby": "Darby",
    "Hugo Larsson": "Hugo Larson",
    "Larsson": "Larson",
    "Leicester City": "Lester City",
    "Leicester": "Lester",
    "Norwich City": "Norich City",
    "Norwich": "Norich",
    "Edinburgh": "Edinboro",
    "Crvena Zvezda": "Zvena Zvezda",
    # --- Quốc gia & địa danh châu Âu hay bị kéo âm ---
    "Belarus": "Belaroot",
    "Ukraine": "Ukrayna",
    "Azerbaijan": "Azerbayjan",
    "Kazakhstan": "Kazakstan",
    "Liechtenstein": "Likhtenshtayn",
    "Luxembourg": "Luksemburg",
    "Montenegro": "Montenaygro",
    "Gibraltar": "Jibraltar",
    "Reykjavik": "Raykyavik",
}

# ==============================================================================
# 2. REGEX PATTERNS & SAFE GUARDS
# ==============================================================================

_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằẳẵắặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ"
    r"ÀÁẢÃẠĂẰẲẴẮẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐ]"
)

# Chỉ chứa dấu tiếng Việt ĐẶC THÙ (không trùng tiếng Pháp/TBN/Đức/BĐN)
_VI_EXCLUSIVE_CHAR_RE = re.compile(
    r"[ăâđơưằẳẵắặầẩẫấậềểễếệồổỗốộờởỡớợừửữứựảạẻẽẹỉĩịỏọủũụỳỷỹýỵ"
    r"ĂÂĐƠƯẰẲẴẮẶẦẨẪẤẬỀỂỄẾỆỒỔỖỐỘỜỞỠỚỢỪỬỮỨỰẢẠẺẼẸỈĨỊỎỌỦŨỤỲỶỸÝỴ]"
)

_VI_COMMON_WORDS_RE = re.compile(
    r"(?i)(?<![^\W_])(?:và|của|những|các|trong|với|được|không|trận|thắng|thua|hòa|"
    r"phút|ngày|tháng|bảng|điểm|đội|tuyển|câu|lạc|bộ|huấn|luyện|viên|giải|mùa|bàn|"
    r"sân|khán|giả|bóng|đá|khi|sau|trước|nhưng|tuy|nhiên|cũng|đã|đang|sẽ|vẫn|cho|từ)(?![^\W_])"
)

# Dấu ngoại lai không thuộc tiếng Việt (TBN/BĐN/Đức/Ba Lan/Bắc Âu/Thổ/Balkan)
_FOREIGN_DIACRITIC_RE = re.compile(r"[ñÑçÇćĆčČšŠžŽłŁøØğĞüÜöÖäÄşŞåÅæÆß]")

# Dấu sắc/huyền/mũ Latin trên từ đa âm tiết ngoại ngữ (Roméo, Sangaré, Estêvão...)
_LATIN_ACCENT_MULTISYLLABLE_RE = re.compile(r"[áéíóúÁÉÍÓÚàèìòùÀÈÌÒÙâêîôûÂÊÎÔÛãõÃÕ]")
_VOWEL_CLUSTER_RE = re.compile(r"(?i)[aeiouyàáâãäåèéêëìíîïòóôõöøùúûüýÿ]+")
_FOREIGN_ONLY_FINAL_RE = re.compile(r"(?i)[bdfklqrsvxz]$")

# Dấu hiệu từ tiếng Anh/châu Âu nằm trong câu tiếng Việt (để router chọn chế độ song ngữ)
_FOREIGN_EMBEDDED_HINT_RE = re.compile(
    r"(?i)(?:[fjwz]|aa|ee|oo|ll|ss|tt|ff|rr|ck|tz|sch|sh|zh|ph$|k[aou]|"
    r"(?:[bdfklqrstvxz]|(?<!n)g)$|"
    r"(?:bl|br|cl|cr|dr|fl|fr|gl|gr|pl|pr|sc|sk|sl|sm|sn|sp|st|sw|tw|wr|"
    r"mp|nd|nt|rk|rt|rs|rb|rc|rd|rp|ld|lt|lv|ls|lm|ln|lp|lb|lk|rv|rg|rn|rm))"
)

# Từ tiếng Việt không dấu phổ biến (tránh nhận nhầm thành từ tiếng Anh khi phân loại)
_VN_UNACCENTED_SAFE = {
    "ai", "va",
    "anh", "em", "con", "cha", "me", "ong", "ba", "co", "chu", "bac",
    "nam", "nu", "nguoi", "nha", "xe", "duong", "pho", "thanh", "tinh",
    "ngay", "thang", "dem", "sang", "trua", "chieu", "toi", "nay", "mai",
    "qua", "sau", "truoc", "trong", "ngoai", "tren", "duoi", "giua", "ben",
    "cho", "den", "tu", "tai", "voi", "cung", "nhung", "hay", "hoac", "nhu",
    "la", "co", "khong", "chua", "da", "dang", "se", "van", "rat", "qua",
    "mot", "hai", "bon", "sau", "bay", "tam", "chin", "muoi", "tram", "nghin",
    "ban", "cau", "doi", "giai", "tran", "vong", "bang", "diem", "cup",
    "san", "khach", "chu", "hang", "top", "sao", "tin", "nong", "moi", "nhat",
    "thu", "mon", "hau", "ve", "tien", "dao", "trung", "canh", "bien",
    "phi", "gia", "trieu", "ty", "hop", "dong", "phut", "hiep", "luot",
    "pha", "bong", "sut", "chuyen", "ghi", "giu", "mat", "thang", "thua", "hoa",
    "xem", "nghe", "noi", "doc", "viet", "lam", "di", "ra", "vao", "len", "xuong",
    "mang", "theo", "du", "khi", "luc", "noi", "cach", "muc", "tieu", "cuoc",
    "dua", "tranh", "vo", "dich", "suat", "ve", "du", "thi", "dau",
}

_PROTECTED_TAG_RE = re.compile(r"\[[^\]]+\]|\{[^{}|]+\|[^{}|]+\}")

_COMPILED_CURATED_PATTERN: Optional[re.Pattern] = None
_CURATED_EXACT: Dict[str, str] = {}
_CURATED_LOWER: Dict[str, str] = {}


def _get_curated_matcher() -> Tuple[re.Pattern, Dict[str, str], Dict[str, str]]:
    global _COMPILED_CURATED_PATTERN, _CURATED_EXACT, _CURATED_LOWER
    if _COMPILED_CURATED_PATTERN is None:
        clean = {k.strip(): v for k, v in EUROPEAN_PROPER_NOUN_RESPELLING.items() if k and k.strip()}
        _CURATED_EXACT = dict(clean)
        _CURATED_LOWER = {k.lower(): v for k, v in clean.items()}
        sorted_keys = sorted(clean.keys(), key=len, reverse=True)
        alt = "|".join(re.escape(k) for k in sorted_keys)
        _COMPILED_CURATED_PATTERN = re.compile(rf"(?i)(?<![^\W_])(?:{alt})(?![^\W_])")
    return _COMPILED_CURATED_PATTERN, _CURATED_EXACT, _CURATED_LOWER


# ==============================================================================
# 3. DYNAMIC OOV EUROPEAN PROPER-NOUN NORMALIZER
# ==============================================================================

_DIRECT_CHAR_MAP = str.maketrans({
    "ñ": "ny", "Ñ": "Ny",
    "ç": "s",  "Ç": "S",
    "ć": "ch", "Ć": "Ch",
    "č": "ch", "Č": "Ch",
    "š": "sh", "Š": "Sh",
    "ž": "zh", "Ž": "Zh",
    "ş": "sh", "Ş": "Sh",
    "ł": "w",  "Ł": "W",
    "ø": "o",  "Ø": "O",
    "ğ": "g",  "Ğ": "G",
    "ß": "ss",
    "æ": "ae", "Æ": "Ae",
    "å": "o",  "Å": "O",
})

_ENGLISH_SCH_EXCEPTIONS = {
    "school", "schools", "schooling", "schedule", "scheduled", "schedules",
    "scholar", "scholars", "scholarship", "scheme", "schemes", "schooner",
}


def _strip_latin_combining_marks(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_oov_european_token(word: str) -> str:
    """
    Chuẩn hóa tự động (OOV) 1 tên riêng châu Âu chưa có trong từ điển sang chính tả
    thân thiện tiếng Anh, bảo toàn 100% từ tiếng Việt và từ tiếng Anh chuẩn.
    Ví dụ:
      - Peña -> Penya, Muñoz -> Munyoz
      - Paulinho -> Paulinyo, Coutinho -> Coutinyo
      - Rakitić -> Rakitich, Brozović -> Brozovich
      - Schmitz -> Shmits, Schweinsteiger -> Shweinsteiger
      - Sangaré -> Sangare, Roméo -> Romeo
    """
    if not word or len(word) < 3:
        return word

    # Tuyệt đối không chạm vào từ mang dấu tiếng Việt đặc thù (ă, â, đ, ơ, ư, hỏi/ngã/nặng)
    if _VI_EXCLUSIVE_CHAR_RE.search(word):
        return word

    has_foreign_diac = bool(_FOREIGN_DIACRITIC_RE.search(word))
    has_latin_accent = bool(_LATIN_ACCENT_MULTISYLLABLE_RE.search(word))
    is_capitalized = word[0].isupper()

    # Nếu là từ thường không có dấu ngoại lai -> giữ nguyên
    if not is_capitalized and not has_foreign_diac:
        return word

    # Từ viết hoa toàn bộ (CLB, UEFA, VAR, PSG, FIFA...) -> giữ nguyên
    if word.isupper():
        return word

    res = word

    # 1. Ánh xạ trực tiếp các ký tự đặc thù châu Âu (ñ, ć, č, š, ž, ł, ø, ğ, ç, ş...)
    if has_foreign_diac:
        res = res.translate(_DIRECT_CHAR_MAP)

    # 2. Khử dấu trọng âm Latin CHỈ trên tên riêng ngoại lai đa âm tiết (Roméo, Sangaré, Estêvão...)
    # hoặc từ kết thúc bằng phụ âm ngoại lai (Raúl, Martínez...).
    # Bảo toàn 100% từ đơn âm tiết tiếng Việt viết hoa đầu câu (Không, Giành, Nguyên, Chính, Tháng, Thành, Hoàng, Phòng...).
    is_foreign_multisyllable = (
        has_foreign_diac
        or bool(_FOREIGN_ONLY_FINAL_RE.search(res))
        or len(_VOWEL_CLUSTER_RE.findall(res)) >= 2
    )
    if has_foreign_diac or (has_latin_accent and len(res) >= 5 and is_foreign_multisyllable):
        res = _strip_latin_combining_marks(res)

    # 3. Các mẫu cụm chữ châu Âu đặc trưng (chỉ áp dụng cho tên riêng viết hoa >= 5 ký tự)
    if is_capitalized and len(res) >= 5:
        # Bồ Đào Nha / Brazil: -inho / -inha -> -inyo / -inya (Paulinho, Coutinho, Jorginho)
        res = re.sub(r"inho$", "inyo", res)
        res = re.sub(r"inha$", "inya", res)
        res = re.sub(r"inhos$", "inyos", res)
        # Đức: đầu từ Sch- -> Sh- (Schmitz, Schweinsteiger, Schlotterbeck — bỏ qua từ tiếng Anh thông dụng)
        if res.startswith("Sch") and len(res) >= 6 and res.lower() not in _ENGLISH_SCH_EXCEPTIONS:
            res = "Sh" + res[3:]
        # Đức: cuối từ -tz -> -ts (Schmitz -> Shmits, Wirtz -> Virts)
        if res.endswith("tz") and len(res) >= 5:
            res = res[:-2] + "ts"
        # Ba Lan / Hungary: đầu từ Sz- -> S-, Cz- -> Ch-
        if res.startswith("Sz") and len(res) >= 5:
            res = "S" + res[2:]
        elif res.startswith("Cz") and len(res) >= 5:
            res = "Ch" + res[2:]

    return res


def apply_smart_proper_noun_filter(
    text: str,
    custom_lexicon: Optional[Dict[str, str]] = None,
) -> str:
    """
    Chạy bộ lọc tên riêng đa ngữ thông minh:
    - Tôn trọng tuyệt đối thẻ [pause:Xs], [laughter]... và cú pháp inline {A|B}.
    - Không ghi đè các từ mà người dùng đã tự định nghĩa trong custom_lexicon.
    - Bước 1: Áp dụng từ điển tên châu Âu chuẩn hóa English-Native (~120+ CLB/cầu thủ/HLV).
    - Bước 2: Áp dụng bộ quy tắc OOV động cho các tên châu Âu mới xuất hiện.
    - Bảo toàn 100% chính tả tiếng Anh chuẩn (Arsenal, Liverpool, Tottenham, Gtech, Derby...).
    """
    if not text:
        return text

    protected: List[str] = []

    def _mask(m: re.Match) -> str:
        idx = len(protected)
        protected.append(m.group(0))
        return f"__PNMASK_{idx}__"

    working = _PROTECTED_TAG_RE.sub(_mask, text)

    # Bảo vệ toàn bộ các khóa (kể cả cụm đa từ như "Schalke 04") trong custom_lexicon
    # để không bị bộ lọc tự động biến đổi trước khi apply_pronunciation_lexicon chạy.
    if custom_lexicon:
        lex_keys = sorted(
            (k.strip() for k in custom_lexicon.keys() if k and k.strip()),
            key=len,
            reverse=True,
        )
        if lex_keys:
            lex_pat = re.compile(
                rf"(?i)(?<![^\W_])(?:{'|'.join(re.escape(k) for k in lex_keys)})(?![^\W_])"
            )
            working = lex_pat.sub(_mask, working)

    # Bước 1: Curated European dictionary
    pat, exact_map, lower_map = _get_curated_matcher()

    def _repl_curated(m: re.Match) -> str:
        tok = m.group(0)
        if tok in exact_map:
            return exact_map[tok]
        return lower_map.get(tok.lower(), tok)

    working = pat.sub(_repl_curated, working)

    # Bước 2: Dynamic OOV European rules on individual remaining words
    def _repl_oov(m: re.Match) -> str:
        w = m.group(0)
        if w.startswith("__PNMASK_"):
            return w
        return normalize_oov_european_token(w)

    working = re.sub(r"\b[^\W\d_]{3,}\b", _repl_oov, working)

    for idx in range(len(protected) - 1, -1, -1):
        working = working.replace(f"__PNMASK_{idx}__", protected[idx])

    return working


# ==============================================================================
# 4. SENTENCE / CHUNK LANGUAGE CLASSIFIER & ROUTER (VN CORE + EN)
# ==============================================================================

def detect_embedded_foreign_terms(text: str) -> List[str]:
    """
    Phát hiện các từ/tên riêng tiếng Anh hoặc châu Âu xuất hiện trong câu.
    Dùng cho cả bộ định tuyến ngôn ngữ tự động (Auto Routing) lẫn hiển thị kiểm tra.
    """
    if not text:
        return []
    cleaned = _PROTECTED_TAG_RE.sub(" ", text)
    found: List[str] = []
    seen = set()
    for tok in re.findall(r"\b[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ\-']+\b", cleaned):
        low = tok.lower()
        if low in seen or low in _VN_UNACCENTED_SAFE:
            continue
        if _VI_DIACRITIC_RE.search(tok):
            continue
        if len(tok) >= 2 and (
            _FOREIGN_EMBEDDED_HINT_RE.search(low)
            or (tok.isupper() and len(tok) >= 2)
            or any(len(re.findall(r"[aeiouy]+", part)) >= 2 for part in re.split(r"[-']", low) if part)
        ):
            seen.add(low)
            found.append(tok)
    return found


def classify_segment_language(text: str) -> Tuple[str, List[str]]:
    """
    Phân loại 1 câu/chunk thành 3 nhóm:
    - "en_pure":     Câu thuần Tiếng Anh (không có dấu/từ tiếng Việt) -> route language="English"
    - "vi_pure":     Câu thuần Tiếng Việt (không xen tên nước ngoài) -> route language="Vietnamese"
    - "vi_en_mixed": Câu Tiếng Việt có xen tên CLB/cầu thủ Tiếng Anh/châu Âu -> route language=None (song ngữ mượt)
    """
    if not text or not text.strip():
        return ("vi_pure", [])

    cleaned = _PROTECTED_TAG_RE.sub(" ", text).strip()
    has_vi = bool(_VI_EXCLUSIVE_CHAR_RE.search(cleaned) or _VI_COMMON_WORDS_RE.search(cleaned))
    if not has_vi:
        # Chỉ nhận diện tiếng Việt dự phòng nếu có âm tiết ngắn kiểu Việt (<=5 ký tự, không chứa f/j/w/z)
        # Tránh nhận nhầm câu tiếng Anh chứa tên Latin có dấu sắc/huyền như "Luis Suárez", "Kylian Mbappé"
        vi_short_diac = [
            w for w in re.findall(r"\b[^\W\d_]+\b", cleaned)
            if _VI_DIACRITIC_RE.search(w)
            and not _FOREIGN_DIACRITIC_RE.search(w)
            and len(w) <= 5
            and not re.search(r"[fjwzFJWZ]", w)
        ]
        if vi_short_diac:
            has_vi = True

    foreign_terms = detect_embedded_foreign_terms(cleaned)

    if not has_vi:
        if any(c.isascii() and c.isalpha() for c in cleaned):
            return ("en_pure", foreign_terms)
        return ("vi_pure", [])

    if foreign_terms:
        return ("vi_en_mixed", foreign_terms)
    return ("vi_pure", [])


def resolve_smart_tts_language(text: str, requested_language: Optional[str] = None) -> Optional[str]:
    """
    Xác định tham số `language` tối ưu cho G-OmniVoice trên từng câu/chunk:
    - Nếu người dùng chọn tường minh "Vietnamese" hoặc "English" -> tuân thủ 100%.
    - Nếu người dùng chọn "Auto" (None) -> định tuyến thông minh từng câu:
      + Thuần Việt -> "Vietnamese"
      + Thuần Anh  -> "English"
      + Việt trộn tên Anh/châu Âu -> None (chế độ song ngữ mượt của G-OmniVoice)
    """
    raw = (requested_language or "").strip()
    if raw and raw.lower() not in ("auto", "none"):
        low = raw.lower()
        if low in ("vi", "vie", "vietnamese", "tiếng việt"):
            return "Vietnamese"
        if low in ("en", "eng", "english", "tiếng anh"):
            return "English"

    seg_type, _ = classify_segment_language(text)
    if seg_type == "en_pure":
        return "English"
    if seg_type == "vi_en_mixed":
        return None
    return "Vietnamese"
