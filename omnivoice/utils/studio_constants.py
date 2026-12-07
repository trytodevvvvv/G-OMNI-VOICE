"""
Multi-speaker Studio presets, emotion map, and speed settings.
"""

STUDIO_SPEED_PRESETS = [
    "0.7x", "0.8x", "0.85x", "0.9x", "0.95x",
    "1.0x",
    "1.05x", "1.1x", "1.15x", "1.2x", "1.3x", "1.5x"
]

STUDIO_EMOTION_MAP = {
    "Mặc định": "",
    "Dẫn chuyện": "Trầm ấm, truyền cảm",
    "Kịch tính": "Hồi hộp, kịch tính",
    "Vui tươi": "Vui vẻ, tươi tắn",
    "Sâu lắng": "Buồn bã, sâu lắng",
    "Thì thầm": "Thì thầm, bí mật",
    "Dõng dạc": "Tự tin, dõng dạc",
    "Thư giãn": "Nhẹ nhàng, thư giãn",
    "Nghiêm nghị": "Lạnh lùng, nghiêm nghị",
    "Huyền bí": "Kể chuyện, huyền bí",
    "Hốt hoảng": "Gấp gáp, hoảng hốt",
    "Hài hước": "Hài hước, hóm hỉnh",
}

STUDIO_EMOTION_PRESETS = list(STUDIO_EMOTION_MAP.keys())
