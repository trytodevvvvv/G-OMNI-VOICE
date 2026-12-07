#!/usr/bin/env python3
"""
OmniVoice MCP Server (Model Context Protocol).
Provides standard JSON-RPC tools and resources for AI Agents (Claude Desktop, Cursor, Antigravity, etc.).
"""

import os
import sys
import json
import logging
from typing import Optional, List

# Ensure project root is in sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from mcp.server.fastmcp import FastMCP

from omnivoice.mcp.core import (
    api_list_voices,
    api_get_voice_info,
    api_delete_voice,
    api_rename_voice,
    api_export_voices_zip,
    api_import_voices,
    api_create_voice_standard,
    api_cross_lingual_clone,
    api_mix_voice_morph,
    api_mix_voice_blend,
    api_synthesize_text,
    api_synthesize_srt,
    api_synthesize_dialogue,
    api_synthesize_studio_story,
    api_get_system_status,
    api_set_colab_url,
    api_purge_gpu_cache,
    api_get_non_verbal_library,
    api_manage_pronunciation_lexicon
)

# Initialize FastMCP Server
mcp = FastMCP(
    "G-OmniVoice Studio Engine",
    instructions="Hệ thống AI Voice Clone G-OmniVoice chuyên sâu Tiếng Việt (Core) & Tiếng Anh (g-group-ai-lab/g-omnivoice, 24kHz). Hỗ trợ tổng hợp âm thanh, clone voice, mix voice và lồng tiếng phụ đề SRT."
)


# ==============================================================================
# GROUP 1: VOICE PROFILES & CLONING TOOLS
# ==============================================================================

@mcp.tool()
def list_voices(language_code: Optional[str] = None) -> dict:
    """
    Liệt kê tất cả các voice profile (.pt) có sẵn trong Thư Viện Giọng Nói G-OmniVoice.
    Trả về danh sách các giọng kèm mã ngôn ngữ tự động nhận diện (vi, en), tên hiển thị, dung lượng KB, đường dẫn audio preview và ngày tạo.
    Có thể lọc theo mã ngôn ngữ ('vi' hoặc 'en').
    """
    return api_list_voices(language_code=language_code)


@mcp.tool()
def get_voice_info(voice_name: str) -> dict:
    """
    Lấy thông tin chi tiết của một voice profile cụ thể.
    Bao gồm câu văn mẫu tham chiếu (ref_text), năng lượng âm thanh (ref_rms), metadata phong cách và ngôn ngữ.
    """
    return api_get_voice_info(voice_name)


@mcp.tool()
def create_voice_standard(
    voice_name: str,
    audio_file_path: str,
    ref_text: str = "",
    auto_transcribe: bool = True,
    smart_trim: bool = True,
    denoise: bool = True,
    rms_normalize: bool = True,
    studio_mastering: bool = True,
    colab_url: str = ""
) -> dict:
    """
    Tạo một profile giọng mẫu chuẩn (.pt) từ file âm thanh tham chiếu (WAV/MP3).
    - voice_name: Tên đặt cho giọng mới (ví dụ: 'voice_podcast_warm')
    - audio_file_path: Đường dẫn tuyệt đối tới file âm thanh mẫu
    - ref_text: Câu chữ tương ứng với đoạn âm thanh (nếu để trống và auto_transcribe=True, Colab Whisper sẽ tự động gõ chữ)
    - studio_mastering: Chuỗi lọc âm chuẩn phòng thu (khử rumble, tăng độ ấm lồng ngực, lọc chói)
    """
    return api_create_voice_standard(
        voice_name=voice_name,
        audio_file_path=audio_file_path,
        ref_text=ref_text,
        auto_transcribe=auto_transcribe,
        smart_trim=smart_trim,
        denoise=denoise,
        rms_normalize=rms_normalize,
        studio_mastering=studio_mastering,
        colab_url=colab_url
    )


@mcp.tool()
def cross_lingual_clone(
    new_voice_name: str,
    source_voice_name: str,
    target_language: str,
    calibration_text: str = "",
    speed: float = 1.0,
    guidance_scale: float = 2.0,
    denoise: bool = True,
    colab_url: str = ""
) -> dict:
    """
    Chuyển thể một giọng gốc giữa Tiếng Việt và Tiếng Anh (Cross-lingual VN <-> EN).
    - new_voice_name: Tên cho profile mới tạo ra
    - source_voice_name: Tên giọng gốc đang có trong hệ thống
    - target_language: Ngôn ngữ đích ('vi' hoặc 'en')
    - calibration_text: Câu văn mẫu bằng ngôn ngữ đích (nếu để trống, hệ thống tự động nạp câu văn chuẩn tối ưu)
    """
    return api_cross_lingual_clone(
        new_voice_name=new_voice_name,
        source_voice_name=source_voice_name,
        target_language=target_language,
        calibration_text=calibration_text,
        speed=speed,
        guidance_scale=guidance_scale,
        denoise=denoise,
        colab_url=colab_url
    )


@mcp.tool()
def mix_voice_morph(
    new_voice_name: str,
    source_voice_name: str,
    pitch_steps: float = 0.0,
    formant_ratio: float = 1.0,
    instruct: str = "",
    speed: float = 1.0,
    calibration_text: str = "",
    colab_url: str = ""
) -> dict:
    """
    Tạo biến thể mới từ 1 giọng gốc (Voice Morphing) bằng cách điều biến cao độ Pitch, âm sắc vòm họng Formant và phong cách Instruct.
    Người nghe sẽ cảm giác không nhận ra giọng gốc ban đầu.
    - pitch_steps: Độ dịch chuyển cao độ (-4.0: rất trầm ấm đến +4.0: thanh thoát cao vút, 0.0: giữ nguyên)
    - formant_ratio: Tỷ lệ âm sắc vòm họng (0.85: già dặn dày tiếng, 1.15: trẻ trung sáng trong, 1.0: chuẩn)
    - instruct: Phong cách diễn đạt (ví dụ: 'young adult', 'elderly', 'whisper', 'calm', 'low pitch')
    - calibration_text: Câu văn mẫu (nếu để trống, hệ thống tự động phát hiện ngôn ngữ của giọng gốc để điền câu mẫu bản xứ)
    """
    return api_mix_voice_morph(
        new_voice_name=new_voice_name,
        source_voice_name=source_voice_name,
        pitch_steps=pitch_steps,
        formant_ratio=formant_ratio,
        instruct=instruct,
        speed=speed,
        calibration_text=calibration_text,
        colab_url=colab_url
    )


@mcp.tool()
def mix_voice_blend(
    new_voice_name: str,
    voice_a_name: str,
    voice_b_name: str,
    blend_ratio: float = 0.5,
    calibration_text: str = "",
    pitch_steps: float = 0.0,
    formant_ratio: float = 1.0,
    speed: float = 1.0,
    colab_url: str = ""
) -> dict:
    """
    Lai trộn 2 giọng thành 1 giọng nhân vật thứ 3 độc nhất vô nhị (Voice Fusion / Blending).
    - voice_a_name: Giọng chủ đạo A
    - voice_b_name: Giọng pha trộn B
    - blend_ratio: Tỷ lệ lai trộn từ 0.1 đến 0.9 (ví dụ 0.5 là 50% A + 50% B, 0.7 là 70% A + 30% B)
    """
    return api_mix_voice_blend(
        new_voice_name=new_voice_name,
        voice_a_name=voice_a_name,
        voice_b_name=voice_b_name,
        blend_ratio=blend_ratio,
        calibration_text=calibration_text,
        pitch_steps=pitch_steps,
        formant_ratio=formant_ratio,
        speed=speed,
        colab_url=colab_url
    )


# ==============================================================================
# GROUP 1B: VOICE LIBRARY MANAGEMENT TOOLS
# ==============================================================================

@mcp.tool()
def delete_voice(voice_name: str) -> dict:
    """
    Xóa hoàn toàn một voice profile khỏi Thư Viện Giọng Nói.
    Tự động xóa sạch file vector .pt, file sidecar metadata .json và file âm thanh xem trước preview .wav.
    """
    return api_delete_voice(voice_name=voice_name)


@mcp.tool()
def rename_voice(old_name: str, new_name: str) -> dict:
    """
    Đổi tên an toàn một profile giọng trong Thư Viện Giọng Nói.
    Đồng bộ đổi tên file vector .pt, file sidecar metadata .json (cập nhật nội dung json), và file âm thanh xem trước.
    """
    return api_rename_voice(old_name=old_name, new_name=new_name)


@mcp.tool()
def export_voices_zip(voice_names: Optional[List[str]] = None, output_zip_path: Optional[str] = None) -> dict:
    """
    Đóng gói và xuất khẩu danh sách giọng thành file sao lưu nén (.zip) chuẩn của Thư Viện Giọng Nói.
    - voice_names: Danh sách tên giọng cần xuất (nếu bỏ trống hoặc None thì xuất toàn bộ thư viện giọng)
    - output_zip_path: Đường dẫn file zip đầu ra (nếu bỏ trống sẽ tự lưu vào thư mục outputs với timestamp)
    """
    return api_export_voices_zip(voice_names=voice_names, output_zip_path=output_zip_path)


@mcp.tool()
def import_voices(file_path: str) -> dict:
    """
    Nhập (import) profile giọng từ file sao lưu .zip hoặc file vector .pt vào Thư Viện Giọng Nói.
    Tự động giải nén và cập nhật danh sách giọng kèm metadata phong cách và file âm thanh xem trước.
    - file_path: Đường dẫn tuyệt đối tới file .zip hoặc .pt
    """
    return api_import_voices(file_path=file_path)


# ==============================================================================
# GROUP 2: SPEECH SYNTHESIS TOOLS
# ==============================================================================

@mcp.tool()
def synthesize_text(
    text: str,
    voice_name: str,
    output_file_path: str = "",
    speed: float = 1.0,
    instruct: str = "",
    steps: int = 26,
    guidance_scale: float = 2.0,
    language: str = "Auto",
    denoise: bool = True,
    sentence_pause: float = 0.75,
    paragraph_pause: float = 1.05,
    colab_url: str = ""
) -> dict:
    """
    Tổng hợp file âm thanh lồng tiếng (.wav 24kHz) từ đoạn văn bản bất kỳ bằng Colab GPU AI.
    Hỗ trợ văn bản dài với thuật toán ngắt câu thông minh (Hierarchical Smart Chunking) không bị nuốt chữ hay ngắt cụt.
    - text: Đoạn văn bản cần đọc
    - voice_name: Tên voice profile dùng để đọc
    - output_file_path: Đường dẫn lưu file .wav (nếu để trống, tự động lưu vào user_data/omnivoice/outputs/)
    - speed: Tốc độ đọc (0.8 - 1.3, mặc định 1.0)
    - instruct: Điều chỉnh sắc thái cảm xúc (ví dụ: 'calm and deep voice', 'storytelling tone')
    - steps: Số bước khuếch tán diffusion (26: nhanh chuẩn, 40-50: siêu chi tiết)
    - sentence_pause: Thời gian nghỉ giữa các câu (giây, mặc định 0.75s)
    - paragraph_pause: Thời gian nghỉ giữa các đoạn văn (giây, mặc định 1.05s)
    """
    return api_synthesize_text(
        text=text,
        voice_name=voice_name,
        output_file_path=output_file_path,
        speed=speed,
        instruct=instruct,
        steps=steps,
        guidance_scale=guidance_scale,
        language=language,
        denoise=denoise,
        sentence_pause=sentence_pause,
        paragraph_pause=paragraph_pause,
        colab_url=colab_url
    )


@mcp.tool()
def synthesize_srt(
    srt_file_path_or_content: str,
    voice_name: str,
    output_file_path: str = "",
    speed_factor: float = 1.0,
    steps: int = 26,
    language: str = "Auto",
    colab_url: str = ""
) -> dict:
    """
    Lồng tiếng tự động khớp từng giây theo file phụ đề SRT cho video YouTube / Shorts.
    Tự động co giãn tốc độ (Speed-Matching) để đảm bảo giọng đọc khớp chính xác với timestamp phụ đề.
    - srt_file_path_or_content: Đường dẫn tới file .srt hoặc chuỗi văn bản nội dung định dạng SRT
    - voice_name: Tên giọng mẫu dùng để lồng tiếng
    - output_file_path: File .wav xuất ra
    """
    return api_synthesize_srt(
        srt_file_path_or_content=srt_file_path_or_content,
        voice_name=voice_name,
        output_file_path=output_file_path,
        speed_factor=speed_factor,
        steps=steps,
        language=language,
        colab_url=colab_url
    )


@mcp.tool()
def synthesize_dialogue(
    dialogue_script: str,
    speaker_1_voice: str,
    speaker_2_voice: str,
    output_file_path: str = "",
    speaker_pause: float = 0.4,
    steps: int = 26,
    speed: float = 1.0,
    colab_url: str = ""
) -> dict:
    """
    Tổng hợp hội thoại đối đáp 2 nhân vật (Speaker 1 và Speaker 2) cho podcast hoặc kịch bản truyện.
    - dialogue_script: Kịch bản dạng dòng, bắt đầu bằng '1: ...' hoặc '2: ...' (hoặc 'A: ...', 'B: ...')
    - speaker_1_voice: Voice profile cho nhân vật 1
    - speaker_2_voice: Voice profile cho nhân vật 2
    - speaker_pause: Khoảng nghỉ chuyển lượt giữa 2 người nói (giây, mặc định 0.4s)
    """
    return api_synthesize_dialogue(
        dialogue_script=dialogue_script,
        speaker_1_voice=speaker_1_voice,
        speaker_2_voice=speaker_2_voice,
        output_file_path=output_file_path,
        speaker_pause=speaker_pause,
        steps=steps,
        speed=speed,
        colab_url=colab_url
    )


@mcp.tool()
def synthesize_studio_story(
    story_script: str,
    characters: Optional[List[dict]] = None,
    output_dir: str = "",
    naming_format: str = "name_turn",
    merge_master: bool = True,
    pause_duration: float = 0.20,
    steps: int = 26,
    guidance_scale: float = 2.0,
    colab_url: str = ""
) -> dict:
    """
    Studio sản xuất kịch bản phim, truyện ngắn, đối thoại đa nhân vật không giới hạn (#1, #2, #3, #4...).
    Bảng phân vai chuyên nghiệp: gán Voice, Speed, Emotion/Instruct cho từng nhân vật.
    Xuất file audio riêng biệt theo thứ tự kịch bản ('[Tên]_[Lượt].wav' hoặc '[STT]_[Tên]_[Lượt].wav')
    phục vụ dựng video CapCut / Premiere / DaVinci, kết hợp tùy chọn ghép audio tổng Master ('full_story_master_*.wav').
    - story_script: Kịch bản phân vai (ví dụ: '#1 [Nội dung]' hoặc '[Người dẫn chuyện]: Ngày xửa ngày xưa...')
    - characters: Bảng phân vai dạng danh sách dict, ví dụ: [{'id': 1, 'name': 'Người dẫn chuyện', 'voice_name': 'voice_1', 'speed': 1.0, 'emotion': 'Dẫn chuyện'}, ...]
    - output_dir: Thư mục lưu các file audio thành phẩm (nếu để trống, tự tạo thư mục trong user_data/omnivoice/outputs/)
    - naming_format: 'name_turn' ('[Tên]_[Lượt].wav') hoặc 'seq_name_turn' ('[STT]_[Tên]_[Lượt].wav')
    - merge_master: True để tự động ghép tất cả lượt thoại thành 1 file Full Story Master duy nhất
    - pause_duration: Khoảng lặng giữa các câu thoại khi ghép Master (giây, mặc định 0.20s)
    """
    return api_synthesize_studio_story(
        story_script=story_script,
        characters=characters,
        output_dir=output_dir,
        naming_format=naming_format,
        merge_master=merge_master,
        pause_duration=pause_duration,
        steps=steps,
        guidance_scale=guidance_scale,
        colab_url=colab_url
    )


# ==============================================================================
# GROUP 3: SYSTEM & COLAB GPU TOOLS
# ==============================================================================

@mcp.tool()
def get_system_status() -> dict:
    """
    Kiểm tra trạng thái hệ thống: kết nối Colab GPU (online/offline), độ trễ ping, số lượng voice và thư mục lưu trữ.
    """
    return api_get_system_status()


@mcp.tool()
def set_colab_url(colab_url: str) -> dict:
    """
    Cập nhật đường dẫn Cloudflare Tunnel Colab GPU mới (dạng https://xxxx.trycloudflare.com).
    Hệ thống sẽ kiểm tra kết nối ngay lập tức và lưu vào file config.
    """
    return api_set_colab_url(colab_url)


@mcp.tool()
def purge_gpu_cache(colab_url: str = "") -> dict:
    """
    Giải phóng bộ nhớ đệm VRAM trên Colab GPU để làm sạch tài nguyên đồ họa khi gen xong file dài.
    """
    return api_purge_gpu_cache(colab_url)


# ==============================================================================
# GROUP 4: NON-VERBAL & PRONUNCIATION LEXICON TOOLS
# ==============================================================================

@mcp.tool()
def get_non_verbal_library() -> dict:
    """
    Tra cứu Thư viện 13 Thẻ Biểu Cảm Gốc (Native Paralinguistic Tags) của OmniVoice,
    các thẻ ngắt nghỉ chuẩn xác [pause:Xs], cú pháp phiên âm inline {từ|cách đọc} và hướng dẫn viết kịch bản giàu cảm xúc cho AI.
    - 13 Thẻ Gốc: [laughter] (cười), [sigh] (thở dài), [confirmation-en] (xác nhận),
      [question-ah], [question-oh], [question-en], [question-ei], [question-yi] (ngữ điệu hỏi),
      [surprise-wa], [surprise-oh], [surprise-ah], [surprise-yo] (ngữ điệu kinh ngạc/trầm trồ),
      [dissatisfaction-hnn] (hậm hực/bất mãn).
    - Thẻ Ngắt Nghỉ: [pause:0.3s], [pause:0.5s], [pause:1.0s], [pause:2.0s].
    - Cú pháp Phiên Âm: {từ_gốc|cách_đọc} (ví dụ: '{ChatGPT|Chát Gờ Pờ Tê}').
    """
    return api_get_non_verbal_library()


@mcp.tool()
def manage_pronunciation_lexicon(
    action: str = "list",
    word: Optional[str] = None,
    reading: Optional[str] = None
) -> dict:
    """
    Quản lý Từ Điển Phát Âm Toàn Cục (Pronunciation Lexicon) của OmniVoice Studio.
    Cho phép AI Agent tra cứu danh sách từ thay thế, thêm từ mới, hoặc xóa từ viết tắt/thuật ngữ.
    - action: 'list' (xem tất cả), 'add' (thêm/sửa từ), 'delete' (xóa từ), 'clear' (xóa hết)
    - word: Từ gốc cần thay thế (bắt buộc khi action='add' hoặc 'delete', ví dụ: 'AI', 'Claude', '1995')
    - reading: Cách đọc chuẩn cho AI (bắt buộc khi action='add', ví dụ: 'Ây-Ai', 'Cờ-lót', 'Một nghìn chín trăm chín mươi lăm')
    """
    return api_manage_pronunciation_lexicon(action=action, word=word, reading=reading)


# ==============================================================================
# GROUP 5: MCP RESOURCES & PROMPTS
# ==============================================================================

@mcp.resource("omnivoice://voices")
def resource_voices() -> str:
    """Tài nguyên danh sách tất cả các voice profile trong hệ thống OmniVoice dạng JSON."""
    data = api_list_voices()
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.resource("omnivoice://status")
def resource_status() -> str:
    """Tài nguyên thông tin trạng thái hệ thống và Colab GPU dạng JSON."""
    data = api_get_system_status()
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.prompt()
def narration_storytelling(topic: str, language: str = "vi") -> str:
    """Kịch bản mẫu hướng dẫn LLM tạo audio triết lý / truyện kể truyền cảm qua OmniVoice."""
    return f"""Bạn là một chuyên gia sản xuất nội dung YouTube audio về chủ đề: '{topic}'.
Hãy thực hiện các bước sau với OmniVoice MCP:
1. Gọi tool `list_voices` để tìm các giọng phù hợp với ngôn ngữ '{language}'.
2. Soạn đoạn văn bản truyền cảm, câu từ sâu sắc (độ dài khoảng 150 - 300 từ).
3. Gọi tool `synthesize_text` với voice_name đã chọn, thiết lập instruct='calm and deep voice', sentence_pause=0.8.
4. Trả về đường dẫn file audio .wav kết quả cho người dùng.
"""


# ==============================================================================
# SERVER ENTRY POINT
# ==============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="OmniVoice Model Context Protocol (MCP) Server")
    parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio", help="Giao thức truyền tải (stdio hoặc sse)")
    parser.add_argument("--port", type=int, default=8000, help="Cổng mạng khi chạy transport sse (mặc định 8000)")
    args = parser.parse_args()

    if args.transport == "sse":
        print(f"[OmniVoice MCP] Khởi chạy máy chủ SSE tại cổng {args.port}...")
        mcp.settings.port = args.port
        mcp.run(transport="sse")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
