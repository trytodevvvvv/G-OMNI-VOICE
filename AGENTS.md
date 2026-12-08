# G-OmniVoice Studio (VN · EN) - Development & Agent Harness

Tài liệu này chứa toàn bộ quy tắc tương tác, chuẩn mực kiến trúc, quy chuẩn GPU Colab/Kaggle và **quy trình đóng gói phát hành Portable Plug-and-Play** bắt buộc cho mọi AI Assistant và lập trình viên khi làm việc trên kho mã nguồn **G-OmniVoice Studio (VN · EN)**.

---

## 🏛️ 1. Tổng quan Dự án & Kiến trúc (Project Architecture)

- **Engine cốt lõi:** `g-group-ai-lab/g-omnivoice` (24 kHz, tập trung chuyên sâu **Tiếng Việt Core** + **Tiếng Anh**, gated repo trên Hugging Face).
- **Ứng dụng Desktop:** `omnivoice_desktop.py` (launcher mỏng khởi chạy PySide6 / Qt6 & re-export API cho test).
- **Backend GPU Cloud:** Google Colab & Kaggle Dual-GPU T4 x2 (kết nối qua Cloudflare Tunnel `trycloudflare.com`, tự động fallback DNS-over-HTTPS trong `omnivoice/utils/colab_client.py`).
- **Kiến trúc phân tầng module (Modular Clean Architecture):**
  ```text
  G-OMNI-VOICE/
  ├── omnivoice_desktop.py               # Launcher mỏng khởi chạy PySide6 & re-export API
  ├── omnivoice_mcp.py                   # Entry-point MCP Server (stdio / SSE)
  ├── colab/                             # 5 file Server GPU (luôn đồng bộ nguyên tử):
  │   ├── colab_run_script.py            # Code cấp cho nút Copy Colab
  │   ├── colab_server.py                # Server Colab chuẩn
  │   ├── kaggle_t4x2_server.py          # Server Kaggle T4 x2 (cấp cho Copy Kaggle)
  │   ├── OmniVoice_Colab_Server.ipynb
  │   └── OmniVoice_Kaggle_T4x2_Server.ipynb
  ├── omnivoice/
  │   ├── gui/
  │   │   ├── main_window.py             # Cửa sổ chính, Sidebar workflow, HF Key badge, Theme Dark/Light
  │   │   ├── workflow_widget.py         # Điều phối pipeline, Progress, nút Duyệt Câu Lỗi (QA)
  │   │   ├── styles.py                  # Token theme Dark/Light & QSS
  │   │   ├── voice_library.py           # Thư viện giọng nói (VN / EN)
  │   │   ├── tabs/                      # 4 Tab độc lập (Component-Mixin):
  │   │   │   ├── clone_tab.py           # Voice Clone + Batch Queue (.txt)
  │   │   │   ├── srt_tab.py             # Voice SRT
  │   │   │   ├── podcast_tab.py         # Multi-speaker 2 người
  │   │   │   └── studio_tab.py          # Multi-speaker-Studio (N nhân vật)
  │   │   ├── dialogs/
  │   │   │   ├── create_voice_dialog.py # Tạo Voice Chuẩn, Cross-lingual & Mix Voice
  │   │   │   ├── pronunciation_dialog.py# Từ điển phát âm & 13 thẻ biểu cảm Non-Verbal
  │   │   │   ├── qa_review_dialog.py    # Bảng duyệt, sửa, nghe thử & gen lại từng câu / toàn bộ
  │   │   │   ├── settings_dialog.py     # Cài đặt Steps, HF Access Key, xuất Notebook READY
  │   │   │   ├── mcp_dialog.py          # Cổng kết nối MCP
  │   │   │   └── about_dialog.py        # Giới thiệu & thông tin phiên bản
  │   │   └── widgets/
  │   │       └── studio_combo_box.py    # ComboBox phẳng chống cắt chữ & khóa lăn chuột
  │   ├── workers/                       # QThread workers tách biệt hoàn toàn
  │   ├── models/                        # Config & model wrapper
  │   ├── mcp/                           # Model Context Protocol server & PCM boundary
  │   └── utils/                         # colab_client, non_verbal, proper_noun_filter, duration,
  │                                      # audio_qa, audio_mastering, text, voice_utils, studio_constants
  └── tests/                             # Bộ Unit Tests (unittest discover -s tests)
  ```

---

## 🧭 2. Quy tắc Vàng khi tương tác với Người dùng (Interaction Protocols)

### 📌 Quy tắc 1: Xác nhận phương án trước — KHÔNG tự ý sửa code
- Khi người dùng yêu cầu thêm tính năng, sửa lỗi, đổi giao diện hoặc tối ưu:
  1. Phân tích nguyên nhân / hiện trạng dựa trên file và dữ liệu thực tế.
  2. Trình bày phương án xử lý rõ ràng, ngắn gọn.
  3. **CHỜ người dùng xác nhận (`OK`, `OK thực hiện`, `OK nâng cấp`...)** mới bắt đầu chỉnh sửa file (kể cả file test).

### 📌 Quy tắc 2: Không tự ý `git push` khi chưa có lệnh
- Mọi chỉnh sửa sau khi được duyệt chỉ giữ ở local trừ khi người dùng yêu cầu rõ (*"đẩy code lên github"*, *"push lên github"*).
- Khi người dùng chỉ yêu cầu *"đẩy code lên github"*: chỉ stage, kiểm tra không lọt secret/token và đẩy nguyên trạng code hiện tại của người dùng; tuyệt đối không tự ý sửa thêm file nguồn nếu chưa được duyệt.

### 📌 Quy tắc 3: Không tự ý đóng gói `.zip` khi chưa được yêu cầu
- Sửa code, chạy test hay `git push` **không** tự động kích hoạt đóng gói `.zip`.
- Chỉ thực hiện đóng gói khi người dùng yêu cầu trực tiếp (*"đóng gói ứng dụng"*, *"đóng gói file zip"*).

### 📌 Quy tắc 4: Giữ sạch 100% thư mục source & không gian bên ngoài
- Tuyệt đối không tạo file rác, junction/symlink hay file tạm nằm lại trong thư mục dự án hoặc bên ngoài không kiểm soát.
- Mọi thao tác đóng gói phải chạy hoàn toàn trong **thư mục tạm cách ly (`tempfile`)** và tự xóa thư mục tạm sau khi nén xong.

---

## 📦 3. Quy trình Đóng gói Ứng dụng Chuẩn (Portable Plug-and-Play Packaging)

> [!IMPORTANT]
> **Mặc định khi người dùng nói *"đóng gói ứng dụng"* / *"đóng gói file zip"* để gửi cho người khác dùng được ngay:**
> Luôn đóng gói dạng **Portable Plug-and-Play (Zero-Install)** tại `D:\TOOL YOUTUBE\G-OmniVoice-Studio-<version>-Portable.zip`.
> Chỉ đóng gói bản Clean nhẹ (không kèm `python_env`) hoặc bản Backup cá nhân khi người dùng yêu cầu riêng.

### A. Nguyên tắc bất biến khi đóng gói
1. **Zero Impact on Source Code:**
   - Sử dụng `tempfile.mkdtemp(...)` làm vùng staging độc lập; copy có chọn lọc từ thư mục dự án, tuyệt đối **không** chỉnh sửa, thêm hay xóa bất kỳ file nào trong thư mục source code đang làm việc (`git status` trước và sau khi đóng gói phải giống hệt nhau).
2. **Môi trường Portable `python_env\` tích hợp sẵn (0 giây cài đặt trên máy nhận):**
   - Bao gồm `python_env\` với Python 3.11 Embeddable + Visual C++ runtime DLL (`vcruntime140.dll`, `msvcp140.dll`) + file `python311._pth` có đủ `.` và `Lib\site-packages` + `import site`.
   - Đủ trọn bộ thư viện runtime tương thích phiên bản:
     - `PySide6` (giao diện Desktop Qt6)
     - `torch` bản **CPU** + `torchaudio` bản **CPU** trùng phiên bản (tránh `ModuleNotFoundError: No module named 'torchaudio'` khi load `omnivoice.models.omnivoice` / `omnivoice.utils.audio`)
     - `scipy` (cho bộ mastering `-14 LUFS`, high-pass & de-esser trong `omnivoice/utils/audio_mastering.py`)
     - `soundfile`, `numpy`, `requests`, `certifi`
3. **File khởi chạy `run.bat` chuẩn Portable:**
   - Tạo `run.bat` ngay tại gốc gói `G-OmniVoice-Studio\`:
     - Đặt `chcp 65001`, `cd /d "%~dp0"`, `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`.
     - Ưu tiên tuyệt đối `python_env\python.exe` (fallback `venv\Scripts\python.exe` → `python` hệ thống).
     - Kiểm tra `omnivoice_desktop.py` tồn tại, chạy app và nếu exit code khác `0` thì in rõ `startup_error.log` / hướng dẫn khắc phục + `pause`.
4. **Thành phần chuẩn bên trong `G-OmniVoice-Studio/` của gói Portable:**
   - `python_env/` (Python runtime + `Lib/site-packages`)
   - `run.bat`
   - `omnivoice_desktop.py`, `omnivoice_mcp.py`
   - `omnivoice/` (toàn bộ mã nguồn app, đã xóa sạch `__pycache__` và `*.pyc`)
   - `colab/` (đủ 5 file server/notebook đồng bộ mới nhất)
   - `requirements.txt`, `README.md`
   - `user_data/omnivoice/` sạch: chỉ giữ `assets/` và `pronunciation_lexicon.json`; tạo sẵn các thư mục rỗng `voices/`, `outputs/`, `previews/`, `exports/`.

### B. Danh sách CẤM đưa vào gói phân phối gửi người khác
Tuyệt đối loại bỏ khỏi mọi bản zip gửi người khác (Portable hoặc Clean):
- **Dữ liệu bí mật & cá nhân:** `user_data/omnivoice/config.json` (chứa Hugging Face Access Key), `user_data/omnivoice/workflows.json` (chứa đường dẫn/tên workflow riêng), toàn bộ `*.pt` trong `voices/`, toàn bộ `*.wav` trong `outputs/`, `previews/`, `temp/`, `exports/`.
- **File phát triển nội bộ & lịch sử:** `.git/`, `.github/`, `.agents/`, `.claude/`, `AGENTS.md`, `tests/`, `build_light_package.bat`, `pyproject.toml`, `uv.lock`, `LICENSE`, `.gitignore`, `.pytest_cache/`, `__pycache__/`, `*.pyc`, `*.pyo`.

*(Lưu ý: Nếu người dùng yêu cầu thêm một bản **Clean nhẹ không kèm `python_env`** để máy đã có Python tự cài, phải tạo `install.bat` trong staging — cài `torch` + `torchaudio` bản CPU và `-r requirements.txt scipy mcp` qua CDN tốc độ cao có fallback PyPI, sau khi cài xong mới tự sinh `run.bat`, không để sẵn `run.bat` trong bản Clean chưa cài thư viện. Nếu người dùng yêu cầu bản **Backup cá nhân**, giữ `voices/`, `config.json`, `workflows.json`, `tests/` và đặt tên rõ `...-Backup.zip` để không bao giờ gửi nhầm cho người ngoài.)*

### C. Cổng kiểm chứng bắt buộc trước khi bàn giao file `.zip`
Trước khi báo hoàn tất cho người dùng, bắt buộc phải tự kiểm tra đủ 3 bước trên chính gói trong staging và file `.zip` kết quả:
1. **Runtime Smoke Test trực tiếp bằng `python_env\python.exe`** (đặt `QT_QPA_PLATFORM=offscreen`, chạy tại `cwd=app_dir`):
   - Import thành công `PySide6`, `torch`, `torchaudio`, `scipy`, `soundfile`, `numpy`, `requests`, `omnivoice_desktop`.
   - Khởi tạo thành công `MainWindow()` (xác nhận tự sinh 3 workflow mặc định khi chưa có `workflows.json`).
   - Chạy thử `apply_youtube_broadcast_mastering()` và `preprocess_script_for_tts()`.
   - **Quan trọng:** Sau khi smoke test chạy xong, **xóa ngay** các file phát sinh tạm trong staging (`user_data/omnivoice/workflows.json`, `config.json`, `__pycache__` mới tạo trong `omnivoice/`) trước khi nén.
2. **Quét an toàn file `.zip` đầu ra:**
   - Mở `zipfile.ZipFile(...)` kiểm tra ngoài `python_env/` tuyệt đối **0** có `config.json`, `workflows.json`, `.pt`, `.wav`, `.git/`.
   - Xác nhận có đủ `run.bat`, `python_env/python.exe`, `omnivoice_desktop.py`, `colab/OmniVoice_Colab_Server.ipynb`, `omnivoice/utils/audio_qa.py`, `omnivoice/utils/audio_mastering.py`.
3. **Kiểm tra `git status`:** Thư mục source code sạch 100% như trước khi đóng gói.

---

## 🔒 4. Bảo mật & Quyền riêng tư (Git / GitHub)

- File `.gitignore` luôn chặn `user_data/omnivoice/config.json`, `user_data/omnivoice/workflows.json`, `user_data/omnivoice/voices/*`, `user_data/omnivoice/outputs/`, `user_data/omnivoice/exports/`, `*.pt`.
- **Tuyệt đối không** hardcode Hugging Face Token (`hf_...`) vào các file tracked trong `colab/` hoặc `omnivoice/`. Token chỉ lưu tại `user_data/omnivoice/config.json` cục bộ và được nhúng tự động vào clipboard / file xuất `user_data/omnivoice/exports/*_READY.ipynb` khi người dùng bấm Copy hoặc Xuất Notebook.
- Trước mỗi lần `git commit` / `git push`, luôn quét diff chống lọt token (`hf_...`, API key).

---

## ⚙️ 5. Chuẩn mực Kỹ thuật & Đồng bộ Server GPU (VN Core + EN)

1. **Đồng bộ nguyên tử 5 điểm khi sửa Backend GPU:**
   Mọi thay đổi ở server GPU phải được đồng bộ đồng thời tại cả 5 file + cập nhật `EXPECTED_SERVER_VERSION` trong `omnivoice/utils/colab_client.py`:
   - `colab/colab_run_script.py`
   - `colab/colab_server.py`
   - `colab/kaggle_t4x2_server.py`
   - `colab/OmniVoice_Colab_Server.ipynb`
   - `colab/OmniVoice_Kaggle_T4x2_Server.ipynb`
2. **Bảo toàn Bước 1 trong Notebook / Script Colab & Kaggle:**
   Tuyệt đối không xóa hoặc lược bỏ block `!pip install` / `cloudflared` ở Bước 1.
3. **Định hướng phát âm & âm học G-OmniVoice (English-Native Hybrid + Single-Pass):**
   - **Không cắt rời từng từ để ghép audio** (tránh gãy ngữ điệu kiểu loa tổng đài).
   - Giữ nguyên tiếng Anh tự nhiên cho tên CLB/cầu thủ phổ thông (`Manchester United`, `Arsenal`, `Liverpool`, `Chelsea`, `Old Trafford`...); chuẩn hóa nhẹ theo chính tả gợi âm tiếng Anh (`English-Native Respelling`, không Việt hóa chối tai) cho tên châu Âu/Anh bất quy tắc (`Tottenham → Tottnum`, `Derby → Darby`, `RB Leipzig → RB Lipezig`, `Wirtz → Virts`, `Tchouaméni → Chuameni`...) và tự khử dấu ngoại lai (`Roméo → Romeo`, `Théo → Theo`, `Léo → Leo`, `Raúl → Raul`, `Aït-Nouri → Ait-Nouri`).
   - Chế độ `Auto` (`language=None`) tự phân tuyến từng câu/chunk (`vi_pure → Vietnamese`, `en_pure → English`, `vi_en_mixed → None`).
4. **Chống khựng, Mastering `-14 LUFS`, Auto-QA 3 lớp & QA Review:**
   - Ước lượng thời lượng theo **âm tiết** (`omnivoice/utils/duration.py`), khóa biên `speed_factor` an toàn cho mẫu ngắn, không chèn dấu phẩy giả trước `khi`/`sau`/`để`/`khiến`.
   - Auto-QA kiểm tra cả **Silence Glitches + F0 Pitch Spike + Whisper ASR Batch GPU**; hỗ trợ bảng `QAReviewDialog` tạo lại từng câu hoặc toàn bộ, cập nhật `subtitles_synced.srt` khớp mili-giây và mastering chuẩn YouTube `-14 LUFS`.
5. **Chuẩn UI/UX & Kiểm thử:**
   - Không viết dồn logic quay lại `omnivoice_desktop.py`; giữ nguyên kiến trúc module.
   - Luôn khóa lăn chuột đổi nhầm giá trị (`WheelGuardFilter` / `StudioComboBox`); chỉ lưu slider ở `sliderReleased`; đồng bộ Dark/Light Theme; không dùng popup chặn cho thao tác nhanh.
   - Luôn kiểm tra JSON `.ipynb` và chạy `python -m unittest discover -s tests -v` trước khi chốt nâng cấp code.
