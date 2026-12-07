# Hướng Dẫn Sử Dụng Google Colab GPU Với OmniVoice Desktop

Tài liệu này hướng dẫn cách sử dụng GPU miễn phí trên Google Colab (Tesla T4 / A100 / L4) để tăng tốc độ tạo giọng nói, clone voice và sinh sub SRT mà không tốn tài nguyên máy tính cá nhân.

---

## 🚀 Các Bước Thực Hiện (Chỉ 2 phút)

### Bước 1: Mở Notebook trên Google Colab
1. Truy cập [Google Colab](https://colab.research.google.com/).
2. Bạn có thể:
   - Chọn tab **Upload** (Tải lên) và chọn file `colab/OmniVoice_Colab_Server.ipynb` trong thư mục này.
   - **HOẶC:** Tạo 1 Notebook mới tinh trên Google Colab và sao chép toàn bộ đoạn code ở mục [Code Chạy Trực Tiếp Trên Colab](#-code-chạy-trực-tiếp-trên-colab) bên dưới dán vào rồi chạy!

### Bước 2: Bật GPU
1. Trên menu trên cùng của Colab, vào **Runtime** (Thời gian chạy) ➔ **Change runtime type** (Thay đổi loại phần cứng).
2. Tại mục **Hardware accelerator** (Trình tăng tốc phần cứng), chọn **T4 GPU** (hoặc A100 / L4 nếu có Colab Pro).
3. Bấm **Save** (Lưu).

### Bước 3: Chạy Server
1. Bấm menu **Runtime** ➔ **Run all** (hoặc phím tắt `Ctrl + F9`).
2. Chờ 2-3 phút để Colab tự động tải model AI và thiết lập đường hầm Cloudflare Tunnel.
3. Khi hoàn tất, Colab sẽ in ra một khung thông báo có đường link màu xanh:
   ```text
   👉 ĐƯỜNG LINK COLAB CỦA BẠN: https://xxxx-xxxx-xxxx.trycloudflare.com
   ```

### Bước 4: Kết Nối Trên OmniVoice Desktop Client
1. Mở phần mềm **OmniVoice Desktop Client** trên máy tính của bạn.
2. Tại thanh điều khiển phần cứng trên cùng:
   - Chọn chế độ: **☁️ Google Colab GPU (Cloud)**.
   - Dán đường link Cloudflare vừa copy ở Bước 3 vào ô **Colab URL**.
   - Bấm nút **Kết nối**.
3. Khi biểu tượng trạng thái chuyển sang màu xanh:
   ```text
   ● Đã kết nối Colab · GPU sẵn sàng (Tesla T4 - 15GB VRAM)
   ```
   Bạn đã sẵn sàng sử dụng toàn bộ tính năng Voice Clone, Create Voice và Voice SRT với tốc độ GPU của Google Colab!

---

## 💻 Code Chạy Trực Tiếp Trên Colab (Copy 1-Click)

Bạn có thể copy toàn bộ đoạn mã bên dưới và dán vào 1 ô (cell) trên Google Colab:

```python
# ==============================================================================
# OMNIVOICE COLAB GPU SERVER (CLOUDFLARE TUNNEL)
# Bản quyền: Đặng Bảo Hưng - 0338484668
# ==============================================================================
# BƯỚC 1: Cài đặt thư viện AI, FastAPI & Cloudflared
# ==============================================================================
!pip install -q fastapi uvicorn pydantic nest-asyncio soundfile accelerate transformers
!pip install -q git+https://github.com/trytodevvvvv/omnivoice.git
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
!dpkg -i cloudflared-linux-amd64.deb > /dev/null 2>&1

# ==============================================================================
# BƯỚC 2: Khởi tạo Model OmniVoice trên GPU Colab
# ==============================================================================
import os
import io
import time
import base64
import torch
import numpy as np
import soundfile as sf
from omnivoice import OmniVoice, OmniVoiceGenerationConfig
import omnivoice.models.omnivoice
from omnivoice.utils.text import chunk_text_punctuation
from omnivoice.utils.audio import cross_fade_chunks

if hasattr(torch.serialization, 'add_safe_globals'):
    torch.serialization.add_safe_globals([omnivoice.models.omnivoice.VoiceClonePrompt])

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--> Đang nạp model OmniVoice vào GPU ({torch.cuda.get_device_name(0)})...")
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=DEVICE,
    dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    load_asr=True
)

def patched_estimate_target_tokens(self, text, ref_text=None, num_ref_audio_tokens=None, speed=1.0):
    if num_ref_audio_tokens is None or ref_text is None or len(ref_text) == 0:
        ref_text = "Nice to meet you."
        num_ref_audio_tokens = 25
    frame_rate = getattr(self.audio_tokenizer.config, 'frame_rate', 25.0)
    ref_duration_sec = num_ref_audio_tokens / frame_rate
    est_sec = self.duration_estimator.estimate_duration(text, ref_text, ref_duration_sec, low_threshold=None)
    if speed is not None and speed > 0 and speed != 1.0:
        est_sec = est_sec / speed
    return max(1, int(est_sec * frame_rate))

model._estimate_target_tokens = patched_estimate_target_tokens.__get__(model, type(model))
if hasattr(model, 'estimate_num_tokens'):
    model.estimate_num_tokens = patched_estimate_target_tokens.__get__(model, type(model))

def patched_estimate_duration(target_text, ref_text, ref_duration, low_threshold=None, boost_strength=3):
    if ref_duration <= 0 or not ref_text:
        return 0.0
    ref_weight = model.duration_estimator.calculate_total_weight(ref_text)
    if ref_weight == 0:
        return 0.0
    speed_factor = max(1.0, ref_weight / ref_duration)
    target_weight = model.duration_estimator.calculate_total_weight(target_text)
    return target_weight / speed_factor

model.duration_estimator.estimate_duration = patched_estimate_duration
print("--> Model OmniVoice đã sẵn sàng trên GPU!")

# ==============================================================================
# BƯỚC 3: Xây dựng API Server với FastAPI
# ==============================================================================
try:
    import importlib
    nest_asyncio = importlib.import_module("nest_asyncio")
except Exception:
    nest_asyncio = None
import uvicorn
import threading
import subprocess
import re
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List

app = FastAPI(title="OmniVoice Colab Server")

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
    position_temperature: Optional[float] = 5.0
    denoise: Optional[bool] = True

class CreateVoiceRequest(BaseModel):
    ref_audio_base64: str
    ref_audio_ext: Optional[str] = "wav"
    ref_text: Optional[str] = ""
    voice_name: Optional[str] = "voice"

class SrtBlock(BaseModel):
    text: str
    start: float
    end: float

class SrtBatchRequest(BaseModel):
    blocks: List[SrtBlock]
    voice_clone_prompt_base64: Optional[str] = ""
    speed: Optional[float] = 1.0
    language: Optional[str] = None
    num_step: Optional[int] = 32
    guidance_scale: Optional[float] = 2.0
    t_shift: Optional[float] = 0.1
    layer_penalty_factor: Optional[float] = 5.0
    class_temperature: Optional[float] = 0.0
    position_temperature: Optional[float] = 5.0
    denoise: Optional[bool] = True

@app.get("/")
@app.get("/health")
def health_check():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    free_mem, total_mem = torch.cuda.mem_get_info(0) if torch.cuda.is_available() else (0, 0)
    return {
        "status": "ready",
        "gpu_info": f"{gpu_name} ({free_mem / 1024**3:.1f}GB / {total_mem / 1024**3:.1f}GB free)",
        "sampling_rate": model.sampling_rate
    }

import uuid

TASKS = {}
TASKS_LOCK = threading.Lock()

def _execute_generate(req: SynthesisRequest):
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
        denoise=req.denoise
    )

    kwargs = {
        "voice_clone_prompt": prompt,
        "speed": req.speed,
        "generation_config": gen_config,
        "language": req.language if req.language != "Auto" else None,
    }
    if req.instruct:
        kwargs["instruct"] = req.instruct

    text_input = req.text if isinstance(req.text, str) else str(req.text)

    # Nếu văn bản ngắn (<= 150 ký tự) hoặc chỉ định duration cụ thể
    if len(text_input) <= 150 or req.duration is not None:
        if req.duration is not None:
            kwargs["duration"] = req.duration
        audio = model.generate(text=text_input, **kwargs)
        waveform = (audio[0] * 32767).astype(np.int16)
    else:
        # Tối ưu văn bản dài: Chia thành các câu và chạy Batching song song 4 câu cùng lúc trên GPU!
        chunks = chunk_text_punctuation(text_input, chunk_len=120, min_chunk_len=5)
        chunks = [c.strip() for c in chunks if c.strip()]
        if not chunks:
            chunks = [text_input]

        batch_size = 4  # 4 câu được xử lý song song trên Tensor Cores của Tesla T4
        audio_chunks = []
        for i in range(0, len(chunks), batch_size):
            chunk_batch = chunks[i : i + batch_size]
            batch_audios = model.generate(text=chunk_batch, **kwargs)
            for a in batch_audios:
                if a.ndim == 1:
                    a = a[np.newaxis, :]  # Định dạng (C, T) cho cross_fade_chunks
                audio_chunks.append(a)

        # Nối các câu lại với nhịp thở tự nhiên (0.25s) và cross-fade êm ái
        merged_audio = cross_fade_chunks(audio_chunks, model.sampling_rate, silence_duration=0.25)
        waveform = (merged_audio.squeeze() * 32767).astype(np.int16)

    out_buf = io.BytesIO()
    sf.write(out_buf, waveform, model.sampling_rate, format="WAV")
    out_buf.seek(0)
    audio_b64 = base64.b64encode(out_buf.read()).decode("utf-8")

    return {
        "success": True,
        "audio_base64": audio_b64,
        "sampling_rate": model.sampling_rate
    }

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
        denoise=req.denoise
    )

    blocks = req.blocks
    batch_size = 4
    total_blocks = len(blocks)
    total_batches = (total_blocks + batch_size - 1) // batch_size
    results = []

    for batch_idx in range(total_batches):
        start_i = batch_idx * batch_size
        end_i = min(start_i + batch_size, total_blocks)
        batch_blocks = blocks[start_i:end_i]

        block_texts = [b.text for b in batch_blocks]
        block_durations = [b.end - b.start for b in batch_blocks]

        kwargs = {
            "text": block_texts,
            "generation_config": gen_config,
            "voice_clone_prompt": prompt,
            "language": req.language if req.language != "Auto" else None,
            "duration": block_durations,
            "speed": req.speed
        }

        audio_list = model.generate(**kwargs)

        for idx, block_audio in enumerate(audio_list):
            if len(block_audio.shape) > 1:
                block_audio = block_audio.squeeze()
            out_buf = io.BytesIO()
            sf.write(out_buf, block_audio, model.sampling_rate, format="WAV")
            out_buf.seek(0)
            results.append({
                "audio_base64": base64.b64encode(out_buf.read()).decode("utf-8")
            })

    return {
        "success": True,
        "results": results,
        "sampling_rate": model.sampling_rate
    }

def _run_async_worker(task_id: str, fn, req):
    try:
        res = fn(req)
        with TASKS_LOCK:
            TASKS[task_id] = {"status": "completed", "result": res}
    except Exception as e:
        with TASKS_LOCK:
            TASKS[task_id] = {"status": "failed", "error": str(e)}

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

@app.get("/task_status/{task_id}")
def get_task_status(task_id: str):
    with TASKS_LOCK:
        task = TASKS.get(task_id)
    if not task:
        return {"status": "failed", "error": "Task not found"}
    if task["status"] == "completed":
        with TASKS_LOCK:
            TASKS.pop(task_id, None)
        return {"status": "completed", "result": task["result"]}
    elif task["status"] == "failed":
        with TASKS_LOCK:
            TASKS.pop(task_id, None)
        return {"status": "failed", "error": task.get("error", "Unknown error")}
    else:
        return {"status": "processing"}

@app.post("/generate")
def generate_audio(req: SynthesisRequest):
    try:
        return _execute_generate(req)
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/create_voice")
def create_voice(req: CreateVoiceRequest):
    import tempfile
    tmp_path = None
    try:
        raw_bytes = base64.b64decode(req.ref_audio_base64)
        ext = req.ref_audio_ext or "wav"
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as f:
            f.write(raw_bytes)
            tmp_path = f.name

        prompt = model.create_voice_clone_prompt(
            ref_audio=tmp_path,
            ref_text=req.ref_text.strip() if req.ref_text and req.ref_text.strip() else None
        )

        out_buf = io.BytesIO()
        torch.save(prompt, out_buf)
        out_buf.seek(0)
        prompt_b64 = base64.b64encode(out_buf.read()).decode("utf-8")

        return {
            "success": True,
            "voice_name": req.voice_name,
            "prompt_base64": prompt_b64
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
            denoise=req.denoise
        )

        blocks = req.blocks
        batch_size = 4
        total_blocks = len(blocks)
        total_batches = (total_blocks + batch_size - 1) // batch_size
        results = []

        for batch_idx in range(total_batches):
            start_i = batch_idx * batch_size
            end_i = min(start_i + batch_size, total_blocks)
            batch_blocks = blocks[start_i:end_i]

            block_texts = [b.text for b in batch_blocks]
            block_durations = [b.end - b.start for b in batch_blocks]

            kwargs = {
                "text": block_texts,
                "generation_config": gen_config,
                "voice_clone_prompt": prompt,
                "language": req.language if req.language != "Auto" else None,
                "duration": block_durations,
                "speed": req.speed
            }

            audio_list = model.generate(**kwargs)

            for idx, block_audio in enumerate(audio_list):
                if len(block_audio.shape) > 1:
                    block_audio = block_audio.squeeze()
                out_buf = io.BytesIO()
                sf.write(out_buf, block_audio, model.sampling_rate, format="WAV")
                out_buf.seek(0)
                results.append({
                    "audio_base64": base64.b64encode(out_buf.read()).decode("utf-8")
                })

        return {
            "success": True,
            "results": results,
            "sampling_rate": model.sampling_rate
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

# ==============================================================================
# BƯỚC 4: Chạy Server ngầm & Khởi tạo Cloudflare Tunnel
# ==============================================================================
def run_api():
    nest_asyncio.apply()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

threading.Thread(target=run_api, daemon=True).start()
time.sleep(2)

if os.path.exists("cloudflare.log"):
    os.remove("cloudflare.log")

tunnel_proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", "http://127.0.0.1:8000", "--logfile", "cloudflare.log"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL
)

public_url = None
print("Đang khởi tạo đường hầm Cloudflare...")
for _ in range(30):
    time.sleep(1)
    if os.path.exists("cloudflare.log"):
        with open("cloudflare.log", "r", encoding="utf-8", errors="ignore") as f:
            matches = re.findall(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", f.read())
            if matches:
                public_url = matches[0]
                break

if public_url:
    print("\n" + "=" * 65)
    print("🚀 ĐÃ KẾT NỐI GPU COLAB THÀNH CÔNG!")
    print(f"👉 DÁN LINK NÀY VÀO TOOL DESKTOP: {public_url}")
    print("=" * 65 + "\n")
    print("⏳ Server đang chạy ngầm... Giữ tab Colab mở để sử dụng GPU.")
    try:
        tunnel_proc.wait()
    except KeyboardInterrupt:
        print("Đã dừng server.")
else:
    print("❌ Lỗi: Không thể lấy được link Cloudflare. Vui lòng thử lại.")
```

---

## 💡 Lưu Ý Quan Trọng
- **Cloudflare Tunnel hoàn toàn miễn phí:** Bạn không cần phải đăng ký tài khoản hay cấu hình token như ngrok.
- **Dữ liệu Voice an toàn trên máy bạn:** Toàn bộ file mẫu giọng (`.pt`) vẫn được lưu trữ và quản lý trực tiếp trong thư mục `user_data/omnivoice/voices/` trên máy tính cá nhân của bạn.
- **Mỗi lần bật lại Colab:** Cloudflare sẽ cấp một đường link mới ngẫu nhiên. Bạn chỉ cần dán link mới vào tool là tiếp tục sử dụng bình thường.
