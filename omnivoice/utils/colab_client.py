import os
import io
import re
import time
import socket
import base64
import logging
import importlib
import threading
import urllib.parse
import requests
import json
import numpy as np
import soundfile as sf


EXPECTED_SERVER_VERSION = "2026.12.23-gomnivoice-vn-en-v15"
_NON_VERBAL_MTIME = 0.0


def _load_fresh_non_verbal():
    """Tự động nạp nóng (hot-reload) module non_verbal nếu file trên ổ đĩa vừa được cập nhật mà chưa tắt mở lại App."""
    global _NON_VERBAL_MTIME
    import omnivoice.utils.non_verbal as nv_mod
    try:
        mod_file = getattr(nv_mod, "__file__", "")
        if mod_file and os.path.exists(mod_file):
            cur_mtime = os.path.getmtime(mod_file)
            if _NON_VERBAL_MTIME > 0.0 and cur_mtime != _NON_VERBAL_MTIME:
                nv_mod = importlib.reload(nv_mod)
            _NON_VERBAL_MTIME = cur_mtime
    except Exception:
        pass
    return nv_mod


_DOH_LOCK = threading.Lock()
_DOH_TLS = threading.local()
_DOH_HOST_IP_CACHE = {}   # host.lower() -> (ipv4, expire_ts)
_MANAGED_DOH_HOSTS = set()
_DOH_HOOK_INSTALLED = False
_DOH_ENDPOINTS = (
    "https://1.1.1.1/dns-query",
    "https://1.0.0.1/dns-query",
    "https://dns.google/resolve",
)


def _is_valid_ipv4(addr: str) -> bool:
    if not addr or not isinstance(addr, str):
        return False
    try:
        socket.inet_aton(addr.strip())
        return True
    except OSError:
        return False


def _ensure_doh_urllib3_hook():
    """
    Cài đặt bộ móc kết nối DNS-over-HTTPS dự phòng (idempotent, an toàn đa luồng)
    cho urllib3: khi DNS mặc định của Windows/Router bị trễ hoặc dính Negative Cache
    với tên miền trycloudflare.com vừa khởi tạo, tự động phân giải IP qua 1.1.1.1 DoH
    mà vẫn giữ nguyên TLS SNI & xác thực chứng chỉ HTTPS của tên miền gốc.
    """
    global _DOH_HOOK_INSTALLED
    if _DOH_HOOK_INSTALLED:
        return
    with _DOH_LOCK:
        if _DOH_HOOK_INSTALLED:
            return
        try:
            import urllib3.util.connection as _u3_conn
        except Exception:
            return

        _orig_create_conn = _u3_conn.create_connection

        def _doh_aware_create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None, socket_options=None):
            host, port = address[0], address[1]
            host_l = (host or "").strip().lower()

            # Không can thiệp nếu đang truy vấn IP trực tiếp hoặc đang ở bên trong nhánh DoH
            if getattr(_DOH_TLS, "in_doh_lookup", False) or _is_valid_ipv4(host_l) or ":" in host_l:
                return _orig_create_conn(address, timeout=timeout, source_address=source_address, socket_options=socket_options)

            # 1. Nếu đã có IP được phân giải từ DoH còn hạn cache cho host này -> dùng thẳng IP
            cached_ip = ColabClient.get_cached_doh_ip(host_l)
            if cached_ip:
                try:
                    return _orig_create_conn((cached_ip, port), timeout=timeout, source_address=source_address, socket_options=socket_options)
                except OSError:
                    ColabClient.invalidate_doh_cache(host_l)

            # 2. Thử phân giải DNS chuẩn của hệ điều hành trước
            try:
                return _orig_create_conn(address, timeout=timeout, source_address=source_address, socket_options=socket_options)
            except OSError as exc:
                is_dns_err = isinstance(exc, socket.gaierror) or (
                    "failed to resolve" in str(exc).lower()
                    or "getaddrinfo" in str(exc).lower()
                    or "nameresolution" in str(exc).lower()
                )
                _managed_suffixes = (
                    ".trycloudflare.com",
                    ".lhr.life",
                    ".serveo.net",
                    ".serveousercontent.com",
                    ".pinggy.link",
                    ".pinggy.online",
                )
                is_managed = host_l.endswith(_managed_suffixes) or (host_l in _MANAGED_DOH_HOSTS)
                if not (is_dns_err and is_managed):
                    raise

                # 3. Fallback qua Cloudflare / Google DNS-over-HTTPS (xoay vòng node theo mỗi lần retry)
                rot = getattr(_DOH_TLS, "rotate_offset", 0)
                resolved_ip = ColabClient.resolve_host_via_doh(host_l, rotate_offset=rot)
                if not resolved_ip:
                    raise
                logging.info(f"[DoH Fallback] Phân giải {host_l} -> {resolved_ip} qua DNS-over-HTTPS")
                return _orig_create_conn((resolved_ip, port), timeout=timeout, source_address=source_address, socket_options=socket_options)

        _u3_conn.create_connection = _doh_aware_create_connection
        _DOH_HOOK_INSTALLED = True


class ColabClient:
    """
    Client for communicating with OmniVoice FastAPI server running on Google Colab
    via Cloudflare Tunnel (trycloudflare.com).
    """

    def __init__(self, base_url: str = ""):
        self.set_base_url(base_url)

    @staticmethod
    def _detect_tunnel_provider_label(url: str = "", raw_text: str = "") -> str:
        low = f"{url or ''} {raw_text or ''}".lower()
        if "serveousercontent.com" in low or "serveo.net" in low:
            return "Serveo (SSH Tunnel)"
        if ".lhr.life" in low or "localhost.run" in low:
            return "Localhost.run (SSH Tunnel)"
        if "pinggy." in low:
            return "Pinggy (SSH Tunnel)"
        if "trycloudflare.com" in low or "cloudflare" in low or "argo tunnel" in low:
            return "Cloudflare Tunnel"
        return "Đường hầm Colab / Kaggle"

    @staticmethod
    def format_colab_http_error(status_code: int, raw_text: str, url: str = "") -> str:
        """
        Làm sạch thông báo lỗi HTTP trả về từ Cloudflare / Serveo / Localhost.run / Pinggy / Colab.
        Loại bỏ hoàn toàn trang mã nguồn HTML/JS dài hàng nghìn ký tự (như lỗi 502 / 530 / 1033)
        và dịch sang hướng dẫn tiếng Việt ngắn gọn, đúng nhà cung cấp đường hầm.
        """
        txt = (raw_text or "").strip()
        low = txt.lower()
        provider = ColabClient._detect_tunnel_provider_label(url, txt)

        if status_code in (530, 502, 503, 504) or "errorcode: 1033" in low or "1033" in low or "cloudflare tunnel error" in low or "argo tunnel error" in low:
            code_suffix = f"{status_code} / 1033" if ("1033" in low or status_code == 530) else str(status_code)
            return (
                f"{provider} (Mã lỗi {code_suffix}) hiện đã ngắt kết nối hoặc link Colab đã hết hạn.\n\n"
                f"• Nguyên nhân: Kết nối tạm thời của {provider} bị đóng giữa phiên, hoặc tab Google Colab / Kaggle đã ngừng chạy.\n"
                "• Cách khắc phục: Mở tab Google Colab — nếu Watchdog v15 vừa tự khởi tạo lại đường hầm mới, chỉ cần copy link mới nhất dán lại vào Tool và bấm Kết nối."
            )

        if status_code == 404 and ("<!doctype html" in low or "<html" in low):
            return (
                "Không tìm thấy máy chủ OmniVoice tại đường link này (Mã lỗi 404).\n"
                "• Hãy kiểm tra xem ô code trên Google Colab đã chạy đến bước in ra dòng 'ĐÃ KẾT NỐI GPU COLAB THÀNH CÔNG' chưa."
            )

        if "<!doctype html" in low or "<html" in low or "<head" in low or "<script" in low:
            title_match = re.search(r"<title[^>]*>(.*?)</title>", txt, flags=re.IGNORECASE | re.DOTALL)
            if title_match:
                clean_title = re.sub(r"\s+", " ", title_match.group(1)).strip()
                return f"Máy chủ trung gian ({provider}) phản hồi mã lỗi {status_code} ({clean_title}). Vui lòng kiểm tra lại kết nối trên Google Colab."
            return f"Máy chủ Colab / {provider} phản hồi mã lỗi HTTP {status_code}. Vui lòng kiểm tra lại đường link mới nhất trên Colab."

        if len(txt) > 300:
            txt = txt[:300].rstrip() + "..."
        return f"Máy chủ Colab phản hồi mã lỗi {status_code}: {txt}"

    @staticmethod
    def format_connection_exception(exc: Exception) -> str:
        """Thông dịch các ngoại lệ kết nối mạng (DNS, Timeout, Connection Refused) sang tiếng Việt dễ hiểu."""
        msg = str(exc or "")
        low = msg.lower()
        if "nameresolutionerror" in low or "failed to resolve" in low or "getaddrinfo failed" in low or "nxdomain" in low:
            return (
                "Không thể phân giải DNS cho đường link Cloudflare này.\n\n"
                "• Nếu bạn vừa mới chạy xong ô Colab vài giây trước, Cloudflare có thể mất 5–15 giây để phát hành tên miền mới — hãy đợi vài giây rồi bấm 'Kết nối GPU' lại.\n"
                "• Nếu link thuộc phiên cũ đã dừng, hãy mở lại Google Colab / Kaggle, chạy ô Server và copy đường link trycloudflare.com mới nhất dán vào Tool."
            )
        if "connecttimeout" in low or "read timed out" in low or "timed out" in low:
            return (
                "Quá thời gian chờ phản hồi từ máy chủ Colab (Timeout).\n"
                "• Vui lòng kiểm tra kết nối mạng hoặc kiểm tra xem phiên Google Colab có đang bị treo không."
            )
        if len(msg) > 320:
            msg = msg[:320].rstrip() + "..."
        return msg

    def set_base_url(self, url: str):
        url = (url or "").strip()
        if url:
            if not url.startswith("http://") and not url.startswith("https://"):
                url = "https://" + url
            url = url.rstrip("/")
            try:
                parsed = urllib.parse.urlparse(url)
                if parsed.hostname:
                    _MANAGED_DOH_HOSTS.add(parsed.hostname.strip().lower())
            except Exception:
                pass
            _ensure_doh_urllib3_hook()
        self.base_url = url

    @staticmethod
    def get_cached_doh_ip(hostname: str) -> str:
        if not hostname:
            return ""
        host_l = hostname.strip().lower()
        with _DOH_LOCK:
            entry = _DOH_HOST_IP_CACHE.get(host_l)
            if entry and entry[1] > time.time():
                return entry[0]
            if entry:
                _DOH_HOST_IP_CACHE.pop(host_l, None)
        return ""

    @staticmethod
    def invalidate_doh_cache(hostname: str):
        if not hostname:
            return
        with _DOH_LOCK:
            _DOH_HOST_IP_CACHE.pop(hostname.strip().lower(), None)

    @staticmethod
    def resolve_host_via_doh(hostname: str, timeout: float = 4.0, rotate_offset: int = 0) -> str:
        """
        Phân giải tên miền trực tiếp qua Cloudflare/Google DNS-over-HTTPS (1.1.1.1 / 1.0.0.1 / dns.google)
        để vượt qua độ trễ đồng bộ DNS hoặc Negative DNS Cache của router/Windows.
        """
        host_l = (hostname or "").strip().lower()
        if not host_l:
            return ""
        cached = ColabClient.get_cached_doh_ip(host_l)
        if cached:
            return cached

        n_eps = len(_DOH_ENDPOINTS)
        shift = int(rotate_offset) % n_eps if n_eps else 0
        ordered_eps = _DOH_ENDPOINTS[shift:] + _DOH_ENDPOINTS[:shift]

        _DOH_TLS.in_doh_lookup = True
        try:
            for endpoint in ordered_eps:
                try:
                    resp = requests.get(
                        endpoint,
                        params={"name": host_l, "type": "A"},
                        headers={"Accept": "application/dns-json"},
                        timeout=timeout,
                    )
                    if resp.status_code != 200:
                        continue
                    data = resp.json()
                    for ans in data.get("Answer", []) or []:
                        if ans.get("type") == 1:
                            ip_cand = str(ans.get("data", "")).strip()
                            if _is_valid_ipv4(ip_cand):
                                ttl = max(int(ans.get("TTL", 300) or 300), 300)
                                with _DOH_LOCK:
                                    _DOH_HOST_IP_CACHE[host_l] = (ip_cand, time.time() + ttl)
                                return ip_cand
                except Exception:
                    continue
        finally:
            _DOH_TLS.in_doh_lookup = False
        return ""

    def _tunnel_headers(self):
        """Tự động bổ sung header vượt màn hình chờ nếu đang kết nối qua kênh dự phòng Pinggy."""
        if "pinggy." in (self.base_url or "").lower():
            return {"X-Pinggy-No-Screen": "1"}
        return None

    def is_configured(self) -> bool:
        return bool(self.base_url)

    @staticmethod
    def _is_transient_dns_exception(exc: Exception) -> bool:
        low = str(exc or "").lower()
        return any(
            tok in low
            for tok in ("nameresolutionerror", "failed to resolve", "getaddrinfo failed", "nxdomain")
        )

    def ping(self, timeout: int = 15) -> dict:
        """
        Check health and connection to Colab server.
        Tự động kích hoạt DNS-over-HTTPS fallback, xoay vòng DoH node và retry theo bậc
        nếu tunnel trycloudflare.com vừa khởi tạo chưa đồng bộ DNS xong (~12s).
        Returns server status info dict, e.g. {"status": "ready", "gpu": "Tesla T4", ...}
        """
        if not self.is_configured():
            raise ValueError("Chưa cấu hình đường dẫn URL Colab.")

        _ensure_doh_urllib3_hook()
        health_url = f"{self.base_url}/health"
        host_l = (urllib.parse.urlparse(self.base_url).hostname or "").strip().lower()
        dns_backoffs = (1.5, 2.5, 3.5, 4.5)  # Tổng ~12s cho DNS Quick Tunnel mới kịp đồng bộ
        max_attempts = 1 + len(dns_backoffs)
        last_exc = None

        try:
            for attempt in range(max_attempts):
                _DOH_TLS.rotate_offset = attempt
                try:
                    t_hdrs = self._tunnel_headers()
                    if t_hdrs:
                        response = requests.get(health_url, headers=t_hdrs, timeout=timeout)
                    else:
                        response = requests.get(health_url, timeout=timeout)
                    if response.status_code == 200:
                        return response.json()
                    raise ConnectionError(self.format_colab_http_error(response.status_code, response.text, self.base_url))
                except requests.RequestException as exc:
                    last_exc = exc
                    is_dns = self._is_transient_dns_exception(exc)
                    if is_dns and attempt < len(dns_backoffs):
                        if host_l:
                            self.invalidate_doh_cache(host_l)
                        time.sleep(dns_backoffs[attempt])
                        continue
                    if not is_dns and attempt == 0:
                        time.sleep(1.5)
                        continue
                    raise ConnectionError(self.format_connection_exception(last_exc)) from last_exc
        finally:
            _DOH_TLS.rotate_offset = 0

    _PROMPT_B64_CACHE = {}

    @staticmethod
    def prompt_to_base64(prompt_obj) -> str:
        """Serialize a PyTorch VoiceClonePrompt object to base64 string with in-memory identity caching."""
        if prompt_obj is None:
            return ""
        obj_id = id(prompt_obj)
        cached = ColabClient._PROMPT_B64_CACHE.get(obj_id)
        if cached is not None and cached[0] is prompt_obj:
            return cached[1]
        import torch
        buf = io.BytesIO()
        torch.save(prompt_obj, buf)
        buf.seek(0)
        b64_str = base64.b64encode(buf.read()).decode("utf-8")
        if len(ColabClient._PROMPT_B64_CACHE) > 64:
            ColabClient._PROMPT_B64_CACHE.clear()
        ColabClient._PROMPT_B64_CACHE[obj_id] = (prompt_obj, b64_str)
        return b64_str

    @staticmethod
    def base64_to_prompt(b64_str: str, device: str = "cpu"):
        """Deserialize base64 string to a PyTorch VoiceClonePrompt object"""
        if not b64_str:
            return None
        import torch
        raw_bytes = base64.b64decode(b64_str)
        buf = io.BytesIO(raw_bytes)
        try:
            return torch.load(buf, map_location=device, weights_only=False)
        except TypeError:
            return torch.load(buf, map_location=device)

    def generate(self, text, progress_callback=None, **kwargs) -> tuple:
        """
        Generate audio from text on Colab GPU.
        Returns (waveform: np.ndarray, sampling_rate: int)
        """
        if not self.is_configured():
            raise ValueError("Chưa nhập đường link Colab.")

        url = f"{self.base_url}/generate"

        # Handle prompt serialization
        prompt = kwargs.get("voice_clone_prompt", None)
        prompt_b64 = self.prompt_to_base64(prompt) if prompt is not None else ""

        gen_config = kwargs.get("generation_config", None)
        num_step = getattr(gen_config, "num_step", 32) if gen_config else 32
        guidance_scale = getattr(gen_config, "guidance_scale", 2.0) if gen_config else 2.0
        denoise = getattr(gen_config, "denoise", True) if gen_config else True
        preprocess_prompt = getattr(gen_config, "preprocess_prompt", True) if gen_config else True
        postprocess_output = getattr(gen_config, "postprocess_output", True) if gen_config else True
        t_shift = getattr(gen_config, "t_shift", 0.1) if gen_config else 0.1
        layer_penalty_factor = getattr(gen_config, "layer_penalty_factor", 5.0) if gen_config else 5.0
        class_temperature = getattr(gen_config, "class_temperature", 0.0) if gen_config else 0.0
        position_temperature = getattr(gen_config, "position_temperature", 5.0) if gen_config else 5.0

        nv_mod = _load_fresh_non_verbal()
        raw_lang = kwargs.get("language", None)
        if isinstance(raw_lang, str) and raw_lang.strip().lower() in ("", "auto", "none"):
            resolved_lang = None
        else:
            resolved_lang = raw_lang
        clean_text = nv_mod.preprocess_script_for_tts(text, language=resolved_lang)

        payload = {
            "text": clean_text,
            "voice_clone_prompt_base64": prompt_b64,
            "speed": float(kwargs.get("speed", 1.0)),
            "duration": kwargs.get("duration", None),
            "language": resolved_lang,
            "instruct": kwargs.get("instruct", None),
            "num_step": int(num_step),
            "guidance_scale": float(guidance_scale),
            "t_shift": float(t_shift),
            "layer_penalty_factor": float(layer_penalty_factor),
            "class_temperature": float(class_temperature),
            "position_temperature": float(position_temperature),
            "denoise": bool(denoise),
            "preprocess_prompt": bool(preprocess_prompt),
            "postprocess_output": bool(postprocess_output),
            "fast_transfer": bool(kwargs.get("fast_transfer", True)),
            "auto_qa": bool(kwargs.get("auto_qa", True)),
            "supports_binary_stream": True,
            "sentence_pause": float(kwargs.get("sentence_pause", 0.12)),
            "paragraph_pause": float(kwargs.get("paragraph_pause", 0.38)),
            "clause_pause": float(kwargs.get("clause_pause", 0.02)),
        }

        # 1. Try async job polling first (prevents Cloudflare 100s timeout on long texts)
        submit_url = f"{self.base_url}/submit_generate"
        try:
            resp = requests.post(submit_url, json=payload, timeout=15)
            if resp.status_code == 200:
                task_id = resp.json().get("task_id")
                status_url = f"{self.base_url}/task_status/{task_id}"
                start_time = time.time()
                while time.time() - start_time < 3600:
                    time.sleep(1.0)
                    try:
                        poll_resp = requests.get(status_url, timeout=120)
                        if poll_resp.status_code == 200:
                            data = poll_resp.json()
                            status = data.get("status")
                            if status == "completed":
                                res_json = data.get("result", {})
                                sampling_rate = res_json.get("sampling_rate", 24000)
                                download_url = res_json.get("download_url")
                                audio_bytes = None

                                # Ưu tiên tải trực tiếp Binary Stream qua endpoint /task_download (không phình Base64)
                                if download_url:
                                    full_dl_url = f"{self.base_url}{download_url}"
                                    try:
                                        t_dl_start = time.time()
                                        with requests.get(full_dl_url, stream=True, timeout=180) as dl_resp:
                                            dl_resp.raise_for_status()
                                            total_bytes = int(dl_resp.headers.get("Content-Length", res_json.get("file_size", 0)))
                                            downloaded_bytes = 0
                                            chunks = []
                                            chunk_size = 256 * 1024
                                            for chunk in dl_resp.iter_content(chunk_size=chunk_size):
                                                if chunk:
                                                    chunks.append(chunk)
                                                    downloaded_bytes += len(chunk)
                                                    if progress_callback:
                                                        elapsed = max(0.01, time.time() - t_dl_start)
                                                        speed_mb = (downloaded_bytes / (1024 * 1024)) / elapsed
                                                        pct = int((downloaded_bytes / total_bytes) * 100) if total_bytes > 0 else 50
                                                        dl_mb = downloaded_bytes / (1024 * 1024)
                                                        tot_mb = total_bytes / (1024 * 1024) if total_bytes > 0 else 0
                                                        progress_callback(
                                                            pct,
                                                            f"📥 Đang tải: {dl_mb:.1f}/{tot_mb:.1f} MB ({pct}%) • {speed_mb:.1f} MB/s"
                                                        )
                                            audio_bytes = b"".join(chunks)
                                    except Exception as dl_err:
                                        logging.warning(f"Binary stream download failed, fallback to base64: {dl_err}")
                                        audio_bytes = None

                                # Fallback nếu chưa có binary stream hoặc tải stream lỗi
                                if not audio_bytes:
                                    audio_b64 = res_json.get("audio_base64", "")
                                    if audio_b64:
                                        audio_bytes = base64.b64decode(audio_b64)

                                if not audio_bytes:
                                    raise RuntimeError("Không nhận được dữ liệu âm thanh từ Colab.")

                                waveform, sr = sf.read(io.BytesIO(audio_bytes), dtype="int16")
                                try:
                                    requests.post(f"{self.base_url}/task_clear/{task_id}", timeout=5)
                                except Exception:
                                    pass
                                return waveform, sr
                            elif status == "failed":
                                err_msg = data.get("error", "Lỗi sinh audio trên Colab.")
                                raise RuntimeError(f"Lỗi từ Colab: {err_msg}")
                    except requests.RequestException:
                        pass
        except Exception as e:
            if "Lỗi từ Colab" in str(e) or "Lỗi sinh audio" in str(e) or "out of memory" in str(e).lower():
                raise
            pass

        # 2. Fallback to direct synchronous call
        resp = requests.post(url, json=payload, timeout=180)
        if resp.status_code != 200:
            raise RuntimeError(self.format_colab_http_error(resp.status_code, resp.text, self.base_url))

        res_json = resp.json()
        if not res_json.get("success", False):
            raise RuntimeError(res_json.get("error", "Lỗi không xác định khi sinh audio trên Colab."))

        audio_bytes = None
        if res_json.get("download_url"):
            full_dl_url = f"{self.base_url}{res_json['download_url']}"
            try:
                with requests.get(full_dl_url, timeout=180) as dl_resp:
                    if dl_resp.status_code == 200:
                        audio_bytes = dl_resp.content
            except Exception:
                audio_bytes = None

        if not audio_bytes:
            audio_b64 = res_json.get("audio_base64", "")
            audio_bytes = base64.b64decode(audio_b64)

        sampling_rate = res_json.get("sampling_rate", 24000)
        waveform, sr = sf.read(io.BytesIO(audio_bytes), dtype="int16")

        return waveform, sr

    def smart_prepare_voice(
        self,
        ref_audio_path: str,
        ref_text: str = "",
        auto_transcribe: bool = True,
        smart_trim: bool = True,
        smart_trim_head: bool = True,
        smart_trim_tail: bool = True,
        normalize_rms: bool = True,
        studio_mastering: bool = True,
        separate_vocals: bool = True,
    ) -> dict:
        """
        Send raw audio reference to Colab GPU for optional AI vocal isolation, ASR transcription,
        smart boundary trimming, studio vocal mastering, and RMS normalization.
        """
        if not self.is_configured():
            raise ValueError("Chưa nhập đường link Colab.")

        if not os.path.exists(ref_audio_path):
            raise FileNotFoundError(f"Không tìm thấy file audio: {ref_audio_path}")

        url = f"{self.base_url}/smart_prepare_voice"

        with open(ref_audio_path, "rb") as f:
            audio_bytes = f.read()

        payload = {
            "ref_audio_base64": base64.b64encode(audio_bytes).decode("utf-8"),
            "ref_audio_ext": os.path.splitext(ref_audio_path)[1].lstrip("."),
            "ref_text": ref_text or "",
            "auto_transcribe": auto_transcribe,
            "smart_trim": smart_trim,
            "smart_trim_head": smart_trim_head,
            "smart_trim_tail": smart_trim_tail,
            "normalize_rms": normalize_rms,
            "studio_mastering": studio_mastering,
            "separate_vocals": bool(separate_vocals),
        }

        resp = requests.post(url, json=payload, timeout=180)
        if resp.status_code != 200:
            raise RuntimeError(self.format_colab_http_error(resp.status_code, resp.text, self.base_url))

        res_json = resp.json()
        if not res_json.get("success", False):
            raise RuntimeError(res_json.get("error", "Lỗi xử lý âm thanh mẫu trên Colab."))

        clean_b64 = res_json.get("clean_audio_base64", "")
        clean_bytes = base64.b64decode(clean_b64) if clean_b64 else b""

        return {
            "ref_text": res_json.get("ref_text", ""),
            "clean_audio_bytes": clean_bytes,
            "original_duration": res_json.get("original_duration", 0.0),
            "trimmed_duration": res_json.get("trimmed_duration", 0.0),
            "cutoff_removed_sec": res_json.get("cutoff_removed_sec", 0.0),
            "cutoff_head_sec": res_json.get("cutoff_head_sec", 0.0),
            "cutoff_tail_sec": res_json.get("cutoff_tail_sec", 0.0),
            "word_count": res_json.get("word_count", 0),
            "studio_mastering_applied": res_json.get("studio_mastering_applied", studio_mastering),
            "vocals_separated": bool(res_json.get("vocals_separated", False)),
        }

    def create_voice(
        self,
        ref_audio_path: str,
        ref_text: str = "",
        voice_name: str = "",
        smart_trim: bool = True,
        smart_trim_head: bool = True,
        smart_trim_tail: bool = True,
        normalize_rms: bool = True,
        studio_mastering: bool = True,
        separate_vocals: bool = True,
    ) -> tuple:
        """
        Extract Voice Clone Prompt on Colab GPU from a reference audio file.
        Returns (voice_name: str, prompt_object)
        """
        if not self.is_configured():
            raise ValueError("Chưa nhập đường link Colab.")

        if not os.path.exists(ref_audio_path):
            raise FileNotFoundError(f"Không tìm thấy file audio: {ref_audio_path}")

        url = f"{self.base_url}/create_voice"

        with open(ref_audio_path, "rb") as f:
            audio_bytes = f.read()

        payload = {
            "ref_audio_base64": base64.b64encode(audio_bytes).decode("utf-8"),
            "ref_audio_ext": os.path.splitext(ref_audio_path)[1].lstrip("."),
            "ref_text": ref_text or "",
            "voice_name": voice_name or "voice",
            "smart_trim": smart_trim,
            "smart_trim_head": smart_trim_head,
            "smart_trim_tail": smart_trim_tail,
            "normalize_rms": normalize_rms,
            "studio_mastering": studio_mastering,
            "separate_vocals": bool(separate_vocals),
        }

        resp = requests.post(url, json=payload, timeout=180)
        if resp.status_code != 200:
            raise RuntimeError(self.format_colab_http_error(resp.status_code, resp.text, self.base_url))

        res_json = resp.json()
        if not res_json.get("success", False):
            raise RuntimeError(res_json.get("error", "Lỗi tạo voice profile trên Colab."))

        prompt_b64 = res_json.get("prompt_base64", "")
        prompt_obj = self.base64_to_prompt(prompt_b64, device="cpu")
        return voice_name, prompt_obj

    def generate_srt_batch(self, blocks: list, **kwargs) -> list:
        """
        Synthesize multiple subtitle blocks in parallel/batch on Colab GPU.
        blocks: list of dicts [{'text': ..., 'start': ..., 'end': ...}]
        Returns list of waveforms [(np.ndarray, sampling_rate)] for each block.
        """
        if not self.is_configured():
            raise ValueError("Chưa nhập đường link Colab.")

        url = f"{self.base_url}/generate_srt_batch"

        prompt = kwargs.get("voice_clone_prompt", None)
        prompt_b64 = self.prompt_to_base64(prompt) if prompt is not None else ""

        gen_config = kwargs.get("generation_config", None)
        num_step = getattr(gen_config, "num_step", 32) if gen_config else 32
        guidance_scale = getattr(gen_config, "guidance_scale", 2.0) if gen_config else 2.0
        denoise = getattr(gen_config, "denoise", True) if gen_config else True
        preprocess_prompt = getattr(gen_config, "preprocess_prompt", True) if gen_config else True
        postprocess_output = getattr(gen_config, "postprocess_output", True) if gen_config else True
        t_shift = getattr(gen_config, "t_shift", 0.1) if gen_config else 0.1
        layer_penalty_factor = getattr(gen_config, "layer_penalty_factor", 5.0) if gen_config else 5.0
        class_temperature = getattr(gen_config, "class_temperature", 0.0) if gen_config else 0.0
        position_temperature = getattr(gen_config, "position_temperature", 5.0) if gen_config else 5.0

        nv_mod = _load_fresh_non_verbal()
        raw_lang = kwargs.get("language", None)
        if isinstance(raw_lang, str) and raw_lang.strip().lower() in ("", "auto", "none"):
            resolved_lang = None
        else:
            resolved_lang = raw_lang
        joined_srt = " ".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict))
        is_vi = nv_mod.is_vietnamese_context(joined_srt, resolved_lang)
        eff_lang = "vi" if is_vi else (resolved_lang or "en")
        clean_blocks = []
        for b in blocks:
            b_copy = dict(b)
            if "text" in b_copy and isinstance(b_copy["text"], str):
                b_copy["text"] = nv_mod.preprocess_script_for_tts(b_copy["text"], language=eff_lang)
            clean_blocks.append(b_copy)

        payload = {
            "blocks": clean_blocks,
            "voice_clone_prompt_base64": prompt_b64,
            "speed": float(kwargs.get("speed", 1.0)),
            "language": resolved_lang,
            "instruct": kwargs.get("instruct", None),
            "num_step": int(num_step),
            "guidance_scale": float(guidance_scale),
            "denoise": bool(denoise),
            "preprocess_prompt": bool(preprocess_prompt),
            "postprocess_output": bool(postprocess_output),
            "t_shift": float(t_shift),
            "layer_penalty_factor": float(layer_penalty_factor),
            "class_temperature": float(class_temperature),
            "position_temperature": float(position_temperature),
            "fast_transfer": bool(kwargs.get("fast_transfer", True)),
        }

        # 1. Try async job polling for SRT batches (prevents Cloudflare 100s timeout)
        submit_url = f"{self.base_url}/submit_srt_batch"
        try:
            resp = requests.post(submit_url, json=payload, timeout=15)
            if resp.status_code == 200:
                task_id = resp.json().get("task_id")
                status_url = f"{self.base_url}/task_status/{task_id}"
                start_time = time.time()
                while time.time() - start_time < 3600:
                    time.sleep(1.0)
                    try:
                        poll_resp = requests.get(status_url, timeout=120)
                        if poll_resp.status_code == 200:
                            data = poll_resp.json()
                            status = data.get("status")
                            if status == "completed":
                                res_json = data.get("result", {})
                                audio_list = []
                                for item in res_json.get("results", []):
                                    b64_data = item.get("audio_base64", "")
                                    if b64_data:
                                        raw_bytes = base64.b64decode(b64_data)
                                        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                                        audio_list.append((arr, sr))
                                    else:
                                        audio_list.append((np.array([], dtype=np.float32), 24000))
                                return audio_list
                            elif status == "failed":
                                err_msg = data.get("error", "Lỗi sinh audio SRT trên Colab.")
                                raise RuntimeError(f"Lỗi từ Colab: {err_msg}")
                    except requests.RequestException:
                        pass
        except Exception as e:
            if "Lỗi từ Colab" in str(e) or "Lỗi sinh audio" in str(e) or "out of memory" in str(e).lower():
                raise
            pass

        # 2. Fallback to direct synchronous call
        resp = requests.post(url, json=payload, timeout=300)
        if resp.status_code != 200:
            raise RuntimeError(self.format_colab_http_error(resp.status_code, resp.text, self.base_url))

        res_json = resp.json()
        if not res_json.get("success", False):
            raise RuntimeError(res_json.get("error", "Lỗi sinh audio SRT trên Colab."))

        audio_list = []
        for item in res_json.get("results", []):
            b64_data = item.get("audio_base64", "")
            if b64_data:
                raw_bytes = base64.b64decode(b64_data)
                arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                audio_list.append((arr, sr))
            else:
                audio_list.append((np.array([], dtype=np.float32), 24000))

        return audio_list

    def generate_studio_batch(self, items: list, voices_prompts: dict, **kwargs) -> list:
        """
        Synthesize multiple multi-speaker dialogue lines in parallel (Batch 16) on Colab GPU.
        items: list of dicts [{'text': str, 'voice_key': str, 'speed': float, 'instruct': str}]
        voices_prompts: dict {voice_key: VoiceClonePrompt_obj}
        Returns list of tuples [(np.ndarray_float32, sampling_rate)] matching items order.
        Automatically falls back to sequential generate() if the Colab server is running an older version.
        """
        if not self.is_configured():
            raise ValueError("Chưa nhập đường link Colab.")
        self.last_batch_qa_warnings = []
        self.last_batch_perf_summary = ""
        if not items:
            return []

        nv_mod = _load_fresh_non_verbal()

        raw_lang = kwargs.get("language", None)
        if isinstance(raw_lang, str) and raw_lang.strip().lower() in ("", "auto", "none"):
            resolved_lang = None
        else:
            resolved_lang = raw_lang
        joined_batch = " ".join(str(it.get("text", "")) for it in items if isinstance(it, dict))
        is_vi = nv_mod.is_vietnamese_context(joined_batch, resolved_lang)
        eff_lang = "vi" if is_vi else (resolved_lang or "en")

        used_keys = {it.get("voice_key", "") for it in items if it.get("voice_key")}
        voices_b64 = {}
        for k in used_keys:
            p_obj = voices_prompts.get(k) if voices_prompts else None
            if p_obj is not None:
                voices_b64[k] = self.prompt_to_base64(p_obj)

        clean_items = []
        for it in items:
            clean_items.append({
                "text": nv_mod.preprocess_script_for_tts(it.get("text", ""), language=eff_lang),
                "voice_key": it.get("voice_key", ""),
                "speed": float(it.get("speed", 1.0)),
                "instruct": it.get("instruct", None) or None,
            })

        gen_config = kwargs.get("generation_config", None)
        num_step = getattr(gen_config, "num_step", 26) if gen_config else 26
        guidance_scale = getattr(gen_config, "guidance_scale", 2.0) if gen_config else 2.0
        denoise = getattr(gen_config, "denoise", True) if gen_config else True
        t_shift = getattr(gen_config, "t_shift", 0.1) if gen_config else 0.1
        layer_penalty_factor = getattr(gen_config, "layer_penalty_factor", 5.0) if gen_config else 5.0
        class_temperature = getattr(gen_config, "class_temperature", 0.0) if gen_config else 0.0
        position_temperature = getattr(gen_config, "position_temperature", 5.0) if gen_config else 5.0

        payload = {
            "items": clean_items,
            "voices_base64": voices_b64,
            "language": resolved_lang,
            "num_step": int(num_step),
            "guidance_scale": float(guidance_scale),
            "t_shift": float(t_shift),
            "layer_penalty_factor": float(layer_penalty_factor),
            "class_temperature": float(class_temperature),
            "position_temperature": float(position_temperature),
            "denoise": bool(denoise),
            "fast_transfer": bool(kwargs.get("fast_transfer", True)),
            "auto_qa": bool(kwargs.get("auto_qa", True)),
        }

        submit_url = f"{self.base_url}/submit_studio_batch"
        sync_url = f"{self.base_url}/generate_studio_batch"
        server_supports_studio_batch = True

        try:
            t_hdrs = self._tunnel_headers()
            resp = requests.post(submit_url, json=payload, headers=t_hdrs, timeout=20) if t_hdrs else requests.post(submit_url, json=payload, timeout=20)
            if resp.status_code == 404:
                server_supports_studio_batch = False
            elif resp.status_code == 200:
                task_id = resp.json().get("task_id")
                status_url = f"{self.base_url}/task_status/{task_id}"
                start_time = time.time()
                while time.time() - start_time < 3600:
                    time.sleep(0.35)
                    try:
                        poll_resp = requests.get(status_url, headers=t_hdrs, timeout=120) if t_hdrs else requests.get(status_url, timeout=120)
                        if poll_resp.status_code == 200:
                            data = poll_resp.json()
                            status = data.get("status")
                            if status == "completed":
                                res_json = data.get("result", {})
                                self.last_batch_qa_warnings = list(res_json.get("qa_warnings", []) or [])
                                self.last_batch_perf_summary = str(res_json.get("perf_summary", "") or "")
                                default_sr = res_json.get("sampling_rate", 24000)
                                audio_list = []
                                for item in res_json.get("results", []):
                                    b64_data = (item or {}).get("audio_base64", "")
                                    if b64_data:
                                        raw_bytes = base64.b64decode(b64_data)
                                        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                                        audio_list.append((arr, sr))
                                    else:
                                        audio_list.append((np.array([], dtype=np.float32), default_sr))
                                try:
                                    requests.post(f"{self.base_url}/task_clear/{task_id}", timeout=5)
                                except Exception:
                                    pass
                                return audio_list
                            elif status == "failed":
                                err_msg = data.get("error", "Lỗi sinh audio Studio Batch trên Colab.")
                                raise RuntimeError(f"Lỗi từ Colab: {err_msg}")
                    except requests.RequestException:
                        pass
        except Exception as e:
            if "Lỗi từ Colab" in str(e) or "out of memory" in str(e).lower():
                raise

        if server_supports_studio_batch:
            try:
                resp = requests.post(sync_url, json=payload, timeout=300)
                if resp.status_code == 404:
                    server_supports_studio_batch = False
                elif resp.status_code == 200:
                    res_json = resp.json()
                    if not res_json.get("success", False):
                        raise RuntimeError(res_json.get("error", "Lỗi sinh audio Studio Batch trên Colab."))
                    self.last_batch_qa_warnings = list(res_json.get("qa_warnings", []) or [])
                    self.last_batch_perf_summary = str(res_json.get("perf_summary", "") or "")
                    default_sr = res_json.get("sampling_rate", 24000)
                    audio_list = []
                    for item in res_json.get("results", []):
                        b64_data = (item or {}).get("audio_base64", "")
                        if b64_data:
                            raw_bytes = base64.b64decode(b64_data)
                            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                            audio_list.append((arr, sr))
                        else:
                            audio_list.append((np.array([], dtype=np.float32), default_sr))
                    return audio_list
            except Exception as e:
                if "Lỗi từ Colab" in str(e) or "Lỗi sinh audio" in str(e) or "out of memory" in str(e).lower():
                    raise
                server_supports_studio_batch = False

        # Fallback: Server Colab chưa cập nhật endpoint /submit_studio_batch -> Gọi từng câu
        fallback_results = []
        for it in items:
            single_kw = kwargs.copy()
            v_key = it.get("voice_key", "")
            if voices_prompts and v_key in voices_prompts:
                single_kw["voice_clone_prompt"] = voices_prompts[v_key]
            single_kw["speed"] = float(it.get("speed", 1.0))
            if it.get("instruct"):
                single_kw["instruct"] = it["instruct"]
            wav_arr, sr = self.generate(it.get("text", ""), **single_kw)
            if wav_arr.dtype == np.int16:
                wav_arr = wav_arr.astype(np.float32) / 32768.0
            fallback_results.append((wav_arr, sr))
        return fallback_results

    def purge_cache(self, timeout: int = 10) -> bool:
        """Triggers GPU VRAM cache purge on Colab."""
        if not self.is_configured():
            return False
        try:
            resp = requests.post(f"{self.base_url}/purge_cache", json={}, timeout=timeout)
            return resp.status_code == 200 and resp.json().get("success", False)
        except Exception:
            return False


DEFAULT_HF_REPO_ID = "g-group-ai-lab/g-omnivoice"


def _resolve_project_root(base_dir: str = None) -> str:
    if base_dir:
        return os.path.abspath(base_dir)
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_app_config_path(base_dir: str = None) -> str:
    return os.path.join(_resolve_project_root(base_dir), "user_data", "omnivoice", "config.json")


def _read_app_config_dict(base_dir: str = None) -> dict:
    cfg_path = get_app_config_path(base_dir)
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


def mask_hf_token(token: str) -> str:
    tok = (token or "").strip()
    if not tok:
        return ""
    if len(tok) >= 12:
        return f"{tok[:6]}...{tok[-4:]}"
    if len(tok) >= 6:
        return f"{tok[:3]}...{tok[-2:]}"
    return "***"


def sync_hf_token_env(token: str) -> None:
    tok = (token or "").strip()
    if tok:
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    else:
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


def get_saved_hf_token(base_dir: str = None) -> str:
    """Đọc Hugging Face Access Token từ user_data/omnivoice/config.json (hoặc biến môi trường HF_TOKEN)."""
    data = _read_app_config_dict(base_dir)
    tok = str(data.get("hf_token", "") or "").strip()
    if tok:
        return tok
    return str(os.environ.get("HF_TOKEN", "") or "").strip()


def get_auto_inject_hf_token(base_dir: str = None) -> bool:
    """Kiểm tra tùy chọn tự động nhúng HF Access Key khi bấm Copy Colab / Copy Kaggle (mặc định True)."""
    data = _read_app_config_dict(base_dir)
    return bool(data.get("auto_inject_hf_token", True))


def verify_hf_token(token: str, repo_id: str = DEFAULT_HF_REPO_ID, timeout: int = 10) -> dict:
    """
    Xác thực sống Hugging Face Access Token và kiểm tra quyền tải gated repo G-OmniVoice:
    - status == 'ok': Key hợp lệ & đã có quyền truy cập repo model.
    - status == 'gated': Key hợp lệ nhưng tài khoản chưa bấm Agree trên trang model.
    - status == 'invalid': Key sai định dạng, hết hạn hoặc bị thu hồi.
    - status == 'network_error': Không kết nối được Hugging Face API.
    """
    tok = (token or "").strip()
    if not tok:
        return {
            "valid": False,
            "repo_access": False,
            "username": "",
            "status": "invalid",
            "message": "Chưa nhập Hugging Face Access Key.",
        }
    headers = {"Authorization": f"Bearer {tok}"}
    try:
        who_resp = requests.get("https://huggingface.co/api/whoami-v2", headers=headers, timeout=timeout)
    except Exception as exc:
        return {
            "valid": False,
            "repo_access": False,
            "username": "",
            "status": "network_error",
            "message": f"Không kết nối được Hugging Face: {exc}",
        }

    if who_resp.status_code in (401, 403):
        return {
            "valid": False,
            "repo_access": False,
            "username": "",
            "status": "invalid",
            "message": "Access Key không hợp lệ hoặc đã bị thu hồi (HTTP 401).",
        }
    if who_resp.status_code != 200:
        return {
            "valid": False,
            "repo_access": False,
            "username": "",
            "status": "network_error",
            "message": f"Hugging Face trả về mã lỗi HTTP {who_resp.status_code}.",
        }

    try:
        who_data = who_resp.json() or {}
    except Exception:
        who_data = {}
    username = str(who_data.get("name") or who_data.get("fullname") or "HF User").strip()

    try:
        repo_resp = requests.get(
            f"https://huggingface.co/api/models/{repo_id}/tree/main",
            params={"limit": 1},
            headers=headers,
            timeout=timeout,
        )
    except Exception as exc:
        return {
            "valid": True,
            "repo_access": False,
            "username": username,
            "status": "network_error",
            "message": f"Key hợp lệ (@{username}), nhưng không kiểm tra được quyền repo: {exc}",
        }

    if repo_resp.status_code == 200:
        return {
            "valid": True,
            "repo_access": True,
            "username": username,
            "status": "ok",
            "message": f"Hợp lệ · @{username} · Đã có quyền tải {repo_id}",
        }
    if repo_resp.status_code in (401, 403):
        return {
            "valid": True,
            "repo_access": False,
            "username": username,
            "status": "gated",
            "message": f"Key đúng (@{username}) nhưng chưa bấm 'Agree' trên trang {repo_id}.",
        }
    return {
        "valid": True,
        "repo_access": False,
        "username": username,
        "status": "network_error",
        "message": f"Key đúng (@{username}), kiểm tra repo trả về HTTP {repo_resp.status_code}.",
    }


def inject_hf_token_into_script(script_text: str, hf_token: str = "", base_dir: str = None) -> str:
    """Tự động nhúng Hugging Face Token vào mã nguồn Colab/Kaggle khi người dùng bấm Copy."""
    if not script_text:
        return script_text
    tok = (hf_token or get_saved_hf_token(base_dir=base_dir)).strip()
    if not tok:
        return script_text
    safe_tok = tok.replace("\\", "\\\\").replace('"', '\\"')
    pattern = re.compile(r'^(HF_TOKEN\s*=\s*os\.environ\.get\("HF_TOKEN",\s*)"[^"]*"(\)\.strip\(\))\r?$', re.MULTILINE)
    return pattern.sub(rf'\1"{safe_tok}"\2', script_text, count=1)


def export_notebook_with_token(
    target: str = "colab",
    hf_token: str = "",
    base_dir: str = None,
    output_dir: str = None,
) -> str:
    """
    Xuất bản sao Notebook (.ipynb) đã gắn sẵn HF Access Key vào user_data/omnivoice/exports/
    (thư mục đã gitignore), tuyệt đối KHÔNG sửa file .ipynb gốc trong colab/ để an toàn GitHub.
    """
    root = _resolve_project_root(base_dir)
    is_kaggle = str(target or "").strip().lower() == "kaggle"
    src_name = "OmniVoice_Kaggle_T4x2_Server.ipynb" if is_kaggle else "OmniVoice_Colab_Server.ipynb"
    out_name = "OmniVoice_Kaggle_T4x2_Server_READY.ipynb" if is_kaggle else "OmniVoice_Colab_Server_READY.ipynb"
    src_path = os.path.join(root, "colab", src_name)
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Không tìm thấy notebook nguồn: {src_path}")

    tok = (hf_token or get_saved_hf_token(base_dir=root)).strip()
    with open(src_path, "r", encoding="utf-8") as f:
        nb_data = json.load(f)

    if tok and isinstance(nb_data, dict):
        for cell in nb_data.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            src = cell.get("source", [])
            if isinstance(src, list):
                joined = "".join(src)
                if "HF_TOKEN" in joined:
                    injected = inject_hf_token_into_script(joined, hf_token=tok)
                    cell["source"] = injected.splitlines(keepends=True)
                    break
            elif isinstance(src, str) and "HF_TOKEN" in src:
                cell["source"] = inject_hf_token_into_script(src, hf_token=tok)
                break

    dest_dir = os.path.abspath(output_dir) if output_dir else os.path.join(root, "user_data", "omnivoice", "exports")
    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb_data, f, indent=1, ensure_ascii=False)
    return out_path


def load_colab_run_script(include_token: bool = None, base_dir: str = None) -> str:
    root = _resolve_project_root(base_dir)
    script_path = os.path.join(root, "colab", "colab_run_script.py")
    if os.path.exists(script_path):
        try:
            with open(script_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                do_inject = get_auto_inject_hf_token(base_dir=root) if include_token is None else bool(include_token)
                return inject_hf_token_into_script(content, base_dir=root) if do_inject else content
        except Exception:
            pass
    return ""


def load_kaggle_run_script(include_token: bool = None, base_dir: str = None) -> str:
    root = _resolve_project_root(base_dir)
    script_path = os.path.join(root, "colab", "kaggle_t4x2_server.py")
    if os.path.exists(script_path):
        try:
            with open(script_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                do_inject = get_auto_inject_hf_token(base_dir=root) if include_token is None else bool(include_token)
                return inject_hf_token_into_script(content, base_dir=root) if do_inject else content
        except Exception:
            pass
    return ""


COLAB_RUN_SCRIPT = load_colab_run_script(include_token=False)
KAGGLE_RUN_SCRIPT = load_kaggle_run_script(include_token=False)


def get_colab_batch_size() -> int:
    """
    Tự động phân tích giá trị studio_batch_size (mặc định 64 cho chế độ Tách lẻ từng câu, Master & Studio)
    được cấu hình trong mã nguồn Colab/Kaggle GPU Server.
    """
    try:
        script = load_colab_run_script() or COLAB_RUN_SCRIPT
        m_studio = re.search(r"studio_batch_size\s*=\s*(\d+)", script)
        if m_studio:
            return int(m_studio.group(1))
        m = re.search(r"batch_size\s*=\s*(\d+)", script)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 64

