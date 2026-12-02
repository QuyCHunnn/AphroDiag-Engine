"""Local or remote web UI and single-worker job API (stdlib only)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import importlib.util
import ipaddress
import json
import logging
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, quote, urlsplit
import webbrowser

from .. import __version__
from ..config import load_config
from ..models import JellyDubError
from .access import LimitExceeded, PublicAccess, PublicLimits
from .voices import voice_catalog
from .settings import ProviderSettings, FIELDS, tts_config

LOG = logging.getLogger(__name__)
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
OUTPUT_KEYS = ("mkv", "mp4", "audio", "srt", "report")
JOB_ID = re.compile(r"[a-f0-9]{32}")
ASR_MODELS = {"tiny", "base", "small", "medium", "large-v3", "large-v3-turbo", "distil-large-v3"}
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class HTTPProblem(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class _BodyReader:
    """Buffered multipart reader that can push back bytes read past a boundary."""

    def __init__(self, source, limit: int | None = None):
        self.source = source
        self.pending = b""
        self.remaining = limit

    def push(self, data: bytes) -> None:
        self.pending = data + self.pending

    def read(self, size: int) -> bytes:
        if self.pending:
            data, self.pending = self.pending[:size], self.pending[size:]
            return data
        if self.remaining is not None:
            if self.remaining <= 0:
                return b""
            size = min(size, self.remaining)
        source_read = getattr(self.source, "read1", self.source.read)
        data = source_read(size)
        if self.remaining is not None:
            self.remaining -= len(data)
        return data

    def read_exact(self, size: int) -> bytes:
        chunks = []
        remaining = size
        while remaining:
            chunk = self.read(min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def readline(self, limit: int = 65536) -> bytes:
        index = self.pending.find(b"\n")
        if index >= 0 and index + 1 <= limit:
            data, self.pending = self.pending[:index + 1], self.pending[index + 1:]
            return data
        data, self.pending = self.pending, b""
        if len(data) > limit:
            raise HTTPProblem(431, "Request header quá lớn")
        size = limit - len(data)
        if self.remaining is not None:
            size = min(size, self.remaining)
            if size <= 0:
                return data
        chunk = self.source.readline(size)
        if self.remaining is not None:
            self.remaining -= len(chunk)
        return data + chunk


def default_data_dir() -> Path:
    override = os.environ.get("JELLYDUB_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "JellyDub" / "data"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "JellyDub"
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "jellydub" / "web"


def configure_ffmpeg() -> None:
    """Use PATH, with a project-local FFmpeg directory as a fallback."""
    root = Path(__file__).resolve().parents[3]
    folders = (root / "ffmpeg", root / "bin", Path(sys.executable).parent / "ffmpeg")
    executable = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    for folder in folders:
        if (folder / executable).is_file():
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
            return


def safe_stem(name: str) -> str:
    stem = re.sub(r"[^\w.-]+", "_", Path(name).stem, flags=re.UNICODE).strip("._")[:80] or "video"
    if stem.split(".")[0].upper() in RESERVED_NAMES:
        stem = "video-" + stem
    return stem


def _boolean(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    if value.lower() in {"true", "1", "on", "yes"}:
        return True
    if value.lower() in {"false", "0", "off", "no"}:
        return False
    raise HTTPProblem(400, "Giá trị bật/tắt không hợp lệ")


def parse_options(fields: dict[str, str], defaults=None) -> dict:
    """Allowlist browser-controlled settings; paths always stay server-controlled."""
    configured_tts = getattr(defaults, "tts", "vieneu")
    configured_translator = getattr(defaults, "translator", "opus-mt")
    configured_model = getattr(defaults, "asr_model", "small")
    configured_backend = getattr(defaults, "asr_backend", "auto")
    tts = fields.get("tts", configured_tts if configured_tts in {"vieneu", "edge", "gemini", "voxcpm2"} else "vieneu")
    translator = fields.get("translator", configured_translator if configured_translator in {"opus-mt", "gemini"} else "opus-mt")
    asr_model = fields.get("asr_model", configured_model if configured_model in ASR_MODELS else "small")
    asr_device = fields.get("asr_device", getattr(defaults, "asr_device", "auto"))
    asr_backend = fields.get("asr_backend", configured_backend if configured_backend in {"auto", "faster-whisper", "openvino", "transformers"} else "auto")
    precision = fields.get("tts_precision", getattr(defaults, "tts_precision", "fp32"))
    if tts not in {"vieneu", "edge", "gemini", "voxcpm2"}:
        raise HTTPProblem(400, "Giọng đọc không được hỗ trợ")
    if translator not in {"opus-mt", "gemini"}:
        raise HTTPProblem(400, "Bộ dịch không được hỗ trợ")
    if asr_model not in ASR_MODELS:
        raise HTTPProblem(400, "Mô hình nhận dạng giọng nói không hợp lệ")
    if asr_device not in {"auto", "cpu", "cuda", "gpu"}:
        raise HTTPProblem(400, "Thiết bị ASR không hợp lệ")
    if asr_backend not in {"auto", "faster-whisper", "openvino", "transformers"}:
        raise HTTPProblem(400, "Backend ASR không hợp lệ")
    if precision not in {"fp32", "int8"}:
        raise HTTPProblem(400, "Độ chính xác TTS không hợp lệ")
    voice = fields.get("voice", "").strip() or None
    if voice is not None and (len(voice) > 100 or "\x00" in voice):
        raise HTTPProblem(400, "Tên giọng đọc không hợp lệ")
    if tts == "voxcpm2" and voice is not None:
        raise HTTPProblem(400, "VoxCPM2 không dùng giọng đặt sẵn. Hãy tải lại trang.")
    mix = fields.get("mix", getattr(defaults, "mix", "dub-only"))
    if mix not in {"dub-only", "voiceover"}:
        raise HTTPProblem(400, "Chế độ âm thanh không được hỗ trợ")
    return {
        "tts": tts,
        "translator": translator,
        "asr_model": asr_model,
        "asr_device": asr_device,
        "asr_backend": asr_backend,
        "tts_precision": precision,
        "voice": voice,
        "mix": mix,
        "tts_workers": 1,
        "mp4": _boolean(fields.get("mp4"), getattr(defaults, "mp4", False)),
        "audio": _boolean(fields.get("audio"), getattr(defaults, "audio", False)),
    }


def public_job_options(options: dict, defaults) -> dict:
    """Keep voice/mix choices while applying the operator's execution policy."""
    selected = options.get("tts", defaults.tts)
    if defaults.tts in {"vieneu", "voxcpm2"} and selected in {"vieneu", "voxcpm2"}:
        try:
            defaults = tts_config(defaults, selected)
        except (JellyDubError, ValueError):
            raise HTTPProblem(400, "Bộ tạo giọng chưa sẵn sàng. Hãy tải lại trang và chọn bộ khác.") from None
    return {**options, **{name: getattr(defaults, name) for name in FIELDS},
            "voice": None if defaults.tts == "voxcpm2" else options.get("voice"),
            "tts": defaults.tts, "translator": defaults.translator,
            "asr_model": defaults.asr_model, "asr_device": defaults.asr_device,
            "asr_backend": defaults.asr_backend, "device": defaults.device,
            "tts_device": defaults.tts_device or "cpu",
            "translate_device": defaults.translate_device or "cpu", "tts_precision": "fp32",
            "gpu_required": defaults.gpu_required, "gpu_vendor": defaults.gpu_vendor,
            "video_encoder": defaults.video_encoder}


def infer_progress(message: str, stage: str, percent: int) -> tuple[str, int]:
    lowered = message.lower()
    if "transcribing" in lowered or lowered.startswith("asr ") or "cached asr" in lowered:
        return "transcribe", max(percent, 15)
    if "translating" in lowered or lowered.startswith("translation"):
        match = re.search(r"translation (\d+)/(\d+)", lowered)
        value = 25 + int(20 * int(match[1]) / max(1, int(match[2]))) if match else 30
        return "translate", max(percent, min(45, value))
    if "synthesizing" in lowered or lowered.startswith("tts ") or "tts " in lowered:
        match = re.search(r"tts (\d+)/(\d+)", lowered)
        value = 50 + int(35 * int(match[1]) / max(1, int(match[2]))) if match else 55
        return "dub", max(percent, min(85, value))
    if "aligning" in lowered or "timing" in lowered:
        return "align", max(percent, 88)
    if "separating" in lowered:
        return "mix", max(percent, 90)
    if lowered.startswith("done:"):
        return "export", 97
    return stage, percent


@dataclass
class Job:
    id: str
    directory: Path
    original_name: str
    options: dict
    created_at: float
    status: str = "queued"
    stage: str = "queued"
    percent: int = 0
    message: str = "Đang chờ đến lượt xử lý"
    logs: list[str] = field(default_factory=list)
    outputs: list[dict] = field(default_factory=list)
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    quality_status: str | None = None
    cancel_requested: bool = False
    process: subprocess.Popen | None = field(default=None, repr=False)
    owner: str | None = None
    secret_environment: dict | None = field(default=None, repr=False)

    def public(self) -> dict:
        outputs = [{key: value for key, value in output.items() if key not in {"path", "token"}}
                   for output in self.outputs]
        return {
            "id": self.id,
            "name": self.original_name,
            "status": self.status,
            "stage": self.stage,
            "percent": self.percent,
            "message": self.message,
            "logs": self.logs[-100:],
            "outputs": outputs,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "quality_status": self.quality_status,
            "settings": {"tts": self.options.get("tts"), "voice": self.options.get("voice"), "mix": self.options.get("mix", "dub-only")},
        }


class JobManager:
    """One queued pipeline process at a time; each job gets isolated output paths."""

    def __init__(self, data_dir: Path, *, max_upload_bytes: int, retention_hours: float,
                 config_path: Path | None = None, max_active_jobs: int = 5,
                 public_limits: PublicLimits | None = None):
        self.data_dir = data_dir.resolve()
        self.jobs_dir = self.data_dir / "jobs"
        self.uploads_dir = self.data_dir / "uploads"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = max_upload_bytes
        self.max_active_jobs = max_active_jobs
        self.retention_seconds = retention_hours * 3600
        self.public_limits = public_limits
        self.config_path = config_path.resolve() if config_path else None
        self.provider_settings = ProviderSettings(self.data_dir / "provider-settings.json", load_config(self.config_path))
        self.defaults = self.provider_settings.config()
        self.provider_probe_lock = threading.Lock()
        cache_override = os.environ.get("JELLYDUB_CACHE_DIR")
        self.cache_dir = Path(cache_override).expanduser().resolve() if cache_override else self.defaults.cache_dir.resolve()
        self.jobs: dict[str, Job] = {}
        self.uploads_in_progress = 0
        self.owner_uploads: dict[str, int] = {}
        self.lock = threading.Lock()
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.stop_event = threading.Event()
        self.started = False
        self.worker_thread: threading.Thread | None = None
        cutoff = time.time() - 3600
        for upload in self.uploads_dir.iterdir():
            if upload.is_file() and upload.stat().st_mtime < cutoff:
                upload.unlink(missing_ok=True)
        self._recover_jobs()

    def _recover_jobs(self) -> None:
        """Keep completed downloads after restart; mark interrupted jobs failed."""
        cutoff = time.time() - self.retention_seconds
        for directory in self.jobs_dir.iterdir():
            if not directory.is_dir() or not JOB_ID.fullmatch(directory.name):
                continue
            if directory.stat().st_mtime < cutoff:
                shutil.rmtree(directory, ignore_errors=True)
                continue
            try:
                request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
                video = Path(request["video"])
                job = Job(directory.name, directory, video.name, request.get("options", {}),
                          request.get("created_at", directory.stat().st_ctime), status="failed", stage="failed",
                          finished_at=directory.stat().st_mtime, message="Job bị gián đoạn khi máy chủ khởi động lại",
                          error="Chạy lại video để tiếp tục từ cache.", owner=request.get("owner"))
                result = None
                events_path = directory / "events.jsonl"
                if events_path.is_file():
                    tail = deque(maxlen=500)
                    with events_path.open(encoding="utf-8", errors="replace") as handle:
                        for line in handle:
                            tail.append(line)
                    for line in tail:
                        try:
                            event = json.loads(line)
                        except ValueError:
                            continue
                        if event.get("type") == "progress":
                            message = str(event.get("message", ""))[:2000]
                            stage, percent = infer_progress(message, job.stage, job.percent)
                            job.stage, job.percent, job.message = stage, percent, message
                            job.logs.append(message)
                        elif event.get("type") == "result":
                            result = event.get("outputs")
                if result is not None:
                    self._collect_outputs(job, result)
                    job.status, job.stage, job.percent = "completed", "completed", 100
                    job.message, job.error = "Hoàn tất", None
                state_path = directory / "state.json"
                if state_path.is_file():
                    saved = json.loads(state_path.read_text(encoding="utf-8"))
                    if saved.get("status") in {"cancelled", "failed"}:
                        job.status = job.stage = saved["status"]
                        job.message, job.error = saved["message"], saved.get("error")
                        job.outputs = []
                    job.finished_at = saved.get("finished_at", job.finished_at)
                if self._expired(job):
                    shutil.rmtree(directory, ignore_errors=True)
                    continue
                with self.lock:
                    self.jobs[job.id] = job
            except Exception:
                LOG.exception("Cannot recover web job %s", directory.name)
                # Preserve source/results when metadata is damaged; do not turn a
                # recovery error into deletion of the user's only copy.

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        self.worker_thread = threading.Thread(target=self._work, name="jellydub-jobs", daemon=True)
        self.worker_thread.start()
        threading.Thread(target=self._reap, name="jellydub-cleanup", daemon=True).start()

    def shutdown(self) -> None:
        self.stop_event.set()
        self.queue.put(None)
        with self.lock:
            active = [job for job in self.jobs.values() if job.status in {"queued", "running", "cancelling"}]
        for job in active:
            job.cancel_requested = True
            self._terminate(job, force=False)
        worker = self.worker_thread
        if worker and worker is not threading.current_thread():
            worker.join(timeout=8)
        for job in active:
            self._terminate(job, force=True)

    def _active_count(self) -> int:
        return sum(job.status in {"queued", "running", "cancelling"} for job in self.jobs.values())

    def _owner_active(self, owner: str) -> int:
        return sum(job.owner == owner and job.status in {"queued", "running", "cancelling"}
                   for job in self.jobs.values()) + self.owner_uploads.get(owner, 0)

    def reserve_upload(self, owner: str | None = None) -> bool:
        with self.lock:
            if self._active_count() + self.uploads_in_progress >= self.max_active_jobs:
                return False
            if owner and self.public_limits and self._owner_active(owner) >= self.public_limits.active_per_session:
                return False
            self.uploads_in_progress += 1
            if owner:
                self.owner_uploads[owner] = self.owner_uploads.get(owner, 0) + 1
            return True

    def release_upload(self, owner: str | None = None) -> None:
        with self.lock:
            self.uploads_in_progress = max(0, self.uploads_in_progress - 1)
            if owner:
                count = self.owner_uploads.get(owner, 0) - 1
                if count > 0:
                    self.owner_uploads[owner] = count
                else:
                    self.owner_uploads.pop(owner, None)

    def submit(self, upload: Path, original_name: str, options: dict, *, owner: str | None = None) -> Job:
        with self.provider_settings.lock:
            options = public_job_options(options, self.defaults)
            secret_environment = self.provider_settings.environment()
        job_id = secrets.token_hex(16)
        directory = self.jobs_dir / job_id
        directory.mkdir()
        suffix = Path(original_name).suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPProblem(400, "Định dạng video không được hỗ trợ")
        video = directory / (safe_stem(original_name) + suffix)
        shutil.move(upload, video)
        job = Job(job_id, directory, original_name, options, time.time(), owner=owner,
                  secret_environment=secret_environment)
        (directory / "request.json").write_text(json.dumps({
            "video": str(video), "options": options, "created_at": job.created_at, "owner": owner,
        }), encoding="utf-8")
        with self.lock:
            active = sum(item.status in {"queued", "running", "cancelling"} for item in self.jobs.values())
            if (active >= self.max_active_jobs or (owner and self.public_limits and
                    sum(item.owner == owner and item.status in {"queued", "running", "cancelling"}
                        for item in self.jobs.values()) >= self.public_limits.active_per_session)):
                shutil.rmtree(directory, ignore_errors=True)
                raise HTTPProblem(429, "Hàng đợi đã đầy. Thử lại sau khi có job hoàn tất.")
            self.jobs[job_id] = job
        self.queue.put(job_id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def history(self, owner: str | None = None) -> list[dict]:
        with self.lock:
            return [job.public() for job in sorted(self.jobs.values(), key=lambda job: job.created_at, reverse=True)
                    if (owner is None or job.owner == owner) and not self._expired(job)][:100]

    def retry(self, job_id: str) -> Job:
        job = self.get(job_id)
        if not job or job.status not in {"failed", "cancelled"}:
            raise HTTPProblem(409, "Chỉ thử lại video bị lỗi hoặc đã hủy.")
        source = next((path for path in job.directory.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS), None)
        if not source or not source.is_file() or not source.resolve().is_relative_to(job.directory.resolve()):
            raise HTTPProblem(404, "Video gốc không còn trong JellyDub. Hãy chọn lại video.")
        with self.lock:
            if job.status not in {"failed", "cancelled"}:
                raise HTTPProblem(409, "Video đã được đưa vào hàng đợi.")
            if self._active_count() + self.uploads_in_progress >= self.max_active_jobs:
                raise HTTPProblem(429, "Hàng đợi đã đầy. Hãy chờ công việc hiện tại hoàn tất.")
            if job.owner and self.public_limits and self._owner_active(job.owner) >= self.public_limits.active_per_session:
                raise HTTPProblem(429, "Bạn đã có video đang chờ hoặc đang xử lý. Hãy chờ hoàn tất.")
            # Preserve the input path/fingerprint so ASR and stage caches survive
            # retries. Never duplicate a multi-GB source just to retry a worker.
            with self.provider_settings.lock:
                if job.options.get("tts") != self.defaults.tts:
                    job.options["voice"] = None
                job.options = public_job_options(job.options, self.defaults)
                job.secret_environment = self.provider_settings.environment()
            (job.directory / "events.jsonl").write_text("", encoding="utf-8")
            job.status = job.stage = "queued"
            job.percent = 0
            job.started_at = job.finished_at = None
            job.error = None
            job.logs, job.outputs = [], []
            job.quality_status = None
            job.cancel_requested = False
            job.message = "Đang chờ thử lại video"
            self._save_state(job)
            self.queue.put(job.id)
            return job

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        with self.lock:
            if job.status == "queued":
                job.status = "cancelled"
                job.cancel_requested = True
                job.finished_at = time.time()
                job.message = "Đã hủy"
                self._save_state(job)
            elif job.status == "running":
                job.status = "cancelling"
                job.cancel_requested = True
                job.message = "Đang dừng pipeline…"
            else:
                return job
        if job.status == "cancelling":
            self._terminate(job, force=False)
        return job

    def _work(self) -> None:
        while not self.stop_event.is_set():
            try:
                job_id = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if job_id is None:
                return
            job = self.get(job_id)
            if job is None or job.cancel_requested or job.status == "cancelled":
                continue
            try:
                self._run(job)
            except Exception:
                LOG.exception("Cannot start job %s", job.id)
                self._finish(job, "failed", "Không thể mở video", error="Video không còn khả dụng. Hãy chọn lại video.")

    def _run(self, job: Job) -> None:
        with self.lock:
            if job.cancel_requested or job.status in {"cancelled", "completed", "failed"}:
                return
            job.status = "running"
            job.stage = "prepare"
            job.started_at = time.time()
            job.message = "Đang chuẩn bị pipeline…"
        request = {
            "video": str(next(path for path in job.directory.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS)),
            "out_dir": str(job.directory / "output"),
            "cache_dir": str(job.directory / "cache" if job.owner else self.cache_dir),
            "model_cache_dir": str(self.cache_dir) if job.owner else None,
            "max_video_seconds": self.public_limits.video_seconds if job.owner and self.public_limits else None,
            "config": str(self.config_path) if self.config_path else None,
            "options": job.options,
            "events": str(job.directory / "events.jsonl"),
            "created_at": job.created_at,
            "owner": job.owner,
        }
        request_path = job.directory / "request.json"
        events_path = job.directory / "events.jsonl"
        request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        events_path.write_text("", encoding="utf-8")
        command = [sys.executable, "-m", "jellydub.web.worker", "--web-worker", str(request_path)]
        log_path = job.directory / "worker.log"
        result = None
        error = None
        try:
            with log_path.open("wb") as log:
                kwargs = {"start_new_session": os.name != "nt"}
                if os.name == "nt":
                    kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                env = {**os.environ, **(job.secret_environment if job.secret_environment is not None else self.provider_settings.environment()), "JELLYDUB_PARENT_PID": str(os.getpid())}
                process = subprocess.Popen(command, stdout=log, stderr=log, env=env, **kwargs)
                with self.lock:
                    job.process = process
                offset, result, error = self._watch(job, process, events_path)
            code = process.wait()
            if job.cancel_requested:
                self._terminate(job, force=True)
                self._finish(job, "cancelled", "Đã hủy", error=None)
            elif code != 0 or error:
                self._terminate(job, force=True)
                self._finish(job, "failed", "Xử lý thất bại", error=error or "Pipeline dừng với lỗi không xác định")
            elif result is None:
                self._finish(job, "failed", "Xử lý thất bại", error="Pipeline không trả về kết quả")
            else:
                self._collect_outputs(job, result)
                self._finish(job, "completed", "Hoàn tất", percent=100, stage="completed")
        except Exception as exc:
            LOG.exception("Web job %s failed", job.id)
            self._terminate(job, force=True)
            self._finish(job, "failed", "Xử lý thất bại", error=error or "Không thể khởi chạy pipeline")
        finally:
            with self.lock:
                job.process = None

    def _watch(self, job: Job, process: subprocess.Popen, events_path: Path):
        offset = 0
        result = None
        error = None
        cancel_started = None
        while True:
            if (self.public_limits and self.public_limits.runtime_seconds and job.owner and job.started_at is not None
                    and time.time() - job.started_at > self.public_limits.runtime_seconds):
                self._terminate(job, force=True)
                return offset, None, "Video vượt quá thời gian xử lý cho phép. Hãy thử video ngắn hơn."
            with events_path.open("rb") as handle:
                handle.seek(offset)
                data = handle.read()
            lines = data.splitlines(keepends=True)
            for raw in lines:
                if not raw.endswith(b"\n"):
                    break
                offset += len(raw)
                try:
                    event = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    continue
                if event.get("type") == "progress":
                    message = str(event.get("message", ""))[:2000]
                    stage, percent = infer_progress(message, job.stage, job.percent)
                    with self.lock:
                        job.stage, job.percent = stage, percent
                        job.message = message
                        job.logs.append(message)
                        job.logs = job.logs[-500:]
                elif event.get("type") == "result":
                    result = event.get("outputs")
                elif event.get("type") == "error":
                    error = str(event.get("message", "Pipeline gặp lỗi"))[:2000]
            if job.cancel_requested and process.poll() is None:
                if cancel_started is None:
                    cancel_started = time.monotonic()
                self._terminate(job, force=time.monotonic() - cancel_started > 5)
            if process.poll() is not None:
                # One final read catches events flushed immediately before exit.
                with events_path.open("rb") as handle:
                    handle.seek(offset)
                    tail = handle.read()
                for raw in tail.splitlines():
                    try:
                        event = json.loads(raw)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if event.get("type") == "result":
                        result = event.get("outputs")
                    elif event.get("type") == "error":
                        error = str(event.get("message", "Pipeline gặp lỗi"))[:2000]
                break
            time.sleep(0.2)
        return offset, result, error

    def _collect_outputs(self, job: Job, outputs: object) -> None:
        if not isinstance(outputs, dict):
            raise ValueError("Invalid worker output")
        collected = []
        labels = {"mkv": "Video MKV", "mp4": "Video MP4", "audio": "Âm thanh MP3", "srt": "Phụ đề SRT", "report": "Báo cáo kiểm tra"}
        for key in OUTPUT_KEYS:
            value = outputs.get(key)
            if not isinstance(value, str):
                continue
            source = Path(value)
            if not source.is_file():
                continue
            if key == "report":
                try:
                    job.quality_status = json.loads(source.read_text(encoding="utf-8")).get("quality_status")
                except (OSError, ValueError, AttributeError):
                    job.quality_status = None
                destination = job.directory / "quality-report.json"
                shutil.copy2(source, destination)
                source = destination
            elif not source.resolve().is_relative_to(job.directory.resolve()):
                LOG.error("Ignoring output outside job directory: %s", source)
                continue
            token = secrets.token_urlsafe(32)
            item = {
                "id": key,
                "label": labels[key],
                "name": source.name,
                "size": source.stat().st_size,
                "url": f"/api/jobs/{job.id}/outputs/{key}?token={quote(token)}",
                "token": token,
                "path": source,
            }
            collected.append(item)
        if not collected:
            raise ValueError("Worker returned no downloadable files")
        with self.lock:
            job.outputs = collected

    def _finish(self, job: Job, status: str, message: str, *, error: str | None = None,
                percent: int | None = None, stage: str | None = None) -> None:
        with self.lock:
            if job.status in {"completed", "failed", "cancelled"}:
                return
            job.status = status
            job.message = message
            job.error = error
            job.finished_at = time.time()
            if percent is not None:
                job.percent = percent
            if stage is not None:
                job.stage = stage
            self._save_state(job)

    @staticmethod
    def _save_state(job: Job) -> None:
        from ..cache import atomic_write_text
        atomic_write_text(job.directory / "state.json", json.dumps({
            "status": job.status, "message": job.message, "error": job.error,
            "finished_at": job.finished_at,
        }, ensure_ascii=False))

    def _terminate(self, job: Job, *, force: bool) -> None:
        process = job.process
        if process is None:
            return
        if os.name != "nt" and force:
            try:
                os.killpg(process.pid, signal.SIGKILL)
                return
            except ProcessLookupError:
                return
            except OSError:
                pass
        if process.poll() is not None:
            return
        try:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                result = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                        capture_output=True, timeout=10,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                if result.returncode == 0:
                    return
                process.terminate()
        except (OSError, subprocess.SubprocessError):
            try:
                process.kill() if force else process.terminate()
            except OSError:
                pass

    def _expired(self, job: Job) -> bool:
        retention = (self.public_limits.retention_hours * 3600
                     if job.owner and self.public_limits else self.retention_seconds)
        return (job.status in {"completed", "failed", "cancelled"} and job.finished_at is not None
                and job.finished_at + retention < time.time())

    def _reap(self) -> None:
        while not self.stop_event.wait(60):
            with self.lock:
                stale = [job for job in self.jobs.values() if self._expired(job)]
            for job in stale:
                shutil.rmtree(job.directory, ignore_errors=True)
                with self.lock:
                    self.jobs.pop(job.id, None)

    def voices(self, provider=None):
        provider = provider or self.defaults.tts
        if provider == "voxcpm2":
            return []
        if provider == "edge":
            return [{"id": "vi-VN-NamMinhNeural", "name": "Nam Minh", "gender": "male", "description": "Edge TTS"},
                    {"id": "vi-VN-HoaiMyNeural", "name": "Hoài My", "gender": "female", "description": "Edge TTS"}]
        if provider == "gemini":
            return [{"id": "Charon", "name": "Charon", "gender": "male", "description": "Gemini TTS"},
                    {"id": "Kore", "name": "Kore", "gender": "female", "description": "Gemini TTS"}]
        return voice_catalog()

    def health(self) -> dict:
        provider_env = {**os.environ, **self.provider_settings.environment()}
        has_gemini = bool(provider_env.get("GEMINI_API_KEY") or provider_env.get("GOOGLE_API_KEY"))
        tts = ["edge"]
        if importlib.util.find_spec("vieneu") is not None:
            tts.insert(0, "vieneu")
        if has_gemini:
            tts.append("gemini")
        if self.defaults.tts in {"vieneu", "voxcpm2"}:
            try:
                tts_config(self.defaults, "voxcpm2")
                tts.append("voxcpm2")
            except (JellyDubError, ValueError):
                pass
        candidates = ("vieneu", "voxcpm2") if self.defaults.tts in {"vieneu", "voxcpm2"} else (self.defaults.tts,)
        user_tts = [name for name in candidates if name in tts and (name == "voxcpm2" or self.voices(name))]
        translators = ["opus-mt"]
        if has_gemini:
            translators.append("gemini")
        if shutil.which("agy"):
            translators.extend(["agy", "agy-stream"])
        if provider_env.get("JELLYDUB_AGENT_API_KEY") and self.defaults.translator_base_url:
            translators.append("openai-compatible")
        translator_ready = self.defaults.translator in translators
        voices = self.voices()
        ffmpeg_ready = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
        return {
            "name": "JellyDub",
            "version": __version__,
            "auth_required": False,  # replaced by WebServer
            "max_upload_bytes": self.max_upload_bytes,
            "max_active_jobs": self.max_active_jobs,
            "extensions": sorted(VIDEO_EXTENSIONS),
            "capabilities": {"tts": tts, "translators": translators},
            "voices": voices,
            "tts_choices": user_tts,
            "voices_by_tts": {name: self.voices(name) for name in user_tts},
            "ready": bool(user_tts) and translator_ready and ffmpeg_ready and all(importlib.util.find_spec(name) is not None
                                                          for name in ("faster_whisper", "transformers")),
            "defaults": {
                "tts": self.defaults.tts,
                "translator": self.defaults.translator,
                "translator_model": self.defaults.translator_model,
                "asr_model": self.defaults.asr_model,
                "asr_device": self.defaults.asr_device,
                "asr_backend": self.defaults.asr_backend,
                "mp4": self.defaults.mp4,
                "audio": self.defaults.audio,
                "mix": self.defaults.mix if self.defaults.mix in {"dub-only", "voiceover"} else "dub-only",
            },
            "ffmpeg": ffmpeg_ready,
        }


class WebServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, manager: JobManager, *, api_key: str | None, allowed_origins: list[str],
                 public_mode: bool = False, trusted_proxies: list[str] | None = None):
        if public_mode and "*" in allowed_origins:
            raise ValueError("Public mode requires explicit allowed origins")
        self.trusted_proxies = [ipaddress.ip_network(value) for value in (trusted_proxies or [])]
        self.access = PublicAccess(manager.data_dir, manager.public_limits) if public_mode else None
        super().__init__(address, _handler)
        self.manager = manager
        self.api_key = api_key
        self.allowed_origins = allowed_origins
        self.local = address[0] in {"127.0.0.1", "localhost", "::1"} and not api_key
        roots = [Path(__file__).parent / "static", Path(__file__).resolve().parents[3] / "web"]
        self.static_root = next((root for root in roots if (root / "index.html").is_file()), roots[0])
        manager.start()


def _copy_part(reader: _BodyReader, sink, delimiter: bytes, limit: int) -> bool:
    buffer = b""
    total = 0
    while True:
        chunk = reader.read(65536)
        if not chunk:
            raise HTTPProblem(400, "Upload bị thiếu dữ liệu")
        buffer += chunk
        index = buffer.find(delimiter)
        if index >= 0:
            total += index
            if total > limit:
                raise HTTPProblem(413, "File upload vượt quá giới hạn")
            sink.write(buffer[:index])
            reader.push(buffer[index + len(delimiter):])
            suffix = reader.read_exact(2)
            if suffix == b"--":
                return True
            if suffix == b"\r\n":
                return False
            raise HTTPProblem(400, "Multipart boundary không hợp lệ")
        safe = max(0, len(buffer) - len(delimiter) + 1)
        if safe:
            total += safe
            if total > limit:
                raise HTTPProblem(413, "File upload vượt quá giới hạn")
            sink.write(buffer[:safe])
            buffer = buffer[safe:]


def _read_multipart(handler: BaseHTTPRequestHandler, uploads_dir: Path,
                    max_upload_bytes: int) -> tuple[Path, str, dict[str, str]]:
    content_type = handler.headers.get("Content-Type", "")
    message = BytesParser(policy=email_policy).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode())
    boundary = message.get_boundary()
    if not boundary or len(boundary) > 200:
        raise HTTPProblem(400, "Cần multipart/form-data hợp lệ")
    if handler.headers.get("Transfer-Encoding") is not None:
        raise HTTPProblem(400, "Transfer-Encoding không được hỗ trợ")
    lengths = handler.headers.get_all("Content-Length", [])
    if len(lengths) != 1 or not re.fullmatch(r"\d+", lengths[0]):
        raise HTTPProblem(400, "Content-Length không hợp lệ hoặc bị trùng")
    length = int(lengths[0])
    if length <= 0 or length > max_upload_bytes + 1024 * 1024:
        raise HTTPProblem(413, "File video vượt quá giới hạn upload")
    reader = _BodyReader(handler.rfile, length)
    try:
        marker = b"--" + boundary.encode("ascii")
    except UnicodeEncodeError as exc:
        raise HTTPProblem(400, "Multipart boundary phải là ASCII") from exc
    line = reader.readline(65537)
    preamble = 0
    while line and line.rstrip(b"\r\n") != marker:
        preamble += len(line)
        if preamble > 65536:
            raise HTTPProblem(431, "Multipart preamble quá lớn")
        line = reader.readline(65537)
    if not line:
        raise HTTPProblem(400, "Không tìm thấy multipart boundary")
    fields: dict[str, str] = {}
    upload = None
    original_name = None
    try:
        while True:
            headers = bytearray()
            while True:
                line = reader.readline(65537)
                if line in {b"\r\n", b"\n"}:
                    break
                if not line or len(headers) + len(line) > 65536:
                    raise HTTPProblem(431, "Request header quá lớn")
                headers.extend(line)
            part = BytesParser(policy=email_policy).parsebytes(bytes(headers) + b"\r\n")
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            if filename is not None and len(filename) > 255:
                raise HTTPProblem(400, "Tên file quá dài")
            if not name:
                raise HTTPProblem(400, "Thiếu tên trường multipart")
            if len(fields) >= 32:
                raise HTTPProblem(400, "Quá nhiều trường multipart")
            if name in fields or (name == "video" and upload is not None):
                raise HTTPProblem(400, "Trùng trường multipart")
            if filename is None:
                import io
                sink = io.BytesIO()
                final = _copy_part(reader, sink, b"\r\n" + marker, 16384)
                if name != "video":
                    fields[name] = sink.getvalue().decode("utf-8")
            else:
                if name != "video" or upload is not None:
                    raise HTTPProblem(400, "Chỉ nhận một file video")
                suffix = Path(filename).suffix.lower()
                if suffix not in VIDEO_EXTENSIONS:
                    raise HTTPProblem(400, "Định dạng video không được hỗ trợ")
                upload = uploads_dir / secrets.token_hex(16)
                with upload.open("wb") as sink:
                    final = _copy_part(reader, sink, b"\r\n" + marker, max_upload_bytes)
                original_name = filename
            if final:
                break
        if upload is None or original_name is None:
            raise HTTPProblem(400, "Thiếu file video")
        while reader.remaining:
            if not reader.read(min(1024 * 1024, reader.remaining)):
                raise HTTPProblem(400, "Độ dài body không khớp Content-Length")
        return upload, original_name, fields
    except BaseException:
        if upload is not None:
            upload.unlink(missing_ok=True)
        raise


class _handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "JellyDub"
    timeout = 300

    def log_message(self, fmt: str, *args) -> None:
        args = tuple(value.split("?", 1)[0] if isinstance(value, str) else value for value in args)
        LOG.info("%s - %s", self.address_string(), fmt % args)  # never log download tokens

    def _check_local_request(self) -> None:
        if self.state.access:
            origin = self.headers.get("Origin")
            scheme = "https" if self.headers.get("X-Forwarded-Proto") == "https" else "http"
            own = f"{scheme}://{self.headers.get('Host', '')}"
            if origin and origin not in self.state.allowed_origins and origin != own:
                raise HTTPProblem(403, "Website này chưa được phép kết nối dịch vụ.")
            return
        if self.state.api_key:
            return
        host = self.headers.get("Host", "")
        try:
            parsed_host = urlsplit("//" + host)
            if parsed_host.hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError()
        except ValueError as exc:
            raise HTTPProblem(403, "Host không được phép") from exc
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed = urlsplit(origin)
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                if (parsed.scheme not in {"http", "https"}
                        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
                        or port != self.state.server_address[1]):
                    raise ValueError()
            except ValueError as exc:
                raise HTTPProblem(403, "Origin không được phép") from exc

    @property
    def state(self) -> WebServer:
        return self.server

    def _origin(self) -> None:
        origin = self.headers.get("Origin")
        if origin and (origin in self.state.allowed_origins or "*" in self.state.allowed_origins):
            self.send_header("Access-Control-Allow-Origin", origin if origin != "null" else "*")
            self.send_header("Vary", "Origin")

    def _headers(self, status: int, content_type: str, length: int, *, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self._origin()
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def _json(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._headers(status, "application/json; charset=utf-8", len(body), extra={"Cache-Control": "no-store"})
        self.wfile.write(body)

    def _problem(self, problem: HTTPProblem) -> None:
        self.close_connection = True
        try:
            self._json(problem.status, {"error": problem.message})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _authorized(self) -> bool:
        if not self.state.api_key:
            return True
        value = self.headers.get("Authorization", "")
        return (value.startswith("Bearer ")
                and hmac.compare_digest(value[7:].encode("utf-8"), self.state.api_key.encode("utf-8")))

    def _bearer(self) -> str:
        value = self.headers.get("Authorization", "")
        return value[7:] if value.startswith("Bearer ") else ""

    def _principal(self) -> str | None:
        if not self.state.access:
            if not self._authorized():
                raise HTTPProblem(401, "Cần mã truy cập hợp lệ")
            return None
        token = self._bearer()
        if self.state.api_key and hmac.compare_digest(token.encode(), self.state.api_key.encode()):
            return None  # Private operator key; never issued to anonymous browsers.
        owner = self.state.access.verify_session(token)
        if owner is None:
            raise HTTPProblem(401, "Phiên dùng đã hết hạn. Tải lại trang để kết nối lại.")
        return owner

    def _client_ip(self) -> str:
        peer = ipaddress.ip_address(self.client_address[0])
        if not any(peer in network for network in self.state.trusted_proxies):
            return str(peer)
        forwarded = ",".join(self.headers.get_all("X-Forwarded-For", []))
        if len(forwarded) <= 2048:
            try:
                chain = [ipaddress.ip_address(value.strip()) for value in forwarded.split(",") if value.strip()]
                for address in reversed(chain):
                    if not any(address in network for network in self.state.trusted_proxies):
                        return str(address)
            except ValueError:
                pass
        return str(peer)

    def _owned_job(self, job_id: str, owner: str | None) -> Job:
        job = self.state.manager.get(job_id) if JOB_ID.fullmatch(job_id) else None
        if job is None or (owner is not None and job.owner != owner) or self.state.manager._expired(job):
            raise HTTPProblem(404, "Không tìm thấy video hoặc video đã hết hạn lưu.")
        return job

    def _job_data(self, job: Job) -> dict:
        data = job.public()
        if self.state.access:
            for output in data["outputs"]:
                output["url"] = self.state.access.download(job.id, output["id"])
        return data

    def _attempt(self, owner: str | None) -> None:
        if self.state.access and owner is not None:
            try:
                self.state.access.attempt(owner, self._client_ip())
            except LimitExceeded as exc:
                raise HTTPProblem(429, str(exc)) from exc

    def _route(self) -> tuple[str, dict[str, str]]:
        parsed = urlsplit(self.path)
        parts = [part for part in parsed.path.split("/") if part]
        return parsed.path, parts

    def _admin_authorized(self):
        if not self.state.api_key:
            raise HTTPProblem(503, "Configure JELLYDUB_API_KEY on the backend before using administration")
        if not self._authorized():
            raise HTTPProblem(401, "Operator token required")

    def _admin_post(self, path):
        self._admin_authorized()
        if path not in {"/api/admin/providers", "/api/admin/providers/test"}:
            raise HTTPProblem(404, "Unknown admin API")
        lengths = self.headers.get_all("Content-Length", [])
        if (len(lengths) != 1 or not lengths[0].isdigit() or self.headers.get("Transfer-Encoding")
                or not 0 < int(lengths[0]) <= 65536):
            raise HTTPProblem(400, "JSON body requires Content-Length between 1 and 65536")
        if self.headers.get_content_type() != "application/json":
            raise HTTPProblem(415, "Use application/json")
        try:
            payload = json.loads(self.rfile.read(int(lengths[0])))
        except (ValueError, UnicodeError):
            raise HTTPProblem(400, "Invalid JSON") from None
        manager = self.state.manager
        if path.endswith("/test"):
            if payload != {}:
                raise HTTPProblem(400, "Save configuration before testing; send an empty object")
            if not manager.provider_probe_lock.acquire(blocking=False):
                raise HTTPProblem(409, "A provider test is already running")
            try:
                with manager.provider_settings.lock:
                    config = manager.provider_settings.public()["settings"]
                    probe_env = {**os.environ, **manager.provider_settings.environment()}
                # Avoid loading an offline translation model beside an active ASR/TTS job.
                if config["translator"] == "opus-mt":
                    raise HTTPProblem(400, "OPUS-MT is local; validate it by processing a video")
                process = subprocess.Popen([sys.executable, "-m", "jellydub.web.provider_probe"],
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           text=True, env=probe_env, start_new_session=os.name != "nt")
                try:
                    stdout, _ = process.communicate(json.dumps(config), timeout=180)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                       capture_output=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
                    else:
                        import signal
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    process.communicate()
                    raise
                try:
                    data = json.loads(stdout)
                except ValueError:
                    raise HTTPProblem(502, "Provider test failed; check the provider configuration") from None
                if process.returncode or not data.get("ok"):
                    raise HTTPProblem(502, data.get("error", "Provider test failed"))
                self._json(200, data)
            except subprocess.TimeoutExpired:
                raise HTTPProblem(504, "Provider test timed out") from None
            finally:
                manager.provider_probe_lock.release()
            return
        try:
            with manager.provider_settings.lock:
                saved = manager.provider_settings.save(payload)
                manager.defaults = manager.provider_settings.config()
        except (JellyDubError, TypeError, ValueError):
            raise HTTPProblem(400, "Invalid provider settings; check model, backend, device, URL and credentials") from None
        self._json(200, saved)

    def do_OPTIONS(self) -> None:
        try:
            self._check_local_request()
        except HTTPProblem as exc:
            self._problem(exc)
            return
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._origin()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def do_GET(self) -> None:
        try:
            self._check_local_request()
            path, parts = self._route()
            if path == "/api/health":
                health = self.state.manager.health()
                health["auth_required"] = bool(self.state.api_key) and not self.state.access
                health["anonymous_sessions"] = self.state.access is not None
                health["retention_hours"] = (self.state.access.limits.retention_hours if self.state.access
                                             else self.state.manager.retention_seconds / 3600)
                if self.state.access:
                    health["public_limits"] = vars(self.state.access.limits)
                health["local"] = self.state.local
                self._json(200, health)
                return
            if path == "/api/admin/providers":
                self._admin_authorized()
                self._json(200, self.state.manager.provider_settings.public())
                return
            is_download = len(parts) == 5 and parts[:2] == ["api", "jobs"] and parts[3] == "outputs"
            owner = self._principal() if path.startswith("/api/") and not is_download else None
            if path == "/api/auth":
                self._json(200, {"ok": True})
                return
            if path == "/api/jobs":
                jobs = self.state.manager.history(owner)
                if self.state.access:
                    for job in jobs:
                        for output in job["outputs"]:
                            output["url"] = self.state.access.download(job["id"], output["id"])
                self._json(200, {"jobs": jobs})
                return
            if parts[:2] == ["api", "jobs"] and len(parts) == 3:
                job = self._owned_job(parts[2], owner)
                self._json(200, {"job": self._job_data(job)})
                return
            if is_download:
                self._download(parts[2], parts[4])
                return
            if path.startswith("/api/"):
                raise HTTPProblem(404, "Không tìm thấy API")
            self._static(path)
        except HTTPProblem as exc:
            self._problem(exc)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            LOG.exception("GET %s failed", urlsplit(self.path).path)
            self._problem(HTTPProblem(500, "Máy chủ gặp lỗi nội bộ"))

    def do_POST(self) -> None:
        try:
            self._check_local_request()
            path, parts = self._route()
            if path.startswith("/api/admin/"):
                self._admin_post(path)
                return
            if path == "/api/session" and self.state.access:
                if self.headers.get("Content-Length", "0") != "0":
                    raise HTTPProblem(400, "Yêu cầu phiên không nhận file hoặc nội dung.")
                try:
                    session = self.state.access.session(self._client_ip(), self._bearer())
                except LimitExceeded as exc:
                    raise HTTPProblem(429, str(exc)) from exc
                self._json(200, session)
                return
            owner = self._principal() if path.startswith("/api/") else None
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "retry":
                if not JOB_ID.fullmatch(parts[2]):
                    raise HTTPProblem(404, "Không tìm thấy video")
                self._owned_job(parts[2], owner)
                self._attempt(owner)
                self._json(202, {"job": self._job_data(self.state.manager.retry(parts[2]))})
                return
            if path != "/api/jobs":
                raise HTTPProblem(404, "Không tìm thấy API")
            if self.state.access and not self.state.manager.health()["ready"]:
                raise HTTPProblem(503, "Dịch vụ đang chuẩn bị thành phần xử lý. Vui lòng thử lại sau.")
            if not self.state.manager.reserve_upload(owner):
                raise HTTPProblem(429, "Bạn đã có video đang xử lý hoặc hàng đợi đã đầy. Vui lòng chờ hoàn tất.")
            upload = None
            try:
                self._attempt(owner)
                if self.state.access and shutil.disk_usage(self.state.manager.data_dir).free < self.state.manager.max_upload_bytes * 4 + 1024**3:
                    raise HTTPProblem(507, "Dịch vụ đang thiếu dung lượng. Vui lòng thử lại sau.")
                upload, name, fields = _read_multipart(self, self.state.manager.uploads_dir,
                                                       self.state.manager.max_upload_bytes)
                options = parse_options(fields, self.state.manager.defaults)
                if self.state.access and owner:
                    provider = options["tts"] if options["tts"] in {"vieneu", "voxcpm2"} else self.state.manager.defaults.tts
                    if options["voice"] and options["voice"] not in {voice["id"] for voice in self.state.manager.voices(provider)}:
                        raise HTTPProblem(400, "Giọng đọc không còn khả dụng. Hãy tải lại trang và chọn giọng khác.")
                    options = public_job_options(options, self.state.manager.defaults)
                job = self.state.manager.submit(upload, name, options, owner=owner)
                upload = None  # submit moved it into the job directory
                self._json(202, {"job": self._job_data(job)})
            finally:
                if upload is not None:
                    upload.unlink(missing_ok=True)
                self.state.manager.release_upload(owner)
        except HTTPProblem as exc:
            self._problem(exc)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            LOG.exception("POST %s failed", urlsplit(self.path).path)
            self._problem(HTTPProblem(500, "Không thể tạo job"))

    def do_DELETE(self) -> None:
        try:
            self._check_local_request()
            path, parts = self._route()
            owner = self._principal() if path.startswith("/api/") else None
            if len(parts) != 3 or parts[:2] != ["api", "jobs"]:
                raise HTTPProblem(404, "Không tìm thấy API")
            self._owned_job(parts[2], owner)
            job = self.state.manager.cancel(parts[2])
            if job is None:
                raise HTTPProblem(404, "Không tìm thấy job")
            self._json(200, {"job": self._job_data(job)})
        except HTTPProblem as exc:
            self._problem(exc)
        except Exception:
            LOG.exception("DELETE %s failed", urlsplit(self.path).path)
            self._problem(HTTPProblem(500, "Không thể hủy job"))

    def _static(self, path: str) -> None:
        files = {"/admin": "admin.html", "/admin.html": "admin.html",
                 "/admin.js": "admin.js", "/admin.css": "admin.css", "/": "index.html", "/index.html": "index.html", "/styles.css": "styles.css",
                 "/app.js": "app.js", "/config.js": "config.js", "/favicon.svg": "favicon.svg"}
        filename = files.get(path)
        if filename is None:
            raise HTTPProblem(404, "Không tìm thấy trang")
        source = self.state.static_root / filename
        if not source.is_file():
            raise HTTPProblem(500, "Thiếu giao diện web")
        body = (b'window.JELLYDUB_CONFIG = Object.freeze({apiUrl: "", local: true});'
                if filename == "config.js" and self.state.local else source.read_bytes())
        content_type = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"}[source.suffix]
        self._headers(200, content_type + "; charset=utf-8", len(body), extra={
            "Cache-Control": "no-cache",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self' http: https:; frame-ancestors 'none'",
            "X-Frame-Options": "DENY",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        })
        self.wfile.write(body)

    def _download(self, job_id: str, output_id: str) -> None:
        if not JOB_ID.fullmatch(job_id) or output_id not in OUTPUT_KEYS:
            raise HTTPProblem(404, "Không tìm thấy file")
        job = self.state.manager.get(job_id)
        output = next((item for item in job.outputs if item["id"] == output_id), None) if job else None
        token = parse_qs(urlsplit(self.path).query).get("token", [""])[0]
        token_ok = bool(token and output and hmac.compare_digest(token.encode("utf-8"), output["token"].encode("utf-8")))
        authorized = self._authorized()
        if self.state.access:
            try:
                owner = self._principal()
                authorized = bool(job and (owner is None or owner == job.owner))
            except HTTPProblem:
                authorized = False
            expiry = parse_qs(urlsplit(self.path).query).get("expires", [""])[0]
            token_ok = self.state.access.verify_download(job_id, output_id, expiry, token)
        if output is None or not (authorized or token_ok) or self.state.manager._expired(job):
            raise HTTPProblem(404, "Không tìm thấy file")
        source = output["path"]
        if not source.is_file() or not source.resolve().is_relative_to(job.directory.resolve()):
            raise HTTPProblem(404, "File không còn khả dụng")
        size = source.stat().st_size
        start, end = 0, size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or (not match[1] and not match[2]):
                raise HTTPProblem(416, "Range không hợp lệ")
            if match[1]:
                start = int(match[1])
                end = int(match[2]) if match[2] else size - 1
            else:
                start = max(0, size - int(match[2]))
            if start >= size or end < start:
                self._headers(416, "text/plain", 0, extra={"Content-Range": f"bytes */{size}"})
                return
            end = min(end, size - 1)
            status = 206
        content_type = {".mkv": "video/x-matroska", ".mp4": "video/mp4", ".mp3": "audio/mpeg",
                        ".srt": "application/x-subrip; charset=utf-8", ".json": "application/json; charset=utf-8"}[source.suffix]
        disposition = f"attachment; filename*=UTF-8''{quote(source.name)}"
        extra = {"Content-Disposition": disposition, "Accept-Ranges": "bytes", "Cache-Control": "private, no-store"}
        if status == 206:
            extra["Content-Range"] = f"bytes {start}-{end}/{size}"
        self._headers(status, content_type, end - start + 1, extra=extra)
        with source.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def create_server(host: str, port: int, *, data_dir: Path | None = None,
                  max_upload_bytes: int = 2 * 1024**3, retention_hours: float = 168,
                  config_path: Path | None = None, api_key: str | None = None,
                  allowed_origins: list[str] | None = None, max_active_jobs: int = 5,
                  public_mode: bool = False, public_limits: PublicLimits | None = None,
                  trusted_proxies: list[str] | None = None) -> WebServer:
    configure_ffmpeg()
    limits = (public_limits or PublicLimits()) if public_mode else None
    if limits:
        max_upload_bytes = min(max_upload_bytes, limits.upload_bytes)
    manager = JobManager(data_dir or default_data_dir(), max_upload_bytes=max_upload_bytes,
                         retention_hours=retention_hours, config_path=config_path,
                         max_active_jobs=max_active_jobs, public_limits=limits)
    return WebServer((host, port), manager, api_key=api_key, allowed_origins=allowed_origins or [],
                     public_mode=public_mode, trusted_proxies=trusted_proxies)


def serve(host: str = "127.0.0.1", port: int = 8770, *, open_browser: bool = False,
          data_dir: Path | None = None, max_upload_mb: int = 2048, retention_hours: float = 168,
          config_path: Path | None = None, public_mode: bool = True) -> None:
    local = host in {"127.0.0.1", "localhost", "::1"}
    api_key = os.environ.get("JELLYDUB_API_KEY")
    if not local and not api_key and not public_mode:
        raise JellyDubError("Bind ngoài localhost cần đặt JELLYDUB_API_KEY")
    origins = [value.strip() for value in os.environ.get("JELLYDUB_ALLOWED_ORIGINS", "").split(",") if value.strip()]
    if not local and public_mode and not origins:
        raise JellyDubError("Public backend cần JELLYDUB_ALLOWED_ORIGINS chứa website được phép kết nối")
    proxies = [value.strip() for value in os.environ.get("JELLYDUB_TRUSTED_PROXIES", "").split(",") if value.strip()]
    try:
        limits = PublicLimits(**{name: int(os.environ[f"JELLYDUB_PUBLIC_{name.upper()}"])
                                 for name in PublicLimits.__dataclass_fields__
                                 if f"JELLYDUB_PUBLIC_{name.upper()}" in os.environ})
    except ValueError as exc:
        raise JellyDubError("Giới hạn public phải là số nguyên dương") from exc
    try:
        max_active = max(1, int(os.environ.get("JELLYDUB_MAX_ACTIVE_JOBS", "5")))
    except ValueError as exc:
        raise JellyDubError("JELLYDUB_MAX_ACTIVE_JOBS phải là số nguyên dương") from exc
    server = create_server(host, port, data_dir=data_dir, max_upload_bytes=max_upload_mb * 1024**2,
                           retention_hours=retention_hours, config_path=config_path,
                           api_key=api_key, allowed_origins=origins, max_active_jobs=max_active,
                           public_mode=public_mode, public_limits=limits, trusted_proxies=proxies)
    actual = server.server_address[1]
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{display_host}:{actual}"
    print(f"JellyDub web: {url}")
    if not server.manager.health()["ffmpeg"]:
        print("Cảnh báo: chưa tìm thấy FFmpeg/ffprobe trong PATH", file=sys.stderr)
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.manager.shutdown()
