"""Isolated pipeline worker. Protocol events are JSON lines in a file."""
from __future__ import annotations

import json
from dataclasses import replace
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from ..config import load_config
from ..models import JellyDubError
from .. import pipeline
from ..tts.base import TTSError


def _redact(message: str, paths: dict[str, str]) -> str:
    for value, label in sorted(paths.items(), key=lambda item: len(item[0]), reverse=True):
        if value:
            message = message.replace(value, label)
    return message


def _watch_parent(parent_pid: int) -> None:
    """Do not leave an orphaned pipeline writing files after a server crash."""
    handle = None
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel32.WaitForSingleObject.restype = ctypes.c_ulong
        handle = kernel32.OpenProcess(0x00100000, False, parent_pid)  # PROCESS_SYNCHRONIZE
    while True:
        time.sleep(1)
        if os.name == "nt":
            if not handle or ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 0:
                break
        elif os.getppid() != parent_pid:
            break
    if os.name != "nt":
        try:
            os.killpg(os.getpid(), 15)
        except OSError:
            pass
    else:
        subprocess.run(["taskkill", "/PID", str(os.getpid()), "/T", "/F"],
                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    os._exit(2)


def run(request_path: Path) -> int:
    parent_pid = int(os.environ.get("JELLYDUB_PARENT_PID", os.getppid()))
    threading.Thread(target=_watch_parent, args=(parent_pid,), daemon=True).start()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    events_path = Path(request["events"])
    video = Path(request["video"])
    out_dir = Path(request["out_dir"])
    cache_dir = Path(request["cache_dir"])
    paths = {
        str(out_dir): "<output>",
        str(cache_dir): "<cache>",
        str(video): video.name,
        str(Path.home()): "~",
    }

    def emit(event: dict) -> None:
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def report(message: str) -> None:
        emit({"type": "progress", "message": _redact(message, paths)})

    try:
        if request.get("max_video_seconds"):
            from ..ffmpeg import duration
            length = duration(video)
            if not math.isfinite(length) or length <= 0:
                raise JellyDubError("Không đọc được thời lượng video. Hãy chọn video khác.")
            if length > request["max_video_seconds"]:
                raise JellyDubError(f"Video dài hơn giới hạn {request['max_video_seconds'] // 60} phút.")
        options = dict(request["options"])
        settings = load_config(
            Path(request["config"]) if request.get("config") else None,
            out_dir=out_dir,
            cache_dir=cache_dir,
            model_cache_dir=Path(request["model_cache_dir"]) if request.get("model_cache_dir") else None,
            **options,
        )
        # CLI None means "no override"; persisted admin settings can explicitly clear a model/URL.
        settings = replace(settings, **{key: value for key, value in options.items() if value is None})
        settings.validate()
        outputs = pipeline.auto(video, None, settings, report=report)
        emit({
            "type": "result",
            "outputs": {key: str(path) for key, path in outputs.items()},
        })
        return 0
    except (JellyDubError, TTSError, OSError, ValueError) as exc:
        emit({"type": "error", "message": _redact(str(exc), paths)})
        return 1
    except Exception as exc:  # keep traces in worker.log without exposing them to users
        emit({"type": "error", "message": "JellyDub chưa hoàn tất. Hãy thử lại; nếu vẫn lỗi, gửi nhật ký cho người hỗ trợ."})
        if sys.stderr is not None:
            print(f"Unexpected pipeline error: {exc!r}", file=sys.stderr)
        return 1


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "--web-worker":
        raise SystemExit("Usage: JellyDub --web-worker REQUEST.json")
    raise SystemExit(run(Path(sys.argv[2])))


if __name__ == "__main__":
    main()
