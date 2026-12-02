"""GPU deployment policy: explicit vendor runtimes, no CPU inference fallback."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

from .models import JellyDubError


def validate_policy(config):
    for stage in ("asr_device", "tts_device", "translate_device"):
        if getattr(config, stage) == "cpu":
            raise JellyDubError(f"GPU required: {stage}=cpu is forbidden")
    if config.video_encoder == "libx264":
        raise JellyDubError("GPU required: select auto, h264_nvenc or h264_vaapi")
    if config.tts not in {"vieneu", "voxcpm2"} or config.tts_precision != "fp32" or config.reference:
        raise JellyDubError("GPU deployment requires VieNeu or VoxCPM2 fp32; reference cloning is not GPU verified")
    if config.mix == "replace":
        raise JellyDubError("GPU deployment does not support CPU background separation")
    if config.gpu_vendor != "auto":
        device = "gpu" if config.gpu_vendor == "intel" else "cuda"
        backend = {"intel": "openvino", "nvidia": "faster-whisper", "amd": "transformers"}[config.gpu_vendor]
        for stage in ("asr_device", "tts_device", "translate_device"):
            if getattr(config, stage) not in {None, "auto", device}:
                raise JellyDubError(f"GPU required: {stage} must be {device} for {config.gpu_vendor}")
        if config.asr_backend not in {"auto", backend}:
            raise JellyDubError(f"GPU required: {config.gpu_vendor} ASR needs {backend}")
        encoder = "h264_nvenc" if config.gpu_vendor == "nvidia" else "h264_vaapi"
        if config.video_encoder not in {"auto", encoder}:
            raise JellyDubError(f"GPU required: {config.gpu_vendor} video needs {encoder}")


def probe():
    """Isolate native libraries from the API's threads. Fail closed on probe errors."""
    code = "from jellydub.gpu import native_probe; import json; print(json.dumps(native_probe()))"
    try:
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90)
        if result.returncode:
            raise JellyDubError("GPU runtime probe failed; check container driver/runtime")
        return json.loads(result.stdout.splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
        raise JellyDubError(f"GPU runtime probe failed: {exc}") from exc


def native_probe():
    result = {"nvidia": False, "amd": False, "intel": False}
    try:
        import torch
        if torch.cuda.is_available():
            vendor = "amd" if torch.version.hip else "nvidia"
            # Device allocation and an actual operation, not just driver presence.
            value = torch.ones(4, device="cuda") * 2
            torch.cuda.synchronize()
            if value.sum().item() != 8:
                raise RuntimeError("GPU tensor verification failed")
            result[vendor] = True
            result["torch_device"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        result["torch_error"] = str(exc)
    try:
        import numpy as np
        import openvino as ov
        core = ov.Core()
        if any(d.startswith("GPU") for d in core.available_devices):
            node = ov.opset13.parameter([4], np.float32)
            compiled = core.compile_model(ov.Model([ov.opset13.add(node, node)], [node]), "GPU")
            value = compiled([np.ones(4, np.float32)])[0]
            execution = list(compiled.get_property("EXECUTION_DEVICES"))
            result["intel"] = bool(execution) and all(d.startswith("GPU") for d in execution) and bool(np.all(value == 2))
            result["openvino_devices"] = execution
    except Exception as exc:
        result["openvino_error"] = str(exc)
    return result


def resolve_config(config):
    hardware = probe()
    requested = os.environ.get("JELLYDUB_GPU_VENDOR", config.gpu_vendor)
    if requested not in {"auto", "nvidia", "intel", "amd"}:
        raise JellyDubError("Invalid JELLYDUB_GPU_VENDOR")
    available = [vendor for vendor in ("nvidia", "amd", "intel") if hardware.get(vendor)]
    vendor = available[0] if requested == "auto" and available else requested
    if vendor not in available:
        raise JellyDubError(f"GPU required: no working {requested} GPU runtime. CPU fallback disabled.")
    # Reject explicit mismatches before resolving auto fields.
    config = replace(config, gpu_vendor=vendor)
    config.validate()
    device = "gpu" if vendor == "intel" else "cuda"
    backend = {"intel": "openvino", "nvidia": "faster-whisper", "amd": "transformers"}[vendor]
    return replace(config, asr_backend=backend, asr_device=device, tts_device=device,
                   translate_device=device, video_encoder="h264_nvenc" if vendor == "nvidia" else "h264_vaapi")


def prepare_config(config):
    if config.gpu_required and (config.gpu_vendor == "auto" or config.asr_backend == "auto"
            or config.video_encoder == "auto" or any(getattr(config, name) in {None, "auto"}
            for name in ("asr_device", "tts_device", "translate_device"))):
        config = resolve_config(config)
    config.validate()
    return config


def check_encoder(encoder):
    from .ffmpeg import run_ffmpeg
    device = os.environ.get("JELLYDUB_VAAPI_DEVICE", "/dev/dri/renderD128")
    args = ["-vaapi_device", device] if encoder == "h264_vaapi" else []
    args += ["-f", "lavfi", "-i", "color=s=128x128:r=1:d=1"]
    if encoder == "h264_vaapi":
        args += ["-vf", "format=nv12,hwupload"]
    run_ffmpeg([*args, "-c:v", encoder, "-frames:v", "1", "-f", "null", "-"])


def main():
    from .config import load_config
    try:
        config_path = Path(os.environ.get("JELLYDUB_CONFIG", "/app/deploy/gpu.toml"))
        config = load_config(config_path)
        if not config.gpu_required:
            raise JellyDubError("GPU entrypoint requires gpu_required=true")
        if config.mp4:
            check_encoder(config.video_encoder)
        print(json.dumps({"gpu_vendor": config.gpu_vendor, "asr": config.asr_backend,
                          "tts_device": config.tts_device, "video_encoder": config.video_encoder,
                          "cpu_fallback": False}), flush=True)
        if "--check" in sys.argv:
            return
        os.execvp("jellydub", ["jellydub", "web", "--public", "--host", "0.0.0.0", "--port", "8770",
                              "--data-dir", "/var/lib/jellydub/data", "--config", str(config_path)])
    except JellyDubError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
