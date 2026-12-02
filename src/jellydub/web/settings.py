"""Operator-only persistent defaults. Secrets never enter job configuration or public responses."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import threading

from ..config import Config
from ..models import JellyDubError

FIELDS = ("asr_model", "asr_backend", "asr_device", "asr_beam_size", "asr_initial_prompt",
          "translator", "translator_model", "translator_base_url", "translate_device", "tts", "tts_model", "tts_device",
          "voxcpm2_binary", "voxcpm2_model", "voxcpm2_timeout", "tts_style")
SECRETS = {"gemini_api_key": "GEMINI_API_KEY", "agent_api_key": "JELLYDUB_AGENT_API_KEY"}


def tts_config(defaults, provider):
    """Select only the provider; all model/runtime settings remain operator-owned."""
    model = defaults.tts_model if defaults.tts != "voxcpm2" or defaults.voxcpm2_model else None
    if provider == "voxcpm2":
        model = defaults.voxcpm2_model or (defaults.tts_model if defaults.tts == provider else None)
    config = replace(defaults, tts=provider, tts_model=model,
                     voice=None if provider == "voxcpm2" else defaults.voice,
                     speaker_voices={} if provider == "voxcpm2" else defaults.speaker_voices)
    config.validate()
    if provider == "voxcpm2":
        from ..tts.voxcpm2 import VoxCPM2TTS
        from ..tts.base import TTSError
        try:
            VoxCPM2TTS(model=model, binary=config.voxcpm2_binary,
                       device=config.tts_device or config.device, timeout=config.voxcpm2_timeout)
        except TTSError as exc:
            raise JellyDubError(str(exc)) from exc
    return config


class ProviderSettings:
    def __init__(self, path: Path, baseline: Config):
        self.path, self.baseline = path, baseline
        self.lock = threading.RLock()
        self.values, self.secrets = {}, {}
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.values = saved["settings"]
            self.secrets = saved["secrets"]
            if self.values.get("tts") == "voxcpm2" and not self.values.get("voxcpm2_model"):
                self.values["voxcpm2_model"] = self.values.get("tts_model")
                self.values["tts_model"] = None
            self._validate({"settings": self.values})
            if set(self.secrets) - set(SECRETS):
                raise JellyDubError("Unknown provider credential in settings file")

    def config(self):
        with self.lock:
            config = replace(self.baseline, **self.values)
            config.validate()
            return config

    def environment(self):
        with self.lock:
            result = {env: self.secrets[name] for name, env in SECRETS.items() if name in self.secrets}
            if "gemini_api_key" in self.secrets:
                result["GOOGLE_API_KEY"] = ""  # Explicit clear must also mask the inherited alias.
            return result

    def public(self):
        with self.lock:
            config = self.config()
            return {"settings": {name: getattr(config, name) for name in FIELDS},
                    "credentials": {name: bool(self.secrets.get(name, os.environ.get(env) or (os.environ.get("GOOGLE_API_KEY") if name == "gemini_api_key" else None)))
                                    for name, env in SECRETS.items()},
                    "tts": {"provider": config.tts, "model": (config.voxcpm2_model or config.tts_model) if config.tts == "voxcpm2" else config.tts_model},
                    "protocol": "openai-compatible chat/completions; company API not verified"}

    def _validate(self, payload):
        if not isinstance(payload, dict) or set(payload) - {"settings", "credentials"}:
            raise JellyDubError("Invalid settings document")
        changes = payload.get("settings", {})
        credentials = payload.get("credentials", {})
        if (not isinstance(changes, dict) or set(changes) - set(FIELDS)
                or not isinstance(credentials, dict) or set(credentials) - set(SECRETS)):
            raise JellyDubError("Unknown provider setting or credential")
        values = {**self.values, **changes}
        config = replace(self.baseline, **values)
        config.validate()
        if config.tts == "voxcpm2" or config.voxcpm2_model:
            tts_config(config, "voxcpm2")
        if config.asr_backend == "genai" or config.asr_beam_size > 20:
            raise JellyDubError("Use auto, openvino, faster-whisper or transformers; beam size must be 1–20")
        if config.translator == "openai-compatible" and (not config.translator_base_url or not config.translator_model):
            raise JellyDubError("OpenAI-compatible provider requires a base URL and model")
        if ((config.asr_backend == "openvino" and config.asr_device == "cuda")
                or (config.asr_backend in {"faster-whisper", "transformers"} and config.asr_device == "gpu")):
            raise JellyDubError("Use OpenVINO / Intel GPU or faster-whisper / NVIDIA CUDA")
        for value in credentials.values():
            if value is not None and (not isinstance(value, str) or len(value) > 8192
                                      or any(ord(c) < 32 or ord(c) > 126 for c in value)):
                raise JellyDubError("Invalid API key; use printable ASCII without line breaks")
        return values, credentials

    def save(self, payload):
        with self.lock:
            values, credentials = self._validate(payload)
            secrets = dict(self.secrets)
            for name, value in credentials.items():
                if value is None:  # Explicit deletion also overrides an inherited environment key.
                    secrets[name] = ""
                elif value:
                    secrets[name] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".provider-", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump({"settings": values, "secrets": secrets}, stream, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
            finally:
                Path(temporary).unlink(missing_ok=True)
            self.values, self.secrets = values, secrets
            return self.public()
