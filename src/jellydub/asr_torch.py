"""Whisper timestamps and language detection on PyTorch CUDA/ROCm, without CPU retry."""
import gc
from pathlib import Path

from .asr_cache import append_region_cues
from .asr_openvino import load_audio
from .models import JellyDubError


def transcribe(video, *, model_name, device, cache_dir, language, beam_size,
               initial_prompt, details, on_region, report):
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration, pipeline
    if device != "cuda" or not torch.cuda.is_available():
        raise JellyDubError("Torch ASR requires a working CUDA/ROCm GPU; CPU fallback disabled")
    name = model_name if "/" in model_name or Path(model_name).is_dir() else f"openai/whisper-{model_name}"
    model = recognizer = None
    try:
        processor = AutoProcessor.from_pretrained(name, cache_dir=str(cache_dir), trust_remote_code=False)
        model = WhisperForConditionalGeneration.from_pretrained(
            name, cache_dir=str(cache_dir), torch_dtype=torch.float16,
            attn_implementation="eager", trust_remote_code=False).to("cuda").eval()
        if str(model.device).split(":")[0] != "cuda":
            raise JellyDubError("Torch ASR did not load onto GPU")
        audio = load_audio(video)
        if language is None:
            features = processor(audio[:30 * 16000], sampling_rate=16000, return_tensors="pt").input_features
            with torch.inference_mode():
                lang_id = int(model.detect_language(input_features=features.to("cuda", dtype=torch.float16))[0])
            language = next((token[2:-2] for token, value in model.generation_config.lang_to_id.items()
                             if value == lang_id), "und")
        if language not in {"en", "vi"}:
            return [], language
        kwargs = {"language": language, "task": "transcribe", "num_beams": beam_size,
                  "no_repeat_ngram_size": 4}
        if initial_prompt:
            kwargs["prompt_ids"] = processor.get_prompt_ids(initial_prompt, return_tensors="pt").to("cuda")
        recognizer = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                              feature_extractor=processor.feature_extractor, device="cuda:0",
                              torch_dtype=torch.float16)
        # Native long-form Whisper preserves cross-window timing/context. No CPU VAD model.
        with torch.inference_mode():
            result = recognizer(audio, return_timestamps=True, generate_kwargs=kwargs)
        cues = []
        append_region_cues(cues, result.get("chunks"), 0, len(audio) / 16000, report)
        details["execution_devices"] = {"model": [str(model.device)]}
        details["torch_runtime"] = "rocm" if torch.version.hip else "cuda"
        if on_region:
            on_region(cues)
        return cues, language
    finally:
        recognizer = model = None
        gc.collect()
        torch.cuda.empty_cache()
