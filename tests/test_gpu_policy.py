from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from jellydub import gpu, transcribe
from jellydub.config import Config, load_config
from jellydub.export import export_mp4
from jellydub.models import JellyDubError
from jellydub.tts.base import TTSError
from jellydub.tts.vieneu import VieNeuTTS
from jellydub.web.settings import ProviderSettings


def strict(**kwargs):
    return Config(gpu_required=True, video_encoder="auto", **kwargs)


@pytest.mark.parametrize('vendor,backend,device,encoder', [
    ('nvidia', 'faster-whisper', 'cuda', 'h264_nvenc'),
    ('intel', 'openvino', 'gpu', 'h264_vaapi'),
    ('amd', 'transformers', 'cuda', 'h264_vaapi'),
])
def test_auto_selects_vendor_without_cpu_paths(monkeypatch, tmp_path, vendor, backend, device, encoder):
    monkeypatch.delenv('JELLYDUB_GPU_VENDOR', raising=False)
    monkeypatch.setattr(gpu, 'probe', lambda: {vendor: True})
    path = tmp_path/'config.toml'
    path.write_text('[jellydub]\ngpu_required=true\nvideo_encoder="auto"\n')
    config = load_config(path)
    assert (config.gpu_vendor, config.asr_backend, config.video_encoder) == (vendor, backend, encoder)
    assert config.asr_device == config.tts_device == config.translate_device == device
    store = ProviderSettings(tmp_path/'settings.json', config)
    for field in ('asr_device', 'tts_device', 'translate_device'):
        with pytest.raises(JellyDubError, match='GPU required'):
            store.save({'settings': {field: 'cpu'}})
    with pytest.raises(JellyDubError):
        store.save({'settings': {'tts': 'edge'}})
    assert not store.path.exists()


def test_no_device_and_wrong_vendor_fail_closed(monkeypatch):
    monkeypatch.setattr(gpu, 'probe', lambda: {})
    with pytest.raises(JellyDubError, match='CPU fallback disabled'):
        gpu.prepare_config(strict())
    monkeypatch.setattr(gpu, 'probe', lambda: {'intel': True})
    monkeypatch.setenv('JELLYDUB_GPU_VENDOR', 'nvidia')
    with pytest.raises(JellyDubError, match='no working nvidia'):
        gpu.prepare_config(strict())
    monkeypatch.setenv('JELLYDUB_GPU_VENDOR', 'cpu')
    with pytest.raises(JellyDubError, match='Invalid'):
        gpu.prepare_config(strict())


@pytest.mark.parametrize('vendor,device,backend', [('intel', 'gpu', 'openvino'),
                                                 ('nvidia', 'cuda', 'faster-whisper'),
                                                 ('amd', 'cuda', 'transformers')])
def test_strict_voxcpm2_uses_native_vendor_backend(vendor, device, backend):
    from jellydub.pipeline import tts_options
    config = Config(gpu_required=True, tts='voxcpm2', gpu_vendor=vendor, asr_backend=backend,
                    asr_device=device, tts_device=device, translate_device=device,
                    video_encoder='h264_nvenc' if vendor == 'nvidia' else 'h264_vaapi')
    config.validate()
    options = tts_options(config)
    assert options['gpu_vendor'] == vendor
    assert options['device'] == ('gpu' if vendor == 'amd' else device)


@pytest.mark.parametrize('options', [
    {'tts_device': 'cpu'}, {'asr_device': 'cpu'}, {'translate_device': 'cpu'},
    {'tts_precision': 'int8'}, {'reference': ['voice.wav']}, {'mix': 'replace'},
    {'gpu_vendor': 'nvidia', 'asr_backend': 'openvino'},
    {'gpu_vendor': 'intel', 'tts_device': 'cuda'},
    {'gpu_vendor': 'amd', 'asr_backend': 'faster-whisper'},
])
def test_policy_rejects_cpu_and_mismatched_runtimes(options):
    with pytest.raises(JellyDubError):
        strict(**options).validate()


def test_probe_timeout_never_looks_like_a_usable_gpu(monkeypatch):
    import subprocess
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired('probe', 90)
    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.raises(JellyDubError, match='probe failed'):
        gpu.probe()


def test_amd_asr_runtime_failure_is_not_retried_on_cpu(monkeypatch, tmp_path):
    import jellydub.asr_torch as module
    calls = []
    def fail(*args, **kwargs):
        calls.append(kwargs['device'])
        raise RuntimeError('ROCm failure')
    monkeypatch.setattr(module, 'transcribe', fail)
    with pytest.raises(JellyDubError, match='ROCm failure'):
        transcribe.transcribe_video(Path('video.mp4'), model_name='small', device='cuda',
                                    backend='transformers', cache_dir=tmp_path)
    assert calls == ['cuda']


@pytest.mark.parametrize('encoder', ['h264_nvenc', 'h264_vaapi'])
def test_gpu_export_failure_preserves_output_and_never_retries_cpu(tmp_path, monkeypatch, encoder):
    import jellydub.export as module
    calls = []
    output = tmp_path/'result.mp4'
    output.write_bytes(b'previous')
    def fail(args):
        calls.append(args)
        Path(args[-1]).write_bytes(b'partial')
        raise JellyDubError('GPU encoder unavailable')
    monkeypatch.setattr(module, 'run_ffmpeg', fail)
    with pytest.raises(JellyDubError, match='GPU encoder unavailable'):
        export_mp4(tmp_path/'video.mp4', tmp_path/'dub.wav', tmp_path/'vi.srt', output, encoder=encoder)
    assert len(calls) == 1 and encoder in calls[0] and 'libx264' not in calls[0]
    assert ('hwupload' in calls[0][calls[0].index('-vf') + 1]) == (encoder == 'h264_vaapi')
    assert output.read_bytes() == b'previous'
    assert not list(tmp_path.glob('*.part.*'))


def test_intel_tts_installs_all_graphs_and_codec_on_gpu(monkeypatch, tmp_path):
    import jellydub.tts.openvino_session as bridge
    calls = []
    def session(source, device, cache):
        calls.append((source, device, cache))
        return SimpleNamespace(execution_devices=['GPU.0'])
    monkeypatch.setattr(bridge, 'OpenVINOSession', session)
    names = ('sess_pre', 'sess_dec', 'sess_ac', 'sess_codec_dec')
    for name in names:
        (tmp_path/(name+'.onnx')).write_bytes(b'graph')
    engine = SimpleNamespace(**{name: SimpleNamespace(_model_path=str(tmp_path/(name+'.onnx'))) for name in names})
    model = SimpleNamespace(engine=engine)
    tts = VieNeuTTS(device='gpu', cache_dir=tmp_path/'cache')
    tts._install_openvino(model)
    assert len(calls) == 4 and all(device == 'GPU' for _, device, _ in calls)
    assert set(tts.execution['execution_devices']) == set(names)
    assert engine.sess_codec_step is None


def test_vieneu_cuda_rejects_cpu_codec():
    def component(device):
        return SimpleNamespace(parameters=lambda: [SimpleNamespace(device=device)])
    model = SimpleNamespace(backend='pytorch', engine=SimpleNamespace(
        device='cuda:0', model=component('cuda:0'), audio_tokenizer=component('cpu')))
    with pytest.raises(TTSError, match='non-GPU'):
        VieNeuTTS(device='cuda')._verify_torch_gpu(model)


def test_intel_tts_preserves_hf_snapshot_parent_for_external_weights(monkeypatch, tmp_path):
    import jellydub.tts.openvino_session as bridge
    blobs = tmp_path/'blobs'; blobs.mkdir()
    snapshot = tmp_path/'snapshot'; snapshot.mkdir()
    weights = blobs/'weight-digest'; weights.write_bytes(b'weights')
    (snapshot/'weights.data').symlink_to(weights)
    names = ('sess_pre', 'sess_dec', 'sess_ac', 'sess_codec_dec')
    for name in names:
        graph = blobs/name; graph.write_bytes(b'graph')
        (snapshot/(name+'.onnx')).symlink_to(graph)
    def session(source, device, cache):
        assert source.parent == snapshot
        assert (source.parent/'weights.data').read_bytes() == b'weights'
        return SimpleNamespace(execution_devices=['GPU.0'])
    monkeypatch.setattr(bridge, 'OpenVINOSession', session)
    engine = SimpleNamespace(**{name: SimpleNamespace(_model_path=str(snapshot/(name+'.onnx'))) for name in names})
    VieNeuTTS(device='gpu', cache_dir=tmp_path/'cache')._install_openvino(SimpleNamespace(engine=engine))


def test_torch_asr_language_detection_and_timestamps(monkeypatch, tmp_path):
    import jellydub.asr_torch as module
    features = SimpleNamespace(to=lambda *args, **kw: 'gpu-features')
    processor = SimpleNamespace(tokenizer=object(), feature_extractor=object())
    class Processor:
        tokenizer = processor.tokenizer
        feature_extractor = processor.feature_extractor
        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_features=features)
        def get_prompt_ids(self, *args, **kwargs):
            return features
    class Model:
        device = 'cuda:0'
        generation_config = SimpleNamespace(lang_to_id={'<|en|>': 12})
        def to(self, device): return self
        def eval(self): return self
        def detect_language(self, **kwargs):
            assert kwargs['input_features'] == 'gpu-features'
            return [12]
    calls = []
    def pipeline(*args, **kwargs):
        assert kwargs['device'] == 'cuda:0'
        def recognize(audio, **kw):
            calls.append(kw)
            return {'chunks': [{'text': 'Hello', 'timestamp': (0, 1)}]}
        return recognize
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None),
                            float16='float16', version=SimpleNamespace(hip='7.2'), inference_mode=nullcontext)
    transformers = SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: Processor()),
                                   WhisperForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **kw: Model()),
                                   pipeline=pipeline)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    monkeypatch.setattr(module, 'load_audio', lambda _: [0.] * 16000)
    details = {}
    cues, language = module.transcribe(tmp_path/'video.mp4', model_name='small', device='cuda',
                                      cache_dir=tmp_path, language=None, beam_size=5, initial_prompt='Names',
                                      details=details, on_region=None, report=lambda _: None)
    assert language == 'en' and cues[0].text == 'Hello'
    assert calls[0]['generate_kwargs']['num_beams'] == 5
    assert details['torch_runtime'] == 'rocm'
