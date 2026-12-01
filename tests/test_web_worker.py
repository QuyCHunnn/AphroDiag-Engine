from __future__ import annotations

import json
from pathlib import Path
import pytest

from jellydub.models import JellyDubError
from jellydub.web import worker


@pytest.fixture(autouse=True)
def no_background_parent_watchdog(monkeypatch):
    # Unit tests run workers inside pytest; the real watchdog belongs to a
    # separate child process and must not outlive these protocol tests.
    monkeypatch.setattr(worker, "_watch_parent", lambda pid: None)


def _request(tmp_path: Path) -> Path:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "video": str(video),
        "out_dir": str(tmp_path / "output"),
        "cache_dir": str(tmp_path / "cache"),
        "config": None,
        "options": {"tts": "edge"},
        "events": str(tmp_path / "events.jsonl"),
    }))
    return request


def test_worker_emits_file_protocol_and_redacts_paths(tmp_path, monkeypatch):
    request = _request(tmp_path)

    def fake_auto(video, srt, config, report):
        report(f"Done: {tmp_path}/output/video.AI-Dub.vi.mkv")
        output = tmp_path / "output" / "video.AI-Dub.vi.mkv"
        output.parent.mkdir()
        output.write_bytes(b"result")
        return {"mkv": output}

    monkeypatch.setattr(worker.pipeline, "auto", fake_auto)
    assert worker.run(request) == 0
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events[0] == {"type": "progress", "message": "Done: <output>/video.AI-Dub.vi.mkv"}
    assert events[-1]["type"] == "result"
    assert events[-1]["outputs"]["mkv"].endswith("video.AI-Dub.vi.mkv")


def test_worker_returns_user_error_event(tmp_path, monkeypatch):
    request = _request(tmp_path)

    def fail(*args, **kwargs):
        raise JellyDubError("Video không có track tiếng Anh")

    monkeypatch.setattr(worker.pipeline, "auto", fail)
    assert worker.run(request) == 1
    event = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[-1])
    assert event == {"type": "error", "message": "Video không có track tiếng Anh"}


def test_worker_rejects_long_video_before_loading_models(tmp_path,monkeypatch):
    import jellydub.ffmpeg
    request=_request(tmp_path)
    data=json.loads(request.read_text())
    data['max_video_seconds']=300
    request.write_text(json.dumps(data))
    monkeypatch.setattr(jellydub.ffmpeg,'duration',lambda path:301)
    monkeypatch.setattr(worker.pipeline,'auto',lambda *a,**k:pytest.fail('long video must not load pipeline'))
    assert worker.run(request)==1
    event=json.loads((tmp_path/'events.jsonl').read_text().splitlines()[-1])
    assert '5 phút' in event['message']


def test_worker_accepts_long_video_without_duration_limit(tmp_path, monkeypatch):
    import jellydub.ffmpeg
    request = _request(tmp_path)
    data = json.loads(request.read_text())
    data['max_video_seconds'] = 0
    request.write_text(json.dumps(data))
    monkeypatch.setattr(jellydub.ffmpeg, 'duration', lambda path: 3600)
    called = []
    monkeypatch.setattr(worker.pipeline, 'auto', lambda *a, **k: called.append(True) or {})
    assert worker.run(request) == 0
    assert called == [True]


def test_public_worker_preserves_host_gpu_selection(tmp_path, monkeypatch):
    request = _request(tmp_path)
    data = json.loads(request.read_text())
    data['owner'] = 'a'*32
    data['options'].update(asr_backend='openvino', asr_device='gpu',
                           tts_device='cpu', translate_device='cpu')
    request.write_text(json.dumps(data))
    configs = []
    monkeypatch.setattr(worker.pipeline, 'auto', lambda v, s, config, **kw: configs.append(config) or {})
    assert worker.run(request) == 0
    assert configs[0].asr_backend == 'openvino'
    assert configs[0].asr_device == 'gpu'


def test_worker_can_clear_admin_model_from_toml(tmp_path, monkeypatch):
    request=_request(tmp_path)
    config=tmp_path/'config.toml'
    config.write_text('[jellydub]\ntranslator="agy"\ntranslator_model="old-model"\n')
    data=json.loads(request.read_text())
    data['config']=str(config)
    data['options']['translator_model']=None
    data['options']['asr_initial_prompt']='Dalot, Maguire'
    request.write_text(json.dumps(data))
    def auto(video, srt, settings, report):
        assert settings.translator_model is None
        assert settings.asr_initial_prompt=='Dalot, Maguire'
        return {}
    monkeypatch.setattr(worker.pipeline,'auto',auto)
    assert worker.run(request)==0
