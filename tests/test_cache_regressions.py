"""Cache concurrency and VieNeu compatibility regressions."""
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
from types import SimpleNamespace

import pytest

from jellydub.cache import atomic_write_bytes, cache_key
from jellydub.models import Cue
from jellydub.tts.vieneu import VieNeuTTS
from jellydub.tts.synthesize import synthesize_cues
from jellydub.ffmpeg import run_ffmpeg


def test_atomic_parallel_writers_use_distinct_temporary_files(tmp_path, monkeypatch):
    import jellydub.cache as cache
    original = cache.os.replace
    barrier = threading.Barrier(2)
    sources = []
    def replace_file(source, target):
        sources.append(source)
        barrier.wait(timeout=5)
        original(source, target)
    monkeypatch.setattr(cache.os, 'replace', replace_file)
    target = tmp_path/'cache.json'
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda data: atomic_write_bytes(target, data), [b'first'*1000, b'second'*1000]))
    assert len(set(sources)) == 2
    assert target.read_bytes() in [b'first'*1000, b'second'*1000]
    assert list(tmp_path.iterdir()) == [target]



def test_default_vieneu_threads_not_forwarded_to_sdk(monkeypatch):
    calls = []
    def sdk(mode, device):
        calls.append((mode, device))
        return SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'vieneu', SimpleNamespace(Vieneu=sdk))
    VieNeuTTS()._load()
    assert calls == [('v3turbo', 'cpu')]



def test_legacy_import_does_not_write_metadata_to_old_cache(tmp_path, monkeypatch):
    provider = VieNeuTTS()
    cue = Cue(1, 0, 1, 'Hello.')
    old = tmp_path/'old'/'tts'
    old.mkdir(parents=True)
    source = old/(cache_key(provider.cache_id(), cue.text, cue.speaker)+'.wav')
    run_ffmpeg(['-f', 'lavfi', '-i', 'sine=duration=0.2', '-ar', '48000', '-ac', '1', str(source)])
    monkeypatch.setattr(provider, 'synthesize', lambda *a, **kw: pytest.fail('expected import'))
    result, failures = synthesize_cues([cue], provider, tmp_path/'tts')
    assert result and not failures
    assert not source.with_suffix('.json').exists()
    assert result[0].path.with_suffix('.json').exists()
