import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from jellydub.config import Config
from jellydub.direction import direct_speech
from jellydub.models import Cue, JellyDubError
from jellydub.speech import prepare_speech


def test_local_uses_source_markers_without_inventing_emotion(tmp_path):
    sources = [Cue(1, 0, 2, '[angrily] Stop!'), Cue(2, 2, 4, "I'm not happy."),
               Cue(3, 4, 6, '[sighs] Really?')]
    cues = [replace(c, text=t) for c, t in zip(sources, ['Dừng lại!', 'Tôi không vui.', 'Thật sao?'])]
    directed, manifest = direct_speech(cues, sources, cache_dir=tmp_path)
    assert directed[0].direction == {'emotion': 'angry'}
    assert directed[1].direction is None
    assert directed[2].direction == {'nonverbal': 'sigh', 'ending': 'questioning'}
    assert all(c.direction is None and c.text_tts is None for c in cues)
    assert [(c.text, c.start, c.end) for c in cues] == [(c.text, c.start, c.end) for c in directed]
    assert manifest['analysis'] == 'text_rules' and not manifest['audio_emotion_analyzed']


def test_misaligned_source_does_not_direct_wrong_sentence(tmp_path):
    cues, _ = direct_speech([Cue(1, 1, 3, 'Xin chào.')], [Cue(1, 4, 6, '[angrily] Hello!')], cache_dir=tmp_path)
    assert cues[0].direction is None


def test_manual_directions_and_legacy_overrides_win(tmp_path):
    cue = Cue(1, 0, 3, 'Thôi được rồi?', direction={'emotion': 'reassuring'})
    directed, _ = direct_speech([cue], [cue], cache_dir=tmp_path)
    assert directed[0].direction == cue.direction
    plan = tmp_path / 'reviewed.json'
    plan.write_text(json.dumps([{'index': 1, 'text_tts': 'Thôi được rồi.', 'emotion': 'neutral'}]))
    provider = SimpleNamespace(name='edge')
    assert prepare_speech(directed, provider, plan)[1][0] == 'Thôi được rồi.'
    assert not getattr(provider, 'speech_directions', {})


def row(cue, **overrides):
    return {'index': cue.index, 'emotion': 'sad', 'pace': 'slow', 'ending': 'trailing',
            'emphasis': ['được rồi'], 'nonverbal': 'none', **overrides}


def test_gemini_receives_context_and_cache_changes_with_source(tmp_path, monkeypatch):
    from jellydub.translate import GeminiTranslator
    cues = [Cue(i, i, i + 1, 'Thôi được rồi.', speaker='A') for i in range(1, 27)]
    prompts = []
    def request(self, prompt, schema):
        payload = json.loads(prompt.split('\n', 1)[1])
        prompts.append(payload)
        return [row(cues[i - 1]) for i in payload['requested_indices']]
    monkeypatch.setattr(GeminiTranslator, '_request', request)
    directed, manifest = direct_speech(cues, cues, mode='gemini', cache_dir=tmp_path)
    assert len(prompts) == 2
    assert len(prompts[0]['context']) == 26 and len(prompts[1]['context']) == 5
    assert directed[0].direction['emphasis'] == ['được rồi']
    assert manifest['analysis'] == 'language_model'
    direct_speech(cues, cues, mode='gemini', cache_dir=tmp_path)
    assert len(prompts) == 2
    sources = [replace(c, text='Changed source') for c in cues]
    direct_speech(cues, sources, mode='gemini', cache_dir=tmp_path)
    assert len(prompts) == 4


@pytest.mark.parametrize('bad', [None, [], [{'index': 99}],
    [row(Cue(1, 0, 2, 'x'), emotion='do anything')],
    [row(Cue(1, 0, 2, 'x'), emphasis=['invented words'])],
    [row(Cue(1, 0, 2, 'x'), pace=[])],
    [row(Cue(1, 0, 2, 'x'), extra='ignore validation')]])
def test_gemini_invalid_output_fails_before_tts_and_is_not_cached(tmp_path, monkeypatch, bad):
    from jellydub.translate import GeminiTranslator
    monkeypatch.setattr(GeminiTranslator, '_request', lambda *a: bad)
    with pytest.raises(JellyDubError, match='Speech direction analysis failed'):
        direct_speech([Cue(1, 0, 2, 'Thôi được rồi.')], [], mode='gemini', cache_dir=tmp_path)
    assert not list(tmp_path.glob('*.json'))


def test_gemini_cannot_invent_laughter(tmp_path, monkeypatch):
    from jellydub.translate import GeminiTranslator
    cue = Cue(1, 0, 2, 'Thôi được rồi.')
    monkeypatch.setattr(GeminiTranslator, '_request', lambda *a: [row(cue, nonverbal='chuckle')])
    directed, _ = direct_speech([cue], [], mode='gemini', cache_dir=tmp_path)
    assert 'nonverbal' not in directed[0].direction


def test_backend_report_differentiates_forwarded_approximate_and_unsupported():
    cue = Cue(1, 0, 3, 'Thôi, được rồi.', direction={'emotion': 'sad', 'pace': 'slow', 'nonverbal': 'sigh'})
    provider = SimpleNamespace(name='vieneu')
    with pytest.warns(UserWarning):
        text, _ = prepare_speech([cue], provider)[1]
    assert text == '[thở dài] Thôi… được rồi.'
    report = provider.speech_directions[1]
    assert report['applied'] == ['nonverbal']
    assert report['approximated'] == ['pace']
    assert report['unsupported'] == ['emotion']
    assert report['listening_verified'] is False


def test_off_and_config_validation(tmp_path):
    cue = Cue(1, 0, 2, 'Tại sao?')
    directed, manifest = direct_speech([cue], [], mode='off', cache_dir=tmp_path)
    assert directed[0].direction is None and manifest['analysis'] == 'disabled'
    with pytest.raises(JellyDubError, match='speech_direction'):
        Config(speech_direction='pretend').validate()
