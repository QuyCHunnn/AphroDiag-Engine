import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from jellydub.config import Config
from jellydub.models import JellyDubError
from jellydub.web.settings import ProviderSettings
from jellydub.web.server import public_job_options
from test_web_server import web_server, _request
from test_public_web import public_server, session
from test_tts_voxcpm2 import assets


def admin(base, payload=None, token='secret', path='/api/admin/providers'):
    status, headers, body = _request(base+path, body=None if payload is None else json.dumps(payload).encode(),
                                    method='GET' if payload is None else 'POST',
                                    headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
    return status, json.loads(body)


def test_admin_requires_operator_not_public_session(public_server):
    base, server = public_server
    token = session(base)
    assert admin(base, token=token)[0] == 401
    assert admin(base, {'settings':{'translator':'gemini'}}, token=token)[0] == 401
    assert not server.manager.provider_settings.path.exists()


def test_admin_round_trip_redaction_persistence_and_validation(web_server):
    base, server = web_server
    assert admin(base,token='wrong')[0] == 401
    payload = {'settings': {'translator':'openai-compatible','translator_model':'company-agent',
                           'translator_base_url':'https://api.example.com/v1',
                           'asr_model':'large-v3-turbo','asr_backend':'openvino','asr_device':'gpu',
                           'asr_initial_prompt':'Dalot, Maguire, Martínez, Shaw'},
               'credentials': {'agent_api_key':'test-secret-only-backend'}}
    status, data = admin(base,payload)
    assert status == 200 and data['credentials']['agent_api_key']
    assert 'test-secret-only-backend' not in json.dumps(data)
    assert server.manager.defaults.asr_model == 'large-v3-turbo'
    store = server.manager.provider_settings
    assert store.path.stat().st_mode & 0o777 == 0o600
    restored = ProviderSettings(store.path, Config())
    assert restored.config().translator_model == 'company-agent'
    assert restored.environment()['JELLYDUB_AGENT_API_KEY'] == 'test-secret-only-backend'
    status, health = _request(base+'/api/health')[::2]
    assert status == 200 and b'test-secret-only-backend' not in health
    before = store.path.read_bytes()
    for settings in ({'asr_beam_size':0}, {'out_dir':'/tmp/evil'}, {'translator_base_url':'https://key@host/v1'},
                     {'asr_model':None}, {'asr_initial_prompt':'x'*4001}, {'asr_beam_size':True},
                     {'translator':'unsupported'}, {'asr_backend':'genai'}):
        assert admin(base,{'settings':settings})[0] == 400
        assert store.path.read_bytes() == before
    assert admin(base,{'credentials':{'agent_api_key':''}})[0] == 200
    assert restored.environment()['JELLYDUB_AGENT_API_KEY'] == 'test-secret-only-backend'
    assert admin(base,{'credentials':{'agent_api_key':None}})[0] == 200
    assert server.manager.provider_settings.environment()['JELLYDUB_AGENT_API_KEY'] == ''
    assert admin(base)[1]['credentials']['agent_api_key'] is False


def test_credential_snapshot_does_not_change_for_queued_job(tmp_path):
    from jellydub.web.server import JobManager
    from jellydub.web.access import PublicLimits
    manager=JobManager(tmp_path/'data',max_upload_bytes=1024,retention_hours=24,public_limits=PublicLimits())
    manager.provider_settings.save({'credentials':{'agent_api_key':'old-key'}})
    source=tmp_path/'video.mp4'; source.write_bytes(b'video')
    job=manager.submit(source,'video.mp4',{},owner='a'*32)
    manager.provider_settings.save({'credentials':{'agent_api_key':'new-key'}})
    assert job.secret_environment['JELLYDUB_AGENT_API_KEY']=='old-key'
    assert 'old-key' not in (job.directory/'request.json').read_text()
    assert 'old-key' not in json.dumps(job.public())
    assert 'old-key' not in repr(job)
    manager.shutdown()


def test_new_job_policy_contains_provider_model_and_asr_hints():
    config=Config(translator='openai-compatible',translator_model='company-model',
                  translator_base_url='https://example.com/v1',asr_initial_prompt='Names',asr_beam_size=8)
    options=public_job_options({'voice':'Mai Anh','mix':'voiceover'}, config)
    assert options['translator_model']=='company-model'
    assert options['translator_base_url']=='https://example.com/v1'
    assert options['asr_initial_prompt']=='Names' and options['asr_beam_size']==8


def test_admin_probe_runs_isolated_without_returning_credentials(web_server,monkeypatch):
    from jellydub.web import server as module
    base, server = web_server
    admin(base,{'settings':{'translator':'gemini'},'credentials':{'gemini_api_key':'secret-probe'}})
    def run(command,**kwargs):
        assert kwargs['env']['GEMINI_API_KEY']=='secret-probe'
        def communicate(value, timeout):
            assert 'secret-probe' not in value
            return json.dumps({'ok':True,'translation':'Manchester United đã thủng lưới 34 bàn.'}), ''
        return SimpleNamespace(returncode=0,communicate=communicate)
    monkeypatch.setattr(module.subprocess,'Popen',run)
    status, result=admin(base,{},path='/api/admin/providers/test')
    assert status==200 and result['ok']
    assert 'secret-probe' not in json.dumps(result)
    assert 'GEMINI_API_KEY' not in os.environ or os.environ['GEMINI_API_KEY']!='secret-probe'


def test_admin_disabled_without_operator_key(tmp_path):
    import threading
    from jellydub.web.server import create_server
    server=create_server('127.0.0.1',0,data_dir=tmp_path)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        assert admin(f'http://127.0.0.1:{server.server_address[1]}')[0]==503
    finally:
        server.shutdown();server.server_close();server.manager.shutdown();thread.join()


def test_admin_static_assets(web_server):
    base,_=web_server
    for path in ['/admin','/admin.html','/admin.css','/admin.js']:
        status,headers,body=_request(base+path)
        assert status==200 and len(body)>100
        assert "frame-ancestors 'none'" in headers['Content-Security-Policy']


def test_clear_gemini_masks_both_inherited_environment_keys(tmp_path, monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY','env-secret')
    monkeypatch.setenv('GOOGLE_API_KEY','alias-secret')
    store=ProviderSettings(tmp_path/'settings.json',Config())
    assert store.public()['credentials']['gemini_api_key']
    store.save({'credentials':{'gemini_api_key':None}})
    assert store.public()['credentials']['gemini_api_key'] is False
    assert store.environment()=={'GEMINI_API_KEY':'','GOOGLE_API_KEY':''}


def test_settings_reject_mismatched_accelerators(tmp_path):
    store=ProviderSettings(tmp_path/'settings.json',Config())
    for settings in [{'asr_backend':'faster-whisper','asr_device':'gpu'},
                     {'asr_backend':'openvino','asr_device':'cuda'}]:
        with pytest.raises(JellyDubError): store.save({'settings':settings})
    assert store.save({'settings': {'tts_device': 'gpu', 'translate_device': 'gpu'}})['settings']['tts_device'] == 'gpu'


def test_saved_policy_applies_to_local_uploads_too(web_server):
    from test_web_server import _upload
    base,server=web_server
    status,_=admin(base,{'settings':{'translator':'agy','translator_model':'host-model',
                                    'asr_model':'large-v3-turbo','asr_beam_size':8,
                                    'asr_initial_prompt':'Names from the video'}})
    assert status==200
    body,headers=_upload()
    headers['Authorization']='Bearer secret'
    status,_,raw=_request(base+'/api/jobs',method='POST',body=body,headers=headers)
    assert status==202
    job=server.manager.get(json.loads(raw)['job']['id'])
    assert job.options['translator']=='agy' and job.options['translator_model']=='host-model'
    assert job.options['asr_beam_size']==8 and job.options['asr_model']=='large-v3-turbo'
    assert job.options['asr_initial_prompt']=='Names from the video'


def test_voxcpm2_admin_switch_upload_snapshot_and_restore(web_server, assets):
    from jellydub.web.server import parse_options
    base, server = web_server
    payload = {'settings': {'tts': 'voxcpm2', 'tts_model': assets['model'],
                           'voxcpm2_binary': assets['binary'], 'tts_device': 'gpu',
                           'voxcpm2_timeout': 120, 'tts_style': 'Speak Vietnamese naturally.'}}
    status, data = admin(base, payload)
    assert status == 200 and data['tts']['provider'] == 'voxcpm2'
    assert server.manager.voices() == []
    health = server.manager.health()
    assert 'voxcpm2' in health['capabilities']['tts']
    assert assets['binary'] not in json.dumps(health)
    options = parse_options({'tts_model': '/untrusted', 'voxcpm2_binary': '/untrusted'}, server.manager.defaults)
    policy = public_job_options(options, server.manager.defaults)
    assert policy['voice'] is None and policy['tts_model'] == assets['model']
    assert policy['voxcpm2_binary'] == assets['binary'] and policy['voxcpm2_timeout'] == 120
    restored = ProviderSettings(server.manager.provider_settings.path, Config())
    assert restored.config().tts == 'voxcpm2'
    assert admin(base, {'settings': {'tts': 'vieneu', 'tts_model': None}})[0] == 200
    assert server.manager.defaults.tts == 'vieneu'
    assert policy['tts'] == 'voxcpm2'  # A queued job keeps its provider snapshot.


def test_voxcpm2_invalid_assets_do_not_replace_saved_settings(web_server, assets):
    base, server = web_server
    assert admin(base, {'settings': {'tts': 'vieneu'}})[0] == 200
    store = server.manager.provider_settings
    before = store.path.read_bytes()
    for changes in ({'tts': 'voxcpm2'},
                    {'tts': 'voxcpm2', 'tts_model': assets['model'], 'voxcpm2_binary': '/missing'},
                    {'tts': 'voxcpm2', 'tts_model': assets['model'], 'voxcpm2_binary': assets['binary'],
                     'voxcpm2_timeout': 0}):
        assert admin(base, {'settings': changes})[0] == 400
        assert store.path.read_bytes() == before


def test_public_users_choose_tts_per_video_with_operator_owned_models(public_server, assets):
    from test_web_server import _upload
    from test_public_web import auth
    base, server = public_server
    settings = {'tts': 'vieneu', 'tts_model': 'operator-vieneu-model',
                'voxcpm2_model': assets['model'], 'voxcpm2_binary': assets['binary']}
    assert admin(base, {'settings': settings}, token='operator-secret')[0] == 200
    jobs = []
    for provider in ('voxcpm2', 'vieneu'):
        token = session(base)
        body, headers = _upload()
        body = body.replace(b'\r\nedge\r\n', b'\r\n'+provider.encode()+b'\r\n')
        headers.update(auth(token))
        status, _, response = _request(base+'/api/jobs', method='POST', body=body, headers=headers)
        assert status == 202, response
        job = server.manager.get(json.loads(response)['job']['id'])
        assert job.options['tts'] == provider
        assert job.options['tts_model'] == (assets['model'] if provider == 'voxcpm2' else 'operator-vieneu-model')
        assert job.public()['settings']['tts'] == provider
        jobs.append(job)
    assert server.manager.defaults.tts == 'vieneu'
    assert jobs[0].options['tts'] == 'voxcpm2'


def test_unconfigured_voxcpm2_rejected_without_moving_upload(public_server, tmp_path):
    from jellydub.web.server import HTTPProblem
    base, server = public_server
    source = tmp_path/'untouched.mp4'; source.write_bytes(b'video')
    before = set(server.manager.jobs_dir.iterdir())
    with pytest.raises(HTTPProblem):
        server.manager.submit(source, 'untouched.mp4', {'tts': 'voxcpm2'})
    assert source.exists() and set(server.manager.jobs_dir.iterdir()) == before
