from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import secrets
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from jellydub.web import access, server as web
from jellydub.web.access import PublicAccess, PublicLimits, LimitExceeded
from test_web_server import _request, _upload

ORIGIN = 'https://public-ui.invalid'
VOICES = [{'id':'Hải Đăng','name':'Hải Đăng','gender':'male'},
          {'id':'Mai Anh','name':'Mai Anh','gender':'female'}]


@pytest.fixture
def public_server(tmp_path, monkeypatch):
    monkeypatch.setattr(web, 'voice_catalog', lambda: VOICES)
    original_health = web.JobManager.health
    def health(manager):
        return {**original_health(manager), 'ready': True}
    monkeypatch.setattr(web.JobManager, 'health', health)
    def run(manager, job):
        output = job.directory / 'output'
        output.mkdir(exist_ok=True)
        file = output / 'result.mkv'
        file.write_bytes(b'private-video-result')
        (job.directory/'events.jsonl').write_text(json.dumps({'type':'result','outputs':{'mkv':str(file)}})+'\n')
        manager._collect_outputs(job, {'mkv':str(file)})
        manager._finish(job, 'completed', 'Hoàn tất', percent=100, stage='completed')
    monkeypatch.setattr(web.JobManager, '_run', run)
    server = web.create_server('127.0.0.1', 0, data_dir=tmp_path/'data', public_mode=True,
                              api_key='operator-secret', allowed_origins=[ORIGIN])
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_address[1]}', server
    server.shutdown(); server.server_close(); server.manager.shutdown(); thread.join(timeout=3)


def session(base, token=''):
    headers = {'Origin': ORIGIN}
    if token: headers['Authorization']='Bearer '+token
    status, _, data = _request(base+'/api/session',method='POST',headers=headers)
    assert status == 200, data
    return json.loads(data)['token']


def auth(token):
    return {'Authorization':'Bearer '+token, 'Origin':ORIGIN}


def upload(base, token):
    data, headers = _upload()
    headers.update(auth(token))
    status, _, body = _request(base+'/api/jobs',method='POST',body=data,headers=headers)
    assert status == 202, body
    job=json.loads(body)['job']
    for _ in range(100):
        _,_,body=_request(base+'/api/jobs/'+job['id'],headers=auth(token))
        job=json.loads(body)['job']
        if job['status']=='completed': return job
        time.sleep(.01)
    pytest.fail('worker did not finish')


def test_anonymous_no_shared_key_and_isolated_jobs(public_server):
    base, server = public_server
    health=json.loads(_request(base+'/api/health')[2])
    assert health['anonymous_sessions'] and not health['auth_required']
    assert health['max_upload_bytes']==100*1024**2
    assert health['public_limits']['video_seconds']==0
    a,b=session(base),session(base)
    assert _request(base+'/api/jobs')[0]==401
    job=upload(base,a)
    assert 'owner' not in job and 'directory' not in job
    assert len(json.loads(_request(base+'/api/jobs',headers=auth(a))[2])['jobs'])==1
    assert json.loads(_request(base+'/api/jobs',headers=auth(b))[2])['jobs']==[]
    path=base+'/api/jobs/'+job['id']
    assert _request(path,headers=auth(b))[0]==404
    assert _request(path,method='DELETE',headers=auth(b))[0]==404
    assert _request(path+'/retry',method='POST',headers=auth(b))[0]==404
    assert _request(path+'/outputs/mkv',headers=auth(b))[0]==404
    output=job['outputs'][0]
    assert '?expires=' in output['url']
    assert _request(base+output['url'])[2]==b'private-video-result'
    assert _request(base+output['url'].replace('token=','token=bad'))[0]==404
    # Refresh renews the same anonymous identity instead of creating a new owner.
    renewed=session(base,a)
    assert server.access.verify_session(a)==server.access.verify_session(renewed)
    assert len(json.loads(_request(base+'/api/jobs',headers=auth(renewed))[2])['jobs'])==1


def test_origin_and_session_rate_limit(public_server):
    base,server=public_server
    assert _request(base+'/api/session',method='POST',headers={'Origin':'https://evil.invalid'})[0]==403
    server.access.limits=replace(server.access.limits,sessions_per_hour=1)
    session(base)
    assert _request(base+'/api/session',method='POST',headers={'Origin':ORIGIN})[0]==429


def test_usage_persists_and_new_session_cannot_bypass_ip_limit(public_server):
    base,server=public_server
    a,b=session(base),session(base)
    server.access.limits=replace(server.access.limits,attempts_per_hour=1)
    upload(base,a)
    # The caller's XFF is not trusted unless an operator explicitly configures proxies.
    body,headers=_upload(); headers.update(auth(b)); headers['X-Forwarded-For']='8.8.8.8'
    assert _request(base+'/api/jobs',method='POST',body=body,headers=headers)[0]==429
    restarted=PublicAccess(server.manager.data_dir,server.access.limits)
    assert restarted.verify_session(a)==server.access.verify_session(a)
    with pytest.raises(LimitExceeded): restarted.attempt(restarted.verify_session(b),'127.0.0.1')


def test_only_one_active_or_uploading_per_session(public_server, monkeypatch):
    base,server=public_server
    token=session(base)
    monkeypatch.setattr(web.JobManager,'_run',lambda *args:None)
    body,headers=_upload();headers.update(auth(token))
    assert _request(base+'/api/jobs',method='POST',body=body,headers=headers)[0]==202
    assert _request(base+'/api/jobs',method='POST',body=body,headers=headers)[0]==429
    owner=server.access.verify_session(token)
    other='c'*32
    assert server.manager.reserve_upload(other)
    assert not server.manager.reserve_upload(other)
    server.manager.release_upload(other)
    assert not server.manager.reserve_upload(owner)


def test_expiring_file_links(public_server, monkeypatch):
    base,server=public_server
    token=session(base)
    job=upload(base,token)
    url=job['outputs'][0]['url']
    expiry=int(parse_qs(urlsplit(url).query)['expires'][0])
    monkeypatch.setattr(access,'time',SimpleNamespace(time=lambda:expiry+1))
    assert _request(base+url)[0]==404


def test_ownership_recovered_after_restart_and_legacy_not_public(public_server):
    base,server=public_server
    token=session(base);job=upload(base,token)
    manager=web.JobManager(server.manager.data_dir,max_upload_bytes=1024,retention_hours=168,
                           public_limits=server.access.limits)
    recovered=manager.get(job['id'])
    assert recovered.owner==server.access.verify_session(token)
    assert recovered.status=='completed'
    legacy=web.Job('f'*32, manager.jobs_dir/'legacy','legacy.mp4',{},time.time())
    manager.jobs[legacy.id]=legacy
    assert {j['id'] for j in manager.history(recovered.owner)}=={job['id']}
    manager.shutdown()


@pytest.mark.parametrize('token',['x','.'.join(['a'*32,'²','a'*64]),'.'.join(['a'*32,'9999999999','é'*64]),'x'*1000])
def test_bad_tokens_do_not_raise(public_server,token):
    base,server=public_server
    assert server.access.verify_session(token) is None
    assert _request(base+'/api/jobs',headers=auth(token) if token.isascii() else {'Authorization':'Bearer x'})[0]==401


def test_public_worker_gets_private_cache_and_duration_limit(tmp_path, monkeypatch):
    manager=web.JobManager(tmp_path/'data',max_upload_bytes=1024,retention_hours=168,public_limits=PublicLimits())
    source=tmp_path/'video.mp4';source.write_bytes(b'input')
    job=manager.submit(source,'video.mp4',{},owner='a'*32)
    monkeypatch.setattr(web.subprocess,'Popen',lambda *a,**kw:(_ for _ in ()).throw(OSError('test launch failure')))
    manager._run(job)
    request=json.loads((job.directory/'request.json').read_text())
    assert request['cache_dir']==str(job.directory/'cache')
    assert request['model_cache_dir']==str(manager.cache_dir)
    assert request['max_video_seconds']==0
    assert request['owner']=='a'*32
    assert job.status=='failed'
    manager.shutdown()


def test_public_timeout_terminates_worker(tmp_path,monkeypatch):
    manager=web.JobManager(tmp_path/'data',max_upload_bytes=1024,retention_hours=168,public_limits=PublicLimits(runtime_seconds=1))
    job=web.Job('a'*32,tmp_path,'video.mp4',{},time.time(),owner='b'*32,started_at=time.time()-10)
    calls=[]
    monkeypatch.setattr(manager,'_terminate',lambda job,force:calls.append(force))
    result=manager._watch(job,SimpleNamespace(),tmp_path/'nonexistent-events')
    assert result[2] and calls==[True]
    manager.shutdown()


def test_usage_is_rolling_hour_not_calendar_boundary(tmp_path,monkeypatch):
    clock=[3599.0]
    monkeypatch.setattr(access,'time',SimpleNamespace(time=lambda:clock[0]))
    limiter=PublicAccess(tmp_path,PublicLimits(attempts_per_hour=1))
    limiter.attempt('owner','1.2.3.4')
    clock[0]=3601
    with pytest.raises(LimitExceeded):limiter.attempt('owner','1.2.3.4')
    clock[0]=7200
    limiter.attempt('owner','1.2.3.4')


def test_public_voice_and_mix_reach_job_options(public_server):
    base,server=public_server
    token=session(base)
    boundary='----JellyDubPublicOptions'
    parts=[]
    for name,value in [('voice','Mai Anh'),('mix','voiceover'),('asr_model','large-v3'),('tts','gemini')]:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="video"; filename="lesson.mp4"\r\n\r\n'.encode()+b'video\r\n')
    parts.append(f'--{boundary}--\r\n'.encode())
    headers={**auth(token),'Content-Type':f'multipart/form-data; boundary={boundary}'}
    status,_,response=_request(base+'/api/jobs',method='POST',body=b''.join(parts),headers=headers)
    assert status==202,response
    job=server.manager.get(json.loads(response)['job']['id'])
    assert job.options['voice']=='Mai Anh'
    assert job.options['mix']=='voiceover'
    assert job.options['tts']=='vieneu' and job.options['asr_model']=='small'


def test_expired_public_job_removes_input_results_and_derived_cache_on_restart(public_server):
    base,server=public_server
    token=session(base);job=upload(base,token)
    original=server.manager.get(job['id'])
    (original.directory/'cache').mkdir()
    (original.directory/'cache/private-transcript.txt').write_text('private transcript')
    state=json.loads((original.directory/'state.json').read_text())
    state['finished_at']=time.time()-25*3600
    (original.directory/'state.json').write_text(json.dumps(state))
    manager=web.JobManager(server.manager.data_dir,max_upload_bytes=1024,retention_hours=168,public_limits=server.access.limits)
    assert manager.get(job['id']) is None
    assert not original.directory.exists()
    manager.shutdown()


def test_trusted_proxy_uses_rightmost_untrusted_ip(public_server):
    import ipaddress
    base,server=public_server
    server.trusted_proxies=[ipaddress.ip_network('127.0.0.1/32')]
    server.access.limits=replace(server.access.limits,sessions_per_hour=1)
    headers={'Origin':ORIGIN,'X-Forwarded-For':'8.8.8.8, 9.9.9.9'}
    assert _request(base+'/api/session',method='POST',headers=headers)[0]==200
    headers['X-Forwarded-For']='1.1.1.1, 9.9.9.9'
    assert _request(base+'/api/session',method='POST',headers=headers)[0]==429
    headers['X-Forwarded-For']='1.1.1.1, 4.4.4.4'
    assert _request(base+'/api/session',method='POST',headers=headers)[0]==200


def test_public_devices_follow_host_config_not_browser(public_server):
    from jellydub.config import Config
    base, server = public_server
    server.manager.defaults = Config(asr_backend='openvino', asr_device='gpu',
                                     tts_device='cpu', translate_device='cpu')
    body, headers = _upload()
    boundary = headers['Content-Type'].split('boundary=')[1]
    fields = (f'--{boundary}\r\nContent-Disposition: form-data; name="asr_backend"\r\n\r\nfaster-whisper\r\n'
              f'--{boundary}\r\nContent-Disposition: form-data; name="asr_device"\r\n\r\ncpu\r\n').encode()
    body = fields + body
    headers.update(auth(session(base)))
    status, _, result = _request(base+'/api/jobs', method='POST', body=body, headers=headers)
    assert status == 202, result
    job_id = json.loads(result)['job']['id']
    options = server.manager.get(job_id).options
    assert options['asr_backend'] == 'openvino'
    assert options['asr_device'] == 'gpu'
    assert options['tts_device'] == 'cpu'
    assert options['translate_device'] == 'cpu'


def test_unlimited_attempts_ignore_previous_usage(tmp_path):
    limits = PublicLimits(attempts_per_hour=1)
    limited = PublicAccess(tmp_path, limits)
    limited.attempt('owner', '1.2.3.4')
    with pytest.raises(LimitExceeded):
        limited.attempt('owner', '1.2.3.4')
    unlimited = PublicAccess(tmp_path, replace(limits, attempts_per_hour=0))
    for _ in range(10):
        unlimited.attempt('owner', '1.2.3.4')


def test_public_translation_uses_host_provider(public_server):
    from jellydub.config import Config
    base, server = public_server
    server.manager.defaults = Config(translator='agy', translator_model='host-model')
    boundary = 'JellyDubTranslationProvider'
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="translator"\r\n\r\nopus-mt\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="video"; filename="clip.mp4"\r\n\r\n'
            f'video\r\n--{boundary}--\r\n').encode()
    headers = {**auth(session(base)), 'Content-Type':f'multipart/form-data; boundary={boundary}'}
    status, _, result = _request(base+'/api/jobs', method='POST', body=body, headers=headers)
    assert status == 202, result
    job = server.manager.get(json.loads(result)['job']['id'])
    assert job.options['translator'] == 'agy'


def test_retry_old_public_job_uses_current_translation_policy(tmp_path):
    from jellydub.config import Config
    manager = web.JobManager(tmp_path/'data', max_upload_bytes=1024,
                             retention_hours=24, public_limits=PublicLimits())
    source = tmp_path/'clip.mp4'
    source.write_bytes(b'video')
    job = manager.submit(source, 'clip.mp4', {'translator':'opus-mt', 'voice':'Mai Anh',
                                            'mix':'voiceover'}, owner='a'*32)
    manager._finish(job, 'failed', 'old failure', error='test')
    manager.defaults = Config(translator='agy', translator_model='current-model')
    retried = manager.retry(job.id)
    assert retried.options['translator'] == 'agy'
    assert retried.options['voice'] == 'Mai Anh'
    assert retried.options['mix'] == 'voiceover'
    manager.shutdown()
