from __future__ import annotations

import http.client
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import uuid

import pytest

from jellydub.config import Config
from jellydub.web.server import Job, JobManager, _BodyReader, _copy_part, create_server, infer_progress, parse_options, safe_stem


def _request(url, *, method="GET", body=None, headers=None):
    request = Request(url, data=body, method=method, headers=headers or {})
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, response.headers, response.read()
    except HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def _upload(video: bytes = b"not-real-video", *, name="demo.mp4", extra=b""):
    boundary = "----JellyDubTest" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"tts\"\r\n\r\nedge\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"{name}\"\r\n"
        "Content-Type: video/mp4\r\n\r\n"
    ).encode() + video + b"\r\n" + extra + f"--{boundary}--\r\n".encode()
    return body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}


@pytest.fixture
def web_server(tmp_path, monkeypatch):
    def fake_run(manager, job):
        output = job.directory / "output"
        output.mkdir()
        mkv = output / "demo.AI-Dub.vi.mkv"
        mkv.write_bytes(b"mkv-result")
        manager._collect_outputs(job, {"mkv": str(mkv)})
        manager._finish(job, "completed", "Hoàn tất", percent=100, stage="completed")

    monkeypatch.setattr(JobManager, "_run", fake_run)
    server = create_server("127.0.0.1", 0, data_dir=tmp_path / "data",
                           max_upload_bytes=1024 * 1024, api_key="secret",
                           allowed_origins=["https://jellydub.vercel.app"])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", server
    server.shutdown()
    server.server_close()
    server.manager.shutdown()
    thread.join(timeout=3)


def test_health_static_and_auth(web_server):
    base, _ = web_server
    status, _, body = _request(base + "/api/health")
    health = json.loads(body)
    assert status == 200
    assert health["auth_required"] is True
    assert health["name"] == "JellyDub"
    status, _, body = _request(base + "/")
    assert status == 200 and b"JellyDub" in body
    status, _, _ = _request(base + "/api/jobs/missing")
    assert status == 401


def test_upload_poll_and_token_download(web_server):
    base, _ = web_server
    body, headers = _upload(b"binary\x00video-data")
    headers["Authorization"] = "Bearer secret"
    status, _, response = _request(base + "/api/jobs", method="POST", body=body, headers=headers)
    assert status == 202, response
    job = json.loads(response)["job"]
    assert job["status"] in {"queued", "running", "completed"}
    headers["Authorization"] = "Bearer secret"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status, _, response = _request(base + f"/api/jobs/{job['id']}", headers=headers)
        job = json.loads(response)["job"]
        if job["status"] == "completed":
            break
        time.sleep(0.03)
    assert job["status"] == "completed"
    assert job["percent"] == 100
    assert len(job["outputs"]) == 1
    output = job["outputs"][0]
    assert "path" not in output and "token" not in output
    assert "?token=" in output["url"]

    # Scoped download token permits a normal browser link without exposing the API key.
    status, response_headers, data = _request(base + output["url"])
    assert status == 200 and data == b"mkv-result"
    assert "attachment" in response_headers["Content-Disposition"]
    status, _, data = _request(base + output["url"], headers={"Range": "bytes=1-3"})
    assert status == 206 and data == b"kv-"
    status, _, _ = _request(base + output["url"].replace("token=", "token=wrong"))
    assert status == 404


def test_cors_and_bad_upload(web_server):
    base, server = web_server
    status, headers, _ = _request(base + "/api/health", headers={"Origin": "https://jellydub.vercel.app"})
    assert status == 200
    assert headers["Access-Control-Allow-Origin"] == "https://jellydub.vercel.app"
    body, headers = _upload(name="malware.exe")
    headers["Authorization"] = "Bearer secret"
    status, _, response = _request(base + "/api/jobs", method="POST", body=body, headers=headers)
    assert status == 400
    assert not list(server.manager.uploads_dir.iterdir())


def test_options_are_allowlisted():
    configured = parse_options({}, Config(tts="edge", translator="gemini", asr_model="medium", asr_backend="openvino"))
    assert configured["tts"] == "edge"
    assert configured["translator"] == "gemini"
    assert configured["asr_model"] == "medium"
    assert configured["asr_backend"] == "openvino"
    options = parse_options({"tts": "edge", "mp4": "true", "out_dir": "/etc", "voice": "A"})
    assert options["tts"] == "edge" and options["mp4"] is True
    assert "out_dir" not in options and "cache_dir" not in options
    assert parse_options({}, Config(tts="voxcpm2"))["tts"] == "voxcpm2"
    with pytest.raises(Exception):
        parse_options({"voice": "Mai Anh"}, Config(tts="voxcpm2"))
    with pytest.raises(Exception):
        parse_options({"mp4": "maybe"})


def test_progress_and_safe_names():
    assert infer_progress("Translation 2/4", "transcribe", 15) == ("translate", 35)
    assert infer_progress("TTS 3/4", "translate", 35) == ("dub", 76)
    assert safe_stem("../../My Video.mp4") == "My_Video"
    assert safe_stem("CON.mkv") == "video-CON"


def test_auth_endpoint_and_upload_reservation(web_server):
    base, server = web_server
    status, _, _ = _request(base + "/api/auth")
    assert status == 401
    status, _, _ = _request(base + "/api/auth", headers={"Authorization": "Bearer secret"})
    assert status == 200
    for _ in range(server.manager.max_active_jobs):
        assert server.manager.reserve_upload()
    assert not server.manager.reserve_upload()
    for _ in range(server.manager.max_active_jobs):
        server.manager.release_upload()
    assert server.manager.reserve_upload()
    server.manager.release_upload()


def test_local_server_rejects_dns_rebinding(tmp_path):
    server = create_server("127.0.0.1", 0, data_dir=tmp_path / "data")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, _, _ = _request(base + "/api/health", headers={"Host": "evil.example"})
        assert status == 403
        status, _, _ = _request(base + "/api/health", headers={"Origin": "https://evil.example"})
        assert status == 403
        status, _, _ = _request(base + "/api/health")
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()
        server.manager.shutdown()
        thread.join(timeout=3)


def test_content_length_bounds_body(web_server):
    base, _ = web_server
    parsed = urlsplit(base)
    body, headers = _upload()
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    connection.putrequest("POST", "/api/jobs")
    connection.putheader("Content-Type", headers["Content-Type"])
    connection.putheader("Content-Length", "1")
    connection.putheader("Authorization", "Bearer secret")
    connection.endheaders(body)
    response = connection.getresponse()
    assert response.status == 400
    response.read()
    connection.close()


def test_fragmented_boundary_suffix():
    import io

    class OneByteReader(io.BytesIO):
        def read1(self, size=-1):
            return super().read1(1 if size != 0 else 0)

    source = OneByteReader(b"video\r\n--boundary--\r\n")
    reader = _BodyReader(source)
    sink = io.BytesIO()
    assert _copy_part(reader, sink, b"\r\n--boundary", 100) is True
    assert sink.getvalue() == b"video"


def test_completed_job_recovers_after_restart(tmp_path):
    import secrets

    data = tmp_path / "data"
    job_id = secrets.token_hex(16)
    directory = data / "jobs" / job_id
    output = directory / "output"
    output.mkdir(parents=True)
    video = directory / "demo.mp4"
    video.write_bytes(b"video")
    mkv = output / "demo.AI-Dub.vi.mkv"
    mkv.write_bytes(b"result")
    (directory / "request.json").write_text(json.dumps({
        "video": str(video), "out_dir": str(output), "cache_dir": str(tmp_path / "cache"),
        "config": None, "options": {"tts": "edge"}, "events": str(directory / "events.jsonl"),
    }))
    (directory / "events.jsonl").write_text(json.dumps({
        "type": "result", "outputs": {"mkv": str(mkv)},
    }) + "\n")
    manager = JobManager(data, max_upload_bytes=1024, retention_hours=168)
    job = manager.get(job_id)
    assert job.status == "completed"
    assert job.outputs[0]["path"] == mkv
    manager.shutdown()


def test_cancelled_queued_job_cannot_start(tmp_path):
    import secrets

    manager = JobManager(tmp_path / "data", max_upload_bytes=1024, retention_hours=168)
    directory = manager.jobs_dir / secrets.token_hex(16)
    directory.mkdir()
    job = Job(secrets.token_hex(16), directory, "demo.mp4", {"tts": "edge"}, 0)
    manager.jobs[job.id] = job
    manager.cancel(job.id)
    manager._run(job)
    assert job.status == "cancelled"
    assert not (directory / "request.json").exists()
    manager.shutdown()


def test_history_requires_key_and_retry_keeps_input(web_server, monkeypatch):
    base, server = web_server
    def fail(manager, job):
        manager._finish(job, 'failed', 'Test failure', error='Retryable test failure')
    monkeypatch.setattr(JobManager, '_run', fail)
    assert _request(base + '/api/jobs')[0] == 401
    body, headers = _upload(name='Bai hoc.mp4')
    headers['Authorization'] = 'Bearer secret'
    status, _, response = _request(base + '/api/jobs', method='POST', body=body, headers=headers)
    assert status == 202
    job_id = json.loads(response)['job']['id']
    deadline = time.monotonic() + 3
    while server.manager.get(job_id).status != 'failed' and time.monotonic() < deadline:
        time.sleep(.01)
    source = next(server.manager.get(job_id).directory.glob('*.mp4'))
    before = source.stat().st_mtime_ns
    status, _, response = _request(base + '/api/jobs', headers=headers)
    assert status == 200 and json.loads(response)['jobs'][0]['id'] == job_id
    assert _request(base + f'/api/jobs/{job_id}/retry', method='POST')[0] == 401
    status, _, response = _request(base + f'/api/jobs/{job_id}/retry', method='POST', headers=headers)
    assert status == 202 and json.loads(response)['job']['id'] == job_id
    assert source.stat().st_mtime_ns == before
    assert len(list(server.manager.jobs_dir.iterdir())) == 1


def test_web_watch_cancellation_has_initialized_timer(tmp_path, monkeypatch):
    from types import SimpleNamespace
    manager = JobManager(tmp_path / 'data', max_upload_bytes=1024, retention_hours=168)
    events = tmp_path / 'events.jsonl'
    events.touch()
    calls = []
    process = SimpleNamespace(poll=lambda: -15 if calls else None)
    job = Job('b' * 32, tmp_path, 'video.mp4', {}, time.time(), status='cancelling', cancel_requested=True)
    monkeypatch.setattr(manager, '_terminate', lambda job, force: calls.append(force))
    assert manager._watch(job, process, events) == (0, None, None)
    assert calls == [False]
    manager.shutdown()
