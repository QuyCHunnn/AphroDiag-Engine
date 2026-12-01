"""Deployment URL validation and static-only output; no npm dependencies."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.skipif(not shutil.which('node'), reason='Node required for frontend build checks')


@pytest.fixture
def frontend(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'web'
    for name in ('build.mjs', 'index.html', 'app.js', 'styles.css', 'favicon.svg', 'admin.html', 'admin.js', 'admin.css'):
        shutil.copy2(source / name, tmp_path / name)
    return tmp_path


def build(frontend, url):
    env = {**os.environ, 'VERCEL': '1', 'JELLYDUB_API_URL': url}
    return subprocess.run(['node', str(frontend / 'build.mjs')], env=env, capture_output=True, text=True)


def test_vercel_build_contains_only_public_assets(frontend):
    result = build(frontend, 'https://api.jellydub.invalid/')
    assert result.returncode == 0, result.stderr
    output = frontend / 'dist'
    assert {p.name for p in output.iterdir()} == {'index.html', 'app.js', 'styles.css', 'favicon.svg', 'config.js', 'admin.html', 'admin.js', 'admin.css'}
    assert 'https://api.jellydub.invalid' in (output / 'config.js').read_text()
    assert (output / 'app.js').read_bytes() == (frontend / 'app.js').read_bytes()


def test_vercel_build_uses_configured_default_backend(frontend):
    result = build(frontend, '')
    assert result.returncode == 0, result.stderr
    config = (frontend / 'dist/config.js').read_text()
    assert '"apiUrl":"https://desktop-6lhrq47.tailebdbc2.ts.net:8443"' in config
    assert '"hosted":true' in config


@pytest.mark.parametrize('url', ['http://public.invalid', 'https://', 'https://secret@host.invalid',
                                 'https://host.invalid?key=secret', 'https://host.invalid#secret'])
def test_invalid_vercel_backend_fails_without_exposing_secrets(frontend, url):
    result = build(frontend, url)
    assert result.returncode != 0
    assert not (frontend / 'dist').exists()
    assert url == '' or url not in result.stderr
