import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jellydub.translate import get_translator, validate_provider_url
from jellydub.models import JellyDubError


@pytest.mark.parametrize('url',['http://example.com/v1','https://key@example.com','https://example.com?secret=x',
                                'https://example.com#secret','https://example.com:bad','file:///tmp/a',''])
def test_provider_url_validation(url):
    with pytest.raises(JellyDubError): validate_provider_url(url)


def test_chat_adapter_real_http_headers_cache_and_redacted_errors(monkeypatch):
    seen=[]; status=[200]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path,self.headers['Authorization'],json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            self.send_response(status[0]); self.end_headers()
            if status[0]==200:
                self.wfile.write(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'lines':['Manchester United thủng lưới 34 bàn.']})}}]}).encode())
            else: self.wfile.write(b'key=secret-test-key')
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    monkeypatch.setenv('JELLYDUB_AGENT_API_KEY','secret-test-key')
    try:
        url=f'http://127.0.0.1:{server.server_address[1]}/v1'
        translator=get_translator('openai-compatible',model='agent-model',base_url=url)
        assert translator.translate_batch(['Manchester United conceded 34 goals.'])==['Manchester United thủng lưới 34 bàn.']
        assert seen[0][0]=='/v1/chat/completions' and seen[0][1]=='Bearer secret-test-key'
        assert seen[0][2]['model']=='agent-model'
        assert 'secret-test-key' not in translator.cache_id() and url in translator.cache_id()
        status[0]=401
        with pytest.raises(JellyDubError,match='HTTP 401') as error:
            translator.translate_batch(['Hello'])
        assert 'secret-test-key' not in str(error.value)
        assert len(seen)==2  # Authentication failure must not retry or switch provider.
    finally:
        server.shutdown();server.server_close();thread.join()
