"""Local interface: python -m src.webapp. Нэмэлт сан шаардахгүй."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets
from urllib.parse import parse_qs, urlsplit
from src.interface import InterfaceStore

ROOT = Path(__file__).resolve().parents[1]


def make_server(root=ROOT, port=8765):
    """Зөвхөн localhost-д холбогдох HTTP сервер байгуулна."""
    store = InterfaceStore(root)
    training_store = InterfaceStore(root, 'synthetic')
    stores = {'real': store, 'synthetic': training_store}
    token = secrets.token_urlsafe(32)
    assets = Path(__file__).parent/'web'

    class Handler(BaseHTTPRequestHandler):
        """Тогтмол статик хуудас ба JSON API үйлчилнэ."""

        def log_message(self, format, *args):
            """Мессежийн текст, хүсэлтийг терминалд логлохгүй."""

        def send_data(self, status, data, content_type='application/json; charset=utf-8'):
            """Кэшгүй, UTF-8 хариу өгнө."""
            if isinstance(data, dict):
                data = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def valid_host(self):
            """Localhost-оос өөр Host хүсэлтийг хүлээж авахгүй."""
            return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

        def do_GET(self):
            """Үндсэн хуудас, статик файл, төлөвийг буцаана."""
            if not self.valid_host():
                return self.send_data(403, {'error': 'Localhost only'})
            route = self.path.split('?')[0]
            if route == '/api/state':
                try:
                    dataset = parse_qs(urlsplit(self.path).query).get('dataset', ['real'])[0]
                    return self.send_data(200, {**stores[dataset].state(), 'token': token})
                except (ValueError, OSError, KeyError) as exc:
                    return self.send_data(400, {'error': str(exc)})
            files = {'/': ('index.html', 'text/html; charset=utf-8'),
                     '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                     '/style.css': ('style.css', 'text/css; charset=utf-8')}
            if route not in files:
                return self.send_data(404, {'error': 'Олдсонгүй'})
            file, mime = files[route]
            self.send_data(200, (assets/file).read_bytes(), mime)

        def do_POST(self):
            """Ижил origin, CSRF токентой оруулах/сургах/таамаглах хүсэлт авна."""
            allowed = {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}
            if not self.valid_host() or self.headers.get('Origin') not in allowed or self.headers.get('X-CSRF-Token') != token:
                return self.send_data(403, {'error': 'Хуудсаа дахин ачаална уу'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 20000:
                    raise ValueError('Хүсэлтийн хэмжээ буруу')
                obj = json.loads(self.rfile.read(length))
                if not isinstance(obj, dict):
                    raise ValueError('JSON object шаардлагатай')
                selected = stores[obj.get('dataset', 'real')]
                if self.path == '/api/messages':
                    result = selected.add(obj.get('text'), obj.get('label'), obj.get('group_id', ''), obj.get('reviewed'))
                elif self.path == '/api/train':
                    result = selected.train()
                elif self.path == '/api/predict':
                    result = selected.predict(obj.get('text'))
                else:
                    return self.send_data(404, {'error': 'Олдсонгүй'})
                self.send_data(200, {'result': result})
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.send_data(400, {'error': str(exc)})

    server = HTTPServer(('127.0.0.1', port), Handler)
    return server


def main():
    """Local серверийг асаана; Ctrl+C-ээр зогсооно."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='Монгол SMS цуглуулах локал интерфэйс')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    try:
        server = make_server(port=args.port)
    except OSError as exc:
        parser.exit(1, f'Сервер ассангүй: {exc}. Өөр --port сонгоно уу.\n')
    print(f'Интерфэйс: http://127.0.0.1:{server.server_port}  (зогсоох: Ctrl+C)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
