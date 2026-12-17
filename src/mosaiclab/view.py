"""Serve just one local report on a random URL for e.g. an SSH port forward."""

import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def viewer(file: Path, port: int):
    if file.suffix.lower() not in {".html", ".htm"} or not file.is_file():
        raise ValueError("请指定一个生成的 HTML 文件")
    data = file.read_bytes()
    route = "/" + secrets.token_urlsafe(18)

    class ReportHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != route:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer(("127.0.0.1", port), ReportHandler), route


def serve(file: Path, port: int):
    server, route = viewer(file, port)
    with server:
        print(f"http://127.0.0.1:{server.server_port}{route}", flush=True)
        print("只预览此文件，按 Ctrl+C 停止。")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
