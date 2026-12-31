"""Run the local video fitter with cross-origin isolation for Wasm threads."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
TYPES = {".mjs": "text/javascript", ".js": "text/javascript", ".html": "text/html",
         ".wasm": "application/wasm", ".wgsl": "text/plain", ".css": "text/css"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            path = "/human.html"
        asset = (ROOT / path[1:]).resolve()
        if (asset.parent not in (ROOT, ROOT / "pkg", ROOT / "ort")
                or asset.suffix not in TYPES or not asset.is_file()):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", TYPES[asset.suffix])
        self.send_header("Content-Length", str(asset.stat().st_size))
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command == "GET":
            with asset.open("rb") as f:
                shutil.copyfileobj(f, self.wfile)

    do_HEAD = do_GET


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
