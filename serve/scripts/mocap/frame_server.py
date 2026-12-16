"""A tiny local server that keeps what the browser sends it: frames of a video drawn into a
canvas (scripts/grab_frames.js posts them), saved into one folder.

    python3 scripts/frame_server.py OUT_DIR [PORT]

Only 127.0.0.1 listens. POST /save?name=frame_000.jpg writes the body to OUT_DIR/frame_000.jpg
(names of letters, digits, '_', '-' and '.' only). The page asking is a public site, so the
server answers the browser's preflight for a request into the local network."""
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

OUT = os.path.abspath(sys.argv[1])
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8771
NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
os.makedirs(OUT, exist_ok=True)


class Handler(BaseHTTPRequestHandler):
    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.end_headers()

    def do_POST(self):
        q = parse_qs(urlparse(self.path).query)
        name = (q.get("name") or [""])[0]
        if not NAME.match(name) or name.startswith("."):
            self.send_response(400)
            self.cors()
            self.end_headers()
            return
        n = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(n)
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(data)
        self.send_response(200)
        self.cors()
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, fmt, *args):  # one short line per file
        sys.stdout.write("%s\n" % (fmt % args))
        sys.stdout.flush()


print("saving into", OUT, "on port", PORT, flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
