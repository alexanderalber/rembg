"""Local preview of the page as it will appear on alber.me.

On the live site, /rembg/ comes from this repo's docs/ while /assets/, /miscellaneous/
and the rest come from the alexanderalber.github.io repo on the same origin. This
server reproduces that: /rembg/ -> docs/, /rembg-test/ -> work/browsertest/ (browser
self-test, see browser_test.mjs), everything else -> the site repo next to this one.
Sends Cache-Control: no-store so edits show up on reload.

Zero arguments: serves on http://localhost:8010/rembg/ . Optional argument: port.
"""
from __future__ import annotations

import http.server
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT.parent / "alexanderalber.github.io"
MOUNTS = [("/rembg-test/", ROOT / "work" / "browsertest"), ("/rembg/", ROOT / "docs")]


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".bin": "application/octet-stream"}

    def translate_path(self, path):
        clean = path.split("?", 1)[0].split("#", 1)[0]
        for prefix, base in MOUNTS:
            if clean == prefix.rstrip("/"):
                clean = prefix
            if clean.startswith(prefix):
                rel = clean[len(prefix):]
                return str(base / rel) if rel else str(base) + "/"
        rel = clean.lstrip("/")
        return str(SITE / rel) if rel else str(SITE) + "/"

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        if "404" in (fmt % args):
            sys.stderr.write("404: " + self.path + "\n")


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8010
    if not SITE.exists():
        print(f"site repo not found at {SITE}; /assets/ will 404")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"http://localhost:{port}/rembg/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
