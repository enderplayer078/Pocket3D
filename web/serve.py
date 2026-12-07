#!/usr/bin/env python3
"""Zero-dependency local HTTP server for Pocket3D Phase 5 Interactive Showcase (100% offline)."""
from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".glb": "model/gltf-binary",
        ".svg": "image/svg+xml",
        ".png": "image/png",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Pocket3D Interactive Showcase locally")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    args = ap.parse_args()

    handler = functools.partial(QuietHandler, directory=str(WEB_DIR))
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer((args.host, args.port), handler) as httpd:
        print(f"Pocket3D Showcase live at http://{args.host}:{args.port}/ (serving {WEB_DIR})", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped Pocket3D Showcase server.")


if __name__ == "__main__":
    main()
