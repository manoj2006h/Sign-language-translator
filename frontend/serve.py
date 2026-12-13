#!/usr/bin/env python3
"""Serve the SignLens frontend over HTTP.

The app uses ES modules, fetch() and WebAssembly, so it must be opened via
http:// and not file://. This script uses only the Python standard library.

Usage:
    python3 serve.py            # http://localhost:8000, opens the browser
    python3 serve.py 9000       # custom port
    python3 serve.py 9000 --no-browser
"""

import argparse
import functools
import http.server
import os
import socketserver
import sys
import threading
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".json": "application/json",
        ".wasm": "application/wasm",
        ".task": "application/octet-stream",
        ".bin": "application/octet-stream",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".svg": "image/svg+xml",
        ".css": "text/css",
    }

    def end_headers(self):
        # Never cache during development; the model/wasm are large and change.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        # Keep one concise line per request.
        sys.stderr.write("  %s\n" % (fmt % args))


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description="Serve the SignLens frontend.")
    parser.add_argument("port", nargs="?", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()

    handler = functools.partial(Handler, directory=ROOT)

    try:
        httpd = Server(("127.0.0.1", args.port), handler)
    except OSError as error:
        print(f"Could not bind port {args.port}: {error}", file=sys.stderr)
        return 1

    url = f"http://localhost:{args.port}/"
    print("SignLens is running")
    print(f"  URL:  {url}")
    print(f"  Root: {ROOT}")
    print("  Press Ctrl+C to stop.\n")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
