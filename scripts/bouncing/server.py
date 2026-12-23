"""Loopback-only ball tracker. This server exposes no motor commands."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser
import sys

from .bridge import request
from .shadow import Shadow
from .cameras import Camera, save_pair, save_tracks, recent_tracks
from .location import ADDRESS, HOST

STATIC = Path(__file__).parent
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}


def configured_cameras(*,native=False):
    try:
        robot = request("/robots/SO-101-Arm")["robot"]
    except (OSError, RuntimeError):
        path = Path("../SO-101-Sandbox/state/.cache/huggingface/lerobot/robots/SO-101-Arm.json")
        robot = json.loads(path.read_text(encoding="utf-8-sig"))
    cameras = []
    for name in ("Tabletop View", "Arm View"):
        matches = [c for c in robot["cameras"] if c["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} in LeLab")
        c = matches[0]
        if c["rotation"] not in (0, 180) or (c["width"], c["height"]) != (640, 480):
            raise ValueError("Expected landscape 640 × 480 profiles")
        cameras.append(Camera(c["camera_index"], c["rotation"],native=native))
    if cameras[0].index == cameras[1].index:
        raise ValueError("Choose distinct cameras in LeLab")
    return cameras


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, data, mime="application/json", code=200):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != HOST or self.path not in FILES:
            return self.reply({}, code=404)
        file, mime = FILES[self.path]
        self.reply((STATIC / file).read_bytes(), mime)

    def do_POST(self):
        if (self.headers.get("Host") != HOST or self.headers.get("Origin") != "http://" + HOST
                or self.headers.get_content_type() != "application/json"):
            self.close_connection = True
            return self.reply({}, code=403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 1024:
                self.close_connection = True
                return self.reply({}, code=413)
            data = json.loads(self.rfile.read(size))
            cameras = self.server.cameras
            if self.path == "/status":
                result = self.server.shadow.link(data["owner"])
            elif self.path == "/shadow":
                result = self.server.shadow.status(data.get("enabled") is True, data.get("action"))
            elif self.path in ("/frame/0", "/frame/1"):
                camera = cameras[int(self.path[-1])]
                result = camera.frame(data["mode"], float(data["after"]), data.get("fast") is True)
            elif self.path == "/stop":
                self.server.shadow.status(False)
                for camera in cameras:
                    camera.stop()
                result = {}
            elif self.path == "/save":
                result = save_pair(cameras, data["kind"])
            elif self.path == "/tracks":
                result = save_tracks(cameras)
            elif self.path == "/recent":
                result = recent_tracks(cameras)
            else:
                return self.reply({}, code=404)
            self.reply(result)
        except (KeyError, ValueError, TypeError, RuntimeError) as exc:
            self.reply(dict(error=str(exc)), code=400)
        except OSError:
            self.reply(dict(error="Local service unavailable. Check LeLab and camera access."), code=503)


def main():
    with ThreadingHTTPServer(ADDRESS, Handler) as server:
        server.cameras = configured_cameras()
        server.shadow = Shadow(server.cameras)
        print(f"Ball monitor at http://{HOST} (motor output disabled)", flush=True)
        if "--open" in sys.argv:
            webbrowser.open("http://" + HOST)
        try:
            server.serve_forever()
        finally:
            for camera in server.cameras:
                camera.stop()


if __name__ == "__main__":
    main()
