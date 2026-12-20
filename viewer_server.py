"""
Local Interactive Tesla FSD 15 3D World Map Server.

Serves:
  - /                    -> web/index.html (Three.js FSD 15 3D World Map viewer)
  - /node_modules/...    -> local Three.js modules
  - /api/scenes          -> list available reconstructed 3D world scene JSONs in output/
  - /scene/<name>        -> serve output/<name>
  - /video/<scene>/<cam> -> HTTP Range-capable stream of the real TeslaCam MP4 file!

Usage:
  python viewer_server.py --port 8765
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import re
import urllib.parse

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT_DIR, "web")
OUT_DIR = os.path.join(ROOT_DIR, "output")

# Cache scene clip_paths by scene filename
_SCENE_CLIPS = {}


def _get_clip_base(scene_name: str) -> str:
    if scene_name in _SCENE_CLIPS:
        return _SCENE_CLIPS[scene_name]
    sp = os.path.join(OUT_DIR, scene_name)
    if not os.path.exists(sp):
        return ""
    with open(sp, "r", encoding="utf-8") as f:
        data = json.load(f)
    cp = data.get("meta", {}).get("clip_path", "")
    for suf in ("-front.mp4", "-back.mp4", "-left_repeater.mp4", "-right_repeater.mp4"):
        if cp.endswith(suf):
            cp = cp[: -len(suf)]
            break
    _SCENE_CLIPS[scene_name] = cp
    return cp


class FSDViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_file_range(self, filepath: str, content_type: str):
        if not os.path.isfile(filepath):
            self.send_error(404, "File not found")
            return
        file_size = os.path.getsize(filepath)
        range_hdr = self.headers.get("Range")
        start, end = 0, file_size - 1
        status = 200
        if range_hdr:
            m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
            if m:
                start = int(m.group(1))
                if m.group(2):
                    end = min(file_size - 1, int(m.group(2)))
                status = 206

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        try:
            with open(filepath, "rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(256 * 1024, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        if path == "/api/scenes":
            scenes = []
            if os.path.isdir(OUT_DIR):
                for fn in sorted(os.listdir(OUT_DIR)):
                    if (fn.startswith("scene_") or fn.startswith("real3d_")) and fn.endswith(".json"):
                        try:
                            with open(os.path.join(OUT_DIR, fn), "r", encoding="utf-8") as f:
                                m = json.load(f).get("meta", {})
                            mode = m.get("mode", "")
                            if mode == "real3d_textured_mesh":
                                tag, prio = "[真实3D实景城] ", 0
                            elif fn.startswith("real3d_"):
                                tag, prio = "[真实3D点云] ", 1
                            else:
                                tag, prio = "[纯FSD地图] ", 2
                            scenes.append({
                                "file": fn,
                                "is_real3d": fn.startswith("real3d_"),
                                "prio": prio,
                                "name": tag + f"{m.get('city', '')} · {m.get('street', '')} ({m.get('clip_name', fn)})".strip(" ·"),
                                "duration": m.get("duration_sec", 20),
                            })
                        except Exception:
                            scenes.append({"file": fn, "is_real3d": fn.startswith("real3d_"), "prio": 3, "name": fn, "duration": 20})
            scenes.sort(key=lambda s: (s.get("prio", 9), s["file"]))
            body = json.dumps({"scenes": scenes}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/real3d_asset/"):
            # Serve exported web assets (ortho png / surfels bin) from output/
            fn = os.path.basename(path[len("/real3d_asset/") :])
            fp = os.path.join(OUT_DIR, fn)
            ct = "image/png" if fn.endswith(".png") else "application/octet-stream"
            self._send_file_range(fp, ct)
            return

        if path.startswith("/scene/"):
            fn = os.path.basename(path[len("/scene/") :])
            self._send_file_range(os.path.join(OUT_DIR, fn), "application/json; charset=utf-8")
            return

        if path.startswith("/video/"):
            parts = path[len("/video/") :].split("/")
            if len(parts) == 2:
                scene_fn, cam = os.path.basename(parts[0]), parts[1]
                if cam in ("front", "back", "left_repeater", "right_repeater"):
                    base = _get_clip_base(scene_fn)
                    if base:
                        self._send_file_range(f"{base}-{cam}.mp4", "video/mp4")
                        return
            self.send_error(404, "Video not found")
            return

        # Static web files
        if path == "/":
            path = "/index.html"
        rel = path.lstrip("/").replace("/", os.sep)
        fp = os.path.abspath(os.path.join(WEB_DIR, rel))
        if not fp.startswith(os.path.abspath(WEB_DIR)):
            self.send_error(403)
            return
        ct, _ = mimetypes.guess_type(fp)
        if fp.endswith(".js") or fp.endswith(".mjs"):
            ct = "application/javascript; charset=utf-8"
        self._send_file_range(fp, ct or "application/octet-stream")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), FSDViewerHandler)
    print(f"Tesla FSD 15 3D World Viewer running at http://127.0.0.1:{args.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    srv.server_close()


if __name__ == "__main__":
    main()
