"""
Tesla Real-World Textured 3D City Map & Metric-Depth FSD Video Synthesizer (V2.5).

Usage:
  .venv\\Scripts\\python.exe render_real3d_world.py ^
    --clip "F:\\TeslaCam\\SavedClips\\2026-12-13_16-08-15\\2026-12-13_16-06-46" ^
    --prefix "output\\real3d_city_jiaoda" --start 6 --duration 20 ^
    --out "output\\tesla_real3d_city_jiaoda.mp4"
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from fsd_hud import TeslaFSD15HUD
from real3d_mesh_reconstruct import reconstruct_textured_real3d_world
from real3d_mesh_renderer import Real3DMeshWorldRenderer
from real3d_renderer import sample_metric_tracks_at_frame
from sei_parser import SynchronizedTeslaClip


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def evaluate_camera(mode: str, u: float, speed_mps: float, steer_deg: float):
    spd_z = min(1.0, abs(speed_mps) / 18.0) * 1.8
    steer_x = float(np.clip(-steer_deg * 0.015, -1.6, 1.6))
    if mode == "chase":
        return (0.0, 5.2 + spd_z * 0.5, -9.2 - spd_z), (steer_x, 1.2, 15.0), 47.0, "实景3D · FSD 视界"
    if mode == "aerial":
        return (-4.5, 22.0, -17.0), (0.0, 1.0, 10.0), 46.0, "实景3D · 三维地图"

    kfs = [
        (0.00, 180.0, 24.0,  9.8, 14.5, 47.0, "实景3D · FSD 视界"),
        (0.22, 180.0, 25.0, 10.0, 14.5, 47.0, "实景3D · FSD 视界"),
        (0.36, 156.0, 42.0, 16.5, 11.0, 46.0, "实景3D · 三维地图"),
        (0.50, 180.0, 58.0, 24.5, 10.0, 45.0, "实景3D · 高空俯瞰"),
        (0.64, 204.0, 40.0, 16.0, 11.0, 46.0, "实景3D · 街区环绕"),
        (0.78, 180.0, 26.0, 10.2, 14.5, 47.0, "实景3D · FSD 视界"),
        (1.00, 180.0, 24.5,  9.8, 14.5, 47.0, "实景3D · FSD 视界"),
    ]
    i = 0
    while i < len(kfs) - 2 and u > kfs[i + 1][0]:
        i += 1
    k0, k1 = kfs[i], kfs[i + 1]
    lt = _smoothstep((u - k0[0]) / max(1e-5, k1[0] - k0[0]))
    az = _lerp(k0[1], k1[1], lt)
    el = _lerp(k0[2], k1[2], lt)
    rad = _lerp(k0[3], k1[3], lt) + spd_z * 0.6
    tz = _lerp(k0[4], k1[4], lt) + spd_z * 1.0
    fov = _lerp(k0[5], k1[5], lt)
    lbl = k0[6] if lt < 0.5 else k1[6]

    az_r, el_r = math.radians(az), math.radians(el)
    eye = (
        rad * math.cos(el_r) * math.sin(az_r),
        max(1.8, rad * math.sin(el_r) + 0.9),
        rad * math.cos(el_r) * math.cos(az_r),
    )
    tgt = (steer_x * 0.5, 1.1, tz)
    return eye, tgt, fov, lbl


def open_ffmpeg_writer(out_path: str, width: int, height: int, fps: float):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24",
        "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def run_pipeline(args):
    json_path = f"{args.prefix}_mesh_scene.json"
    if args.recompute or not os.path.exists(json_path):
        if not args.clip:
            raise ValueError("Provide --clip to reconstruct the real 3D world.")
        reconstruct_textured_real3d_world(
            clip_path=args.clip,
            calib_path=args.calib,
            out_prefix=args.prefix,
            start_sec=args.start,
            duration_sec=args.duration,
            stride=args.stride,
            verify_img_path=args.verify_reproj if args.verify_reproj else None,
        )

    with open(json_path, "r", encoding="utf-8") as f:
        scene = json.load(f)

    meta = scene["meta"]
    fps = float(meta["fps"])
    ego_frames = scene["ego_frames"]
    n_frames = len(ego_frames)
    tracks = scene["tracks"]
    spine = [[ef["ex"], ef["ez"], ef["psi"], i * 0.3] for i, ef in enumerate(ego_frames[::4])]
    asset_dir = os.path.dirname(os.path.abspath(json_path))

    raw_clip = None
    if not args.no_pip and not args.no_hud:
        raw_clip = SynchronizedTeslaClip(args.clip if args.clip else meta["clip_path"])
        raw_clip.seek_frame(ego_frames[0]["f"])

    renderer = Real3DMeshWorldRenderer(scene, asset_dir=asset_dir, width=args.width, height=args.height, samples=4)
    hud = TeslaFSD15HUD(width=args.width, height=args.height, theme="light")

    if args.inspect_stills:
        os.makedirs(args.inspect_stills, exist_ok=True)
        for u in (0.06, 0.24, 0.38, 0.50, 0.64, 0.86):
            idx = min(n_frames - 1, int(u * (n_frames - 1)))
            ef = ego_frames[idx]
            eye, tgt, fov, lbl = evaluate_camera(args.mode, u, ef["v"], ef["steer"])
            img, counts = renderer.render_frame(idx, eye, tgt, fov_y_deg=fov, show_3d_boxes=not args.no_boxes)
            raw_frs = raw_clip.read_at(ef["f"])[0] if raw_clip else None
            if not args.no_hud:
                active = sample_metric_tracks_at_frame(tracks, ef["f"])
                img = hud.composite(img, ef, meta, lbl, counts, spine, active, raw_frames=raw_frs, show_pip=not args.no_pip)
            out_p = os.path.join(args.inspect_stills, f"real3d_city_u{int(u*100):02d}.jpg")
            cv2.imwrite(out_p, img, [cv2.IMWRITE_JPEG_QUALITY, 93])
            print(f"  Saved {out_p} | {lbl} | counts={counts}", flush=True)
        renderer.release()
        if raw_clip:
            raw_clip.close()
        return

    print(f"[Real3D-City] Rendering {n_frames} frames ({args.width}x{args.height} @ {fps:.2f}fps) -> {args.out}", flush=True)
    proc = open_ffmpeg_writer(args.out, args.width, args.height, fps)
    t0 = time.time()
    try:
        for idx in range(n_frames):
            ef = ego_frames[idx]
            u = idx / max(1, n_frames - 1)
            eye, tgt, fov, lbl = evaluate_camera(args.mode, u, ef["v"], ef["steer"])
            img, counts = renderer.render_frame(idx, eye, tgt, fov_y_deg=fov, show_3d_boxes=not args.no_boxes)
            raw_frs = raw_clip.read_at(ef["f"])[0] if raw_clip else None
            if not args.no_hud:
                active = sample_metric_tracks_at_frame(tracks, ef["f"])
                img = hud.composite(img, ef, meta, lbl, counts, spine, active, raw_frames=raw_frs, show_pip=not args.no_pip)
            proc.stdin.write(img.tobytes())
            if (idx + 1) % 120 == 0 or idx + 1 == n_frames:
                el = time.time() - t0
                print(f"  [{idx+1:4d}/{n_frames}] {(idx+1)/max(el,1e-3):.1f} fps | {lbl} | {counts}", flush=True)
    finally:
        if proc.stdin:
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        renderer.release()
        if raw_clip:
            raw_clip.close()

    if ret != 0:
        print(f"[ERROR] FFmpeg failed (code {ret}):\n{err[-1200:]}")
        sys.exit(ret)

    el = time.time() - t0
    mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[Real3D-City] DONE! {n_frames} frames in {el:.2f}s ({n_frames/max(el,1e-3):.1f} fps) -> {args.out} ({mb:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Tesla Real-World Textured 3D City Map Synthesizer (V2.5)")
    ap.add_argument("--clip", default="")
    ap.add_argument("--prefix", default=os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda"))
    ap.add_argument("--calib", default=os.path.join(ROOT_DIR, "config", "calibration.json"))
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--start", type=float, default=6.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--mode", choices=["dynamic", "chase", "aerial"], default="dynamic")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "output", "tesla_real3d_city_jiaoda.mp4"))
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--no-pip", action="store_true")
    ap.add_argument("--no-boxes", action="store_true")
    ap.add_argument("--inspect-stills", default="")
    ap.add_argument("--verify-reproj", default="")
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
