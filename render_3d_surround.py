"""
Tesla 3D Surround-View Video Synthesizer (RTX GPU ModernGL + NVENC).

Synthesizes a 3D 360-degree surround-view video ("Tesla 3D全景影像 + 透明底盘")
from synchronized 4-camera TeslaCam MP4 clips (front, back, left_repeater,
right_repeater) and per-frame SEI protobuf telemetry.

Usage:
  python render_3d_surround.py --clip "F:\\TeslaCam\\SavedClips\\2026-10-02_12-43-14\\2026-10-02_12-42-00" --start 13 --duration 24 --out output/tesla_3d_turn.mp4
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

# Ensure src/ is importable
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from hud import TeslaHUD
from renderer_gl import Tesla3DSurroundRenderer
from sei_parser import SynchronizedTeslaClip


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def evaluate_camera_rig(mode: str, t_rel: float, duration: float):
    """
    Returns (eye_pos, target_pos, fov_deg, car_opacity, xray_mode, mode_label).
    Spherical coordinates around car:
      az_deg = 180 -> behind car looking forward (+Z)
      az_deg = 0   -> in front of car looking backward (-Z)
      az_deg = +90 -> on left side (+X)
      elev_deg     -> pitch angle above ground (0..85)
    """
    u = max(0.0, min(1.0, t_rel / max(duration, 1e-3)))

    if mode == "chase":
        az, el, rad, tz, fov, op, xr = 180.0, 26.0, 7.6, 1.8, 48.0, 1.0, 0.0
        lbl = "3D CHASE VIEW"
    elif mode == "topdown":
        az, el, rad, tz, fov, op, xr = 180.0, 74.0, 11.2, 0.3, 46.0, 1.0, 0.0
        lbl = "3D BIRD'S-EYE VIEW"
    elif mode == "transparent":
        az, el, rad, tz, fov, op, xr = 160.0 + 40.0 * math.sin(u * math.pi * 2.0), 58.0, 8.8, 0.2, 46.0, 0.34, 0.85
        lbl = "透明底盘 TRANSPARENT CHASSIS"
    elif mode == "orbit":
        az = 180.0 - 360.0 * u
        el = 30.0 + 10.0 * math.sin(u * math.pi * 2.0)
        rad = 8.4
        tz = 0.2
        fov = 48.0
        op, xr = 1.0, 0.0
        lbl = "360° ORBITAL VIEW"
    else:
        # Cinematic showcase choreography across normalized timeline u in [0..1]
        # Keyframes: (u, az_deg, elev_deg, radius_m, target_z, fov_deg, opacity, xray, label)
        kfs = [
            (0.00, 180.0, 24.0,  7.4, 1.9, 48.0, 1.00, 0.00, "3D CHASE VIEW · 后视跟随"),
            (0.14, 170.0, 25.0,  7.6, 1.6, 48.0, 1.00, 0.00, "3D CHASE VIEW · 后视跟随"),
            (0.28,  98.0, 28.0,  8.5, 0.2, 48.0, 1.00, 0.00, "360° ORBIT · 环绕全景"),
            (0.42,   5.0, 29.0,  8.6, -0.3, 48.0, 1.00, 0.00, "360° ORBIT · 前视环绕"),
            (0.56, -85.0, 32.0,  8.5, 0.2, 48.0, 1.00, 0.00, "360° ORBIT · 侧方环绕"),
            (0.68, -160.0, 62.0, 10.2, 0.2, 46.0, 0.34, 0.88, "TRANSPARENT CHASSIS · 透明底盘"),
            (0.82, -198.0, 64.0, 10.2, 0.2, 46.0, 0.34, 0.88, "TRANSPARENT CHASSIS · 透明底盘"),
            (0.92, -180.0, 27.0,  7.8, 1.6, 48.0, 1.00, 0.00, "3D CHASE VIEW · 全景巡航"),
            (1.00, -180.0, 25.0,  7.5, 1.8, 48.0, 1.00, 0.00, "3D CHASE VIEW · 全景巡航"),
        ]
        i = 0
        while i < len(kfs) - 2 and u > kfs[i + 1][0]:
            i += 1
        k0, k1 = kfs[i], kfs[i + 1]
        lt = _smoothstep((u - k0[0]) / max(1e-5, k1[0] - k0[0]))
        az  = _lerp(k0[1], k1[1], lt)
        el  = _lerp(k0[2], k1[2], lt)
        rad = _lerp(k0[3], k1[3], lt)
        tz  = _lerp(k0[4], k1[4], lt)
        fov = _lerp(k0[5], k1[5], lt)
        op  = _lerp(k0[6], k1[6], lt)
        xr  = _lerp(k0[7], k1[7], lt)
        lbl = k0[8] if lt < 0.5 else k1[8]

    az_r = math.radians(az)
    el_r = math.radians(el)
    cx = rad * math.cos(el_r) * math.sin(az_r)
    cy = max(0.6, rad * math.sin(el_r) + 0.45)
    cz = rad * math.cos(el_r) * math.cos(az_r)
    return (cx, cy, cz), (0.0, 0.55, tz), fov, op, xr, lbl


def open_ffmpeg_writer(out_path: str, width: int, height: int, fps: float, use_nvenc: bool = False):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    enc_args = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-b:v", "0"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24",
        "-r", f"{fps:.3f}",
        "-i", "-",
        *enc_args,
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def render_clip(args):
    with open(args.calib, "r", encoding="utf-8") as f:
        calib = json.load(f)

    clip = SynchronizedTeslaClip(args.clip)
    fps = clip.fps
    print(f"[Tesla3D] Loaded {clip.event_meta.get('clip_name', '')}: {clip.total_frames} frames @ {fps:.2f} fps ({clip.duration_sec:.1f}s)")

    start_sec = max(0.0, args.start)
    end_sec = min(clip.duration_sec - 0.1, start_sec + args.duration)
    warmup_start_sec = max(0.0, start_sec - args.warmup)

    f_warmup = int(round(warmup_start_sec * fps))
    f_start = int(round(start_sec * fps))
    f_end = int(round(end_sec * fps))
    total_out_frames = max(1, f_end - f_start)

    # Build clean HUD metadata subtitle
    ev = clip.event_meta
    city = ev.get("city", "")
    street = ev.get("street", "")
    clip_nm = ev.get("clip_name", "").replace("_", " ")
    loc_parts = [p for p in (city, street) if p]
    meta_text = f"{' · '.join(loc_parts)}  |  {clip_nm}" if loc_parts else clip_nm

    renderer = Tesla3DSurroundRenderer(calib, width=args.width, height=args.height, bev_res=768, bev_extent_m=18.0, samples=4)
    hud = TeslaHUD(width=args.width, height=args.height)

    # 1. Warmup pass to pre-populate Temporal BEV Ground Memory ("记忆路面 / 透明底盘")
    clip.seek_frame(f_warmup)
    dt = 1.0 / fps
    if f_start > f_warmup:
        print(f"[Tesla3D] Warming up GPU temporal ground memory ({f_start - f_warmup} frames)...")
        for fidx in range(f_warmup, f_start):
            frs, tel = clip.read_at(fidx)
            if frs is None:
                break
            renderer.update_frame(frs, tel, dt)

    # 2. Inspection stills mode (renders 6 diverse angles on one representative frame or across timeline)
    if args.inspect_stills:
        os.makedirs(args.inspect_stills, exist_ok=True)
        # Render at 6 normalized points along the clip
        sample_us = [0.05, 0.25, 0.42, 0.56, 0.75, 0.92]
        sample_frames = {f_start + int(u * (total_out_frames - 1)): u for u in sample_us}
        last_needed = max(sample_frames.keys())
        t0 = time.time()
        for fidx in range(f_start, last_needed + 1):
            frs, tel = clip.read_at(fidx)
            if frs is None:
                break
            renderer.update_frame(frs, tel, dt)
            if fidx in sample_frames:
                u = sample_frames[fidx]
                t_rel = (fidx - f_start) / fps
                eye, tgt, fov, op, xr, lbl = evaluate_camera_rig(args.mode, t_rel, end_sec - start_sec)
                img = renderer.render_view(eye, tgt, tel, fidx / fps, fov_y_deg=fov, car_opacity=op, xray_mode=xr, show_guides=not args.no_guides)
                if not args.no_hud:
                    img = hud.composite(img, tel, lbl, fidx / fps, meta_text=meta_text, raw_frames=frs, show_pip=not args.no_pip)
                out_jpg = os.path.join(args.inspect_stills, f"still_u{int(u*100):02d}_f{fidx}.jpg")
                cv2.imwrite(out_jpg, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                print(f"  Saved {out_jpg} ({lbl}, v={tel.speed_kmh:.1f}km/h, steer={tel.steering_deg:.1f}deg)")
        print(f"[Tesla3D] Inspection stills finished in {time.time() - t0:.2f}s")
        renderer.release()
        clip.close()
        return

    # 3. Full MP4 video render via FFmpeg NVENC pipe
    print(f"[Tesla3D] Rendering {total_out_frames} frames ({args.width}x{args.height} @ {fps:.2f}fps, mode={args.mode}) -> {args.out}")
    proc = open_ffmpeg_writer(args.out, args.width, args.height, fps, use_nvenc=args.nvenc)
    t0 = time.time()
    rendered = 0

    try:
        for fidx in range(f_start, f_end):
            frs, tel = clip.read_at(fidx)
            if frs is None:
                break
            renderer.update_frame(frs, tel, dt)

            t_rel = (fidx - f_start) / fps
            eye, tgt, fov, op, xr, lbl = evaluate_camera_rig(args.mode, t_rel, end_sec - start_sec)
            img = renderer.render_view(
                eye, tgt, tel, fidx / fps,
                fov_y_deg=fov, car_opacity=op, xray_mode=xr,
                show_guides=not args.no_guides,
            )
            if not args.no_hud:
                img = hud.composite(img, tel, lbl, fidx / fps, meta_text=meta_text, raw_frames=frs, show_pip=not args.no_pip)

            proc.stdin.write(img.tobytes())
            rendered += 1
            if rendered % 120 == 0 or rendered == total_out_frames:
                el = time.time() - t0
                print(f"  [{rendered:4d}/{total_out_frames}] {rendered / max(el, 1e-3):.1f} fps | {lbl}")
    finally:
        if proc.stdin:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        renderer.release()
        clip.close()

    if ret != 0:
        print(f"[ERROR] FFmpeg exited with code {ret}:\n{stderr_out[-1200:]}")
        sys.exit(ret)

    el = time.time() - t0
    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[Tesla3D] DONE! Rendered {rendered} frames in {el:.2f}s ({rendered / max(el, 1e-3):.1f} fps) -> {args.out} ({sz_mb:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description="Tesla 3D Surround-View Video Synthesizer")
    ap.add_argument("--clip", required=True, help="TeslaCam clip directory, base path, or *-front.mp4")
    ap.add_argument("--calib", default=os.path.join(ROOT_DIR, "config", "calibration.json"), help="Calibration JSON path")
    ap.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    ap.add_argument("--duration", type=float, default=25.0, help="Duration in seconds")
    ap.add_argument("--warmup", type=float, default=3.0, help="BEV memory warmup lead-in seconds")
    ap.add_argument("--mode", choices=["cinematic", "chase", "orbit", "topdown", "transparent"], default="cinematic")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "output", "tesla_3d_surround.mp4"))
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--no-pip", action="store_true")
    ap.add_argument("--no-guides", action="store_true")
    ap.add_argument("--nvenc", action="store_true", help="Use h264_nvenc instead of libx264")
    ap.add_argument("--inspect-stills", default="", help="If set, export 6 keyframe JPEGs to this folder instead of encoding MP4")
    args = ap.parse_args()
    render_clip(args)


if __name__ == "__main__":
    main()
