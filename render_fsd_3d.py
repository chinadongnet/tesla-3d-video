"""
Tesla FSD 15 Style 3D World Visualization Video Synthesizer.

End-to-end CLI pipeline:
  1. Parses synchronized 4-camera TeslaCam video + 36Hz SEI telemetry
  2. Runs 4-camera YOLO11 + calibrated 3D localization + global zero-phase multi-object
     tracking + BEV lane/crosswalk extraction + roadside 3D city building & tree mapping
  3. Renders 1080p MSAA Tesla FSD 15 style 3D World Map video on native NVIDIA RTX GPU
     (Light or Dark theme, dynamic speed-adaptive FSD camera + smooth 3D map orbit)
  4. Encodes MP4 via hardware NVIDIA NVENC (`h264_nvenc`)

Usage:
  python render_fsd_3d.py --clip "F:\\TeslaCam\\SavedClips\\2026-12-13_16-08-15\\2026-12-13_16-06-46" --start 6 --duration 20 --out output/tesla_fsd15_jiaoda.mp4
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
from fsd_perception import build_fsd_world_scene
from fsd_renderer import TeslaFSDWorldRenderer, sample_tracks_at_frame
from sei_parser import SynchronizedTeslaClip


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def evaluate_fsd_camera(mode: str, u: float, speed_mps: float, steer_deg: float):
    """
    Returns (eye_local, target_local, fov_deg, mode_label) in Ego Vehicle Coordinates
    (+X left, +Y up, +Z forward).
    """
    # Speed-adaptive zoom (just like real Tesla FSD pulling back smoothly at higher speeds!)
    spd_zoom = min(1.0, abs(speed_mps) / 18.0) * 2.2
    # Gentle steering look-ahead shift toward turn direction
    steer_look_x = float(np.clip(-steer_deg * 0.015, -1.8, 1.8))

    if mode == "fsd_follow":
        eye = (0.0, 5.2 + spd_zoom * 0.6, -8.8 - spd_zoom)
        tgt = (steer_look_x, 0.7, 13.5 + spd_zoom * 2.5)
        return eye, tgt, 46.0, "FSD 15 FOLLOW"

    if mode == "fsd_map":
        eye = (-3.5, 16.5 + spd_zoom * 1.4, -14.0 - spd_zoom)
        tgt = (0.0, 0.5, 9.0)
        return eye, tgt, 44.0, "3D WORLD MAP"

    if mode == "fsd_orbit":
        az = math.radians(180.0 - 360.0 * u)
        el = math.radians(32.0 + 10.0 * math.sin(u * math.pi * 2.0))
        r = 12.0 + spd_zoom * 0.6
        eye = (r * math.cos(el) * math.sin(az), r * math.sin(el) + 1.0, r * math.cos(el) * math.cos(az))
        tgt = (0.0, 0.8, 3.0 * math.cos(az - math.pi))
        return eye, tgt, 46.0, "360° FSD ORBIT"

    # Default: fsd_dynamic (Authentic Tesla FSD 15 driving view + graceful 3D touchscreen world-map sweeps!)
    # Keyframes: (u, az_deg, elev_deg, radius_m, tgt_z, fov, label)
    # Note: az=180 is directly behind car; az=152 is right-rear 3/4; az=208 is left-rear 3/4
    kfs = [
        (0.00, 180.0, 27.0, 10.2, 13.5, 46.0, "FSD 15 · 3D 驾驶视界"),
        (0.24, 180.0, 28.0, 10.5, 13.5, 46.0, "FSD 15 · 3D 驾驶视界"),
        (0.36, 148.0, 38.0, 14.2,  8.5, 45.0, "3D WORLD MAP · 全景地图"),
        (0.50, 180.0, 52.0, 18.5,  8.0, 44.0, "3D WORLD MAP · 俯瞰街区"),
        (0.64, 214.0, 36.0, 13.8,  8.5, 45.0, "3D WORLD MAP · 环绕视角"),
        (0.76, 180.0, 27.5, 10.4, 13.5, 46.0, "FSD 15 · 3D 驾驶视界"),
        (1.00, 180.0, 27.0, 10.2, 13.5, 46.0, "FSD 15 · 3D 驾驶视界"),
    ]
    i = 0
    while i < len(kfs) - 2 and u > kfs[i + 1][0]:
        i += 1
    k0, k1 = kfs[i], kfs[i + 1]
    lt = _smoothstep((u - k0[0]) / max(1e-5, k1[0] - k0[0]))
    az = _lerp(k0[1], k1[1], lt)
    el = _lerp(k0[2], k1[2], lt)
    rad = _lerp(k0[3], k1[3], lt) + spd_zoom * 0.7
    tz = _lerp(k0[4], k1[4], lt) + spd_zoom * 1.2
    fov = _lerp(k0[5], k1[5], lt)
    lbl = k0[6] if lt < 0.5 else k1[6]

    az_r = math.radians(az)
    el_r = math.radians(el)
    eye = (
        rad * math.cos(el_r) * math.sin(az_r),
        max(1.8, rad * math.sin(el_r) + 0.8),
        rad * math.cos(el_r) * math.cos(az_r),
    )
    tgt = (steer_look_x * 0.65, 0.75, tz)
    return eye, tgt, fov, lbl


def open_ffmpeg_writer(out_path: str, width: int, height: int, fps: float, use_nvenc: bool = False):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    enc = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-b:v", "0"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24",
        "-r", f"{fps:.3f}", "-i", "-",
        *enc, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def run_pipeline(args):
    # 1. Load cached 3D World Scene JSON or run full 4-cam perception now
    if args.scene_json and os.path.exists(args.scene_json) and not args.recompute:
        print(f"[FSD-15] Loading cached 3D World Scene: {args.scene_json}")
        with open(args.scene_json, "r", encoding="utf-8") as f:
            scene = json.load(f)
    else:
        if not args.clip:
            raise ValueError("Must specify --clip when --scene-json does not yet exist.")
        scene = build_fsd_world_scene(
            clip_path=args.clip,
            calib_path=args.calib,
            start_sec=args.start,
            duration_sec=args.duration,
            detect_stride=args.stride,
            yolo_weights=args.yolo,
            cache_json=args.scene_json if args.scene_json else None,
        )

    meta = scene["meta"]
    fps = float(meta["fps"])
    ego_frames = scene["ego_frames"]
    n_frames = len(ego_frames)
    spine = scene["road_spine"]
    tracks = scene["tracks"]

    # Open raw 4-camera clip if PIP is enabled
    raw_clip = None
    if not args.no_pip and not args.no_hud:
        clip_src = args.clip if args.clip else meta["clip_path"]
        raw_clip = SynchronizedTeslaClip(clip_src)
        raw_clip.seek_frame(ego_frames[0]["f"])

    renderer = TeslaFSDWorldRenderer(scene, width=args.width, height=args.height, theme=args.theme, samples=4)
    hud = TeslaFSD15HUD(width=args.width, height=args.height, theme=args.theme)

    # 2. Inspection stills mode
    if args.inspect_stills:
        os.makedirs(args.inspect_stills, exist_ok=True)
        sample_us = [0.05, 0.25, 0.42, 0.52, 0.68, 0.88]
        for u in sample_us:
            idx = min(n_frames - 1, int(u * (n_frames - 1)))
            ef = ego_frames[idx]
            eye, tgt, fov, lbl = evaluate_fsd_camera(args.mode, u, ef["v"], ef["steer"])
            img, counts = renderer.render_frame(idx, eye, tgt, fov_y_deg=fov)
            raw_frs = None
            if raw_clip is not None:
                raw_frs, _ = raw_clip.read_at(ef["f"])
            if not args.no_hud:
                active_objs = sample_tracks_at_frame(tracks, ef["f"])
                img = hud.composite(img, ef, meta, lbl, counts, spine, active_objs, raw_frames=raw_frs, show_pip=not args.no_pip)
            out_p = os.path.join(args.inspect_stills, f"fsd15_{args.theme}_u{int(u*100):02d}.jpg")
            cv2.imwrite(out_p, img, [cv2.IMWRITE_JPEG_QUALITY, 93])
            print(f"  Saved {out_p} | {lbl} | counts={counts}")
        renderer.release()
        if raw_clip:
            raw_clip.close()
        return

    # 3. Full 1080p MP4 Render via RTX ModernGL + NVENC
    print(f"[FSD-15] Rendering {n_frames} frames ({args.width}x{args.height} @ {fps:.2f}fps, theme={args.theme}, mode={args.mode}) -> {args.out}")
    proc = open_ffmpeg_writer(args.out, args.width, args.height, fps, use_nvenc=args.nvenc)
    t0 = time.time()

    try:
        for idx in range(n_frames):
            ef = ego_frames[idx]
            u = idx / max(1, n_frames - 1)
            eye, tgt, fov, lbl = evaluate_fsd_camera(args.mode, u, ef["v"], ef["steer"])
            img, counts = renderer.render_frame(idx, eye, tgt, fov_y_deg=fov)

            raw_frs = None
            if raw_clip is not None:
                raw_frs, _ = raw_clip.read_at(ef["f"])
            if not args.no_hud:
                active_objs = sample_tracks_at_frame(tracks, ef["f"])
                img = hud.composite(img, ef, meta, lbl, counts, spine, active_objs, raw_frames=raw_frs, show_pip=not args.no_pip)

            proc.stdin.write(img.tobytes())
            if (idx + 1) % 120 == 0 or idx + 1 == n_frames:
                el = time.time() - t0
                print(f"  [{idx+1:4d}/{n_frames}] {(idx+1)/max(el,1e-3):.1f} fps | {lbl} | {counts}")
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
    print(f"[FSD-15] DONE! {n_frames} frames in {el:.2f}s ({n_frames/max(el,1e-3):.1f} fps) -> {args.out} ({mb:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description="Tesla FSD 15 Style 3D World Map Video Synthesizer")
    ap.add_argument("--clip", default="", help="TeslaCam clip directory, base path, or *-front.mp4")
    ap.add_argument("--scene-json", default="", help="Optional path to save/load reconstructed 3D World Scene JSON")
    ap.add_argument("--recompute", action="store_true", help="Force re-running 4-cam perception even if scene-json exists")
    ap.add_argument("--calib", default=os.path.join(ROOT_DIR, "config", "calibration.json"))
    ap.add_argument("--start", type=float, default=6.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--stride", type=int, default=3, help="Perception frame stride (3 = 12Hz detection -> 36Hz smoothed)")
    ap.add_argument("--yolo", default="yolo11s.pt", help="YOLO weights (yolo11n.pt / yolo11s.pt / yolo11m.pt)")
    ap.add_argument("--theme", choices=["light", "dark"], default="light")
    ap.add_argument("--mode", choices=["fsd_dynamic", "fsd_follow", "fsd_map", "fsd_orbit"], default="fsd_dynamic")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "output", "tesla_fsd15_3d.mp4"))
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--no-pip", action="store_true")
    ap.add_argument("--nvenc", action="store_true", help="Use h264_nvenc instead of libx264")
    ap.add_argument("--inspect-stills", default="")
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
