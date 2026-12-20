"""
Tesla Real-World 3D Map + Accurate Metric-Depth 3D FSD Video Synthesizer (V2).

End-to-end RTX Blackwell CUDA + ModernGL EWA 3D Gaussian Splatting pipeline:
  1. Undistorts all 4 TeslaCam cameras (front, back, left_repeater, right_repeater)
     into distortion-free rectilinear pinhole cameras
  2. Runs Depth-Anything-V2-Metric-Outdoor + Mask2Former-Cityscapes-Panoptic (FP16 CUDA)
     with exact road-plane metric depth anchoring across all 4 cameras
  3. Reconstructs the REAL static 3D world:
       - 2048x2048 Real-World Global Ground Orthophoto (real road, lane lines, curbs)
       - ~1M Multi-View Voxel-Fused Photorealistic 3D Oriented Gaussian Surfels
         (real buildings, shopfronts, overpass bridges, trees, poles)
  4. Extracts accurate metric 3D point clouds per segmented vehicle/rider/pedestrian
     -> fits accurate 3D centers, heights, headings, and real paint colors
  5. Renders 1080p 36fps Real-World 3D Map + FSD Path + Ego Tesla + Fitted 3D Vehicles
     via Two-Pass Botsch-Kobbelt EWA 3D Gaussian Surface Splatting on RTX GPU!

Usage:
  .venv\\Scripts\\python.exe render_real3d_fsd.py ^
    --clip "F:\\TeslaCam\\SavedClips\\2026-12-13_16-08-15\\2026-12-13_16-06-46" ^
    --prefix "output\\real3d_jiaoda" --start 6 --duration 20 ^
    --out "output\\tesla_real3d_jiaoda.mp4"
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
from real3d_reconstruct import reconstruct_real_3d_world
from real3d_renderer import RealWorld3DFSDRenderer, sample_metric_tracks_at_frame
from sei_parser import SynchronizedTeslaClip


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def evaluate_real3d_camera(mode: str, u: float, speed_mps: float, steer_deg: float):
    spd_zoom = min(1.0, abs(speed_mps) / 18.0) * 1.8
    steer_x = float(np.clip(-steer_deg * 0.015, -1.6, 1.6))

    if mode == "chase":
        return (0.0, 5.4 + spd_zoom * 0.5, -9.2 - spd_zoom), (steer_x, 1.0, 14.0), 48.0, "REAL 3D · FSD 驾驶视界"
    if mode == "aerial":
        return (-5.5, 19.0, -16.0), (0.0, 1.0, 10.0), 46.0, "REAL 3D · 实景世界地图"

    # Cinematic Real-World 3D Map choreography:
    # FSD Chase -> Rising 3D Aerial World-Map Sweep (right & left) -> Back to Chase!
    kfs = [
        (0.00, 180.0, 26.0, 10.2, 13.5, 48.0, "REAL 3D · 实景 FSD 视界"),
        (0.22, 180.0, 27.0, 10.4, 13.5, 48.0, "REAL 3D · 实景 FSD 视界"),
        (0.36, 152.0, 40.0, 15.5, 10.0, 47.0, "REAL 3D MAP · 实景三维地图"),
        (0.50, 180.0, 54.0, 21.0,  9.5, 46.0, "REAL 3D MAP · 高空实景俯瞰"),
        (0.64, 208.0, 38.0, 15.0, 10.0, 47.0, "REAL 3D MAP · 街区三维环绕"),
        (0.78, 180.0, 27.5, 10.5, 13.5, 48.0, "REAL 3D · 实景 FSD 视界"),
        (1.00, 180.0, 26.5, 10.2, 13.5, 48.0, "REAL 3D · 实景 FSD 视界"),
    ]
    i = 0
    while i < len(kfs) - 2 and u > kfs[i + 1][0]:
        i += 1
    k0, k1 = kfs[i], kfs[i + 1]
    lt = _smoothstep((u - k0[0]) / max(1e-5, k1[0] - k0[0]))
    az = _lerp(k0[1], k1[1], lt)
    el = _lerp(k0[2], k1[2], lt)
    rad = _lerp(k0[3], k1[3], lt) + spd_zoom * 0.6
    tz = _lerp(k0[4], k1[4], lt) + spd_zoom * 1.0
    fov = _lerp(k0[5], k1[5], lt)
    lbl = k0[6] if lt < 0.5 else k1[6]

    az_r, el_r = math.radians(az), math.radians(el)
    eye = (
        rad * math.cos(el_r) * math.sin(az_r),
        max(2.0, rad * math.sin(el_r) + 0.9),
        rad * math.cos(el_r) * math.cos(az_r),
    )
    tgt = (steer_x * 0.6, 1.0, tz)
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
    json_path = f"{args.prefix}_scene.json"
    npz_path = f"{args.prefix}_world.npz"

    if args.recompute or not (os.path.exists(json_path) and os.path.exists(npz_path)):
        if not args.clip:
            raise ValueError("Provide --clip to run 3D reconstruction.")
        reconstruct_real_3d_world(
            clip_path=args.clip,
            calib_path=args.calib,
            out_prefix=args.prefix,
            start_sec=args.start,
            duration_sec=args.duration,
            stride=args.stride,
            depth_model_id=args.depth_model,
            seg_model_id=args.seg_model,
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

    raw_clip = None
    if not args.no_pip and not args.no_hud:
        clip_src = args.clip if args.clip else meta["clip_path"]
        raw_clip = SynchronizedTeslaClip(clip_src)
        raw_clip.seek_frame(ego_frames[0]["f"])

    renderer = RealWorld3DFSDRenderer(scene, npz_path, width=args.width, height=args.height)
    hud = TeslaFSD15HUD(width=args.width, height=args.height, theme="light")

    if args.inspect_stills:
        os.makedirs(args.inspect_stills, exist_ok=True)
        for u in (0.06, 0.24, 0.38, 0.50, 0.64, 0.86):
            idx = min(n_frames - 1, int(u * (n_frames - 1)))
            ef = ego_frames[idx]
            eye, tgt, fov, lbl = evaluate_real3d_camera(args.mode, u, ef["v"], ef["steer"])
            img, counts = renderer.render_frame(idx, eye, tgt, fov_y_deg=fov, show_3d_boxes=not args.no_boxes)
            raw_frs = raw_clip.read_at(ef["f"])[0] if raw_clip else None
            if not args.no_hud:
                active = sample_metric_tracks_at_frame(tracks, ef["f"])
                img = hud.composite(img, ef, meta, lbl, counts, spine, active, raw_frames=raw_frs, show_pip=not args.no_pip)
            out_p = os.path.join(args.inspect_stills, f"real3d_u{int(u*100):02d}.jpg")
            cv2.imwrite(out_p, img, [cv2.IMWRITE_JPEG_QUALITY, 93])
            print(f"  Saved {out_p} | {lbl} | counts={counts}")
        renderer.release()
        if raw_clip:
            raw_clip.close()
        return

    print(f"[Real3D-Render] Rendering {n_frames} frames ({args.width}x{args.height} @ {fps:.2f}fps) -> {args.out}")
    proc = open_ffmpeg_writer(args.out, args.width, args.height, fps)
    t0 = time.time()
    try:
        for idx in range(n_frames):
            ef = ego_frames[idx]
            u = idx / max(1, n_frames - 1)
            eye, tgt, fov, lbl = evaluate_real3d_camera(args.mode, u, ef["v"], ef["steer"])
            img, counts = renderer.render_frame(idx, eye, tgt, fov_y_deg=fov, show_3d_boxes=not args.no_boxes)
            raw_frs = raw_clip.read_at(ef["f"])[0] if raw_clip else None
            if not args.no_hud:
                active = sample_metric_tracks_at_frame(tracks, ef["f"])
                img = hud.composite(img, ef, meta, lbl, counts, spine, active, raw_frames=raw_frs, show_pip=not args.no_pip)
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
    print(f"[Real3D-Render] DONE! {n_frames} frames in {el:.2f}s ({n_frames/max(el,1e-3):.1f} fps) -> {args.out} ({mb:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description="Tesla Real-World 3D Gaussian Surfel + Metric-Depth FSD Synthesizer")
    ap.add_argument("--clip", default="")
    ap.add_argument("--prefix", default=os.path.join(ROOT_DIR, "output", "real3d_jiaoda"))
    ap.add_argument("--calib", default=os.path.join(ROOT_DIR, "config", "calibration.json"))
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--start", type=float, default=6.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--stride", type=int, default=9)
    ap.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf")
    ap.add_argument("--seg-model", default="nvidia/segformer-b2-finetuned-cityscapes-1024-1024")
    ap.add_argument("--mode", choices=["dynamic", "chase", "aerial"], default="dynamic")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "output", "tesla_real3d_jiaoda.mp4"))
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--no-pip", action="store_true")
    ap.add_argument("--no-boxes", action="store_true")
    ap.add_argument("--inspect-stills", default="")
    ap.add_argument("--verify-reproj", default="")
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
