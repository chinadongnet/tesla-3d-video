"""
Master Route-1 Feasibility PoC Runner & 3-Point Verification Suite
(`scripts/run_fsd15_4dgs_poc.py`).

Stages:
  1. `build_4dgs`    : Reconstruct & photometrically optimize the 4D Gaussian Scene Graph
                       (Static Ground + Multi-View 3D Urban Structures + Canonical Real-Car 3DGS)
                       across 560+ calibrated 4-camera views on RTX Blackwell CUDA.
  2. `verify_stills` : Render & inspect 3 keyframe stills (`t = 0.5s, 5.0s, 9.5s`) verifying:
                         - Test A: 70m physical forward street progression (zero treadmill freeze!)
                         - Test B: 1:1 real-vehicle correspondence against live 4-cam TeslaCam feeds
                         - Test C: Single-step NVIDIA Difix3D+ artifact restoration fidelity
  3. `render_video`  : Render full 10-second `1920x1080` FSD v15 Reality View PoC MP4s
                       (both pure native FSD v15 UI and 4-cam live GT verification edition).
"""

import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from fsd15_renderer_4dgs import FSD15WorldRenderer4DGS
from gs4d_scene_engine import build_and_optimize_4dgs_scene
from sei_parser import SynchronizedTeslaClip


def _make_4cam_gt_panel(rig, raw_frs: dict, ef: dict, out_w: int = 960, out_h: int = 540) -> np.ndarray:
    """Create a labeled 2x2 undistorted 4-camera ground-truth panel at exact timestamp `t`."""
    tw, th = out_w // 2, out_h // 2
    cams = [
        ("front", "FRONT CAM (REAL GT)"),
        ("back", "BACK CAM (REAL GT)"),
        ("left_repeater", "LEFT REPEATER (REAL GT)"),
        ("right_repeater", "RIGHT REPEATER (REAL GT)"),
    ]
    tiles = []
    for ck, lbl in cams:
        im = cv2.resize(rig.rectify_frame(ck, raw_frs[ck]), (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (tw, 26), (20, 22, 26), -1)
        cv2.putText(im, f"{lbl} | t={ef['t']:.1f}s z={ef['ez']:.1f}m", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 235, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    return np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])


def run_verify_stills(
    scene_json: str,
    gs4d_npz: str,
    calib_json: str,
    difix_dir: str,
    out_dir: str,
    use_difix: bool = True,
    hd_meta_path: str = None,
):
    os.makedirs(out_dir, exist_ok=True)
    has_difix = use_difix and os.path.exists(os.path.join(difix_dir, "unet", "diffusion_pytorch_model.safetensors"))
    print(f"[Verify-Stills] Initializing FSD15WorldRenderer4DGS (Difix3D+ active={has_difix})...", flush=True)

    renderer = FSD15WorldRenderer4DGS(
        scene_json_path=scene_json,
        gs4d_npz_path=gs4d_npz,
        calib_path=calib_json,
        difix_dir=difix_dir if has_difix else None,
        hd_meta_path=hd_meta_path,
        render_w=1280,
        render_h=720,
        out_w=1920,
        out_h=1080,
    )
    clip = SynchronizedTeslaClip(renderer.scene["meta"]["clip_path"])

    # 4 Keyframes across the full 20-second 128-meter drive (including approaching & passing under the pedestrian overpass!)
    max_sec = float(renderer.scene["ego_frames"][-1]["t"])
    key_secs = [0.8, 6.5, 13.0, 18.5] if max_sec >= 19.0 else [0.5, 5.0, 9.5]
    board_rows = []
    clip.seek_frame(int(renderer.scene["ego_frames"][0]["f"]))

    for sec in key_secs:
        ego_idx = min(len(renderer.scene["ego_frames"]) - 1, max(0, int(round(sec * renderer.fps))))
        ef = renderer.scene["ego_frames"][ego_idx]
        raw_frs, _ = clip.read_at(int(ef["f"]))

        t0 = time.time()
        res = renderer.render_frame_pair(
            ego_idx,
            raw_frs=raw_frs,
            use_difix=has_difix,
            use_ref_mosaic=True,
            show_compact_4cam=True,
        )
        dt_ms = (time.time() - t0) * 1000.0
        tag = f"t{sec:.1f}s".replace(".", "p")

        p_raw = os.path.join(out_dir, f"poc_4dgs_raw_{tag}.jpg")
        p_fin = os.path.join(out_dir, f"poc_fsd15_difix_{tag}.jpg")
        p_pip = os.path.join(out_dir, f"poc_fsd15_verified_{tag}.jpg")
        cv2.imwrite(p_raw, res["raw_4dgs_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(p_fin, res["final_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(p_pip, res["final_pip_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(
            f"  [Keyframe t={sec:4.1f}s | f={ef['f']} | world_z={ef['ez']:5.1f}m | actors={res['n_actors']:2d}] "
            f"rendered in {dt_ms:.0f} ms -> {p_fin}",
            flush=True,
        )

        gt_panel = _make_4cam_gt_panel(renderer.rig, raw_frs, ef, 960, 540)
        raw_panel = cv2.resize(res["raw_4dgs_bgr"], (960, 540), interpolation=cv2.INTER_AREA)
        cv2.rectangle(raw_panel, (0, 0), (470, 30), (20, 22, 26), -1)
        cv2.putText(raw_panel, f"4DGS + BLUE MODEL Y (RAW) | z={ef['ez']:.1f}m", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 255, 160), 1, cv2.LINE_AA)

        fin_panel = cv2.resize(res["final_bgr"], (960, 540), interpolation=cv2.INTER_AREA)
        lbl_r = "4DGS + DIFIX3D+ (1-STEP) FSD v15" if has_difix else "4DGS FSD v15 PREVIEW"
        cv2.rectangle(fin_panel, (0, 508), (520, 540), (20, 22, 26), -1)
        cv2.putText(fin_panel, f"{lbl_r} | t={sec:.1f}s | z={ef['ez']:.1f}m", (10, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (80, 200, 255), 1, cv2.LINE_AA)

        board_rows.append(np.hstack([gt_panel, raw_panel, fin_panel]))

    board_path = os.path.join(out_dir, "poc_route1_3keyframe_audit.jpg")
    cv2.imwrite(board_path, np.vstack(board_rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"[Verify-Stills] Saved 3-Keyframe 70m Progression & 1:1 Vehicle Audit Board -> {board_path}", flush=True)

    clip.close()
    renderer.release()


def run_render_video(
    scene_json: str,
    gs4d_npz: str,
    calib_json: str,
    difix_dir: str,
    out_pure_mp4: str,
    out_verified_mp4: str,
    duration_sec: float = 10.0,
    out_fps: int = 24,
    hd_meta_path: str = None,
):
    has_difix = os.path.exists(os.path.join(difix_dir, "unet", "diffusion_pytorch_model.safetensors"))
    if not has_difix:
        raise RuntimeError(f"Difix3D+ UNet weights not yet present at {difix_dir}")

    renderer = FSD15WorldRenderer4DGS(
        scene_json_path=scene_json,
        gs4d_npz_path=gs4d_npz,
        calib_path=calib_json,
        difix_dir=difix_dir,
        hd_meta_path=hd_meta_path,
        render_w=1280,
        render_h=720,
        out_w=1920,
        out_h=1080,
    )
    clip = SynchronizedTeslaClip(renderer.scene["meta"]["clip_path"])

    n_out = int(round(duration_sec * out_fps))
    max_ego_idx = min(len(renderer.scene["ego_frames"]) - 1, int(round(duration_sec * renderer.fps)))
    clip.seek_frame(int(renderer.scene["ego_frames"][0]["f"]))

    def _open_ffmpeg(out_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{renderer.out_w}x{renderer.out_h}", "-pix_fmt", "bgr24",
            "-r", str(out_fps), "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path,
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    p_pure = _open_ffmpeg(out_pure_mp4)
    p_ver = _open_ffmpeg(out_verified_mp4)

    t0 = time.time()
    prev_difix_f: np.ndarray = None
    print(f"[Render-Video] Rendering {n_out} frames ({duration_sec:.1f}s @ {out_fps}fps) with 4DGS + Difix3D+...", flush=True)
    try:
        for k in range(n_out):
            ego_idx = min(max_ego_idx, int(round(k * max_ego_idx / max(1, n_out - 1))))
            ef = renderer.scene["ego_frames"][ego_idx]
            raw_frs, _ = clip.read_at(int(ef["f"]))

            res = renderer.render_frame_pair(
                ego_idx,
                raw_frs=raw_frs,
                use_difix=True,
                use_ref_mosaic=True,
                show_compact_4cam=True,
            )
            p_pure.stdin.write(res["final_bgr"].tobytes())
            p_ver.stdin.write(res["final_pip_bgr"].tobytes())

            if (k + 1) % 24 == 0 or (k + 1) == n_out:
                el = time.time() - t0
                print(
                    f"  [Video {k+1:3d}/{n_out}] t={ef['t']:4.1f}s | z={ef['ez']:5.1f}m | "
                    f"{(k+1)/max(el, 1e-3):.2f} fps ({el/(k+1)*1000:.0f} ms/frame)",
                    flush=True,
                )
    finally:
        clip.close()
        renderer.release()
        for proc, path in ((p_pure, out_pure_mp4), (p_ver, out_verified_mp4)):
            if proc.stdin:
                proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"FFmpeg failed on {path} ({ret}): {err[-800:]}")

    print(f"[Render-Video] DONE in {time.time()-t0:.1f}s:\n  Pure FSD v15: {out_pure_mp4}\n  4-Cam Verified: {out_verified_mp4}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build_4dgs", "verify_stills", "render_video", "all"], required=True)
    ap.add_argument("--scene-json", default=os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json"))
    ap.add_argument("--calib-json", default=os.path.join(ROOT_DIR, "config", "calibration.json"))
    ap.add_argument("--gs4d-npz", default=os.path.join(ROOT_DIR, "output", "poc_route1_4dgs", "jiaoda_4dgs_clean.npz"))
    ap.add_argument("--difix-dir", default=os.path.join(ROOT_DIR, "models", "difix_ref"))
    ap.add_argument("--hd-meta", default=None, help="Optional HD rebake metadata JSON path (or 'none' to disable)")
    ap.add_argument("--stills-dir", default=os.path.join(ROOT_DIR, "output", "poc_route1_4dgs"))
    ap.add_argument("--opt-iters", type=int, default=280)
    ap.add_argument("--duration-sec", type=float, default=19.95)
    ap.add_argument("--out-pure", default=os.path.join(ROOT_DIR, "output", "tesla_fsd15_hd_rebaked_20s_blue.mp4"))
    ap.add_argument("--out-verified", default=os.path.join(ROOT_DIR, "output", "tesla_fsd15_hd_rebaked_20s_blue_verified.mp4"))
    ap.add_argument("--no-difix", action="store_true")
    args = ap.parse_args()

    if args.stage in ("build_4dgs", "all"):
        build_and_optimize_4dgs_scene(
            scene_json_path=args.scene_json,
            calib_path=args.calib_json,
            out_npz_path=args.gs4d_npz,
            poc_duration_sec=10.0,
            sweep_margin_before_sec=1.4,
            sweep_margin_after_sec=5.5,
            recon_stride=4,
            opt_iters=args.opt_iters,
        )

    if args.stage in ("verify_stills", "all"):
        run_verify_stills(
            scene_json=args.scene_json,
            gs4d_npz=args.gs4d_npz,
            calib_json=args.calib_json,
            difix_dir=args.difix_dir,
            out_dir=args.stills_dir,
            use_difix=not args.no_difix,
            hd_meta_path=args.hd_meta,
        )

    if args.stage in ("render_video", "all"):
        run_render_video(
            scene_json=args.scene_json,
            gs4d_npz=args.gs4d_npz,
            calib_json=args.calib_json,
            difix_dir=args.difix_dir,
            out_pure_mp4=args.out_pure,
            out_verified_mp4=args.out_verified,
            duration_sec=args.duration_sec,
            hd_meta_path=args.hd_meta,
            out_fps=24,
        )


if __name__ == "__main__":
    main()
