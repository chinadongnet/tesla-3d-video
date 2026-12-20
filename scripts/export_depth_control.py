"""
Render a 100% temporally flicker-free, exact-geometry normalized inverse-depth
control video (`832x480 @ 16fps`, 81 frames = 5.06s, or 113 frames = 7.06s)
directly from the metric-depth 3D Beijing Jiaoda East Road scene's OpenGL depth buffer.

Matches Wan2.1-VACE's MiDaS/Depth-Anything inverse-depth convention:
  - White (245) = nearest foreground (Ego Tesla & close asphalt)
  - Mid-grey = surrounding vehicles, cyclists, buildings
  - Black (0) = distant sky / horizon
"""

import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import moderngl
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from make_reality_control import CleanRealityControlRenderer, eval_reality_view_camera


class ExactDepthControlRenderer(CleanRealityControlRenderer):
    """Non-MSAA FBO subclass so we can read back the exact linear float32 OpenGL depth buffer cleanly."""

    def __init__(self, scene: dict, asset_dir: str, width: int = 832, height: int = 480):
        super().__init__(scene, asset_dir=asset_dir, width=width, height=height, samples=1)
        self.tex_dep_d = self.tex_depth

    def render_exact_depth_frame(self, ego_idx, eye_local, target_local, fov_y_deg=48.0):
        # Omit spherical tree blobs from depth buffer so WanVACE renders natural bare winter branches from anchor_frame0
        saved_trees = self.scene.get("trees", [])
        self.scene["trees"] = []
        rgb_bgr, eye_w, tgt_w, fov_d = self.render_clean_control_frame(ego_idx, eye_local, target_local, fov_y_deg=fov_y_deg)
        self.scene["trees"] = saved_trees

        # Read float32 hardware depth buffer [0..1] (near=0.2, far=240.0)
        z_raw = np.frombuffer(self.tex_dep_d.read(), dtype=np.float32).reshape((self.height, self.width))
        z_raw = np.flipud(z_raw)
        near, far = 0.2, 240.0
        z_ndc = z_raw * 2.0 - 1.0
        z_lin = (2.0 * near * far) / np.maximum(far + near - z_ndc * (far - near), 1e-4)

        # Smooth MiDaS / Depth-Anything style inverse depth (near = bright white, far sky = black)
        is_sky = z_raw >= 0.9999
        inv_d = 1.0 / (z_lin + 4.0)
        # Fixed global normalization across ALL frames -> 100% flicker-free temporal stability!
        d_lo = 1.0 / (95.0 + 4.0)
        d_hi = 1.0 / (4.5 + 4.0)
        norm = np.clip((inv_d - d_lo) / (d_hi - d_lo), 0.0, 1.0)
        # Gentle gamma curve so mid-distance cars & buildings have crisp depth contrast
        norm = np.power(norm, 0.85)
        norm[is_sky] = 0.0

        dep_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        dep_bgr = cv2.cvtColor(dep_u8, cv2.COLOR_GRAY2BGR)
        return dep_bgr, rgb_bgr, eye_w, tgt_w, fov_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-json", default=os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "output", "reality_view_kit"))
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--start-offset-sec", type=float, default=0.0)
    ap.add_argument("--fixed-chase", action="store_true", help="Keep steady FSD 15 drone chase angle matching anchor_frame0.jpg")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    scene = json.load(open(args.scene_json, encoding="utf-8"))
    fps_src = float(scene["meta"]["fps"])
    ego_frames = scene["ego_frames"]
    asset_dir = os.path.dirname(os.path.abspath(args.scene_json))

    out_dep = os.path.join(args.out_dir, f"depth_{args.num_frames}f_{args.width}x{args.height}.mp4")
    out_traj = os.path.join(args.out_dir, f"camera_traj_local_{args.num_frames}f.json")

    renderer = ExactDepthControlRenderer(scene, asset_dir=asset_dir, width=args.width, height=args.height)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{args.width}x{args.height}", "-pix_fmt", "bgr24",
        "-r", str(args.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "14",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_dep,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    traj = []
    try:
        for k in range(args.num_frames):
            t_rel = args.start_offset_sec + k / float(args.fps)
            ego_idx = min(len(ego_frames) - 1, max(0, int(round(t_rel * fps_src))))
            u = 0.0 if args.fixed_chase else (k / max(1, args.num_frames - 1))
            ef = ego_frames[ego_idx]
            eye_l, tgt_l, fov = eval_reality_view_camera(u, ef["v"], ef["steer"])
            dep_bgr, _, _, _, fov_d = renderer.render_exact_depth_frame(ego_idx, eye_l, tgt_l, fov_y_deg=fov)
            proc.stdin.write(dep_bgr.tobytes())
            if k == 0:
                cv2.imwrite(os.path.join(args.out_dir, "depth_frame0.jpg"), dep_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            elif k == args.num_frames // 2:
                cv2.imwrite(os.path.join(args.out_dir, "depth_frame_mid.jpg"), dep_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            traj.append({
                "k": k, "t": round(k / float(args.fps), 4),
                "ego_idx": ego_idx, "f": ef["f"],
                "eye_l": [round(float(x), 4) for x in eye_l],
                "tgt_l": [round(float(x), 4) for x in tgt_l],
                "fov": round(float(fov_d), 3),
            })
    finally:
        if proc.stdin:
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        renderer.release()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed ({ret}): {err[-800:]}")

    with open(out_traj, "w", encoding="utf-8") as f:
        json.dump(traj, f, separators=(",", ":"))
    print(f"DEPTH_CONTROL_OK: {out_dep} ({args.num_frames}f @ {args.fps}fps) | traj -> {out_traj}")


if __name__ == "__main__":
    main()
