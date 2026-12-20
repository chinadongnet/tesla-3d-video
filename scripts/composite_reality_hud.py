"""
Stage-3 Post-Production Compositor for Tesla FSD V15 "Reality View" videos.

Takes the photorealistic video produced by Omni 1.2 (from `output/reality_view_kit/control_10s_720p.mp4`)
and composites pixel-sharp, zero-warp Tesla FSD 15 UI overlays using the exact saved 3D camera trajectory:
  - Translucent glowing FSD blue path ribbon + animated directional chevrons anchored to asphalt
  - Subtle lead-vehicle blue target arc on the road
  - Frosted-glass FSD 15 cluster, navigation card, mini-map, and synchronized 4-cam real TeslaCam PIP

Usage:
  .venv\\Scripts\\python.exe scripts\\composite_reality_hud.py ^
    --in-video "output\\reality_view_omni_raw.mp4" ^
    --out "output\\tesla_fsd15_reality_view_jiaoda.mp4"
"""

import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from fsd_hud import TeslaFSD15HUD
from real3d_renderer import sample_metric_tracks_at_frame
from renderer_gl import mat4_look_at, mat4_perspective
from sei_parser import SynchronizedTeslaClip


def _proj_pt(vp: np.ndarray, xw: float, yw: float, zw: float, w: int, h: int):
    v = vp @ np.array([xw, yw, zw, 1.0], dtype=np.float64)
    if v[3] <= 0.15:
        return None
    return (int((v[0] / v[3] * 0.5 + 0.5) * w), int((0.5 - v[1] / v[3] * 0.5) * h))


def _draw_ribbon_and_lead(img: np.ndarray, vp: np.ndarray, scene: dict, ego_idx: int, active_objs: list, t_sec: float):
    h, w = img.shape[:2]
    ego_frames = scene["ego_frames"]
    ef = ego_frames[ego_idx]
    ex, ez, psi = ef["ex"], ef["ez"], ef["psi"]
    c, s = math.cos(psi), math.sin(psi)

    # Nearest lead vehicle inside Ego lane
    lead_obj, best_lz = None, 32.0
    for obj in active_objs:
        if obj["cls"] in ("sedan", "suv", "truck", "bus"):
            dx, dz = obj["xw"] - ex, obj["zw"] - ez
            xv, zv = dx * c - dz * s, dx * s + dz * c
            if 4.0 < zv < best_lz and abs(xv) < 1.85:
                best_lz = zv
                lead_obj = obj

    # Compute exact asphalt distance span & screen-space clipping between Ego hood and lead SUV rear tires
    d_start = 3.2
    d_end = min(20.0, (best_lz - 1.2) if lead_obj is not None else 18.0)
    ego_hood_y = int(0.730 * h)   # clean clip right at Pearl White Tesla windshield/hood front edge
    lead_tire_y = int(0.602 * h)  # clean clip right under lead SUV rear tires
    if lead_obj is not None:
        lp = _proj_pt(vp, lead_obj["xw"], 0.0, lead_obj["zw"] - 1.9, w, h)
        if lp is not None:
            lead_tire_y = max(int(0.45 * h), min(ego_hood_y - 36, lp[1]))

    sc = max(1.0, w / 1920.0)
    k_blur_v = max(15, int(round(15 * sc)) | 1)
    k_blur_g = max(31, int(round(31 * sc)) | 1)
    clip_m = np.zeros((h, w), dtype=np.float32)
    clip_m[lead_tire_y:ego_hood_y, :] = 1.0
    clip_m = cv2.GaussianBlur(clip_m, (1, k_blur_v), 4.0 * sc)

    if d_end > d_start + 0.8:
        overlay = np.zeros_like(img, dtype=np.uint8)
        chev_layer = np.zeros_like(img, dtype=np.uint8)
        pts_l, pts_r = [], []
        n_steps = 24
        for ds in np.linspace(d_start, d_end, n_steps):
            px_w, pz_w = ex + ds * s, ez + ds * c
            hw = 0.76 * (1.0 - 0.14 * (ds - d_start) / max(1.0, d_end - d_start))
            pl = _proj_pt(vp, px_w + hw * c, 0.03, pz_w - hw * s, w, h)
            pr = _proj_pt(vp, px_w - hw * c, 0.03, pz_w + hw * s, w, h)
            if pl and pr:
                pts_l.append(pl); pts_r.append(pr)

        if len(pts_l) >= 2:
            cv2.fillPoly(overlay, [np.array(pts_l + pts_r[::-1], dtype=np.int32)], (255, 152, 34), cv2.LINE_AA)
            glow = cv2.GaussianBlur(overlay, (k_blur_g, k_blur_g), 10.0 * sc)
            phase = (t_sec * 3.0) % 2.4
            for ds_c in np.arange(d_start + phase, d_end - 0.9, 2.4):
                hw = 0.44 * (1.0 - 0.14 * (ds_c - d_start) / max(1.0, d_end - d_start))
                p_tip = _proj_pt(vp, ex + (ds_c + 1.0) * s, 0.04, ez + (ds_c + 1.0) * c, w, h)
                p_l = _proj_pt(vp, ex + ds_c * s + hw * c, 0.04, ez + ds_c * c - hw * s, w, h)
                p_r = _proj_pt(vp, ex + ds_c * s - hw * c, 0.04, ez + ds_c * c + hw * s, w, h)
                if p_tip and p_l and p_r:
                    cv2.polylines(chev_layer, [np.array([p_l, p_tip, p_r], dtype=np.int32)], False, (255, 234, 190), max(4, int(round(4 * sc))), cv2.LINE_AA)

            img_f = img.astype(np.float32)
            a_fill = (overlay.max(axis=2) / 255.0) * 0.42 * clip_m
            a_glow = (glow.max(axis=2) / 255.0) * 0.26 * clip_m
            a_chev = (chev_layer.max(axis=2) / 255.0) * 0.76 * clip_m
            img_f = img_f * (1.0 - a_glow[:, :, None] * 0.30) + glow.astype(np.float32) * a_glow[:, :, None]
            img_f = img_f * (1.0 - a_fill[:, :, None] * 0.48) + overlay.astype(np.float32) * a_fill[:, :, None]
            img_f = img_f * (1.0 - a_chev[:, :, None]) + chev_layer.astype(np.float32) * a_chev[:, :, None]
            img = np.clip(img_f, 0, 255).astype(np.uint8)

    if lead_obj is not None:
        arc = np.zeros_like(img, dtype=np.float32)
        cx_l = int(0.498 * w)
        k_arc = max(11, int(round(11 * sc)) | 1)
        cv2.ellipse(arc, (cx_l, lead_tire_y + int(round(4 * sc))), (int(0.036 * w), int(0.015 * h)), 0, 0, 360, (255, 165, 45), max(3, int(round(3 * sc))), cv2.LINE_AA)
        arc = cv2.GaussianBlur(arc, (k_arc, k_arc), 3.0 * sc)
        arc[: max(0, lead_tire_y - int(round(2 * sc))), :] *= 0.20
        img = np.clip(img.astype(np.float32) + arc * 0.52, 0, 255).astype(np.uint8)

    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-video", required=True)
    ap.add_argument("--scene-json", default=os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json"))
    ap.add_argument("--traj-json", default=os.path.join(ROOT_DIR, "output", "reality_view_kit", "camera_traj_10s.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--no-pip", action="store_true")
    ap.add_argument("--steady-chase", action="store_true")
    ap.add_argument("--label", default="REALITY VIEW · 实景生成")
    args = ap.parse_args()

    scene = json.load(open(args.scene_json, encoding="utf-8"))
    traj = json.load(open(args.traj_json, encoding="utf-8"))
    cap = cv2.VideoCapture(args.in_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    clip = None if args.no_pip else SynchronizedTeslaClip(scene["meta"]["clip_path"])
    hud = TeslaFSD15HUD(width=args.width, height=args.height, theme="light")
    spine = [[x["ex"], x["ez"], x["psi"], i * 0.3] for i, x in enumerate(scene["ego_frames"][::4])]

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{args.width}x{args.height}", "-pix_fmt", "bgr24",
        "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    k = 0
    try:
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            if frm.shape[1] != args.width or frm.shape[0] != args.height:
                frm = cv2.resize(frm, (args.width, args.height), interpolation=cv2.INTER_CUBIC)
            ti = min(len(traj) - 1, int(round(k * len(traj) / max(1, n_in))))
            tk = traj[ti]
            ef = scene["ego_frames"][tk["ego_idx"]]
            ex, ez, psi = ef["ex"], ef["ez"], ef["psi"]
            c, s = math.cos(psi), math.sin(psi)
            el, tl, fov = (traj[0]["eye_l"], traj[0]["tgt_l"], traj[0]["fov"]) if args.steady_chase else (tk["eye_l"], tk["tgt_l"], tk["fov"])
            eye_w = (ex + el[0] * c + el[2] * s, el[1], ez - el[0] * s + el[2] * c)
            tgt_w = (ex + tl[0] * c + tl[2] * s, tl[1], ez - tl[0] * s + tl[2] * c)
            vp = mat4_perspective(fov, args.width / float(args.height), 0.2, 240.0) @ mat4_look_at(eye_w, tgt_w)

            active = sample_metric_tracks_at_frame(scene["tracks"], ef["f"])
            counts = {
                "vehicles": sum(1 for o in active if o["cls"] in ("sedan", "suv", "truck", "bus")),
                "riders": sum(1 for o in active if o["cls"] == "rider"),
                "pedestrians": sum(1 for o in active if o["cls"] == "pedestrian"),
            }
            frm = _draw_ribbon_and_lead(frm, vp, scene, tk["ego_idx"], active, tk["t"])
            raw_frs = clip.read_at(ef["f"])[0] if clip else None
            out_frm = hud.composite(frm, ef, scene["meta"], args.label, counts, spine, active, raw_frames=raw_frs, show_pip=not args.no_pip)
            proc.stdin.write(out_frm.tobytes())
            k += 1
    finally:
        cap.release()
        if clip:
            clip.close()
        if proc.stdin:
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed ({ret}): {err[-1000:]}")
    print(f"COMPOSITE_OK: {k} frames -> {args.out}")


if __name__ == "__main__":
    main()
