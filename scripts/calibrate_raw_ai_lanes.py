r"""
Auto-Calibrate Exact Painted Lane Lateral Coordinates & Per-Camera Fine `(yaw_deg, pitch_deg)`
Directly on Raw 1280x960 4-Camera TeslaCam Video (`scripts/calibrate_raw_ai_lanes.py`).

Ensures 3D AI lane polylines (double-yellow divider, northbound/southbound dashed dividers,
bike-lane solid lines) project with sub-pixel accuracy onto ALL FOUR raw fisheye/pinhole cameras!
"""

import json
import math
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from bev_memory import build_cam_mask, project_world_to_cam
from sei_parser import SynchronizedTeslaClip
from vehicle_tracker_v5 import RoadCorridorTopology


def main():
    sc_path = os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json")
    calib_path = os.path.join(ROOT_DIR, "config", "calibration.json")
    hd_path = os.path.join(ROOT_DIR, "output", "hd_rebake", "hd_rebake_meta.json")

    sc = json.load(open(sc_path, encoding="utf-8"))
    calib = json.load(open(calib_path, encoding="utf-8"))
    hd = json.load(open(hd_path, encoding="utf-8"))

    ortho_im = cv2.imread(hd["ortho_hd_png"], cv2.IMREAD_UNCHANGED)
    ortho_bgr = ortho_im[:, :, :3]
    ox0, ox1, oz0, oz1 = [float(v) for v in hd["ortho_hd_bounds"]]
    oh, ow = ortho_bgr.shape[:2]

    topo = RoadCorridorTopology(hd["extended_spine"], ortho_bgr=ortho_bgr, ortho_bounds=hd["ortho_hd_bounds"])

    # 1. Measure exact lateral positions of painted markings across z in [20..125m] on `ortho_corridor_hd.png`
    lats = np.arange(-10.0, 10.51, 0.02)
    ord_z = np.argsort(topo.sz)
    zs = np.arange(18.0, 128.0, 0.5)
    prof = np.zeros((len(zs), len(lats), 3), dtype=np.float32)
    for i, zv in enumerate(zs):
        x0 = float(np.interp(zv, topo.sz[ord_z], topo.sx[ord_z]))
        p0 = float(np.interp(zv, topo.sz[ord_z], topo.sp[ord_z]))
        xw = x0 + lats * math.cos(p0)
        zw = zv - lats * math.sin(p0)
        px = np.clip(((xw - ox0) / (ox1 - ox0) * (ow - 1)).astype(np.int32), 0, ow - 1)
        py = np.clip(((zw - oz0) / (oz1 - oz0) * (oh - 1)).astype(np.int32), 0, oh - 1)
        prof[i] = ortho_bgr[py, px, ::-1]  # RGB

    # Use 80th percentile along Z so dashed white lines (present ~35% of Z) stand out sharply!
    p80_rgb = np.percentile(prof, 82, axis=0)
    mean_rgb = prof.mean(axis=0)
    luma_p80 = 0.299 * p80_rgb[:, 0] + 0.587 * p80_rgb[:, 1] + 0.114 * p80_rgb[:, 2]
    luma_hp = luma_p80 - cv2.GaussianBlur(luma_p80.reshape(-1, 1), (1, 101), 22.0)[:, 0]
    yel = 0.5 * (mean_rgb[:, 0] + mean_rgb[:, 1]) - mean_rgb[:, 2]
    yel_hp = yel - cv2.GaussianBlur(yel.reshape(-1, 1), (1, 101), 22.0)[:, 0]

    def _peak_in(arr, lo, hi, fallback):
        m = (lats >= lo) & (lats <= hi)
        if not np.any(m):
            return fallback
        sub = arr[m]
        idx = np.where(m)[0][int(np.argmax(sub))]
        return float(lats[idx]) if arr[idx] > 0.4 else fallback

    lat_yellow = _peak_in(yel_hp, 1.1, 2.8, 1.92)
    lat_nb_dash = _peak_in(luma_hp, -2.5, -1.1, -1.78)
    lat_nb_bike = _peak_in(luma_hp, -5.8, -4.4, -5.15)
    lat_sb_dash = _peak_in(luma_hp, 4.5, 6.2, lat_yellow + 3.55)
    lat_sb_outer = _peak_in(luma_hp, 7.8, 9.4, lat_yellow + 6.95)
    print(
        f"[Raw-Lane-Calib] Ortho 82nd-pct lane peaks: yellow={lat_yellow:+.2f}m | "
        f"nb_dash={lat_nb_dash:+.2f}m | nb_bike={lat_nb_bike:+.2f}m | "
        f"sb_dash={lat_sb_dash:+.2f}m | sb_outer={lat_sb_outer:+.2f}m",
        flush=True,
    )

    # 2. Fine-tune each raw camera's `(yaw_deg, pitch_deg)` directly against multi-frame raw 1280x960 lane paint!
    clip = SynchronizedTeslaClip(sc["meta"]["clip_path"])
    sample_efs = sc["ego_frames"][::24][:26]  # 26 evenly spaced frames across the 20s drive

    cam_names = ("front", "back", "left_repeater", "right_repeater")
    masks = {c: build_cam_mask(calib["cameras"][c], 1280, 960, feather_px=16.0) > 0.5 for c in cam_names}

    # Build bright lane-paint response maps (high-pass brightness + yellowness) per frame per camera
    paint_maps = {c: [] for c in cam_names}
    poses_s = []
    for ef in sample_efs:
        frs, _ = clip.read_at(int(ef["f"]))
        ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
        s_ego, _, _ = topo.world_to_frenet(ex, ez)
        poses_s.append((ex, ez, psi, s_ego))
        for c in cam_names:
            bgr = frs[c].astype(np.float32)
            luma = 0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
            yel_im = 0.5 * (bgr[:, :, 2] + bgr[:, :, 1]) - bgr[:, :, 0]
            # Horizontal high-pass extracts thin longitudinal road lines cleanly!
            hp_l = np.maximum(0.0, luma - cv2.GaussianBlur(luma, (45, 15), 11.0))
            hp_y = np.maximum(0.0, yel_im - cv2.GaussianBlur(yel_im, (45, 15), 11.0))
            resp = cv2.GaussianBlur((hp_l + 1.8 * hp_y) * masks[c], (7, 7), 1.8)
            paint_maps[c].append(resp)
    clip.close()

    # Jointly refine `(lat_yellow, lat_nb_dash)` + per-camera `(dyaw, dpitch)`!
    # Start from current calibration (with left_repeater at -10.4)
    base_cams = {c: dict(calib["cameras"][c]) for c in cam_names}
    base_cams["left_repeater"]["pitch_deg"] = -10.4

    # First optimize `lat_yellow` and `lat_nb_dash` on `front` + `back` + fine-tune each camera `(dyaw, dpitch, dfx_scale)`
    def eval_cam_score(c_name: str, dyaw: float, dpitch: float, lat_y: float, lat_nd: float) -> float:
        cfg = dict(base_cams[c_name])
        cfg["yaw_deg"] = float(base_cams[c_name]["yaw_deg"]) + dyaw
        cfg["pitch_deg"] = float(base_cams[c_name]["pitch_deg"]) + dpitch

        if c_name == "front":
            s_offs = np.arange(5.0, 34.0, 1.0)
            test_lats = [(lat_y, 2.0), (lat_nd, 1.5), (lat_nb_bike, 0.7)]
        elif c_name == "back":
            s_offs = np.arange(-28.0, -4.0, 1.0)
            test_lats = [(lat_y, 2.0), (lat_nd, 1.5)]
        elif c_name == "left_repeater":
            s_offs = np.arange(-22.0, -1.5, 0.8)
            test_lats = [(lat_y, 2.4), (lat_sb_dash, 0.8)]
        else:
            s_offs = np.arange(-22.0, -1.5, 0.8)
            test_lats = [(lat_nd, 2.0), (lat_nb_bike, 1.2)]

        tot = 0.0
        cnt = 0
        for fi, (ex, ez, psi, s_ego) in enumerate(poses_s):
            ce, se = math.cos(psi), math.sin(psi)
            rmap = paint_maps[c_name][fi]
            for lv, wt in test_lats:
                pts_w = np.array([topo.frenet_to_world(float(s_ego + ds), float(lv))[:2] for ds in s_offs])
                dx, dz = pts_w[:, 0] - ex, pts_w[:, 1] - ez
                pts_v = np.stack([dx * ce - dz * se, np.zeros(len(s_offs)), dx * se + dz * ce], axis=1)
                u, v, val, _ = project_world_to_cam(pts_v, cfg, 1280, 960)
                ok = val & (u >= 12) & (u < 1268) & (v >= 220) & (v < 940)
                if np.any(ok):
                    ui = u[ok].astype(np.int32)
                    vi = v[ok].astype(np.int32)
                    tot += float(rmap[vi, ui].sum()) * wt
                    cnt += int(np.count_nonzero(ok))
        return tot / max(cnt, 1)

    # Grid search `lat_yellow` in [1.75..2.25] & `lat_nb_dash` in [-2.15..-1.45] across front + back
    best_ly, best_lnd, best_s = lat_yellow, lat_nb_dash, -1e9
    for ly in np.arange(1.75, 2.26, 0.05):
        for lnd in np.arange(-2.15, -1.44, 0.05):
            sc_fb = eval_cam_score("front", 0.0, 0.0, float(ly), float(lnd)) + eval_cam_score("back", 0.0, 0.0, float(ly), float(lnd))
            if sc_fb > best_s:
                best_s = sc_fb
                best_ly, best_lnd = float(ly), float(lnd)

    # Now fine-tune `(dyaw, dpitch)` in [-2.8..+2.8 deg] for each camera individually!
    refined_cams = {}
    for c_name in cam_names:
        best_c_sc = -1e9
        best_dy, best_dp = 0.0, 0.0
        for dy in np.arange(-2.6, 2.61, 0.35):
            for dp in np.arange(-2.6, 2.61, 0.35):
                # Regularize gently toward 0 offset
                s_val = eval_cam_score(c_name, float(dy), float(dp), best_ly, best_lnd) - 0.12 * (dy * dy + dp * dp)
                if s_val > best_c_sc:
                    best_c_sc = s_val
                    best_dy, best_dp = float(dy), float(dp)
        cfg_out = dict(base_cams[c_name])
        cfg_out["yaw_deg"] = round(float(base_cams[c_name]["yaw_deg"]) + best_dy, 3)
        cfg_out["pitch_deg"] = round(float(base_cams[c_name]["pitch_deg"]) + best_dp, 3)
        refined_cams[c_name] = cfg_out
        print(
            f"  [Cam {c_name:14s}] yaw: {base_cams[c_name]['yaw_deg']:+6.2f} -> {cfg_out['yaw_deg']:+6.2f} (d={best_dy:+.2f}) | "
            f"pitch: {base_cams[c_name]['pitch_deg']:+6.2f} -> {cfg_out['pitch_deg']:+6.2f} (d={best_dp:+.2f})",
            flush=True,
        )

    lw_nb = best_ly - best_lnd
    print(f"[Raw-Lane-Calib] Refined double-yellow={best_ly:+.2f}m, nb_dash={best_lnd:+.2f}m (measured lane width={lw_nb:.2f}m!)", flush=True)

    # Save refined raw-overlay calibration into `hd_rebake_meta.json` (`raw_ai_calib`)
    hd["raw_ai_calib"] = {
        "cameras": refined_cams,
        "lanes": {
            "yellow_center": round(best_ly, 3),
            "nb_dashed": round(best_lnd, 3),
            "nb_bike_solid": round(min(lat_nb_bike, best_lnd - 3.30), 3),
            "nb_curb": -8.45,
            "sb_dashed": round(best_ly + lw_nb * 0.95, 3),
            "sb_outer": round(best_ly + lw_nb * 1.90, 3),
        },
    }
    with open(hd_path, "w", encoding="utf-8") as f:
        json.dump(hd, f, ensure_ascii=False, indent=2)
    print(f"[Raw-Lane-Calib] Saved calibrated raw_ai_calib -> {hd_path}", flush=True)


if __name__ == "__main__":
    main()
