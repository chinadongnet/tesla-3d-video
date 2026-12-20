"""
Exact 4-Camera Rectilinear Undistortion & Metric Ray-Grid Precomputer.

Converts raw 1280x960 TeslaCam frames (pinhole front + Kannala-Brandt fisheye
back/left_repeater/right_repeater) into clean distortion-free 640x480 rectilinear
virtual pinhole views suitable for metric depth estimation (Depth-Anything-V2)
and pixel-accurate instance segmentation (YOLO11-seg).

Also precomputes:
  - Per-pixel vehicle-frame projection vectors `ray_z1` such that:
        P_veh = cam_pos + Z_cam * ray_z1[v, u]
    where Z_cam is optical-axis depth (matching Depth-Anything-V2 output convention!).
  - Exact theoretical ground-plane depth `ground_z` (for Y = 0 road plane scale anchoring).
  - Rectified car-body / mirror / license-plate validity mask `rect_mask`.
"""

import json
import math
from typing import Dict
import cv2
import numpy as np

from bev_memory import build_cam_mask, camera_basis, project_world_to_cam


# Virtual rectilinear pinhole specifications (640x480)
RECT_SPECS = {
    "front":          {"fx": 650.0, "fy": 650.0, "cx": 320.0, "cy": 240.0, "yaw_off": 0.0, "pitch_override": None},
    "back":           {"fx": 280.0, "fy": 280.0, "cx": 320.0, "cy": 240.0, "yaw_off": 0.0, "pitch_override": 23.0},
    "left_repeater":  {"fx": 335.0, "fy": 335.0, "cx": 320.0, "cy": 240.0, "yaw_off": 0.0, "pitch_override": -8.5},
    "right_repeater": {"fx": 335.0, "fy": 335.0, "cx": 320.0, "cy": 240.0, "yaw_off": 0.0, "pitch_override": -8.5},
}


class RectifiedCameraRig:
    def __init__(self, calib: dict, rect_w: int = 640, rect_h: int = 480):
        self.calib = calib
        self.rect_w = rect_w
        self.rect_h = rect_h
        self.cams: Dict[str, dict] = {}

        scale_x = rect_w / 640.0
        scale_y = rect_h / 480.0
        us = np.arange(rect_w, dtype=np.float64)
        vs = np.arange(rect_h, dtype=np.float64)
        gu, gv = np.meshgrid(us, vs)

        for cam_name in ("front", "back", "left_repeater", "right_repeater"):
            raw_cfg = calib["cameras"][cam_name]
            spec = RECT_SPECS[cam_name]
            fx_r = spec["fx"] * scale_x
            fy_r = spec["fy"] * scale_y
            cx_r = spec["cx"] * scale_x
            cy_r = spec["cy"] * scale_y

            yaw_r = raw_cfg["yaw_deg"] + spec["yaw_off"]
            pitch_r = raw_cfg["pitch_deg"] if spec["pitch_override"] is None else spec["pitch_override"]
            roll_r = 0.0  # Level roll cleanly in virtual rectilinear view

            r_vec, d_vec, f_vec = camera_basis(yaw_r, pitch_r, roll_r)
            pos = np.array(raw_cfg["pos"], dtype=np.float64)

            # Ray vectors normalized to Z_cam = 1 in virtual rectilinear camera frame
            xn = (gu - cx_r) / fx_r
            yn = (gv - cy_r) / fy_r
            ray_z1 = (
                xn[:, :, None] * r_vec[None, None, :]
                + yn[:, :, None] * d_vec[None, None, :]
                + f_vec[None, None, :]
            )  # (H, W, 3)

            # Project virtual rays at distance 10m back into the RAW calibrated camera -> exact remap LUT!
            pts_3d = pos[None, :] + 10.0 * ray_z1.reshape(-1, 3)
            u_raw, v_raw, valid_raw, _ = project_world_to_cam(pts_3d, raw_cfg, 1280, 960)
            map_x = u_raw.reshape(rect_h, rect_w).astype(np.float32)
            map_y = v_raw.reshape(rect_h, rect_w).astype(np.float32)
            val_2d = valid_raw.reshape(rect_h, rect_w)

            raw_mask = build_cam_mask(raw_cfg, 1280, 960, feather_px=24.0)
            rect_mask = cv2.remap(raw_mask, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            rect_mask = np.where(val_2d, rect_mask, 0.0).astype(np.float32)

            # Theoretical ground plane (Y = 0) optical-axis depth Z_cam
            ray_y = ray_z1[:, :, 1]
            ground_valid = (ray_y < -0.028) & (rect_mask > 0.5)
            ground_z = np.where(ground_valid, -pos[1] / np.minimum(ray_y, -1e-4), 0.0).astype(np.float32)
            ground_valid &= (ground_z > 1.8) & (ground_z < 36.0)

            self.cams[cam_name] = {
                "pos": pos.astype(np.float32),
                "r_vec": r_vec.astype(np.float32),
                "d_vec": d_vec.astype(np.float32),
                "f_vec": f_vec.astype(np.float32),
                "fx": float(fx_r),
                "fy": float(fy_r),
                "cx": float(cx_r),
                "cy": float(cy_r),
                "map_x": map_x,
                "map_y": map_y,
                "rect_mask": rect_mask,
                "ray_z1": ray_z1.astype(np.float32),
                "ground_z": ground_z,
                "ground_valid": ground_valid,
            }

    def rectify_frame(self, cam_name: str, raw_bgr: np.ndarray) -> np.ndarray:
        c = self.cams[cam_name]
        return cv2.remap(raw_bgr, c["map_x"], c["map_y"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    def project_veh_to_rect(self, cam_name: str, pts_veh: np.ndarray):
        """Project vehicle-frame 3D points (N, 3) into rectified pixel coords (u, v, z_cam)."""
        c = self.cams[cam_name]
        rel = pts_veh - c["pos"][None, :]
        xc = rel @ c["r_vec"]
        yc = rel @ c["d_vec"]
        zc = rel @ c["f_vec"]
        zc_s = np.maximum(zc, 0.05)
        u = c["cx"] + c["fx"] * (xc / zc_s)
        v = c["cy"] + c["fy"] * (yc / zc_s)
        return u, v, zc


if __name__ == "__main__":
    import os
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root_dir, "config", "calibration.json"), "r", encoding="utf-8") as f:
        calib = json.load(f)
    rig = RectifiedCameraRig(calib, 640, 480)
    sc = os.path.join(root_dir, "output", "calibration_debug")
    os.makedirs(sc, exist_ok=True)
    tiles = []
    for c in ("front", "back", "left_repeater", "right_repeater"):
        raw = cv2.imread(os.path.join(sc, f"clip1_{c}.jpg"))
        rect = rig.rectify_frame(c, raw)
        cv2.putText(rect, f"RECT {c}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(rect)
    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    out = os.path.join(sc, "rectified_4cam_check.jpg")
    cv2.imwrite(out, grid)
    print(f"Saved rectified 4-cam check -> {out}")
