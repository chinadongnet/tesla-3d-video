"""
Tesla 4-Camera Geometric Calibration & Bird's-Eye-View Verification Tool.

Coordinate System (Right-Handed, Y-up, meters):
  +X : Left of vehicle
  +Y : Up (ground plane is Y = 0)
  +Z : Forward (direction of travel)

Origin (0, 0, 0) is the center of the Tesla footprint on the ground plane.
"""

import json
import math
import os
import cv2
import numpy as np


DEFAULT_CALIBRATION = {
    "vehicle": {
        "length": 4.72,
        "width": 1.85,
        "wheelbase": 2.88,
        "height": 1.45,
        "steering_ratio": 14.5,
    },
    "cameras": {
        "front": {
            "model": "pinhole",
            "pos": [0.0, 1.32, 0.55],
            "yaw_deg": 0.0,
            "pitch_deg": 1.5,
            "roll_deg": 0.0,
            "fx": 1350.0,
            "fy": 1350.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.05,
            "k2": 0.0,
            # Valid normalized ROI [u_min, u_max, v_min, v_max] + polygon exclusions (normalized)
            "v_max": 0.91,  # exclude dashboard / hood reflection at bottom
            "v_min": 0.02,
            "u_min": 0.02,
            "u_max": 0.98,
            "mask_polys": [],
        },
        "back": {
            "model": "fisheye",
            "pos": [0.0, 0.82, -2.34],
            "yaw_deg": 180.0,
            "pitch_deg": 24.0,
            "roll_deg": 0.0,
            "fx": 475.0,
            "fy": 475.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.04,
            "k2": 0.0,
            "v_max": 0.78,  # exclude green license plate & bumper at bottom
            "v_min": 0.14,  # exclude trunk lip / shadow at top
            "u_min": 0.02,
            "u_max": 0.98,
            # Normalized [u, v] polygons to mask out trunk lip arc and license plate arc
            "mask_polys": [
                # Top trunk overhang corners
                [[0.0, 0.0], [1.0, 0.0], [1.0, 0.34], [0.82, 0.18], [0.65, 0.11], [0.5, 0.09], [0.35, 0.11], [0.18, 0.18], [0.0, 0.34]],
                # Bottom green license plate & bumper curve
                [[0.0, 0.72], [0.18, 0.80], [0.38, 0.84], [0.62, 0.84], [0.82, 0.80], [1.0, 0.72], [1.0, 1.0], [0.0, 1.0]],
            ],
        },
        "left_repeater": {
            "model": "fisheye",
            "pos": [0.94, 0.80, 0.92],
            "yaw_deg": 156.0,
            "pitch_deg": -5.5,
            "roll_deg": 1.0,
            "fx": 720.0,
            "fy": 720.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.02,
            "k2": 0.0,
            "v_max": 0.98,
            "v_min": 0.02,
            "u_min": 0.08,
            "u_max": 0.98,
            "mask_polys": [
                # Car body on left edge + side mirror top-left
                [[0.0, 0.0], [0.30, 0.0], [0.25, 0.12], [0.10, 0.13], [0.06, 0.45], [0.07, 1.0], [0.0, 1.0]],
                # Slight black vignette top-right
                [[0.88, 0.0], [1.0, 0.0], [1.0, 0.15]],
            ],
        },
        "right_repeater": {
            "model": "fisheye",
            "pos": [-0.94, 0.80, 0.92],
            "yaw_deg": -156.0,
            "pitch_deg": -5.5,
            "roll_deg": -1.0,
            "fx": 720.0,
            "fy": 720.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.02,
            "k2": 0.0,
            "v_max": 0.98,
            "v_min": 0.02,
            "u_min": 0.02,
            "u_max": 0.92,
            "mask_polys": [
                # Car body on right edge + side mirror top-right
                [[1.0, 0.0], [0.70, 0.0], [0.75, 0.12], [0.90, 0.13], [0.94, 0.45], [0.93, 1.0], [1.0, 1.0]],
                # Slight black vignette top-left
                [[0.0, 0.0], [0.12, 0.0], [0.0, 0.15]],
            ],
        },
    },
}


def camera_basis(yaw_deg: float, pitch_deg: float, roll_deg: float):
    """Return (right, down, forward) unit vectors in world Y-up (+X left, +Y up, +Z fwd)."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    # Yaw around +Y: yaw=0 -> fwd=(0,0,1), right=(-1,0,0), down=(0,-1,0)
    f0 = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float64)
    r0 = np.array([-math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float64)
    d0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    # Pitch positive = look DOWN (toward d0)
    f1 = math.cos(pitch) * f0 + math.sin(pitch) * d0
    d1 = -math.sin(pitch) * f0 + math.cos(pitch) * d0

    # Roll positive = clockwise around f1
    r2 = math.cos(roll) * r0 + math.sin(roll) * d1
    d2 = -math.sin(roll) * r0 + math.cos(roll) * d1

    return r2, d2, f1


def project_world_to_cam(pts_xyz: np.ndarray, cam_cfg: dict, img_w=1280, img_h=960):
    """
    Project world points (N, 3) to pixel coordinates (u, v) and validity mask.
    """
    pos = np.array(cam_cfg["pos"], dtype=np.float64)
    r_vec, d_vec, f_vec = camera_basis(cam_cfg["yaw_deg"], cam_cfg["pitch_deg"], cam_cfg["roll_deg"])

    rel = pts_xyz - pos[None, :]
    xc = rel @ r_vec
    yc = rel @ d_vec
    zc = rel @ f_vec

    fx, fy = cam_cfg["fx"], cam_cfg["fy"]
    cx, cy = cam_cfg["cx"], cam_cfg["cy"]
    k1, k2 = cam_cfg.get("k1", 0.0), cam_cfg.get("k2", 0.0)

    if cam_cfg["model"] == "fisheye":
        r_xy = np.sqrt(xc * xc + yc * yc)
        theta = np.arctan2(r_xy, zc)
        valid = (zc > -0.2) & (theta < math.radians(88.0))
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2 * t2)
        scale = np.where(r_xy > 1e-8, theta_d / np.maximum(r_xy, 1e-8), 1.0)
        u = cx + fx * scale * xc
        v = cy + fy * scale * yc
    else:
        valid = zc > 0.1
        zc_safe = np.maximum(zc, 0.1)
        xn = xc / zc_safe
        yn = yc / zc_safe
        r2 = xn * xn + yn * yn
        # Reject extreme angles outside pinhole cone
        valid &= r2 < 2.2
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        u = cx + fx * xn * radial
        v = cy + fy * yn * radial

    un = u / img_w
    vn = v / img_h
    valid &= (
        (un >= cam_cfg.get("u_min", 0.0))
        & (un <= cam_cfg.get("u_max", 1.0))
        & (vn >= cam_cfg.get("v_min", 0.0))
        & (vn <= cam_cfg.get("v_max", 1.0))
    )
    return u, v, valid, zc


def build_cam_mask(cam_cfg: dict, img_w=1280, img_h=960) -> np.ndarray:
    """Build float32 validity/feather mask [0..1] for a camera image (H, W)."""
    mask = np.ones((img_h, img_w), dtype=np.float32)
    u0 = int(cam_cfg.get("u_min", 0.0) * img_w)
    u1 = int(cam_cfg.get("u_max", 1.0) * img_w)
    v0 = int(cam_cfg.get("v_min", 0.0) * img_h)
    v1 = int(cam_cfg.get("v_max", 1.0) * img_h)
    mask[:v0, :] = 0.0
    mask[v1:, :] = 0.0
    mask[:, :u0] = 0.0
    mask[:, u1:] = 0.0

    for poly in cam_cfg.get("mask_polys", []):
        pts = np.array([[int(p[0] * img_w), int(p[1] * img_h)] for p in poly], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 0.0)

    # Smooth inner border feathering via distance transform
    bin_mask = (mask > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    feather = np.clip(dist / 32.0, 0.0, 1.0).astype(np.float32)
    return feather


def render_bev_diagnostic(img_paths: dict, calib: dict, out_path: str, extent_m=14.0, res=1024):
    """Project all 4 cameras onto the ground plane Y=0 and save a diagnostic composite."""
    imgs = {k: cv2.imread(p) for k, p in img_paths.items()}
    masks = {k: build_cam_mask(calib["cameras"][k]) for k in imgs}

    # BEV grid: row 0 = +Z (forward), col 0 = +X (left) -> standard top-down view!
    xs = np.linspace(extent_m, -extent_m, res, dtype=np.float64)   # left (+X) to right (-X)
    zs = np.linspace(extent_m, -extent_m, res, dtype=np.float64)   # forward (+Z) to back (-Z)
    gx, gz = np.meshgrid(xs, zs)
    pts = np.stack([gx.ravel(), np.zeros(gx.size), gz.ravel()], axis=1)

    accum = np.zeros((res, res, 3), dtype=np.float64)
    w_sum = np.zeros((res, res, 1), dtype=np.float64)

    indiv_tiles = {}
    cam_tints = {
        "front": np.array([1.0, 1.0, 1.0]),
        "back": np.array([1.0, 1.0, 1.0]),
        "left_repeater": np.array([1.0, 1.0, 1.0]),
        "right_repeater": np.array([1.0, 1.0, 1.0]),
    }

    for cam_name in ["front", "back", "left_repeater", "right_repeater"]:
        img = imgs[cam_name]
        h, w = img.shape[:2]
        u, v, valid, zc = project_world_to_cam(pts, calib["cameras"][cam_name], w, h)
        map_x = u.reshape(res, res).astype(np.float32)
        map_y = v.reshape(res, res).astype(np.float32)
        val_2d = valid.reshape(res, res)

        sampled = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        m_samp = cv2.remap(masks[cam_name], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        m_samp = np.where(val_2d, m_samp, 0.0)

        # Weight by grazing angle / distance so closer sharp pixels win cleanly
        cam_pos = calib["cameras"][cam_name]["pos"]
        dist = np.sqrt((gx - cam_pos[0]) ** 2 + (gz - cam_pos[2]) ** 2 + cam_pos[1] ** 2)
        weight = (m_samp ** 2) / (0.5 + 0.08 * dist * dist)
        # Prefer repeaters slightly on the sides, back directly behind
        if cam_name == "back":
            weight *= np.clip((-gz - 1.5) / 3.0, 0.15, 1.0)

        accum += sampled.astype(np.float64) * weight[:, :, None]
        w_sum += weight[:, :, None]

        # Individual debug tile
        tile = sampled.copy()
        tile[~val_2d] = (20, 20, 25)
        indiv_tiles[cam_name] = tile

    bev = np.where(w_sum > 1e-6, accum / np.maximum(w_sum, 1e-6), 24.0).astype(np.uint8)

    # Draw 1m metric grid & car footprint on BEV
    def w2px(x, z):
        px = int((extent_m - x) / (2 * extent_m) * res)
        py = int((extent_m - z) / (2 * extent_m) * res)
        return px, py

    for m in range(-int(extent_m), int(extent_m) + 1, 2):
        col = (60, 60, 60) if m != 0 else (90, 90, 120)
        cv2.line(bev, w2px(m, -extent_m), w2px(m, extent_m), col, 1)
        cv2.line(bev, w2px(-extent_m, m), w2px(extent_m, m), col, 1)

    # Car bounding box
    L, W = calib["vehicle"]["length"], calib["vehicle"]["width"]
    p1 = w2px(W / 2, L / 2)
    p2 = w2px(-W / 2, -L / 2)
    cv2.rectangle(bev, p1, p2, (0, 220, 255), 2)
    cv2.putText(bev, "FRONT", w2px(0.5, L / 2 + 0.6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)

    # Also build a color-coded overlap map (R=back, G=front, B=left_rep, Yellow=right_rep) to spot seams!
    cv2.imwrite(out_path, bev)
    print(f"Saved BEV diagnostic -> {out_path}")


if __name__ == "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scratch = os.path.join(_root, "output", "calibration_debug")
    os.makedirs(scratch, exist_ok=True)
    for name in ["oct02_turn", "oct11_park", "clip1"]:
        paths = {
            cam: os.path.join(scratch, f"{name}_{cam}.jpg")
            for cam in ["front", "back", "left_repeater", "right_repeater"]
        }
        render_bev_diagnostic(paths, DEFAULT_CALIBRATION, os.path.join(scratch, f"bev_{name}_v1.jpg"))
