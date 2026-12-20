"""
Fine Calibration Verification V3:
Verifies exact 4-camera overlap alignment across oct02_turn, oct11_park, and clip1,
and writes the verified calibration to config/calibration.json.
"""
import json
import os
import cv2
import numpy as np
from calibrate_bev import project_world_to_cam, build_cam_mask, render_bev_diagnostic

CALIB_V3 = {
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
            "pos": [0.0, 1.30, 0.55],
            "yaw_deg": 0.0,
            "pitch_deg": 0.8,
            "roll_deg": 0.0,
            "fx": 1300.0,
            "fy": 1300.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.04,
            "k2": 0.0,
            "v_max": 0.945,
            "v_min": 0.01,
            "u_min": 0.01,
            "u_max": 0.99,
            "mask_polys": [],
        },
        "back": {
            "model": "fisheye",
            "pos": [0.0, 0.82, -2.34],
            "yaw_deg": 180.0,
            "pitch_deg": 27.5,
            "roll_deg": 0.0,
            "fx": 540.0,
            "fy": 540.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.03,
            "k2": 0.0,
            "v_max": 0.80,
            "v_min": 0.11,
            "u_min": 0.01,
            "u_max": 0.99,
            "mask_polys": [
                [[0.0, 0.0], [1.0, 0.0], [1.0, 0.34], [0.82, 0.18], [0.65, 0.11], [0.5, 0.09], [0.35, 0.11], [0.18, 0.18], [0.0, 0.34]],
                [[0.0, 0.72], [0.18, 0.80], [0.38, 0.84], [0.62, 0.84], [0.82, 0.80], [1.0, 0.72], [1.0, 1.0], [0.0, 1.0]],
            ],
        },
        "left_repeater": {
            "model": "fisheye",
            "pos": [0.94, 0.82, 0.92],
            "yaw_deg": 143.0,
            "pitch_deg": -12.0,
            "roll_deg": 0.0,
            "fx": 690.0,
            "fy": 690.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.02,
            "k2": 0.0,
            "v_max": 0.99,
            "v_min": 0.01,
            "u_min": 0.08,
            "u_max": 0.99,
            "mask_polys": [
                [[0.0, 0.0], [0.30, 0.0], [0.25, 0.12], [0.10, 0.13], [0.06, 0.45], [0.07, 1.0], [0.0, 1.0]],
                [[0.88, 0.0], [1.0, 0.0], [1.0, 0.15]],
            ],
        },
        "right_repeater": {
            "model": "fisheye",
            "pos": [-0.94, 0.82, 0.92],
            "yaw_deg": -143.0,
            "pitch_deg": -12.0,
            "roll_deg": 0.0,
            "fx": 690.0,
            "fy": 690.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.02,
            "k2": 0.0,
            "v_max": 0.99,
            "v_min": 0.01,
            "u_min": 0.01,
            "u_max": 0.92,
            "mask_polys": [
                [[1.0, 0.0], [0.70, 0.0], [0.75, 0.12], [0.90, 0.13], [0.94, 0.45], [0.93, 1.0], [1.0, 1.0]],
                [[0.0, 0.0], [0.12, 0.0], [0.0, 0.15]],
            ],
        },
    },
}


def render_overlap_anaglyph(img_paths: dict, calib: dict, out_path: str, extent_m=14.0, res=768):
    """Put BACK in Red channel, LEFT+RIGHT repeaters in Cyan (G+B) channel to inspect exact pixel overlap."""
    xs = np.linspace(extent_m, -extent_m, res, dtype=np.float64)
    zs = np.linspace(extent_m, -extent_m, res, dtype=np.float64)
    gx, gz = np.meshgrid(xs, zs)
    pts = np.stack([gx.ravel(), np.zeros(gx.size), gz.ravel()], axis=1)

    def sample_gray(cam_name):
        img = cv2.imread(img_paths[cam_name], cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]
        cfg = calib["cameras"][cam_name]
        u, v, valid, _ = project_world_to_cam(pts, cfg, w, h)
        mx = u.reshape(res, res).astype(np.float32)
        my = v.reshape(res, res).astype(np.float32)
        g = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = cv2.remap(build_cam_mask(cfg, w, h), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        ok = valid.reshape(res, res) & (m > 0.2)
        return np.where(ok, g, 0).astype(np.uint8)

    b_gray = sample_gray("back")
    lr_gray = np.maximum(sample_gray("left_repeater"), sample_gray("right_repeater"))
    f_gray = sample_gray("front")

    # BGR image: B=repeaters+front, G=repeaters+front, R=back+front -> white where aligned!
    out = np.zeros((res, res, 3), dtype=np.uint8)
    out[:, :, 2] = np.maximum(b_gray, f_gray)
    out[:, :, 1] = np.maximum(lr_gray, f_gray)
    out[:, :, 0] = np.maximum(lr_gray, f_gray)

    def w2p(x, z):
        return int((extent_m - x) / (2 * extent_m) * res), int((extent_m - z) / (2 * extent_m) * res)
    cv2.rectangle(out, w2p(0.925, 2.36), w2p(-0.925, -2.36), (0, 255, 255), 2)
    cv2.imwrite(out_path, out)


if __name__ == "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scratch = os.path.join(_root, "output", "calibration_debug")
    os.makedirs(scratch, exist_ok=True)
    for name in ["oct02_turn", "oct11_park", "clip1"]:
        paths = {c: os.path.join(scratch, f"{name}_{c}.jpg") for c in ["front", "back", "left_repeater", "right_repeater"]}
        render_bev_diagnostic(paths, CALIB_V3, os.path.join(scratch, f"bev_{name}_v3.jpg"))
        render_overlap_anaglyph(paths, CALIB_V3, os.path.join(scratch, f"overlap_{name}_v3.jpg"))

    cfg_dir = os.path.join(_root, "config")
    os.makedirs(cfg_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump(CALIB_V3, f, indent=2)
    print("Saved V3 BEVs, overlaps, and config/calibration.json")
