"""
Iterative Calibration Diagnostic:
Visualizes individual camera BEVs and color-coded overlap maps to dial in
exact intrinsics & extrinsics for front, back, left_repeater, right_repeater.
"""
import json
import os
import cv2
import numpy as np
from calibrate_bev import project_world_to_cam, build_cam_mask

# Refined V2 calibration based on V1 visual measurements:
# - front: pitch 1.5 -> 2.8 deg so parallel lanes don't diverge; v_max 0.91 -> 0.945; fx ~1250
# - back: pitch 24 -> 29 deg (rear lanes diverged slightly), fx 475 -> 445, k1 -0.04 -> -0.06
# - left/right repeaters: yaw +-156 -> +-144 deg? Let's test both!
#   Wait: in V1 bev_oct02_turn, right_repeater yellow line slanted from (-1m, -3m) toward (-4m, -14m)
#   That means in world coords, a line at x=-1.0m was projected to x=-4.0m at z=-14m (angled ~14 deg OUTWARD).
#   Wait: why did a backward-pointing line map further outward (-X) at more negative Z?
#   Because the camera's actual optical axis points MORE BACKWARD (closer to 180 deg) than our assumed yaw!
#   Let's verify: if camera actually points at yaw=-145 vs -168:
#   For right_repeater at yaw=-156: fwd = (-sin(24), 0, -cos(24)) = (-0.41, 0, -0.91).
#   A pixel near the car side (right side of right_repeater image) is closer to the car's centerline.
#   If we increase |yaw| from 156 to 166 (closer to straight back 180), rays rotate INWARD toward centerline,
#   Wait: let's test yaw = 144 vs 156 vs 168 on right_repeater explicitly so there's zero sign guesswork!

CALIB_V2 = {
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
            "pos": [0.0, 1.28, 0.55],
            "yaw_deg": 0.0,
            "pitch_deg": 2.6,
            "roll_deg": 0.0,
            "fx": 1280.0,
            "fy": 1280.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.04,
            "k2": 0.0,
            "v_max": 0.945,
            "v_min": 0.02,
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
            "fx": 430.0,
            "fy": 430.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.05,
            "k2": 0.0,
            "v_max": 0.80,
            "v_min": 0.12,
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
            "yaw_deg": 144.0,
            "pitch_deg": -8.0,
            "roll_deg": 0.0,
            "fx": 680.0,
            "fy": 680.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.02,
            "k2": 0.0,
            "v_max": 0.99,
            "v_min": 0.02,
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
            "yaw_deg": -144.0,
            "pitch_deg": -8.0,
            "roll_deg": 0.0,
            "fx": 680.0,
            "fy": 680.0,
            "cx": 640.0,
            "cy": 480.0,
            "k1": -0.02,
            "k2": 0.0,
            "v_max": 0.99,
            "v_min": 0.02,
            "u_min": 0.01,
            "u_max": 0.92,
            "mask_polys": [
                [[1.0, 0.0], [0.70, 0.0], [0.75, 0.12], [0.90, 0.13], [0.94, 0.45], [0.93, 1.0], [1.0, 1.0]],
                [[0.0, 0.0], [0.12, 0.0], [0.0, 0.15]],
            ],
        },
    },
}


def project_single_bev(img, cam_cfg, extent_m=14.0, res=512):
    xs = np.linspace(extent_m, -extent_m, res, dtype=np.float64)
    zs = np.linspace(extent_m, -extent_m, res, dtype=np.float64)
    gx, gz = np.meshgrid(xs, zs)
    pts = np.stack([gx.ravel(), np.zeros(gx.size), gz.ravel()], axis=1)
    h, w = img.shape[:2]
    u, v, valid, _ = project_world_to_cam(pts, cam_cfg, w, h)
    mx = u.reshape(res, res).astype(np.float32)
    my = v.reshape(res, res).astype(np.float32)
    val = valid.reshape(res, res)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.remap(build_cam_mask(cam_cfg, w, h), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    val &= (mask > 0.1)
    out[~val] = (18, 18, 22)
    return out, val


def draw_grid(img, extent_m=14.0):
    res = img.shape[0]
    def w2p(x, z):
        return int((extent_m - x) / (2 * extent_m) * res), int((extent_m - z) / (2 * extent_m) * res)
    for m in range(-12, 13, 2):
        c = (55, 55, 65) if m != 0 else (90, 90, 140)
        cv2.line(img, w2p(m, -extent_m), w2p(m, extent_m), c, 1)
        cv2.line(img, w2p(-extent_m, m), w2p(extent_m, m), c, 1)
    cv2.rectangle(img, w2p(0.925, 2.36), w2p(-0.925, -2.36), (0, 220, 255), 1)
    return img


def sweep_cameras():
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scratch = os.path.join(_root, "output", "calibration_debug")
    os.makedirs(scratch, exist_ok=True)
    imgs = {c: cv2.imread(os.path.join(scratch, f"oct02_turn_{c}.jpg")) for c in ["front", "back", "left_repeater", "right_repeater"]}

    # 1. Sweep back pitch & fx on oct02_turn (yellow lines MUST be dead vertical & 2.2m apart!)
    tiles = []
    for pitch in [22.0, 26.0, 30.0]:
        row = []
        for fx in [400.0, 460.0, 520.0]:
            cfg = dict(CALIB_V2["cameras"]["back"], pitch_deg=pitch, fx=fx, fy=fx)
            im, _ = project_single_bev(imgs["back"], cfg, extent_m=14.0, res=384)
            draw_grid(im, 14.0)
            cv2.putText(im, f"BACK p={pitch:.0f} f={fx:.0f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            row.append(im)
        tiles.append(np.hstack(row))
    cv2.imwrite(os.path.join(scratch, "sweep_back.jpg"), np.vstack(tiles))

    # 2. Sweep right_repeater yaw & pitch (yellow crosshatch MUST be dead vertical!)
    tiles = []
    for yaw in [-132.0, -142.0, -152.0]:
        row = []
        for pitch in [-12.0, -6.0, 0.0]:
            cfg = dict(CALIB_V2["cameras"]["right_repeater"], yaw_deg=yaw, pitch_deg=pitch, fx=660.0, fy=660.0)
            im, _ = project_single_bev(imgs["right_repeater"], cfg, extent_m=14.0, res=384)
            draw_grid(im, 14.0)
            cv2.putText(im, f"R_REP y={yaw:.0f} p={pitch:.0f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            row.append(im)
        tiles.append(np.hstack(row))
    cv2.imwrite(os.path.join(scratch, "sweep_rrep.jpg"), np.vstack(tiles))

    # 3. Sweep front pitch & fx
    tiles = []
    for pitch in [1.0, 2.5, 4.0]:
        row = []
        for fx in [1100.0, 1280.0, 1450.0]:
            cfg = dict(CALIB_V2["cameras"]["front"], pitch_deg=pitch, fx=fx, fy=fx)
            im, _ = project_single_bev(imgs["front"], cfg, extent_m=14.0, res=384)
            draw_grid(im, 14.0)
            cv2.putText(im, f"FRONT p={pitch:.1f} f={fx:.0f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            row.append(im)
        tiles.append(np.hstack(row))
    cv2.imwrite(os.path.join(scratch, "sweep_front.jpg"), np.vstack(tiles))
    print("Sweeps saved!")


if __name__ == "__main__":
    sweep_cameras()
