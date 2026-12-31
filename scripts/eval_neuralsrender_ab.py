"""
Quantitative & Structural Region-by-Region Diagnostic Evaluator for NeuralSRender A/B Variants
(`scripts/eval_neuralsrender_ab.py`).
"""

import os
import sys
import cv2
import numpy as np


def load_frames(path: str, n: int = 17) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    out = []
    while len(out) < n:
        ok, bgr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def edge_f1(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    ag = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY)
    bg = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY)
    ea = cv2.Canny(ag, 60, 150) > 0
    eb = cv2.Canny(bg, 60, 150) > 0
    k = np.ones((5, 5), np.uint8)
    ea_d = cv2.dilate(ea.astype(np.uint8), k) > 0
    eb_d = cv2.dilate(eb.astype(np.uint8), k) > 0
    prec = float((ea & eb_d).sum()) / max(1.0, float(ea.sum()))
    rec = float((eb & ea_d).sum()) / max(1.0, float(eb.sum()))
    return 2.0 * prec * rec / max(1e-6, prec + rec)


def eval_variant(name: str, gbuf_dir: str, out_mp4: str, n: int = 17):
    bc = load_frames(os.path.join(gbuf_dir, "basecolor.mp4"), n)
    dp = load_frames(os.path.join(gbuf_dir, "depth.mp4"), n)
    nm = load_frames(os.path.join(gbuf_dir, "normal.mp4"), n)
    gl = load_frames(os.path.join(gbuf_dir, "opengl_raw.mp4"), n)
    gt = load_frames(os.path.join(gbuf_dir, "real_4cam_gt.mp4"), n)
    pr = load_frames(out_mp4, n)

    laps, sats, lums, f1_gl, f1_nm, bc_corrs, t_diffs = [], [], [], [], [], [], []
    ego_rgb, road_rgb, sky_rgb = [], [], []

    for i, fr in enumerate(pr):
        gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
        sats.append(float(hsv[:, :, 1].mean()))
        lums.append(float(gray.mean()))
        f1_gl.append(edge_f1(fr, gl[i]))
        f1_nm.append(edge_f1(fr, nm[i]))

        # Color correlation on non-sky foreground (where depth < 245)
        fg = dp[i][:, :, 0] < 245
        if fg.sum() > 100:
            c = np.corrcoef(fr[fg].astype(np.float32).ravel(), bc[i][fg].astype(np.float32).ravel())[0, 1]
            bc_corrs.append(float(c))

        # Sky mask (depth >= 250 in upper third)
        H, W = fr.shape[:2]
        sky_m = (dp[i][: H // 3, :, 0] >= 248)
        if sky_m.sum() > 50:
            sky_rgb.append(fr[: H // 3][sky_m].mean(axis=0))

        # Ego car center-bottom region (Deep Blue Model Y in chase view: y in [0.58H..0.82H], x in [0.43W..0.57W])
        ego_patch = fr[int(0.60 * H) : int(0.82 * H), int(0.44 * W) : int(0.56 * W)]
        ego_rgb.append(ego_patch.reshape(-1, 3).mean(axis=0))

        # Road asphalt patch (left/right of ego car: y in [0.68H..0.90H], x in [0.28W..0.40W])
        road_patch = fr[int(0.68 * H) : int(0.90 * H), int(0.28 * W) : int(0.40 * W)]
        road_rgb.append(road_patch.reshape(-1, 3).mean(axis=0))

        if i > 0:
            t_diffs.append(float(np.abs(fr.astype(np.float32) - pr[i - 1].astype(np.float32)).mean()))

    # Compare luminance/saturation distribution to real front camera (top-left quadrant of real_4cam_gt)
    H, W = gt[0].shape[:2]
    gt_front = [g[: H // 2, : W // 2] for g in gt]
    gt_lum = float(np.mean([cv2.cvtColor(g, cv2.COLOR_RGB2GRAY).mean() for g in gt_front]))
    gt_sat = float(np.mean([cv2.cvtColor(g, cv2.COLOR_RGB2HSV)[:, :, 1].mean() for g in gt_front]))

    print(f"=== {name} ({len(pr)} frames) ===")
    print(f"  Sharpness (Laplacian Var) : {np.mean(laps):.1f} (OpenGL raw: {np.mean([cv2.Laplacian(cv2.cvtColor(g,cv2.COLOR_RGB2GRAY),cv2.CV_64F).var() for g in gl]):.1f})")
    print(f"  Luminance / Saturation    : Lum={np.mean(lums):.1f} (RealFront={gt_lum:.1f}) | Sat={np.mean(sats):.1f} (RealFront={gt_sat:.1f})")
    print(f"  3D Geometry Edge F1       : vs OpenGL={np.mean(f1_gl):.3f} | vs Normal={np.mean(f1_nm):.3f}")
    print(f"  BaseColor Chromatic Corr  : r={np.mean(bc_corrs):.3f}")
    print(f"  Temporal Frame-to-Frame dL: {np.mean(t_diffs):.2f} (smooth motion ~5-12, flicker >18, static <1)")
    if sky_rgb:
        sr = np.mean(sky_rgb, axis=0)
        print(f"  Sky Mean RGB              : ({sr[0]:.1f}, {sr[1]:.1f}, {sr[2]:.1f})")
    er = np.mean(ego_rgb, axis=0)
    rr = np.mean(road_rgb, axis=0)
    print(f"  Ego Model Y Patch RGB     : ({er[0]:.1f}, {er[1]:.1f}, {er[2]:.1f}) [Blue dominance B-R={er[2]-er[0]:+.1f}]")
    print(f"  Road Asphalt Patch RGB    : ({rr[0]:.1f}, {rr[1]:.1f}, {rr[2]:.1f})")


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cam_dir = os.path.join(root, "output", "neuralsrender_poc", "832x480_81f_camera")
    ue5_dir = os.path.join(root, "output", "neuralsrender_poc", "832x480_81f_ue5")
    eval_variant("1. Camera-Normal + 5-Ch GBuffer (ab_cam_17f)", cam_dir, os.path.join(cam_dir, "ab_cam_17f_out.mp4"))
    eval_variant("2. UE5-Normal + 5-Ch GBuffer    (ab_ue5_17f)", ue5_dir, os.path.join(ue5_dir, "ab_ue5_17f_out.mp4"))
    eval_variant("3. Camera-Normal + Zero-Mat 3Ch (ab_cam_zeromat_17f)", cam_dir, os.path.join(cam_dir, "ab_cam_zeromat_17f_out.mp4"))
