"""
Multi-Clip Automatic Static Vehicle Mask (`egomask`) Generator for F:\\TeslaCam
(`scripts/build_egomask.py`).

Samples diverse clips from `F:\\TeslaCam`, detects pixels that remain temporally static
across different lighting/streets inside physically plausible ego-body border zones
(hood/wiper strip in `front`, bumper/trunk lip in `back`, front fenders/B-pillar edges
in `left_repeater` / `right_repeater`), intersects cleanly with `config/calibration.json`
`mask_polys`, and exports:
  - `config/egomasks/{cam}.png` (1280x960 uint8: 255 = valid scene, 0 = ego body)
  - `config/egomasks/egomask_audit.jpg` (4-panel visual inspection overlay)
"""

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from bev_memory import build_cam_mask


CAMS = ("front", "back", "left_repeater", "right_repeater")


def discover_diverse_clip_prefixes(root_dir: str, max_clips: int = 12) -> List[str]:
    """Find evenly spaced 4-camera TeslaCam clip prefixes across SavedClips & RecentClips."""
    candidates = []
    for sub in ("SavedClips", "RecentClips", "SentryClips"):
        p = os.path.join(root_dir, sub)
        if not os.path.isdir(p):
            continue
        for fp in glob.glob(os.path.join(p, "**", "*-front.mp4"), recursive=True):
            pref = fp[: -len("-front.mp4")]
            if all(os.path.exists(f"{pref}-{c}.mp4") for c in CAMS):
                candidates.append(pref)
    candidates = sorted(set(candidates))
    if not candidates:
        raise FileNotFoundError(f"No complete 4-camera TeslaCam clips found under {root_dir}")
    if len(candidates) <= max_clips:
        return candidates
    idxs = np.linspace(0, len(candidates) - 1, max_clips).round().astype(int)
    return [candidates[int(i)] for i in sorted(set(idxs.tolist()))]


def build_border_prior(cam: str, h: int = 960, w: int = 1280) -> np.ndarray:
    """
    Physically plausible region where ego-vehicle bodywork can appear in raw 1280x960 frames.
    Never permits auto-masking in the central driving corridor or open sky/buildings.
    """
    prior = np.zeros((h, w), dtype=bool)
    if cam == "front":
        # Bottom hood/wiper strip + very top windshield housing lip
        prior[int(h * 0.87) :, :] = True
        prior[: int(h * 0.03), :] = True
    elif cam == "back":
        # Upper tailgate overhang & lower bumper / license-plate lip
        prior[: int(h * 0.34), :] = True
        prior[int(h * 0.72) :, :] = True
    elif cam == "left_repeater":
        # Left vehicle flank/fender/mirror + top-right body trim
        prior[:, : int(w * 0.34)] = True
        prior[: int(h * 0.16), : int(w * 0.42)] = True
        prior[: int(h * 0.18), int(w * 0.85) :] = True
    elif cam == "right_repeater":
        # Right vehicle flank/fender/mirror + top-left body trim
        prior[:, int(w * 0.66) :] = True
        prior[: int(h * 0.16), int(w * 0.58) :] = True
        prior[: int(h * 0.18), : int(w * 0.15)] = True
    return prior


def sample_cam_frames(prefixes: List[str], cam: str, samples_per_clip: int = 3) -> List[np.ndarray]:
    frames = []
    for pref in prefixes:
        path = f"{pref}-{cam}.mp4"
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            continue
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n < 30:
            cap.release()
            continue
        for frac in np.linspace(0.18, 0.82, samples_per_clip):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
            ok, fr = cap.read()
            if ok and fr is not None:
                if fr.shape[1] != 1280 or fr.shape[0] != 960:
                    fr = cv2.resize(fr, (1280, 960), interpolation=cv2.INTER_AREA)
                frames.append(fr)
        cap.release()
    return frames


def compute_cam_egomask(
    cam: str,
    frames_bgr: List[np.ndarray],
    calib_mask_f32: np.ndarray,
    dilate_px: int = 8,
) -> np.ndarray:
    """
    Combine manual `calibration.json` mask with multi-clip low-motion/low-variance bodywork detection
    strictly confined inside the physical border prior.
    Returns uint8 mask (255 = valid scene, 0 = ego car body).
    """
    h, w = 960, 1280
    base_valid = calib_mask_f32 > 0.50
    if len(frames_bgr) < 6:
        return (base_valid.astype(np.uint8) * 255)

    # Downsample 2x for fast, noise-resistant gradient + brightness-normalized temporal variance
    sw, sh = w // 2, h // 2
    grays = []
    grad_mags = []
    for fr in frames_bgr:
        g = cv2.cvtColor(cv2.resize(fr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        # Normalize global frame brightness so day/cloud shifts don't hide static bodywork
        med = float(np.median(g)) + 1e-3
        gn = np.clip(g / med, 0.0, 2.5)
        gx = cv2.Sobel(gn, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gn, cv2.CV_32F, 0, 1, ksize=3)
        grays.append(gn)
        grad_mags.append(np.hypot(gx, gy))

    g_stack = np.stack(grays, axis=0)          # (T, sh, sw)
    gm_stack = np.stack(grad_mags, axis=0)     # (T, sh, sw)

    # Static bodywork has:
    #  1) very low temporal std of normalized brightness OR
    #  2) consistently dark/blurry hood/bumper strip (front bottom) with low median texture gradient
    t_std = np.std(g_stack, axis=0)
    t_iqr = np.percentile(g_stack, 80, axis=0) - np.percentile(g_stack, 20, axis=0)
    g_med = np.median(gm_stack, axis=0)
    raw_lum = np.median(np.stack([cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in frames_bgr], axis=0), axis=0)

    prior_s = cv2.resize(build_border_prior(cam, h, w).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0

    if cam == "front":
        # Hood/wiper area at bottom of front cam is dark, blurred, and low-variation
        auto_ego = prior_s & (
            ((t_iqr < 0.14) & (g_med < 0.18))
            | ((raw_lum < 58.0) & (t_std < 0.16))
        )
    else:
        # Repeaters & back cam: fender/bumper body is low-variation across clips
        auto_ego = prior_s & (t_iqr < 0.16) & (t_std < 0.14)

    # Clean tiny specks and keep only border-connected components (true car body touches image frame edge!)
    auto_u8 = auto_ego.astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    auto_u8 = cv2.morphologyEx(auto_u8, cv2.MORPH_OPEN, k_open)
    n_cc, labels = cv2.connectedComponents(auto_u8, connectivity=8)
    border_ego = np.zeros_like(auto_u8)
    for cid in range(1, n_cc):
        comp = labels == cid
        touches_edge = (
            comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any()
        )
        if touches_edge and int(comp.sum()) > 120:
            border_ego[comp] = 1

    # Upsample back to 1280x960 and merge with manual calibration mask
    auto_full = cv2.resize(border_ego, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    ego_combined = (~base_valid) | auto_full

    if dilate_px > 0:
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        ego_combined = cv2.dilate(ego_combined.astype(np.uint8), k_dil) > 0

    valid_u8 = ((~ego_combined).astype(np.uint8)) * 255
    return valid_u8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teslacam-dir", default=r"F:\TeslaCam")
    ap.add_argument("--max-clips", type=int, default=12)
    ap.add_argument("--samples-per-clip", type=int, default=3)
    ap.add_argument("--dilate-px", type=int, default=6)
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "config", "egomasks"))
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    calib = json.load(open(os.path.join(ROOT_DIR, "config", "calibration.json"), "r", encoding="utf-8"))
    prefixes = discover_diverse_clip_prefixes(args.teslacam_dir, max_clips=args.max_clips)
    print(f"[EgoMask] Discovered {len(prefixes)} diverse 4-cam clips under {args.teslacam_dir}", flush=True)

    audit_tiles = []
    stats = {}
    for cam in CAMS:
        frames = sample_cam_frames(prefixes, cam, samples_per_clip=args.samples_per_clip)
        calib_m = build_cam_mask(calib["cameras"][cam], 1280, 960, feather_px=4.0)
        mask_u8 = compute_cam_egomask(cam, frames, calib_m, dilate_px=args.dilate_px)
        out_p = os.path.join(args.out_dir, f"{cam}.png")
        cv2.imwrite(out_p, mask_u8)

        base_masked_pct = float((calib_m <= 0.50).mean() * 100.0)
        new_masked_pct = float((mask_u8 < 128).mean() * 100.0)
        stats[cam] = {
            "frames_sampled": len(frames),
            "calib_masked_pct": round(base_masked_pct, 2),
            "final_masked_pct": round(new_masked_pct, 2),
        }
        print(
            f"  [{cam:14s}] frames={len(frames):2d} | calib_mask={base_masked_pct:5.2f}% -> final_egomask={new_masked_pct:5.2f}% | saved {out_p}",
            flush=True,
        )

        # Visual audit tile (red tint = masked ego bodywork)
        vis = frames[len(frames) // 2].copy() if frames else np.zeros((960, 1280, 3), dtype=np.uint8)
        ego_m = mask_u8 < 128
        vis[ego_m] = (vis[ego_m].astype(np.float32) * 0.40 + np.array([25.0, 25.0, 220.0]) * 0.60).astype(np.uint8)
        tile = cv2.resize(vis, (640, 480), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (430, 30), (14, 18, 26), -1)
        cv2.putText(
            tile,
            f"{cam} | masked={new_masked_pct:.1f}% (calib {base_masked_pct:.1f}%)",
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (95, 240, 255),
            1,
            cv2.LINE_AA,
        )
        audit_tiles.append(tile)

    audit_img = np.vstack([
        np.hstack([audit_tiles[0], audit_tiles[1]]),
        np.hstack([audit_tiles[2], audit_tiles[3]]),
    ])
    audit_path = os.path.join(args.out_dir, "egomask_audit.jpg")
    cv2.imwrite(audit_path, audit_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    meta_path = os.path.join(args.out_dir, "egomask_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"clips_used": prefixes, "stats": stats, "elapsed_sec": round(time.time() - t0, 1)}, f, indent=2, ensure_ascii=False)
    print(f"[EGOMASK_OK] audit={audit_path} | elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
