"""
CUDA-Accelerated Inverse-Projective Neural Texture Re-Baker (`scripts/bake_neuralsrender_to_webgl.py`).

Fuses overlapping NeuralSRender 5B static-bake passes back into drop-in WebGL2 textures:
  - In `--clip-dir` mode:
      * Tight trajectory-hugging HD corridor ortho (`nsr_ortho_bounds`, ~5-8 cm/px!)
      * `ortho_nsr.png`, `facade_left_nsr.png`, `facade_right_nsr.png`, `sky_pano_nsr.png`
      * `nsr_rebake_meta.json` (with `nsr_ortho_bounds` + `has_buildings` + `nsr_fog_col` + `coverage_pct`)
      * `nsr_rebake_audit.jpg`
  - In default `jiaoda` mode: preserves `output/hd_rebake/*_nsr.png` 8K asset spec 100%.

Key Speed & Quality Safeguards:
  - PyTorch CUDA vectorized inverse projection (`~10-15s` vs `101s` NumPy CPU), with CPU fallback.
  - Exact projection alignment assertion (`hero center inside hero_mask >= 90%`).
  - Tightened facade grazing filter (`cos_inc > 0.28`, `z_proj < 54m`) + safe chroma-clamped LAB transfer.
  - Gentle unsharp mask on baked neural regions for razor-sharp markings & building windows.
  - Open-road vs urban-building detection (`has_buildings: {left, right}`).
"""

import argparse
import json
import math
import os
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    HAS_CUDA = bool(torch.cuda.is_available())
except Exception:
    torch = None
    HAS_CUDA = False

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from renderer_gl import mat4_look_at, mat4_perspective


def read_mp4_rgb_all(path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def load_bake_passes(pass_dirs: List[str]) -> List[dict]:
    records = []
    for pdir in pass_dirs:
        meta_path = os.path.join(pdir, "bake_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing {meta_path}")
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        out_cands = [f for f in os.listdir(pdir) if f.endswith("_out.mp4")]
        if not out_cands:
            raise FileNotFoundError(f"No *_out.mp4 found in {pdir}")
        out_mp4 = os.path.join(pdir, sorted(out_cands)[-1])
        frames = read_mp4_rgb_all(out_mp4)
        depth_m = np.load(os.path.join(pdir, "depth_m.npy"))  # float16 (T, H, W)
        hero_mask = np.load(os.path.join(pdir, "hero_mask.npy"))  # uint8 (T, H, W)
        n = min(len(frames), len(meta["frames"]), depth_m.shape[0], hero_mask.shape[0])
        W, H = int(meta["width"]), int(meta["height"])
        near, far = float(meta.get("near", 0.45)), float(meta.get("far", 260.0))
        print(f"[LoadPass] {os.path.basename(pdir)}: {n} frames ({W}x{H}) from {os.path.basename(out_mp4)}", flush=True)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
        for i in range(n):
            fm = meta["frames"][i]
            eye_w = tuple(float(v) for v in fm["eye_w"])
            tgt_w = tuple(float(v) for v in fm["tgt_w"])
            fov_y = float(fm["fov_y"])
            view = mat4_look_at(eye_w, tgt_w).astype(np.float32)
            proj = mat4_perspective(fov_y, W / float(H), near, far).astype(np.float32)
            vp = (proj @ view).astype(np.float32)
            hm_dil = cv2.dilate(hero_mask[i], k_dil)
            records.append({
                "rgb": frames[i],
                "depth_m": depth_m[i],
                "hero_mask": hero_mask[i],
                "hero_dil": hm_dil,
                "ex": float(fm["ex"]),
                "ez": float(fm["ez"]),
                "psi": float(fm["psi"]),
                "eye_w": eye_w,
                "tgt_w": tgt_w,
                "fov_y": fov_y,
                "view": view,
                "vp": vp,
                "W": W,
                "H": H,
            })
    return records


def project_world_points(pts_w: np.ndarray, view: np.ndarray, vp: np.ndarray, W: int, H: int):
    N = pts_w.shape[0]
    ones = np.ones((N, 1), dtype=np.float32)
    ph = np.hstack([pts_w.astype(np.float32), ones])
    pc = ph @ view.T
    z_proj = -pc[:, 2]
    clip = ph @ vp.T
    w_clip = np.maximum(clip[:, 3], 1e-5)
    nx = clip[:, 0] / w_clip
    ny = clip[:, 1] / w_clip
    px = (nx * 0.5 + 0.5) * (W - 1.0)
    py = (0.5 - ny * 0.5) * (H - 1.0)
    return px, py, z_proj, nx, ny


def verify_projection_alignment(records: List[dict]):
    hits = 0
    step = max(1, len(records) // 40)
    checked = 0
    for rec in records[::step]:
        pt = np.array([[rec["ex"], 0.85, rec["ez"]]], dtype=np.float32)
        px, py, z_p, _, _ = project_world_points(pt, rec["view"], rec["vp"], rec["W"], rec["H"])
        ix, iy = int(round(float(px[0]))), int(round(float(py[0])))
        checked += 1
        if 0 <= ix < rec["W"] and 0 <= iy < rec["H"] and z_p[0] > 1.0:
            patch = rec["hero_dil"][max(0, iy - 4) : iy + 5, max(0, ix - 4) : ix + 5]
            if patch.size > 0 and patch.max() > 0:
                hits += 1
    rate = hits / max(1, checked)
    print(f"[ProjCheck] Hero center inside hero_mask: {hits}/{checked} ({rate * 100.0:.1f}%)", flush=True)
    if rate < 0.90:
        raise RuntimeError(f"Projection alignment check FAILED ({rate:.2%})! Aborting bake.")


def lab_match_to_target(src_rgb_u8: np.ndarray, tgt_rgb_u8: np.ndarray, mask_valid: np.ndarray) -> np.ndarray:
    """Safe chroma-clamped LAB transfer so unbaked sky/tree margins never shift pink/purple."""
    if mask_valid.sum() < 200:
        return src_rgb_u8
    src_lab = cv2.cvtColor(src_rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(tgt_rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab = src_lab.copy()
    for ch in range(3):
        sm = float(src_lab[:, :, ch][mask_valid].mean())
        ss = max(1.0, float(src_lab[:, :, ch][mask_valid].std()))
        tm = float(tgt_lab[:, :, ch][mask_valid].mean())
        ts = max(1.0, float(tgt_lab[:, :, ch][mask_valid].std()))
        if ch == 0:
            gain = float(np.clip(ts / ss, 0.78, 1.25))
            dmean = float(np.clip(tm - sm, -35.0, 35.0))
        else:
            gain = float(np.clip(ts / ss, 0.85, 1.15))
            dmean = float(np.clip(tm - sm, -10.0, 10.0))
        out_lab[:, :, ch] = np.clip((src_lab[:, :, ch] - sm) * gain + (sm + dmean), 0.0, 255.0)
    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def apply_gentle_unsharp(rgb_u8: np.ndarray, mask_f: np.ndarray) -> np.ndarray:
    """Crisp unsharp mask blended only onto baked neural pixels (zero ringing on empty margins)."""
    blur = cv2.GaussianBlur(rgb_u8, (0, 0), sigmaX=1.15)
    sharp = cv2.addWeighted(rgb_u8, 1.22, blur, -0.22, 0)
    m = np.clip(mask_f, 0.0, 1.0)[:, :, None]
    out = rgb_u8.astype(np.float32) * (1.0 - m) + sharp.astype(np.float32) * m
    return np.clip(out, 0, 255).astype(np.uint8)


def bilinear_sample_rgb_np(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    x0 = np.clip(np.floor(px).astype(np.int32), 0, W - 2)
    y0 = np.clip(np.floor(py).astype(np.int32), 0, H - 2)
    fx = (px - x0)[:, None]
    fy = (py - y0)[:, None]
    c00 = img[y0, x0].astype(np.float32)
    c10 = img[y0, x0 + 1].astype(np.float32)
    c01 = img[y0 + 1, x0].astype(np.float32)
    c11 = img[y0 + 1, x0 + 1].astype(np.float32)
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def resample_orig_ortho_world(
    orig_bgra: np.ndarray,
    orig_bounds: Tuple[float, float, float, float],
    dst_bounds: Tuple[float, float, float, float],
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    """Exact world-coordinate sub-rectangle resample from `orig_ortho` onto `dst_bounds`."""
    oh, ow = orig_bgra.shape[:2]
    ox0, ox1, oz0, oz1 = orig_bounds
    x0, x1, z0, z1 = dst_bounds
    us = (np.arange(dst_w, dtype=np.float32) + 0.5) / dst_w
    vs = (np.arange(dst_h, dtype=np.float32) + 0.5) / dst_h
    wx = x0 + (x1 - x0) * us
    wz = z0 + (z1 - z0) * vs
    ou = ((wx - ox0) / max(1e-4, ox1 - ox0)) * (ow - 1.0)
    ov = ((wz - oz0) / max(1e-4, oz1 - oz0)) * (oh - 1.0)
    map_x, map_y = np.meshgrid(ou, ov)
    return cv2.remap(orig_bgra, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def _project_and_sample_gpu(
    pts_t,
    view_t,
    vp_t,
    rgb_t,
    dm_t,
    hm_t,
    W: int,
    H: int,
    z_min: float,
    z_max: float,
    z_tol: float,
):
    N = pts_t.shape[0]
    ones = torch.ones((N, 1), dtype=torch.float32, device=pts_t.device)
    ph = torch.cat([pts_t, ones], dim=1)
    pc = ph @ view_t.t()
    z_proj = -pc[:, 2]
    clip = ph @ vp_t.t()
    w_clip = torch.clamp(clip[:, 3], min=1e-5)
    nx = clip[:, 0] / w_clip
    ny = clip[:, 1] / w_clip
    px = (nx * 0.5 + 0.5) * (W - 1.0)
    py = (0.5 - ny * 0.5) * (H - 1.0)
    ok = (z_proj > z_min) & (z_proj < z_max) & (px >= 4.0) & (px <= W - 5.0) & (py >= 4.0) & (py <= H - 5.0)
    if not bool(ok.any()):
        return None
    sub = torch.nonzero(ok, as_tuple=False).squeeze(1)
    px, py, z_proj, nx, ny = px[sub], py[sub], z_proj[sub], nx[sub], ny[sub]
    ix = torch.round(px).long()
    iy = torch.round(py).long()
    dm = dm_t[iy, ix]
    hm = hm_t[iy, ix]
    ok2 = (dm > 0.5) & (torch.abs(z_proj - dm) < z_tol) & (hm == 0)
    if not bool(ok2.any()):
        return None
    sub2 = torch.nonzero(ok2, as_tuple=False).squeeze(1)
    sub = sub[sub2]
    px, py, z_proj, nx, ny = px[sub2], py[sub2], z_proj[sub2], nx[sub2], ny[sub2]
    x0 = torch.clamp(torch.floor(px).long(), 0, W - 2)
    y0 = torch.clamp(torch.floor(py).long(), 0, H - 2)
    fx = (px - x0.float()).unsqueeze(1)
    fy = (py - y0.float()).unsqueeze(1)
    c00 = rgb_t[y0, x0]
    c10 = rgb_t[y0, x0 + 1]
    c01 = rgb_t[y0 + 1, x0]
    c11 = rgb_t[y0 + 1, x0 + 1]
    rgb = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy
    return sub, rgb, z_proj, nx, ny


def bake_ground_ortho(
    records: List[dict],
    bounds: Tuple[float, float, float, float],
    orig_bgra: np.ndarray,
    orig_bounds: Tuple[float, float, float, float],
    work_w: int = 1024,
    work_h: int = 4096,
    out_w: Optional[int] = None,
    out_h: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    t0 = time.time()
    x0, x1, z0, z1 = bounds
    us = (np.arange(work_w, dtype=np.float32) + 0.5) / work_w
    vs = (np.arange(work_h, dtype=np.float32) + 0.5) / work_h
    gx, gz = np.meshgrid(x0 + (x1 - x0) * us, z0 + (z1 - z0) * vs)
    pts_flat = np.stack([gx.ravel(), np.zeros_like(gx).ravel(), gz.ravel()], axis=1)
    N = pts_flat.shape[0]
    use_gpu = HAS_CUDA and N <= 6_000_000

    if use_gpu:
        dev = torch.device("cuda")
        pts_t = torch.from_numpy(pts_flat).to(dev)
        px_t, pz_t = pts_t[:, 0], pts_t[:, 2]

        def _run_pass_gpu(mu_t=None):
            acc_rgb = torch.zeros((N, 3), dtype=torch.float32, device=dev)
            acc_w = torch.zeros((N,), dtype=torch.float32, device=dev)
            for rec in records:
                ex, ez, psi = rec["ex"], rec["ez"], rec["psi"]
                dx_w = px_t - ex
                dz_w = pz_t - ez
                cand = (dx_w * dx_w + dz_w * dz_w) < (65.0 * 65.0)
                if not bool(cand.any()):
                    continue
                idx_c = torch.nonzero(cand, as_tuple=False).squeeze(1)
                c_p, s_p = math.cos(psi), math.sin(psi)
                dxl = dx_w[idx_c] * c_p - dz_w[idx_c] * s_p
                dzl = dx_w[idx_c] * s_p + dz_w[idx_c] * c_p
                keep = ~((torch.abs(dxl) < 2.15) & (dzl > -3.8) & (dzl < 4.0))
                if not bool(keep.any()):
                    continue
                idx_c = idx_c[keep]
                view_t = torch.from_numpy(rec["view"]).to(dev)
                vp_t = torch.from_numpy(rec["vp"]).to(dev)
                rgb_t = torch.from_numpy(rec["rgb"]).to(device=dev, dtype=torch.float32)
                dm_t = torch.from_numpy(rec["depth_m"]).to(device=dev, dtype=torch.float32)
                hm_t = torch.from_numpy(rec["hero_dil"]).to(device=dev)
                out = _project_and_sample_gpu(pts_t[idx_c], view_t, vp_t, rgb_t, dm_t, hm_t, rec["W"], rec["H"], 7.5, 58.0, 0.70)
                if out is None:
                    continue
                sub, rgb, z_proj, nx, ny = out
                idx_f = idx_c[sub]
                vig = torch.clamp(1.0 - 0.55 * (nx * nx), 0.15, 1.0) * torch.clamp(1.0 - 0.40 * (ny * ny), 0.25, 1.0)
                w = vig / torch.pow(z_proj, 1.65)
                if mu_t is not None:
                    diff = torch.abs(rgb - mu_t[idx_f]).mean(dim=1)
                    w = w * torch.exp(-diff / 18.0)
                acc_rgb.index_add_(0, idx_f, rgb * w.unsqueeze(1))
                acc_w.index_add_(0, idx_f, w)
            return acc_rgb, acc_w

        print(f"[Bake-Ortho/CUDA] Pass A ({work_w}x{work_h}, {len(records)}f)...", flush=True)
        rgb_a, w_a = _run_pass_gpu(None)
        mu_a = torch.zeros((N, 3), dtype=torch.float32, device=dev)
        va = w_a > 1e-6
        mu_a[va] = rgb_a[va] / w_a[va].unsqueeze(1)
        print("[Bake-Ortho/CUDA] Pass B (Huber trim)...", flush=True)
        rgb_b, w_b = _run_pass_gpu(mu_a)
        rgb_b_np = rgb_b.cpu().numpy()
        w_b_np = w_b.cpu().numpy()
        del pts_t, rgb_a, w_a, mu_a, rgb_b, w_b
        torch.cuda.empty_cache()
    else:
        def _run_pass_cpu(mu_flat=None):
            acc_rgb = np.zeros((N, 3), dtype=np.float32)
            acc_w = np.zeros((N,), dtype=np.float32)
            for rec in records:
                W, H = rec["W"], rec["H"]
                ex, ez, psi = rec["ex"], rec["ez"], rec["psi"]
                dx_r = pts_flat[:, 0] - ex
                dz_r = pts_flat[:, 2] - ez
                cand = (dx_r * dx_r + dz_r * dz_r) < (65.0 * 65.0)
                idx_c = np.nonzero(cand)[0]
                if idx_c.size == 0:
                    continue
                pc_w = pts_flat[idx_c]
                c_p, s_p = math.cos(psi), math.sin(psi)
                dx_w, dz_w = pc_w[:, 0] - ex, pc_w[:, 2] - ez
                dx_l = dx_w * c_p - dz_w * s_p
                dz_l = dx_w * s_p + dz_w * c_p
                not_hero = ~((np.abs(dx_l) < 2.15) & (dz_l > -3.8) & (dz_l < 4.0))
                idx_c, pc_w = idx_c[not_hero], pc_w[not_hero]
                if idx_c.size == 0:
                    continue
                px, py, z_proj, nx, ny = project_world_points(pc_w, rec["view"], rec["vp"], W, H)
                ok = (z_proj > 7.5) & (z_proj < 58.0) & (px >= 4.0) & (px <= W - 5.0) & (py >= 4.0) & (py <= H - 5.0)
                idx_c, px, py, z_proj, nx, ny = idx_c[ok], px[ok], py[ok], z_proj[ok], nx[ok], ny[ok]
                if idx_c.size == 0:
                    continue
                ix, iy = np.round(px).astype(np.int32), np.round(py).astype(np.int32)
                dm = rec["depth_m"][iy, ix].astype(np.float32)
                hm = rec["hero_dil"][iy, ix]
                ok2 = (dm > 0.5) & (np.abs(z_proj - dm) < 0.70) & (hm == 0)
                idx_c, px, py, z_proj, nx, ny = idx_c[ok2], px[ok2], py[ok2], z_proj[ok2], nx[ok2], ny[ok2]
                if idx_c.size == 0:
                    continue
                vig = np.clip(1.0 - 0.55 * (nx * nx), 0.15, 1.0) * np.clip(1.0 - 0.40 * (ny * ny), 0.25, 1.0)
                w = vig / np.power(z_proj, 1.65)
                rgb = bilinear_sample_rgb_np(rec["rgb"], px, py)
                if mu_flat is not None:
                    diff = np.abs(rgb - mu_flat[idx_c]).mean(axis=1)
                    w = w * np.exp(-diff / 18.0)
                np.add.at(acc_rgb, idx_c, rgb * w[:, None])
                np.add.at(acc_w, idx_c, w)
            return acc_rgb, acc_w

        print("[Bake-Ortho/CPU] Pass A...", flush=True)
        ra, wa = _run_pass_cpu(None)
        mu_a = np.zeros((N, 3), dtype=np.float32)
        va = wa > 1e-6
        mu_a[va] = ra[va] / wa[va, None]
        print("[Bake-Ortho/CPU] Pass B...", flush=True)
        rgb_b_np, w_b_np = _run_pass_cpu(mu_a)

    valid_b = (w_b_np > 1e-6).reshape((work_h, work_w))
    baked_rgb = np.zeros((work_h, work_w, 3), dtype=np.uint8)
    vb_flat = valid_b.ravel()
    if vb_flat.any():
        baked_rgb[valid_b] = np.clip((rgb_b_np[vb_flat] / w_b_np[vb_flat, None]), 0, 255).astype(np.uint8)

    w_img = w_b_np.reshape((work_h, work_w))
    cov = float(valid_b.mean() * 100.0)

    # Exact world-coordinate base layer alignment
    if orig_bounds != bounds:
        orig_sub = resample_orig_ortho_world(orig_bgra, orig_bounds, bounds, work_w, work_h)
    else:
        orig_sub = cv2.resize(orig_bgra, (work_w, work_h), interpolation=cv2.INTER_AREA)
    orig_rgb_lo = cv2.cvtColor(orig_sub[:, :, :3], cv2.COLOR_BGR2RGB)
    orig_a_lo = orig_sub[:, :, 3]
    orig_matched = lab_match_to_target(orig_rgb_lo, baked_rgb, valid_b & (orig_a_lo > 128))

    w_pos = w_img[valid_b]
    w_ref = float(np.percentile(w_pos, 18)) if w_pos.size > 50 else 1e-4
    alpha_f = np.clip(w_img / max(w_ref, 1e-6), 0.0, 1.0)
    alpha_f = cv2.GaussianBlur(alpha_f, (0, 0), sigmaX=3.2)
    comp_rgb = orig_matched.astype(np.float32) * (1.0 - alpha_f[:, :, None]) + baked_rgb.astype(np.float32) * alpha_f[:, :, None]
    comp_rgb = apply_gentle_unsharp(np.clip(comp_rgb, 0, 255).astype(np.uint8), alpha_f)

    tw = out_w if out_w is not None else max(orig_bgra.shape[1], work_w)
    th = out_h if out_h is not None else max(orig_bgra.shape[0], work_h)
    out_rgb = comp_rgb if (tw == work_w and th == work_h) else cv2.resize(comp_rgb, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    a_base = orig_a_lo if (tw == work_w and th == work_h) else cv2.resize(orig_a_lo, (tw, th), interpolation=cv2.INTER_LINEAR)
    a_nsr = (alpha_f * 255.0).astype(np.uint8) if (tw == work_w and th == work_h) else (cv2.resize(alpha_f, (tw, th), interpolation=cv2.INTER_LINEAR) * 255.0).astype(np.uint8)
    out_a = np.maximum(a_base, a_nsr)
    out_bgra = np.dstack([cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), out_a])
    print(f"[Bake-Ortho] Done in {time.time() - t0:.1f}s | Neural coverage={cov:.1f}% | out={tw}x{th}", flush=True)
    return out_bgra, cov


def bake_facade_side(
    records: List[dict],
    spine: dict,
    fac_cfg: dict,
    side_sign: float,
    orig_bgra: np.ndarray,
    label: str,
    work_w: int = 4096,
    work_h: int = 512,
) -> Tuple[np.ndarray, float]:
    t0 = time.time()
    sx = np.array(spine["x"], dtype=np.float64)
    sz = np.array(spine["z"], dtype=np.float64)
    sp = np.array(spine["psi"], dtype=np.float64)
    n_sp = len(sx)
    h_max = float(fac_cfg["h_tex_max"])
    blocks = fac_cfg.get("blocks", [])
    lat_arr = np.full(n_sp, 15.3, dtype=np.float64)
    h_arr = np.full(n_sp, 15.6, dtype=np.float64)
    for b_idx, blk in enumerate(blocks):
        i0 = max(0, int(blk["i0"]))
        next_i0 = int(blocks[b_idx + 1]["i0"]) if (b_idx + 1 < len(blocks)) else int(blk["i1"])
        i1 = min(n_sp - 1, max(int(blk["i1"]), next_i0))
        lat_arr[i0 : i1 + 1] = float(blk["lat"])
        h_arr[i0 : i1 + 1] = float(blk["height"])

    us = (np.arange(work_w, dtype=np.float64) + 0.5) / work_w
    vs = (np.arange(work_h, dtype=np.float64) + 0.5) / work_h
    u_idx = us * (n_sp - 1)
    bx = np.interp(u_idx, np.arange(n_sp), sx)
    bz = np.interp(u_idx, np.arange(n_sp), sz)
    bp = np.interp(u_idx, np.arange(n_sp), sp)
    blat = np.interp(u_idx, np.arange(n_sp), lat_arr)
    bh = np.interp(u_idx, np.arange(n_sp), h_arr)

    xw_1d = bx + (side_sign * blat) * np.cos(bp)
    zw_1d = bz - (side_sign * blat) * np.sin(bp)
    nx_1d = -side_sign * np.cos(bp)
    nz_1d = side_sign * np.sin(bp)
    yw_1d = (1.0 - vs) * h_max

    gx, gy = np.meshgrid(xw_1d.astype(np.float32), yw_1d.astype(np.float32))
    gz, _ = np.meshgrid(zw_1d.astype(np.float32), yw_1d.astype(np.float32))
    gnx, _ = np.meshgrid(nx_1d.astype(np.float32), yw_1d.astype(np.float32))
    gnz, _ = np.meshgrid(nz_1d.astype(np.float32), yw_1d.astype(np.float32))
    h_mask = gy <= np.broadcast_to(bh.astype(np.float32)[None, :], (work_h, work_w))

    pts_flat = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    nrm_flat = np.stack([gnx.ravel(), np.zeros_like(gnx).ravel(), gnz.ravel()], axis=1)
    in_blk_flat = h_mask.ravel()
    N = pts_flat.shape[0]
    use_gpu = HAS_CUDA and N <= 4_500_000

    COS_MIN = 0.28
    Z_MAX = 54.0

    if use_gpu:
        dev = torch.device("cuda")
        pts_t = torch.from_numpy(pts_flat).to(dev)
        nrm_t = torch.from_numpy(nrm_flat).to(dev)
        in_blk_t = torch.from_numpy(in_blk_flat).to(dev)

        def _run_pass_gpu(mu_t=None):
            acc_rgb = torch.zeros((N, 3), dtype=torch.float32, device=dev)
            acc_w = torch.zeros((N,), dtype=torch.float32, device=dev)
            for rec in records:
                ex, ez = rec["ex"], rec["ez"]
                eye = rec["eye_w"]
                dx_r = pts_t[:, 0] - ex
                dz_r = pts_t[:, 2] - ez
                cand = in_blk_t & ((dx_r * dx_r + dz_r * dz_r) < ((Z_MAX + 4.0) ** 2))
                if not bool(cand.any()):
                    continue
                idx_c = torch.nonzero(cand, as_tuple=False).squeeze(1)
                pc_w = pts_t[idx_c]
                nc_w = nrm_t[idx_c]
                tcx = eye[0] - pc_w[:, 0]
                tcy = eye[1] - pc_w[:, 1]
                tcz = eye[2] - pc_w[:, 2]
                dist = torch.sqrt(tcx * tcx + tcy * tcy + tcz * tcz)
                cos_inc = (nc_w[:, 0] * tcx + nc_w[:, 2] * tcz) / torch.clamp(dist, min=1e-4)
                ok_ang = (cos_inc > COS_MIN) & (dist > 10.0) & (dist < (Z_MAX + 2.0))
                if not bool(ok_ang.any()):
                    continue
                idx_c = idx_c[ok_ang]
                cos_inc = cos_inc[ok_ang]
                view_t = torch.from_numpy(rec["view"]).to(dev)
                vp_t = torch.from_numpy(rec["vp"]).to(dev)
                rgb_t = torch.from_numpy(rec["rgb"]).to(device=dev, dtype=torch.float32)
                dm_t = torch.from_numpy(rec["depth_m"]).to(device=dev, dtype=torch.float32)
                hm_t = torch.from_numpy(rec["hero_dil"]).to(device=dev)
                out = _project_and_sample_gpu(pts_t[idx_c], view_t, vp_t, rgb_t, dm_t, hm_t, rec["W"], rec["H"], 9.5, Z_MAX, 0.90)
                if out is None:
                    continue
                sub, rgb, z_proj, _, _ = out
                idx_f = idx_c[sub]
                cos_f = cos_inc[sub]
                w = torch.pow(cos_f, 1.55) / torch.pow(z_proj, 1.45)
                if mu_t is not None:
                    diff = torch.abs(rgb - mu_t[idx_f]).mean(dim=1)
                    w = w * torch.exp(-diff / 22.0)
                acc_rgb.index_add_(0, idx_f, rgb * w.unsqueeze(1))
                acc_w.index_add_(0, idx_f, w)
            return acc_rgb, acc_w

        print(f"[Bake-Facade-{label}/CUDA] Pass A ({work_w}x{work_h})...", flush=True)
        ra, wa = _run_pass_gpu(None)
        mu_a = torch.zeros((N, 3), dtype=torch.float32, device=dev)
        va = wa > 1e-6
        mu_a[va] = ra[va] / wa[va].unsqueeze(1)
        print(f"[Bake-Facade-{label}/CUDA] Pass B (Huber trim)...", flush=True)
        rgb_b, w_b = _run_pass_gpu(mu_a)
        rgb_b_np = rgb_b.cpu().numpy()
        w_b_np = w_b.cpu().numpy()
        del pts_t, nrm_t, in_blk_t, ra, wa, mu_a, rgb_b, w_b
        torch.cuda.empty_cache()
    else:
        def _run_pass_cpu(mu_flat=None):
            acc_rgb = np.zeros((N, 3), dtype=np.float32)
            acc_w = np.zeros((N,), dtype=np.float32)
            for rec in records:
                W, H = rec["W"], rec["H"]
                ex, ez = rec["ex"], rec["ez"]
                eye = rec["eye_w"]
                dx_r = pts_flat[:, 0] - ex
                dz_r = pts_flat[:, 2] - ez
                cand = in_blk_flat & ((dx_r * dx_r + dz_r * dz_r) < ((Z_MAX + 4.0) ** 2))
                idx_c = np.nonzero(cand)[0]
                if idx_c.size == 0:
                    continue
                pc_w, nc_w = pts_flat[idx_c], nrm_flat[idx_c]
                tcx, tcy, tcz = eye[0] - pc_w[:, 0], eye[1] - pc_w[:, 1], eye[2] - pc_w[:, 2]
                dist = np.sqrt(tcx * tcx + tcy * tcy + tcz * tcz)
                cos_inc = (nc_w[:, 0] * tcx + nc_w[:, 2] * tcz) / np.maximum(dist, 1e-4)
                ok_ang = (cos_inc > COS_MIN) & (dist > 10.0) & (dist < (Z_MAX + 2.0))
                idx_c, pc_w, cos_inc = idx_c[ok_ang], pc_w[ok_ang], cos_inc[ok_ang]
                if idx_c.size == 0:
                    continue
                px, py, z_proj, _, _ = project_world_points(pc_w, rec["view"], rec["vp"], W, H)
                ok = (z_proj > 9.5) & (z_proj < Z_MAX) & (px >= 4.0) & (px <= W - 5.0) & (py >= 4.0) & (py <= H - 5.0)
                idx_c, px, py, z_proj, cos_inc = idx_c[ok], px[ok], py[ok], z_proj[ok], cos_inc[ok]
                if idx_c.size == 0:
                    continue
                ix, iy = np.round(px).astype(np.int32), np.round(py).astype(np.int32)
                dm = rec["depth_m"][iy, ix].astype(np.float32)
                hm = rec["hero_dil"][iy, ix]
                ok2 = (dm > 0.5) & (np.abs(z_proj - dm) < 0.90) & (hm == 0)
                idx_c, px, py, z_proj, cos_inc = idx_c[ok2], px[ok2], py[ok2], z_proj[ok2], cos_inc[ok2]
                if idx_c.size == 0:
                    continue
                w = np.power(cos_inc, 1.55) / np.power(z_proj, 1.45)
                rgb = bilinear_sample_rgb_np(rec["rgb"], px, py)
                if mu_flat is not None:
                    diff = np.abs(rgb - mu_flat[idx_c]).mean(axis=1)
                    w = w * np.exp(-diff / 22.0)
                np.add.at(acc_rgb, idx_c, rgb * w[:, None])
                np.add.at(acc_w, idx_c, w)
            return acc_rgb, acc_w

        print(f"[Bake-Facade-{label}/CPU] Pass A...", flush=True)
        ra, wa = _run_pass_cpu(None)
        mu_a = np.zeros((N, 3), dtype=np.float32)
        va = wa > 1e-6
        mu_a[va] = ra[va] / wa[va, None]
        print(f"[Bake-Facade-{label}/CPU] Pass B...", flush=True)
        rgb_b_np, w_b_np = _run_pass_cpu(mu_a)

    valid_b = (w_b_np > 1e-6).reshape((work_h, work_w))
    baked_rgb = np.zeros((work_h, work_w, 3), dtype=np.uint8)
    vb_flat = valid_b.ravel()
    if vb_flat.any():
        baked_rgb[valid_b] = np.clip((rgb_b_np[vb_flat] / w_b_np[vb_flat, None]), 0, 255).astype(np.uint8)

    w_img = w_b_np.reshape((work_h, work_w))
    cov = float(valid_b[h_mask].mean() * 100.0) if h_mask.any() else 0.0

    orig_h, orig_w = orig_bgra.shape[:2]
    orig_rgb_lo = cv2.cvtColor(cv2.resize(orig_bgra[:, :, :3], (work_w, work_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    orig_matched = lab_match_to_target(orig_rgb_lo, baked_rgb, valid_b & h_mask)

    w_pos = w_img[valid_b]
    w_ref = float(np.percentile(w_pos, 15)) if w_pos.size > 50 else 1e-4
    alpha_f = np.clip(w_img / max(w_ref, 1e-6), 0.0, 1.0)
    alpha_f = cv2.GaussianBlur(alpha_f, (0, 0), sigmaX=3.0)
    comp_rgb = orig_matched.astype(np.float32) * (1.0 - alpha_f[:, :, None]) + baked_rgb.astype(np.float32) * alpha_f[:, :, None]
    comp_rgb = apply_gentle_unsharp(np.clip(comp_rgb, 0, 255).astype(np.uint8), alpha_f)

    out_w = max(orig_w, work_w)
    out_h = max(orig_h, work_h)
    out_rgb = comp_rgb if (out_w == work_w and out_h == work_h) else cv2.resize(comp_rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    out_a = orig_bgra[:, :, 3] if (orig_w == out_w and orig_h == out_h) else cv2.resize(orig_bgra[:, :, 3], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    out_bgra = np.dstack([cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), out_a])
    print(f"[Bake-Facade-{label}] Done in {time.time() - t0:.1f}s | Neural coverage={cov:.1f}% | out={out_w}x{out_h}", flush=True)
    return out_bgra, cov


def detect_has_buildings(fac_cfg: dict, orig_bgra: np.ndarray, cov_pct: float) -> Tuple[bool, float]:
    """Use `bldg_ratio` from `scene.json` if present, else estimate from facade edge structure."""
    if "bldg_ratio" in fac_cfg:
        br = float(fac_cfg["bldg_ratio"])
        return (br >= 0.22), round(br, 3)
    # Fallback heuristic for older cached clips: horizontal+vertical architectural edge coherence
    gray = cv2.cvtColor(orig_bgra[:, :, :3], cv2.COLOR_BGR2GRAY)
    alpha = orig_bgra[:, :, 3] > 64
    if alpha.sum() < 200:
        return True, 0.5
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    hv_ratio = float(((gx[alpha] > 28) | (gy[alpha] > 28)).mean())
    return (cov_pct >= 25.0 and hv_ratio >= 0.14), round(hv_ratio, 3)


def bake_sky_panorama(records: List[dict], orig_bgr: np.ndarray = None, sky_size: Tuple[int, int] = (1024, 4096)) -> Tuple[np.ndarray, List[float]]:
    H_p, W_p = sky_size
    el_bins = np.linspace(-6.0, 64.0, 71)
    bin_rgb = np.zeros((70, 3), dtype=np.float64)
    bin_cnt = np.zeros((70,), dtype=np.float64)

    step = max(1, len(records) // 64)
    for rec in records[::step]:
        dm = rec["depth_m"]
        sky_m = dm[: rec["H"] // 3, :] <= 0.1
        if sky_m.sum() < 120:
            continue
        ys, xs = np.nonzero(sky_m)
        rgb = rec["rgb"][ys, xs].astype(np.float64)
        W, H = rec["W"], rec["H"]
        fy = 1.0 / math.tan(math.radians(rec["fov_y"]) * 0.5)
        fx = fy / (W / float(H))
        ndc_x = (xs / (W - 1.0)) * 2.0 - 1.0
        ndc_y = 1.0 - (ys / (H - 1.0)) * 2.0
        rc = np.stack([ndc_x / fx, ndc_y / fy, -np.ones_like(ndc_x)], axis=1)
        rc /= np.linalg.norm(rc, axis=1, keepdims=True)
        rw = rc @ rec["view"][:3, :3]
        el_deg = np.degrees(np.arcsin(np.clip(rw[:, 1], -1.0, 1.0)))
        bi = np.clip(((el_deg - (-6.0)) / 1.0).astype(np.int32), 0, 69)
        np.add.at(bin_rgb, bi, rgb)
        np.add.at(bin_cnt, bi, 1.0)

    valid = bin_cnt > 10
    el_mid = (el_bins[:-1] + el_bins[1:]) * 0.5
    if valid.any():
        sky_curve = np.zeros((70, 3), dtype=np.float32)
        for c in range(3):
            vals = bin_rgb[valid, c] / bin_cnt[valid]
            sky_curve[:, c] = np.interp(el_mid, el_mid[valid], vals)
        obs_mean = sky_curve.mean(axis=0)
        obs_lum = float(obs_mean.mean())
        blue_excess = float(obs_mean[2] - obs_mean[0])
        hi_mask = el_mid > 22.0
        if obs_lum > 110.0:
            if blue_excess > 18.0:
                zen_col = np.clip(obs_mean * np.array([0.62, 0.78, 0.96], dtype=np.float32), 80.0, 230.0)
            else:
                zen_col = np.array([182.0, 194.0, 210.0], dtype=np.float32)
        elif obs_lum > 45.0:
            zen_col = np.array([36.0, 48.0, 74.0], dtype=np.float32)
        else:
            zen_col = np.array([14.0, 18.0, 28.0], dtype=np.float32)
        sky_curve[hi_mask] = sky_curve[hi_mask] * 0.65 + zen_col * 0.35
    else:
        obs_lum = 195.0
        sky_curve = np.linspace([214, 216, 222], [176, 188, 206], 70).astype(np.float32)

    el_rows = np.linspace(64.0, -6.0, H_p, dtype=np.float32)
    pano = np.zeros((H_p, W_p, 3), dtype=np.float32)
    for c in range(3):
        col_1d = np.interp(el_rows, el_mid, sky_curve[:, c])
        pano[:, :, c] = col_1d[:, None]

    az = np.linspace(0.0, 2.0 * math.pi, W_p, endpoint=False, dtype=np.float32)
    el_rad = np.radians(el_rows)
    wisp = (
        0.45 * np.sin(az[None, :] * 3.0 + el_rad[:, None] * 6.0)
        + 0.30 * np.cos(az[None, :] * 7.0 - el_rad[:, None] * 11.0 + 1.2)
        + 0.25 * np.sin(az[None, :] * 13.0 + el_rad[:, None] * 4.0 + 2.4)
    )
    wisp_amp = 7.5 * float(np.clip(obs_lum / 160.0, 0.15, 1.0))
    cloud_env = np.clip((el_rows[:, None] - 2.0) / 14.0, 0.0, 1.0) * np.clip((58.0 - el_rows[:, None]) / 24.0, 0.0, 1.0)
    pano = np.clip(pano + wisp[:, :, None] * wisp_amp * cloud_env[:, :, None], 0.0, 255.0).astype(np.uint8)

    hz_mask = (el_mid >= 0.0) & (el_mid <= 8.0)
    hz_rgb = sky_curve[hz_mask].mean(axis=0) / 255.0 if hz_mask.any() else np.array([0.82, 0.83, 0.85])
    fog_col = [round(float(np.clip(v, 0.04, 0.92)), 3) for v in hz_rgb]
    print(f"[Bake-Sky] Done {W_p}x{H_p} seamless sky dome (lum={obs_lum:.1f}) | nsr_fog_col={fog_col}", flush=True)
    return cv2.cvtColor(pano, cv2.COLOR_RGB2BGR), fog_col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", default="", help="Generic output/clip_cache/3dai_* directory to rebake in-place with *_nsr.png outputs")
    ap.add_argument("--pass-dirs", nargs="+", default=[])
    ap.add_argument("--hd-meta", default=os.path.join(ROOT_DIR, "output", "hd_rebake", "hd_rebake_meta.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "output", "hd_rebake"))
    args = ap.parse_args()

    t_all = time.time()
    is_clip_mode = bool(args.clip_dir)
    if is_clip_mode:
        cdir = os.path.abspath(args.clip_dir)
        scene_data = json.load(open(os.path.join(cdir, "scene.json"), "r", encoding="utf-8"))
        hd_meta = json.load(open(os.path.join(cdir, "hd_meta.json"), "r", encoding="utf-8"))
        out_dir = cdir
        spine = hd_meta.get("extended_spine") or scene_data["spine"]
        facades = hd_meta.get("extended_facades") or scene_data["facades"]
        pass_dirs = args.pass_dirs or sorted(
            os.path.join(cdir, "_nsr_passes", d)
            for d in os.listdir(os.path.join(cdir, "_nsr_passes"))
            if d.startswith("pass_") and os.path.isdir(os.path.join(cdir, "_nsr_passes", d))
        )
    else:
        hd_meta = json.load(open(args.hd_meta, "r", encoding="utf-8"))
        out_dir = args.out_dir
        spine = hd_meta["extended_spine"]
        facades = hd_meta["extended_facades"]
        pass_dirs = args.pass_dirs or [
            os.path.join(ROOT_DIR, "output", "neuralsrender_poc", f"nsr_bake_p{i}")
            for i in range(4)
        ]

    os.makedirs(out_dir, exist_ok=True)
    records = load_bake_passes(pass_dirs)
    verify_projection_alignment(records)

    orig_ortho = cv2.imread(hd_meta["ortho_hd_png"], cv2.IMREAD_UNCHANGED)
    orig_fac_l = cv2.imread(hd_meta["facade_left_8k"], cv2.IMREAD_UNCHANGED)
    orig_fac_r = cv2.imread(hd_meta["facade_right_8k"], cv2.IMREAD_UNCHANGED)
    sky_src_path = hd_meta.get("sky_far_pano_png", "")
    orig_sky = cv2.imread(sky_src_path, cv2.IMREAD_COLOR) if (sky_src_path and os.path.exists(sky_src_path)) else None
    orig_bounds = tuple(float(v) for v in hd_meta["ortho_hd_bounds"])

    if is_clip_mode:
        # Tight trajectory-hugging HD corridor ortho (~5-8 cm/px!)
        exs = [r["ex"] for r in records]
        ezs = [r["ez"] for r in records]
        nsr_bounds = (
            round(min(exs) - 24.0, 3),
            round(max(exs) + 24.0, 3),
            round(min(ezs) - 24.0, 3),
            round(max(ezs) + 24.0, 3),
        )
        span_x = max(10.0, nsr_bounds[1] - nsr_bounds[0])
        span_z = max(10.0, nsr_bounds[3] - nsr_bounds[2])
        if span_z >= span_x:
            o_work_h = 2048
            o_work_w = int(np.clip(round(2048.0 * span_x / span_z), 640, 2048))
        else:
            o_work_w = 2048
            o_work_h = int(np.clip(round(2048.0 * span_z / span_x), 640, 2048))
        cm_px = max(span_x / o_work_w, span_z / o_work_h) * 100.0
        print(f"[TightOrtho] bounds={nsr_bounds} ({span_x:.1f}x{span_z:.1f}m) -> {o_work_w}x{o_work_h} (~{cm_px:.1f} cm/px)", flush=True)
        o_out_w, o_out_h = o_work_w, o_work_h
        f_work_w, f_work_h = 2048, 512
        sky_size = (512, 2048)
        p_ortho = os.path.join(out_dir, "ortho_nsr.png")
        p_fac_l = os.path.join(out_dir, "facade_left_nsr.png")
        p_fac_r = os.path.join(out_dir, "facade_right_nsr.png")
        p_sky = os.path.join(out_dir, "sky_pano_nsr.png")
    else:
        nsr_bounds = orig_bounds
        o_work_w, o_work_h = 1024, 4096
        o_out_w, o_out_h = orig_ortho.shape[1], orig_ortho.shape[0]
        f_work_w, f_work_h = 4096, 512
        sky_size = (1024, 4096)
        p_ortho = os.path.join(out_dir, "ortho_corridor_hd_nsr.png")
        p_fac_l = os.path.join(out_dir, "facade_left_8k_nsr.png")
        p_fac_r = os.path.join(out_dir, "facade_right_8k_nsr.png")
        p_sky = os.path.join(out_dir, "sky_far_pano_4k_nsr.png")

    ortho_nsr, cov_ortho = bake_ground_ortho(
        records, nsr_bounds, orig_ortho, orig_bounds, work_w=o_work_w, work_h=o_work_h, out_w=o_out_w, out_h=o_out_h
    )
    fac_l_nsr, cov_l = bake_facade_side(
        records, spine, facades["left"], +1.0, orig_fac_l, "LEFT", work_w=f_work_w, work_h=f_work_h
    )
    fac_r_nsr, cov_r = bake_facade_side(
        records, spine, facades["right"], -1.0, orig_fac_r, "RIGHT", work_w=f_work_w, work_h=f_work_h
    )
    sky_nsr, fog_col = bake_sky_panorama(records, orig_sky, sky_size=sky_size)

    has_bldg_l, br_l = detect_has_buildings(facades["left"], orig_fac_l, cov_l)
    has_bldg_r, br_r = detect_has_buildings(facades["right"], orig_fac_r, cov_r)
    print(f"[OpenRoadCheck] has_buildings: left={has_bldg_l} ({br_l}), right={has_bldg_r} ({br_r})", flush=True)

    cv2.imwrite(p_ortho, ortho_nsr)
    cv2.imwrite(p_fac_l, fac_l_nsr)
    cv2.imwrite(p_fac_r, fac_r_nsr)
    cv2.imwrite(p_sky, sky_nsr)

    meta_out = {
        "source_passes": [os.path.abspath(d) for d in pass_dirs],
        "num_frames_fused": len(records),
        "ortho_hd_nsr": p_ortho,
        "facade_left_nsr": p_fac_l,
        "facade_right_nsr": p_fac_r,
        "sky_pano_nsr": p_sky,
        "nsr_ortho_bounds": list(nsr_bounds),
        "nsr_fog_col": fog_col,
        "has_buildings": {"left": bool(has_bldg_l), "right": bool(has_bldg_r)},
        "bldg_ratio": {"left": br_l, "right": br_r},
        "coverage_pct": {
            "ortho": round(cov_ortho, 1),
            "facade_left": round(cov_l, 1),
            "facade_right": round(cov_r, 1),
        },
        "bake_elapsed_sec": round(time.time() - t_all, 1),
    }
    meta_path = os.path.join(out_dir, "nsr_rebake_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)

    # Visual BEFORE vs AFTER audit sheet
    def strip(bgr, title, w=1200, h=220):
        im = cv2.resize(bgr[:, :, :3], (w, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (660, 30), (14, 18, 26), -1)
        cv2.putText(im, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (100, 235, 255), 1, cv2.LINE_AA)
        return im

    if is_clip_mode:
        orig_crop = resample_orig_ortho_world(orig_ortho, orig_bounds, nsr_bounds, ortho_nsr.shape[1], ortho_nsr.shape[0])
        if ortho_nsr.shape[0] > ortho_nsr.shape[1]:
            o_bef_show = cv2.rotate(orig_crop[:, :, :3], cv2.ROTATE_90_COUNTERCLOCKWISE)
            o_aft_show = cv2.rotate(ortho_nsr[:, :, :3], cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            o_bef_show = orig_crop[:, :, :3]
            o_aft_show = ortho_nsr[:, :, :3]
        rows = [
            strip(o_bef_show, f"BEFORE: Tight Ortho ({ortho_nsr.shape[1]}x{ortho_nsr.shape[0]})", h=260),
            strip(o_aft_show, f"AFTER : NeuralSRender 5B HD Ortho (cov={cov_ortho:.1f}%)", h=260),
            strip(orig_fac_l, f"BEFORE: Camera-Baked Left Facade (has_bldg={has_bldg_l})"),
            strip(fac_l_nsr, f"AFTER : NeuralSRender 5B Left Facade (cov={cov_l:.1f}%)"),
            strip(orig_fac_r, f"BEFORE: Camera-Baked Right Facade (has_bldg={has_bldg_r})"),
            strip(fac_r_nsr, f"AFTER : NeuralSRender 5B Right Facade (cov={cov_r:.1f}%)"),
            strip(sky_nsr, f"AFTER : NeuralSRender 5B Adaptive Sky Dome (fog={fog_col})"),
        ]
    else:
        o_bef = cv2.rotate(orig_ortho[1200:6800, :, :3], cv2.ROTATE_90_COUNTERCLOCKWISE)
        o_aft = cv2.rotate(ortho_nsr[1200:6800, :, :3], cv2.ROTATE_90_COUNTERCLOCKWISE)
        sky_bef_im = orig_sky if orig_sky is not None else np.full((220, 1200, 3), 205, dtype=np.uint8)
        rows = [
            strip(o_bef, "BEFORE: Camera-Baked Road Ortho (240m)"),
            strip(o_aft, f"AFTER : NeuralSRender 5B Road Ortho (cov={cov_ortho:.1f}%)"),
            strip(orig_fac_l[:, 800:6600], "BEFORE: Camera-Baked Left Facade (8K)"),
            strip(fac_l_nsr[:, 800:6600], f"AFTER : NeuralSRender 5B Left Facade (cov={cov_l:.1f}%)"),
            strip(orig_fac_r[:, 800:6600], "BEFORE: Camera-Baked Right Facade (8K)"),
            strip(fac_r_nsr[:, 800:6600], f"AFTER : NeuralSRender 5B Right Facade (cov={cov_r:.1f}%)"),
            strip(sky_bef_im, "BEFORE: Original Sky Panorama"),
            strip(sky_nsr, f"AFTER : NeuralSRender 5B Overcast Sky (fog={fog_col})"),
        ]
    audit_jpg = os.path.join(out_dir, "nsr_rebake_audit.jpg")
    cv2.imwrite(audit_jpg, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])

    print(f"[NSR_REBAKE_OK] meta={meta_path} | audit={audit_jpg} | total={time.time()-t_all:.1f}s (cuda={HAS_CUDA})", flush=True)


if __name__ == "__main__":
    main()
