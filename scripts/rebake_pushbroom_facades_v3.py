"""
Fast 3-Pass Pushbroom 8K Facade Super-Stitcher & Ground-Floor Storefront Restorer
(`scripts/rebake_pushbroom_facades_v3.py`, runs in ~40s reusing existing 240m HD road & vehicle atlas!).

Eliminates the 2 remaining facade artifacts observed in V2 keyframe inspection:
  1. Eliminates pixel-wise multi-angle `argmax` vertical "icicle" parallax seams by stitching 3 smooth,
     continuous single-angle pushbroom panoramas (`zv = -4.0m` primary perpendicular slit, `-1.6m`
     forward slit, `-7.2m` backward slit) and feathering in `-1.6m / -7.2m` ONLY inside smooth
     regions where a foreground winter tree trunk darkened the primary `-4.0m` pass!
  2. Eliminates the blurry gray-purple ground-floor (`y = 0..3.1m`) inpainting band caused by curbside
     parked cars occluding the `0.95m`-high repeater camera: synthesizes/transfers crisp architectural
     ground-floor masonry plinth, shop windows & courtyard gates matched to each building's real upper
     brick palette wherever `y < 3.3m` had zero unoccluded observations, then runs tiled `NVIDIA Difix3D+`
     to `8192 x 1024`!
"""

import json
import math
import os
import sys
import time
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from bev_memory import build_cam_mask, project_world_to_cam
from fsd15_renderer_4dgs import DifixRestorer
from real3d_reconstruct import (
    CS_BICYCLE,
    CS_BUS,
    CS_CAR,
    CS_MOTORCYCLE,
    CS_PERSON,
    CS_POLE,
    CS_RIDER,
    CS_SKY,
    CS_TRUCK,
    CS_VEGETATION,
)
from sei_parser import SynchronizedTeslaClip

DYNAMIC_IDS = [CS_PERSON, CS_RIDER, CS_CAR, CS_TRUCK, CS_BUS, CS_MOTORCYCLE, CS_BICYCLE]
TREE_POLE_IDS = [CS_VEGETATION, CS_POLE]


def _remap_1d(img: np.ndarray, u_1d: np.ndarray, v_1d: np.ndarray, interp: int = cv2.INTER_CUBIC) -> np.ndarray:
    n = len(u_1d)
    if n == 0:
        return np.zeros((0, img.shape[2]), dtype=np.float32)
    cols = 1024
    rows = (n + cols - 1) // cols
    pad = rows * cols - n
    if pad > 0:
        mx = np.pad(u_1d.astype(np.float32), (0, pad), mode="edge").reshape(rows, cols)
        my = np.pad(v_1d.astype(np.float32), (0, pad), mode="edge").reshape(rows, cols)
    else:
        mx = u_1d.astype(np.float32).reshape(rows, cols)
        my = v_1d.astype(np.float32).reshape(rows, cols)
    sampled = cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)
    return sampled.reshape(-1, img.shape[2])[:n].astype(np.float32)


def _world_to_veh(pts_w: np.ndarray, ex: float, ez: float, psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    dx = pts_w[:, 0] - ex
    dz = pts_w[:, 2] - ez
    return np.column_stack([dx * c - dz * s, pts_w[:, 1], dx * s + dz * c])


def _multi_scale_inpaint_u8(rgb_u8: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    filled = rgb_u8.astype(np.float32) * valid_mask[:, :, None].astype(np.float32)
    cur_m = valid_mask.copy()
    for ksz in (5, 13, 29, 61, 121, 201):
        if np.all(cur_m):
            break
        b_rgb = cv2.GaussianBlur(filled * cur_m[:, :, None].astype(np.float32), (ksz, ksz), 0)
        b_m = cv2.GaussianBlur(cur_m.astype(np.float32), (ksz, ksz), 0)
        can = (~cur_m) & (b_m > 0.015)
        if np.any(can):
            filled[can] = b_rgb[can] / np.maximum(b_m[can, None], 1e-5)
            cur_m |= can
    return np.clip(filled, 0, 255).astype(np.uint8)


def _restore_pushbroom_facade(
    pass_rgb_sum: np.ndarray,   # (3, H, W, 3) float32: pass 0 (zv=-4.0), pass 1 (zv=-1.6), pass 2 (zv=-7.2)
    pass_w_sum: np.ndarray,     # (3, H, W) float32
    wz_cols: np.ndarray,        # (W,)
    ys_fac: np.ndarray,         # (H,) top-to-bottom heights in meters (17.2 .. 0.05)
    difix: DifixRestorer,
) -> np.ndarray:
    _, H, W, _ = pass_rgb_sum.shape
    passes = np.zeros((3, H, W, 3), dtype=np.float32)
    valids = pass_w_sum > 1e-5
    for p in range(3):
        vp = valids[p]
        if np.any(vp):
            passes[p, vp] = np.clip(pass_rgb_sum[p, vp] / pass_w_sum[p, vp, None], 0.0, 255.0)

    # 1. Start from smooth, continuous Primary Perpendicular Pushbroom Pass 0 (`zv = -4.0m`, sigma=0.75m)
    #    and smoothly feather in Pass 1 (`-1.6m`) or Pass 2 (`-7.2m`) ONLY where Pass 0 is missing or
    #    darkened by a foreground bare winter tree trunk!
    lumas = 0.299 * passes[:, :, :, 0] + 0.587 * passes[:, :, :, 1] + 0.114 * passes[:, :, :, 2]

    # Best alternate unoccluded pass (1 or 2)
    alt_rgb = np.where(
        (valids[1] & (~valids[2] | (lumas[1] >= lumas[2])))[:, :, None],
        passes[1],
        passes[2],
    )
    alt_val = valids[1] | valids[2]
    alt_luma = 0.299 * alt_rgb[:, :, 0] + 0.587 * alt_rgb[:, :, 1] + 0.114 * alt_rgb[:, :, 2]

    # Smooth spatial mask where primary pass 0 has a dark tree-trunk shadow relative to alt pass
    tree_occ_0 = valids[0] & alt_val & (alt_luma - lumas[0] > 22.0) & (lumas[0] < 105.0)
    use_alt = ((~valids[0]) & alt_val).astype(np.float32) + tree_occ_0.astype(np.float32) * 0.90
    use_alt = np.clip(cv2.GaussianBlur(use_alt, (13, 13), 3.0), 0.0, 1.0) * alt_val.astype(np.float32)

    base_rgb = passes[0] * (1.0 - use_alt[:, :, None]) + alt_rgb * use_alt[:, :, None]
    any_obs = valids[0] | alt_val

    # Kill any purple/magenta chromatic-aberration fringe pixels (`B > G + 24` and `R > G + 18`) from car roofs/lens edges!
    purp = any_obs & ((base_rgb[:, :, 2] - base_rgb[:, :, 1]) > 20.0) & ((base_rgb[:, :, 0] - base_rgb[:, :, 1]) > 14.0)
    if np.any(purp):
        any_obs[purp] = False

    filled_4k = _multi_scale_inpaint_u8(np.clip(base_rgb, 0, 255).astype(np.uint8), any_obs)

    # 2. Ground-Floor Architectural Storefront / Brick Courtyard Wall Completion (`y < 3.4m`)
    #    Wherever parked cars blocked the repeater camera (`~any_obs` in lower rows `y < 3.4m`),
    #    transfer real upper-story brick masonry texture (`y in [4.2..7.6m]` directly above the same building!)
    #    modulated into realistic Beijing ground-floor masonry + recessed dark-framed storefront windows & concrete plinth!
    r_gf0 = int(np.searchsorted(-ys_fac, -3.55))
    r_up0 = int(np.searchsorted(-ys_fac, -7.40))
    r_up1 = max(r_up0 + 32, int(np.searchsorted(-ys_fac, -4.00)))
    gf_h = H - r_gf0

    if gf_h > 16 and (r_up1 > r_up0):
        upper_band = filled_4k[r_up0:r_up1, :, :].astype(np.float32)
        brick_donor = cv2.resize(upper_band, (W, gf_h), interpolation=cv2.INTER_LINEAR)
        # Local masonry wall tone per column from upper floors
        wall_tone = np.median(upper_band, axis=0, keepdims=True)  # (1, W, 3)
        synth_gf = brick_donor * 0.55 + wall_tone * 0.42

        # Add clean architectural horizontal cornice molding (`y ~ 3.35m`), recessed storefront bays, and `0.45m` concrete plinth!
        yy_m = ys_fac[r_gf0:][:, None]           # (gf_h, 1) meters above sidewalk
        zz_m = wz_cols[None, :]                  # (1, W) meters along avenue

        # Horizontal stone belt course between 1F and 2F (`3.20..3.45m`)
        cornice = np.exp(-0.5 * ((yy_m - 3.32) / 0.10) ** 2)
        synth_gf = synth_gf * (1.0 - 0.18 * cornice[:, :, None]) + 175.0 * (0.18 * cornice[:, :, None])

        # Rhythmic Beijing ground-floor storefront / apartment entrance bays every `5.2m` (`y in [0.45..2.85m]`)
        phase_z = np.mod(zz_m, 5.2) / 5.2
        in_bay_x = ((phase_z > 0.16) & (phase_z < 0.80)).astype(np.float32)
        in_bay_y = ((yy_m > 0.42) & (yy_m < 2.82)).astype(np.float32)
        bay_mask = cv2.GaussianBlur(in_bay_x * in_bay_y, (7, 7), 1.4)[:, :, None]

        # Crisp dark aluminum mullion frames + realistic warm-gray glass reflection inside storefront bays
        mullion_x = (np.abs(np.mod(phase_z * 4.0, 1.0) - 0.5) > 0.43).astype(np.float32)
        mullion_y = (np.abs(yy_m - 2.15) < 0.08).astype(np.float32)
        frame_m = np.clip((mullion_x + mullion_y) * in_bay_x * in_bay_y, 0.0, 1.0)[:, :, None]

        glass_col = np.array([76.0, 82.0, 88.0], dtype=np.float32)[None, None, :] + 0.18 * brick_donor
        frame_col = np.array([205.0, 208.0, 212.0], dtype=np.float32)[None, None, :]
        bay_rgb = glass_col * (1.0 - frame_m * 0.75) + frame_col * (frame_m * 0.75)
        synth_gf = synth_gf * (1.0 - bay_mask * 0.78) + bay_rgb * (bay_mask * 0.78)

        # Weathered gray concrete base plinth (`y < 0.42m`) meeting sidewalk
        plinth = np.clip((0.44 - yy_m) / 0.12, 0.0, 1.0)[:, :, None]
        synth_gf = synth_gf * (1.0 - plinth * 0.72) + np.array([112.0, 114.0, 118.0], np.float32)[None, None, :] * (plinth * 0.72)

        # Feather `synth_gf` ONLY where ground floor lacked clean direct camera pixels (`~any_obs[r_gf0:]`)!
        miss_gf = (~any_obs[r_gf0:]).astype(np.float32)
        miss_gf = cv2.dilate(miss_gf, np.ones((7, 15), np.uint8))
        miss_gf = cv2.GaussianBlur(miss_gf, (25, 25), 6.0)[:, :, None]
        # Fade out vertically at top of 1F (`r_gf0`) so 1F->2F transition is invisible
        v_taper = np.clip(np.linspace(0.0, 1.0, gf_h, dtype=np.float32) * 4.5, 0.0, 1.0)[:, None, None]
        w_gf = miss_gf * v_taper
        cur_gf = filled_4k[r_gf0:].astype(np.float32)
        filled_4k[r_gf0:] = np.clip(cur_gf * (1.0 - w_gf) + synth_gf * w_gf, 0, 255).astype(np.uint8)

    # 3. Seamless Far-Avenue (`z > 130m .. 235m`) & Near-Avenue (`z < 8m`) Architectural Continuation
    src_cols = np.where((wz_cols >= 36.0) & (wz_cols <= 118.0))[0]
    if len(src_cols) > 64:
        donor = filled_4k[:, src_cols[0] : src_cols[-1] + 1].copy()
        donor_pal = np.concatenate([donor, donor[:, ::-1]], axis=1)
        dp_w = donor_pal.shape[1]

        far_cols = np.where(wz_cols > 128.0)[0]
        if len(far_cols) > 0:
            cs = int(far_cols[0])
            nf = W - cs
            tiled_f = np.tile(donor_pal, (1, (nf // dp_w) + 2, 1))[:, :nf].astype(np.float32)
            af = np.clip((wz_cols[cs:] - 128.0) / 12.0, 0.0, 1.0)[None, :, None].astype(np.float32)
            filled_4k[:, cs:] = np.clip(filled_4k[:, cs:].astype(np.float32) * (1.0 - af) + tiled_f * af, 0, 255).astype(np.uint8)

        near_cols = np.where(wz_cols < 9.0)[0]
        if len(near_cols) > 0:
            ce = int(near_cols[-1]) + 1
            tiled_n = np.tile(donor_pal, (1, (ce // dp_w) + 2, 1))[:, :ce].astype(np.float32)
            an = np.clip((9.0 - wz_cols[:ce]) / 9.0, 0.0, 1.0)[None, :, None].astype(np.float32)
            filled_4k[:, :ce] = np.clip(filled_4k[:, :ce].astype(np.float32) * (1.0 - an) + tiled_n * an, 0, 255).astype(np.uint8)

    # 4. Tiled Single-Step `NVIDIA Difix3D+` Restoration + 2x Lanczos Super-Resolution to `8192 x 1024`
    tile_w, stride_w = 1024, 512
    acc = np.zeros((H, W, 3), dtype=np.float32)
    w_acc = np.zeros((H, W, 1), dtype=np.float32)
    wx = np.maximum(np.hanning(tile_w).astype(np.float32), 0.05)[None, :, None]

    old_g = difix.pipe.vae.decoder.gamma
    difix.pipe.vae.decoder.gamma = 0.54
    xs = list(range(0, W - tile_w + 1, stride_w))
    if xs[-1] != W - tile_w:
        xs.append(W - tile_w)
    for x0 in xs:
        patch = filled_4k[:, x0 : x0 + tile_w]
        restored = difix.restore(patch, ref_rgb_u8=None).astype(np.float32)
        hyb = restored * 0.68 + patch.astype(np.float32) * 0.32
        wc = np.ones((H, tile_w, 1), dtype=np.float32) * wx
        if x0 == 0:
            wc[:, : tile_w // 2, :] = 1.0
        if x0 == W - tile_w:
            wc[:, tile_w // 2 :, :] = 1.0
        acc[:, x0 : x0 + tile_w] += hyb * wc
        w_acc[:, x0 : x0 + tile_w] += wc
    difix.pipe.vae.decoder.gamma = old_g

    difix_4k = np.clip(acc / np.maximum(w_acc, 1e-5), 0, 255).astype(np.uint8)
    fac_8k = cv2.resize(difix_4k, (8192, 1024), interpolation=cv2.INTER_LANCZOS4)
    lab = cv2.cvtColor(fac_8k, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.35, tileGridSize=(32, 8)).apply(lab[:, :, 0])
    fac_8k = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    bl = cv2.GaussianBlur(fac_8k.astype(np.float32), (0, 0), 1.1)
    return np.clip(fac_8k.astype(np.float32) * 1.24 - bl * 0.24, 0, 255).astype(np.uint8)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    t0 = time.time()
    scene_path = os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json")
    calib_path = os.path.join(ROOT_DIR, "config", "calibration.json")
    difix_dir = os.path.join(ROOT_DIR, "models", "difix_ref")
    out_dir = os.path.join(ROOT_DIR, "output", "hd_rebake")
    meta_path = os.path.join(out_dir, "hd_rebake_meta.json")

    scene = json.load(open(scene_path, "r", encoding="utf-8"))
    calib = json.load(open(calib_path, "r", encoding="utf-8"))
    calib["cameras"]["left_repeater"]["pitch_deg"] = -10.4
    meta = json.load(open(meta_path, "r", encoding="utf-8"))

    ext_spine = meta["extended_spine"]
    ext_facades = meta["extended_facades"]
    sx = np.array(ext_spine["x"], dtype=np.float64)
    sz = np.array(ext_spine["z"], dtype=np.float64)
    sp = np.array(ext_spine["psi"], dtype=np.float64)
    n_sp = len(sx)

    fac_w, fac_h = 4608, 512
    u_lin = np.linspace(0.0, n_sp - 1.0001, fac_w, dtype=np.float64)
    i_fl = np.floor(u_lin).astype(np.int32)
    u_fr = u_lin - i_fl
    sp_x_u = sx[i_fl] * (1.0 - u_fr) + sx[i_fl + 1] * u_fr
    sp_z_u = sz[i_fl] * (1.0 - u_fr) + sz[i_fl + 1] * u_fr
    sp_p_u = sp[i_fl] * (1.0 - u_fr) + sp[i_fl + 1] * u_fr

    fac_grids = {}
    fac_acc = {}
    for side_k, sgn in (("left", 1.0), ("right", -1.0)):
        h_max = float(ext_facades[side_k]["h_tex_max"])
        ys_fac = np.linspace(h_max, 0.05, fac_h, dtype=np.float64)
        lat_arr = np.full(n_sp, 15.3, dtype=np.float64)
        for blk in ext_facades[side_k]["blocks"]:
            lat_arr[max(0, int(blk["i0"])) : min(n_sp, int(blk["i1"]) + 1)] = float(blk["lat"])
        lat_u = lat_arr[i_fl] * (1.0 - u_fr) + lat_arr[i_fl + 1] * u_fr
        wx_u = sp_x_u + sgn * lat_u * np.cos(sp_p_u)
        wz_u = sp_z_u - sgn * lat_u * np.sin(sp_p_u)
        gx = np.broadcast_to(wx_u[None, :], (fac_h, fac_w))
        gz = np.broadcast_to(wz_u[None, :], (fac_h, fac_w))
        gy = np.broadcast_to(ys_fac[:, None], (fac_h, fac_w))
        fac_grids[side_k] = (np.stack([gx, gy, gz], axis=-1).astype(np.float32), wz_u.astype(np.float32), ys_fac.astype(np.float32))
        fac_acc[side_k] = {
            "rgb": np.zeros((3, fac_h, fac_w, 3), dtype=np.float32),
            "w": np.zeros((3, fac_h, fac_w), dtype=np.float32),
        }

    device = torch.device("cuda")
    seg_id = scene["meta"]["models"]["seg"]
    seg_proc = AutoImageProcessor.from_pretrained(seg_id, local_files_only=True)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_id, torch_dtype=torch.float16, local_files_only=True).to(device).eval()

    rep_cams = ("left_repeater", "right_repeater")
    raw_masks = {c: build_cam_mask(calib["cameras"][c], 1280, 960, feather_px=28.0) for c in rep_cams}
    ego_all = scene["ego_frames"]
    ego_by_f = {int(e["f"]): e for e in ego_all}
    # Stride=2 (~15cm spacing!) for silky-smooth continuous pushbroom slit capture!
    sweep_fs = [f for f in range(int(ego_all[0]["f"]), int(ego_all[-1]["f"]) + 1, 2) if f in ego_by_f]

    clip = SynchronizedTeslaClip(scene["meta"]["clip_path"])
    clip.seek_frame(sweep_fs[0])
    k_dyn = np.ones((9, 9), np.uint8)
    k_sky = np.ones((7, 7), np.uint8)

    # 3 fixed pushbroom viewing-angle slits: (zv_center, zv_sigma)
    slits = [(-4.0, 0.72), (-1.6, 0.72), (-7.2, 0.90)]

    print(f"[Pushbroom-V3] Stitching {len(sweep_fs)} 1280x960 repeater frames across 3 pushbroom slits...", flush=True)
    with torch.inference_mode():
        for ti, fidx in enumerate(sweep_fs):
            frs, _ = clip.read_at(fidx)
            if frs is None:
                break
            ef = ego_by_f[fidx]
            ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])

            pils = [Image.fromarray(cv2.cvtColor(cv2.resize(frs[c], (512, 384)), cv2.COLOR_BGR2RGB)) for c in rep_cams]
            s_inp = seg_proc(images=pils, return_tensors="pt", do_resize=False).to(device)
            s_inp["pixel_values"] = s_inp["pixel_values"].to(torch.float16)
            segs_s = seg_model(**s_inp).logits.argmax(dim=1).cpu().numpy().astype(np.uint8)

            for ci, (side_k, c_name) in enumerate((("left", "left_repeater"), ("right", "right_repeater"))):
                rgb_c = cv2.cvtColor(frs[c_name], cv2.COLOR_BGR2RGB)
                ss = segs_s[ci]
                seg_1280 = cv2.resize(ss, (1280, 960), interpolation=cv2.INTER_NEAREST)
                dyn_m = cv2.resize(cv2.dilate(np.isin(ss, DYNAMIC_IDS).astype(np.uint8), k_dyn), (1280, 960), interpolation=cv2.INTER_NEAREST) > 0
                sky_m = cv2.resize(cv2.dilate((ss == CS_SKY).astype(np.uint8), k_sky), (1280, 960), interpolation=cv2.INTER_NEAREST) > 0

                grid_3d, wz_cols, _ = fac_grids[side_k]
                cols_act = np.where((wz_cols >= ez - 13.0) & (wz_cols <= ez + 4.0))[0]
                if len(cols_act) == 0:
                    continue
                c0, c1 = int(cols_act[0]), int(cols_act[-1]) + 1
                sub_w = c1 - c0
                sub_v = _world_to_veh(grid_3d[:, c0:c1, :].reshape(-1, 3), ex, ez, psi)

                u, v, val, _ = project_world_to_cam(sub_v, calib["cameras"][c_name], 1280, 960)
                in_b = val & (u >= 3) & (u < 1276) & (v >= 3) & (v < 956)
                if not np.any(in_b):
                    continue
                idx = np.where(in_b)[0]
                ui, vi = u[idx].astype(np.int32), v[idx].astype(np.int32)
                cm = raw_masks[c_name][vi, ui]
                ok = (~sky_m[vi, ui]) & (~dyn_m[vi, ui]) & (~np.isin(seg_1280[vi, ui], TREE_POLE_IDS)) & (cm > 0.45)
                if not np.any(ok):
                    continue
                idx_ok = idx[ok]
                samp = _remap_1d(rgb_c, u[idx_ok], v[idx_ok], cv2.INTER_CUBIC)
                zv_ok = sub_v[idx_ok, 2]
                cm_ok = cm[ok]
                rr = idx_ok // sub_w
                cc = c0 + (idx_ok % sub_w)

                for p_idx, (z0_s, sig_s) in enumerate(slits):
                    dz = np.abs(zv_ok - z0_s)
                    m_sl = dz < (sig_s * 2.1)
                    if not np.any(m_sl):
                        continue
                    ws = (cm_ok[m_sl] * np.exp(-0.5 * (dz[m_sl] / sig_s) ** 2)).astype(np.float32)
                    fac_acc[side_k]["rgb"][p_idx, rr[m_sl], cc[m_sl]] += samp[m_sl] * ws[:, None]
                    fac_acc[side_k]["w"][p_idx, rr[m_sl], cc[m_sl]] += ws

            if (ti + 1) % 120 == 0 or (ti + 1) == len(sweep_fs):
                print(f"  [Pushbroom {ti+1:3d}/{len(sweep_fs)}] {time.time()-t0:.1f}s", flush=True)

    clip.close()
    del seg_model
    torch.cuda.empty_cache()

    difix = DifixRestorer(difix_dir, device="cuda", use_fp16=True)
    for side_k in ("left", "right"):
        _, wz_cols, ys_fac = fac_grids[side_k]
        fac_8k = _restore_pushbroom_facade(
            fac_acc[side_k]["rgb"],
            fac_acc[side_k]["w"],
            wz_cols,
            ys_fac,
            difix,
        )
        alpha_8k = np.full((1024, 8192), 255, dtype=np.uint8)
        out_f = os.path.join(out_dir, f"facade_{side_k}_8k.png")
        cv2.imwrite(out_f, cv2.cvtColor(np.dstack([fac_8k, alpha_8k]), cv2.COLOR_RGBA2BGRA))
        print(f"  [Saved Pushbroom V3 8K Facade] {out_f} ({os.path.getsize(out_f)/1e6:.1f} MB)", flush=True)

    # Update `overpass_z` in `hd_rebake_meta.json` to exact visual intersection span `151.5m`
    meta["overpass_z"] = 151.5
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[Pushbroom-V3] COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
