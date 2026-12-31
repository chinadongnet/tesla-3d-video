"""
Self-Supervised "Time-Shifted Front Camera" Latent Dataset Miner (`scripts/build_mrv_lora_dataset.py`)
Replicates `TarunTomar122/mini-reality-view`'s exact `realook_pairs.py` + `realook_encode.py` recipe
on real 4-camera `F:\\TeslaCam` driving footage (ZERO manual labels, ZERO drone GT needed!).

For each 17-frame target clip `[t_0 .. t_16]` (`10 fps`, `512x288`):
  1. Picks a forward time shift `delta` so the car has traveled ~`5.0-7.5 m` (strictly excluding `t_0`!).
  2. Reconstructs a clean metric 3DGS cloud from `12` future `front` keyframes `[t_0+delta .. t_16+delta+0.6s]`
     via `MetaVGGT-1B`, aligned to `36 Hz` SEI world meters via 6-DoF Frame-Triad `Sim(3)`.
  3. Renders that rough/holey 3DGS cloud FROM the exact rectified `front` camera poses of `t_0 .. t_16`
     at `512x288` (`ctrl_rgb`, `ctrl_alpha`).
  4. Uses the REAL rectified `front` camera frames at `t_0 .. t_16` as the photorealistic target (`target_rgb`),
     and marks moving road users (`SegFormer-B2` `DYNAMIC_CS_IDS` dilated 9px) so MSE ignores moving objects.
  5. After unloading `VGGT-1B` + `SegFormer-B2`, encodes all pairs via `AutoencoderKLWan` + exact
     `WanVACEPipeline.prepare_video_latents` / `prepare_masks` into `output/mrv_lora_train/cache/*.pt`
     with 50% chase-view bottom-trapezoid hole augmentation!
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from camera_rectify import RectifiedCameraRig
from gs4d_rasterizer import build_rig_camera_dict, rasterize_gaussians_cuda
from live_clip_engine import _integrate_clip_spine_and_ego
from mini_reality_view_engine import _solve_frame_triad_sim3
from neural_route1_models import MetaVGGT3DWorld
from real3d_reconstruct import CS_ROAD, CS_SIDEWALK, CS_SKY, DYNAMIC_CS_IDS
from sei_parser import SynchronizedTeslaClip

FRAMES = 17
W_OUT, H_OUT = 512, 288
SAMPLE_FPS = 10.0
ALPHA_KEEP = 0.10
CALIB_PATH = os.path.join(ROOT_DIR, "config", "calibration.json")
MODEL_DIR = os.path.join(ROOT_DIR, "models", "Wan2.1-VACE-1.3B-diffusers")
OUT_ROOT = os.path.join(ROOT_DIR, "output", "mrv_lora_train")
RAW_DIR = os.path.join(OUT_ROOT, "pairs_npz")
CACHE_DIR = os.path.join(OUT_ROOT, "cache")

HELD_OUT_SUBSTRS = ("2026-12-13_16-0", "2026-11-21_12-3")


def _discover_candidate_clips(teslacam_root: str, seed: int = 42) -> List[str]:
    fronts = sorted(glob.glob(os.path.join(teslacam_root, "**", "*front.mp4"), recursive=True))
    by_date: Dict[str, List[str]] = defaultdict(list)
    for fp in fronts:
        pref = fp[: -len("-front.mp4")]
        if any(bad in pref for bad in HELD_OUT_SUBSTRS):
            continue
        if "\\SentryClips\\" in pref or "/SentryClips/" in pref:
            continue
        if not all(os.path.isfile(f"{pref}-{c}.mp4") for c in ("back", "left_repeater", "right_repeater")):
            continue
        base = os.path.basename(pref)
        date_k = base[:10] if len(base) >= 10 else "unknown"
        by_date[date_k].append(pref)

    rng = random.Random(seed)
    dates = list(by_date.keys())
    rng.shuffle(dates)
    for d in dates:
        rng.shuffle(by_date[d])

    # Round-robin across unique dates for maximum road/weather/architecture diversity!
    ordered: List[str] = []
    idx = 0
    while True:
        added = 0
        for d in dates:
            if idx < len(by_date[d]):
                ordered.append(by_date[d][idx])
                added += 1
        if added == 0:
            break
        idx += 1
    return ordered


def _quick_check_clip(pref: str) -> Optional[dict]:
    """Fast telemetry + first-frame daylight check without full decoding."""
    try:
        clip = SynchronizedTeslaClip(pref)
    except Exception:
        return None
    try:
        dur = float(getattr(clip, "duration_sec", 0.0))
        if dur < 14.0:
            return None
        tels = getattr(clip, "telemetry", None) or []
        if len(tels) < 20:
            return None
        spds = [abs(float(getattr(t, "speed_mps", 0.0))) for t in tels[::10]]
        if not spds:
            return None
        mean_spd = float(np.mean(spds))
        moving_frac = float(np.mean([s >= 3.5 for s in spds]))
        if mean_spd < 4.0 or mean_spd > 24.0 or moving_frac < 0.65:
            return None
        # Quick luma sample from middle of clip
        mid_f = int(min(max(0, clip.total_frames // 2), max(0, clip.total_frames - 2)))
        clip.seek_frame(mid_f)
        frs, _ = clip.read_at(mid_f)
        if frs is None or "front" not in frs:
            return None
        luma = float(frs["front"][: int(frs["front"].shape[0] * 0.45)].mean())
        if luma < 68.0:  # Keep daytime / bright dusk clips for crisp texture learning
            return None
        return {"pref": pref, "dur": dur, "mean_spd": mean_spd, "luma": luma, "fps": float(clip.fps)}
    except Exception:
        return None
    finally:
        clip.close()


def _make_chase_hole_mask(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Boolean mask True = KEEP, False = PUNCH HOLE simulating ego-car chase blind spot."""
    keep = np.ones((h, w), dtype=bool)
    # Bottom-center ego blind trapezoid
    y0 = int(h * rng.uniform(0.56, 0.70))
    top_hw = int(w * rng.uniform(0.08, 0.16))
    bot_hw = int(w * rng.uniform(0.26, 0.44))
    cx = w // 2 + int(rng.uniform(-w * 0.04, w * 0.04))
    poly = np.array(
        [[cx - top_hw, y0], [cx + top_hw, y0], [cx + bot_hw, h], [cx - bot_hw, h]],
        dtype=np.int32,
    )
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [poly], 1)
    keep &= (m == 0)
    # Optional upper sky strip hole
    if rng.random() < 0.7:
        sky_y = int(h * rng.uniform(0.10, 0.24))
        keep[:sky_y, :] = False
    return keep


def mine_raw_pairs(target_pairs: int, max_per_clip: int, seed: int, rebuild: bool):
    os.makedirs(RAW_DIR, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(RAW_DIR, "*.npz")))
    if len(existing) >= target_pairs and not rebuild:
        print(f"[Mine] Already have {len(existing)} raw pairs >= {target_pairs}; skipping mining.", flush=True)
        return existing[:target_pairs]

    calib = json.load(open(CALIB_PATH, "r", encoding="utf-8"))
    rig = RectifiedCameraRig(calib, rect_w=640, rect_h=480)
    candidates = _discover_candidate_clips(r"F:\TeslaCam", seed=seed)
    print(f"[Mine] Found {len(candidates)} candidate 4-cam clips (excl held-out). Target={target_pairs} pairs...", flush=True)

    device = torch.device("cuda")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    vggt = MetaVGGT3DWorld(ROOT_DIR, device)
    from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    seg_id = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    seg_proc = AutoImageProcessor.from_pretrained(seg_id, local_files_only=True)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(
        seg_id, dtype=torch.float16, local_files_only=True
    ).to(device).eval()

    bg_black = torch.zeros((3, H_OUT, W_OUT), device=device, dtype=torch.float32)
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    saved_paths = list(existing)
    rng = random.Random(seed)
    t_start_all = time.time()
    checked = 0
    skipped_q = 0

    try:
        for pref in candidates:
            if len(saved_paths) >= target_pairs:
                break
            checked += 1
            info = _quick_check_clip(pref)
            if info is None:
                continue

            base_name = os.path.basename(pref)
            dur = info["dur"]
            # Target shift so ego drives ~5.5-7.0 m between target frame and future 3DGS source window
            shift_sec = float(np.clip(6.2 / max(info["mean_spd"], 3.0), 0.7, 1.8))
            win_target = (FRAMES - 1) / SAMPLE_FPS  # 1.60 s
            win_src = 2.0  # future 3DGS span
            win_total = win_target + shift_sec + win_src + 0.5
            if dur < win_total + 2.0:
                continue

            # Pick up to `max_per_clip` well-separated windows
            usable = dur - win_total - 2.0
            starts = np.linspace(1.5, 1.5 + usable, max_per_clip).tolist() if max_per_clip > 1 and usable > 6.0 else [1.5 + 0.5 * usable]

            clip = SynchronizedTeslaClip(pref)
            try:
                for wi, s0 in enumerate(starts):
                    if len(saved_paths) >= target_pairs:
                        break
                    pair_id = f"{base_name}_w{wi}"
                    npz_p = os.path.join(RAW_DIR, f"{pair_id}.npz")
                    if os.path.exists(npz_p) and not rebuild:
                        if npz_p not in saved_paths:
                            saved_paths.append(npz_p)
                        continue

                    _, ego_frames, _, f_start, _, _, _ = _integrate_clip_spine_and_ego(clip, calib, float(s0), float(win_total))
                    if len(ego_frames) < 40:
                        continue
                    t0 = float(ego_frames[0]["t"])
                    # Verify ego actually moved smoothly during shift window
                    tgt_ts = [t0 + k / SAMPLE_FPS for k in range(FRAMES)]
                    tgt_eis = [int(np.argmin([abs(float(ef["t"]) - tt) for ef in ego_frames])) for tt in tgt_ts]

                    src_t0 = t0 + shift_sec
                    src_t1 = min(float(ego_frames[-1]["t"]), src_t0 + win_src)
                    src_ts = np.linspace(src_t0, src_t1, 12).tolist()
                    src_eis = sorted(set(int(np.argmin([abs(float(ef["t"]) - st) for ef in ego_frames])) for st in src_ts))
                    if len(src_eis) < 6:
                        continue

                    # Verify spatial baseline >= 3.0m
                    dx_tot = float(ego_frames[src_eis[-1]]["ex"]) - float(ego_frames[tgt_eis[0]]["ex"])
                    dz_tot = float(ego_frames[src_eis[-1]]["ez"]) - float(ego_frames[tgt_eis[0]]["ez"])
                    if math.hypot(dx_tot, dz_tot) < 4.5:
                        skipped_q += 1
                        continue

                    needed = sorted(set(tgt_eis) | set(src_eis))
                    ci = rig.cams["front"]
                    tgt_rgb_map: Dict[int, np.ndarray] = {}
                    src_views: List[dict] = []
                    clip.seek_frame(f_start)
                    for ei in needed:
                        ef = ego_frames[ei]
                        frs, _ = clip.read_at(int(ef["f"]))
                        if frs is None or "front" not in frs:
                            continue
                        rect_bgr = rig.rectify_frame("front", frs["front"])
                        rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)
                        if ei in tgt_eis:
                            tgt_rgb_map[ei] = cv2.resize(rgb, (W_OUT, H_OUT), interpolation=cv2.INTER_AREA)
                        if ei in src_eis:
                            rgb518 = cv2.resize(rgb, (518, 392), interpolation=cv2.INTER_AREA)
                            vm = cv2.resize((ci["rect_mask"] > 0.45).astype(np.uint8), (518, 392), interpolation=cv2.INTER_NEAREST) > 0
                            rd = np.zeros_like(vm)
                            rd[245:385, 80:438] = vm[245:385, 80:438]
                            ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
                            ce, se = math.cos(psi), math.sin(psi)
                            cp_v = ci["pos"]
                            cp_w = np.array([ex + cp_v[0] * ce + cp_v[2] * se, cp_v[1], ez - cp_v[0] * se + cp_v[2] * ce], dtype=np.float64)
                            def _v2w(vv):
                                return np.array([vv[0] * ce + vv[2] * se, vv[1], -vv[0] * se + vv[2] * ce], dtype=np.float64)
                            src_views.append({
                                "t_sec": float(ef["t"]), "f": int(ef["f"]),
                                "ex": ex, "ez": ez, "psi": psi,
                                "rgb_518x392": rgb518, "valid_mask": vm, "road_mask": rd,
                                "cam_pos_w": cp_w, "cam_r_w": _v2w(ci["r_vec"]),
                                "cam_d_w": _v2w(ci["d_vec"]), "cam_f_w": _v2w(ci["f_vec"]),
                            })

                    if len(src_views) < 6 or any(ei not in tgt_rgb_map for ei in tgt_eis):
                        skipped_q += 1
                        continue

                    target_arr = np.stack([tgt_rgb_map[ei] for ei in tgt_eis], axis=0)  # (17, H, W, 3)

                    # Reconstruct shifted future 3DGS with Meta VGGT-1B
                    H_v, W_v = 392, 518
                    imgs_np = np.stack([v["rgb_518x392"].transpose(2, 0, 1) for v in src_views]).astype(np.float32) / 255.0
                    imgs_t = torch.from_numpy(imgs_np).to(device)
                    with torch.inference_mode():
                        with torch.amp.autocast("cuda", dtype=vggt.dtype):
                            agg_list, ps_idx = vggt.model.aggregator(imgs_t[None])
                            pose_enc = vggt.model.camera_head(agg_list)[-1]
                            depth_t, conf_t = vggt.model.depth_head(agg_list, imgs_t[None], ps_idx)
                        extrinsic_t, intrinsic_t = pose_encoding_to_extri_intri(pose_enc.float(), (H_v, W_v))
                        extri = extrinsic_t.squeeze(0).float().cpu().numpy()
                        intri = intrinsic_t.squeeze(0).float().cpu().numpy()
                        depth_np = depth_t.squeeze(0).float().cpu().numpy()
                        conf_np = conf_t.squeeze(0).float().cpu().numpy()
                        pts_vg = unproject_depth_map_to_point_map(depth_np, extri, intri)
                        c2w = closed_form_inverse_se3(extri)

                        # SegFormer-B2 on source views (for sky/road/dynamic exclusion)
                        seg_pils = [Image.fromarray(cv2.resize(v["rgb_518x392"], (512, 384), interpolation=cv2.INTER_AREA)) for v in src_views]
                        seg_in = seg_proc(images=seg_pils, return_tensors="pt", do_resize=False).to(device)
                        seg_in["pixel_values"] = seg_in["pixel_values"].to(torch.float16)
                        seg_up = F.interpolate(seg_model(**seg_in).logits.float(), size=(H_v, W_v), mode="bilinear", align_corners=False).argmax(dim=1)
                        is_sky = seg_up == CS_SKY
                        is_road = (seg_up == CS_ROAD) | (seg_up == CS_SIDEWALK)
                        is_dyn_src = torch.zeros_like(is_sky)
                        for dc in DYNAMIC_CS_IDS:
                            is_dyn_src |= (seg_up == dc)

                        # SegFormer-B2 on target frames (for moving-object loss mask!)
                        tgt_pils = [Image.fromarray(cv2.resize(target_arr[k], (512, 384), interpolation=cv2.INTER_AREA)) for k in range(FRAMES)]
                        tseg_in = seg_proc(images=tgt_pils, return_tensors="pt", do_resize=False).to(device)
                        tseg_in["pixel_values"] = tseg_in["pixel_values"].to(torch.float16)
                        tseg_up = F.interpolate(seg_model(**tseg_in).logits.float(), size=(H_OUT, W_OUT), mode="bilinear", align_corners=False).argmax(dim=1).cpu().numpy()

                    moving = np.zeros((FRAMES, H_OUT, W_OUT), dtype=bool)
                    for k in range(FRAMES):
                        dm = np.zeros((H_OUT, W_OUT), dtype=np.uint8)
                        for dc in DYNAMIC_CS_IDS:
                            dm |= (tseg_up[k] == dc).astype(np.uint8)
                        moving[k] = cv2.dilate(dm, dil_k, iterations=1) > 0

                    s_scale, R_align, t_align = _solve_frame_triad_sim3(c2w, src_views, pts_vg, conf_np)
                    if not (1.0 <= s_scale <= 150.0):
                        skipped_q += 1
                        continue
                    R_t = torch.from_numpy(R_align.astype(np.float32)).to(device)
                    t_t = torch.from_numpy(t_align.astype(np.float32)).to(device)
                    pts_w = (torch.from_numpy(pts_vg.astype(np.float32)).to(device) * float(s_scale)) @ R_t.T + t_t

                    # Anchor road plane to Y=0
                    road_ys = []
                    for i, v in enumerate(src_views):
                        sem_rd = is_road[i] & torch.from_numpy(v["valid_mask"]).to(device) & (~is_dyn_src[i])
                        if int(sem_rd.sum()) >= 100:
                            road_ys.append(pts_w[i][sem_rd][:, 1])
                    y_shift = float(torch.median(torch.cat(road_ys)).item()) if road_ys else 0.0
                    pts_w[..., 1] -= y_shift

                    # Filter static clean points (matching inference `CleanedChaseSplatBuilder` distribution!)
                    no_edge_l, valid_l, conf_l = [], [], []
                    for i, v in enumerate(src_views):
                        d2d = np.maximum(depth_np[i, :, :, 0], 1e-3)
                        gx = np.abs(cv2.Sobel(d2d, cv2.CV_32F, 1, 0, ksize=3))
                        gy = np.abs(cv2.Sobel(d2d, cv2.CV_32F, 0, 1, ksize=3))
                        no_edge_l.append((np.hypot(gx, gy) / (4.0 * np.maximum(d2d, 0.5))) <= 0.095)
                        valid_l.append(v["valid_mask"])
                        cv_i = conf_np[i][v["valid_mask"]]
                        thr = float(np.percentile(cv_i, 18.0)) if cv_i.size > 100 else 0.0
                        conf_l.append(conf_np[i] >= thr)

                    no_edge_t = torch.from_numpy(np.stack(no_edge_l)).to(device)
                    valid_t = torch.from_numpy(np.stack(valid_l)).to(device)
                    conf_m_t = torch.from_numpy(np.stack(conf_l)).to(device)
                    cpos_t = torch.from_numpy(np.stack([v["cam_pos_w"] for v in src_views]).astype(np.float32)).to(device)
                    dists = torch.linalg.norm(pts_w - cpos_t[:, None, None, :], dim=-1)
                    in_rng = (dists > 2.0) & (dists < 72.0) & (pts_w[..., 1] > -0.25) & (pts_w[..., 1] < 24.0)

                    keep_m = valid_t & no_edge_t & conf_m_t & (~is_sky) & (~is_dyn_src) & in_rng
                    st_pos = pts_w[keep_m]
                    st_rgb = imgs_t.permute(0, 2, 3, 1)[keep_m].clamp(0.0, 1.0)
                    fx_mean = float(np.median(intri[:, 0, 0]))
                    st_rad = (dists[keep_m] / max(fx_mean, 100.0) * 1.45).clamp(0.045, 0.22)
                    max_pts = 260000
                    if st_pos.shape[0] < 15000:
                        skipped_q += 1
                        continue
                    if st_pos.shape[0] > max_pts:
                        sel = torch.randperm(st_pos.shape[0], device=device)[:max_pts]
                        st_pos, st_rgb, st_rad = st_pos[sel], st_rgb[sel], st_rad[sel]
                    st_scl = st_rad[:, None].expand(-1, 3).contiguous()
                    st_op = torch.full((st_pos.shape[0],), 0.96, device=device, dtype=torch.float32)
                    st_q = torch.zeros((st_pos.shape[0], 4), device=device, dtype=torch.float32)
                    st_q[:, 0] = 1.0

                    # Render from EXACT past rectified `front` camera poses of `t_0 .. t_16`!
                    ctrl_rgb_l, ctrl_alp_l = [], []
                    with torch.inference_mode():
                        for ei in tgt_eis:
                            ef = ego_frames[ei]
                            cam = build_rig_camera_dict(ci, float(ef["ex"]), float(ef["ez"]), float(ef["psi"]),
                                                        scale=W_OUT / 640.0, orig_w=640, orig_h=480)
                            cam["width"], cam["height"] = W_OUT, H_OUT
                            cam["fy"] = float(ci["fy"]) * (H_OUT / 480.0)
                            cam["cy"] = float(ci["cy"]) * (H_OUT / 480.0)
                            r_t, a_t, _ = rasterize_gaussians_cuda(
                                st_pos, st_scl, st_q, st_op, st_rgb, cam,
                                bg_image=bg_black, tile_size=8, k_per_tile=128, max_rad_px=34,
                                eps_2d=0.35, near_z=1.2, far_z=180.0,
                            )
                            ctrl_rgb_l.append((r_t.permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy())
                            ctrl_alp_l.append((a_t[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy())

                    ctrl_rgb = np.stack(ctrl_rgb_l, axis=0)
                    ctrl_alp = np.stack(ctrl_alp_l, axis=0)
                    cov_mean = float((ctrl_alp >= int(ALPHA_KEEP * 255)).mean())
                    if not (0.25 <= cov_mean <= 0.96):
                        skipped_q += 1
                        continue

                    meta = {
                        "pair_id": pair_id, "clip": base_name, "shift_sec": round(shift_sec, 2),
                        "baseline_m": round(math.hypot(dx_tot, dz_tot), 2), "s_scale": round(s_scale, 2),
                        "y_shift": round(y_shift, 2), "cov_mean": round(cov_mean, 3),
                        "moving_mean": round(float(moving.mean()), 3), "luma": round(info["luma"], 1),
                    }
                    tmp_p = npz_p + ".partial.npz"
                    np.savez_compressed(tmp_p, rgb=ctrl_rgb, alpha=ctrl_alp, target=target_arr, moving=moving.astype(np.uint8),
                                        meta=np.array(json.dumps(meta)))
                    os.replace(tmp_p, npz_p)
                    saved_paths.append(npz_p)
                    if len(saved_paths) % 10 == 0 or len(saved_paths) <= 3:
                        el = time.time() - t_start_all
                        print(f"[Mine] {len(saved_paths)}/{target_pairs} | {pair_id} | cov={cov_mean:.2f} | mov={meta['moving_mean']:.2f} | s={s_scale:.1f} | base={meta['baseline_m']:.1f}m | {el:.0f}s", flush=True)
            except Exception as e:
                print(f"[Mine] WARN {base_name}: {e}", flush=True)
            finally:
                clip.close()
    finally:
        del vggt, seg_model, seg_proc
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Mine] DONE! saved={len(saved_paths)} checked={checked} skipped={skipped_q} elapsed={time.time()-t_start_all:.1f}s", flush=True)
    return saved_paths


def encode_latents_and_audit(npz_paths: List[str], seed: int = 42):
    os.makedirs(CACHE_DIR, exist_ok=True)
    from diffusers import AutoencoderKLWan, WanVACEPipeline

    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"[Encode] Loading AutoencoderKLWan (bf16) to encode {len(npz_paths)} pairs...", flush=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=dtype).to(device).eval()
    latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
    latents_std = 1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
    codec = SimpleNamespace(
        vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
        transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
    )

    audit_rows = []
    encoded = 0
    t0 = time.time()
    try:
        with torch.inference_mode():
            for pi, npz_p in enumerate(sorted(npz_paths)):
                stem = Path(npz_p).stem
                pt_p = os.path.join(CACHE_DIR, f"{stem}.pt")
                with np.load(npz_p, allow_pickle=False) as d:
                    rgb = d["rgb"]
                    alpha = d["alpha"]
                    target = d["target"]
                    moving = d["moving"].astype(bool)
                    meta = json.loads(str(d["meta"]))

                rng = random.Random(f"{seed}:{stem}")
                coverage = alpha >= int(ALPHA_KEEP * 255)
                hole_aug = rng.random() < 0.50
                if hole_aug:
                    ch_mask = _make_chase_hole_mask(H_OUT, W_OUT, rng)
                    coverage &= ch_mask[None, :, :]

                if len(audit_rows) < 4 and (pi % max(1, len(npz_paths) // 4) == 0):
                    fi = 8  # mid-frame
                    c_vis = np.where(coverage[fi, :, :, None], rgb[fi], 0)
                    cov_vis = np.stack([coverage[fi].astype(np.uint8) * 255] * 3, axis=-1)
                    wt_vis = np.stack([(~moving[fi]).astype(np.uint8) * 255] * 3, axis=-1)
                    row = np.concatenate([c_vis, cov_vis, target[fi], wt_vis], axis=1)
                    cv2.putText(row, f"{stem} | shift={meta['shift_sec']}s base={meta['baseline_m']}m aug={int(hole_aug)}",
                                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
                    audit_rows.append(row)

                if os.path.exists(pt_p):
                    continue

                # Encode target x0: (1, 16, 5, 36, 64)
                vid_t = torch.from_numpy(target).to(device).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0).to(dtype)
                x0_raw = vae.encode(vid_t).latent_dist.mode()
                x0 = ((x0_raw.float() - latents_mean) * latents_std).to(dtype).cpu()

                # Encode VACE context: (1, 96, 5, 36, 64)
                ctrl_t = torch.from_numpy(rgb).to(device).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0).to(dtype)
                mask_t = torch.from_numpy(~coverage).to(device)[None, None].to(dtype)
                ctrl_t.masked_fill_(mask_t.bool(), 0.0)
                lat = WanVACEPipeline.prepare_video_latents(codec, ctrl_t, mask_t, reference_images=[[]], device=device)
                pm = WanVACEPipeline.prepare_masks(codec, mask_t, reference_images=[[]]).to(lat)
                context = torch.cat((lat, pm), dim=1).to(dtype).cpu()

                # Latent-space static weight (1=static supervised, 0=moving ignored)
                m_t = torch.from_numpy(moving)
                groups = [m_t[:1]] + [m_t[1 + 4 * k : 5 + 4 * k] for k in range(4)]
                cells = torch.stack([g.any(0) for g in groups]).float()
                cells = F.max_pool2d(cells[None], 8)[0]
                weight = (1.0 - cells)[None, None].to(torch.uint8)

                if x0.shape != (1, 16, 5, 36, 64) or context.shape != (1, 96, 5, 36, 64) or weight.shape != (1, 1, 5, 36, 64):
                    raise ValueError(f"Bad latent shapes for {stem}: {x0.shape} {context.shape} {weight.shape}")

                tmp_pt = pt_p + ".tmp"
                torch.save({"x0": x0, "context": context, "weight": weight, "meta": dict(meta, hole_aug=hole_aug)}, tmp_pt)
                os.replace(tmp_pt, pt_p)
                encoded += 1
                if encoded % 20 == 0:
                    print(f"[Encode] {encoded} new encoded | elapsed={time.time()-t0:.1f}s", flush=True)
    finally:
        del vae
        gc.collect()
        torch.cuda.empty_cache()

    if audit_rows:
        sheet = np.concatenate(audit_rows, axis=0)
        audit_p = os.path.join(OUT_ROOT, "dataset_pairs_audit.jpg")
        cv2.imwrite(audit_p, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"[Encode] Saved sanity sheet: {audit_p} ({sheet.shape[1]}x{sheet.shape[0]})", flush=True)
    total_pts = len(glob.glob(os.path.join(CACHE_DIR, "*.pt")))
    print(f"[Encode] DONE! newly_encoded={encoded} | total_cache_pt={total_pts} | {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-pairs", type=int, default=120)
    ap.add_argument("--max-per-clip", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_ROOT, exist_ok=True)
    if args.encode_only:
        npz_paths = sorted(glob.glob(os.path.join(RAW_DIR, "*.npz")))
    else:
        npz_paths = mine_raw_pairs(args.target_pairs, args.max_per_clip, args.seed, args.rebuild)
    encode_latents_and_audit(npz_paths, seed=args.seed)


if __name__ == "__main__":
    main()
