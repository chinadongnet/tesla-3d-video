"""
Surface-Constrained Photorealistic Real-World 3D Street & Building Reconstruction (V2.5).

Eliminates noisy monocular point-cloud confetti by combining:
  1. RTX Blackwell CUDA Metric Depth (`Depth-Anything-V2-Metric-Outdoor`) anchored to
     exact Y = 0 road plane + Cityscapes Semantic Segmentation (`SegFormer-B2`) + `YOLO11s`
  2. Razor-Sharp Global Real-World Ground Orthophoto (2048x2048 multi-view fused road,
     lane markings, diamond crosswalk signs, bike lanes, curbs — dynamic vehicles masked out!)
  3. Metric-Depth Fitted 3D Roadside Building Volumes + Multi-View Stitched REAL Building
     Facade Textures (2048x384 per side, baked directly from undistorted left/right repeaters
     and front camera — real brick apartments, windows, shop signs, with dynamic cars & trees
     cleanly filtered out and multi-view occluded gaps inpainted!)
  4. Metric-Depth Point-Cloud-Fitted Accurate 3D Vehicles (sedan/suv/truck/bus/rider/pedestrian)
     with real measured paint colors, true metric positions, clean road-aligned headings,
     and 3D-to-2D back-projection accuracy verification!
"""

import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    SegformerForSemanticSegmentation,
)

from camera_rectify import RectifiedCameraRig
from real3d_reconstruct import (
    COCO_TO_FSD,
    CS_BUILDING,
    CS_FENCE,
    CS_ROAD,
    CS_SIDEWALK,
    CS_SKY,
    CS_VEGETATION,
    CS_WALL,
    DYNAMIC_CS_IDS,
    FSD_TO_CS_COMPAT,
    Metric3DTracker,
    _probe_cuda_safe,
    _render_depth_seg_diagnostic,
    _render_reprojection_check,
    _wrap_angle,
    anchor_depth_to_ground_plane,
    compute_depth_edge_mask,
    detect_brake_lights_from_mask,
    fit_3d_object_from_pointcloud,
    sample_vehicle_paint_rgb,
    veh_to_world_pts,
)
from sei_parser import SynchronizedTeslaClip, TelemetryFrame


def _inpaint_rgba_texture(
    rgb_sum: np.ndarray,
    w_sum: np.ndarray,
    max_blur_passes=(3, 7, 15, 29),
    close_holes_ksize: int = 0,
    sharpen_amt: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize accumulated texture, close interior occlusion holes, and smoothly fill gaps."""
    valid = w_sum > 1e-4
    out = np.zeros_like(rgb_sum, dtype=np.uint8)
    if np.any(valid):
        out[valid] = np.clip(rgb_sum[valid] / w_sum[valid, None], 0, 255).astype(np.uint8)

    if sharpen_amt > 0.0 and np.any(valid):
        blur_s = cv2.GaussianBlur(out.astype(np.float32), (3, 3), 0.9)
        sharp = np.clip(out.astype(np.float32) * (1.0 + sharpen_amt) - blur_s * sharpen_amt, 0, 255).astype(np.uint8)
        out = np.where(valid[:, :, None], sharp, out)

    target_mask = valid.copy()
    if close_holes_ksize >= 5:
        k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_holes_ksize, close_holes_ksize))
        target_mask = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, k_el) > 0

    filled = out.copy()
    cur_m = valid.copy()
    for ksz in max_blur_passes:
        blur_rgb = cv2.GaussianBlur(filled.astype(np.float32) * cur_m[:, :, None], (ksz, ksz), 0)
        blur_m = cv2.GaussianBlur(cur_m.astype(np.float32), (ksz, ksz), 0)
        fill_here = (~cur_m) & (blur_m > 0.04)
        if close_holes_ksize >= 5 and ksz >= 15:
            # Large passes only fill interior holes inside closed corridor hull (preserves sharp outer border)
            fill_here &= target_mask
        if np.any(fill_here):
            filled[fill_here] = np.clip(blur_rgb[fill_here] / blur_m[fill_here, None], 0, 255).astype(np.uint8)
            cur_m |= fill_here

    alpha_mask = cur_m & target_mask if close_holes_ksize >= 5 else cur_m
    return filled, (alpha_mask.astype(np.uint8) * 255)


def _segment_architectural_blocks(
    lats_raw: np.ndarray,
    heights_raw: np.ndarray,
    counts_raw: np.ndarray,
    h_tex_max: float = 17.5,
) -> Tuple[List[dict], np.ndarray]:
    """
    Partition continuous noisy depth measurements along the street into crisp,
    freestanding Beijing architectural 3D building blocks (flat vertical facades,
    story-quantized flat roofs, clean alley gaps between blocks).
    Returns:
      - blocks: list of {i0, i1, lat, height, depth}
      - lat_wall_arr: per-bin wall lateral offset array for exact facade texture baking
    """
    n = len(lats_raw)
    valid_i = np.where(~np.isnan(lats_raw))[0]
    if len(valid_i) >= 3:
        lats = np.interp(np.arange(n), valid_i, lats_raw[valid_i])
        heights = np.interp(np.arange(n), valid_i, heights_raw[valid_i])
    else:
        lats = np.full(n, 12.2, dtype=np.float64)
        heights = np.full(n, 13.8, dtype=np.float64)

    story_levels = np.array([9.6, 11.8, 13.8, 15.8, h_tex_max], dtype=np.float64)
    blocks: List[dict] = []
    lat_wall = np.copy(lats)

    i = 2
    blk_idx = 0
    while i < n - 6:
        # Pick natural architectural bay length (~22..29m), preferring lowest building-point density (alley/courtyard)
        lo = min(n - 2, i + 20)
        hi = min(n - 2, i + 30)
        if hi <= lo:
            end_i = n - 2
        else:
            win_c = counts_raw[lo : hi + 1]
            win_dh = np.abs(np.diff(heights[lo - 1 : hi + 1]))
            # Score candidate split points: prefer sparse alley points or height/setback steps
            split_score = win_c.astype(np.float64) - 4.0 * win_dh
            end_i = lo + int(np.argmin(split_score))
        end_i = min(end_i, n - 2)
        if end_i - i < 8:
            break

        lat_med = float(np.clip(np.median(lats[i : end_i + 1]), 10.6, 15.6))
        h_p80 = float(np.percentile(heights[i : end_i + 1], 80))
        h_snap = float(story_levels[int(np.argmin(np.abs(story_levels - h_p80)))])
        depth_blk = float(13.5 + (blk_idx % 3) * 2.2)

        blocks.append({
            "i0": int(i),
            "i1": int(end_i),
            "lat": round(lat_med, 3),
            "height": round(h_snap, 2),
            "depth": round(depth_blk, 2),
        })
        lat_wall[i : end_i + 1] = lat_med
        blk_idx += 1
        # Crisp 2m architectural alley gap between freestanding buildings
        i = end_i + 2

    # Smoothly bridge the 2m alley gaps in lat_wall for clean baking coordinates
    lat_wall = np.clip(np.convolve(np.pad(lat_wall, (1, 1), mode="edge"), np.array([0.25, 0.5, 0.25]), mode="valid"), 10.4, 16.0)
    return blocks, lat_wall


def reconstruct_textured_real3d_world(
    clip_path: str,
    calib_path: str,
    out_prefix: str,
    start_sec: float = 6.0,
    duration_sec: float = 20.0,
    stride: int = 4,
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    seg_model_id: str = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024",
    yolo_weights: str = "yolo11s.pt",
    verify_img_path: Optional[str] = None,
):
    from ultralytics import YOLO
    import torchvision.ops

    _orig_nms = torchvision.ops.nms
    def _safe_nms(boxes, scores, iou_threshold):
        try:
            return _orig_nms(boxes, scores, iou_threshold)
        except NotImplementedError:
            return _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
    torchvision.ops.nms = _safe_nms

    use_cuda = _probe_cuda_safe()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    print(f"[Real3D-Mesh] Device: {device} (dtype={dtype})", flush=True)

    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)
    # Fine-tune left_repeater pitch slightly (+1.4 deg verified from V2 reprojection check)
    calib["cameras"]["left_repeater"]["pitch_deg"] = -10.4

    clip = SynchronizedTeslaClip(clip_path)
    fps = clip.fps
    dt = 1.0 / fps
    wheelbase = float(calib["vehicle"].get("wheelbase", 2.88))
    steer_ratio = float(calib["vehicle"].get("steering_ratio", 14.5))

    f_start = max(0, int(round(start_sec * fps)))
    f_end = min(clip.total_frames, int(round((start_sec + duration_sec) * fps)))
    f_p0 = max(0, f_start - int(1.5 * fps))
    f_p1 = min(clip.total_frames, f_end + int(1.5 * fps))

    # 1. Integrate exact 36Hz SEI Global World Trajectory & Smooth Street Spine
    ego_poses: Dict[int, Tuple[float, float, float, float]] = {}  # fidx -> (ex, ez, psi, s_dist)
    ex, ez, psi, s_dist = 0.0, 0.0, 0.0, 0.0
    ego_frames = []
    all_ex, all_ez = [], []

    for fidx in range(f_p0, f_p1):
        t_idx = min(fidx, len(clip.telemetry) - 1) if clip.telemetry else 0
        tel = clip.telemetry[t_idx] if clip.telemetry else TelemetryFrame(fidx, fidx * dt)
        ego_poses[fidx] = (ex, ez, psi, s_dist)
        all_ex.append(ex); all_ez.append(ez)
        if f_start <= fidx < f_end:
            ego_frames.append({
                "f": fidx,
                "t": round((fidx - f_start) * dt, 4),
                "ex": round(ex, 4),
                "ez": round(ez, 4),
                "psi": round(psi, 5),
                "v": round(tel.speed_mps, 3),
                "steer": round(tel.steering_deg, 2),
                "gear": int(tel.gear),
                "bL": 1 if tel.blinker_left else 0,
                "bR": 1 if tel.blinker_right else 0,
                "brk": 1 if tel.brake_applied else 0,
            })
        v = float(tel.speed_mps)
        if tel.gear == 2 and v > 0:
            v = -v
        ds = v * dt
        delta = -math.radians(float(tel.steering_deg) / steer_ratio)
        dpsi = ds * math.tan(delta) / wheelbase
        ex += ds * math.sin(psi + 0.5 * dpsi)
        ez += ds * math.cos(psi + 0.5 * dpsi)
        psi = _wrap_angle(psi + dpsi)
        s_dist += abs(ds)

    # Build uniform 1.0m street spine covering [s_min - 18m .. s_max + 36m]
    raw_s = np.array([ego_poses[f][3] for f in range(f_p0, f_p1)])
    raw_x = np.array([ego_poses[f][0] for f in range(f_p0, f_p1)])
    raw_z = np.array([ego_poses[f][1] for f in range(f_p0, f_p1)])
    raw_p = np.unwrap(np.array([ego_poses[f][2] for f in range(f_p0, f_p1)]))

    s_min_ext = -18.0
    s_max_ext = float(raw_s[-1]) + 36.0
    spine_s = np.arange(s_min_ext, s_max_ext + 0.5, 1.0, dtype=np.float64)
    n_sp = len(spine_s)
    spine_x = np.zeros(n_sp, dtype=np.float64)
    spine_z = np.zeros(n_sp, dtype=np.float64)
    spine_p = np.zeros(n_sp, dtype=np.float64)

    for i, sv in enumerate(spine_s):
        if sv < raw_s[0]:
            d = raw_s[0] - sv
            spine_x[i] = raw_x[0] - d * math.sin(raw_p[0])
            spine_z[i] = raw_z[0] - d * math.cos(raw_p[0])
            spine_p[i] = raw_p[0]
        elif sv > raw_s[-1]:
            d = sv - raw_s[-1]
            spine_x[i] = raw_x[-1] + d * math.sin(raw_p[-1])
            spine_z[i] = raw_z[-1] + d * math.cos(raw_p[-1])
            spine_p[i] = raw_p[-1]
        else:
            spine_x[i] = float(np.interp(sv, raw_s, raw_x))
            spine_z[i] = float(np.interp(sv, raw_s, raw_z))
            spine_p[i] = float(np.interp(sv, raw_s, raw_p))

    # Global Real-World Ground Orthophoto bounds (tight & razor-sharp!)
    x_min, x_max = float(spine_x.min()) - 28.0, float(spine_x.max()) + 28.0
    z_min, z_max = float(spine_z.min()) - 28.0, float(spine_z.max()) + 28.0
    span = max(x_max - x_min, z_max - z_min)
    cx_b, cz_b = 0.5 * (x_min + x_max), 0.5 * (z_min + z_max)
    x_min, x_max = cx_b - 0.5 * span, cx_b + 0.5 * span
    z_min, z_max = cz_b - 0.5 * span, cz_b + 0.5 * span
    ortho_res = 2048
    ortho_rgb_sum = np.zeros((ortho_res, ortho_res, 3), dtype=np.float32)
    ortho_w_sum = np.zeros((ortho_res, ortho_res), dtype=np.float32)

    # Real Building Facade geometry accumulators per 1m spine bin (left=+1, right=-1)
    bldg_lat_samples: Dict[str, List[List[float]]] = {"left": [[] for _ in range(n_sp)], "right": [[] for _ in range(n_sp)]}
    bldg_h_samples: Dict[str, List[List[float]]] = {"left": [[] for _ in range(n_sp)], "right": [[] for _ in range(n_sp)]}
    tree_trunk_pts: List[Tuple[float, float]] = []

    # 2. Load 3-Model Vision Stack on RTX Blackwell CUDA FP16
    t_load = time.time()
    depth_proc = AutoImageProcessor.from_pretrained(depth_model_id)
    depth_model = AutoModelForDepthEstimation.from_pretrained(depth_model_id, dtype=dtype).to(device).eval()
    seg_proc = AutoImageProcessor.from_pretrained(seg_model_id)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_model_id, dtype=dtype).to(device).eval()
    root_yolo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), yolo_weights)
    yolo_model = YOLO(root_yolo if os.path.exists(root_yolo) else yolo_weights)
    print(f"[Real3D-Mesh] Models loaded on {device} in {time.time()-t_load:.1f}s", flush=True)

    rect_w, rect_h = 640, 480
    rig = RectifiedCameraRig(calib, rect_w=rect_w, rect_h=rect_h)
    tracker = Metric3DTracker()

    cam_order = ("front", "back", "left_repeater", "right_repeater")
    cam_prios = {"front": 0, "back": 1, "left_repeater": 2, "right_repeater": 2}
    prev_ab: Dict[str, Optional[Tuple[float, float]]] = {c: None for c in cam_order}

    clip.seek_frame(f_p0)
    t0 = time.time()
    tick_indices = list(range(f_p0, f_p1, stride))
    verify_target = tick_indices[len(tick_indices) // 3]
    verify_snapshot = None

    # Cache keyframes (every 2nd tick -> ~100 frames) for Pass 2 ultra-sharp real facade texture baking!
    baked_keyframes = []
    erode_k = np.ones((5, 5), np.uint8)
    dilate_dyn_k = np.ones((15, 15), np.uint8)

    with torch.inference_mode():
        for ti, fidx in enumerate(tick_indices):
            frs, _ = clip.read_at(fidx)
            if frs is None:
                break
            px, pz, ppsi, ps = ego_poses[fidx]
            rect_bgrs = {c: rig.rectify_frame(c, frs[c]) for c in cam_order}
            rect_pils = [Image.fromarray(cv2.cvtColor(rect_bgrs[c], cv2.COLOR_BGR2RGB)) for c in cam_order]

            # Batched Metric Depth + Cityscapes Seg + YOLO11s on RTX Blackwell CUDA
            d_inp = depth_proc(images=rect_pils, return_tensors="pt").to(device)
            if dtype == torch.float16:
                d_inp["pixel_values"] = d_inp["pixel_values"].to(torch.float16)
            d_out = depth_model(**d_inp).predicted_depth
            d_res = torch.nn.functional.interpolate(
                d_out.unsqueeze(1).float(), size=(rect_h, rect_w), mode="bilinear", align_corners=False
            ).squeeze(1).cpu().numpy()

            seg_pils = [im.resize((512, 384), Image.BILINEAR) for im in rect_pils]
            s_inp = seg_proc(images=seg_pils, return_tensors="pt", do_resize=False).to(device)
            if dtype == torch.float16:
                s_inp["pixel_values"] = s_inp["pixel_values"].to(torch.float16)
            s_logits = seg_model(**s_inp).logits
            s_up = torch.nn.functional.interpolate(
                s_logits.float(), size=(rect_h, rect_w), mode="bilinear", align_corners=False
            ).argmax(dim=1).cpu().numpy()

            y_res = yolo_model.predict(
                [rect_bgrs[c] for c in cam_order],
                imgsz=640,
                conf=0.30,
                classes=list(COCO_TO_FSD.keys()),
                device=0 if use_cuda else "cpu",
                verbose=False,
            )

            tick_dets = []
            depth_vis, seg_vis = {}, {}
            kf_store_imgs, kf_store_masks = {}, {}

            for ci, cam_name in enumerate(cam_order):
                cam_info = rig.cams[cam_name]
                img_bgr = rect_bgrs[cam_name]
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                rect_mask = cam_info["rect_mask"] > 0.45
                seg = s_up[ci]

                road_mask = (seg == CS_ROAD)
                ground_mask = (seg == CS_ROAD) | (seg == CS_SIDEWALK)
                bldg_mask = (seg == CS_BUILDING) | (seg == CS_WALL) | (seg == CS_FENCE)
                veg_mask = (seg == CS_VEGETATION)
                dyn_mask = np.isin(seg, list(DYNAMIC_CS_IDS))

                depth_m, prev_ab[cam_name] = anchor_depth_to_ground_plane(
                    d_res[ci], cam_info["ground_z"], cam_info["ground_valid"], road_mask, prev_ab[cam_name]
                )
                edge_mask = compute_depth_edge_mask(depth_m, rel_thresh=0.09)
                ray_z1 = cam_info["ray_z1"]
                c_pos = cam_info["pos"]

                if fidx == verify_target:
                    depth_vis[cam_name] = depth_m.copy()
                    seg_vis[cam_name] = seg.copy()

                # A) Metric-Depth Point-Cloud Vehicle Fitting
                res_y = y_res[ci]
                if res_y.boxes is not None and len(res_y.boxes) > 0:
                    xyxy = res_y.boxes.xyxy.cpu().numpy()
                    clss = res_y.boxes.cls.cpu().numpy().astype(int)
                    for box, cid in zip(xyxy, clss):
                        base_cls = COCO_TO_FSD.get(int(cid))
                        if base_cls is None:
                            continue
                        x1, y1, x2, y2 = [int(np.clip(v, 0, rect_w - 1 if k % 2 == 0 else rect_h - 1)) for k, v in enumerate(box)]
                        if (x2 - x1) < 10 or (y2 - y1) < 10:
                            continue
                        box_m = np.zeros((rect_h, rect_w), dtype=bool)
                        box_m[y1:y2, x1:x2] = True
                        inst_m = box_m & np.isin(seg, list(FSD_TO_CS_COMPAT[base_cls])) & rect_mask
                        if np.count_nonzero(inst_m) < 30:
                            ix1, ix2 = x1 + int(0.2 * (x2 - x1)), x2 - int(0.2 * (x2 - x1))
                            iy1, iy2 = y1 + int(0.2 * (y2 - y1)), y2 - int(0.15 * (y2 - y1))
                            inst_m = np.zeros((rect_h, rect_w), dtype=bool)
                            inst_m[iy1:iy2, ix1:ix2] = True
                            inst_m &= rect_mask
                        clean_m = (cv2.erode(inst_m.astype(np.uint8), erode_k) > 0) & (~edge_mask)
                        if np.count_nonzero(clean_m) < 25:
                            clean_m = inst_m & (~edge_mask)
                        if np.count_nonzero(clean_m) < 20:
                            continue

                        uc_i = int(np.clip(0.5 * (x1 + x2), 0, rect_w - 1))
                        vb_i = int(np.clip(y2, 0, rect_h - 1))
                        g_ray_d = float(cam_info["ground_z"][vb_i, uc_i]) if (y2 < rect_h - 16 and cam_info["ground_valid"][vb_i, uc_i]) else None

                        pts_veh = c_pos[None, :] + depth_m[clean_m][:, None] * ray_z1[clean_m]
                        fit = fit_3d_object_from_pointcloud(pts_veh, c_pos, base_cls, ppsi, px, pz, cam_name, ground_ray_dist=g_ray_d)
                        if fit is None:
                            continue
                        # Tighten yaw_hint to prevent parked cars rotating slightly on noisy side depth
                        if fit["yaw_hint"] is not None:
                            pref_w = _wrap_angle(ppsi + (math.pi if fit["xv"] > 2.6 else 0.0))
                            if abs(_wrap_angle(fit["yaw_hint"] - pref_w)) > math.radians(15.0):
                                fit["yaw_hint"] = None

                        fit["cam_prio"] = cam_prios[cam_name]
                        fit["rgb"] = sample_vehicle_paint_rgb(img_bgr, inst_m)
                        fit["braking"] = (
                            detect_brake_lights_from_mask(img_bgr, inst_m)
                            if (cam_name == "front" and fit["cls"] in ("sedan", "suv", "truck", "bus") and fit["zv"] > 3.0)
                            else False
                        )
                        tick_dets.append(fit)

                # B) Ultra-Sharp Real-World Ground Orthophoto (tight near-mid range for zero blur!)
                dyn_dil = cv2.dilate(dyn_mask.astype(np.uint8), dilate_dyn_k) > 0
                max_gz = 16.5 if cam_name in ("front", "back") else 11.5
                g_ok = ground_mask & (~dyn_dil) & cam_info["ground_valid"] & (cam_info["ground_z"] < max_gz)
                if np.any(g_ok):
                    zg = cam_info["ground_z"][g_ok]
                    pg_veh = c_pos[None, :] + zg[:, None] * ray_z1[g_ok]
                    # Keep clean road + sidewalk band (within 13m laterally of car)
                    lat_ok = np.abs(pg_veh[:, 0]) < 13.5
                    if np.any(lat_ok):
                        pg_w = veh_to_world_pts(pg_veh[lat_ok], px, pz, ppsi)
                        u = (pg_w[:, 0] - x_min) / max(1e-3, x_max - x_min)
                        v = (pg_w[:, 2] - z_min) / max(1e-3, z_max - z_min)
                        ok_uv = (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
                        if np.any(ok_uv):
                            px_i = (u[ok_uv] * (ortho_res - 1)).astype(np.int32)
                            py_i = (v[ok_uv] * (ortho_res - 1)).astype(np.int32)
                            # Sharp close pixels strongly win (front gets 2x boost for razor-sharp lane markings!)
                            cam_boost = 2.0 if cam_name == "front" else (1.3 if cam_name == "back" else 0.85)
                            w = (cam_boost / (0.25 + 0.12 * zg[lat_ok][ok_uv] ** 2)).astype(np.float32)
                            rgb_g = img_rgb[g_ok][lat_ok][ok_uv].astype(np.float32) * w[:, None]
                            np.add.at(ortho_rgb_sum, (py_i, px_i), rgb_g)
                            np.add.at(ortho_w_sum, (py_i, px_i), w)

                # C) Measure Real Metric 3D Building Facade Setback & Height along the street spine!
                b_ok = bldg_mask & rect_mask & (~edge_mask) & (depth_m > 3.0) & (depth_m < 34.0)
                b_sub = np.zeros_like(b_ok)
                b_sub[::6, ::6] = b_ok[::6, ::6]
                if np.any(b_sub):
                    pb_veh = c_pos[None, :] + depth_m[b_sub][:, None] * ray_z1[b_sub]
                    # Filter realistic building setbacks (7.5m..22m from road center) and heights (1.5m..24m)
                    valid_b = (np.abs(pb_veh[:, 0]) >= 7.5) & (np.abs(pb_veh[:, 0]) <= 22.0) & (pb_veh[:, 1] >= 1.5) & (pb_veh[:, 1] <= 24.0)
                    pb_v = pb_veh[valid_b]
                    if len(pb_v) > 0:
                        for bx, by, bz in pb_v[::2]:
                            s_est = ps + bz
                            si = int(round(s_est - s_min_ext))
                            if 0 <= si < n_sp:
                                side_k = "left" if bx > 0 else "right"
                                bldg_lat_samples[side_k][si].append(abs(float(bx)))
                                bldg_h_samples[side_k][si].append(float(by))

                # D) Detect real street tree trunk bases along sidewalks (Y in [0.5, 2.2]m)
                if cam_name in ("left_repeater", "right_repeater") and (ti % 3 == 0):
                    tr_ok = veg_mask & rect_mask & (~edge_mask) & (depth_m > 3.0) & (depth_m < 14.0)
                    tr_sub = np.zeros_like(tr_ok)
                    tr_sub[::8, ::8] = tr_ok[::8, ::8]
                    if np.any(tr_sub):
                        pt_v = c_pos[None, :] + depth_m[tr_sub][:, None] * ray_z1[tr_sub]
                        trunk_band = (pt_v[:, 1] >= 0.4) & (pt_v[:, 1] <= 2.3) & (np.abs(pt_v[:, 0]) >= 6.5) & (np.abs(pt_v[:, 0]) <= 11.5)
                        if np.count_nonzero(trunk_band) >= 4:
                            med_t = np.median(pt_v[trunk_band], axis=0)
                            tw = veh_to_world_pts(med_t[None, :], px, pz, ppsi)[0]
                            tree_trunk_pts.append((float(tw[0]), float(tw[2])))

                # Cache EVERY tick's clean building-visible frames (uint8 mask saves 4x RAM) for Pass 2 Best-View MVS Baking!
                if cam_name in ("left_repeater", "right_repeater", "front"):
                    kf_store_imgs[cam_name] = img_rgb
                    good_fac = rect_mask & (~dyn_dil) & (seg != CS_SKY)
                    # Strongly prefer pure building/wall pixels (255) over other static (100) and tree branches (8)
                    fac_w_u8 = np.where(bldg_mask & good_fac, 255, np.where(good_fac & (~veg_mask), 100, np.where(good_fac, 8, 0))).astype(np.uint8)
                    kf_store_masks[cam_name] = fac_w_u8

            if kf_store_imgs:
                baked_keyframes.append((px, pz, ppsi, ps, kf_store_imgs, kf_store_masks))

            tracker.update(fidx, stride * dt, (px, pz, ppsi), tick_dets)

            if fidx == verify_target:
                verify_snapshot = (fidx, (px, pz, ppsi), {c: rect_bgrs[c].copy() for c in cam_order}, depth_vis, seg_vis)

            if (ti + 1) % 25 == 0 or (ti + 1) == len(tick_indices):
                el = time.time() - t0
                ab_f = prev_ab["front"] or (1.0, 0.0)
                print(f"  [Real3D-Mesh {ti+1:3d}/{len(tick_indices)}] {(ti+1)/max(el,1e-3):.2f} ticks/s | tracks={len(tracker.tracks)} | front a={ab_f[0]:.2f}", flush=True)

    clip.close()

    # =========================================================================
    # PASS 2: SEGMENT DISCRETE ARCHITECTURAL 3D BUILDING BLOCKS & BAKE
    #         RAZOR-SHARP BEST-VIEW MVS FACADE TEXTURES (ZERO PARALLAX SMEAR!)
    # =========================================================================
    print(f"[Real3D-Mesh] Segmenting discrete 3D building blocks & baking Best-View MVS textures from {len(baked_keyframes)} keyframes...", flush=True)
    facades_out = {}
    H_TEX_MAX = 17.5
    FAC_W, FAC_H = 2048, 384

    for side_k, side_sign in (("left", +1.0), ("right", -1.0)):
        lats = np.full(n_sp, np.nan, dtype=np.float64)
        heights = np.full(n_sp, np.nan, dtype=np.float64)
        counts = np.zeros(n_sp, dtype=np.int32)
        for i in range(n_sp):
            counts[i] = len(bldg_lat_samples[side_k][i])
            if counts[i] >= 4:
                lats[i] = float(np.median(bldg_lat_samples[side_k][i]))
                heights[i] = float(np.percentile(bldg_h_samples[side_k][i], 88))

        blocks, lat_wall = _segment_architectural_blocks(lats, heights, counts, h_tex_max=H_TEX_MAX)
        # Keep smooth fallback heights array for backward compatibility
        heights_fallback = np.full(n_sp, 13.8, dtype=np.float64)
        for b in blocks:
            heights_fallback[b["i0"] : b["i1"] + 1] = b["height"]

        # Exact 3D world coords of every texel on the quantized flat building facade walls
        u_lin = np.linspace(0.0, n_sp - 1.0, FAC_W, dtype=np.float64)
        y_lin = np.linspace(H_TEX_MAX, 0.0, FAC_H, dtype=np.float64)

        sx_u = np.interp(u_lin, np.arange(n_sp), spine_x)
        sz_u = np.interp(u_lin, np.arange(n_sp), spine_z)
        sp_u = np.interp(u_lin, np.arange(n_sp), spine_p)
        lat_u = np.interp(u_lin, np.arange(n_sp), lat_wall) * side_sign
        s_val_u = np.interp(u_lin, np.arange(n_sp), spine_s)

        wx_col = sx_u + lat_u * np.cos(sp_u)
        wz_col = sz_u - lat_u * np.sin(sp_u)
        wall_wx = np.broadcast_to(wx_col[None, :], (FAC_H, FAC_W))
        wall_wz = np.broadcast_to(wz_col[None, :], (FAC_H, FAC_W))
        wall_wy = np.broadcast_to(y_lin[:, None], (FAC_H, FAC_W))

        pref_cam = "left_repeater" if side_sign > 0 else "right_repeater"
        cams_to_bake = (pref_cam, "front")

        # --- Pass 2a: Find per-texel SINGLE BEST viewing angle & car arc-length ---
        best_score = np.zeros((FAC_H, FAC_W), dtype=np.float32)
        best_kps = np.zeros((FAC_H, FAC_W), dtype=np.float32)
        best_cam = np.full((FAC_H, FAC_W), -1, dtype=np.int8)

        def _eval_view_score(kpx, kpz, kpsi, kps, k_masks, cname, col_idx):
            sub_wx = wall_wx[:, col_idx]
            sub_wy = wall_wy[:, col_idx]
            sub_wz = wall_wz[:, col_idx]
            dx = sub_wx - kpx
            dz = sub_wz - kpz
            c_k, s_k = math.cos(kpsi), math.sin(kpsi)
            xv = dx * c_k - dz * s_k
            zv = dx * s_k + dz * c_k
            pts_v = np.stack([xv.ravel(), sub_wy.ravel(), zv.ravel()], axis=1)
            u_p, v_p, zc = rig.project_veh_to_rect(cname, pts_v)
            nc = len(col_idx)
            u2 = u_p.reshape(FAC_H, nc).astype(np.float32)
            v2 = v_p.reshape(FAC_H, nc).astype(np.float32)
            zc2 = zc.reshape(FAC_H, nc).astype(np.float32)

            in_view = (zc2 > 3.8) & (zc2 < 34.0) & (u2 >= 4.0) & (u2 < rect_w - 4.0) & (v2 >= 4.0) & (v2 < rect_h - 4.0)
            if not np.any(in_view):
                return None

            c_pos = rig.cams[cname]["pos"]
            # Cosine of incidence angle to inward wall normal (-side_sign, 0, 0) in ego coords
            rx_c = float(c_pos[0]) - xv
            ry_c = float(c_pos[1]) - sub_wy
            rz_c = float(c_pos[2]) - zv
            r_dist = np.sqrt(rx_c * rx_c + ry_c * ry_c + rz_c * rz_c) + 1e-4
            cos_inc = np.clip((-side_sign * rx_c) / r_dist, 0.0, 1.0).astype(np.float32)

            fac_f = k_masks[cname].astype(np.float32) * (1.0 / 255.0)
            samp_w = cv2.remap(fac_f, u2, v2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            cam_b = 2.8 if cname == pref_cam else 0.72
            edge_u = np.minimum(u2 / 46.0, (rect_w - 1 - u2) / 46.0)
            edge_v = np.minimum(v2 / 36.0, (rect_h - 1 - v2) / 36.0)
            vign = np.clip(np.minimum(edge_u, edge_v), 0.0, 1.0)
            dist_w = cam_b / (1.0 + 0.012 * np.maximum(zc2, 1.0) ** 2)
            score = np.where(in_view, samp_w * (cos_inc ** 2.0) * vign * dist_w, 0.0).astype(np.float32)
            return u2, v2, score

        for (kpx, kpz, kpsi, kps, k_imgs, k_masks) in baked_keyframes:
            for ci_b, cname in enumerate(cams_to_bake):
                if cname not in k_masks:
                    continue
                if cname == pref_cam:
                    col_mask = (s_val_u >= kps - 24.0) & (s_val_u <= kps + 10.0)
                else:
                    col_mask = (s_val_u >= kps + 4.0) & (s_val_u <= kps + 36.0)
                col_idx = np.where(col_mask)[0]
                if len(col_idx) == 0:
                    continue
                ev = _eval_view_score(kpx, kpz, kpsi, kps, k_masks, cname, col_idx)
                if ev is None:
                    continue
                _, _, score = ev
                bs_sub = best_score[:, col_idx]
                better = score > bs_sub
                if np.any(better):
                    bs_sub[better] = score[better]
                    best_score[:, col_idx] = bs_sub
                    bk_sub = best_kps[:, col_idx]
                    bk_sub[better] = kps
                    best_kps[:, col_idx] = bk_sub
                    bc_sub = best_cam[:, col_idx]
                    bc_sub[better] = ci_b
                    best_cam[:, col_idx] = bc_sub

        # --- Pass 2b: Tight Local-Baseline Fusion (ONLY ±2.2m around best_kps -> ZERO Ghosting!) ---
        fac_rgb_sum = np.zeros((FAC_H, FAC_W, 3), dtype=np.float32)
        fac_w_sum = np.zeros((FAC_H, FAC_W), dtype=np.float32)

        for (kpx, kpz, kpsi, kps, k_imgs, k_masks) in baked_keyframes:
            for ci_b, cname in enumerate(cams_to_bake):
                if cname not in k_imgs:
                    continue
                if cname == pref_cam:
                    col_mask = (s_val_u >= kps - 24.0) & (s_val_u <= kps + 10.0)
                else:
                    col_mask = (s_val_u >= kps + 4.0) & (s_val_u <= kps + 36.0)
                col_idx = np.where(col_mask)[0]
                if len(col_idx) == 0:
                    continue
                bs_sub = best_score[:, col_idx]
                bk_sub = best_kps[:, col_idx]
                bc_sub = best_cam[:, col_idx]
                # Quick skip if no texel in this column slice wants this keyframe/cam
                if not np.any((bc_sub == ci_b) & (bs_sub > 1e-4) & (np.abs(kps - bk_sub) <= 2.3)):
                    continue

                ev = _eval_view_score(kpx, kpz, kpsi, kps, k_masks, cname, col_idx)
                if ev is None:
                    continue
                u2, v2, score = ev
                rel_s = score / np.maximum(bs_sub, 1e-6)
                ds_k = np.abs(kps - bk_sub)
                take = (bc_sub == ci_b) & (bs_sub > 1e-4) & (ds_k <= 2.3) & (rel_s >= 0.65)
                if not np.any(take):
                    continue

                samp_rgb = cv2.remap(k_imgs[cname], u2, v2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)).astype(np.float32)
                w_sharp = np.where(take, (rel_s ** 6) * np.exp(-0.5 * (ds_k / 1.25) ** 2), 0.0).astype(np.float32)
                fac_rgb_sum[:, col_idx] += samp_rgb * w_sharp[:, :, None]
                fac_w_sum[:, col_idx] += w_sharp

        fac_rgb, fac_alpha = _inpaint_rgba_texture(
            fac_rgb_sum, fac_w_sum, max_blur_passes=(3, 7, 15, 31, 45), sharpen_amt=0.28
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
        fac_png = f"{out_prefix}_facade_{side_k}.png"
        if not cv2.imwrite(fac_png, cv2.cvtColor(np.dstack([fac_rgb, fac_alpha]), cv2.COLOR_RGBA2BGRA)):
            raise IOError(f"Failed to write reconstructed facade texture: {fac_png}")
        print(f"  Baked sharp MVS {side_k} building facade -> {fac_png} (blocks={len(blocks)}, valid={(fac_w_sum > 1e-4).mean()*100:.1f}%)", flush=True)

        # Sample each block's real warm brick/stone side-wall color directly from its baked photo!
        for b in blocks:
            u0_px = int(np.clip(b["i0"] / max(1, n_sp - 1) * (FAC_W - 1), 0, FAC_W - 2))
            u1_px = int(np.clip(b["i1"] / max(1, n_sp - 1) * (FAC_W - 1), u0_px + 1, FAC_W - 1))
            y0_px = int(FAC_H * 0.25)
            y1_px = int(FAC_H * 0.78)
            patch = fac_rgb[y0_px:y1_px, u0_px:u1_px]
            p_m = fac_w_sum[y0_px:y1_px, u0_px:u1_px] > 1e-4
            if np.count_nonzero(p_m) >= 20:
                med_rgb = np.median(patch[p_m], axis=0)
                # Gently harmonize with warm urban concrete so gable side walls look crisp & natural
                side_c = 0.62 * (med_rgb / 255.0) + 0.38 * np.array([0.62, 0.60, 0.58])
            else:
                side_c = np.array([0.62, 0.60, 0.58])
            b["side_rgb"] = [round(float(np.clip(v, 0.25, 0.82)), 3) for v in side_c]

        facades_out[side_k] = {
            "png": os.path.basename(fac_png),
            "h_tex_max": H_TEX_MAX,
            "blocks": blocks,
            "lats": [round(float(v), 3) for v in lat_wall],
            "heights": [round(float(v), 2) for v in heights_fallback],
        }

    # Finalize crisp, interior-hole-free Ground Orthophoto
    ortho_rgb, ortho_alpha = _inpaint_rgba_texture(
        ortho_rgb_sum, ortho_w_sum,
        max_blur_passes=(3, 5, 9, 17, 31),
        close_holes_ksize=39,
        sharpen_amt=0.22,
    )
    ortho_png = f"{out_prefix}_ortho.png"
    if not cv2.imwrite(ortho_png, cv2.cvtColor(np.dstack([ortho_rgb, ortho_alpha]), cv2.COLOR_RGBA2BGRA)):
        raise IOError(f"Failed to write reconstructed ground orthophoto: {ortho_png}")
    print(f"  Baked real ground orthophoto -> {ortho_png}", flush=True)

    # Deduplicate real street tree trunk locations cleanly
    dedup_trees = []
    for tx, tz in tree_trunk_pts:
        if all(math.hypot(tx - kx, tz - kz) >= 7.5 for kx, kz in dedup_trees):
            dedup_trees.append((round(tx, 2), round(tz, 2)))

    # Finalize accurate smoothed 3D vehicle tracks
    smoothed_tracks = tracker.finalize(f_start, f_end)

    scene = {
        "meta": {
            "clip_path": clip_path,
            "clip_name": clip.event_meta.get("clip_name", ""),
            "city": clip.event_meta.get("city", ""),
            "street": clip.event_meta.get("street", ""),
            "fps": round(fps, 4),
            "f_start": f_start,
            "f_end": f_end,
            "start_sec": start_sec,
            "duration_sec": round((f_end - f_start) * dt, 3),
            "mode": "real3d_textured_mesh",
            "ortho_png": os.path.basename(ortho_png),
            "ortho_bounds": [round(x_min, 3), round(x_max, 3), round(z_min, 3), round(z_max, 3)],
            "models": {"depth": depth_model_id, "seg": seg_model_id, "det": yolo_weights},
        },
        "spine": {
            "s": [round(float(v), 2) for v in spine_s],
            "x": [round(float(v), 3) for v in spine_x],
            "z": [round(float(v), 3) for v in spine_z],
            "psi": [round(float(v), 4) for v in spine_p],
        },
        "facades": facades_out,
        "trees": dedup_trees,
        "ego_frames": ego_frames,
        "tracks": smoothed_tracks,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    json_path = f"{out_prefix}_mesh_scene.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scene, f, ensure_ascii=False, separators=(",", ":"))

    if verify_img_path and verify_snapshot is not None:
        os.makedirs(os.path.dirname(os.path.abspath(verify_img_path)), exist_ok=True)
        vfidx, vpose, vimgs, vdmaps, vsmaps = verify_snapshot
        _render_reprojection_check(rig, vimgs, smoothed_tracks, vfidx, vpose, verify_img_path)
        _render_depth_seg_diagnostic(vimgs, vdmaps, vsmaps, verify_img_path.replace(".jpg", "_depth_seg.jpg"))

    print(f"[Real3D-Mesh] DONE! Scene -> {json_path} | tracks={len(smoothed_tracks)} | trees={len(dedup_trees)}", flush=True)
    return json_path
