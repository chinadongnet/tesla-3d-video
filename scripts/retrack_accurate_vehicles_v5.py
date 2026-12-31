r"""
Fast V5 High-Resolution (`960x720`, 18Hz `stride=2`) 4-Camera 3D Vehicle Re-Tracking &
Real-Camera Vehicle Mega-Atlas Re-Harvester (`scripts/retrack_accurate_vehicles_v5.py`).

Rebuilds ultra-accurate 4D lane-aligned vehicle trajectories (`scene["tracks"]` + `actors_json`)
and refreshes `vehicles_mega_atlas.jpg` + `hd_rebake_meta.json` (`vehicle_slots`) without
needing to re-bake the already-finished 8K building facades or 240m road orthophoto!
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.ops
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    SegformerForSemanticSegmentation,
)
from ultralytics import YOLO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from bev_memory import build_cam_mask, project_world_to_cam
from camera_rectify import RectifiedCameraRig
from fsd15_renderer_4dgs import DifixRestorer
from gs4d_scene_engine import consolidate_4d_tracks, query_4d_actors_at_frame
from real3d_reconstruct import (
    COCO_TO_FSD,
    CS_BUS,
    CS_CAR,
    CS_ROAD,
    CS_TRUCK,
    _wrap_angle,
    anchor_depth_to_ground_plane,
    compute_depth_edge_mask,
)
from sei_parser import SynchronizedTeslaClip, TelemetryFrame
from vehicle_tracker_v5 import (
    CANONICAL_DIMS,
    MultiCam4DVehicleTrackerV5,
    RoadCorridorTopology,
    fit_3d_vehicle_box_aligned,
)


def _world_to_veh(pts_w: np.ndarray, ex: float, ez: float, psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    dx = pts_w[:, 0] - ex
    dz = pts_w[:, 2] - ez
    xv = dx * c - dz * s
    zv = dx * s + dz * c
    return np.stack([xv, pts_w[:, 1], zv], axis=1)


def _multi_scale_inpaint_u8(rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = rgb.copy().astype(np.float32)
    cur = valid.copy()
    for ksz in (5, 11, 23, 45):
        if np.all(cur):
            break
        m_f = cur.astype(np.float32)
        num = cv2.GaussianBlur(out * m_f[:, :, None], (ksz, ksz), 0)
        den = cv2.GaussianBlur(m_f, (ksz, ksz), 0)
        fill = (~cur) & (den > 0.02)
        if np.any(fill):
            out[fill] = num[fill] / np.maximum(den[fill, None], 1e-4)
            cur |= fill
    if not np.all(cur):
        med = np.median(rgb[valid], axis=0) if np.any(valid) else np.array([150, 150, 155], np.float32)
        out[~cur] = med
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-json", default=os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json"))
    ap.add_argument("--calib-json", default=os.path.join(ROOT_DIR, "config", "calibration.json"))
    ap.add_argument("--gs4d-npz", default=os.path.join(ROOT_DIR, "output", "poc_route1_4dgs", "jiaoda_4dgs_clean.npz"))
    ap.add_argument("--hd-meta", default=os.path.join(ROOT_DIR, "output", "hd_rebake", "hd_rebake_meta.json"))
    ap.add_argument("--difix-dir", default=os.path.join(ROOT_DIR, "models", "difix_ref"))
    ap.add_argument("--stride", type=int, default=2, help="18Hz high-rate 4-camera tracking (stride=2)")
    ap.add_argument("--rect-w", type=int, default=960)
    ap.add_argument("--rect-h", type=int, default=720)
    args = ap.parse_args()

    _orig_nms = torchvision.ops.nms
    def _safe_nms(boxes, scores, iou_threshold):
        try:
            return _orig_nms(boxes, scores, iou_threshold)
        except NotImplementedError:
            return _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
    torchvision.ops.nms = _safe_nms

    t_all = time.time()
    scene = json.load(open(args.scene_json, "r", encoding="utf-8"))
    calib = json.load(open(args.calib_json, "r", encoding="utf-8"))
    hd_meta = json.load(open(args.hd_meta, "r", encoding="utf-8")) if os.path.exists(args.hd_meta) else {}

    # 1. Calibrate Exact Curvilinear Road Topology & Yellow Centerline from HD Orthophoto
    ortho_bgr = None
    ortho_bounds = None
    if hd_meta.get("ortho_hd_png") and os.path.exists(hd_meta["ortho_hd_png"]):
        ortho_im = cv2.imread(hd_meta["ortho_hd_png"], cv2.IMREAD_UNCHANGED)
        if ortho_im is not None:
            ortho_bgr = ortho_im[:, :, :3]
            ortho_bounds = hd_meta.get("ortho_hd_bounds")

    active_spine = hd_meta.get("extended_spine", scene["spine"])
    topo = RoadCorridorTopology(active_spine, ortho_bgr=ortho_bgr, ortho_bounds=ortho_bounds)
    print(
        f"[V5-Retrack] Calibrated Road Topology: yellow_divider_lat = {topo.lat_yellow:+.2f}m | "
        f"4-lane centers = {[round(float(x), 2) for x in topo.lane_centers]}",
        flush=True,
    )

    # 2. Integrate exact 36Hz Ego trajectory over `[f_start - 1.5s .. f_end + 1.5s]`
    clip_path = scene["meta"]["clip_path"]
    clip = SynchronizedTeslaClip(clip_path)
    fps = float(clip.fps)
    dt = 1.0 / fps
    f_start = int(scene["meta"]["f_start"])
    f_end = int(scene["meta"]["f_end"])
    f_p0 = max(0, f_start - int(1.5 * fps))
    f_p1 = min(clip.total_frames, f_end + int(1.5 * fps))

    wheelbase = float(calib["vehicle"].get("wheelbase", 2.88))
    steer_ratio = float(calib["vehicle"].get("steering_ratio", 14.5))

    # Align `(ex, ez, psi) = (0, 0, 0)` at `f_p0` identically to `reconstruct_textured_real3d_world`!
    ego_poses: Dict[int, Tuple[float, float, float]] = {}
    ex, ez, psi = 0.0, 0.0, 0.0
    for fidx in range(f_p0, f_p1):
        t_idx = min(fidx, len(clip.telemetry) - 1) if clip.telemetry else 0
        tel = clip.telemetry[t_idx] if clip.telemetry else TelemetryFrame(fidx, fidx * dt)
        ego_poses[fidx] = (ex, ez, psi)
        v = float(tel.speed_mps)
        if tel.gear == 2 and v > 0:
            v = -v
        ds = v * dt
        delta = -math.radians(float(tel.steering_deg) / steer_ratio)
        dpsi = ds * math.tan(delta) / wheelbase
        ex += ds * math.sin(psi + 0.5 * dpsi)
        ez += ds * math.cos(psi + 0.5 * dpsi)
        psi = _wrap_angle(psi + dpsi)

    # Verify exact pose agreement with `scene["ego_frames"][0]`
    ef0 = scene["ego_frames"][0]
    ep0 = ego_poses[int(ef0["f"])]
    assert math.hypot(ep0[0] - ef0["ex"], ep0[1] - ef0["ez"]) < 0.05, f"Ego pose mismatch: {ep0} vs {ef0}"

    # 3. Load Vision Stack on RTX PRO 4500 Blackwell (FP16)
    device = torch.device("cuda")
    dtype = torch.float16
    depth_id = scene["meta"]["models"]["depth"]
    seg_id = scene["meta"]["models"]["seg"]
    yolo_w = os.path.join(ROOT_DIR, scene["meta"]["models"]["det"])

    depth_proc = AutoImageProcessor.from_pretrained(depth_id, local_files_only=True)
    depth_model = AutoModelForDepthEstimation.from_pretrained(depth_id, torch_dtype=dtype, local_files_only=True).to(device).eval()
    seg_proc = AutoImageProcessor.from_pretrained(seg_id, local_files_only=True)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_id, torch_dtype=dtype, local_files_only=True).to(device).eval()
    yolo_model = YOLO(yolo_w if os.path.exists(yolo_w) else scene["meta"]["models"]["det"])

    rect_w, rect_h = args.rect_w, args.rect_h
    rig = RectifiedCameraRig(calib, rect_w=rect_w, rect_h=rect_h)
    tracker = MultiCam4DVehicleTrackerV5(topo=topo, fps=fps)

    cam_order = ("front", "back", "left_repeater", "right_repeater")
    prev_ab = {c: None for c in cam_order}
    tick_indices = list(range(f_p0, f_p1, args.stride))

    print(f"[V5-Retrack] Running {len(tick_indices)} ticks ({fps/args.stride:.1f} Hz) at {rect_w}x{rect_h} across 4 cameras...", flush=True)
    clip.seek_frame(f_p0)
    t_tr = time.time()

    with torch.inference_mode():
        for ti, fidx in enumerate(tick_indices):
            frs, _ = clip.read_at(fidx)
            if frs is None:
                break
            px, pz, ppsi = ego_poses[fidx]
            rect_bgrs = {c: rig.rectify_frame(c, frs[c]) for c in cam_order}
            depth_pils = [Image.fromarray(cv2.cvtColor(cv2.resize(rect_bgrs[c], (518, 392), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)) for c in cam_order]

            d_inp = depth_proc(images=depth_pils, return_tensors="pt").to(device)
            d_inp["pixel_values"] = d_inp["pixel_values"].to(dtype)
            d_out = depth_model(**d_inp).predicted_depth
            d_res = torch.nn.functional.interpolate(
                d_out.unsqueeze(1).float(), size=(rect_h, rect_w), mode="bilinear", align_corners=False
            ).squeeze(1).cpu().numpy()

            seg_pils = [Image.fromarray(cv2.cvtColor(cv2.resize(rect_bgrs[c], (640, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)) for c in cam_order]
            s_inp = seg_proc(images=seg_pils, return_tensors="pt", do_resize=False).to(device)
            s_inp["pixel_values"] = s_inp["pixel_values"].to(dtype)
            s_logits = seg_model(**s_inp).logits
            s_up = torch.nn.functional.interpolate(
                s_logits.float(), size=(rect_h, rect_w), mode="bilinear", align_corners=False
            ).argmax(dim=1).cpu().numpy()

            y_res = yolo_model.predict(
                [rect_bgrs[c] for c in cam_order],
                imgsz=rect_w,
                conf=0.30,
                classes=list(COCO_TO_FSD.keys()),
                device=0,
                verbose=False,
            )

            tick_dets = []
            for ci, cam_name in enumerate(cam_order):
                cam_info = rig.cams[cam_name]
                seg = s_up[ci]
                road_mask = seg == CS_ROAD
                depth_m, prev_ab[cam_name] = anchor_depth_to_ground_plane(
                    d_res[ci], cam_info["ground_z"], cam_info["ground_valid"], road_mask, prev_ab[cam_name]
                )
                edge_mask = compute_depth_edge_mask(depth_m, rel_thresh=0.09)

                res_y = y_res[ci]
                if res_y.boxes is not None and len(res_y.boxes) > 0:
                    xyxy = res_y.boxes.xyxy.cpu().numpy()
                    confs = res_y.boxes.conf.cpu().numpy()
                    clss = res_y.boxes.cls.cpu().numpy().astype(int)
                    for b_i, (box, cf, cid) in enumerate(zip(xyxy, confs, clss)):
                        fit = fit_3d_vehicle_box_aligned(
                            box_xyxy=box,
                            conf=float(cf),
                            raw_coco_cls=int(cid),
                            seg_map=seg,
                            depth_m=depth_m,
                            edge_mask=edge_mask,
                            img_bgr=rect_bgrs[cam_name],
                            cam_name=cam_name,
                            rig=rig,
                            ego_pose=(px, pz, ppsi),
                            topo=topo,
                            all_2d_boxes=xyxy,
                            box_idx=b_i,
                        )
                        if fit is not None:
                            tick_dets.append(fit)

            tracker.step(fidx, args.stride * dt, tick_dets)
            if (ti + 1) % 60 == 0 or (ti + 1) == len(tick_indices):
                el = time.time() - t_tr
                print(
                    f"  [V5-Track {ti+1:3d}/{len(tick_indices)}] {(ti+1)/max(el,1e-3):.1f} ticks/s | "
                    f"active={len(tracker.active)} | finished={len(tracker.finished)}",
                    flush=True,
                )

    del depth_model, yolo_model
    torch.cuda.empty_cache()

    # 4. Global Cross-Camera Track Stitching + Consolidation
    v5_tracks = tracker.finalize_and_stitch(f_start, f_end)
    actor_nodes = consolidate_4d_tracks(v5_tracks, scene["ego_frames"], fps=fps)
    n_parked = sum(1 for a in actor_nodes if a["is_parked"])
    n_moving = sum(1 for a in actor_nodes if not a["is_parked"])
    cls_hist: Dict[str, int] = {}
    for a in actor_nodes:
        cls_hist[a["cls"]] = cls_hist.get(a["cls"], 0) + 1
    print(
        f"[V5-Retrack] Stitched {len(actor_nodes)} clean 4D actors "
        f"(curbside_parked={n_parked}, moving={n_moving}) | classes={cls_hist}",
        flush=True,
    )

    scene["tracks"] = v5_tracks
    with open(args.scene_json, "w", encoding="utf-8") as f:
        json.dump(scene, f, ensure_ascii=False, separators=(",", ":"))

    if os.path.exists(args.gs4d_npz):
        old_npz = dict(np.load(args.gs4d_npz, allow_pickle=False))
        old_npz["actors_json"] = np.array(json.dumps(actor_nodes))
        np.savez_compressed(args.gs4d_npz, **old_npz)
        print(f"[V5-Retrack] Updated 4DGS actors_json -> {args.gs4d_npz}", flush=True)

    # 5. Fast Z-Buffered Real-Camera Vehicle Mega-Atlas Re-Harvester (`4096x4096`)
    if hd_meta:
        print("[V5-Retrack] Re-harvesting Z-buffered 1280x960 real-camera textures onto V5 vehicles...", flush=True)
        t_hv = time.time()
        raw_masks = {c: build_cam_mask(calib["cameras"][c], 1280, 960, feather_px=28.0) for c in cam_order}
        veh_best_faces: Dict[int, Dict[str, Tuple[float, np.ndarray]]] = {
            int(nd["id"]): {} for nd in actor_nodes if nd["cls"] in ("sedan", "suv", "truck", "bus")
        }

        ego_frames = scene["ego_frames"]
        clip.seek_frame(int(ego_frames[0]["f"]))
        with torch.inference_mode():
            for ei in range(0, len(ego_frames), 3):
                ef = ego_frames[ei]
                fidx = int(ef["f"])
                ex_f, ez_f, psi_f = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
                frs, _ = clip.read_at(fidx)
                if frs is None:
                    break

                acts = [
                    a for a in query_4d_actors_at_frame(actor_nodes, fidx, ex_f, ez_f, psi_f)
                    if a["cls"] in ("sedan", "suv", "truck", "bus")
                    and 3.2 <= math.hypot(a["xw"] - ex_f, a["zw"] - ez_f) <= 28.0
                ]
                if not acts:
                    continue

                rgb_1280 = {c: cv2.cvtColor(frs[c], cv2.COLOR_BGR2RGB) for c in cam_order}
                pils = [Image.fromarray(cv2.resize(rgb_1280[c], (640, 480), interpolation=cv2.INTER_AREA)) for c in cam_order]
                s_in = seg_proc(images=pils, return_tensors="pt", do_resize=False).to(device)
                s_in["pixel_values"] = s_in["pixel_values"].to(dtype)
                s_lg = seg_model(**s_in).logits
                s_1280 = torch.nn.functional.interpolate(
                    s_lg.float(), size=(960, 1280), mode="bilinear", align_corners=False
                ).argmax(dim=1).cpu().numpy()
                seg_by_c = {c: s_1280[i] for i, c in enumerate(cam_order)}

                cam_occ_depth = {c: np.full((240, 320), 999.0, dtype=np.float32) for c in cam_order}
                acts_sorted = sorted(acts, key=lambda a: math.hypot(a["xw"] - ex_f, a["zw"] - ez_f))

                for act in acts_sorted:
                    aid = int(act["id"])
                    bw, bh, bl = CANONICAL_DIMS[act["cls"]]
                    dist_a = math.hypot(act["xw"] - ex_f, act["zw"] - ez_f)
                    cy_a, sy_a = math.cos(act["yaw"]), math.sin(act["yaw"])
                    rot_aw = np.array([[cy_a, 0.0, sy_a], [0.0, 1.0, 0.0], [-sy_a, 0.0, cy_a]], dtype=np.float32)
                    tr_aw = np.array([act["xw"], 0.0, act["zw"]], dtype=np.float32)

                    corners_loc = np.array(
                        [[sx_c * bw * 0.5, sy_c * bh, sz_c * bl * 0.5]
                         for sx_c in (-1, 1) for sy_c in (0.05, 0.96) for sz_c in (-1, 1)],
                        dtype=np.float32,
                    )
                    corners_v = _world_to_veh((corners_loc @ rot_aw.T) + tr_aw[None, :], ex_f, ez_f, psi_f)

                    if (aid in veh_best_faces) and (3.3 <= dist_a <= 17.5):
                        to_ego_w = np.array([ex_f - act["xw"], 0.35, ez_f - act["zw"]], dtype=np.float32)
                        to_ego_loc = rot_aw.T @ (to_ego_w / max(float(np.linalg.norm(to_ego_w)), 1e-5))

                        face_specs = []
                        if to_ego_loc[2] < -0.55:
                            face_specs.append(("rear", -float(to_ego_loc[2]), 192, 144))
                        elif to_ego_loc[2] > 0.55:
                            face_specs.append(("front", float(to_ego_loc[2]), 192, 144))
                        if abs(float(to_ego_loc[0])) > 0.55:
                            face_specs.append(("side", abs(float(to_ego_loc[0])), 320, 144))

                        for f_type, cos_ang, pw_t, ph_t in face_specs:
                            score = cos_ang / (dist_a ** 1.35)
                            prev_best = veh_best_faces[aid].get(f_type)
                            if prev_best is not None and prev_best[0] >= score * 1.28:
                                continue

                            if f_type == "rear":
                                xs_p = np.linspace(-bw * 0.47, bw * 0.47, pw_t, dtype=np.float32)
                                ys_p = np.linspace(bh * 0.92, 0.18, ph_t, dtype=np.float32)
                                gxp, gyp = np.meshgrid(xs_p, ys_p, indexing="xy")
                                pts_loc = np.stack([gxp.ravel(), gyp.ravel(), np.full(gxp.size, -bl * 0.485, np.float32)], axis=1)
                            elif f_type == "front":
                                xs_p = np.linspace(bw * 0.47, -bw * 0.47, pw_t, dtype=np.float32)
                                ys_p = np.linspace(bh * 0.92, 0.18, ph_t, dtype=np.float32)
                                gxp, gyp = np.meshgrid(xs_p, ys_p, indexing="xy")
                                pts_loc = np.stack([gxp.ravel(), gyp.ravel(), np.full(gxp.size, bl * 0.485, np.float32)], axis=1)
                            else:
                                side_x = bw * 0.485 if to_ego_loc[0] > 0 else -bw * 0.485
                                zs_p = np.linspace(-bl * 0.47, bl * 0.47, pw_t, dtype=np.float32)
                                ys_p = np.linspace(bh * 0.92, 0.18, ph_t, dtype=np.float32)
                                gzp, gyp = np.meshgrid(zs_p, ys_p, indexing="xy")
                                pts_loc = np.stack([np.full(gzp.size, side_x, np.float32), gyp.ravel(), gzp.ravel()], axis=1)

                            pts_fv = _world_to_veh((pts_loc @ rot_aw.T) + tr_aw[None, :], ex_f, ez_f, psi_f)

                            for c_name in ("front", "left_repeater", "right_repeater", "back"):
                                up, vp, valp, _ = project_world_to_cam(pts_fv, calib["cameras"][c_name], 1280, 960)
                                inside = valp & (up >= 8) & (up < 1271) & (vp >= 8) & (vp < 951)
                                if float(np.count_nonzero(inside)) / len(pts_fv) < 0.94:
                                    continue
                                uip = np.clip(up.astype(np.int32), 0, 1279)
                                vip = np.clip(vp.astype(np.int32), 0, 959)
                                if float(raw_masks[c_name][vip[inside], uip[inside]].mean()) < 0.80:
                                    continue
                                occ_map = cam_occ_depth[c_name]
                                if float(np.mean(occ_map[np.clip(vip // 4, 0, 239), np.clip(uip // 4, 0, 319)] < dist_a - 0.8)) > 0.06:
                                    continue
                                seg_p = seg_by_c[c_name][vip, uip].reshape(ph_t, pw_t)
                                is_veh_px = np.isin(seg_p, [CS_CAR, CS_TRUCK, CS_BUS])
                                car_ratio = float(is_veh_px.mean())
                                if car_ratio < 0.65:
                                    continue

                                eff_score = score * car_ratio * (1.25 if c_name == "front" else 1.0)
                                cur_b = veh_best_faces[aid].get(f_type)
                                if cur_b is None or eff_score > cur_b[0]:
                                    crop_raw = cv2.remap(
                                        rgb_1280[c_name],
                                        up.reshape(ph_t, pw_t).astype(np.float32),
                                        vp.reshape(ph_t, pw_t).astype(np.float32),
                                        cv2.INTER_CUBIC,
                                    )
                                    mask_clean = cv2.erode(is_veh_px.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                                    crop_masked = _multi_scale_inpaint_u8(crop_raw, mask_clean) if np.count_nonzero(mask_clean) > 180 else crop_raw
                                    veh_best_faces[aid][f_type] = (eff_score, crop_masked)

                    for c_n in cam_order:
                        uc, vc, valc, _ = project_world_to_cam(corners_v, calib["cameras"][c_n], 1280, 960)
                        if np.count_nonzero(valc) >= 4:
                            ux0 = max(0, int(np.min(uc[valc])) // 4)
                            ux1 = min(320, int(np.max(uc[valc])) // 4 + 1)
                            vy0 = max(0, int(np.min(vc[valc])) // 4)
                            vy1 = min(240, int(np.max(vc[valc])) // 4 + 1)
                            if ux1 > ux0 and vy1 > vy0:
                                cam_occ_depth[c_n][vy0:vy1, ux0:ux1] = np.minimum(cam_occ_depth[c_n][vy0:vy1, ux0:ux1], dist_a)

        del seg_model
        torch.cuda.empty_cache()

        scored_vehs = []
        node_by_id = {int(nd["id"]): nd for nd in actor_nodes}
        for aid, fdict in veh_best_faces.items():
            if fdict:
                tot_sc = sum(v[0] for v in fdict.values()) + (6.0 if node_by_id[aid]["is_parked"] else 0.0)
                scored_vehs.append((tot_sc, aid))
        scored_vehs.sort(reverse=True)
        top_vehs = [aid for _, aid in scored_vehs[:64]]

        mega_atlas = np.zeros((4096, 4096, 3), dtype=np.uint8)
        atlas_slots: Dict[str, dict] = {}
        real_face_counts = {"rear": 0, "front": 0, "side": 0}

        for slot_idx, aid in enumerate(top_vehs):
            nd = node_by_id[aid]
            paint_rgb = np.array(nd["rgb"], dtype=np.uint8)
            fdict = veh_best_faces[aid]
            tile = np.broadcast_to(paint_rgb[None, None, :], (512, 512, 3)).copy()
            if "rear" in fdict:
                tile[0:256, 0:256] = cv2.resize(fdict["rear"][1], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                real_face_counts["rear"] += 1
            if "front" in fdict:
                tile[0:256, 256:512] = cv2.resize(fdict["front"][1], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                real_face_counts["front"] += 1
            if "side" in fdict:
                tile[256:512, 0:512] = cv2.resize(fdict["side"][1], (512, 256), interpolation=cv2.INTER_LANCZOS4)
                real_face_counts["side"] += 1
            sr = (slot_idx // 8) * 512
            sc = (slot_idx % 8) * 512
            mega_atlas[sr : sr + 512, sc : sc + 512] = tile
            atlas_slots[str(aid)] = {
                "slot": slot_idx,
                "has_rear": bool("rear" in fdict),
                "has_front": bool("front" in fdict),
                "has_side": bool("side" in fdict),
            }

        has_difix = os.path.exists(os.path.join(args.difix_dir, "unet", "diffusion_pytorch_model.safetensors"))
        if has_difix and len(top_vehs) > 0:
            difix = DifixRestorer(args.difix_dir, device="cuda", use_fp16=True)
            old_g = difix.pipe.vae.decoder.gamma
            difix.pipe.vae.decoder.gamma = 0.55
            for r0 in range(0, 4096, 1024):
                for c0 in range(0, 4096, 1024):
                    sub_t = mega_atlas[r0 : r0 + 1024, c0 : c0 + 1024]
                    if np.std(sub_t) < 2.0:
                        continue
                    res_t = difix.restore(sub_t, ref_rgb_u8=None)
                    blend_t = np.clip(res_t.astype(np.float32) * 0.68 + sub_t.astype(np.float32) * 0.32, 0, 255).astype(np.uint8)
                    bl_t = cv2.GaussianBlur(blend_t.astype(np.float32), (0, 0), 0.9)
                    mega_atlas[r0 : r0 + 1024, c0 : c0 + 1024] = np.clip(blend_t.astype(np.float32) * 1.22 - bl_t * 0.22, 0, 255).astype(np.uint8)
            difix.pipe.vae.decoder.gamma = old_g
            del difix
            torch.cuda.empty_cache()

        out_dir = os.path.dirname(os.path.abspath(args.hd_meta))
        mega_path = os.path.join(out_dir, "vehicles_mega_atlas.jpg")
        cv2.imwrite(mega_path, cv2.cvtColor(mega_atlas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 96])

        hd_meta["source_scene_json"] = os.path.basename(args.scene_json)
        hd_meta["vehicles_mega_atlas"] = mega_path
        hd_meta["vehicle_slots"] = atlas_slots
        hd_meta["real_face_counts"] = real_face_counts
        with open(args.hd_meta, "w", encoding="utf-8") as f:
            json.dump(hd_meta, f, ensure_ascii=False, indent=2)
        print(
            f"[V5-Retrack] Re-harvested real textures for {len(top_vehs)} V5 cars ({real_face_counts}) "
            f"in {time.time()-t_hv:.1f}s -> {mega_path}",
            flush=True,
        )

    clip.close()
    print(f"[V5-Retrack] ALL DONE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
