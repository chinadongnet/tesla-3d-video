"""
Export calibrated 4-camera + SegFormer dynamic-masked + egomask + analytical Y=0 ground-depth
dataset for `gsplat >= 1.5` single-scene photometric refinement PoC (`scripts/export_gsplat_dataset.py`).

Produces `output/gsplat_poc_jiaoda/dataset/`:
  - `images/{idx:04d}.jpg`   : Rectified 640x480 distortion-free views (front/back/left/right)
  - `masks/{idx:04d}.png`    : RGB uint8 masks: R=static_valid, G=road_valid, B=sky_valid
  - `cam_ground_z.npz`       : Per-camera analytical Y=0 optical-axis ground depth (4 x 480 x 640 f16)
  - `transforms.json`        : Exact OpenCV c2w, K, camera_id, split (train/val), and eval FSD v15 cameras
  - `init_gaussians.npz`     : Instant-NuRec metric init + 0.25m explicit road-plane completion grid
"""

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from camera_rectify import RectifiedCameraRig
from real3d_reconstruct import (
    CS_BICYCLE,
    CS_BUS,
    CS_CAR,
    CS_MOTORCYCLE,
    CS_PERSON,
    CS_RIDER,
    CS_ROAD,
    CS_SKY,
    CS_TRUCK,
)
from sei_parser import SynchronizedTeslaClip

CAMS = ("front", "back", "left_repeater", "right_repeater")
DYNAMIC_IDS = (CS_CAR, CS_TRUCK, CS_BUS, CS_MOTORCYCLE, CS_PERSON, CS_RIDER)


def make_c2w_opencv(pos_w: np.ndarray, r_w: np.ndarray, d_w: np.ndarray, f_w: np.ndarray) -> np.ndarray:
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = r_w
    c2w[:3, 1] = d_w
    c2w[:3, 2] = f_w
    c2w[:3, 3] = pos_w
    return c2w


def make_lookat_c2w_opencv(eye_w: np.ndarray, tgt_w: np.ndarray) -> np.ndarray:
    f = tgt_w - eye_w
    f = f / (np.linalg.norm(f) + 1e-12)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    r = np.cross(f, up)
    r = r / (np.linalg.norm(r) + 1e-12)
    u = np.cross(r, f)
    d = -u  # OpenCV +Y down
    return make_c2w_opencv(eye_w.astype(np.float32), r.astype(np.float32), d.astype(np.float32), f.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "output", "gsplat_poc_jiaoda", "dataset"))
    ap.add_argument("--stride", type=int, default=7, help="Frame stride across 720 ego frames (~103 keyframes x 4 cams = 412 views)")
    ap.add_argument("--rect-w", type=int, default=640)
    ap.add_argument("--rect-h", type=int, default=480)
    ap.add_argument("--fov-eval", type=float, default=50.0, help="Vertical FOV matching viewer PerspectiveCamera")
    args = ap.parse_args()

    t0 = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    out_dir = os.path.abspath(args.out_dir)
    img_dir = os.path.join(out_dir, "images")
    msk_dir = os.path.join(out_dir, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)

    scene_path = os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json")
    calib_path = os.path.join(ROOT_DIR, "config", "calibration.json")
    egomask_dir = os.path.join(ROOT_DIR, "config", "egomasks")
    scene = json.load(open(scene_path, "r", encoding="utf-8"))
    calib = json.load(open(calib_path, "r", encoding="utf-8"))
    calib["cameras"]["left_repeater"]["pitch_deg"] = -10.4
    rig = RectifiedCameraRig(calib, rect_w=args.rect_w, rect_h=args.rect_h)

    # Combine calibration rect_mask with multi-clip egomask PNGs (eroded 3px)
    cam_valid_masks = {}
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cam_ground_z = {}
    cam_ground_ok = {}
    for cn in CAMS:
        cm = rig.cams[cn]
        m = cm["rect_mask"].copy()
        ep = os.path.join(egomask_dir, f"{cn}.png")
        if os.path.exists(ep):
            raw_m = cv2.imread(ep, cv2.IMREAD_GRAYSCALE)
            if raw_m is not None:
                rem = cv2.remap(raw_m.astype(np.float32) / 255.0, cm["map_x"], cm["map_y"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                m = np.minimum(m, rem)
        vm = cv2.erode((m > 0.72).astype(np.uint8), k_ero) > 0
        cam_valid_masks[cn] = vm
        cam_ground_z[cn] = cm["ground_z"].astype(np.float16)
        cam_ground_ok[cn] = (cm["ground_valid"] & vm)

    np.savez_compressed(
        os.path.join(out_dir, "cam_ground_z.npz"),
        **{f"z_{c}": cam_ground_z[c] for c in CAMS},
        **{f"ok_{c}": cam_ground_ok[c] for c in CAMS},
    )

    # Load SegFormer-B2 offline on GPU for fast dynamic-object / road / sky masks
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_id = scene["meta"]["models"]["seg"]
    print(f"[Export] Loading local SegFormer-B2: {seg_id}", flush=True)
    seg_proc = AutoImageProcessor.from_pretrained(seg_id, local_files_only=True)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_id, torch_dtype=torch.float16, local_files_only=True).to(device).eval()

    ego_frames = scene["ego_frames"]
    sample_eidxs = list(range(0, len(ego_frames), args.stride))
    if 245 not in sample_eidxs:
        sample_eidxs.append(245)
        sample_eidxs.sort()

    clip = SynchronizedTeslaClip(scene["meta"]["clip_path"])
    k_dyn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k_sky_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    frames_meta = []
    road_rgb_samples = []
    sky_rgb_samples = []
    idx_out = 0

    try:
        # Process 2 ego timestamps (= 8 camera views) per GPU SegFormer batch
        batch_buf = []

        def flush_batch():
            nonlocal idx_out
            if not batch_buf:
                return
            pils = [Image.fromarray(cv2.cvtColor(cv2.resize(it["bgr"], (512, 384)), cv2.COLOR_BGR2RGB)) for it in batch_buf]
            with torch.inference_mode():
                inp = seg_proc(images=pils, return_tensors="pt", do_resize=False).to(device)
                inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
                segs = seg_model(**inp).logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
            for it, seg_s in zip(batch_buf, segs):
                cn = it["cam"]
                bgr = it["bgr"]
                seg = cv2.resize(seg_s, (args.rect_w, args.rect_h), interpolation=cv2.INTER_NEAREST)
                vm = cam_valid_masks[cn]

                dyn = np.isin(seg, DYNAMIC_IDS).astype(np.uint8)
                dyn_dil = cv2.dilate(dyn, k_dyn) > 0
                is_sky_raw = (seg == CS_SKY) & vm
                is_sky = cv2.erode(is_sky_raw.astype(np.uint8), k_sky_ero) > 0
                static_valid = vm & (~dyn_dil)
                is_road = (seg == CS_ROAD) & static_valid & cam_ground_ok[cn]

                if cn == "front" and int(is_road.sum()) > 500:
                    road_rgb_samples.append(np.median(bgr[is_road][:, ::-1], axis=0))
                if cn == "front" and int(is_sky.sum()) > 300:
                    sky_rgb_samples.append(np.median(bgr[is_sky][:, ::-1], axis=0))

                img_rel = f"images/{idx_out:04d}.jpg"
                msk_rel = f"masks/{idx_out:04d}.png"
                cv2.imwrite(os.path.join(out_dir, img_rel), bgr, [cv2.IMWRITE_JPEG_QUALITY, 96])
                # OpenCV writes BGR, so pack (B=sky, G=road, R=static_valid)
                m_bgr = np.stack([
                    is_sky.astype(np.uint8) * 255,
                    is_road.astype(np.uint8) * 255,
                    static_valid.astype(np.uint8) * 255,
                ], axis=-1)
                cv2.imwrite(os.path.join(out_dir, msk_rel), m_bgr)

                frames_meta.append({
                    "id": idx_out,
                    "ego_idx": it["ego_idx"],
                    "frame_f": it["frame_f"],
                    "cam": cn,
                    "cam_id": CAMS.index(cn),
                    "split": it["split"],
                    "image": img_rel,
                    "mask": msk_rel,
                    "w": args.rect_w,
                    "h": args.rect_h,
                    "fx": it["fx"],
                    "fy": it["fy"],
                    "cx": it["cx"],
                    "cy": it["cy"],
                    "c2w": it["c2w"].tolist(),
                })
                idx_out += 1
            batch_buf.clear()

        for k_pos, ei in enumerate(sample_eidxs):
            ef = ego_frames[ei]
            raw_frs, _ = clip.read_at(int(ef["f"]))
            if raw_frs is None:
                continue
            ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
            ce, se = math.cos(psi), math.sin(psi)
            R_vw = np.array([[ce, 0.0, se], [0.0, 1.0, 0.0], [-se, 0.0, ce]], dtype=np.float32)
            t_vw = np.array([ex, 0.0, ez], dtype=np.float32)
            is_val = (k_pos % 12 == 6)  # ~8% holdout validation views for honest PSNR!
            for cn in CAMS:
                cm = rig.cams[cn]
                rect_bgr = rig.rectify_frame(cn, raw_frs[cn])
                pos_w = R_vw @ cm["pos"].astype(np.float32) + t_vw
                r_w = R_vw @ cm["r_vec"].astype(np.float32)
                d_w = R_vw @ cm["d_vec"].astype(np.float32)
                f_w = R_vw @ cm["f_vec"].astype(np.float32)
                batch_buf.append({
                    "ego_idx": int(ei),
                    "frame_f": int(ef["f"]),
                    "cam": cn,
                    "split": "val" if is_val else "train",
                    "bgr": rect_bgr,
                    "fx": float(cm["fx"]),
                    "fy": float(cm["fy"]),
                    "cx": float(cm["cx"]),
                    "cy": float(cm["cy"]),
                    "c2w": make_c2w_opencv(pos_w, r_w, d_w, f_w),
                })
            if len(batch_buf) >= 12:
                flush_batch()
        flush_batch()
    finally:
        clip.close()

    road_med_rgb = (np.median(np.stack(road_rgb_samples, axis=0), axis=0) / 255.0).astype(np.float32) if road_rgb_samples else np.array([0.46, 0.46, 0.45], np.float32)
    sky_med_rgb = (np.median(np.stack(sky_rgb_samples, axis=0), axis=0) / 255.0).astype(np.float32) if sky_rgb_samples else np.array([0.66, 0.67, 0.64], np.float32)
    print(f"[Export] Exported {len(frames_meta)} views (train={sum(f['split']=='train' for f in frames_meta)}, val={sum(f['split']=='val' for f in frames_meta)}) | road_rgb={np.round(road_med_rgb,3)} sky_rgb={np.round(sky_med_rgb,3)}", flush=True)

    # Exact FSD v15 Viewer Evaluation Cameras at Frame 245 (matches final_step_32/44.png!)
    ef245 = ego_frames[245]
    ex, ez, psi = float(ef245["ex"]), float(ef245["ez"]), float(ef245["psi"])
    cp, sp = math.cos(psi), math.sin(psi)

    def make_viewer_preset(name, az_deg, h, d, sx=0.0, sy=10.8, w=1280, vh=720, fov_y=args.fov_eval):
        az = math.radians(az_deg)
        eye_lx = sx + d * math.sin(az)
        eye_lz = (sy - 10.8) - d * math.cos(az)
        eye_w = np.array([ex + eye_lx * cp + eye_lz * sp, h, ez - eye_lx * sp + eye_lz * cp], dtype=np.float64)
        tgt_w = np.array([ex + sx * cp + sy * sp, 0.90, ez - sx * sp + sy * cp], dtype=np.float64)
        c2w = make_lookat_c2w_opencv(eye_w, tgt_w)
        fy = (vh * 0.5) / math.tan(math.radians(fov_y) * 0.5)
        return {
            "name": name,
            "w": w,
            "h": vh,
            "fx": float(fy),
            "fy": float(fy),
            "cx": float(w * 0.5),
            "cy": float(vh * 0.5),
            "c2w": c2w.tolist(),
        }

    eval_cams = [
        make_viewer_preset("fsd15_default_h10_6", 0.0, 10.6, 12.7, 0.0, 10.8),
        make_viewer_preset("low_chase_h3_8", 0.0, 3.8, 9.5, 0.0, 14.0),
        make_viewer_preset("orbit_left38", 38.0, 9.5, 16.5, 0.0, 5.0),
        make_viewer_preset("birdeye_h32", 0.0, 32.0, 16.0, 0.0, 16.0),
    ]

    # Build initial 3D Gaussians: Instant-NuRec cleaned scene + 0.25m explicit Y=0 road completion grid
    inurec_bin = os.path.join(ROOT_DIR, "output", "hd_rebake", "inurec_splats.bin")
    raw = np.fromfile(inurec_bin, dtype=np.uint8).reshape(-1, 32)
    pos_i = raw[:, 0:12].copy().view(np.float32).reshape(-1, 3)
    scl_i = np.clip(raw[:, 12:18].copy().view(np.float16).reshape(-1, 3).astype(np.float32), 0.008, 0.25)
    q_xyzw = raw[:, 20:24].view(np.int8).astype(np.float32) / 127.0
    q_xyzw /= np.maximum(np.linalg.norm(q_xyzw, axis=1, keepdims=True), 1e-6)
    q_wxyz_i = q_xyzw[:, [3, 0, 1, 2]].astype(np.float32)
    rgb_i = raw[:, 24:27].astype(np.float32) / 255.0
    opa_i = np.clip(raw[:, 27].astype(np.float32) / 255.0, 0.05, 0.95)

    # Explicit 0.25m road completion grid along ego trajectory (covers entire 20m x 240m street!)
    pts_rd = []
    # Sample trajectory every 0.25m
    traj = np.array([[float(e["ex"]), float(e["ez"]), float(e["psi"])] for e in ego_frames], dtype=np.float32)
    step_pts = [traj[0]]
    acc_d = 0.0
    for j in range(1, len(traj)):
        dd = float(math.hypot(traj[j, 0] - step_pts[-1][0], traj[j, 1] - step_pts[-1][1]))
        if dd >= 0.35:
            step_pts.append(traj[j])
    # Extend 15m before start and 45m ahead of end along boundary headings
    ex_s, ez_s, p_s = step_pts[0]
    ex_e, ez_e, p_e = step_pts[-1]
    ext_pre = [[ex_s - d * math.sin(p_s), ez_s - d * math.cos(p_s), p_s] for d in np.arange(15.0, 0.3, -0.35)]
    ext_post = [[ex_e + d * math.sin(p_e), ez_e + d * math.cos(p_e), p_e] for d in np.arange(0.35, 45.0, 0.35)]
    spine_pts = np.array(ext_pre + [list(p) for p in step_pts] + ext_post, dtype=np.float32)
    lats = np.arange(-10.5, 10.51, 0.30, dtype=np.float32)
    for sp_x, sp_z, sp_p in spine_pts:
        c, s = math.cos(float(sp_p)), math.sin(float(sp_p))
        xs = sp_x + lats * c
        zs = sp_z - lats * s
        ys = np.zeros_like(xs)
        pts_rd.append(np.column_stack([xs, ys, zs]))
    pos_rd = np.vstack(pts_rd).astype(np.float32)
    n_rd = pos_rd.shape[0]
    scl_rd = np.tile(np.array([[0.16, 0.008, 0.16]], np.float32), (n_rd, 1))
    q_rd = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (n_rd, 1))
    rgb_rd = np.tile(road_med_rgb[None, :], (n_rd, 1)).astype(np.float32)
    opa_rd = np.full((n_rd,), 0.65, dtype=np.float32)

    pos_all = np.vstack([pos_i, pos_rd])
    scl_all = np.vstack([scl_i, scl_rd])
    q_all = np.vstack([q_wxyz_i, q_rd])
    rgb_all = np.vstack([rgb_i, rgb_rd])
    opa_all = np.concatenate([opa_i, opa_rd])

    np.savez(
        os.path.join(out_dir, "init_gaussians.npz"),
        means=pos_all,
        scales=scl_all,
        quats=q_all,
        rgbs=rgb_all,
        opacities=opa_all,
        n_inurec=np.int64(len(pos_i)),
        n_road_prior=np.int64(n_rd),
    )

    meta = {
        "scene_name": "default_jiaoda",
        "bg_rgb": sky_med_rgb.tolist(),
        "road_rgb": road_med_rgb.tolist(),
        "n_train": sum(f["split"] == "train" for f in frames_meta),
        "n_val": sum(f["split"] == "val" for f in frames_meta),
        "frames": frames_meta,
        "eval_cameras": eval_cams,
    }
    with open(os.path.join(out_dir, "transforms.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[EXPORT_OK] dir={out_dir} | init={len(pos_all):,} (inurec={len(pos_i):,} + road_prior={n_rd:,}) | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
