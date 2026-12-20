r"""
Ported & Upgraded from `niconielsen32/open-reality-view` (`rv/data/tesla_calib.py`, `rv/compose/sky_panorama.py`)
and `R44VC0RP/dashsplat` (`pipeline/photo`):
  1. Runs RANSAC Focus-of-Expansion (FOE) camera self-calibration directly on 4-cam `F:\TeslaCam`
     straight-driving segments + cross-camera road overlap photometric RGB gain harmonization!
  2. Accumulates a persistent 4096x1024 Direction-Indexed Real-Photo Sky + Far-Field Street Horizon
     Panorama (`output/hd_rebake/sky_far_pano_4k.png`) from the actual Beijing 交大东路 camera streams
     (capturing real distant buildings/trees at the end of the avenue `el in [-4 deg .. +6 deg]` and real
     Beijing winter clouds above, completely replacing synthetic sky & flat gray horizon voids!).
"""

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

from bev_memory import build_cam_mask, project_world_to_cam
from camera_rectify import RECT_SPECS, RectifiedCameraRig
from real3d_reconstruct import CS_BUILDING, CS_ROAD, CS_SKY, CS_VEGETATION
from sei_parser import SynchronizedTeslaClip


def _foe_ransac(pa: np.ndarray, pb: np.ndarray, iters: int = 800, thresh_px: float = 4.5):
    """Ported from `open-reality-view/rv/data/tesla_calib.py` (`foe_from_matches`): RANSAC intersection of optical flow lines."""
    if len(pa) < 20:
        return None, 0.0, 0.0
    rng = np.random.default_rng(42)
    lines = np.cross(np.c_[pa, np.ones(len(pa))], np.c_[pb, np.ones(len(pb))])
    nrm = np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    valid = (nrm[:, 0] > 1e-6)
    lines = lines[valid] / (nrm[valid] + 1e-12)
    pa_v, pb_v = pa[valid], pb[valid]
    if len(lines) < 20:
        return None, 0.0, 0.0

    best_inl = None
    best_cnt = 0
    for _ in range(iters):
        i, j = rng.choice(len(lines), 2, replace=False)
        p = np.cross(lines[i], lines[j])
        if abs(p[2]) < 1e-8:
            continue
        p = p / p[2]
        if abs(p[0]) > 4000 or abs(p[1]) > 4000:
            continue
        d = np.abs(lines @ p)
        inl = d < thresh_px
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl

    if best_inl is None or best_cnt < 12:
        return None, 0.0, 0.0
    _, _, vt = np.linalg.svd(lines[best_inl], full_matrices=False)
    foe = vt[-1] / (vt[-1][2] + 1e-12)
    sign = float(np.sign(np.median(np.linalg.norm(pb_v[best_inl] - foe[:2], axis=1) - np.linalg.norm(pa_v[best_inl] - foe[:2], axis=1))))
    return foe[:2], best_cnt / float(len(lines)), sign


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    t0 = time.time()
    scene_path = os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json")
    calib_path = os.path.join(ROOT_DIR, "config", "calibration.json")
    out_dir = os.path.join(ROOT_DIR, "output", "hd_rebake")
    meta_path = os.path.join(out_dir, "hd_rebake_meta.json")

    scene = json.load(open(scene_path, "r", encoding="utf-8"))
    calib = json.load(open(calib_path, "r", encoding="utf-8"))
    calib["cameras"]["left_repeater"]["pitch_deg"] = -10.4
    rig = RectifiedCameraRig(calib, rect_w=640, rect_h=480)

    ego_all = scene["ego_frames"]
    ego_by_f = {int(e["f"]): e for e in ego_all}
    clip = SynchronizedTeslaClip(scene["meta"]["clip_path"])

    # =========================================================================
    # 1. FOE SELF-CALIBRATION (`open-reality-view/rv/data/tesla_calib.py`) ON FRONT & BACK CAMERAS
    # =========================================================================
    straight_fs = [
        int(e["f"]) for e in ego_all[:-8]
        if float(e["v"]) > 5.5 and abs(float(e.get("steer", 0.0))) < 3.0 and (int(e["f"]) + 5) in ego_by_f
    ][::10][:28]

    foe_report = {}
    sift = cv2.SIFT_create(1200)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    for cam_n in ("front", "back"):
        all_pa, all_pb = [], []
        for f0 in straight_fs:
            fr0, _ = clip.read_at(f0)
            fr1, _ = clip.read_at(f0 + 5)
            if fr0 is None or fr1 is None:
                continue
            im0 = cv2.cvtColor(rig.rectify_frame(cam_n, fr0[cam_n]), cv2.COLOR_BGR2GRAY)
            im1 = cv2.cvtColor(rig.rectify_frame(cam_n, fr1[cam_n]), cv2.COLOR_BGR2GRAY)
            # Exclude dynamic traffic center-lower road box slightly? RANSAC naturally rejects moving cars,
            # focus on upper static environment (`v < 340`) for rock-solid ego translation FOE!
            m_st = np.zeros_like(im0)
            m_st[30:330, 30:610] = 255
            ka, da = sift.detectAndCompute(im0, m_st)
            kb, db = sift.detectAndCompute(im1, m_st)
            if da is None or db is None:
                continue
            good = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < 0.72 * n.distance]
            if len(good) < 15:
                continue
            pa = np.float32([ka[m.queryIdx].pt for m in good])
            pb = np.float32([kb[m.trainIdx].pt for m in good])
            mv = np.linalg.norm(pb - pa, axis=1) > 1.8
            if np.any(mv):
                all_pa.append(pa[mv])
                all_pb.append(pb[mv])

        if all_pa:
            pa_cat = np.concatenate(all_pa, axis=0)
            pb_cat = np.concatenate(all_pb, axis=0)
            foe_xy, inl_frac, sgn = _foe_ransac(pa_cat, pb_cat)
            spec = RECT_SPECS[cam_n]
            if foe_xy is not None:
                dx_n = (foe_xy[0] - spec["cx"]) / spec["fx"]
                dy_n = (foe_xy[1] - spec["cy"]) / spec["fy"]
                dyaw_deg = math.degrees(math.atan(dx_n))
                dpitch_deg = -math.degrees(math.atan(dy_n))
                foe_report[cam_n] = {
                    "foe_px_640x480": [round(float(foe_xy[0]), 2), round(float(foe_xy[1]), 2)],
                    "residual_yaw_deg": round(dyaw_deg, 2),
                    "residual_pitch_deg": round(dpitch_deg, 2),
                    "inlier_frac": round(float(inl_frac), 3),
                    "n_matches": int(len(pa_cat)),
                    "expansion_sign": float(sgn),
                }
    print(f"[ORV-FOE-Calib] Measured straight-drive Focus-of-Expansion on F:\\TeslaCam: {json.dumps(foe_report)}", flush=True)

    # =========================================================================
    # 2. CROSS-CAMERA ROAD PHOTOMETRIC HARMONIZATION + REAL SKY & FAR-HORIZON PANORAMA
    #    (Ported from `open-reality-view/rv/compose/sky_panorama.py` & `oracle.py`)
    # =========================================================================
    device = torch.device("cuda")
    seg_id = scene["meta"]["models"]["seg"]
    seg_proc = AutoImageProcessor.from_pretrained(seg_id, local_files_only=True)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_id, torch_dtype=torch.float16, local_files_only=True).to(device).eval()

    cam_names = ("front", "back", "left_repeater", "right_repeater")
    raw_masks = {c: build_cam_mask(calib["cameras"][c], 1280, 960, feather_px=24.0) for c in cam_names}

    # Panorama covers azimuth [-pi .. +pi] (u: 0..4095, 0 = -pi/-Z south, 2048 = 0/+Z north avenue heading!)
    # and elevation [-6 deg .. +64 deg] (v: 0 = +64 deg zenith, v: 1023 = -6 deg below horizon!)
    pano_w, pano_h = 4096, 1024
    el_min = math.radians(-6.0)
    el_max = math.radians(64.0)

    sky_acc = np.zeros((pano_h, pano_w, 3), dtype=np.float32)
    sky_wt = np.zeros((pano_h, pano_w), dtype=np.float32)
    far_acc = np.zeros((pano_h, pano_w, 3), dtype=np.float32)
    far_wt = np.zeros((pano_h, pano_w), dtype=np.float32)

    # Precompute world-ray unit directions on a dense angular grid and project into all 4 raw 1280x960 fisheye/pinhole cams!
    az_1d = np.linspace(-math.pi, math.pi, pano_w, endpoint=False, dtype=np.float32)  # az=0 -> +Z (forward north!), az=+pi/2 -> +X (left west!)
    el_1d = np.linspace(el_max, el_min, pano_h, dtype=np.float32)
    gaz, gel = np.meshgrid(az_1d, el_1d, indexing="xy")
    cos_el = np.cos(gel)
    # World unit ray direction `(dx, dy, dz)` at distance `R = 200m`:
    dirs_w = np.stack([cos_el * np.sin(gaz), np.sin(gel), cos_el * np.cos(gaz)], axis=-1)  # (H, W, 3)
    pts_inf_w = (dirs_w * 250.0).reshape(-1, 3).astype(np.float32)
    el_flat = gel.ravel()

    # Measure cross-camera neutral road RGB medians to compute photometric harmonization gains (`oracle.py` `_harmonize_impl`)
    cam_road_rgbs = {c: [] for c in cam_names}

    sample_fs = [int(e["f"]) for e in ego_all[::24]]
    clip.seek_frame(sample_fs[0])

    with torch.inference_mode():
        for fidx in sample_fs:
            frs, _ = clip.read_at(fidx)
            if frs is None:
                break
            ef = ego_by_f[fidx]
            psi = float(ef["psi"])
            cp, sp_s = math.cos(psi), math.sin(psi)

            pils = [Image.fromarray(cv2.cvtColor(cv2.resize(frs[c], (512, 384)), cv2.COLOR_BGR2RGB)) for c in cam_names]
            s_inp = seg_proc(images=pils, return_tensors="pt", do_resize=False).to(device)
            s_inp["pixel_values"] = s_inp["pixel_values"].to(torch.float16)
            segs_s = seg_model(**s_inp).logits.argmax(dim=1).cpu().numpy().astype(np.uint8)

            # Rotate infinite world rays into current vehicle frame (translation is negligible at infinity!)
            pts_v = np.column_stack([
                pts_inf_w[:, 0] * cp - pts_inf_w[:, 2] * sp_s,
                pts_inf_w[:, 1],
                pts_inf_w[:, 0] * sp_s + pts_inf_w[:, 2] * cp,
            ])

            for ci, c_n in enumerate(cam_names):
                rgb = cv2.cvtColor(frs[c_n], cv2.COLOR_BGR2RGB)
                seg_1280 = cv2.resize(segs_s[ci], (1280, 960), interpolation=cv2.INTER_NEAREST)

                rd_px = rgb[(seg_1280 == CS_ROAD) & (raw_masks[c_n] > 0.7)]
                if len(rd_px) > 500:
                    cam_road_rgbs[c_n].append(np.median(rd_px, axis=0))

                u, v, val, _ = project_world_to_cam(pts_v, calib["cameras"][c_n], 1280, 960)
                in_b = val & (u >= 6) & (u < 1273) & (v >= 6) & (v < 953)
                if not np.any(in_b):
                    continue
                idx = np.where(in_b)[0]
                ui, vi = u[idx].astype(np.int32), v[idx].astype(np.int32)
                cm = raw_masks[c_n][vi, ui]
                ok_m = cm > 0.45
                if not np.any(ok_m):
                    continue
                idx = idx[ok_m]
                ui, vi = ui[ok_m], vi[ok_m]
                cm = cm[ok_m]
                sc = seg_1280[vi, ui]
                px_rgb = rgb[vi, ui].astype(np.float32)

                # A) Pure Sky observations (`CS_SKY` above horizon `el > 0.5 deg`)
                is_sky = (sc == CS_SKY) & (el_flat[idx] > math.radians(0.5))
                if np.any(is_sky):
                    id_s = idx[is_sky]
                    ws = cm[is_sky]
                    rr, cc = id_s // pano_w, id_s % pano_w
                    sky_acc[rr, cc] += px_rgb[is_sky] * ws[:, None]
                    sky_wt[rr, cc] += ws

                # B) Far-Field Horizon Street End Skyline (`front` & `back` tight center horizon `|az| < 24 deg` or `|az| > 156 deg`, `el in [-4..+12 deg]`)
                if c_n in ("front", "back") and (fidx >= int(ego_all[-1]["f"]) - 180 or c_n == "back"):
                    is_far = np.isin(sc, [CS_BUILDING, CS_VEGETATION, CS_ROAD, CS_SKY]) & (el_flat[idx] > math.radians(-4.5)) & (el_flat[idx] < math.radians(14.0))
                    # Restrict to central corridor vanishing point (`u in [410..870]`) so close side buildings don't enter far skyline!
                    is_far &= (ui >= 410) & (ui <= 870)
                    if np.any(is_far):
                        id_f = idx[is_far]
                        wf = cm[is_far] * (1.5 if fidx >= int(ego_all[-1]["f"]) - 72 else 0.7)
                        rr, cc = id_f // pano_w, id_f % pano_w
                        far_acc[rr, cc] += px_rgb[is_far] * wf[:, None]
                        far_wt[rr, cc] += wf

    clip.close()
    del seg_model
    torch.cuda.empty_cache()

    # Compute cross-camera brightness gains (`open-reality-view/rv/splat/oracle.py` `_harmonize_impl`)
    med_lumas = {
        c: float(np.mean(np.median(np.array(vals), axis=0))) if vals else 120.0
        for c, vals in cam_road_rgbs.items()
    }
    global_luma = float(np.mean(list(med_lumas.values())))
    cam_gains = {c: round(global_luma / max(l, 1.0), 4) for c, l in med_lumas.items()}
    print(f"[ORV-Harmonize] Cross-camera road brightness gains: {cam_gains}", flush=True)

    # Fill Sky Panorama vertically along elevation columns + smooth azimuthally (`open-reality-view/rv/compose/sky_panorama.py` W51!)
    obs = sky_wt > 1e-4
    sky_col = np.zeros_like(sky_acc)
    sky_col[obs] = sky_acc[obs] / sky_wt[obs, None]

    # Column-wise elevation propagation + circular horizontal smoothing for unobserved high zenith
    row_mean_sky = np.zeros((pano_h, 3), dtype=np.float32)
    for r in range(pano_h):
        if np.any(obs[r]):
            row_mean_sky[r] = np.median(sky_col[r, obs[r]], axis=0)
        else:
            t_up = max(0.0, (el_1d[r]) / el_max)
            row_mean_sky[r] = np.array([198.0, 204.0, 212.0]) * (1.0 - 0.25 * t_up) + np.array([150.0, 170.0, 198.0]) * (0.25 * t_up)
    row_mean_sky = cv2.GaussianBlur(row_mean_sky[:, None, :], (1, 51), 12.0)[:, 0, :]

    # Blend real observed cloud azimuth texture with smooth elevation envelope
    w_obs_sky = np.clip(sky_wt / 3.5, 0.0, 1.0)
    w_obs_sky = cv2.GaussianBlur(w_obs_sky, (41, 21), 9.0)[:, :, None]
    # Inpaint sky_col horizontally with wrap-around padding
    pad_w = 256
    sky_pad = np.pad(sky_col, ((0, 0), (pad_w, pad_w), (0, 0)), mode="wrap")
    obs_pad = np.pad(obs.astype(np.float32), ((0, 0), (pad_w, pad_w)), mode="wrap")
    for ksz in (15, 45, 101, 201):
        num = cv2.GaussianBlur(sky_pad * obs_pad[:, :, None], (ksz, ksz), 0)
        den = cv2.GaussianBlur(obs_pad, (ksz, ksz), 0)
        fill_m = (obs_pad < 0.05) & (den > 0.01)
        if np.any(fill_m):
            sky_pad[fill_m] = num[fill_m] / np.maximum(den[fill_m, None], 1e-5)
            obs_pad[fill_m] = 1.0
    sky_inpaint = sky_pad[:, pad_w : pad_w + pano_w]
    sky_final = sky_inpaint * (0.55 + 0.45 * w_obs_sky) + row_mean_sky[:, None, :] * (1.0 - (0.55 + 0.45 * w_obs_sky))
    missing_zenith = (obs_pad[:, pad_w : pad_w + pano_w] < 0.05)[:, :, None]
    sky_final = np.where(missing_zenith, row_mean_sky[:, None, :], sky_final)

    # Composite Far-Field Avenue Horizon Skyline (`far_acc / far_wt`) cleanly into the horizon band (`el in [-4..+9 deg]`)!
    f_obs = far_wt > 1e-4
    far_col = sky_final.copy()
    far_col[f_obs] = far_acc[f_obs] / far_wt[f_obs, None]
    cov_far = cv2.GaussianBlur(np.clip(far_wt / 2.5, 0.0, 1.0), (31, 19), 7.0)
    # Soft elevation window so far-field skyline never bleeds above +10 deg into upper sky
    el_win = np.clip((math.radians(10.5) - gel) / math.radians(3.5), 0.0, 1.0) * np.clip((gel - math.radians(-5.5)) / math.radians(1.5), 0.0, 1.0)
    cov_eff = (cov_far * el_win * 0.85)[:, :, None]
    pano_rgb = np.clip(far_col * cov_eff + sky_final * (1.0 - cov_eff), 0, 255).astype(np.uint8)

    pano_path = os.path.join(out_dir, "sky_far_pano_4k.png")
    cv2.imwrite(pano_path, cv2.cvtColor(pano_rgb, cv2.COLOR_RGB2BGR))
    print(f"[ORV-SkyPanorama] Saved 4096x1024 Real-Photo Sky & Far-Avenue Horizon Panorama -> {pano_path} ({time.time()-t0:.1f}s)", flush=True)

    if os.path.exists(meta_path):
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        meta["sky_far_pano_png"] = pano_path
        meta["sky_pano_el_range_deg"] = [-6.0, 64.0]
        meta["foe_self_calib"] = foe_report
        meta["cross_cam_gains"] = cam_gains
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
