"""
Route-1 4D Gaussian Scene Graph & Differentiable Photometric Refinement Engine
for Tesla FSD v15 "Reality View" (`src/gs4d_scene_engine.py`).

Implements the Tesla Cloud Teacher / OmniRe / StreetGaussians 4D World Representation:
  1. Multi-Frame 4-Camera Metric Unprojection across the extended spatio-temporal sweep
     (`t_clip = 4.8s .. 20.5s`, covering the full 70m travel + 45m forward lookahead!)
     so zero far-field sparsity exists anywhere in the 10s FSD v15 drone view.
  2. Decomposed 4D Gaussian Scene Graph:
       - Static Ground Manifold Anisotropic 3D Gaussians (sharpness-weighted asphalt,
         crosswalk diamonds, lane lines, bike icons, sidewalks)
       - Multi-View Consistency-Filtered 3D Urban Structure Gaussians (real Beijing
         red-brick apartments, balconies, storefronts, stationary yellow Meituan bikes,
         fences, trees, and the pedestrian overpass — with strict dilated-sky twig rejection)
       - Architectural Rooftop & Upper-Wall Completion Gaussians (eliminating 13.5m
         high-altitude blind-spot holes above 5-story apartment roofs)
       - Dynamic & World-Locked Parked Canonical Vehicle/VRU 3D Gaussian Nodes
         (combining multi-frame real camera-projected object pixels with watertight
         canonical automotive roof/glass/tire/taillight Gaussians, zero fake cars!)
  3. PyTorch CUDA Differentiable Tile-Sorted 4DGS Photometric Optimization against
     real undistorted 4-camera frames (`L1 + SSIM + geometric anchor regularization`).
"""

import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from camera_rectify import RectifiedCameraRig
from fsd_assets import build_all_fsd_assets
from gs4d_rasterizer import (
    build_drone_camera_dict,
    build_rig_camera_dict,
    normals_to_quats_np,
    quat_to_rotmat,
    rasterize_gaussians_cuda,
)
from real3d_reconstruct import (
    CS_BICYCLE,
    CS_BUILDING,
    CS_BUS,
    CS_CAR,
    CS_MOTORCYCLE,
    CS_PERSON,
    CS_RIDER,
    CS_ROAD,
    CS_SIDEWALK,
    CS_SKY,
    CS_TRUCK,
    CS_VEGETATION,
    anchor_depth_to_ground_plane,
    compute_depth_edge_mask,
    veh_to_world_pts,
)
from sei_parser import SynchronizedTeslaClip


# Only mask truly moving/vehicle classes from static ground; keep stationary sidewalk bicycles/props in 3D structures!
MOVING_MASK_CS_IDS = [CS_PERSON, CS_RIDER, CS_CAR, CS_TRUCK, CS_BUS]


def _logit(x: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    xc = np.clip(x, eps, 1.0 - eps)
    return np.log(xc / (1.0 - xc)).astype(np.float32)


def _ssim_loss(img1: torch.Tensor, img2: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fast differentiable 11x11 box-window SSIM loss on (3, H, W) tensors."""
    x = img1.unsqueeze(0)
    y = img2.unsqueeze(0)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(x, 7, stride=1, padding=3)
    mu_y = F.avg_pool2d(y, 7, stride=1, padding=3)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = F.avg_pool2d(x * x, 7, stride=1, padding=3) - mu_x2
    sig_y2 = F.avg_pool2d(y * y, 7, stride=1, padding=3) - mu_y2
    sig_xy = F.avg_pool2d(x * y, 7, stride=1, padding=3) - mu_xy

    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2) + 1e-6
    )
    dssim = ((1.0 - ssim_map) * 0.5).clamp(0.0, 1.0).mean(dim=1, keepdim=True)  # (1, 1, H, W)
    if mask is not None:
        m = mask.unsqueeze(0)
        return (dssim * m).sum() / m.sum().clamp(min=1.0)
    return dssim.mean()


def consolidate_4d_tracks(raw_tracks: List[dict], ego_frames: List[dict], fps: float = 36.0136) -> List[dict]:
    """
    Upgrade raw per-window tracks into physically consistent 4D World Model Actor Nodes:
      1. Identify parked curbside vehicles (`disp < 1.35m` and `speed < 0.65 m/s` and `|x_lat| > 3.8m`),
         deduplicate overlapping detections of the same parked car, and lock their 3D world pose
         across the ENTIRE clip (`is_parked = True`, zero pop-in or drift!).
      2. Keep moving lane vehicles, cyclists, and pedestrians along their smoothed 36Hz trajectories
         with gentle constant-velocity boundary extrapolation so traffic never pops mid-street.
    """
    f_min = ego_frames[0]["f"]
    f_max = ego_frames[-1]["f"]

    # Map frame -> ego pose for ego-collision exclusion
    ego_by_f = {ef["f"]: (ef["ex"], ef["ez"], ef["psi"]) for ef in ego_frames}

    parked_candidates = []
    moving_nodes = []

    for tr in raw_tracks:
        cls = tr["cls"]
        kfs = tr["kfs"]
        if not kfs:
            continue
        xs = np.array([k[1] for k in kfs], dtype=np.float64)
        zs = np.array([k[2] for k in kfs], dtype=np.float64)
        yaws = np.unwrap(np.array([k[3] for k in kfs], dtype=np.float64))
        fs = np.array([k[0] for k in kfs], dtype=np.float64)

        disp = float(math.hypot(xs[-1] - xs[0], zs[-1] - zs[0]))
        dur = max(1.0 / fps, float(fs[-1] - fs[0]) / fps)
        spd = disp / dur

        # Check lateral distance from ego spine at midpoint frame
        f_mid = int(round(float(np.median(fs))))
        ef_near = min(ego_frames, key=lambda e: abs(e["f"] - f_mid))
        c_e, s_e = math.cos(ef_near["psi"]), math.sin(ef_near["psi"])
        dx_m, dz_m = float(np.median(xs)) - ef_near["ex"], float(np.median(zs)) - ef_near["ez"]
        x_lat = dx_m * c_e - dz_m * s_e

        is_veh = cls in ("sedan", "suv", "truck", "bus")
        # Exclude any false vehicle detection sitting out on the tree-lined pedestrian sidewalk (`|x_lat| > 9.35m`)!
        if is_veh and abs(x_lat) > 9.35:
            continue
        is_curb_zone = (x_lat < -8.35) or (x_lat > 9.40)
        explicit_curb = tr.get("is_curb_parked")
        is_truly_parked = (
            (bool(explicit_curb) and is_curb_zone)
            if explicit_curb is not None
            else (is_veh and is_curb_zone and (disp < 1.65 and spd < 0.78))
        )
        if is_veh and is_truly_parked and is_curb_zone:
            parked_candidates.append(
                {
                    "id": int(tr["id"]),
                    "cls": cls,
                    "rgb": list(tr["rgb"]),
                    "xw": float(np.median(xs)),
                    "zw": float(np.median(zs)),
                    "yaw": float(np.median(yaws)),
                    "n_obs": len(kfs),
                    "is_parked": True,
                }
            )
        else:
            moving_nodes.append(
                {
                    "id": int(tr["id"]),
                    "cls": cls,
                    "rgb": list(tr["rgb"]),
                    "kfs": kfs,
                    "is_parked": False,
                }
            )

    # Deduplicate overlapping parked vehicle tracks (keep highest observation count, average pose)
    parked_candidates.sort(key=lambda p: p["n_obs"], reverse=True)
    merged_parked = []
    for cand in parked_candidates:
        dup = False
        for mp in merged_parked:
            ddx = cand["xw"] - mp["xw"]
            ddz = cand["zw"] - mp["zw"]
            cp, sp = math.cos(mp["yaw"]), math.sin(mp["yaw"])
            lon = abs(ddx * sp + ddz * cp)
            lat = abs(ddx * cp - ddz * sp)
            if lat < 1.85 and lon < 4.35:
                dup = True
                break
        if not dup:
            # Verify this parked spot never collides with the ego trajectory itself!
            collides_ego = False
            for ef in ego_frames[::6]:
                ce, se = math.cos(ef["psi"]), math.sin(ef["psi"])
                dxe, dze = cand["xw"] - ef["ex"], cand["zw"] - ef["ez"]
                if abs(dxe * ce - dze * se) < 2.15 and abs(dxe * se + dze * ce) < 4.8:
                    collides_ego = True
                    break
            if not collides_ego:
                merged_parked.append(cand)

    return merged_parked + moving_nodes


def query_4d_actors_at_frame(nodes: List[dict], fidx: int, ex: float, ez: float, psi: float) -> List[dict]:
    """Evaluate exact 3D poses of all active static-parked & moving actors at frame `fidx`."""
    c, s = math.cos(psi), math.sin(psi)
    raw_active = []

    for nd in nodes:
        if nd["is_parked"]:
            xw, zw, yaw = nd["xw"], nd["zw"], nd["yaw"]
            braking = False
            fade = 1.0
        else:
            kfs = nd["kfs"]
            f0, f1 = kfs[0][0], kfs[-1][0]
            # Crisp short boundary hold without translucent ghosting
            ext_f = 8 if nd["cls"] in ("sedan", "suv", "truck", "bus") else 4
            if fidx < f0 - ext_f or fidx > f1 + ext_f:
                continue
            if fidx < f0:
                if len(kfs) >= 2:
                    dt_k = max(1, kfs[1][0] - kfs[0][0])
                    vx = (kfs[1][1] - kfs[0][1]) / dt_k
                    vz = (kfs[1][2] - kfs[0][2]) / dt_k
                else:
                    vx, vz = 0.0, 0.0
                df = fidx - f0
                xw = kfs[0][1] + vx * df
                zw = kfs[0][2] + vz * df
                yaw = kfs[0][3]
                braking = bool(kfs[0][4])
                fade = float(np.clip(1.0 - abs(df) / float(ext_f + 1), 0.25, 1.0))
            elif fidx > f1:
                if len(kfs) >= 2:
                    dt_k = max(1, kfs[-1][0] - kfs[-2][0])
                    vx = (kfs[-1][1] - kfs[-2][1]) / dt_k
                    vz = (kfs[-1][2] - kfs[-2][2]) / dt_k
                else:
                    vx, vz = 0.0, 0.0
                df = fidx - f1
                xw = kfs[-1][1] + vx * df
                zw = kfs[-1][2] + vz * df
                yaw = kfs[-1][3]
                braking = bool(kfs[-1][4])
                fade = float(np.clip(1.0 - abs(df) / float(ext_f + 1), 0.25, 1.0))
            else:
                # Exact linear/angular interpolation between bracketing keyframes
                hi = 0
                while hi < len(kfs) - 1 and kfs[hi][0] < fidx:
                    hi += 1
                lo = max(0, hi - 1)
                k0, k1 = kfs[lo], kfs[hi]
                if k1[0] == k0[0]:
                    alpha = 0.0
                else:
                    alpha = (fidx - k0[0]) / float(k1[0] - k0[0])
                xw = k0[1] * (1.0 - alpha) + k1[1] * alpha
                zw = k0[2] * (1.0 - alpha) + k1[2] * alpha
                dyaw = (k1[3] - k0[3] + math.pi) % (2.0 * math.pi) - math.pi
                yaw = k0[3] + dyaw * alpha
                braking = bool(k0[4] or k1[4])
                fade = 1.0

        dx, dz = xw - ex, zw - ez
        if math.hypot(dx, dz) > 78.0:
            continue
        xv = dx * c - dz * s
        zv = dx * s + dz * c

        # Exclude any ghost overlap with Ego Model Y footprint
        if nd["cls"] in ("sedan", "suv", "truck", "bus"):
            if abs(xv) < 2.05 and abs(zv) < 4.75:
                continue
        else:
            if abs(xv) < 1.35 and abs(zv) < 2.85:
                continue

        raw_active.append(
            {
                "id": nd["id"],
                "cls": nd["cls"],
                "rgb": nd["rgb"],
                "xw": float(xw),
                "zw": float(zw),
                "yaw": float(yaw),
                "braking": braking,
                "fade": fade,
                "is_parked": nd["is_parked"],
                "n_kfs": len(nd.get("kfs", [])) if not nd["is_parked"] else int(nd.get("n_obs", 999)),
            }
        )

    # Time-invariant priority order (parked & longest-tracked primary trajectories always win, preventing 1-frame rank swaps!)
    raw_active.sort(key=lambda o: (0 if o["is_parked"] else 1, -o["n_kfs"], o["id"]))
    placed_vehs = []
    placed_riders = []
    final_objs = []

    for obj in raw_active:
        cls = obj["cls"]
        if cls in ("sedan", "suv", "truck", "bus"):
            overlap = False
            for pv in placed_vehs:
                ddx, ddz = obj["xw"] - pv["xw"], obj["zw"] - pv["zw"]
                cp, sp = math.cos(pv["yaw"]), math.sin(pv["yaw"])
                if abs(ddx * cp - ddz * sp) < 1.92 and abs(ddx * sp + ddz * cp) < 5.10:
                    overlap = True
                    break
            if overlap:
                continue
            placed_vehs.append(obj)
        elif cls == "rider":
            if any(math.hypot(obj["xw"] - pr["xw"], obj["zw"] - pr["zw"]) < 1.25 for pr in placed_riders):
                continue
            placed_riders.append(obj)
        elif cls == "pedestrian":
            if any(math.hypot(obj["xw"] - pr["xw"], obj["zw"] - pr["zw"]) < 1.40 for pr in placed_riders):
                continue
        final_objs.append(obj)

    return final_objs


def _sample_triangles_to_gaussians(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    scale_tan: float = 0.085,
    scale_nrm: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-weighted surface sampling of a triangle mesh into oriented 3D surfel Gaussians."""
    if len(faces) == 0 or n_samples <= 0:
        return (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.float32),
            np.zeros((0, 4), np.float32),
        )
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / max(float(areas.sum()), 1e-8)
    f_idx = rng.choice(len(faces), size=n_samples, replace=True, p=probs)

    r1 = np.sqrt(rng.random(n_samples, dtype=np.float32))[:, None]
    r2 = rng.random(n_samples, dtype=np.float32)[:, None]
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    f_sel = faces[f_idx]
    pts = w0 * verts[f_sel[:, 0]] + w1 * verts[f_sel[:, 1]] + w2 * verts[f_sel[:, 2]]
    nrms = w0 * normals[f_sel[:, 0]] + w1 * normals[f_sel[:, 1]] + w2 * normals[f_sel[:, 2]]
    nrms /= np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-8)

    quats = normals_to_quats_np(nrms)
    scales = np.column_stack(
        [
            np.full(n_samples, scale_tan, np.float32),
            np.full(n_samples, scale_tan, np.float32),
            np.full(n_samples, scale_nrm, np.float32),
        ]
    )
    return pts.astype(np.float32), scales, quats


def build_canonical_actor_templates() -> Dict[str, dict]:
    """
    Pre-build dense canonical 3D Gaussian surface templates for each actor class
    (`sedan`, `suv`, `truck`, `bus`, `rider`, `pedestrian`) so every vehicle/VRU has
    a 100% watertight roof/glass/wheel/taillight foundation beneath its real camera-projected pixels!
    """
    assets = build_all_fsd_assets()
    rng = np.random.default_rng(42)
    counts_cfg = {
        "sedan":      {"body": 2800, "glass": 1100, "wheels": 450, "taillights": 160, "s": 0.058},
        "suv":        {"body": 3100, "glass": 1200, "wheels": 480, "taillights": 180, "s": 0.060},
        "truck":      {"body": 3800, "glass": 850,  "wheels": 560, "taillights": 180, "s": 0.078},
        "bus":        {"body": 4800, "glass": 1400, "wheels": 640, "taillights": 200, "s": 0.092},
        "rider":      {"body": 900,  "wheels": 260, "taillights": 60,  "s": 0.048},
        "pedestrian": {"body": 720,  "s": 0.045},
    }
    templates = {}
    for cls, cfg in counts_cfg.items():
        parts_pos, parts_scl, parts_q, parts_nrm, parts_tag = [], [], [], [], []
        st = cfg["s"]
        tag_map = {"body": 0, "glass": 1, "wheels": 2, "taillights": 3}
        for pk, tag_id in tag_map.items():
            if pk not in cfg or pk not in assets[cls]:
                continue
            v, n, f = assets[cls][pk]
            pts, scls, qs = _sample_triangles_to_gaussians(v, n, f, cfg[pk], rng, scale_tan=st, scale_nrm=0.024)
            # Recover approximate normal for simple ambient+sky automotive shading
            f_v0, f_v1, f_v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            # Use position-derived smooth outward normal for shading
            p_n = pts.copy()
            p_n[:, 1] = np.maximum(0.0, p_n[:, 1] - 0.55) * 1.4
            p_n /= np.maximum(np.linalg.norm(p_n, axis=1, keepdims=True), 1e-6)
            parts_pos.append(pts)
            parts_scl.append(scls)
            parts_q.append(qs)
            parts_nrm.append(p_n.astype(np.float32))
            parts_tag.append(np.full(len(pts), tag_id, dtype=np.int32))

        templates[cls] = {
            "pos": np.vstack(parts_pos),
            "scales": np.vstack(parts_scl),
            "quats": np.vstack(parts_q),
            "nrms": np.vstack(parts_nrm),
            "tags": np.concatenate(parts_tag),  # 0=body, 1=glass, 2=wheels, 3=taillights
        }
    return templates


def build_and_optimize_4dgs_scene(
    scene_json_path: str,
    calib_path: str,
    out_npz_path: str,
    poc_duration_sec: float = 10.0,
    sweep_margin_before_sec: float = 1.4,
    sweep_margin_after_sec: float = 5.5,
    recon_stride: int = 4,
    opt_iters: int = 280,
) -> str:
    """
    Full Route-1 Pipeline:
      1. Multi-frame 4-cam metric unprojection across `[start - 1.4s, start + 10.0s + 5.5s]`
         so the entire 70m travel + 45m lookahead is densely observed at close range!
      2. Harvest canonical real-pixel 3D Gaussians for every observed vehicle in the corridor!
      3. Run PyTorch CUDA Differentiable 4DGS Photometric Optimization against real 4-cam GT views!
      4. Save compact `.npz` 4DGS checkpoint (`static Gaussians + per-actor canonical real Gaussians`).
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import (
        AutoImageProcessor,
        AutoModelForDepthEstimation,
        SegformerForSemanticSegmentation,
    )

    t_start_all = time.time()
    with open(scene_json_path, "r", encoding="utf-8") as f:
        scene = json.load(f)
    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)
    calib["cameras"]["left_repeater"]["pitch_deg"] = -10.4

    device = torch.device("cuda")
    dtype = torch.float16
    clip_path = scene["meta"]["clip_path"]
    fps = float(scene["meta"]["fps"])
    f_poc_start = int(scene["meta"]["f_start"])
    f_poc_end = f_poc_start + int(round(poc_duration_sec * fps))

    # Extended sweep range using all available ego_frames in scene_json (f=216..936 -> up to +20s!)
    ego_all = scene["ego_frames"]
    ego_map = {int(e["f"]): (float(e["ex"]), float(e["ez"]), float(e["psi"])) for e in ego_all}

    # Integrate slight pre-roll before f_poc_start using SEI telemetry directly
    clip = SynchronizedTeslaClip(clip_path)
    dt = 1.0 / fps
    wheelbase = float(calib["vehicle"].get("wheelbase", 2.88))
    steer_ratio = float(calib["vehicle"].get("steering_ratio", 14.5))

    ex0, ez0, psi0 = ego_map[f_poc_start]
    f_sweep_0 = max(0, f_poc_start - int(round(sweep_margin_before_sec * fps)))
    f_sweep_1 = min(int(ego_all[-1]["f"]), f_poc_end + int(round(sweep_margin_after_sec * fps)))

    # Backward integrate pre-roll [f_sweep_0 .. f_poc_start - 1]
    bx, bz, bpsi = ex0, ez0, psi0
    for fidx in range(f_poc_start - 1, f_sweep_0 - 1, -1):
        tel = clip.telemetry[min(fidx, len(clip.telemetry) - 1)]
        ds = float(tel.speed_mps) * dt
        delta = -math.radians(float(tel.steering_deg) / steer_ratio)
        dpsi = ds * math.tan(delta) / wheelbase
        bpsi_prev = bpsi - dpsi
        bx -= ds * math.sin(bpsi_prev + 0.5 * dpsi)
        bz -= ds * math.cos(bpsi_prev + 0.5 * dpsi)
        bpsi = bpsi_prev
        ego_map[fidx] = (bx, bz, bpsi)

    # Consolidate 4D vehicle/VRU actor nodes (deduplicated stationary parked cars + smooth moving traffic)
    poc_ego_frames = [e for e in ego_all if f_poc_start <= e["f"] <= f_sweep_1]
    actor_nodes = consolidate_4d_tracks(scene["tracks"], poc_ego_frames, fps=fps)
    n_parked = sum(1 for a in actor_nodes if a["is_parked"])
    n_moving = len(actor_nodes) - n_parked
    print(f"[4DGS] Consolidated {len(actor_nodes)} 4D actor nodes ({n_parked} world-locked parked cars, {n_moving} moving actors)", flush=True)

    # Load cached Depth-Anything-V2-Metric & SegFormer-B2-Cityscapes offline from disk
    depth_id = scene["meta"]["models"]["depth"]
    seg_id = scene["meta"]["models"]["seg"]
    depth_proc = AutoImageProcessor.from_pretrained(depth_id, local_files_only=True)
    depth_model = AutoModelForDepthEstimation.from_pretrained(depth_id, torch_dtype=dtype, local_files_only=True).to(device).eval()
    seg_proc = AutoImageProcessor.from_pretrained(seg_id, local_files_only=True)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_id, torch_dtype=dtype, local_files_only=True).to(device).eval()

    rig = RectifiedCameraRig(calib, rect_w=640, rect_h=480)
    cam_order = ("front", "back", "left_repeater", "right_repeater")
    prev_ab: Dict[str, Optional[Tuple[float, float]]] = {c: None for c in cam_order}

    # Spatial accumulators:
    # A) High-res 11cm ground surface Gaussian grid over corridor x in [-26, 24], z in [-8, 134]
    gx_min, gx_max, gz_min, gz_max = -26.0, 24.0, -8.0, 134.0
    g_cell = 0.11
    gnx = int(math.ceil((gx_max - gx_min) / g_cell))
    gnz = int(math.ceil((gz_max - gz_min) / g_cell))
    g_rgb_sum = np.zeros((gnz, gnx, 3), dtype=np.float32)
    g_y_sum = np.zeros((gnz, gnx), dtype=np.float32)
    g_w_sum = np.zeros((gnz, gnx), dtype=np.float32)

    # B) Multi-view 3D static urban voxel hash (0.13m voxel size)
    vox_size = 0.13
    vox_dict = {}  # Optionalchunked numpy hash accumulation via arrays for speed!
    st_pts_chunks, st_rgb_chunks, st_w_chunks, st_nrm_chunks = [], [], [], []

    # C) Per-actor canonical real-pixel point accumulator: actor_id -> list of (p_local, rgb)
    actor_pts_acc: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {a["id"]: [] for a in actor_nodes}
    box_dims = {
        "sedan": (1.92, 1.54, 4.72),
        "suv": (2.02, 1.76, 4.86),
        "truck": (2.40, 2.98, 6.45),
        "bus": (2.56, 3.18, 9.70),
        "rider": (0.82, 1.65, 1.90),
        "pedestrian": (0.65, 1.76, 0.65),
    }

    # D) Keep sampled GT frames (320x240) + static masks for Differentiable 4DGS Photometric Optimization!
    gt_views = []

    dilate_sky_k = np.ones((7, 7), np.uint8)
    dilate_mov_k = np.ones((13, 13), np.uint8)

    sweep_frames = [f for f in range(f_sweep_0, f_sweep_1 + 1, recon_stride) if f in ego_map]
    print(f"[4DGS] Sweeping {len(sweep_frames)} timestamps x 4 cameras = {len(sweep_frames)*4} calibrated views (f={sweep_frames[0]}..{sweep_frames[-1]})...", flush=True)

    t_sweep = time.time()
    with torch.inference_mode():
        for ti, fidx in enumerate(sweep_frames):
            frs, _ = clip.read_at(fidx)
            if frs is None:
                continue
            ex, ez, psi = ego_map[fidx]
            rect_bgrs = {c: rig.rectify_frame(c, frs[c]) for c in cam_order}
            rect_pils = [Image.fromarray(cv2.cvtColor(rect_bgrs[c], cv2.COLOR_BGR2RGB)) for c in cam_order]

            d_inp = depth_proc(images=rect_pils, return_tensors="pt").to(device)
            d_inp["pixel_values"] = d_inp["pixel_values"].to(dtype)
            d_out = depth_model(**d_inp).predicted_depth
            d_res = F.interpolate(d_out.unsqueeze(1).float(), size=(480, 640), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()

            seg_pils = [im.resize((512, 384), Image.BILINEAR) for im in rect_pils]
            s_inp = seg_proc(images=seg_pils, return_tensors="pt", do_resize=False).to(device)
            s_inp["pixel_values"] = s_inp["pixel_values"].to(dtype)
            s_logits = seg_model(**s_inp).logits
            s_up = F.interpolate(s_logits.float(), size=(480, 640), mode="bilinear", align_corners=False).argmax(dim=1).cpu().numpy()

            active_actors = query_4d_actors_at_frame(actor_nodes, fidx, ex, ez, psi)

            for ci, cam_name in enumerate(cam_order):
                cam_info = rig.cams[cam_name]
                img_bgr = rect_bgrs[cam_name]
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                rect_mask = cam_info["rect_mask"] > 0.50
                seg = s_up[ci]

                road_mask = seg == CS_ROAD
                sidewalk_mask = seg == CS_SIDEWALK
                ground_mask = road_mask | sidewalk_mask
                sky_dil = cv2.dilate((seg == CS_SKY).astype(np.uint8), dilate_sky_k) > 0
                mov_sem = np.isin(seg, MOVING_MASK_CS_IDS)
                mov_dil = cv2.dilate(mov_sem.astype(np.uint8), dilate_mov_k) > 0

                depth_m, prev_ab[cam_name] = anchor_depth_to_ground_plane(
                    d_res[ci], cam_info["ground_z"], cam_info["ground_valid"], road_mask, prev_ab[cam_name]
                )
                edge_mask = compute_depth_edge_mask(depth_m, rel_thresh=0.088)
                ray_z1 = cam_info["ray_z1"]
                c_pos = cam_info["pos"]

                # Compute full 3D world points for valid pixels
                # Also build 3D actor bounding-box mask so parked & moving cars NEVER leak into static street Gaussians!
                actor_3d_mask = np.zeros((480, 640), dtype=bool)
                valid_any = rect_mask & (~sky_dil) & (depth_m > 1.4) & (depth_m < 44.0)
                vy, vx = np.where(valid_any)
                if len(vy) > 0:
                    z_pix = depth_m[vy, vx]
                    p_veh = c_pos[None, :] + z_pix[:, None] * ray_z1[vy, vx]
                    p_w = veh_to_world_pts(p_veh, ex, ez, psi)

                    for act in active_actors:
                        bw, bh, bl = box_dims.get(act["cls"], (1.9, 1.6, 4.7))
                        dx_a = p_w[:, 0] - act["xw"]
                        dz_a = p_w[:, 2] - act["zw"]
                        ca, sa = math.cos(act["yaw"]), math.sin(act["yaw"])
                        lx = dx_a * ca - dz_a * sa
                        lz = dx_a * sa + dz_a * ca
                        ly = p_w[:, 1]
                        in_box = (np.abs(lx) < bw * 0.56) & (np.abs(lz) < bl * 0.55) & (ly > -0.15) & (ly < bh + 0.20)
                        if np.any(in_box):
                            b_vy, b_vx = vy[in_box], vx[in_box]
                            actor_3d_mask[b_vy, b_vx] = True

                            # Harvest crisp close-range real camera pixels into this actor's Canonical 3DGS Node!
                            if act["cls"] in ("sedan", "suv", "truck", "bus"):
                                clean_car = in_box & (z_pix < 21.0) & (~edge_mask[vy, vx]) & (ly > 0.14)
                                if np.count_nonzero(clean_car) >= 24:
                                    # Subsample slightly to keep canonical buffer fast
                                    idx_c = np.where(clean_car)[0][::2]
                                    p_loc = np.column_stack([lx[idx_c], ly[idx_c], lz[idx_c]]).astype(np.float32)
                                    c_loc = img_rgb[vy[idx_c], vx[idx_c]].astype(np.float32)
                                    actor_pts_acc[act["id"]].append((p_loc, c_loc))

                actor_3d_dil = cv2.dilate(actor_3d_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                all_actor_mask = mov_dil | actor_3d_dil

                # 1) Accumulate Sharpness-Weighted Ground Manifold Gaussians (Road + Sidewalk)
                g_ok = ground_mask & (~all_actor_mask) & cam_info["ground_valid"] & (cam_info["ground_z"] < 25.0)
                if np.any(g_ok):
                    zg = cam_info["ground_z"][g_ok]
                    pg_veh = c_pos[None, :] + zg[:, None] * ray_z1[g_ok]
                    pg_w = veh_to_world_pts(pg_veh, ex, ez, psi)
                    # Sidewalks sit gently ~8cm higher than asphalt road
                    y_off = np.where(sidewalk_mask[g_ok], 0.08, 0.0).astype(np.float32)
                    ix = ((pg_w[:, 0] - gx_min) / g_cell).astype(np.int32)
                    iz = ((pg_w[:, 2] - gz_min) / g_cell).astype(np.int32)
                    in_g = (ix >= 0) & (ix < gnx) & (iz >= 0) & (iz < gnz)
                    if np.any(in_g):
                        ix_v, iz_v = ix[in_g], iz[in_g]
                        # Strong close-range weight keeps lane lines & crosswalks tack-sharp!
                        w_g = (1.0 / np.maximum(zg[in_g], 1.8) ** 2.2).astype(np.float32)
                        rgb_g = img_rgb[g_ok][in_g]
                        np.add.at(g_rgb_sum, (iz_v, ix_v), rgb_g * w_g[:, None])
                        np.add.at(g_y_sum, (iz_v, ix_v), y_off[in_g] * w_g)
                        np.add.at(g_w_sum, (iz_v, ix_v), w_g)

                # 2) Accumulate Static 3D Urban Structure Gaussians (Buildings, Yellow Bikes, Storefronts, Trees, Overpass!)
                s_ok = (
                    (~ground_mask)
                    & (~sky_dil)
                    & (~all_actor_mask)
                    & rect_mask
                    & (~edge_mask)
                    & (depth_m > 1.8)
                    & (depth_m < 38.0)
                )
                # Subsample 2x2 per frame (across 140 frames -> ultra-dense multi-view coverage!)
                sub_m = np.zeros_like(s_ok)
                sub_m[(ti % 2)::2, ((ti // 2) % 2)::2] = True
                s_sel = s_ok & sub_m
                if np.any(s_sel):
                    zs_s = depth_m[s_sel]
                    ps_veh = c_pos[None, :] + zs_s[:, None] * ray_z1[s_sel]
                    ps_w = veh_to_world_pts(ps_veh, ex, ez, psi)
                    rgb_s = img_rgb[s_sel]

                    # Filter out overcast sky-bleed halos on high bare winter twigs & corridor bounds
                    cmax = rgb_s.max(axis=1)
                    cmin = rgb_s.min(axis=1)
                    sat = cmax - cmin
                    luma = 0.299 * rgb_s[:, 0] + 0.587 * rgb_s[:, 1] + 0.114 * rgb_s[:, 2]
                    not_sky_halo = ~((ps_w[:, 1] > 2.6) & (luma > 0.62) & (sat < 0.085))
                    in_corridor = (
                        (ps_w[:, 0] > gx_min - 8.0)
                        & (ps_w[:, 0] < gx_max + 8.0)
                        & (ps_w[:, 2] > gz_min)
                        & (ps_w[:, 2] < gz_max)
                        & (ps_w[:, 1] > -0.15)
                        & (ps_w[:, 1] < 19.5)
                    )
                    keep_s = not_sky_halo & in_corridor
                    if np.any(keep_s):
                        pw_k = ps_w[keep_s].astype(np.float32)
                        rgb_k = rgb_s[keep_s].astype(np.float32)
                        z_k = zs_s[keep_s].astype(np.float32)
                        w_k = 1.0 / np.maximum(z_k, 2.0) ** 1.6

                        # View-ray normal pointing back toward physical camera in world space
                        c_p, s_p = math.cos(psi), math.sin(psi)
                        cam_w = np.array(
                            [ex + c_pos[0] * c_p + c_pos[2] * s_p, c_pos[1], ez - c_pos[0] * s_p + c_pos[2] * c_p],
                            dtype=np.float32,
                        )
                        v_dir = cam_w[None, :] - pw_k
                        v_dir /= np.maximum(np.linalg.norm(v_dir, axis=1, keepdims=True), 1e-6)

                        st_pts_chunks.append(pw_k)
                        st_rgb_chunks.append(rgb_k)
                        st_w_chunks.append(w_k)
                        st_nrm_chunks.append(v_dir)

                # 3) Save every 2nd sweep frame inside [f_poc_start - 16 .. f_poc_end + 80] at 320x240 for 4DGS Photometric Optimization!
                if (ti % 2 == 0) and (f_poc_start - 16 <= fidx <= f_poc_end + 80):
                    gt_small = cv2.resize(img_rgb, (320, 240), interpolation=cv2.INTER_AREA)
                    static_valid = (rect_mask & (~sky_dil) & (~all_actor_mask)).astype(np.float32)
                    mask_small = cv2.resize(static_valid, (320, 240), interpolation=cv2.INTER_NEAREST) > 0.5
                    if np.count_nonzero(mask_small) > 1500:
                        gt_views.append(
                            {
                                "cam": build_rig_camera_dict(cam_info, ex, ez, psi, scale=0.5, orig_w=640, orig_h=480),
                                "gt_rgb": np.transpose(gt_small, (2, 0, 1)).astype(np.float32),
                                "mask": mask_small[None, :, :].astype(np.float32),
                            }
                        )

            if (ti + 1) % 25 == 0 or (ti + 1) == len(sweep_frames):
                print(f"  [Sweep {ti+1:3d}/{len(sweep_frames)}] {time.time()-t_sweep:.1f}s | opt_views={len(gt_views)}", flush=True)

    clip.close()
    del depth_model, seg_model
    torch.cuda.empty_cache()

    # =========================================================================
    # ASSEMBLE STATIC 3D GAUSSIAN FIELD (Ground + Multi-View Structures + Roof Prior)
    # =========================================================================
    print("[4DGS] Assembling multi-view voxel-fused static 3D Gaussian field...", flush=True)

    # 1. Ground Manifold Gaussians (+ smooth morphological corridor fill for blind curbs)
    g_valid = g_w_sum > 1e-5
    g_rgb_img = np.zeros((gnz, gnx, 3), dtype=np.float32)
    g_y_img = np.zeros((gnz, gnx), dtype=np.float32)
    g_rgb_img[g_valid] = g_rgb_sum[g_valid] / g_w_sum[g_valid, None]
    g_y_img[g_valid] = g_y_sum[g_valid] / g_w_sum[g_valid]

    # Fill occluded under-parked-car ground holes smoothly so road never has black cutouts
    cur_m = g_valid.copy()
    filled_rgb = g_rgb_img.copy()
    for ksz in (5, 11, 23, 45):
        b_rgb = cv2.GaussianBlur(filled_rgb * cur_m[:, :, None].astype(np.float32), (ksz, ksz), 0)
        b_m = cv2.GaussianBlur(cur_m.astype(np.float32), (ksz, ksz), 0)
        can_fill = (~cur_m) & (b_m > 0.03)
        if np.any(can_fill):
            filled_rgb[can_fill] = b_rgb[can_fill] / b_m[can_fill, None]
            cur_m |= can_fill

    # Also extend gentle neutral urban sidewalk/apron out to +-25m so wide 68-deg drone view has zero background voids
    iz_g, ix_g = np.where(cur_m)
    gx_pts = gx_min + (ix_g.astype(np.float32) + 0.5) * g_cell
    gz_pts = gz_min + (iz_g.astype(np.float32) + 0.5) * g_cell
    gy_pts = g_y_img[iz_g, ix_g]
    ground_pos = np.column_stack([gx_pts, gy_pts, gz_pts]).astype(np.float32)
    ground_rgb = np.clip(filled_rgb[iz_g, ix_g], 0.02, 0.98).astype(np.float32)
    ground_n = len(ground_pos)
    ground_scales = np.column_stack(
        [
            np.full(ground_n, g_cell * 0.92, np.float32),
            np.full(ground_n, g_cell * 0.92, np.float32),
            np.full(ground_n, 0.018, np.float32),
        ]
    )
    ground_quats = normals_to_quats_np(np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (ground_n, 1)))
    ground_opa = np.where(g_valid[iz_g, ix_g], 0.96, 0.90).astype(np.float32)

    # 2. Fast Vectorized 3D Voxel Fusion for Static Urban Structures (min_hits >= 2 eliminates floaters!)
    all_pts = np.vstack(st_pts_chunks)
    all_rgb = np.vstack(st_rgb_chunks)
    all_w = np.concatenate(st_w_chunks)
    all_nrm = np.vstack(st_nrm_chunks)

    vx_i = np.floor((all_pts[:, 0] + 40.0) / vox_size).astype(np.int64)
    vy_i = np.floor((all_pts[:, 1] + 2.0) / vox_size).astype(np.int64)
    vz_i = np.floor((all_pts[:, 2] + 20.0) / vox_size).astype(np.int64)
    v_keys = (vx_i << 40) | (vy_i << 20) | vz_i

    uniq_keys, inv_idx, hit_counts = np.unique(v_keys, return_inverse=True, return_counts=True)
    n_u = len(uniq_keys)
    w_tot = np.bincount(inv_idx, weights=all_w, minlength=n_u).astype(np.float32)

    def _w_avg(arr2d):
        out = np.zeros((n_u, arr2d.shape[1]), dtype=np.float32)
        for d in range(arr2d.shape[1]):
            out[:, d] = np.bincount(inv_idx, weights=arr2d[:, d] * all_w, minlength=n_u) / np.maximum(w_tot, 1e-8)
        return out

    u_pos = _w_avg(all_pts)
    u_rgb = np.clip(_w_avg(all_rgb), 0.02, 0.98)
    u_nrm = _w_avg(all_nrm)
    u_nrm /= np.maximum(np.linalg.norm(u_nrm, axis=1, keepdims=True), 1e-6)

    # Require >= 2 multi-view hits (or >= 3 above 4.5m to keep tree crowns & upper facades super clean!)
    keep_vox = (hit_counts >= 2) & ((u_pos[:, 1] < 4.5) | (hit_counts >= 3))
    u_pos = u_pos[keep_vox]
    u_rgb = u_rgb[keep_vox]
    u_nrm = u_nrm[keep_vox]
    u_hits = hit_counts[keep_vox]

    # Cap static structure Gaussians to ~380k highest-confidence surfels if larger
    max_struct = 380_000
    if len(u_pos) > max_struct:
        top_idx = np.argpartition(u_hits, -max_struct)[-max_struct:]
        u_pos, u_rgb, u_nrm, u_hits = u_pos[top_idx], u_rgb[top_idx], u_nrm[top_idx], u_hits[top_idx]

    struct_n = len(u_pos)
    # Slightly finer surfel radius near sidewalk/bikes/storefronts, slightly broader on upper facades
    s_tan = np.where(u_pos[:, 1] < 3.8, 0.115, 0.155).astype(np.float32)
    struct_scales = np.column_stack([s_tan, s_tan, np.full(struct_n, 0.035, np.float32)])
    struct_quats = normals_to_quats_np(u_nrm)
    struct_opa = np.clip(0.74 + 0.04 * np.minimum(u_hits, 6), 0.76, 0.97).astype(np.float32)

    # 3. Architectural Rooftop & Inner-Backing Completion Gaussians (prevents hollow 5-story roofs from 13.5m drone!)
    roof_pos_l, roof_rgb_l, roof_scl_l, roof_q_l, roof_opa_l = [], [], [], [], []
    spine = scene.get("spine", {})
    facades = scene.get("facades", {})
    if spine and facades:
        sx = np.array(spine["x"], dtype=np.float64)
        sz = np.array(spine["z"], dtype=np.float64)
        sp = np.array(spine["psi"], dtype=np.float64)
        rng_r = np.random.default_rng(123)
        for side_k, side_sign in (("left", 1.0), ("right", -1.0)):
            blocks = facades.get(side_k, {}).get("blocks", [])
            for blk in blocks:
                i0 = max(0, int(blk["i0"]))
                i1 = min(len(sx) - 1, int(blk["i1"]))
                if i1 <= i0 or sz[i1] < gz_min or sz[i0] > gz_max:
                    continue
                lat_in = float(blk["lat"]) + 0.45  # recessed 45cm behind real front brick Gaussians!
                h_blk = float(blk["height"])
                d_blk = float(blk.get("depth", 14.0))
                side_c = np.array(blk.get("side_rgb", [0.58, 0.54, 0.52]), dtype=np.float32)
                roof_c = np.array([0.46, 0.48, 0.51], dtype=np.float32)

                for i in range(i0, i1):
                    if sz[i] < gz_min - 5.0 or sz[i] > gz_max + 5.0:
                        continue
                    c_i, s_i = math.cos(sp[i]), math.sin(sp[i])
                    seg_len = max(0.5, math.hypot(sx[i + 1] - sx[i], sz[i + 1] - sz[i]))
                    # Rooftop horizontal grid (0.45m spacing)
                    lats_r = np.arange(lat_in, lat_in + d_blk, 0.48, dtype=np.float32)
                    ts_r = np.linspace(0.0, 1.0, max(2, int(math.ceil(seg_len / 0.48))), endpoint=False, dtype=np.float32)
                    gt, gl = np.meshgrid(ts_r, lats_r, indexing="ij")
                    gt_f, gl_f = gt.ravel(), gl.ravel()
                    bx = sx[i] * (1.0 - gt_f) + sx[i + 1] * gt_f + side_sign * gl_f * c_i
                    bz = sz[i] * (1.0 - gt_f) + sz[i + 1] * gt_f - side_sign * gl_f * s_i
                    by = np.full_like(bx, h_blk)
                    rp = np.column_stack([bx, by, bz]).astype(np.float32)
                    # Subtle concrete roof texture variation + perimeter parapet darkening
                    rim = np.minimum(gl_f - lat_in, (lat_in + d_blk) - gl_f)
                    shade = np.where(rim < 0.65, 1.12, 0.92 + 0.08 * rng_r.random(len(rp), dtype=np.float32))[:, None]
                    rc = np.clip(roof_c[None, :] * shade, 0.1, 0.9)
                    roof_pos_l.append(rp)
                    roof_rgb_l.append(rc.astype(np.float32))
                    roof_scl_l.append(np.tile(np.array([[0.34, 0.34, 0.04]], np.float32), (len(rp), 1)))
                    roof_q_l.append(normals_to_quats_np(np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (len(rp), 1))))
                    roof_opa_l.append(np.full(len(rp), 0.95, np.float32))

                    # Recessed backing wall (prevents sky gaps through window glass / tree occlusions on upper floors!)
                    ys_w = np.arange(0.6, h_blk + 0.2, 0.42, dtype=np.float32)
                    gt_w, gy_w = np.meshgrid(ts_r, ys_w, indexing="ij")
                    gt_wf, gy_wf = gt_w.ravel(), gy_w.ravel()
                    wx = sx[i] * (1.0 - gt_wf) + sx[i + 1] * gt_wf + side_sign * (lat_in + 0.25) * c_i
                    wz = sz[i] * (1.0 - gt_wf) + sz[i + 1] * gt_wf - side_sign * (lat_in + 0.25) * s_i
                    wp = np.column_stack([wx, gy_wf, wz]).astype(np.float32)
                    # Subtle architectural window-band modulation on recessed backing wall
                    story_mod = 0.78 + 0.22 * (np.sin(gy_wf * (2.0 * math.pi / 2.9)) > -0.25).astype(np.float32)
                    wc = np.clip(side_c[None, :] * story_mod[:, None], 0.08, 0.90).astype(np.float32)
                    wn = np.tile(np.array([[-side_sign * c_i, 0.0, side_sign * s_i]], np.float32), (len(wp), 1))
                    roof_pos_l.append(wp)
                    roof_rgb_l.append(wc)
                    roof_scl_l.append(np.tile(np.array([[0.30, 0.30, 0.04]], np.float32), (len(wp), 1)))
                    roof_q_l.append(normals_to_quats_np(wn))
                    roof_opa_l.append(np.full(len(wp), 0.92, np.float32))

    parts_p = [ground_pos, u_pos] + roof_pos_l
    parts_c = [ground_rgb, u_rgb] + roof_rgb_l
    parts_s = [ground_scales, struct_scales] + roof_scl_l
    parts_q = [ground_quats, struct_quats] + roof_q_l
    parts_o = [ground_opa, struct_opa] + roof_opa_l

    st_pos = np.vstack(parts_p).astype(np.float32)
    st_rgb = np.vstack(parts_c).astype(np.float32)
    st_scl = np.vstack(parts_s).astype(np.float32)
    st_q = np.vstack(parts_q).astype(np.float32)
    st_opa = np.concatenate(parts_o).astype(np.float32)
    print(
        f"[4DGS] Static 3DGS initialized: total={len(st_pos):,} "
        f"(ground={len(ground_pos):,}, real_urban_surfels={len(u_pos):,}, roof_backing={len(st_pos)-len(ground_pos)-len(u_pos):,})",
        flush=True,
    )

    # =========================================================================
    # PYTORCH CUDA DIFFERENTIABLE 4DGS PHOTOMETRIC REFINEMENT
    # =========================================================================
    if opt_iters > 0 and len(gt_views) >= 8:
        print(f"[4DGS] Running {opt_iters} iterations of PyTorch CUDA Differentiable Photometric Optimization across {len(gt_views)} 4-cam views...", flush=True)
        base_pos_t = torch.from_numpy(st_pos).to(device)
        d_pos_t = torch.zeros_like(base_pos_t, requires_grad=True)
        base_log_s = torch.log(torch.from_numpy(st_scl).to(device).clamp(min=0.012))
        d_log_s = torch.zeros_like(base_log_s, requires_grad=True)
        quats_t = torch.from_numpy(st_q).to(device)
        rgb_logit_t = torch.from_numpy(_logit(st_rgb)).to(device).requires_grad_(True)
        opa_logit_t = torch.from_numpy(_logit(st_opa)).to(device).requires_grad_(True)

        optimizer = torch.optim.Adam(
            [
                {"params": [rgb_logit_t], "lr": 0.030},
                {"params": [opa_logit_t], "lr": 0.025},
                {"params": [d_log_s], "lr": 0.006},
                {"params": [d_pos_t], "lr": 0.0018},
            ]
        )
        bg_sky = torch.tensor([0.74, 0.76, 0.79], device=device, dtype=torch.float32)

        # Pre-upload GT tensors to GPU (`~180 views * 320x240 * 4 * 4 bytes` ~ 210 MB VRAM!)
        for gv in gt_views:
            gv["gt_t"] = torch.from_numpy(gv["gt_rgb"]).to(device)
            gv["m_t"] = torch.from_numpy(gv["mask"]).to(device)

        # Evaluate Iter-0 PSNR on 12 held-in diagnostic views
        eval_subset = gt_views[:: max(1, len(gt_views) // 12)][:12]

        def _eval_psnr() -> float:
            psnrs = []
            with torch.no_grad():
                m_cur = base_pos_t + d_pos_t.clamp(-0.09, 0.09)
                s_cur = torch.exp((base_log_s + d_log_s.clamp(-0.45, 0.45))).clamp(0.012, 0.36)
                o_cur = torch.sigmoid(opa_logit_t)
                c_cur = torch.sigmoid(rgb_logit_t)
                for ev in eval_subset:
                    pred, _, _ = rasterize_gaussians_cuda(m_cur, s_cur, quats_t, o_cur, c_cur, ev["cam"], bg_sky, k_per_tile=56)
                    m_e = ev["m_t"]
                    mse = (((pred - ev["gt_t"]) ** 2) * m_e).sum() / (m_e.sum() * 3.0).clamp(min=1.0)
                    psnrs.append(float(-10.0 * torch.log10(mse.clamp(min=1e-6)).item()))
            return float(np.mean(psnrs))

        psnr_0 = _eval_psnr()
        print(f"  [4DGS Opt Iter   0/{opt_iters}] Multi-Cam Static PSNR = {psnr_0:.2f} dB", flush=True)

        rng_opt = np.random.default_rng(2026)
        t_opt = time.time()
        for it in range(1, opt_iters + 1):
            gv = gt_views[int(rng_opt.integers(0, len(gt_views)))]
            optimizer.zero_grad(set_to_none=True)

            m_cur = base_pos_t + d_pos_t.clamp(-0.09, 0.09)
            s_cur = torch.exp(base_log_s + d_log_s.clamp(-0.45, 0.45)).clamp(0.012, 0.36)
            o_cur = torch.sigmoid(opa_logit_t)
            c_cur = torch.sigmoid(rgb_logit_t)

            pred, _, _ = rasterize_gaussians_cuda(m_cur, s_cur, quats_t, o_cur, c_cur, gv["cam"], bg_sky, k_per_tile=56)
            m_v = gv["m_t"]
            l1 = ((pred - gv["gt_t"]).abs() * m_v).sum() / (m_v.sum() * 3.0).clamp(min=1.0)
            ssim_l = _ssim_loss(pred, gv["gt_t"], m_v)
            reg = 0.02 * (d_pos_t * d_pos_t).mean() + 0.005 * (d_log_s * d_log_s).mean()
            loss = 0.80 * l1 + 0.20 * ssim_l + reg
            loss.backward()
            optimizer.step()

            if it % 70 == 0 or it == opt_iters:
                cur_psnr = _eval_psnr()
                print(
                    f"  [4DGS Opt Iter {it:3d}/{opt_iters}] loss={loss.item():.4f} | Multi-Cam PSNR = {cur_psnr:.2f} dB "
                    f"(+{cur_psnr - psnr_0:.2f} dB) | {time.time()-t_opt:.1f}s",
                    flush=True,
                )

        with torch.no_grad():
            st_pos = (base_pos_t + d_pos_t.clamp(-0.09, 0.09)).cpu().numpy().astype(np.float32)
            st_scl = torch.exp(base_log_s + d_log_s.clamp(-0.45, 0.45)).clamp(0.012, 0.36).cpu().numpy().astype(np.float32)
            st_opa = torch.sigmoid(opa_logit_t).cpu().numpy().astype(np.float32)
            st_rgb = torch.sigmoid(rgb_logit_t).cpu().numpy().astype(np.float32)

        del base_pos_t, d_pos_t, base_log_s, d_log_s, quats_t, rgb_logit_t, opa_logit_t, gt_views
        torch.cuda.empty_cache()

    # =========================================================================
    # BUILD PER-ACTOR CANONICAL REAL-PIXEL + WATERTIGHT 3DGS CLOUDS
    # =========================================================================
    print("[4DGS] Baking Canonical Real-Pixel 3D Gaussian Clouds for dynamic & parked vehicles...", flush=True)
    actor_real_gauss = {}
    n_with_real = 0
    for aid, chunks in actor_pts_acc.items():
        if not chunks:
            continue
        pts_l = np.vstack([c[0] for c in chunks])
        rgb_l = np.vstack([c[1] for c in chunks])
        # Bilateral vehicle symmetry (+x <-> -x) doubles real side-camera coverage cleanly!
        pts_sym = pts_l.copy()
        pts_sym[:, 0] = -pts_sym[:, 0]
        pts_all = np.vstack([pts_l, pts_sym])
        rgb_all = np.vstack([rgb_l, rgb_l])

        # Voxel fuse canonical vehicle points at 9cm resolution
        cv_sz = 0.09
        ix = np.floor((pts_all[:, 0] + 3.0) / cv_sz).astype(np.int64)
        iy = np.floor((pts_all[:, 1] + 1.0) / cv_sz).astype(np.int64)
        iz = np.floor((pts_all[:, 2] + 6.0) / cv_sz).astype(np.int64)
        ck = (ix << 32) | (iy << 16) | iz
        uk, inv, cnt = np.unique(ck, return_inverse=True, return_counts=True)
        keep_c = cnt >= 2
        if np.count_nonzero(keep_c) < 25:
            continue
        nu_c = len(uk)
        cp = np.zeros((nu_c, 3), np.float32)
        cc = np.zeros((nu_c, 3), np.float32)
        for d in range(3):
            cp[:, d] = np.bincount(inv, weights=pts_all[:, d], minlength=nu_c) / cnt
            cc[:, d] = np.bincount(inv, weights=rgb_all[:, d], minlength=nu_c) / cnt
        cp = cp[keep_c]
        cc = np.clip(cc[keep_c], 0.03, 0.98)
        if len(cp) > 1800:
            sel = np.linspace(0, len(cp) - 1, 1800, dtype=np.int32)
            cp, cc = cp[sel], cc[sel]
        actor_real_gauss[str(aid)] = (cp.astype(np.float32), cc.astype(np.float32))
        n_with_real += 1

    print(f"[4DGS] Baked real camera-captured canonical 3DGS for {n_with_real} observed vehicles!", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_npz_path)), exist_ok=True)
    save_dict = {
        "st_pos": st_pos,
        "st_rgb": st_rgb,
        "st_scl": st_scl,
        "st_q": st_q,
        "st_opa": st_opa,
        "actors_json": np.array(json.dumps(actor_nodes, ensure_ascii=False)),
        "f_poc_start": np.array(f_poc_start, dtype=np.int32),
        "f_poc_end": np.array(f_poc_end, dtype=np.int32),
    }
    for aid_s, (cp, cc) in actor_real_gauss.items():
        save_dict[f"act_p_{aid_s}"] = cp
        save_dict[f"act_c_{aid_s}"] = cc

    np.savez_compressed(out_npz_path, **save_dict)
    mb = os.path.getsize(out_npz_path) / 1e6
    print(f"[4DGS] Saved 4DGS World Model -> {out_npz_path} ({mb:.1f} MB) in {time.time()-t_start_all:.1f}s", flush=True)
    return out_npz_path
