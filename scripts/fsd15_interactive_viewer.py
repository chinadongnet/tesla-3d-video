r"""
Native WebGL2 / Three.js Hardware-GPU 60-120 FPS Interactive 360° FSD v15 World Viewer
(`scripts/fsd15_interactive_viewer.py`).

Why the previous HTTP-JPEG viewer was 1.5-2.7 FPS & how this runs at 60-120 FPS on RTX GPU:
  - Previously, Python rendered frames, stalled PCIe with 4x `glReadPixels` (color + float32 depth),
    ran CPU OpenCV `GaussianBlur` + JPEG compression, and streamed JPEGs one-by-one over HTTP.
  - Now, all 3D geometry (5-story Beijing blocks, z=151.5m steel-box overpass, high-poly Deep Blue
    Model Y with spinning/steering 20" wheels, 333 tracked 4D vehicles, 48 instanced 11.5m winter
    trees, 59 instanced shared bikes, 4DGS sidewalk splats) AND all 8K/4K rebaked textures
    (`facade_left_8k.png`, `facade_right_8k.png`, `ortho_corridor_hd.png`, `vehicles_mega_atlas.jpg`,
    `sky_far_pano_4k.png`) + our custom GLSL Clearcoat/IBL shaders load DIRECTLY into the browser's
    WebGL2 context on `NVIDIA RTX PRO 4500 Blackwell` VRAM (~200 MB VRAM, 60-120 FPS zero-latency!).
  - Also exposes `POST /difix_enhance` so clicking "✨ Difix3D+ 神经超分当前视角" runs a 1-step CUDA
    `NVIDIA Difix3D+` pass on the RTX GPU for any paused free-camera 360° angle!
"""

import argparse
import base64
import gzip
import json
import math
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import urllib.request

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from fsd15_renderer_4dgs import (
    DifixRestorer,
    FSD15WorldRenderer4DGS,
    _build_detailed_beijing_facade_mesh,
    _build_real_overpass_mesh,
)
from gs4d_rasterizer import build_drone_camera_dict
from gs4d_scene_engine import consolidate_4d_tracks, query_4d_actors_at_frame
from highpoly_traffic_assets import build_highpoly_traffic_assets
from mrv_showcase_page import MRV_PAGE_HTML
from nsr_showcase_page import NSR_PAGE_HTML
from live_clip_engine import LiveClipEngine
from tech_doc_page import TECH_PAGE_HTML
from tesla_model import build_tesla_model
from teslacam_scanner import scan_teslacam_directory
import torch


def _calibrate_vehicle_albedo(cls: str, rgb_raw: list) -> list:
    r_c, g_c, b_c = [float(v) / 255.0 for v in rgb_raw]
    lum_c = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
    sat_c = max(r_c, g_c, b_c) - min(r_c, g_c, b_c)
    if cls in ("sedan", "suv", "truck", "bus"):
        if sat_c < 0.085:
            if lum_c >= 0.49:
                return [0.91, 0.92, 0.94]
            elif lum_c >= 0.40:
                return [0.72, 0.74, 0.77]
            elif lum_c >= 0.30:
                return [0.43, 0.45, 0.48]
            else:
                return [0.11, 0.12, 0.14]
        gain_c = min(1.42, max(1.12, 0.58 / max(lum_c, 0.18)))
        mean_c = (r_c + g_c + b_c) / 3.0
        return [
            round(float(np.clip(mean_c * gain_c + (r_c - mean_c) * 1.45, 0.08, 0.94)), 3),
            round(float(np.clip(mean_c * gain_c + (g_c - mean_c) * 1.45, 0.08, 0.94)), 3),
            round(float(np.clip(mean_c * gain_c + (b_c - mean_c) * 1.45, 0.08, 0.95)), 3),
        ]
    return [
        round(float(np.clip(r_c * 0.96 + 0.01, 0.05, 0.95)), 3),
        round(float(np.clip(g_c * 0.96 + 0.01, 0.05, 0.95)), 3),
        round(float(np.clip(b_c * 0.96 + 0.02, 0.06, 0.96)), 3),
    ]


def _make_solid_image_bytes(rgb_01: list, ext: str = ".png", size: int = 16) -> bytes:
    bgr = np.zeros((size, size, 3), dtype=np.uint8)
    bgr[:, :, 0] = int(np.clip(rgb_01[2] * 255.0, 0, 255))
    bgr[:, :, 1] = int(np.clip(rgb_01[1] * 255.0, 0, 255))
    bgr[:, :, 2] = int(np.clip(rgb_01[0] * 255.0, 0, 255))
    ok, buf = cv2.imencode(ext, bgr)
    return buf.tobytes() if ok else b""


def build_webgl_gpu_bundle(
    scene_json_path: str,
    gs4d_npz_path: str,
    calib_path: str,
    hd_meta_path: str = None,
    clip_id: str = "default_jiaoda",
) -> dict:
    """
    Pack all 3D meshes into one contiguous binary buffer (`world_pack.bin`) + gzipped JSON manifest
    (`world_scene.json.gz`) for instant upload into browser WebGL2 VRAM on RTX PRO 4500 Blackwell!
    """
    t0 = time.time()
    scene = json.load(open(scene_json_path, "r", encoding="utf-8"))
    calib = json.load(open(calib_path, "r", encoding="utf-8"))
    req_scene_base = os.path.basename(os.path.abspath(scene_json_path))
    req_scene_stem = os.path.splitext(req_scene_base)[0]
    hd_meta = {}
    if hd_meta_path is None:
        scoped_meta = os.path.join(ROOT_DIR, "output", "hd_rebake", f"{req_scene_stem}_hd_rebake_meta.json")
        cand_meta = scoped_meta if os.path.exists(scoped_meta) else os.path.join(ROOT_DIR, "output", "hd_rebake", "hd_rebake_meta.json")
        if os.path.exists(cand_meta):
            cand_obj = json.load(open(cand_meta, "r", encoding="utf-8"))
            meta_src = os.path.basename(cand_obj.get("source_scene_json", "real3d_city_jiaoda_mesh_scene.json"))
            if meta_src == req_scene_base:
                hd_meta = cand_obj
    elif hd_meta_path.lower() != "none" and os.path.exists(hd_meta_path):
        hd_meta = json.load(open(hd_meta_path, "r", encoding="utf-8"))

    if gs4d_npz_path and os.path.exists(gs4d_npz_path):
        data = np.load(gs4d_npz_path, allow_pickle=False)
        actor_nodes = json.loads(str(data["actors_json"]))
        st_p = data["st_pos"]
        st_c = data["st_rgb"]
    else:
        actor_nodes = consolidate_4d_tracks(scene["tracks"], scene["ego_frames"], fps=float(scene["meta"]["fps"]))
        st_p = np.zeros((0, 3), dtype=np.float32)
        st_c = np.zeros((0, 3), dtype=np.float32)

    active_spine = hd_meta.get("extended_spine", scene["spine"])
    ext_facs = hd_meta.get("extended_facades", {})

    chunks = []
    byte_offset = 0
    manifest_meshes = {}

    def _add_bytes(arr: np.ndarray) -> dict:
        nonlocal byte_offset
        b = np.ascontiguousarray(arr).tobytes()
        # Pad to 4-byte alignment for Float32Array / Uint32Array views
        pad = (4 - (len(b) % 4)) % 4
        if pad:
            b += b"\x00" * pad
        info = {"offset": byte_offset, "length": int(arr.size), "bytes": len(b)}
        chunks.append(b)
        byte_offset += len(b)
        return info

    # 1. Non-indexed 12-float architectural meshes: (pos3, nrm3, uv2, tint3, is_tex1)
    f_left = _build_detailed_beijing_facade_mesh(active_spine, ext_facs.get("left", scene["facades"]["left"]), +1.0, 15.5)
    f_right = _build_detailed_beijing_facade_mesh(active_spine, ext_facs.get("right", scene["facades"]["right"]), -1.0, 15.5)
    default_ov_z = 151.5 if req_scene_base == "real3d_city_jiaoda_mesh_scene.json" else -999.0
    ov_z = float(hd_meta.get("overpass_z", default_ov_z))
    if ov_z > -100.0:
        overpass = _build_real_overpass_mesh(active_spine, ov_z)
    else:
        overpass = np.zeros((0, 12), dtype=np.float32)
    manifest_meshes["facade_left"] = {"verts": _add_bytes(f_left.astype(np.float32)), "count": int(len(f_left))}
    manifest_meshes["facade_right"] = {"verts": _add_bytes(f_right.astype(np.float32)), "count": int(len(f_right))}
    manifest_meshes["overpass"] = {"verts": _add_bytes(overpass.astype(np.float32)), "count": int(len(overpass))}

    # 2. Indexed traffic, tree & bike meshes: v (N,3) float32, n (N,3) float32, f (M,3) uint32
    raw_assets = build_highpoly_traffic_assets()
    cls_list = ["sedan", "suv", "truck", "bus", "rider", "pedestrian", "winter_tree", "shared_bike"]
    manifest_meshes["traffic"] = {}
    for cn in cls_list:
        manifest_meshes["traffic"][cn] = {}
        for pk, (v, n, f) in raw_assets[cn].items():
            if len(v) == 0:
                continue
            manifest_meshes["traffic"][cn][pk] = {
                "v": _add_bytes(v.astype(np.float32)),
                "n": _add_bytes(n.astype(np.float32)),
                "f": _add_bytes(f.astype(np.uint32)),
            }

    # 3. Hero Tesla Model Y/3/S + Cybertruck static parts + spinning/steering wheel meshes
    tesla = build_tesla_model()
    manifest_meshes["ego_static"] = {}
    for pk, (v, n, f) in tesla["static_parts"].items():
        if len(v) == 0:
            continue
        manifest_meshes["ego_static"][pk] = {
            "v": _add_bytes(v.astype(np.float32)),
            "n": _add_bytes(n.astype(np.float32)),
            "f": _add_bytes(f.astype(np.uint32)),
        }
    manifest_meshes["ego_cybertruck"] = {}
    for pk, (v, n, f) in tesla.get("cybertruck_parts", {}).items():
        if len(v) == 0:
            continue
        manifest_meshes["ego_cybertruck"][pk] = {
            "v": _add_bytes(v.astype(np.float32)),
            "n": _add_bytes(n.astype(np.float32)),
            "f": _add_bytes(f.astype(np.uint32)),
        }
    manifest_meshes["ego_wheels"] = {}
    for side, parts in tesla["wheel_meshes"].items():
        manifest_meshes["ego_wheels"][side] = {}
        for pk, (v, n, f) in parts.items():
            if len(v) == 0:
                continue
            manifest_meshes["ego_wheels"][side][pk] = {
                "v": _add_bytes(v.astype(np.float32)),
                "n": _add_bytes(n.astype(np.float32)),
                "f": _add_bytes(f.astype(np.uint32)),
            }

    # 4. 3D World Volumetric Point / Gaussian Splat Cloud (`Meta VGGT-1B` full 3D world OR `4DGS` sidewalk splats)
    has_vggt_world = bool(scene.get("meta", {}).get("has_vggt_world", 0))
    if has_vggt_world:
        sp_pos = st_p.astype(np.float32)
        sp_col = np.clip(st_c, 0.0, 1.0).astype(np.float32)
    else:
        keep_p = (st_p[:, 1] > 0.15) & (st_p[:, 1] < 2.50) & (np.abs(st_p[:, 0]) > 8.5) & (np.abs(st_p[:, 0]) < 14.2)
        sp_pos = st_p[keep_p][::2].astype(np.float32)
        sp_col = np.clip(st_c[keep_p][::2], 0.0, 1.0).astype(np.float32)
    manifest_meshes["sidewalk_pts"] = {
        "pos": _add_bytes(sp_pos),
        "col": _add_bytes(sp_col),
        "count": int(len(sp_pos)),
    }

    # 5. Calibrated Avenue Trees & Sidewalk Shared Bikes (ONLY for legacy hybrid scenes; suppressed on pure `VGGT-1B` neural 3D worlds!)
    sx = np.array(active_spine["x"], dtype=np.float64)
    sz = np.array(active_spine["z"], dtype=np.float64)
    sp = np.unwrap(np.array(active_spine["psi"], dtype=np.float64))
    if "s" in active_spine and len(active_spine["s"]) == len(sx):
        ss = np.array(active_spine["s"], dtype=np.float64)
    else:
        ds_seg = np.hypot(np.diff(sx), np.diff(sz))
        ss = np.concatenate([[float(sz[0])], float(sz[0]) + np.cumsum(ds_seg)])

    s_lo = -8.0 if clip_id == "default_jiaoda" else float(ss[0]) + 8.0
    s_hi = 224.0 if clip_id == "default_jiaoda" else float(ss[-1]) - 10.0

    rng_t = np.random.default_rng(202612)
    trees = []
    t_idx = 0
    if (not has_vggt_world) and s_hi > s_lo + 6.0:
        for side_s, base_lat, z_off in ((+1.0, 10.25, 2.0), (-1.0, 10.45, 6.2)):
            s_cur = s_lo + z_off
            while s_cur < s_hi:
                if not (ov_z > -100.0 and (ov_z - 7.0) <= s_cur <= (ov_z + 22.0)):
                    tx0 = float(np.interp(s_cur, ss, sx))
                    tz0 = float(np.interp(s_cur, ss, sz))
                    tp0 = float(np.interp(s_cur, ss, sp))
                    lat = side_s * (base_lat + float(rng_t.uniform(-0.18, 0.18)))
                    tyaw = (t_idx * 1.618) % (2.0 * math.pi)
                    hsc = 0.92 + 0.18 * ((t_idx * 7) % 5) / 4.0
                    trees.append([round(tx0 + lat * math.cos(tp0), 3), round(tz0 - lat * math.sin(tp0), 3), round(tyaw, 4), round(hsc, 3)])
                    t_idx += 1
                s_cur += float(rng_t.uniform(8.8, 10.8))

    rng_b = np.random.default_rng(1213)
    bikes = []
    is_fast_preview = bool(scene.get("meta", {}).get("is_fast_preview", False))
    if (not has_vggt_world) and (not is_fast_preview) and s_hi > s_lo + 30.0:
        if clip_id == "default_jiaoda":
            bike_clusters = [
                (22.5, -1.0, 5), (39.0, -1.0, 6), (57.0, -1.0, 5), (75.5, -1.0, 6), (98.0, -1.0, 5), (122.0, -1.0, 5), (182.0, -1.0, 5),
                (31.0, +1.0, 4), (64.0, +1.0, 5), (90.0, +1.0, 4), (118.0, +1.0, 5), (186.0, +1.0, 4),
            ]
        else:
            span_b = s_hi - s_lo
            bike_clusters = [
                (s_lo + span_b * 0.18, -1.0, 5), (s_lo + span_b * 0.46, -1.0, 5), (s_lo + span_b * 0.76, -1.0, 4),
                (s_lo + span_b * 0.30, +1.0, 4), (s_lo + span_b * 0.64, +1.0, 4),
            ]
        for s_cl, side_s, count in bike_clusters:
            for k in range(count):
                sb = s_cl + k * 0.70 + float(rng_b.uniform(-0.10, 0.10))
                bx0 = float(np.interp(sb, ss, sx))
                bz0 = float(np.interp(sb, ss, sz))
                bp0 = float(np.interp(sb, ss, sp))
                lat = side_s * (12.05 + float(rng_b.uniform(-0.22, 0.25)))
                xw = bx0 + lat * math.cos(bp0)
                zw = bz0 - lat * math.sin(bp0)
                yaw = bp0 + side_s * 1.22 + float(rng_b.uniform(-0.14, 0.14))
                is_yellow = 1 if (rng_b.random() < 0.72) else 0
                bikes.append([round(xw, 3), round(zw, 3), round(yaw, 4), is_yellow])

    # 6. Precompute 720-frame 4D Actor States for zero-latency O(1) playback in browser JS!
    veh_slots = hd_meta.get("vehicle_slots", {})
    dyn_cls_map = {"sedan": 0, "suv": 1, "truck": 2, "bus": 3, "rider": 4, "pedestrian": 5}
    frames_actors = []
    ego_compact = []
    for ef in scene["ego_frames"]:
        ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
        ego_compact.append([
            round(float(ef["t"]), 3),
            round(ex, 3),
            round(ez, 3),
            round(psi, 5),
            round(float(ef["v"]), 3),
            round(float(ef.get("steer", 0.0)), 2),
            int(ef.get("brk", 0)),
            int(ef.get("bL", 0)),
            int(ef.get("bR", 0)),
        ])
        acts = query_4d_actors_at_frame(actor_nodes, int(ef["f"]), ex, ez, psi)
        f_list = []
        for a in acts:
            c_id = dyn_cls_map.get(a["cls"], -1)
            if c_id < 0:
                continue
            aid = int(a["id"])
            p_rgb = _calibrate_vehicle_albedo(a["cls"], a["rgb"])
            s_info = veh_slots.get(str(aid))
            slot_id = int(s_info["slot"]) if s_info else -1
            hr = 1 if (s_info and s_info.get("has_rear")) else 0
            hf = 1 if (s_info and s_info.get("has_front")) else 0
            hs = 1 if (s_info and s_info.get("has_side")) else 0
            f_list.append([
                aid,
                c_id,
                round(float(a["xw"]), 3),
                round(float(a["zw"]), 3),
                round(float(a["yaw"]), 4),
                p_rgb[0],
                p_rgb[1],
                p_rgb[2],
                slot_id,
                hr,
                hf,
                hs,
                1 if a.get("braking") else 0,
            ])
        frames_actors.append(f_list)

    # Pre-encode wide ortho RGB+A as a single RGBA PNG in memory so browser loads it cleanly
    asset_dir = os.path.dirname(os.path.abspath(scene_json_path))
    meta = scene.get("meta", {})
    wide_ortho_path = os.path.join(asset_dir, meta["ortho_png"])
    fog_col = [float(v) for v in hd_meta.get("fog_col", meta.get("fog_col", [0.775, 0.798, 0.828]))]
    sky_pano_path = hd_meta.get("sky_far_pano_png", "")
    has_sky_pano = bool(sky_pano_path and os.path.exists(sky_pano_path))

    nsr_bake_meta_path = (
        os.path.join(ROOT_DIR, "output", "hd_rebake", "nsr_rebake_meta.json")
        if clip_id == "default_jiaoda"
        else os.path.join(asset_dir, "nsr_rebake_meta.json")
    )
    nsr_bake_meta = {}
    has_nsr_bake = False
    if os.path.exists(nsr_bake_meta_path):
        try:
            cand_nsr = json.load(open(nsr_bake_meta_path, "r", encoding="utf-8"))
            if all(os.path.exists(cand_nsr.get(k, "")) for k in ("ortho_hd_nsr", "facade_left_nsr", "facade_right_nsr", "sky_pano_nsr")):
                nsr_bake_meta = cand_nsr
                has_nsr_bake = True
        except Exception:
            pass
    has_sky_pano = bool((sky_pano_path and os.path.exists(sky_pano_path)) or has_nsr_bake)

    inurec_meta_path = (
        os.path.join(ROOT_DIR, "output", "hd_rebake", "inurec_meta.json")
        if clip_id == "default_jiaoda"
        else os.path.join(asset_dir, "inurec_meta.json")
    )
    inurec_meta = {}
    has_inurec = False
    if os.path.exists(inurec_meta_path):
        try:
            cand_inu = json.load(open(inurec_meta_path, "r", encoding="utf-8"))
            if os.path.exists(cand_inu.get("splat_bin", "")) and os.path.exists(cand_inu.get("sky_pano", "")):
                inurec_meta = cand_inu
                has_inurec = True
                has_sky_pano = True
        except Exception:
            pass

    city_s = str(meta.get("city") or "").strip()
    street_s = str(meta.get("street") or "").strip()
    dur_s = float(meta.get("duration_sec", len(ego_compact) / max(1.0, float(meta.get("fps", 36.0)))))
    if clip_id == "default_jiaoda":
        scene_title = "北京 · 交大东路 (20s / 240m 8K超清走廊)"
    else:
        loc_lbl = " · ".join([x for x in (city_s, street_s) if x]) or str(meta.get("clip_name", clip_id))
        if has_nsr_bake:
            mode_lbl = f"🌟 NeuralSRender 5B 神经烘焙3D ({len(actor_nodes)}目标)"
        elif has_inurec:
            mode_lbl = f"⚡ Instant-NuRec 真3DGS ({inurec_meta.get('num_splats', 0)//1000}K高斯)"
        elif has_vggt_world:
            mode_lbl = f"VGGT-1B + Orient-Anything + YOLOPv2 纯模型3D ({len(actor_nodes)}目标)"
        elif is_fast_preview:
            mode_lbl = f"YOLOPv2 + Orient-Anything 原片AI ({len(actor_nodes)}目标)"
        else:
            mode_lbl = f"3D实景+AI ({len(actor_nodes)}目标)"
        scene_title = f"{loc_lbl} ({dur_s:.0f}s · {mode_lbl})"

    corridor_spine = [
        [round(float(sx[k]), 2), round(float(sz[k]), 2), round(float(sp[k]), 4)]
        for k in range(0, len(sx), max(1, len(sx) // 160))
    ]
    if len(sx) > 0:
        corridor_spine.append([round(float(sx[-1]), 2), round(float(sz[-1]), 2), round(float(sp[-1]), 4)])

    clip_prefix_str = str(meta.get("clip_path", ""))
    clip_lat = None
    clip_lon = None
    if clip_prefix_str:
        ev_sib = os.path.join(os.path.dirname(clip_prefix_str), "event.json")
        if os.path.isfile(ev_sib):
            try:
                ev_obj = json.load(open(ev_sib, "r", encoding="utf-8"))
                la = float(ev_obj.get("est_lat"))
                lo = float(ev_obj.get("est_lon"))
                if -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0 and (abs(la) > 1e-6 or abs(lo) > 1e-6):
                    clip_lat = round(la, 6)
                    clip_lon = round(lo, 6)
            except Exception:
                pass

    scene_manifest = {
        "clip_id": clip_id,
        "corridor_spine": corridor_spine,
        "scene_title": scene_title,
        "clip_prefix": clip_prefix_str,
        "clip_lat": clip_lat,
        "clip_lon": clip_lon,
        "start_sec": float(meta.get("start_sec", 6.0)),
        "duration_sec": round(dur_s, 1),
        "is_fast_preview": is_fast_preview,
        "has_vggt_world": 1 if has_vggt_world else 0,
        "has_sky_pano": 1 if has_sky_pano else 0,
        "has_nsr_bake": 1 if has_nsr_bake else 0,
        "has_inurec": 1 if has_inurec else 0,
        "inurec_count": int(inurec_meta.get("num_splats", 0)),
        "inurec_fog_col": [float(v) for v in inurec_meta.get("inurec_fog_col", fog_col)],
        "inurec_model": str(inurec_meta.get("model", "")),
        "nsr_fog_col": [float(v) for v in nsr_bake_meta.get("nsr_fog_col", fog_col)],
        "default_view_mode": str(hd_meta.get("default_view_mode", "3d" if (clip_id == "default_jiaoda" or has_nsr_bake or has_inurec) else "split")),
        "fps": float(meta["fps"]),
        "steer_ratio": float(calib["vehicle"].get("steering_ratio", 14.5)),
        "wheel_positions": {k: list(v) for k, v in tesla["wheel_positions"].items()},
        "wide_ortho_bounds": [float(v) for v in meta["ortho_bounds"]],
        "hd_ortho_bounds": [float(v) for v in hd_meta.get("ortho_hd_bounds", meta["ortho_bounds"])],
        "nsr_ortho_bounds": [float(v) for v in nsr_bake_meta.get("nsr_ortho_bounds", hd_meta.get("ortho_hd_bounds", meta["ortho_bounds"]))],
        "nsr_has_buildings": nsr_bake_meta.get("has_buildings", {"left": True, "right": True}),
        "fog_col": fog_col,
        "fog_start": 108.0,
        "fog_end": 228.0,
        "meshes": manifest_meshes,
        "trees": trees,
        "bikes": bikes,
        "ego_frames": ego_compact,
        "frames_actors": frames_actors,
    }

    bin_blob = b"".join(chunks)
    json_gz = gzip.compress(json.dumps(scene_manifest, separators=(",", ":")).encode("utf-8"), compresslevel=6)

    default_mp4 = os.path.join(ROOT_DIR, "output", "hd_rebake", "raw_4cam_sync.mp4") if clip_id == "default_jiaoda" else ""
    default_ai_gz = os.path.join(ROOT_DIR, "output", "hd_rebake", "raw_ai_overlay.json.gz") if clip_id == "default_jiaoda" else ""
    raw_mp4_path = hd_meta.get("raw_4cam_mp4", default_mp4)
    raw_ai_gz_path = hd_meta.get("raw_ai_overlay_gz", default_ai_gz)
    tex_files = {
        "/tex/facade_left_8k.png": hd_meta.get("facade_left_8k", os.path.join(asset_dir, scene["facades"]["left"]["png"])),
        "/tex/facade_right_8k.png": hd_meta.get("facade_right_8k", os.path.join(asset_dir, scene["facades"]["right"]["png"])),
        "/tex/ortho_corridor_hd.png": hd_meta.get("ortho_hd_png", wide_ortho_path),
        "/tex/ortho_wide.png": wide_ortho_path,
        "/tex/sky_far_pano_4k.png": sky_pano_path,
        "/tex/vehicles_mega_atlas.jpg": hd_meta.get("vehicles_mega_atlas", ""),
    }
    fallback_png = _make_solid_image_bytes(fog_col, ".png", 16)
    fallback_jpg = _make_solid_image_bytes([0.75, 0.76, 0.78], ".jpg", 16)
    tex_cache = {}
    for route, fpath in tex_files.items():
        is_png = route.lower().endswith(".png")
        ctype = "image/png" if is_png else "image/jpeg"
        if fpath and os.path.exists(fpath):
            tex_cache[route] = (open(fpath, "rb").read(), ctype)
        else:
            tex_cache[route] = (fallback_png if is_png else fallback_jpg, ctype)
    if has_nsr_bake:
        tex_cache["/tex/nsr/facade_left_8k.png"] = (open(nsr_bake_meta["facade_left_nsr"], "rb").read(), "image/png")
        tex_cache["/tex/nsr/facade_right_8k.png"] = (open(nsr_bake_meta["facade_right_nsr"], "rb").read(), "image/png")
        tex_cache["/tex/nsr/ortho_corridor_hd.png"] = (open(nsr_bake_meta["ortho_hd_nsr"], "rb").read(), "image/png")
        tex_cache["/tex/nsr/sky_far_pano_4k.png"] = (open(nsr_bake_meta["sky_pano_nsr"], "rb").read(), "image/png")
    if has_inurec:
        tex_cache["/inurec_splats.bin"] = (open(inurec_meta["splat_bin"], "rb").read(), "application/octet-stream")
        tex_cache["/tex/inurec_sky_pano.png"] = (open(inurec_meta["sky_pano"], "rb").read(), "image/png")

    raw_mp4_bytes = open(raw_mp4_path, "rb").read() if (raw_mp4_path and os.path.exists(raw_mp4_path)) else b""
    raw_ai_gz_bytes = open(raw_ai_gz_path, "rb").read() if (raw_ai_gz_path and os.path.exists(raw_ai_gz_path)) else b""

    print(
        f"[WebGL2-GPU-Pack] Packed '{clip_id}' ({scene_title}) in {time.time()-t0:.2f}s: "
        f"world_pack.bin={len(bin_blob)/1e6:.2f} MB | world_scene.json.gz={len(json_gz)/1e3:.1f} KB",
        flush=True,
    )
    return {
        "clip_id": clip_id,
        "scene_title": scene_title,
        "bin_blob": bin_blob,
        "json_gz": json_gz,
        "tex_cache": tex_cache,
        "raw_mp4_bytes": raw_mp4_bytes,
        "raw_ai_gz_bytes": raw_ai_gz_bytes,
    }


WEBGL_HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Tesla FSD v15 Reality View — RTX WebGL2 Direct GPU 3D World</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 html,body{margin:0;height:100%;background:#0b0e14;color:#e8ecf4;font:13.5px 'Segoe UI',system-ui,sans-serif;overflow:hidden;user-select:none;-webkit-user-select:none}
 #main_stage{position:absolute;inset:0 0 62px 0;display:flex;overflow:hidden;background:#0b0e15}
 #canvas_wrap{position:relative;flex:1 1 100%;height:100%;overflow:hidden;background:#141923}
 #canvas_wrap canvas{display:block;width:100%;height:100%;outline:none;cursor:grab}
 #canvas_wrap canvas:active{cursor:grabbing}
 #raw_wrap{position:relative;display:none;flex:0 0 48%;height:100%;background:#070a10;border-left:1px solid #273248;overflow:hidden;align-items:center;justify-content:center}
 #raw_stage_box{position:relative;width:100%;height:100%;display:flex;align-items:center;justify-content:center}
 #raw_vid{position:absolute;width:1px;height:1px;opacity:0;pointer-events:none}
 #ai_canvas{position:absolute;left:0;top:0;width:100%;height:100%;cursor:crosshair}
 #difix_overlay{position:absolute;inset:0;display:none;align-items:center;justify-content:center;background:rgba(8,10,15,0.90);z-index:25;flex-direction:column;gap:10px}
 #difix_cmp_box{position:relative;max-width:92%;max-height:82%;border-radius:10px;border:1px solid rgba(100,180,255,0.45);box-shadow:0 12px 40px rgba(0,0,0,0.75);overflow:hidden;user-select:none}
 #difix_cmp_box img{display:block;max-width:90vw;max-height:78vh;width:auto;height:auto;pointer-events:none}
 #difix_raw_clip{position:absolute;inset:0;overflow:hidden;pointer-events:none}
 #difix_raw_clip img{width:100%;height:100%;object-fit:fill}
 #difix_div{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#38bdf8;box-shadow:0 0 12px rgba(56,189,248,0.9);cursor:ew-resize;transform:translateX(-1px)}
 #difix_div::after{content:'◀ ▶';position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:rgba(12,18,30,0.92);color:#7dd3fc;border:1.5px solid #38bdf8;border-radius:999px;padding:4px 9px;font-size:11px;font-weight:700;white-space:nowrap}
 .difix_lbl{position:absolute;top:10px;background:rgba(12,18,28,0.84);border:1px solid rgba(125,211,252,0.45);color:#e0f2fe;border-radius:8px;padding:3px 9px;font-size:11.5px;font-weight:700;pointer-events:none}
 #split_curtain{position:absolute;inset:0;pointer-events:none;z-index:12;display:none}
 #split_line{position:absolute;top:0;bottom:0;left:50%;width:26px;transform:translateX(-13px);pointer-events:auto;cursor:ew-resize;display:flex;align-items:center;justify-content:center}
 #split_line::before{content:'';position:absolute;top:0;bottom:0;left:50%;width:2px;transform:translateX(-1px);background:linear-gradient(180deg,#38bdf8,#60a5fa,#34d399);box-shadow:0 0 14px rgba(56,189,248,0.95)}
 #split_knob{position:relative;z-index:2;background:rgba(12,18,30,0.94);color:#7dd3fc;border:1.5px solid #38bdf8;border-radius:999px;padding:5px 10px;font-size:11px;font-weight:700;box-shadow:0 4px 18px rgba(0,0,0,0.65);white-space:nowrap}
 .split_tag{position:absolute;bottom:14px;background:rgba(12,17,27,0.86);backdrop-filter:blur(8px);border:1px solid rgba(95,165,255,0.45);color:#e6f2ff;border-radius:9px;padding:5px 11px;font-size:12px;font-weight:700;box-shadow:0 6px 20px rgba(0,0,0,0.5)}
 #split_tag_l{left:14px;border-color:rgba(56,189,248,0.65);color:#7dd3fc}
 #split_tag_r{right:14px;pointer-events:auto;cursor:pointer;border-color:rgba(250,204,21,0.65);color:#fde68a}
 #split_tag_r:hover{background:rgba(30,42,66,0.95)}
 #junction_pill{position:absolute;bottom:16px;left:50%;transform:translateX(-50%);background:rgba(10,22,42,0.90);backdrop-filter:blur(10px);border:1px solid rgba(56,189,248,0.80);color:#bae6fd;border-radius:999px;padding:6px 16px;font-size:12.5px;font-weight:700;z-index:16;pointer-events:none;opacity:0;transition:opacity 0.3s ease;box-shadow:0 6px 24px rgba(14,165,233,0.40);white-space:nowrap}
 #junction_pill.show{opacity:1}
 #drive_hud{position:absolute;bottom:16px;left:50%;transform:translateX(-50%);background:rgba(10,28,24,0.92);backdrop-filter:blur(10px);border:1px solid rgba(52,211,153,0.82);color:#a7f3d0;border-radius:999px;padding:6px 16px;font-size:12.5px;font-weight:700;z-index:17;pointer-events:none;display:none;box-shadow:0 6px 26px rgba(16,185,129,0.40);white-space:nowrap}
 #loading{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:rgba(16,22,34,0.92);border:1px solid rgba(90,155,255,0.35);padding:18px 28px;border-radius:14px;z-index:30;text-align:center;box-shadow:0 10px 32px rgba(0,0,0,0.6)}
 .spin{width:28px;height:28px;border:3px solid rgba(80,160,255,0.25);border-top-color:#3a92ff;border-radius:50%;animation:sp 0.8s linear infinite;margin:0 auto 10px}
 @keyframes sp{to{transform:rotate(360deg)}}
 #hud{position:absolute;left:14px;top:12px;box-sizing:border-box;width:296px;max-width:296px;min-width:0;background:rgba(16,20,28,0.82);backdrop-filter:blur(10px);padding:8px 11px;border-radius:13px;border:1px solid rgba(255,255,255,0.12);z-index:15;pointer-events:none}
 .hud_top{display:flex;align-items:center;gap:10px}
 .spd{font-size:30px;font-weight:700;line-height:1;color:#f8fbff;font-variant-numeric:tabular-nums}
 .unit{font-size:11.5px;color:#9fb0c9;line-height:1.28}
 .gear_d{color:#3ea0ff;font-weight:700}
 .pill{background:#1a76e8;color:#fff;border-radius:10px;padding:2px 9px;font-size:11.5px;font-weight:600}
 .gpu_tag{display:inline-block;background:rgba(36,195,115,0.18);color:#5bf0a5;border:1px solid rgba(80,235,155,0.35);border-radius:8px;padding:1px 7px;font-size:11px;margin-top:4px;max-width:270px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .geo_tag{display:none;margin-top:4px;background:rgba(14,165,233,0.18);color:#7dd3fc;border:1px solid rgba(56,189,248,0.48);border-radius:8px;padding:2px 8px;font-size:11px;font-weight:600;pointer-events:auto;cursor:pointer;transition:0.15s}
 .geo_tag:hover{background:rgba(14,165,233,0.35);color:#fff;border-color:#7dd3fc}
 .map_btn{background:linear-gradient(135deg,#0284c7,#2563eb);color:#fff;border:1px solid #7dd3fc;border-radius:8px;padding:4px 9px;font-size:11.5px;cursor:pointer;font-weight:700;box-shadow:0 0 12px rgba(56,189,248,0.35)}
 .map_btn:hover{filter:brightness(1.14)}
 /* ===== INTERACTIVE 2D / 2.5D MAP MODEL OVERLAY ===== */
 #map_overlay{position:fixed;inset:0;z-index:46;display:none;flex-direction:column;background:#080d16;color:#e8f0fc}
 #map_topbar{display:flex;align-items:center;gap:8px;padding:8px 13px;background:rgba(12,18,30,0.96);border-bottom:1px solid #243552;flex-wrap:wrap;z-index:10;box-shadow:0 4px 20px rgba(0,0,0,0.45)}
 .mp_brand{font-weight:800;font-size:14px;color:#e0f2fe;letter-spacing:0.2px;display:flex;align-items:center;gap:6px}
 .mp_sep{width:1px;height:20px;background:#263754;margin:0 2px}
 .mp_pill{background:#152033;color:#9fb4d4;border:1px solid #2a3c5c;border-radius:999px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer;transition:0.15s}
 .mp_pill:hover{border-color:#5394ff;color:#e6f2ff}
 .mp_pill.on{background:linear-gradient(135deg,#0284c7,#2563eb);color:#fff;border-color:#7dd3fc;box-shadow:0 0 10px rgba(56,189,248,0.35)}
 .mp_qbtn{background:rgba(18,28,46,0.92);color:#cbd9ef;border:1px solid #2d4266;border-radius:8px;padding:4px 9px;font-size:11.5px;font-weight:600;cursor:pointer;backdrop-filter:blur(8px)}
 .mp_qbtn:hover{border-color:#38bdf8;color:#fff;background:rgba(24,42,72,0.96)}
 #map_viewport{position:relative;flex:1;overflow:hidden;background:#0a111d;cursor:grab}
 #map_viewport.grabbing{cursor:grabbing}
 #map_viewport.tilted_25d::after{content:'';position:absolute;inset:0;pointer-events:none;z-index:4;background:linear-gradient(180deg,rgba(8,13,22,0.78) 0%,rgba(8,13,22,0.16) 14%,rgba(8,13,22,0) 32%,rgba(8,13,22,0) 88%,rgba(8,13,22,0.32) 100%)}
 .map_plane{position:absolute;left:0;top:0;transform-origin:50% 50%;transition:transform 0.35s cubic-bezier(0.22,1,0.36,1)}
 .map_plane.tilted_25d{transform:perspective(1150px) rotateX(32deg);transform-style:preserve-3d}
 .map_canvas,.map_overlay_canvas{position:absolute;left:0;top:0;pointer-events:none}
 .map_canvas.style_dark{filter:invert(94%) hue-rotate(188deg) brightness(92%) contrast(105%) saturate(135%)}
 .map_markers{position:absolute;inset:0;pointer-events:none;transform-style:preserve-3d}
 .mp_pin,.mp_cluster{position:absolute;pointer-events:auto;cursor:pointer;transform-origin:50% 100%;transform:translate(-50%,-100%);display:flex;flex-direction:column;align-items:center;z-index:5;transition:filter 0.14s}
 .map_plane.tilted_25d .mp_pin,.map_plane.tilted_25d .mp_cluster{transform:translate(-50%,-100%) rotateX(-32deg)}
 .mp_pin:hover,.mp_cluster:hover{z-index:30;filter:brightness(1.18)}
 .mp_pin.is_sel,.mp_cluster.is_sel{z-index:35}
 .mp_pin.is_cur,.mp_cluster.is_cur{z-index:32}
 .mp_pin_head{width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:800;color:#fff;border:2px solid #fff;box-shadow:0 4px 14px rgba(0,0,0,0.65)}
 .mp_pin.is_cur .mp_pin_head{width:30px;height:30px;background:linear-gradient(135deg,#059669,#34d399);border-color:#d1fae5;box-shadow:0 0 18px rgba(52,211,153,0.9)}
 .mp_pin.is_cached .mp_pin_head{width:27px;height:27px;background:linear-gradient(135deg,#0284c7,#06b6d4,#10b981);border-color:#bae6fd;box-shadow:0 0 16px rgba(56,189,248,0.85)}
 .mp_pin.is_saved .mp_pin_head{width:22px;height:22px;font-size:10px;background:linear-gradient(135deg,#2563eb,#3b82f6);border-color:#dbeafe;box-shadow:0 0 12px rgba(59,130,246,0.75)}
 .mp_pin.is_sentry .mp_pin_head{width:19px;height:19px;font-size:9.5px;background:linear-gradient(135deg,#7c3aed,#a855f7);border-color:#ede9fe;opacity:0.9}
 .mp_pin.is_sel .mp_pin_head{box-shadow:0 0 0 3px #facc15,0 0 22px rgba(250,204,21,0.95);transform:scale(1.16)}
 .mp_pin_stem{width:2px;height:10px;background:linear-gradient(180deg,rgba(255,255,255,0.9),rgba(56,189,248,0.2))}
 .mp_pin.is_sentry .mp_pin_stem{height:5px}
 .mp_pin_lbl{position:absolute;top:-22px;left:50%;transform:translateX(-50%);background:rgba(10,16,28,0.88);color:#e2f0ff;border:1px solid rgba(95,165,255,0.42);border-radius:6px;padding:1px 6px;font-size:10.5px;font-weight:700;white-space:nowrap;pointer-events:none;box-shadow:0 3px 10px rgba(0,0,0,0.55)}
 .mp_pin.is_cur .mp_pin_lbl{border-color:#34d399;color:#a7f3d0}
 .mp_pin.is_cached .mp_pin_lbl{border-color:#38bdf8;color:#bae6fd}
 .mp_cl_ring{width:var(--csz,38px);height:var(--csz,38px);border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;color:#fff;font-weight:800;border:2px solid rgba(255,255,255,0.88);box-shadow:0 6px 20px rgba(0,0,0,0.65);line-height:1.05}
 .mp_cluster.is_cur .mp_cl_ring{background:radial-gradient(circle at 35% 30%,#34d399,#059669);box-shadow:0 0 22px rgba(52,211,153,0.85)}
 .mp_cluster.is_cached .mp_cl_ring{background:radial-gradient(circle at 35% 30%,#38bdf8,#0284c7);box-shadow:0 0 20px rgba(56,189,248,0.82)}
 .mp_cluster.is_saved .mp_cl_ring{background:radial-gradient(circle at 35% 30%,#60a5fa,#1d4ed8);box-shadow:0 0 16px rgba(59,130,246,0.72)}
 .mp_cluster.is_sentry .mp_cl_ring{background:radial-gradient(circle at 35% 30%,#c084fc,#6d28d9);box-shadow:0 0 14px rgba(168,85,247,0.68)}
 .mp_cluster.is_sel .mp_cl_ring{box-shadow:0 0 0 3px #facc15,0 0 24px rgba(250,204,21,0.9)}
 .mp_cl_num{font-size:13px}
 .mp_cl_sub{font-size:9px;color:#e0f2fe;font-weight:700}
 #map_region_bar{position:absolute;top:12px;left:14px;z-index:12;display:flex;gap:6px;flex-wrap:wrap;max-width:calc(100vw - 420px)}
 .mp_ctrl_box{position:absolute;right:14px;bottom:54px;z-index:12;display:flex;flex-direction:column;gap:5px}
 .mp_ctrl_btn{width:34px;height:34px;padding:0;display:flex;align-items:center;justify-content:center;background:rgba(15,23,38,0.92);border:1px solid #33486e;border-radius:9px;color:#e2eeff;font-size:16px;font-weight:700;box-shadow:0 4px 16px rgba(0,0,0,0.5)}
 .mp_ctrl_btn:hover{background:#1d64e8;border-color:#7dd3fc}
 #map_hover_card{position:absolute;z-index:25;display:none;gap:9px;align-items:center;width:265px;background:rgba(11,17,28,0.95);backdrop-filter:blur(12px);border:1px solid rgba(56,189,248,0.58);border-radius:11px;padding:8px;pointer-events:none;box-shadow:0 12px 32px rgba(0,0,0,0.72)}
 .mp_hv_img{width:76px;height:56px;border-radius:7px;object-fit:cover;background:#0a0f18;border:1px solid #283854;flex-shrink:0}
 .mp_hv_ph{display:flex;align-items:center;justify-content:center;font-size:20px;color:#64748b}
 .mp_hv_txt{min-width:0;display:flex;flex-direction:column;gap:3px}
 .mp_hv_t{font-weight:700;font-size:12.5px;color:#f1f7ff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .mp_hv_m{font-size:11px;color:#94a8c7;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .mp_hv_bdg{display:inline-block;background:rgba(14,165,233,0.24);color:#7dd3fc;border:1px solid rgba(56,189,248,0.55);border-radius:5px;padding:1px 6px;font-size:10.5px;font-weight:700}
 .mp_hv_bdg.raw{background:rgba(99,102,241,0.2);color:#c7d2fe;border-color:rgba(129,140,248,0.45)}
 #map_inspector{position:absolute;top:12px;right:14px;bottom:52px;width:360px;max-width:92vw;z-index:20;display:none;flex-direction:column;background:rgba(12,18,30,0.95);backdrop-filter:blur(16px);border:1px solid rgba(56,189,248,0.48);border-radius:14px;box-shadow:0 16px 46px rgba(0,0,0,0.78);overflow:hidden}
 .mpi_hdr{display:flex;align-items:flex-start;justify-content:space-between;gap:8px;padding:11px 13px;border-bottom:1px solid #22314a;background:rgba(17,25,40,0.96)}
 .mpi_title{font-weight:800;font-size:14.5px;color:#f4f9ff;line-height:1.3}
 .mpi_coords{font-size:11px;color:#7dd3fc;margin-top:3px;font-variant-numeric:tabular-nums}
 .mpi_close{padding:4px 9px;font-size:12px;background:#1c2638;border-color:#324566}
 .mpi_body{flex:1;overflow-y:auto;padding:11px 13px;display:flex;flex-direction:column;gap:8px}
 .mpi_thumb_wrap{position:relative;border-radius:9px;overflow:hidden;border:1px solid #2a3a56;background:#080c14}
 .mpi_thumb{display:block;width:100%;height:152px;object-fit:cover}
 .mpi_thumb_ph{display:flex;align-items:center;justify-content:center;color:#64748b;font-size:13px}
 .mpi_reason_tag{position:absolute;left:8px;bottom:8px;background:rgba(10,16,28,0.86);border:1px solid rgba(148,163,184,0.45);color:#e2e8f0;border-radius:7px;padding:2px 8px;font-size:11px;font-weight:600}
 .mpi_meta_row{display:flex;justify-content:space-between;font-size:11.5px;color:#9bb0cf}
 .mpi_sec_lbl{font-size:11.5px;color:#94a8c7;font-weight:600}
 .mpi_win_row{display:flex;gap:7px;align-items:center;font-size:11.5px;color:#9bb0cf}
 .mpi_actions{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:2px}
 .mpi_actions button{padding:7px 8px;font-size:12px}
 .mpi_stack_box{margin-top:6px;border-top:1px solid #22314a;padding-top:8px;display:flex;flex-direction:column;gap:5px}
 .mpi_stack_hdr{font-size:11.5px;color:#93c5fd}
 .mpi_stack_list{display:flex;flex-direction:column;gap:4px;max-height:190px;overflow-y:auto}
 .mpi_stack_item{display:flex;justify-content:space-between;gap:8px;padding:5px 8px;border-radius:7px;background:#152033;border:1px solid #263754;font-size:11.5px;cursor:pointer;color:#cbd5e1}
 .mpi_stack_item:hover{border-color:#38bdf8;color:#fff}
 .mpi_stack_item.on{background:rgba(14,165,233,0.22);border-color:#38bdf8;color:#e0f2fe;font-weight:700}
 .mpi_st_l{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .mpi_st_r{flex-shrink:0;color:#94a3b8;font-variant-numeric:tabular-nums}
 #map_bottom_bar{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:6px 14px;background:rgba(11,16,26,0.96);border-top:1px solid #22314a;font-size:11.5px;color:#9bb0cf;z-index:10;flex-wrap:wrap}
 .mp_legend{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
 .mp_leg_dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:middle}
 #mode_panel{position:absolute;right:14px;top:12px;box-sizing:border-box;max-width:calc(100vw - 336px);background:rgba(14,19,29,0.90);backdrop-filter:blur(12px);padding:7px 10px;border-radius:12px;border:1px solid rgba(95,160,255,0.32);z-index:18;display:flex;flex-direction:column;gap:5px;box-shadow:0 8px 28px rgba(0,0,0,0.48)}
 .mode_row{display:flex;gap:5px;align-items:center;flex-wrap:wrap;justify-content:flex-end}
 .m_btn{background:#1c2434;color:#d6e2f5;border:1px solid #32415c;border-radius:8px;padding:4px 8px;font-size:11.5px;cursor:pointer;font-weight:600}
 .m_btn.active{background:linear-gradient(135deg,#1967e5,#2088ff);color:#fff;border-color:#6cb0ff;box-shadow:0 0 12px rgba(35,130,255,0.45)}
 .dir_btn{background:linear-gradient(135deg,#0f766e,#10b981);color:#fff;border:1px solid #5eead4;border-radius:8px;padding:4px 9px;font-size:11.5px;cursor:pointer;font-weight:700;box-shadow:0 0 12px rgba(16,185,129,0.32)}
 .dir_btn:hover{filter:brightness(1.12)}
 .t_chip{background:#192130;color:#9eb2ce;border:1px solid #2d3b54;border-radius:7px;padding:3px 9px;font-size:11.5px;cursor:pointer;user-select:none;transition:0.15s}
 .t_chip:hover{border-color:#5b8ff9;color:#e6f0ff}
 .t_chip.on{background:rgba(28,175,118,0.22);color:#65f7b7;border-color:rgba(82,235,168,0.55)}
 #upgrade_banner{position:absolute;top:14px;left:50%;transform:translateX(-50%);background:rgba(15,23,42,0.92);backdrop-filter:blur(12px);border:1px solid rgba(56,189,248,0.55);border-radius:12px;padding:7px 14px;z-index:22;display:none;align-items:center;gap:10px;box-shadow:0 8px 26px rgba(0,0,0,0.55);font-size:12.5px}
 #clip_drawer{position:absolute;top:12px;right:14px;bottom:72px;width:560px;max-width:95vw;background:rgba(12,17,27,0.96);backdrop-filter:blur(18px);border:1px solid rgba(95,165,255,0.42);border-radius:15px;z-index:40;display:none;flex-direction:column;box-shadow:0 18px 52px rgba(0,0,0,0.82);overflow:hidden}
 .cd_hdr{display:flex;align-items:center;justify-content:space-between;padding:12px 15px;border-bottom:1px solid #24324a;background:rgba(18,25,38,0.95)}
 .cd_bar{display:flex;gap:7px;padding:10px 14px;border-bottom:1px solid #1f2a3e;align-items:center}
 .cd_inp{flex:1;background:#0d131f;color:#eef4ff;border:1px solid #30415f;border-radius:8px;padding:6px 10px;font-size:12.5px;outline:none;user-select:text;-webkit-user-select:text}
 .cd_inp:focus{border-color:#4b96ff}
 .cd_tabs{display:flex;gap:6px;padding:8px 14px;flex-wrap:wrap;border-bottom:1px solid #1f2a3e;align-items:center}
 .cat_pill{background:#182234;color:#a8bbd8;border:1px solid #2b3a55;border-radius:999px;padding:3px 10px;font-size:11.5px;cursor:pointer;font-weight:600}
 .cat_pill.on{background:#1b6ef3;color:#fff;border-color:#70aeff}
 .cd_opts{display:flex;gap:8px;padding:8px 14px;border-bottom:1px solid #1f2a3e;align-items:center;flex-wrap:wrap;font-size:12px;color:#a9bad4}
 .cd_sel{background:#111928;color:#e5eefc;border:1px solid #2e3e5c;border-radius:7px;padding:4px 7px;font-size:12px;outline:none}
 #clip_list{flex:1;overflow-y:auto;padding:10px 13px;display:flex;flex-direction:column;gap:9px}
 .ev_card{display:flex;gap:11px;background:rgba(21,29,44,0.88);border:1px solid #2a3954;border-radius:11px;padding:10px 11px;transition:0.15s}
 .ev_card:hover{border-color:#4d88eb;background:rgba(25,35,54,0.95)}
 .ev_card.is_cur{border-color:#34d399;box-shadow:0 0 0 1px rgba(52,211,153,0.35)}
 .ev_thumb{width:88px;height:64px;border-radius:8px;background:#0c111b;border:1px solid #2a3750;object-fit:cover;flex-shrink:0;display:flex;align-items:center;justify-content:center;color:#5c7196;font-size:20px}
 .ev_body{flex:1;min-width:0;display:flex;flex-direction:column;gap:5px}
 .ev_top{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
 .ev_title{font-weight:700;font-size:13.5px;color:#f2f7ff}
 .bdg_3d{background:rgba(16,185,129,0.2);color:#5ef2b8;border:1px solid rgba(52,211,153,0.5);border-radius:6px;padding:1px 7px;font-size:11px;font-weight:600}
 .bdg_nsr{background:rgba(14,165,233,0.24);color:#7dd3fc;border:1px solid rgba(56,189,248,0.65);border-radius:6px;padding:1px 7px;font-size:11px;font-weight:700}
 .bdg_fast{background:rgba(56,189,248,0.18);color:#7dd3fc;border:1px solid rgba(56,189,248,0.45);border-radius:6px;padding:1px 7px;font-size:11px;font-weight:600}
 .bdg_cur{background:#059669;color:#fff;border-radius:6px;padding:1px 7px;font-size:11px;font-weight:700}
 .ev_meta{font-size:11.5px;color:#93a6c4;display:flex;gap:10px;flex-wrap:wrap}
 .ev_act{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-top:2px}
 .btn_3d_go{background:linear-gradient(135deg,#1d64e8,#6d32c7);border-color:#7c69ef;color:#fff;padding:4px 9px;font-size:11.5px;font-weight:600;border-radius:7px}
 .btn_nsr_go{background:linear-gradient(135deg,#0284c7,#0ea5e9,#10b981);border-color:#7dd3fc;color:#fff;padding:4px 9px;font-size:11.5px;font-weight:700;border-radius:7px}
 .btn_fast_go{background:#1d2b42;border-color:#3a527a;color:#cce0ff;padding:4px 9px;font-size:11.5px;font-weight:600;border-radius:7px}
 .btn_cache_go{background:linear-gradient(135deg,#059669,#10b981);border-color:#6ee7b7;color:#fff;padding:4px 9px;font-size:11.5px;font-weight:700;border-radius:7px}
 #build_modal{position:absolute;inset:0;background:rgba(7,10,16,0.84);backdrop-filter:blur(8px);z-index:55;display:none;align-items:center;justify-content:center}
 .bm_box{width:460px;max-width:90vw;background:#121a29;border:1px solid rgba(90,160,255,0.48);border-radius:15px;padding:20px 24px;box-shadow:0 16px 48px rgba(0,0,0,0.8)}
 .bm_bar_bg{width:100%;height:10px;background:#0b101a;border-radius:999px;overflow:hidden;border:1px solid #263552;margin:12px 0 8px}
 .bm_bar_fg{height:100%;width:6%;background:linear-gradient(90deg,#2563eb,#06b6d4,#10b981);transition:width 0.35s ease}
 #target_card{position:absolute;left:16px;bottom:74px;background:rgba(14,20,32,0.93);backdrop-filter:blur(12px);border:1px solid rgba(255,205,70,0.72);border-radius:12px;padding:10px 14px;z-index:18;display:none;min-width:305px;box-shadow:0 8px 28px rgba(0,0,0,0.65)}
 #target_card .tc_hdr{display:flex;justify-content:space-between;align-items:center;font-weight:700;color:#ffd859;font-size:13px;margin-bottom:6px}
 #target_card .tc_grid{display:grid;grid-template-columns:1fr 1fr;gap:4px 12px;font-size:12px;color:#dbe6f6;font-variant-numeric:tabular-nums}
 #bar{position:absolute;left:0;right:0;bottom:0;height:62px;display:flex;gap:7px;align-items:center;padding:0 14px;background:#131720;border-top:1px solid #252d3d;z-index:20}
 button{background:#212838;color:#edf2fa;border:1px solid #333f58;border-radius:8px;padding:7px 11px;font-size:12.5px;cursor:pointer;white-space:nowrap;transition:0.15s}
 button:hover{background:#2968e0;border-color:#538df7}
 button.active{background:#1d64e8;border-color:#5c97ff}
 button.ai_btn{background:linear-gradient(135deg,#1d56c9,#6d32c7);border-color:#8762ec;font-weight:600}
 button.ai_btn:hover{filter:brightness(1.15)}
 input[type=range]{flex:1;accent-color:#2e7cf6;cursor:pointer}
 #info{min-width:245px;text-align:right;font-variant-numeric:tabular-nums;color:#a8b5ca;font-size:12px}
</style>
</head>
<body>
<div id="main_stage">
  <div id="canvas_wrap">
    <div id="loading">
      <div class="spin"></div>
      <div id="load_txt">正在将 8K 实景立面、240m 超清路面与实车贴图加载至本地显卡显存...</div>
    </div>
    <div id="split_curtain">
      <div id="split_line"><div id="split_knob">◀ 拖拽对比 ▶</div></div>
      <div id="split_tag_l" class="split_tag">左侧: 🎨 NeuralSRender 5B</div>
      <div id="split_tag_r" class="split_tag" onclick="cycleSplitRightMode()" title="点击切换右侧对比基准">右侧: 📷 原始实拍投影 (点击切换)</div>
    </div>
    <div id="junction_pill">↰ 路口自动鸟瞰展开</div>
    <div id="drive_hud">🎮 自由试驾 · WASD/方向键驾驶 · 点击路面自动前往 · C换车 · F退出</div>
    <div id="difix_overlay">
      <div id="difix_cmp_box">
        <img id="difix_img" alt="Difix3D+ Enhanced">
        <div id="difix_raw_clip"><img id="difix_raw_img" alt="Original WebGL"></div>
        <div id="difix_div"></div>
        <span class="difix_lbl" style="left:10px">左侧: 实时 3D 渲染</span>
        <span class="difix_lbl" style="right:10px;border-color:rgba(167,139,250,0.65);color:#ddd6fe">右侧: ✨ Difix3D+ 神经超分</span>
      </div>
      <div>
        <button onclick="document.getElementById('difix_overlay').style.display='none'">返回实时 60FPS WebGL 自由交互 (ESC)</button>
      </div>
    </div>
  </div>
  <div id="raw_wrap">
    <div id="raw_stage_box">
      <video id="raw_vid" src="/raw_4cam.mp4" muted loop playsinline preload="auto"></video>
      <canvas id="ai_canvas"></canvas>
    </div>
  </div>
</div>

<div id="hud">
  <div class="hud_top">
    <div class="spd" id="hud_spd">26</div>
    <div class="unit">km/h<br>P R N <span class="gear_d">D</span></div>
    <div style="margin-left:auto;text-align:right">
      <span class="pill">FSD v15 · 实景 GPU 直驱</span>
      <div id="hud_title" style="font-size:12px;color:#d6dfee;margin-top:3px">北京 · 交大东路 (20s / 240m 全走廊)</div>
    </div>
  </div>
  <div id="gpu_badge" class="gpu_tag">GPU: 检测中...</div>
  <div id="hud_geo_btn" class="geo_tag" onclick="toggleMapMode(true, true)" title="点击在地图上查看当前位置并选择行车记录">📍 地图定位</div>
  <div style="font-size:11px;color:#98a6be;margin-top:4px">拖拽: 360°环绕 | M键: 地图选片 | F键: 自由试驾 | C键: 换车 | G键: 分屏 | O键: 列表</div>
</div>

<div id="upgrade_banner">
  <span>⚡ 当前为 <b>四路原片 + 36Hz SEI 遥测极速直放</b> 模式</span>
  <button class="btn_3d_go" onclick="upgradeCurrentWindowTo3D()">🚀 将当前时间段 (16s) 升级重建为 3D FSD 实景世界 + AI 识别</button>
</div>

<div id="mode_panel">
  <div class="mode_row">
    <button id="btn_open_map" class="map_btn" onclick="toggleMapMode(true)" title="M键：打开交互式 2D/2.5D 地图模型，在地图上选择行车记录">🗺️ 地图选片 (M)</button>
    <button id="btn_open_drawer" class="dir_btn" onclick="toggleClipDrawer()">📂 列表选片</button>
    <button id="vm_3d" class="m_btn active" onclick="setViewMode('3d')">🌐 3D FSD世界</button>
    <button id="vm_split" class="m_btn" onclick="setViewMode('split')">🔀 3D + 原始视频AI画线</button>
    <button id="vm_raw" class="m_btn" onclick="setViewMode('raw')">📹 原始视频AI识别全屏</button>
    <button id="btn_nsr_page" class="m_btn" style="background:linear-gradient(135deg,#0f766e,#0ea5e9);border-color:#38bdf8;color:#fff" onclick="location.href='/nsr'">🌟 NeuralSRender 5B</button>
    <button id="btn_mrv_page" class="m_btn" style="background:linear-gradient(135deg,#065f46,#059669);border-color:#34d399;color:#fff" onclick="location.href='/mrv'">🧪 Route A VACE</button>
    <button id="btn_tech_doc" class="m_btn" style="background:linear-gradient(135deg,#312e81,#4f46e5);border-color:#818cf8;color:#fff" onclick="openTechPage()">📖 技术与模型说明</button>
  </div>
  <div class="mode_row">
    <span style="font-size:11.5px;color:#8fa3c0">AI感知层:</span>
    <span id="tg_lanes" class="t_chip" onclick="toggleLayer('lanes',this)">🛣️ YOLOPv2车道线</span>
    <span id="tg_contours" class="t_chip on" onclick="toggleLayer('contours',this)">✨ AI分割轮廓</span>
    <span id="tg_boxes3d" class="t_chip" onclick="toggleLayer('boxes3d',this)">📦 3D朝向框</span>
    <span id="tg_vggt" class="t_chip on" style="display:none" onclick="toggleVggtMode(this)" title="切换纯 Meta VGGT-1B 实景三维点云 vs 混合街墙网格">🧠 VGGT-1B 纯模型3D几何</span>
    <span id="tg_inurec" class="t_chip on" style="display:none;border-color:rgba(163,230,53,0.75);color:#bef264;background:rgba(77,124,15,0.28);font-weight:700" onclick="toggleInurec(this)" title="0ms 切换英伟达官方 Instant-NuRec 真3DGS 高斯泼溅 (无纸盒墙)">⚡ NVIDIA Instant-NuRec 真3DGS</span>
    <span id="tg_hybrid" class="t_chip" style="display:none;border-color:rgba(250,204,21,0.75);color:#fde047;background:rgba(113,63,18,0.28);font-weight:700" onclick="toggleHybrid(this)" title="0ms 融合模式: NeuralSRender 5B 超清路面标线 + Instant-NuRec 真3D树木/建筑/龙门架 (无纸盒墙)">⚡+🎨 混合(超清路面+3DGS立体)</span>
    <span id="tg_nsr_bake" class="t_chip on" style="display:none;border-color:rgba(56,189,248,0.65);color:#7dd3fc" onclick="toggleNsrBake(this)" title="0ms 一键切换 NeuralSRender 5B 神经重烘焙贴图 vs 原始相机贴图">🎨 NeuralSRender 5B 神经烘焙材质</span>
    <span id="tg_split_curtain" class="t_chip" style="border-color:rgba(56,189,248,0.55);color:#bae6fd" onclick="toggleSplitCurtain(this)" title="G键：同屏双通道卷帘对比 NeuralSRender 5B vs 原始相机投影 / 3DGS">🌗 分屏对比 (G)</span>
    <span id="tg_auto_junc" class="t_chip on" style="border-color:rgba(52,211,153,0.55);color:#6ee7b7" onclick="toggleAutoJunction(this)" title="J键：接近大弯道/路口时自动平滑拉高鸟瞰视角并点亮空中转向箭头">🦅 路口自动鸟瞰</span>
    <span id="tg_car_model" class="t_chip" style="border-color:rgba(167,139,250,0.65);color:#ddd6fe" onclick="cycleCarModel(this)" title="C键：0ms 切换 4 款特斯拉 3D 车模（Model Y / Model 3 / Model S Plaid / Cybertruck）">🚗 Model Y 深海蓝 (C)</span>
    <span id="tg_free_drive" class="t_chip" style="border-color:rgba(52,211,153,0.65);color:#a7f3d0" onclick="toggleFreeDrive(this)" title="F键：进入 3D 实景自由试驾（WASD/方向键驾驶 + 点击路面 Tap-to-Go 自动导航 + 走廊软边界防穿帮）">🎮 自由试驾 (F)</span>
    <span id="btn_nsr_upgrade" class="t_chip" style="display:none;border-color:rgba(56,189,248,0.68);color:#e0f2fe;background:linear-gradient(135deg,#0369a1,#0284c7);font-weight:600" onclick="upgradeCurrentClipToNsr()" title="调用 NeuralSRender 5B 对当前片段执行多段静态神经重烘焙并升级为写实3D世界">🌟 升级神经烘焙3D</span>
    <span id="tg_camzoom" class="t_chip" onclick="cycleSingleCam(this)" title="切换四路全景或单路高清放大">🔍 四路全景</span>
  </div>
</div>

<div id="clip_drawer">
  <div class="cd_hdr">
    <div>
      <div style="font-weight:700;font-size:14.5px;color:#f5f9ff">📂 特斯拉行车记录仪目录扫描与视频播放</div>
      <div id="scan_stat" style="font-size:11.5px;color:#7ee7b8;margin-top:2px">点击扫描自动识别 SavedClips / RecentClips / SentryClips 四路录像</div>
    </div>
    <div style="display:flex;gap:6px">
      <button class="map_btn" onclick="toggleClipDrawer(false);toggleMapMode(true)" style="padding:5px 10px">🗺️ 地图选片</button>
      <button onclick="toggleClipDrawer(false)" style="padding:5px 10px">✕ 关闭</button>
    </div>
  </div>
  <div class="cd_bar">
    <input id="dir_inp" class="cd_inp" type="text" value="F:\TeslaCam" placeholder="输入行车记录仪目录路径 (如 F:\TeslaCam)..." onkeydown="if(event.key==='Enter')scanDirectory()">
    <button id="btn_scan_dir" onclick="scanDirectory()" style="background:#1c64e8;border-color:#5b96ff;font-weight:600">🔄 扫描目录</button>
  </div>
  <div class="cd_tabs">
    <span class="cat_pill on" data-cat="all" onclick="setClipCat('all',this)">全部</span>
    <span class="cat_pill" data-cat="cached" onclick="setClipCat('cached',this)">⭐ 已缓存</span>
    <span class="cat_pill" data-cat="saved" onclick="setClipCat('saved',this)">📌 SavedClips</span>
    <span class="cat_pill" data-cat="recent" onclick="setClipCat('recent',this)">🕒 RecentClips</span>
    <span class="cat_pill" data-cat="sentry" onclick="setClipCat('sentry',this)">🛡️ SentryClips</span>
  </div>
  <div class="cd_opts">
    <input id="clip_search" class="cd_inp" type="text" placeholder="🔍 搜索城市 / 街道 / 日期 / 鸣笛 (如: 来广营, 北清路, 京哈高速)..." oninput="renderClipList()">
    <span>3D起始:</span>
    <select id="sel_start_sec" class="cd_sel">
      <option value="0">0s (片头)</option>
      <option value="6" selected>6s (推荐)</option>
      <option value="15">15s</option>
      <option value="25">25s</option>
      <option value="35">35s</option>
      <option value="42">42s</option>
    </select>
    <span>时长:</span>
    <select id="sel_dur_sec" class="cd_sel">
      <option value="12">12s (快速3D重建)</option>
      <option value="16" selected>16s (推荐时长)</option>
      <option value="20">20s (完整走廊)</option>
    </select>
  </div>
  <div id="clip_list"></div>
</div>

<div id="map_overlay">
  <div id="map_topbar">
    <button class="m_btn" onclick="toggleMapMode(false)" style="background:#1c2940;border-color:#4b6796;color:#e8f2ff">← 返回 3D 世界 (M)</button>
    <div class="mp_brand">🗺️ 行车记录地图模型</div>
    <div class="mp_sep"></div>
    <input id="mp_dir_inp" class="cd_inp" style="max-width:170px;flex:0 1 170px" type="text" value="F:\TeslaCam" placeholder="F:\TeslaCam" onkeydown="if(event.key==='Enter')syncAndScanFromMap()">
    <button id="mp_scan_btn" class="m_btn" onclick="syncAndScanFromMap()" style="background:#1c64e8;border-color:#5b96ff;color:#fff">🔄 扫描</button>
    <input id="mp_search_inp" class="cd_inp" style="max-width:210px;flex:1 1 150px" type="text" placeholder="🔍 搜街道/城市/日期 (如 交大东路, 昌图)..." oninput="onMapSearch(this.value)">
    <div class="mp_sep"></div>
    <span class="mp_pill on" data-mcat="all" onclick="setMapCat('all',this)">全部</span>
    <span class="mp_pill" data-mcat="cached" onclick="setMapCat('cached',this)">🌟 已建3D</span>
    <span class="mp_pill" data-mcat="saved" onclick="setMapCat('saved',this)">📌 驾驶保存</span>
    <span class="mp_pill" data-mcat="sentry" onclick="setMapCat('sentry',this)">🛡️ 哨兵</span>
    <div class="mp_sep"></div>
    <div style="display:flex;gap:5px;align-items:center">
      <span id="mp_st_dark" class="mp_pill on" onclick="setMapStyle('dark',this)">🌙 暗黑导航</span>
      <span id="mp_st_sat" class="mp_pill" onclick="setMapStyle('sat',this)">🛰️ 卫星实景</span>
      <span id="mp_st_std" class="mp_pill" onclick="setMapStyle('std',this)">🗺️ 标准</span>
      <span id="mp_tg_25d" class="mp_pill on" onclick="toggleMap25D(this)" title="切换 2.5D 倾斜立体地图模型 vs 2D 平面地图">📐 2.5D立体</span>
      <span id="mp_tg_route" class="mp_pill on" onclick="toggleMapRoute(this)" title="按时间顺序连接驾驶保存点">〰️ 行程连线</span>
    </div>
    <button class="dir_btn" style="margin-left:auto" onclick="toggleMapMode(false);toggleClipDrawer(true)">📂 列表视图</button>
  </div>
  <div id="map_viewport">
    <div id="map_plane" class="map_plane">
      <canvas id="map_tile_canvas" class="map_canvas style_dark"></canvas>
      <canvas id="map_ov_canvas" class="map_overlay_canvas"></canvas>
      <div id="map_markers" class="map_markers"></div>
    </div>
    <div id="map_region_bar"></div>
    <div id="map_hover_card"></div>
    <div id="map_inspector"></div>
    <div class="mp_ctrl_box">
      <button class="mp_ctrl_btn" onclick="mapZoomStep(1)" title="放大">+</button>
      <button class="mp_ctrl_btn" onclick="mapZoomStep(-1)" title="缩小">−</button>
      <button class="mp_ctrl_btn" onclick="mapLocateCurrent()" title="定位到当前 3D 场景" style="font-size:14px">🎯</button>
    </div>
  </div>
  <div id="map_bottom_bar">
    <div id="map_status_txt">正在准备行车记录地理索引...</div>
    <div class="mp_legend">
      <span><i class="mp_leg_dot" style="background:#34d399;box-shadow:0 0 6px #34d399"></i>当前播放</span>
      <span><i class="mp_leg_dot" style="background:#06b6d4;box-shadow:0 0 6px #38bdf8"></i>已建3D/神经烘焙</span>
      <span><i class="mp_leg_dot" style="background:#3b82f6"></i>SavedClips 驾驶保存</span>
      <span><i class="mp_leg_dot" style="background:#a855f7"></i>SentryClips 哨兵</span>
      <span id="map_coord_txt" style="color:#7dd3fc;font-variant-numeric:tabular-nums;margin-left:6px">40.0400°N, 116.4300°E · GCJ-02</span>
    </div>
  </div>
</div>

<div id="build_modal">
  <div class="bm_box">
    <div style="display:flex;align-items:center;gap:10px">
      <div class="spin" style="margin:0;width:22px;height:22px"></div>
      <div id="bm_title" style="font-weight:700;font-size:14.5px;color:#f2f7ff">正在使用本地 RTX GPU 处理行车记录仪视频...</div>
    </div>
    <div class="bm_bar_bg"><div id="bm_fill" class="bm_bar_fg"></div></div>
    <div style="display:flex;justify-content:space-between;font-size:12px;color:#9cb2d1">
      <span id="bm_msg">正在初始化...</span>
      <span id="bm_pct" style="font-weight:700;color:#65f7b7">5%</span>
    </div>
  </div>
</div>

<div id="target_card">
  <div class="tc_hdr">
    <span id="tc_title">🎯 已锁定目标 #3</span>
    <span style="cursor:pointer;color:#9bb0cf;font-size:12px" onclick="clearSelectedTarget()">✕ 取消</span>
  </div>
  <div class="tc_grid" id="tc_body"></div>
</div>

<div id="bar">
  <button id="pl">⏸ 暂停</button>
  <input id="sl" type="range" min="0" max="719" value="180">
  <button id="btn_default" class="active" onclick="setPreset(0,10.6,12.7,0,10.8,this)">FSD v15 默认</button>
  <button id="btn_left38" onclick="setPreset(38,9.5,16.5,0,5.0,this)">左后 38° 环绕</button>
  <button id="btn_front142" onclick="setPreset(-138,8.8,19.5,0,3.0,this)">前斜 138° 迎面</button>
  <button id="btn_birdeye" onclick="setPreset(0,64.0,24.0,0,20.0,this)">64m 卫星鸟瞰</button>
  <button id="btn_difix" class="ai_btn" onclick="runDifixCurrentView()">✨ Difix3D+ 超分当前帧</button>
  <span id="info">Initializing WebGL2...</span>
</div>

<script src="/static/three.min.js"></script>
<script src="/static/dashcam_map.js"></script>
<script>
(async function(){
  const wrap = document.getElementById('canvas_wrap');
  const loadBox = document.getElementById('loading');
  const loadTxt = document.getElementById('load_txt');
  const infoEl = document.getElementById('info');
  const gpuBadge = document.getElementById('gpu_badge');
  const hudSpd = document.getElementById('hud_spd');
  const sl = document.getElementById('sl');
  const pl = document.getElementById('pl');

  // 1. Initialize WebGL2 Renderer with High-Performance Discrete NVIDIA RTX GPU Preference + 4x MSAA!
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: true
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  wrap.appendChild(renderer.domElement);

  const gl = renderer.getContext();
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const gpuName = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  gpuBadge.textContent = '显卡直驱已激活: ' + gpuName;
  const maxAniso = renderer.capabilities.getMaxAnisotropy();

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0.775, 0.798, 0.828);
  const camera = new THREE.PerspectiveCamera(47.0, wrap.clientWidth / Math.max(1, wrap.clientHeight), 0.45, 320.0);

  window.addEventListener('resize', () => {
    renderer.setSize(wrap.clientWidth, wrap.clientHeight);
    camera.aspect = wrap.clientWidth / Math.max(1, wrap.clientHeight);
    camera.updateProjectionMatrix();
  });

  const urlParams = new URLSearchParams(location.search);
  const activeClipId = urlParams.get('clip') || 'default_jiaoda';
  const initViewParam = urlParams.get('view') || '';
  const clipQ = '?clip=' + encodeURIComponent(activeClipId);
  document.getElementById('raw_vid').src = '/raw_4cam.mp4' + clipQ;

  // 2. Fetch Packed Binary Geometry + Scene Manifest + High-Res 8K/4K Textures in Parallel!
  loadTxt.textContent = '正在高速传输三维几何缓冲与实景立面 / 路面 / 实车图集至显卡 VRAM...';
  const texLoader = new THREE.TextureLoader();
  const loadTex = (url, repX=false) => new Promise((res, rej) => {
    texLoader.load(url, t => {
      t.flipY = false; // Exact 1:1 UV match with ModernGL!
      t.anisotropy = maxAniso;
      t.wrapS = repX ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
      t.wrapT = THREE.ClampToEdgeWrapping;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.magFilter = THREE.LinearFilter;
      t.needsUpdate = true;
      res(t);
    }, undefined, rej);
  });

  const [metaResp, binResp, rawAiResp, texFacL, texFacR, texOrthoHD, texOrthoWide, texSky, texVehAtlas] = await Promise.all([
    fetch('/world_scene.json' + clipQ).then(r => r.json()),
    fetch('/world_pack.bin' + clipQ).then(r => r.arrayBuffer()),
    fetch('/raw_ai_overlay.json' + clipQ).then(r => r.ok ? r.json() : null).catch(() => null),
    loadTex('/tex/facade_left_8k.png' + clipQ),
    loadTex('/tex/facade_right_8k.png' + clipQ),
    loadTex('/tex/ortho_corridor_hd.png' + clipQ),
    loadTex('/tex/ortho_wide.png' + clipQ),
    loadTex('/tex/sky_far_pano_4k.png' + clipQ, true),
    loadTex('/tex/vehicles_mega_atlas.jpg' + clipQ + '&v=' + Date.now())
  ]);

  const M = metaResp;
  let texNsrFacL = null, texNsrFacR = null, texNsrOrthoHD = null, texNsrSky = null;
  let texInurecSky = null, inurecBin = null;
  let nsrBakeOn = !!M.has_nsr_bake;
  let inurecOn = !nsrBakeOn && !!M.has_inurec;
  let hybridOn = false;
  let pureVggtMode = !!M.has_vggt_world && !nsrBakeOn && !inurecOn;
  let splitCurtainOn = false;
  let splitRatio = 0.50;
  let splitRightMode = M.has_nsr_bake ? 'raw' : (M.has_inurec ? 'inurec' : 'raw');
  let autoJunctionOn = true;
  let userCamOverride = false;
  if (M.has_nsr_bake) {
    const vTag = '&v=' + Date.now();
    [texNsrFacL, texNsrFacR, texNsrOrthoHD, texNsrSky] = await Promise.all([
      loadTex('/tex/nsr/facade_left_8k.png' + clipQ + vTag),
      loadTex('/tex/nsr/facade_right_8k.png' + clipQ + vTag),
      loadTex('/tex/nsr/ortho_corridor_hd.png' + clipQ + vTag),
      loadTex('/tex/nsr/sky_far_pano_4k.png' + clipQ + vTag, true),
    ]);
    const nsrChip = document.getElementById('tg_nsr_bake');
    if (nsrChip) { nsrChip.style.display = 'inline-flex'; nsrChip.classList.toggle('on', nsrBakeOn); }
  } else if (!M.is_fast_preview && M.clip_prefix && M.clip_id !== 'default_jiaoda') {
    const upgBtn = document.getElementById('btn_nsr_upgrade');
    if (upgBtn) upgBtn.style.display = 'inline-flex';
  }
  if (M.has_inurec) {
    const vTag = '&v=' + Date.now();
    [inurecBin, texInurecSky] = await Promise.all([
      fetch('/inurec_splats.bin' + clipQ + vTag).then(r => r.arrayBuffer()),
      loadTex('/tex/inurec_sky_pano.png' + clipQ + vTag, true),
    ]);
    const inuChip = document.getElementById('tg_inurec');
    if (inuChip) {
      inuChip.style.display = 'inline-flex';
      inuChip.classList.toggle('on', inurecOn);
      inuChip.textContent = `⚡ Instant-NuRec 真3DGS (${Math.round((M.inurec_count||0)/1000)}K)`;
    }
    const hybChip = document.getElementById('tg_hybrid');
    if (hybChip) {
      hybChip.style.display = 'inline-flex';
      hybChip.classList.toggle('on', hybridOn);
    }
  }
  const activeFogArr = (inurecOn && M.inurec_fog_col) ? M.inurec_fog_col : ((M.has_nsr_bake && nsrBakeOn && M.nsr_fog_col) ? M.nsr_fog_col : M.fog_col);
  sl.max = Math.max(0, M.ego_frames.length - 1);
  document.getElementById('hud_title').textContent = M.scene_title || '北京 · 交大东路 (20s / 240m 全走廊)';
  const hudGeoBtn = document.getElementById('hud_geo_btn');
  if (hudGeoBtn && typeof M.clip_lat === 'number' && typeof M.clip_lon === 'number') {
    hudGeoBtn.textContent = `📍 ${M.clip_lat.toFixed(4)}°N, ${M.clip_lon.toFixed(4)}°E · 地图选片 ↗`;
    hudGeoBtn.style.display = 'inline-block';
  }
  scene.background = new THREE.Color(activeFogArr[0], activeFogArr[1], activeFogArr[2]);
  if (M.is_fast_preview && M.clip_prefix) {
    document.getElementById('upgrade_banner').style.display = 'flex';
  }
  const fogCol = new THREE.Vector3(activeFogArr[0], activeFogArr[1], activeFogArr[2]);
  const uEgoPos = { value: new THREE.Vector3(0, 0, 18) };

  // Helper to slice Float32Array / Uint32Array from `binResp`
  const f32 = (info) => new Float32Array(binResp, info.offset, info.length);
  const u32 = (info) => new Uint32Array(binResp, info.offset, info.length);

  // =========================================================================
  // 3. EXACT PORT OF OUR CUSTOM GLSL SHADERS TO WEBGL / THREE.JS ON RTX GPU
  // =========================================================================

  // A) Real-Photo 4K Sky & Far-Horizon Dome (with Day / Dusk / Night adaptation!)
  const skyGeo = new THREE.SphereGeometry(265.0, 48, 24);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      u_sky_pano: { value: (nsrBakeOn && texNsrSky) ? texNsrSky : texSky },
      u_fog_col: { value: fogCol },
      u_has_pano: { value: M.has_sky_pano ? 1.0 : 0.0 },
      u_ego_pos: uEgoPos
    },
    vertexShader: `
      varying vec3 v_dir;
      uniform vec3 u_ego_pos;
      void main() {
        v_dir = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position + u_ego_pos, 1.0);
      }
    `,
    fragmentShader: `
      varying vec3 v_dir;
      uniform sampler2D u_sky_pano;
      uniform vec3 u_fog_col;
      uniform float u_has_pano;
      void main() {
        vec3 dir = normalize(v_dir);
        float az = atan(dir.x, dir.z);
        float el = asin(clamp(dir.y, -1.0, 1.0));
        float u_p = fract(az / 6.2831853 + 0.5);
        float v_p = clamp((1.1170107 - el) / 1.2217305, 0.002, 0.998);
        vec3 pano = texture2D(u_sky_pano, vec2(u_p, v_p)).rgb;
        float sky_lum = dot(u_fog_col, vec3(0.3333));
        vec3 zenith = mix(u_fog_col * 0.55, vec3(0.58, 0.66, 0.77), smoothstep(0.14, 0.62, sky_lum));
        vec3 base_sky = mix(u_fog_col, zenith, smoothstep(0.0, 0.45, max(dir.y, 0.0)));
        float w_p = smoothstep(-0.085, -0.008, el) * (1.0 - 0.35 * smoothstep(0.45, 0.85, el)) * u_has_pano;
        vec3 col = mix(base_sky, pano, w_p * 0.86);
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
      }
    `
  });
  const skyMesh = new THREE.Mesh(skyGeo, skyMat);
  skyMesh.frustumCulled = false;
  skyMesh.renderOrder = -10;
  scene.add(skyMesh);

  // B) Dual-Resolution 2.34cm/px Extended 240m Corridor + Wide Ground Orthophoto
  const [wx0, wx1, wz0, wz1] = M.wide_ortho_bounds;
  const padG = 200.0;
  const gx0 = wx0 - padG, gx1 = wx1 + padG, gz0 = wz0 - padG, gz1 = wz1 + padG;
  const groundGeo = new THREE.BufferGeometry();
  groundGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
    gx0,0,gz0, gx1,0,gz0, gx1,0,gz1,  gx0,0,gz0, gx1,0,gz1, gx0,0,gz1
  ]), 3));
  const groundMat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      u_wide: { value: texOrthoWide },
      u_hd: { value: (nsrBakeOn && texNsrOrthoHD) ? texNsrOrthoHD : texOrthoHD },
      u_wide_b: { value: new THREE.Vector4(wx0, wx1, wz0, wz1) },
      u_hd_b: { value: new THREE.Vector4(...((nsrBakeOn && M.nsr_ortho_bounds) ? M.nsr_ortho_bounds : M.hd_ortho_bounds)) },
      u_ego_pos: uEgoPos,
      u_fog_col: { value: fogCol },
      u_fog_start: { value: M.fog_start },
      u_fog_end: { value: M.fog_end }
    },
    vertexShader: `
      varying vec3 v_wp;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        v_wp = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      varying vec3 v_wp;
      uniform sampler2D u_wide;
      uniform sampler2D u_hd;
      uniform vec4 u_wide_b;
      uniform vec4 u_hd_b;
      uniform vec3 u_ego_pos;
      uniform vec3 u_fog_col;
      uniform float u_fog_start;
      uniform float u_fog_end;
      float hash2(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      void main() {
        float gr = (hash2(floor(v_wp.xz * 20.0)) - 0.5) * 0.024;
        vec3 col = vec3(0.455, 0.465, 0.482) + vec3(gr);
        float wu = (v_wp.x - u_wide_b.x) / (u_wide_b.y - u_wide_b.x);
        float wv = (v_wp.z - u_wide_b.z) / (u_wide_b.w - u_wide_b.z);
        if (wu > 0.002 && wu < 0.998 && wv > 0.002 && wv < 0.998) {
          vec4 wc = texture2D(u_wide, vec2(wu, wv));
          col = mix(col, wc.rgb, smoothstep(0.15, 0.85, wc.a));
        }
        float hu = (v_wp.x - u_hd_b.x) / (u_hd_b.y - u_hd_b.x);
        float hv = (v_wp.z - u_hd_b.z) / (u_hd_b.w - u_hd_b.z);
        if (hu > 0.002 && hu < 0.998 && hv > 0.002 && hv < 0.998) {
          vec4 hd = texture2D(u_hd, vec2(hu, hv));
          float ef = smoothstep(0.0, 0.025, min(min(hu, 1.0 - hu), min(hv, 1.0 - hv)));
          col = mix(col, hd.rgb, smoothstep(0.10, 0.80, hd.a) * ef);
        }
        float dist = length(v_wp.xz - u_ego_pos.xz);
        col = mix(col, u_fog_col, smoothstep(u_fog_start, u_fog_end, dist));
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
      }
    `
  });
  const groundMesh = new THREE.Mesh(groundGeo, groundMat);
  scene.add(groundMesh);

  // C) 8K Single-Best-View Beijing Facades + Weathered Tar Rooftops + z=151.5m Steel-Box Overpass
  function buildArchMesh(mInfo, tex) {
    const raw = f32(mInfo.verts);
    const nV = mInfo.count;
    const pos = new Float32Array(nV * 3);
    const nrm = new Float32Array(nV * 3);
    const uv = new Float32Array(nV * 2);
    const tint = new Float32Array(nV * 3);
    const isTex = new Float32Array(nV);
    for (let i = 0; i < nV; i++) {
      const b = i * 12;
      pos[i*3]=raw[b]; pos[i*3+1]=raw[b+1]; pos[i*3+2]=raw[b+2];
      nrm[i*3]=raw[b+3]; nrm[i*3+1]=raw[b+4]; nrm[i*3+2]=raw[b+5];
      uv[i*2]=raw[b+6]; uv[i*2+1]=raw[b+7];
      tint[i*3]=raw[b+8]; tint[i*3+1]=raw[b+9]; tint[i*3+2]=raw[b+10];
      isTex[i]=raw[b+11];
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geo.setAttribute('a_tint', new THREE.BufferAttribute(tint, 3));
    geo.setAttribute('a_istex', new THREE.BufferAttribute(isTex, 1));
    const mat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      transparent: true,
      uniforms: {
        u_tex: { value: tex },
        u_ego_pos: uEgoPos,
        u_fog_col: { value: fogCol },
        u_fog_start: { value: M.fog_start },
        u_fog_end: { value: M.fog_end },
        u_is_nsr_bake: { value: nsrBakeOn ? 1.0 : 0.0 }
      },
      vertexShader: `
        attribute vec3 a_tint;
        attribute float a_istex;
        varying vec3 v_wp;
        varying vec3 v_n;
        varying vec2 v_uv;
        varying vec3 v_tint;
        varying float v_istex;
        void main() {
          v_wp = position;
          v_n = normal;
          v_uv = uv;
          v_tint = a_tint;
          v_istex = a_istex;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 v_wp;
        varying vec3 v_n;
        varying vec2 v_uv;
        varying vec3 v_tint;
        varying float v_istex;
        uniform sampler2D u_tex;
        uniform vec3 u_ego_pos;
        uniform vec3 u_fog_col;
        uniform float u_fog_start;
        uniform float u_fog_end;
        uniform float u_is_nsr_bake;
        float h21(vec2 p){ p=fract(p*vec2(234.34,435.345)); p+=dot(p,p+34.23); return fract(p.x*p.y); }
        float vnoise(vec2 p){ vec2 i=floor(p); vec2 f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y); }
        void main() {
          vec3 N = normalize(v_n);
          vec3 L = normalize(vec3(-0.48, 0.76, 0.43));
          float ndl = max(dot(N, L), 0.0);
          float base_ao = smoothstep(0.0, 1.35, v_wp.y) * 0.15 + 0.85;
          vec3 col;
          if (v_istex > 0.5) {
            vec4 s = texture2D(u_tex, v_uv);
            float top_ao = 1.0 - 0.10 * smoothstep(0.035, 0.0, v_uv.y);
            float lit_f = mix(0.94 + 0.09 * ndl, 0.99 + 0.04 * ndl, u_is_nsr_bake);
            col = s.rgb * lit_f * mix(base_ao * top_ao, 1.0 - 0.05 * (1.0 - base_ao), u_is_nsr_bake);
          } else {
            float shade = 0.70 + 0.28 * ndl;
            if (N.y > 0.7) {
              float n1 = vnoise(v_wp.xz * 1.3);
              float n2 = vnoise(v_wp.xz * 6.0);
              vec3 rb = mix(v_tint * 0.62, vec3(0.37, 0.38, 0.40), 0.72);
              rb *= (0.88 + 0.17 * n1 + 0.08 * n2);
              col = rb * shade;
            } else {
              float bn = vnoise(vec2(v_wp.x + v_wp.z, v_wp.y * 2.4) * 4.0);
              col = (v_tint * (0.78 + 0.10 * bn)) * shade * base_ao;
            }
          }
          float dist = length(v_wp.xz - u_ego_pos.xz);
          col = mix(col, u_fog_col, smoothstep(u_fog_start, u_fog_end, dist));
          float cam_d = length(cameraPosition - v_wp);
          float alpha = smoothstep(2.0, 5.4, cam_d);
          gl_FragColor = vec4(clamp(col, 0.0, 1.0), alpha);
        }
      `
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    scene.add(mesh);
    return mesh;
  }
  const archMeshes = [];
  const facLMesh = (M.meshes.facade_left.count > 0) ? buildArchMesh(M.meshes.facade_left, (nsrBakeOn && texNsrFacL) ? texNsrFacL : texFacL) : null;
  const facRMesh = (M.meshes.facade_right.count > 0) ? buildArchMesh(M.meshes.facade_right, (nsrBakeOn && texNsrFacR) ? texNsrFacR : texFacR) : null;
  if (facLMesh) archMeshes.push(facLMesh);
  if (facRMesh) archMeshes.push(facRMesh);
  if (M.meshes.overpass && M.meshes.overpass.count > 0) archMeshes.push(buildArchMesh(M.meshes.overpass, texFacL));

  // D0) Native WebGL2 Elliptical 3D Gaussian Splatting Renderer (NVIDIA Instant-NuRec!)
  let inurecMesh = null, inurecSortFn = null, inurecHybridCutU = null;
  let treeInstRef = null, treeShdInstRef = null;
  if (M.has_inurec && inurecBin && inurecBin.byteLength >= 32) {
    const nSplats = Math.floor(inurecBin.byteLength / 32);
    const dv = new DataView(inurecBin);
    const f16View = new Uint16Array(1);
    const f16Lut = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = (h & 0x8000) >> 15;
      const e = (h & 0x7c00) >> 10;
      const m = h & 0x03ff;
      let val;
      if (e === 0) val = (s ? -1 : 1) * Math.pow(2, -14) * (m / 1024);
      else if (e === 31) val = m ? 0 : (s ? -10 : 10);
      else val = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 1024);
      f16Lut[h] = val;
    }

    const srcCenter = new Float32Array(nSplats * 3);
    const srcCovA = new Float32Array(nSplats * 3);
    const srcCovB = new Float32Array(nSplats * 3);
    const srcRgba = new Float32Array(nSplats * 4);
    for (let i = 0; i < nSplats; i++) {
      const off = i * 32;
      srcCenter[i*3] = dv.getFloat32(off, true);
      srcCenter[i*3+1] = dv.getFloat32(off + 4, true);
      srcCenter[i*3+2] = dv.getFloat32(off + 8, true);
      const sx = f16Lut[dv.getUint16(off + 12, true)];
      const sy = f16Lut[dv.getUint16(off + 14, true)];
      const sz = f16Lut[dv.getUint16(off + 16, true)];
      let qx = dv.getInt8(off + 20) / 127.0;
      let qy = dv.getInt8(off + 21) / 127.0;
      let qz = dv.getInt8(off + 22) / 127.0;
      let qw = dv.getInt8(off + 23) / 127.0;
      const qn = Math.hypot(qx, qy, qz, qw) || 1.0;
      qx /= qn; qy /= qn; qz /= qn; qw /= qn;
      // R = rotmat(q_xyzw), Sigma = R * diag(s^2) * R^T
      const r00 = 1 - 2*(qy*qy + qz*qz), r01 = 2*(qx*qy - qw*qz), r02 = 2*(qx*qz + qw*qy);
      const r10 = 2*(qx*qy + qw*qz), r11 = 1 - 2*(qx*qx + qz*qz), r12 = 2*(qy*qz - qw*qx);
      const r20 = 2*(qx*qz - qw*qy), r21 = 2*(qy*qz + qw*qx), r22 = 1 - 2*(qx*qx + qy*qy);
      const s0 = sx*sx, s1 = sy*sy, s2 = sz*sz;
      srcCovA[i*3]   = r00*r00*s0 + r01*r01*s1 + r02*r02*s2;
      srcCovA[i*3+1] = r00*r10*s0 + r01*r11*s1 + r02*r12*s2;
      srcCovA[i*3+2] = r00*r20*s0 + r01*r21*s1 + r02*r22*s2;
      srcCovB[i*3]   = r10*r10*s0 + r11*r11*s1 + r12*r12*s2;
      srcCovB[i*3+1] = r10*r20*s0 + r11*r21*s1 + r12*r22*s2;
      srcCovB[i*3+2] = r20*r20*s0 + r21*r21*s1 + r22*r22*s2;
      srcRgba[i*4]   = dv.getUint8(off + 24) / 255.0;
      srcRgba[i*4+1] = dv.getUint8(off + 25) / 255.0;
      srcRgba[i*4+2] = dv.getUint8(off + 26) / 255.0;
      srcRgba[i*4+3] = dv.getUint8(off + 27) / 255.0;
    }

    const sGeo = new THREE.InstancedBufferGeometry();
    sGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      -2,-2,0,  2,-2,0,  2,2,0,  -2,-2,0,  2,2,0,  -2,2,0
    ]), 3));
    const attrCenter = new THREE.InstancedBufferAttribute(new Float32Array(srcCenter), 3);
    const attrCovA   = new THREE.InstancedBufferAttribute(new Float32Array(srcCovA), 3);
    const attrCovB   = new THREE.InstancedBufferAttribute(new Float32Array(srcCovB), 3);
    const attrRgba   = new THREE.InstancedBufferAttribute(new Float32Array(srcRgba), 4);
    sGeo.setAttribute('a_center', attrCenter);
    sGeo.setAttribute('a_covA', attrCovA);
    sGeo.setAttribute('a_covB', attrCovB);
    sGeo.setAttribute('a_rgba', attrRgba);
    sGeo.instanceCount = nSplats;

    const uVp = { value: new THREE.Vector2(1280, 720) };
    const uFocal = { value: new THREE.Vector2(700, 700) };
    inurecHybridCutU = { value: -99.0 };
    const sMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      transparent: true,
      depthTest: true,
      depthWrite: false,
      uniforms: {
        u_vp: uVp,
        u_focal: uFocal,
        u_ego_pos: uEgoPos,
        u_fog_col: { value: fogCol },
        u_fog_start: { value: M.fog_start },
        u_fog_end: { value: M.fog_end },
        u_hybrid_cut: inurecHybridCutU,
      },
      vertexShader: `
        attribute vec3 a_center;
        attribute vec3 a_covA;
        attribute vec3 a_covB;
        attribute vec4 a_rgba;
        uniform vec2 u_vp;
        uniform vec2 u_focal;
        uniform vec3 u_ego_pos;
        uniform vec3 u_fog_col;
        uniform float u_fog_start;
        uniform float u_fog_end;
        uniform float u_hybrid_cut;
        varying vec2 v_pos;
        varying vec4 v_col;
        void main() {
          float hGate = 1.0;
          if (u_hybrid_cut > -10.0) {
            hGate = smoothstep(u_hybrid_cut - 0.10, u_hybrid_cut + 0.35, a_center.y);
            if (hGate < 0.02) {
              gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
              return;
            }
          }
          vec4 t = viewMatrix * vec4(a_center, 1.0);
          float tz = -t.z;
          // Smooth near-camera fade so elevated drone camera inside tree canopy never smears giant milky blobs
          float nearLo = (cameraPosition.y > 4.2) ? 2.6 : 1.0;
          float nearHi = (cameraPosition.y > 4.2) ? 6.8 : 2.8;
          if (tz < nearLo || tz > 190.0) {
            gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
            return;
          }
          float camFade = smoothstep(nearLo, nearHi, tz);
          vec4 clipC = projectionMatrix * t;
          float bClip = 1.25 * clipC.w;
          if (clipC.x < -bClip || clipC.x > bClip || clipC.y < -bClip || clipC.y > bClip) {
            gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
            return;
          }
          float invZ = 1.0 / tz;
          float invZ2 = invZ * invZ;
          float jx0 = u_focal.x * invZ, jx2 = u_focal.x * t.x * invZ2;
          float jy1 = u_focal.y * invZ, jy2 = u_focal.y * t.y * invZ2;
          // Row vectors of T = J * mat3(viewMatrix)
          vec3 vm0 = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
          vec3 vm1 = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
          vec3 vm2 = vec3(viewMatrix[0][2], viewMatrix[1][2], viewMatrix[2][2]);
          vec3 t0 = jx0 * vm0 + jx2 * vm2;
          vec3 t1 = jy1 * vm1 + jy2 * vm2;
          // Vrk * t0 and Vrk * t1 (symmetric 3D covariance)
          vec3 vt0 = vec3(
            a_covA.x * t0.x + a_covA.y * t0.y + a_covA.z * t0.z,
            a_covA.y * t0.x + a_covB.x * t0.y + a_covB.y * t0.z,
            a_covA.z * t0.x + a_covB.y * t0.y + a_covB.z * t0.z
          );
          vec3 vt1 = vec3(
            a_covA.x * t1.x + a_covA.y * t1.y + a_covA.z * t1.z,
            a_covA.y * t1.x + a_covB.x * t1.y + a_covB.y * t1.z,
            a_covA.z * t1.x + a_covB.y * t1.y + a_covB.z * t1.z
          );
          float cov00 = dot(t0, vt0) + 0.30;
          float cov01 = dot(t0, vt1);
          float cov11 = dot(t1, vt1) + 0.30;
          float mid = 0.5 * (cov00 + cov11);
          float det = cov00 * cov11 - cov01 * cov01;
          float disc = sqrt(max(0.1, mid * mid - det));
          float lam1 = mid + disc;
          float lam2 = max(0.1, mid - disc);
          vec2 diagVec = (abs(cov01) > 1e-6) ? normalize(vec2(cov01, lam1 - cov00)) : vec2(1.0, 0.0);
          vec2 major = min(sqrt(2.0 * lam1), 72.0) * diagVec;
          vec2 minor = min(sqrt(2.0 * lam2), 72.0) * vec2(-diagVec.y, diagVec.x);
          vec2 offPx = position.x * major + position.y * minor;
          vec2 ndc = clipC.xy / clipC.w + offPx / u_vp * 2.0;
          gl_Position = vec4(ndc * clipC.w, clipC.z, clipC.w);
          v_pos = position.xy;
          float dist = length(a_center.xz - u_ego_pos.xz);
          vec3 cFog = mix(a_rgba.rgb, u_fog_col, smoothstep(u_fog_start, u_fog_end, dist));
          v_col = vec4(cFog, a_rgba.a * hGate * camFade);
        }
      `,
      fragmentShader: `
        varying vec2 v_pos;
        varying vec4 v_col;
        void main() {
          float A = -dot(v_pos, v_pos);
          if (A < -4.0) discard;
          float alpha = min(0.96, exp(A) * v_col.a);
          if (alpha < 0.02) discard;
          gl_FragColor = vec4(v_col.rgb, alpha);
        }
      `,
    });
    inurecMesh = new THREE.Mesh(sGeo, sMat);
    inurecMesh.frustumCulled = false;
    inurecMesh.renderOrder = -1;
    inurecMesh.visible = inurecOn;
    scene.add(inurecMesh);

    // Fast 12-bit counting-radix back-to-front depth sorter (throttled on camera motion)
    const buckets = new Int32Array(4096);
    const depths = new Float32Array(nSplats);
    const bucketOf = new Uint16Array(nSplats);
    const order = new Int32Array(nSplats);
    let lastSortDir = new THREE.Vector3(0, 0, 999);
    let lastSortPos = new THREE.Vector3(0, 0, 999);
    let lastSortMs = 0;
    const tmpDir = new THREE.Vector3();

    inurecSortFn = function(force) {
      if (!inurecMesh || !inurecMesh.visible) return;
      const rw = renderer.domElement.width || 1280;
      const rh = renderer.domElement.height || 720;
      uVp.value.set(rw, rh);
      uFocal.value.set(camera.projectionMatrix.elements[0] * rw * 0.5, camera.projectionMatrix.elements[5] * rh * 0.5);
      const nowMs = performance.now();
      camera.getWorldDirection(tmpDir);
      const dAng = tmpDir.distanceTo(lastSortDir);
      const dPos = camera.position.distanceTo(lastSortPos);
      if (!force && (nowMs - lastSortMs < 220 || (dAng < 0.055 && dPos < 1.5))) return;
      lastSortMs = nowMs;
      lastSortDir.copy(tmpDir);
      lastSortPos.copy(camera.position);

      const dx = tmpDir.x, dy = tmpDir.y, dz = tmpDir.z;
      let dMin = 1e9, dMax = -1e9;
      for (let i = 0; i < nSplats; i++) {
        const d = srcCenter[i*3]*dx + srcCenter[i*3+1]*dy + srcCenter[i*3+2]*dz;
        depths[i] = d;
        if (d < dMin) dMin = d;
        if (d > dMax) dMax = d;
      }
      const invSpan = 4095.0 / Math.max(0.1, dMax - dMin);
      buckets.fill(0);
      for (let i = 0; i < nSplats; i++) {
        // Larger dot = farther along view direction -> bucket 0 drawn FIRST (back-to-front)!
        const bi = Math.max(0, Math.min(4095, ((dMax - depths[i]) * invSpan) | 0));
        bucketOf[i] = bi;
        buckets[bi]++;
      }
      let acc = 0;
      for (let b = 0; b < 4096; b++) { const c = buckets[b]; buckets[b] = acc; acc += c; }
      for (let i = 0; i < nSplats; i++) { order[buckets[bucketOf[i]]++] = i; }
      const dc = attrCenter.array, da = attrCovA.array, db = attrCovB.array, dr = attrRgba.array;
      for (let k = 0; k < nSplats; k++) {
        const j = order[k];
        const k3 = k*3, j3 = j*3, k4 = k*4, j4 = j*4;
        dc[k3]=srcCenter[j3]; dc[k3+1]=srcCenter[j3+1]; dc[k3+2]=srcCenter[j3+2];
        da[k3]=srcCovA[j3];   da[k3+1]=srcCovA[j3+1];   da[k3+2]=srcCovA[j3+2];
        db[k3]=srcCovB[j3];   db[k3+1]=srcCovB[j3+1];   db[k3+2]=srcCovB[j3+2];
        dr[k4]=srcRgba[j4];   dr[k4+1]=srcRgba[j4+1];   dr[k4+2]=srcRgba[j4+2]; dr[k4+3]=srcRgba[j4+3];
      }
      attrCenter.needsUpdate = true;
      attrCovA.needsUpdate = true;
      attrCovB.needsUpdate = true;
      attrRgba.needsUpdate = true;
    };
  }

  function applySceneVisualMode(modeStr, forceSort=false) {
    const isInu = (modeStr === 'inurec');
    const isHyb = (modeStr === 'hybrid');
    const isNsr = (modeStr === 'nsr') && !!M.has_nsr_bake;
    const use3DGS = (isInu || isHyb) && !!inurecMesh;

    if (inurecMesh) inurecMesh.visible = use3DGS;
    if (inurecHybridCutU) inurecHybridCutU.value = isHyb ? 0.44 : -99.0;
    if (treeInstRef) treeInstRef.visible = !use3DGS;
    if (treeShdInstRef) treeShdInstRef.visible = !use3DGS;

    if (isHyb && inurecMesh) {
      groundMesh.visible = true;
      const useNsrRoad = !!(M.has_nsr_bake && texNsrOrthoHD);
      groundMat.uniforms.u_hd.value = useNsrRoad ? texNsrOrthoHD : texOrthoHD;
      const activeHdB = (useNsrRoad && M.nsr_ortho_bounds) ? M.nsr_ortho_bounds : M.hd_ortho_bounds;
      groundMat.uniforms.u_hd_b.value.set(activeHdB[0], activeHdB[1], activeHdB[2], activeHdB[3]);
      archMeshes.forEach(m => { m.visible = false; });
      if (vggtPointsObj) vggtPointsObj.visible = false;
      if (texInurecSky) skyMat.uniforms.u_sky_pano.value = texInurecSky;
      const fArr = M.inurec_fog_col || M.fog_col;
      fogCol.set(fArr[0], fArr[1], fArr[2]);
      scene.background.setRGB(fArr[0], fArr[1], fArr[2]);
    } else if (isInu && inurecMesh) {
      groundMesh.visible = false;
      archMeshes.forEach(m => { m.visible = false; });
      if (vggtPointsObj) vggtPointsObj.visible = false;
      if (texInurecSky) skyMat.uniforms.u_sky_pano.value = texInurecSky;
      const fArr = M.inurec_fog_col || M.fog_col;
      fogCol.set(fArr[0], fArr[1], fArr[2]);
      scene.background.setRGB(fArr[0], fArr[1], fArr[2]);
    } else {
      groundMesh.visible = true;
      groundMat.uniforms.u_hd.value = (isNsr && texNsrOrthoHD) ? texNsrOrthoHD : texOrthoHD;
      const activeHdB = (isNsr && M.nsr_ortho_bounds) ? M.nsr_ortho_bounds : M.hd_ortho_bounds;
      groundMat.uniforms.u_hd_b.value.set(activeHdB[0], activeHdB[1], activeHdB[2], activeHdB[3]);
      if (facLMesh) facLMesh.material.uniforms.u_tex.value = (isNsr && texNsrFacL) ? texNsrFacL : texFacL;
      if (facRMesh) facRMesh.material.uniforms.u_tex.value = (isNsr && texNsrFacR) ? texNsrFacR : texFacR;
      archMeshes.forEach(m => { if (m.material.uniforms.u_is_nsr_bake) m.material.uniforms.u_is_nsr_bake.value = isNsr ? 1.0 : 0.0; });
      skyMat.uniforms.u_sky_pano.value = (isNsr && texNsrSky) ? texNsrSky : texSky;
      const fArr = (isNsr && M.nsr_fog_col) ? M.nsr_fog_col : M.fog_col;
      fogCol.set(fArr[0], fArr[1], fArr[2]);
      scene.background.setRGB(fArr[0], fArr[1], fArr[2]);
      if (M.has_vggt_world) {
        const hb = M.nsr_has_buildings || { left: true, right: true };
        const hasAnyB = !!(hb.left || hb.right);
        if (isNsr) {
          if (facLMesh) facLMesh.visible = !!hb.left;
          if (facRMesh) facRMesh.visible = !!hb.right;
          if (vggtPointsObj) vggtPointsObj.visible = !hasAnyB;
        } else {
          const showArch = !pureVggtMode || (modeStr === 'raw' && splitCurtainOn);
          archMeshes.forEach(m => { m.visible = showArch && (m !== facLMesh || !!hb.left) && (m !== facRMesh || !!hb.right); });
          if (vggtPointsObj) vggtPointsObj.visible = !showArch || !hasAnyB;
        }
      } else {
        archMeshes.forEach(m => { m.visible = true; });
      }
    }
    if (forceSort && inurecSortFn && use3DGS) inurecSortFn(true);
  }

  function getActivePrimaryMode() {
    if (hybridOn && M.has_inurec) return 'hybrid';
    if (inurecOn && M.has_inurec) return 'inurec';
    if (nsrBakeOn && M.has_nsr_bake) return 'nsr';
    return 'raw';
  }

  const SPLIT_MODE_LABELS = {
    nsr: '🎨 NeuralSRender 5B 神经烘焙',
    raw: '📷 原始实拍相机投影',
    inurec: '⚡ Instant-NuRec 真3DGS',
    hybrid: '⚡+🎨 混合模式',
  };

  function updateSplitCurtainLabels() {
    const lMode = getActivePrimaryMode();
    if (splitRightMode === lMode) {
      if (lMode !== 'raw') splitRightMode = 'raw';
      else if (M.has_nsr_bake) splitRightMode = 'nsr';
      else if (M.has_inurec) splitRightMode = 'inurec';
    }
    const tl = document.getElementById('split_tag_l');
    const tr = document.getElementById('split_tag_r');
    if (tl) tl.textContent = '左侧: ' + (SPLIT_MODE_LABELS[lMode] || lMode);
    if (tr) tr.textContent = '右侧: ' + (SPLIT_MODE_LABELS[splitRightMode] || splitRightMode) + ' (点击切换)';
  }

  function applyRenderLayerState() {
    const curMode = getActivePrimaryMode();
    const use3DGS = (curMode === 'inurec' || curMode === 'hybrid');
    if (!use3DGS && M.has_vggt_world) {
      pureVggtMode = !nsrBakeOn;
    }
    applySceneVisualMode(curMode, true);
    const vggtChip = document.getElementById('tg_vggt');
    if (vggtChip && M.has_vggt_world) {
      if (use3DGS) {
        vggtChip.classList.remove('on');
        vggtChip.style.display = 'none';
      } else {
        const hb = M.nsr_has_buildings || { left: true, right: true };
        const hasAnyB = !!(hb.left || hb.right);
        vggtChip.style.display = 'inline-flex';
        vggtChip.classList.toggle('on', pureVggtMode);
        vggtChip.textContent = pureVggtMode ? '🧠 VGGT-1B 纯模型3D几何' : (hasAnyB ? '🧱 神经烘焙立面 + 地面' : '🌳 开阔道路 (神经路面+点云树)');
      }
    }
    const inuChip = document.getElementById('tg_inurec');
    if (inuChip) inuChip.classList.toggle('on', inurecOn && !hybridOn);
    const hybChip = document.getElementById('tg_hybrid');
    if (hybChip) hybChip.classList.toggle('on', hybridOn);
    const nsrChip = document.getElementById('tg_nsr_bake');
    if (nsrChip) nsrChip.classList.toggle('on', !use3DGS && nsrBakeOn);
    updateSplitCurtainLabels();
  }

  window.toggleSplitCurtain = function(el) {
    if (viewMode === 'raw') window.setViewMode('3d');
    splitCurtainOn = !splitCurtainOn;
    const chip = el || document.getElementById('tg_split_curtain');
    if (chip) chip.classList.toggle('on', splitCurtainOn);
    const curt = document.getElementById('split_curtain');
    if (curt) curt.style.display = splitCurtainOn ? 'block' : 'none';
    if (splitCurtainOn) {
      updateSplitCurtainLabels();
      const sLine = document.getElementById('split_line');
      if (sLine) sLine.style.left = (splitRatio * 100).toFixed(2) + '%';
    } else {
      renderer.setScissorTest(false);
      applyRenderLayerState();
    }
  };

  window.cycleSplitRightMode = function() {
    const lMode = getActivePrimaryMode();
    const opts = ['raw'];
    if (M.has_nsr_bake) opts.push('nsr');
    if (M.has_inurec) opts.push('inurec');
    const cands = opts.filter(o => o !== lMode);
    if (!cands.length) return;
    const idx = cands.indexOf(splitRightMode);
    splitRightMode = cands[(idx + 1) % cands.length];
    updateSplitCurtainLabels();
  };

  window.toggleAutoJunction = function(el) {
    autoJunctionOn = !autoJunctionOn;
    if (autoJunctionOn) userCamOverride = false;
    const chip = el || document.getElementById('tg_auto_junc');
    if (chip) chip.classList.toggle('on', autoJunctionOn);
    if (!autoJunctionOn) {
      const jp = document.getElementById('junction_pill');
      if (jp) jp.classList.remove('show');
    }
  };

  window.toggleInurec = function(el) {
    if (!M.has_inurec) return;
    if (hybridOn) {
      hybridOn = false;
      inurecOn = true;
    } else {
      inurecOn = !inurecOn;
    }
    if (inurecOn) nsrBakeOn = false;
    else if (M.has_nsr_bake) nsrBakeOn = true;
    applyRenderLayerState();
  };

  window.toggleHybrid = function(el) {
    if (!M.has_inurec) return;
    hybridOn = !hybridOn;
    if (hybridOn) {
      inurecOn = false;
      nsrBakeOn = false;
    } else {
      inurecOn = true;
    }
    applyRenderLayerState();
  };

  window.toggleNsrBake = function(el) {
    if (!M.has_nsr_bake) return;
    if (inurecOn || hybridOn) {
      inurecOn = false;
      hybridOn = false;
      nsrBakeOn = true;
    } else {
      nsrBakeOn = !nsrBakeOn;
    }
    applyRenderLayerState();
  };

  // D) Meta VGGT-1B Full 3D World Gaussian Disc Splats (or 4DGS Sidewalk Detail)
  let vggtPointsObj = null;
  if (M.meshes.sidewalk_pts.count > 0) {
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(f32(M.meshes.sidewalk_pts.pos), 3));
    pGeo.setAttribute('color', new THREE.BufferAttribute(f32(M.meshes.sidewalk_pts.col), 3));
    const isVggt = !!M.has_vggt_world;
    const pMat = new THREE.ShaderMaterial({
      transparent: !isVggt,
      depthWrite: true,
      depthTest: true,
      uniforms: {
        u_scale: { value: isVggt ? 215.0 : 120.0 },
        u_ego_pos: uEgoPos,
        u_fog_col: { value: fogCol },
        u_fog_start: { value: M.fog_start },
        u_fog_end: { value: M.fog_end }
      },
      vertexShader: `
        attribute vec3 color;
        varying vec3 v_col;
        varying vec3 v_wp;
        uniform float u_scale;
        void main() {
          v_col = color;
          v_wp = position;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = clamp(u_scale / max(-mv.z, 1.2), 2.6, 16.5);
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: `
        varying vec3 v_col;
        varying vec3 v_wp;
        uniform vec3 u_ego_pos;
        uniform vec3 u_fog_col;
        uniform float u_fog_start;
        uniform float u_fog_end;
        void main() {
          vec2 d = gl_PointCoord - vec2(0.5);
          float r2 = dot(d, d);
          if (r2 > 0.25) discard;
          // Subtle spherical micro-relief + ground AO so 3D trees/barriers/buildings read with crisp depth
          float rim = 1.0 - 0.14 * (r2 * 4.0);
          float ao = smoothstep(0.0, 1.1, v_wp.y) * 0.12 + 0.88;
          float dist = length(v_wp.xz - u_ego_pos.xz);
          vec3 col = mix(v_col * rim * ao, u_fog_col, smoothstep(u_fog_start, u_fog_end, dist));
          gl_FragColor = vec4(clamp(col, 0.0, 1.0), 0.94);
        }
      `
    });
    vggtPointsObj = new THREE.Points(pGeo, pMat);
    vggtPointsObj.frustumCulled = false;
    scene.add(vggtPointsObj);

    if (isVggt) {
      const vggtChip = document.getElementById('tg_vggt');
      if (nsrBakeOn) {
        const hb = M.nsr_has_buildings || { left: true, right: true };
        const hasAnyB = !!(hb.left || hb.right);
        if (facLMesh) facLMesh.visible = !!hb.left;
        if (facRMesh) facRMesh.visible = !!hb.right;
        if (vggtPointsObj) vggtPointsObj.visible = !hasAnyB;
        if (vggtChip) {
          vggtChip.style.display = 'inline-block';
          vggtChip.classList.remove('on');
          vggtChip.textContent = hasAnyB ? '🧱 神经烘焙立面 + 地面' : '🌳 开阔道路 (神经路面+点云树)';
        }
      } else {
        archMeshes.forEach(m => { m.visible = false; });
        if (vggtChip) vggtChip.style.display = 'inline-block';
      }
    }
  }

  // Helper to build indexed BufferGeometry
  function makeIndexedGeo(part) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(f32(part.v), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(f32(part.n), 3));
    g.setIndex(new THREE.BufferAttribute(u32(part.f), 1));
    return g;
  }

  // E) Street-Horizon IBL Clearcoat + Masked Real-Camera Vehicle Shader Material Factory
  function makeVehShaderMat(partMode, baseCol, metallic=0.3, roughness=0.2, clearcoat=0.9, emissive=[0,0,0]) {
    return new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        u_veh_atlas: { value: texVehAtlas },
        u_slot: { value: -1 },
        u_face_flags: { value: new THREE.Vector3(0, 0, 0) },
        u_veh_dims: { value: new THREE.Vector3(1.9, 1.5, 4.7) },
        u_part_mode: { value: partMode },
        u_base_color: { value: new THREE.Vector3(...baseCol) },
        u_metallic: { value: metallic },
        u_roughness: { value: roughness },
        u_clearcoat: { value: clearcoat },
        u_emissive: { value: new THREE.Vector3(...emissive) },
        u_ego_pos: uEgoPos,
        u_fog_col: { value: fogCol },
        u_fog_start: { value: M.fog_start },
        u_fog_end: { value: M.fog_end }
      },
      vertexShader: `
        varying vec3 v_wp;
        varying vec3 v_wnrm;
        varying vec3 v_lpos;
        varying vec3 v_lnrm;
        void main() {
          v_lpos = position;
          v_lnrm = normalize(normal);
          #ifdef USE_INSTANCING
            vec4 wp = modelMatrix * instanceMatrix * vec4(position, 1.0);
            v_wnrm = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
          #else
            vec4 wp = modelMatrix * vec4(position, 1.0);
            v_wnrm = normalize(mat3(modelMatrix) * normal);
          #endif
          v_wp = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        varying vec3 v_wp;
        varying vec3 v_wnrm;
        varying vec3 v_lpos;
        varying vec3 v_lnrm;
        uniform sampler2D u_veh_atlas;
        uniform int u_slot;
        uniform vec3 u_face_flags;
        uniform vec3 u_veh_dims;
        uniform float u_part_mode;
        uniform vec3 u_base_color;
        uniform float u_metallic;
        uniform float u_roughness;
        uniform float u_clearcoat;
        uniform vec3 u_emissive;
        uniform vec3 u_ego_pos;
        uniform vec3 u_fog_col;
        uniform float u_fog_start;
        uniform float u_fog_end;

        vec3 sampleStreetIBL(vec3 R) {
          vec3 asph = vec3(0.20, 0.21, 0.23);
          vec3 brick = mix(vec3(0.50, 0.46, 0.44), vec3(0.56, 0.48, 0.45), abs(R.x));
          vec3 sky_lo = vec3(0.76, 0.80, 0.86);
          vec3 sky_hi = vec3(0.86, 0.89, 0.94);
          vec3 c = mix(asph, brick, smoothstep(-0.06, 0.08, R.y));
          c = mix(c, sky_lo, smoothstep(0.10, 0.30, R.y));
          c = mix(c, sky_hi, smoothstep(0.32, 0.72, R.y));
          return c;
        }

        void main() {
          vec3 N = normalize(v_wnrm);
          vec3 V = normalize(cameraPosition - v_wp);
          vec3 L = normalize(vec3(-0.46, 0.82, 0.34));
          vec3 H = normalize(V + L);
          float ndl = max(dot(N, L), 0.0);
          float ndv = max(dot(N, V), 0.0);
          float ndh = max(dot(N, H), 0.0);
          float fresnel = pow(1.0 - ndv, 4.2);
          vec3 R = reflect(-V, N);
          vec3 env_col = sampleStreetIBL(R);
          float ground_ao = smoothstep(0.05, 0.52, v_wp.y) * 0.30 + 0.70;
          float hemi = 0.52 + 0.48 * clamp(N.y * 0.5 + 0.5, 0.0, 1.0);

          float spec_paint = pow(ndh, mix(18.0, 96.0, 1.0 - u_roughness)) * (0.22 + 0.42 * u_metallic);
          float spec_cc = pow(ndh, 112.0) * 0.48 * u_clearcoat;
          vec3 pbr_paint = u_base_color * (0.72 * hemi + 0.46 * ndl) * ground_ao;
          pbr_paint = mix(pbr_paint, env_col * (0.55 + 0.45 * u_base_color), clamp((0.06 + 0.30 * fresnel) * u_clearcoat + 0.10 * u_metallic, 0.0, 0.46));
          pbr_paint += vec3(spec_paint + spec_cc);

          vec3 col;
          if (u_part_mode > 2.5) {
            float twig_sky = smoothstep(3.5, 11.2, v_wp.y) * 0.28;
            col = mix(u_base_color * (0.58 * hemi + 0.44 * ndl), u_fog_col * 0.88, twig_sky);
          } else if (u_part_mode > 0.5 && u_part_mode < 1.5) {
            float refl_w = clamp(0.18 + 0.62 * fresnel, 0.0, 0.78);
            col = mix(u_base_color * 0.85, env_col, refl_w) + vec3(pow(ndh, 128.0) * 0.62);
          } else if (u_part_mode < 0.5 && u_slot >= 0) {
            float fs = float(u_slot);
            float su0 = mod(fs, 8.0) * 0.125;
            float sv0 = floor(fs / 8.0) * 0.125;
            float bw = max(u_veh_dims.x, 1.0);
            float bh = max(u_veh_dims.y, 1.0);
            float bl = max(u_veh_dims.z, 2.0);
            float vp_y = clamp((bh * 0.92 - v_lpos.y) / max(bh * 0.92 - 0.18, 0.4), 0.025, 0.975);
            float fy_mask = smoothstep(0.04, 0.18, vp_y) * smoothstep(0.98, 0.84, vp_y);
            float tgt_lum = max(dot(u_base_color, vec3(0.299, 0.587, 0.114)), 0.10);

            float ur = clamp((v_lpos.x / (bw * 0.94)) + 0.5, 0.025, 0.975);
            float fx_r = smoothstep(0.04, 0.16, min(ur, 1.0 - ur));
            vec3 raw_r = texture2D(u_veh_atlas, vec2(su0 + ur * 0.0625, sv0 + vp_y * 0.0625)).rgb;
            vec3 tex_r = raw_r * clamp(mix(1.0, tgt_lum / max(dot(raw_r, vec3(0.299,0.587,0.114)), 0.08), 0.55), 0.72, 1.85);
            float has_r = u_face_flags.x * step(v_lnrm.z, -0.15) * fy_mask * fx_r;

            float uf = clamp(0.5 - (v_lpos.x / (bw * 0.94)), 0.025, 0.975);
            float fx_f = smoothstep(0.04, 0.16, min(uf, 1.0 - uf));
            vec3 raw_f = texture2D(u_veh_atlas, vec2(su0 + 0.0625 + uf * 0.0625, sv0 + vp_y * 0.0625)).rgb;
            vec3 tex_f = raw_f * clamp(mix(1.0, tgt_lum / max(dot(raw_f, vec3(0.299,0.587,0.114)), 0.08), 0.55), 0.72, 1.85);
            float has_f = u_face_flags.y * step(0.15, v_lnrm.z) * fy_mask * fx_f;

            float us = clamp((v_lpos.z / (bl * 0.94)) + 0.5, 0.020, 0.980);
            float fz_s = smoothstep(0.04, 0.14, min(us, 1.0 - us));
            vec3 raw_s = texture2D(u_veh_atlas, vec2(su0 + us * 0.125, sv0 + 0.0625 + vp_y * 0.0625)).rgb;
            vec3 tex_s = raw_s * clamp(mix(1.0, tgt_lum / max(dot(raw_s, vec3(0.299,0.587,0.114)), 0.08), 0.55), 0.72, 1.85);
            float has_s = u_face_flags.z * fy_mask * fz_s;

            vec3 an = abs(v_lnrm);
            float wx = pow(an.x, 3.2), wy = pow(max(v_lnrm.y, 0.0), 3.0), wz = pow(an.z, 3.2);
            float wsum = max(wx + wy + wz, 1e-4);
            vec3 photo_x = mix(pbr_paint, tex_s * (0.88 + 0.22 * ndl) * ground_ao + env_col * (0.14 * fresnel) + vec3(spec_cc * 0.70), has_s * 0.78);
            float has_fb = (v_lnrm.z < 0.0) ? has_r : has_f;
            vec3 tex_fb = (v_lnrm.z < 0.0) ? tex_r : tex_f;
            vec3 photo_z = mix(pbr_paint, tex_fb * (0.90 + 0.20 * ndl) * ground_ao + env_col * (0.14 * fresnel) + vec3(spec_cc * 0.70), has_fb * 0.80);
            col = (wx * photo_x + wz * photo_z + wy * pbr_paint) / wsum;
          } else {
            float spec_p = pow(ndh, mix(14.0, 96.0, 1.0 - u_roughness)) * (0.20 + 0.50 * u_metallic + 0.38 * u_clearcoat);
            vec3 base_lit = u_base_color * (0.68 * hemi + 0.48 * ndl) * ground_ao;
            float ibl_amt = clamp((0.06 + 0.34 * fresnel) * u_clearcoat + 0.12 * u_metallic, 0.0, 0.54);
            col = mix(base_lit, env_col * (0.56 + 0.44 * u_base_color), ibl_amt) + vec3(spec_p) + u_emissive;
          }
          float dist = length(v_wp.xz - u_ego_pos.xz);
          col = mix(col, u_fog_col, smoothstep(u_fog_start, u_fog_end, dist));
          gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        }
      `
    });
  }

  // Soft elliptical contact shadow geometry & shader
  const shdGeo = new THREE.PlaneGeometry(2.0, 2.0);
  shdGeo.rotateX(-Math.PI / 2);
  function makeShadowMat(strength=0.72) {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { u_str: { value: strength } },
      vertexShader: `
        varying vec2 v_q;
        void main() {
          v_q = uv * 2.0 - 1.0;
          #ifdef USE_INSTANCING
            gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
          #else
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          #endif
        }
      `,
      fragmentShader: `
        varying vec2 v_q;
        uniform float u_str;
        void main() {
          float r2 = dot(v_q, v_q);
          float a = exp(-r2 * 2.6) * smoothstep(1.0, 0.65, r2) * u_str;
          gl_FragColor = vec4(0.03, 0.035, 0.048, a);
        }
      `
    });
  }

  // F) Hardware-Instanced 11.5m Winter Scholar Trees (1 GPU Draw Call!)
  const dummy = new THREE.Object3D();
  if (M.trees.length > 0) {
    const treeGeo = makeIndexedGeo(M.meshes.traffic.winter_tree.trunk);
    const treeMat = makeVehShaderMat(3.0, [0.31, 0.285, 0.265], 0.0, 0.92, 0.0);
    treeMat.defines = { USE_INSTANCING: '' };
    const treeInst = new THREE.InstancedMesh(treeGeo, treeMat, M.trees.length);
    const treeShdMat = makeShadowMat(0.40);
    treeShdMat.defines = { USE_INSTANCING: '' };
    const treeShdInst = new THREE.InstancedMesh(shdGeo, treeShdMat, M.trees.length);
    M.trees.forEach(([tx, tz, tyaw, hsc], idx) => {
      dummy.position.set(tx, 0, tz);
      dummy.rotation.set(0, tyaw, 0);
      dummy.scale.set(0.92, hsc, 0.92);
      dummy.updateMatrix();
      treeInst.setMatrixAt(idx, dummy.matrix);
      dummy.position.set(tx, 0.012, tz);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(0.75, 1.0, 0.75);
      dummy.updateMatrix();
      treeShdInst.setMatrixAt(idx, dummy.matrix);
    });
    treeInst.frustumCulled = false;
    treeShdInst.frustumCulled = false;
    treeInstRef = treeInst;
    treeShdInstRef = treeShdInst;
    scene.add(treeShdInst);
    scene.add(treeInst);
  }

  // G) Hardware-Instanced Meituan Yellow & Hellobike Blue Sidewalk Shared Bicycles
  const bikeBodyGeo = makeIndexedGeo(M.meshes.traffic.shared_bike.body);
  const bikeTrimGeo = makeIndexedGeo(M.meshes.traffic.shared_bike.trim);
  for (const [isYel, col] of [[1, [0.94, 0.72, 0.06]], [0, [0.10, 0.56, 0.90]]]) {
    const sub = M.bikes.filter(b => b[3] === isYel);
    if (!sub.length) continue;
    const bm = makeVehShaderMat(2.0, col, 0.25, 0.28, 0.65); bm.defines = { USE_INSTANCING: '' };
    const tm = makeVehShaderMat(2.0, [0.11, 0.12, 0.14], 0.10, 0.75, 0.10); tm.defines = { USE_INSTANCING: '' };
    const bi = new THREE.InstancedMesh(bikeBodyGeo, bm, sub.length);
    const ti = new THREE.InstancedMesh(bikeTrimGeo, tm, sub.length);
    sub.forEach(([bx, bz, byaw], i) => {
      dummy.position.set(bx, 0, bz);
      dummy.rotation.set(0, byaw, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      bi.setMatrixAt(i, dummy.matrix);
      ti.setMatrixAt(i, dummy.matrix);
    });
    bi.frustumCulled = false; ti.frustumCulled = false;
    scene.add(bi); scene.add(ti);
  }

  // H) Pre-Compiled Geos & Dynamic Pooled Actor Rigs (Zero GC allocation at 60-120 FPS!)
  const clsNames = ['sedan', 'suv', 'truck', 'bus', 'rider', 'pedestrian'];
  const vDimsMap = { sedan:[1.88,1.48,4.66], suv:[1.98,1.70,4.80], truck:[2.34,2.92,6.40], bus:[2.52,3.12,9.60] };
  const shDimsMap = { sedan:[1.26,2.58], suv:[1.34,2.70], truck:[1.56,3.70], bus:[1.72,5.20], rider:[0.56,1.10], pedestrian:[0.40,0.40] };
  const trafficGeos = {};
  clsNames.forEach(cn => {
    trafficGeos[cn] = {};
    for (const [pk, pdata] of Object.entries(M.meshes.traffic[cn])) {
      trafficGeos[cn][pk] = makeIndexedGeo(pdata);
    }
  });

  // Shared static materials for glass, trim, tires, rims, headlights
  const sharedGlassMat = makeVehShaderMat(1.0, [0.045, 0.062, 0.092], 0.15, 0.04, 1.0);
  const sharedTrimMat = makeVehShaderMat(2.0, [0.075, 0.080, 0.090], 0.24, 0.36, 0.28);
  const sharedWheelMat = makeVehShaderMat(2.0, [0.08, 0.085, 0.095], 0.02, 0.84, 0.0);
  const sharedRimMat = makeVehShaderMat(2.0, [0.62, 0.65, 0.70], 0.86, 0.18, 0.70);
  const sharedHeadMat = makeVehShaderMat(2.0, [0.95, 0.98, 1.00], 0.10, 0.10, 0.85, [0.72, 0.78, 0.94]);
  const sharedTailNormal = makeVehShaderMat(2.0, [0.64, 0.05, 0.04], 0.1, 0.2, 0.7, [0.56, 0.04, 0.03]);
  const sharedTailBrake = makeVehShaderMat(2.0, [0.75, 0.05, 0.04], 0.1, 0.2, 0.7, [2.15, 0.10, 0.05]);
  const sharedPlateBlue = makeVehShaderMat(2.0, [0.11, 0.28, 0.68], 0.08, 0.35, 0.30);
  const sharedPlateGreen = makeVehShaderMat(2.0, [0.18, 0.70, 0.36], 0.08, 0.35, 0.30);
  const sharedVehShdMat = makeShadowMat(0.72);

  const pools = { 0:[], 1:[], 2:[], 3:[], 4:[], 5:[] };
  function createActorRig(cId) {
    const cn = clsNames[cId];
    const geos = trafficGeos[cn];
    const grp = new THREE.Group();
    const isCar = cId <= 3;
    const bodyMat = makeVehShaderMat(isCar ? 0.0 : 2.0, [0.8, 0.8, 0.82], isCar ? 0.34 : 0.06, isCar ? 0.16 : 0.60, isCar ? 0.96 : 0.12);
    if (isCar) bodyMat.uniforms.u_veh_dims.value.set(...vDimsMap[cn]);

    const bodyMesh = new THREE.Mesh(geos.body, bodyMat);
    grp.add(bodyMesh);
    if (geos.glass) grp.add(new THREE.Mesh(geos.glass, sharedGlassMat));
    if (geos.trim) grp.add(new THREE.Mesh(geos.trim, sharedTrimMat));
    if (geos.wheels) grp.add(new THREE.Mesh(geos.wheels, sharedWheelMat));
    if (geos.rims) grp.add(new THREE.Mesh(geos.rims, sharedRimMat));
    if (geos.headlights) grp.add(new THREE.Mesh(geos.headlights, sharedHeadMat));

    let tailMesh = null, plateMesh = null;
    if (geos.taillights) { tailMesh = new THREE.Mesh(geos.taillights, sharedTailNormal); grp.add(tailMesh); }
    if (geos.plate) { plateMesh = new THREE.Mesh(geos.plate, sharedPlateBlue); grp.add(plateMesh); }

    const [sx, sz] = shDimsMap[cn];
    const shd = new THREE.Mesh(shdGeo, sharedVehShdMat);
    shd.position.y = 0.014;
    shd.scale.set(sx, 1, sz);
    grp.add(shd);

    scene.add(grp);
    return { grp, bodyMat, tailMesh, plateMesh, isCar };
  }

  // I) Hero Multi-Model Tesla Fleet (Model Y / Model 3 / Model S Plaid / Cybertruck) + Articulated 4-Wheel Rig!
  const egoGrp = new THREE.Group();
  const egoShd = new THREE.Mesh(shdGeo, makeShadowMat(0.84));
  egoShd.position.y = 0.016;
  egoShd.scale.set(1.36, 1, 2.80);
  egoShd.renderOrder = 1;
  egoGrp.add(egoShd);

  const egoBodyMat = makeVehShaderMat(2.0, [0.042, 0.152, 0.425], 0.62, 0.15, 1.00, [0.004,0.015,0.048]);
  const egoCyberBodyMat = makeVehShaderMat(2.0, [0.70, 0.73, 0.78], 0.90, 0.20, 0.65, [0.02,0.022,0.025]);
  const egoTailMat = makeVehShaderMat(2.0, [0.60, 0.04, 0.04], 0.10, 0.14, 0.85, [0.72, 0.04, 0.03]);
  const egoBlinkerLMat = makeVehShaderMat(2.0, [0.24, 0.16, 0.06], 0.10, 0.15, 0.70, [0,0,0]);
  const egoBlinkerRMat = makeVehShaderMat(2.0, [0.24, 0.16, 0.06], 0.10, 0.15, 0.70, [0,0,0]);
  const egoSharedMats = {
    trim: makeVehShaderMat(2.0, [0.062, 0.068, 0.078], 0.24, 0.34, 0.32, [0,0,0]),
    plate: makeVehShaderMat(2.0, [0.17, 0.68, 0.35], 0.08, 0.34, 0.30, [0.01,0.04,0.02]),
    glass: makeVehShaderMat(1.0, [0.040, 0.058, 0.090], 0.18, 0.04, 1.00, [0,0,0]),
    headlights: makeVehShaderMat(2.0, [0.95, 0.98, 1.00], 0.10, 0.10, 0.90, [1.15,1.25,1.45]),
    taillights: egoTailMat,
    blinker_l: egoBlinkerLMat,
    blinker_r: egoBlinkerRMat,
  };

  const egoSleekGrp = new THREE.Group();
  for (const [pk, pdata] of Object.entries(M.meshes.ego_static)) {
    const g = makeIndexedGeo(pdata);
    const mat = (pk === 'body') ? egoBodyMat : egoSharedMats[pk];
    egoSleekGrp.add(new THREE.Mesh(g, mat));
  }
  egoGrp.add(egoSleekGrp);

  const egoCyberGrp = new THREE.Group();
  egoCyberGrp.visible = false;
  if (M.meshes.ego_cybertruck) {
    for (const [pk, pdata] of Object.entries(M.meshes.ego_cybertruck)) {
      const g = makeIndexedGeo(pdata);
      const mat = (pk === 'body') ? egoCyberBodyMat : egoSharedMats[pk];
      egoCyberGrp.add(new THREE.Mesh(g, mat));
    }
  }
  egoGrp.add(egoCyberGrp);

  const egoWheelRigs = [];
  const wTireMat = makeVehShaderMat(2.0, [0.075, 0.080, 0.090], 0.0, 0.82, 0.0);
  const wRimMat = makeVehShaderMat(2.0, [0.20, 0.22, 0.26], 0.86, 0.22, 0.68);
  const wCalMat = makeVehShaderMat(2.0, [0.76, 0.10, 0.10], 0.35, 0.28, 0.72);
  for (const [wk, [lx, ly, lz, sgn, isFront]] of Object.entries(M.wheel_positions)) {
    const sk = sgn > 0 ? 'left' : 'right';
    const steerPivot = new THREE.Group();
    steerPivot.position.set(lx, ly, lz);
    const spinPivot = new THREE.Group();
    const wp = M.meshes.ego_wheels[sk];
    if (wp.tire) spinPivot.add(new THREE.Mesh(makeIndexedGeo(wp.tire), wTireMat));
    if (wp.rim) spinPivot.add(new THREE.Mesh(makeIndexedGeo(wp.rim), wRimMat));
    if (wp.caliper) steerPivot.add(new THREE.Mesh(makeIndexedGeo(wp.caliper), wCalMat));
    steerPivot.add(spinPivot);
    egoGrp.add(steerPivot);
    egoWheelRigs.push({ steerPivot, spinPivot, isFront: !!isFront, baseX: lx, baseY: ly, baseZ: lz, sgn });
  }
  scene.add(egoGrp);

  const CAR_PRESETS = [
    { id: 'modely', label: '🚗 Model Y 深海蓝 (C)', cyber: false, scale: [1.02, 1.08, 1.00], col: [0.042, 0.152, 0.425], met: 0.62, rough: 0.15, cc: 1.00, rim: [0.20, 0.22, 0.26], cal: [0.76, 0.10, 0.10], wTrack: 0.81, wScale: 1.02, shd: [1.36, 2.80] },
    { id: 'model3', label: '🚗 Model 3 珍珠白 (C)', cyber: false, scale: [0.98, 0.96, 0.99], col: [0.92, 0.94, 0.97], met: 0.28, rough: 0.12, cc: 1.00, rim: [0.68, 0.71, 0.76], cal: [0.28, 0.30, 0.34], wTrack: 0.80, wScale: 0.97, shd: [1.32, 2.74] },
    { id: 'models', label: '🚗 Model S 烈焰红 (C)', cyber: false, scale: [1.05, 0.92, 1.06], col: [0.68, 0.045, 0.068], met: 0.72, rough: 0.12, cc: 1.00, rim: [0.14, 0.15, 0.18], cal: [0.92, 0.10, 0.08], wTrack: 0.84, wScale: 1.00, shd: [1.42, 2.94] },
    { id: 'cybertruck', label: '🛻 Cybertruck 不锈钢 (C)', cyber: true, scale: [1.02, 1.02, 1.02], col: [0.70, 0.73, 0.78], met: 0.90, rough: 0.20, cc: 0.65, rim: [0.12, 0.13, 0.15], cal: [0.50, 0.52, 0.56], wTrack: 0.88, wScale: 1.15, shd: [1.48, 3.04] },
  ];
  let carPresetIdx = 0;
  function applyCarPreset(idx) {
    carPresetIdx = ((idx % CAR_PRESETS.length) + CAR_PRESETS.length) % CAR_PRESETS.length;
    const p = CAR_PRESETS[carPresetIdx];
    egoSleekGrp.visible = !p.cyber;
    egoCyberGrp.visible = !!p.cyber;
    egoSleekGrp.scale.set(p.scale[0], p.scale[1], p.scale[2]);
    egoCyberGrp.scale.set(p.scale[0], p.scale[1], p.scale[2]);
    egoBodyMat.uniforms.u_base_color.value.set(p.col[0], p.col[1], p.col[2]);
    egoBodyMat.uniforms.u_metallic.value = p.met;
    egoBodyMat.uniforms.u_roughness.value = p.rough;
    egoBodyMat.uniforms.u_clearcoat.value = p.cc;
    wRimMat.uniforms.u_base_color.value.set(p.rim[0], p.rim[1], p.rim[2]);
    wCalMat.uniforms.u_base_color.value.set(p.cal[0], p.cal[1], p.cal[2]);
    egoShd.scale.set(p.shd[0], 1, p.shd[1]);
    for (const wr of egoWheelRigs) {
      wr.steerPivot.position.set(wr.sgn * p.wTrack, wr.baseY * p.wScale, wr.baseZ * (p.cyber ? 1.03 : p.scale[2]));
      wr.steerPivot.scale.set(p.wScale, p.wScale, p.wScale);
    }
    const chip = document.getElementById('tg_car_model');
    if (chip) {
      chip.textContent = p.label;
      chip.classList.toggle('on', carPresetIdx > 0);
    }
  }
  applyCarPreset(0);
  window.cycleCarModel = function() { applyCarPreset(carPresetIdx + 1); };

  // Tap-to-Go Animated Destination Beacon (Free Drive)
  const tapBeacon = new THREE.Group();
  tapBeacon.visible = false;
  const tapRingGeo = new THREE.RingGeometry(0.85, 1.18, 36);
  tapRingGeo.rotateX(-Math.PI / 2);
  const tapRingMat = new THREE.MeshBasicMaterial({ color: 0x34d399, side: THREE.DoubleSide, transparent: true, opacity: 0.92 });
  const tapRingMesh = new THREE.Mesh(tapRingGeo, tapRingMat);
  tapRingMesh.position.y = 0.06;
  tapBeacon.add(tapRingMesh);
  const tapBeamGeo = new THREE.CylinderGeometry(0.06, 0.16, 4.2, 14);
  tapBeamGeo.translate(0, 2.1, 0);
  const tapBeamMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.45 });
  tapBeacon.add(new THREE.Mesh(tapBeamGeo, tapBeamMat));
  scene.add(tapBeacon);

  // Free Drive State & Soft Corridor Guard
  let freeDriveOn = false;
  const fd = { x: 0.0, z: 18.0, psi: 0.0, v: 0.0, steerRad: 0.0, brk: 0, tapTarget: null, edgeWarn: 0.0, clock: 0.0 };
  const keysDown = new Set();
  const spinePts = (M.corridor_spine && M.corridor_spine.length >= 2)
    ? M.corridor_spine
    : M.ego_frames.filter((_, i) => i % 8 === 0).map(e => [e[1], e[2], e[3]]);

  function projectToCorridorSpine(px, pz) {
    let bestI = 0, bestD2 = 1e18;
    for (let i = 0; i < spinePts.length; i++) {
      const dx = px - spinePts[i][0], dz = pz - spinePts[i][1];
      const d2 = dx * dx + dz * dz;
      if (d2 < bestD2) { bestD2 = d2; bestI = i; }
    }
    const sp = spinePts[bestI];
    const cp = Math.cos(sp[2]), s_p = Math.sin(sp[2]);
    const dx = px - sp[0], dz = pz - sp[1];
    const lat = dx * cp - dz * s_p;
    const lon = dx * s_p + dz * cp;
    return { idx: bestI, sx: sp[0], sz: sp[1], psi: sp[2], lat, lon, atStart: bestI <= 1, atEnd: bestI >= spinePts.length - 2 };
  }

  window.toggleFreeDrive = function(el) {
    if (viewMode === 'raw') window.setViewMode('3d');
    freeDriveOn = !freeDriveOn;
    const chip = el || document.getElementById('tg_free_drive');
    if (chip) chip.classList.toggle('on', freeDriveOn);
    const dh = document.getElementById('drive_hud');
    if (freeDriveOn) {
      playing = false;
      pl.textContent = '▶ 播放';
      rawVid.pause();
      const idx = Math.max(0, Math.min(M.ego_frames.length - 1, Math.round(curFrame)));
      const ef = M.ego_frames[idx];
      fd.x = ef[1]; fd.z = ef[2]; fd.psi = ef[3];
      fd.v = Math.min(6.0, Math.max(0.0, ef[4] * 0.45));
      fd.steerRad = 0.0; fd.brk = 0; fd.tapTarget = null; fd.edgeWarn = 0.0;
      userCamOverride = false;
      camState = { az: 0.0, h: 10.6, d: 12.7, sx: 0.0, sy: 10.8 };
      if (dh) dh.style.display = 'block';
    } else {
      fd.tapTarget = null;
      tapBeacon.visible = false;
      if (dh) dh.style.display = 'none';
    }
  };

  // J) GPU-Hardware Glowing Blue FSD v15 Path Carpet + Animated Flowing White Chevrons!
  const MAX_CARPET_SEGS = 40;
  const carpetPos = new Float32Array((MAX_CARPET_SEGS + 1) * 2 * 3);
  const carpetUV = new Float32Array((MAX_CARPET_SEGS + 1) * 2 * 2);
  const carpetIdx = [];
  for (let i = 0; i < MAX_CARPET_SEGS; i++) {
    const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
    carpetIdx.push(a, b, c, b, d, c);
  }
  const carpetGeo = new THREE.BufferGeometry();
  carpetGeo.setAttribute('position', new THREE.BufferAttribute(carpetPos, 3));
  carpetGeo.setAttribute('uv', new THREE.BufferAttribute(carpetUV, 2));
  carpetGeo.setIndex(carpetIdx);
  const carpetMat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    uniforms: { u_time: { value: 0.0 } },
    vertexShader: `
      varying vec2 v_uv;
      void main() {
        v_uv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec2 v_uv;
      uniform float u_time;
      void main() {
        // v_uv.x in [-1..1] across width, v_uv.y = distance ahead in meters (2.6 .. 23.0)
        float ax = abs(v_uv.x);
        float edge = 1.0 - smoothstep(0.72, 1.0, ax);
        float dFade = smoothstep(2.4, 3.8, v_uv.y) * (1.0 - smoothstep(14.5, 23.5, v_uv.y));
        vec3 blueCol = vec3(0.16, 0.62, 1.0);
        float alpha = edge * dFade * 0.42;

        // Animated flowing white chevrons every 3.2m
        float chevCoord = v_uv.y - u_time * 3.6 - ax * 0.95;
        float ph = fract(chevCoord / 3.2);
        float chev = smoothstep(0.06, 0.0, abs(ph - 0.5)) * (1.0 - smoothstep(0.58, 0.72, ax)) * dFade;
        vec3 col = mix(blueCol, vec3(0.92, 0.97, 1.0), chev * 0.85);
        alpha = max(alpha, chev * 0.75);
        gl_FragColor = vec4(col, alpha);
      }
    `
  });
  const carpetMesh = new THREE.Mesh(carpetGeo, carpetMat);
  carpetMesh.frustumCulled = false;
  carpetMesh.renderOrder = 2;
  scene.add(carpetMesh);

  // J2) Precomputed 36Hz SEI Junction Curvature Profile + Glowing Sky Turn Chevrons!
  const turnIntensityArr = new Float32Array(M.ego_frames.length);
  const turnSignArr = new Float32Array(M.ego_frames.length);
  const turnPeakDegArr = new Float32Array(M.ego_frames.length);
  (function buildJunctionProfile() {
    const nF = M.ego_frames.length;
    if (nF < 12) return;
    const psiUnw = new Float64Array(nF);
    psiUnw[0] = M.ego_frames[0][3];
    for (let i = 1; i < nF; i++) {
      let dp = M.ego_frames[i][3] - M.ego_frames[i - 1][3];
      while (dp > Math.PI) dp -= 2 * Math.PI;
      while (dp < -Math.PI) dp += 2 * Math.PI;
      psiUnw[i] = psiUnw[i - 1] + dp;
    }
    const rawInt = new Float32Array(nF);
    const rawSgn = new Float32Array(nF);
    const rawDeg = new Float32Array(nF);
    const lookMin = Math.max(8, Math.round(M.fps * 0.8));
    const lookMax = Math.max(24, Math.round(M.fps * 4.8));
    const backSpan = Math.max(8, Math.round(M.fps * 1.4));
    for (let i = 0; i < nF; i++) {
      const iBack = Math.max(0, i - backSpan);
      const iEnd = Math.min(nF - 1, i + lookMax);
      let bestDp = 0.0;
      for (let j = Math.min(nF - 1, i + lookMin); j <= iEnd; j += 2) {
        const dpA = psiUnw[j] - psiUnw[i];
        const dpSpan = psiUnw[j] - psiUnw[iBack];
        const cand = Math.abs(dpA) >= Math.abs(dpSpan) * 0.8 ? dpA : dpSpan;
        if (Math.abs(cand) > Math.abs(bestDp)) bestDp = cand;
      }
      const deg = Math.abs(bestDp) * 180.0 / Math.PI;
      const bL = M.ego_frames[i][7], bR = M.ego_frames[i][8];
      const hasBlink = (bL || bR);
      const trigLo = hasBlink ? 10.0 : 18.0;
      const trigHi = hasBlink ? 32.0 : 48.0;
      const w = Math.max(0.0, Math.min(1.0, (deg - trigLo) / (trigHi - trigLo)));
      rawInt[i] = w;
      rawDeg[i] = deg;
      rawSgn[i] = Math.abs(bestDp) > 0.08 ? (bestDp > 0 ? 1.0 : -1.0) : (bL ? 1.0 : (bR ? -1.0 : 0.0));
    }
    const rad = Math.max(6, Math.round(M.fps * 0.65));
    for (let i = 0; i < nF; i++) {
      let sI = 0.0, sS = 0.0, sD = 0.0, cnt = 0;
      for (let k = Math.max(0, i - rad); k <= Math.min(nF - 1, i + rad); k++) {
        sI += rawInt[k];
        sS += rawSgn[k] * (0.2 + rawInt[k]);
        sD += rawDeg[k];
        cnt++;
      }
      turnIntensityArr[i] = sI / cnt;
      turnSignArr[i] = sS >= 0 ? 1.0 : -1.0;
      turnPeakDegArr[i] = sD / cnt;
    }
  })();

  const MAX_SKY_SEGS = 36;
  const skyTurnPos = new Float32Array((MAX_SKY_SEGS + 1) * 2 * 3);
  const skyTurnUV = new Float32Array((MAX_SKY_SEGS + 1) * 2 * 2);
  const skyTurnIdx = [];
  for (let i = 0; i < MAX_SKY_SEGS; i++) {
    const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
    skyTurnIdx.push(a, b, c, b, d, c);
  }
  const skyTurnGeo = new THREE.BufferGeometry();
  skyTurnGeo.setAttribute('position', new THREE.BufferAttribute(skyTurnPos, 3));
  skyTurnGeo.setAttribute('uv', new THREE.BufferAttribute(skyTurnUV, 2));
  skyTurnGeo.setIndex(skyTurnIdx);
  const skyTurnMat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    uniforms: {
      u_time: { value: 0.0 },
      u_alpha: { value: 0.0 },
      u_color: { value: new THREE.Vector3(0.18, 0.78, 1.0) },
    },
    vertexShader: `
      varying vec2 v_uv;
      void main() {
        v_uv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec2 v_uv;
      uniform float u_time;
      uniform float u_alpha;
      uniform vec3 u_color;
      void main() {
        float ax = abs(v_uv.x);
        float edge = 1.0 - smoothstep(0.75, 1.0, ax);
        float dFade = smoothstep(3.5, 6.5, v_uv.y) * (1.0 - smoothstep(22.0, 34.0, v_uv.y));
        // Bold glowing directional sky chevrons pointing forward along turn curve!
        float chevCoord = v_uv.y - u_time * 6.0 - ax * 1.65;
        float ph = fract(chevCoord / 3.6);
        float bar = smoothstep(0.24, 0.05, abs(ph - 0.5)) * (1.0 - smoothstep(0.68, 0.88, ax));
        float rail = smoothstep(0.76, 0.86, ax) * (1.0 - smoothstep(0.90, 0.98, ax));
        float alpha = (bar * 0.86 + rail * 0.40 + edge * 0.14) * dFade * u_alpha;
        if (alpha < 0.01) discard;
        vec3 col = mix(u_color, vec3(0.92, 0.98, 1.0), bar * 0.72);
        gl_FragColor = vec4(col, alpha);
      }
    `
  });
  const skyTurnMesh = new THREE.Mesh(skyTurnGeo, skyTurnMat);
  skyTurnMesh.frustumCulled = false;
  skyTurnMesh.renderOrder = 4;
  skyTurnMesh.visible = false;
  scene.add(skyTurnMesh);

  // K) 3D AI Lane Polylines + 3D Target Bounding-Box Wireframes + Gold Target Lock Beacon!
  const aiLanes3DGroup = new THREE.Group();
  aiLanes3DGroup.visible = false;
  if (rawAiResp && rawAiResp.ai_lanes_3d) {
    for (const ln of rawAiResp.ai_lanes_3d) {
      const pts3 = [];
      for (let k = 0; k < ln.pts.length; k++) {
        if (ln.dashed && (k % 3 === 2)) continue;
        if (ln.dashed) {
          if (k + 1 < ln.pts.length && (k % 3 === 0)) {
            pts3.push(new THREE.Vector3(ln.pts[k][0], 0.055, ln.pts[k][1]));
            pts3.push(new THREE.Vector3(ln.pts[k+1][0], 0.055, ln.pts[k+1][1]));
          }
        } else {
          pts3.push(new THREE.Vector3(ln.pts[k][0], 0.055, ln.pts[k][1]));
        }
      }
      const lGeo = new THREE.BufferGeometry().setFromPoints(pts3);
      const lMat = new THREE.LineBasicMaterial({ color: new THREE.Color(ln.color), transparent: true, opacity: 0.92 });
      const lineObj = ln.dashed ? new THREE.LineSegments(lGeo, lMat) : new THREE.Line(lGeo, lMat);
      lineObj.frustumCulled = false;
      aiLanes3DGroup.add(lineObj);
    }
  }
  scene.add(aiLanes3DGroup);

  // 3D Target Lock Beacon (Glowing Gold Ground Ring + Vertical Laser Pillar)
  const lockBeacon = new THREE.Group();
  lockBeacon.visible = false;
  const ringGeo = new THREE.RingGeometry(1.45, 1.72, 36);
  ringGeo.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0xffd43b, side: THREE.DoubleSide, transparent: true, opacity: 0.92 });
  const ringMesh = new THREE.Mesh(ringGeo, ringMat);
  ringMesh.position.y = 0.06;
  lockBeacon.add(ringMesh);
  const beamGeo = new THREE.CylinderGeometry(0.05, 0.14, 4.8, 12);
  beamGeo.translate(0, 2.4, 0);
  const beamMat = new THREE.MeshBasicMaterial({ color: 0xffd43b, transparent: true, opacity: 0.42 });
  lockBeacon.add(new THREE.Mesh(beamGeo, beamMat));
  scene.add(lockBeacon);

  // Pooled 3D AI Target Bounding-Box Wireframes (toggled via `📦 3D定位框+接地线`)
  const box3DPool = [];
  const unitBoxGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
  const boxMatSame = new THREE.LineBasicMaterial({ color: 0x4ef58a, transparent: true, opacity: 0.85 });
  const boxMatOnc = new THREE.LineBasicMaterial({ color: 0x38d9ff, transparent: true, opacity: 0.85 });
  const boxMatLock = new THREE.LineBasicMaterial({ color: 0xffd43b, transparent: true, opacity: 1.0 });
  const ALL_DIMS = { 0:[1.86,1.47,4.66], 1:[1.96,1.68,4.78], 2:[2.30,2.85,6.20], 3:[2.50,3.10,9.60], 4:[0.72,1.56,1.82], 5:[0.54,1.70,0.54] };
  const CLS_CN = ['轿车', 'SUV', '货车', '巴士', '骑行者', '行人'];
  const CLS_EN = ['sedan', 'suv', 'truck', 'bus', 'rider', 'ped'];

  // =========================================================================
  // 4. VIEW SWITCHER (`3d` / `split` / `raw`), KANNALA-BRANDT RAW AI OVERLAY & CLICK-TO-PINPOINT
  // =========================================================================
  loadBox.style.display = 'none';

  const rawWrap = document.getElementById('raw_wrap');
  const rawVid = document.getElementById('raw_vid');
  const aiCanvas = document.getElementById('ai_canvas');
  const aiCtx = aiCanvas.getContext('2d');
  const targetCard = document.getElementById('target_card');
  const tcTitle = document.getElementById('tc_title');
  const tcBody = document.getElementById('tc_body');

  let viewMode = '3d'; // '3d' | 'split' | 'raw'
  let singleCamIdx = -1; // -1 = 2x2 all 4 cams, 0=front, 1=back, 2=left_repeater, 3=right_repeater
  const layers = { lanes: false, contours: true, boxes3d: false };
  let selectedActorId = -1;
  let lastActiveActors = [];
  let lastRawHitBoxes = []; // [{aid, x0, y0, x1, y1}] in aiCanvas CSS pixels

  let curFrame = Math.min(180.0, Math.max(0.0, Math.floor((M.ego_frames.length - 1) * 0.25)));
  sl.value = Math.round(curFrame);
  let playing = true;
  let camState = { az: 0.0, h: 10.6, d: 12.7, sx: 0.0, sy: 10.8 };
  let wheelSpin = 0.0;

  function syncViewportSizes() {
    if (viewMode !== 'raw') {
      const w = Math.max(1, wrap.clientWidth), h = Math.max(1, wrap.clientHeight);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    if (viewMode !== '3d') {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.max(1, rawWrap.clientWidth), ch = Math.max(1, rawWrap.clientHeight);
      aiCanvas.width = Math.round(cw * dpr);
      aiCanvas.height = Math.round(ch * dpr);
    }
  }
  window.addEventListener('resize', syncViewportSizes);

  window.setViewMode = function(mode) {
    viewMode = mode;
    document.getElementById('vm_3d').classList.toggle('active', mode === '3d');
    document.getElementById('vm_split').classList.toggle('active', mode === 'split');
    document.getElementById('vm_raw').classList.toggle('active', mode === 'raw');

    if (mode === '3d') {
      wrap.style.display = 'block';
      wrap.style.flex = '1 1 100%';
      rawWrap.style.display = 'none';
      rawVid.pause();
    } else if (mode === 'split') {
      wrap.style.display = 'block';
      wrap.style.flex = '1 1 52%';
      rawWrap.style.display = 'flex';
      rawWrap.style.flex = '0 0 48%';
      // Auto-enable AI lines & 3D target boxes when entering AI inspection mode!
      if (!layers.lanes) { layers.lanes = true; document.getElementById('tg_lanes').classList.add('on'); aiLanes3DGroup.visible = true; }
      if (!layers.boxes3d) { layers.boxes3d = true; document.getElementById('tg_boxes3d').classList.add('on'); }
      rawVid.currentTime = curFrame / M.fps;
      if (playing) rawVid.play().catch(()=>{});
    } else {
      wrap.style.display = 'none';
      rawWrap.style.display = 'flex';
      rawWrap.style.flex = '1 1 100%';
      if (!layers.lanes) { layers.lanes = true; document.getElementById('tg_lanes').classList.add('on'); aiLanes3DGroup.visible = true; }
      if (!layers.boxes3d) { layers.boxes3d = true; document.getElementById('tg_boxes3d').classList.add('on'); }
      rawVid.currentTime = curFrame / M.fps;
      if (playing) rawVid.play().catch(()=>{});
    }
    syncViewportSizes();
  };

  window.toggleVggtMode = function(el) {
    pureVggtMode = !pureVggtMode;
    el.classList.toggle('on', pureVggtMode);
    el.textContent = pureVggtMode ? '🧠 VGGT-1B 纯模型3D几何' : (nsrBakeOn ? '🧱 神经烘焙立面 + 地面' : '🧱 混合立面网格 + VGGT');
    archMeshes.forEach(m => { m.visible = !pureVggtMode; });
    if (vggtPointsObj) vggtPointsObj.visible = pureVggtMode;
  };

  window.toggleLayer = function(key, el) {
    layers[key] = !layers[key];
    el.classList.toggle('on', layers[key]);
    if (key === 'lanes') aiLanes3DGroup.visible = layers.lanes;
  };

  const CAM_LABELS = ['🔍 四路全景', '🔍 前视主摄 HD', '🔍 后视广角 HD', '🔍 左侧后视 HD', '🔍 右侧后视 HD'];
  window.cycleSingleCam = function(el) {
    singleCamIdx = (singleCamIdx + 2) % 5 - 1;
    el.textContent = CAM_LABELS[singleCamIdx + 1];
    el.classList.toggle('on', singleCamIdx >= 0);
    if (viewMode === '3d') window.setViewMode('split');
  };

  window.clearSelectedTarget = function() {
    selectedActorId = -1;
    lockBeacon.visible = false;
    targetCard.style.display = 'none';
  };

  // Precompute exact 3x3 camera basis vectors matching `src/bev_memory.py` (`project_world_to_cam`) 1:1!
  const CAM_NAMES = ['front', 'back', 'left_repeater', 'right_repeater'];
  const CAM_TITLES = ['FRONT · 前视主摄 (针孔 + AI画线)', 'BACK · 后视鱼眼 (150° + AI画线)', 'LEFT REPEATER · 左侧后视', 'RIGHT REPEATER · 右侧后视'];
  const rawCamModels = {};
  if (rawAiResp && rawAiResp.raw_cameras) {
    for (const cn of CAM_NAMES) {
      const c = rawAiResp.raw_cameras[cn];
      const yaw = c.yaw_deg * Math.PI / 180.0;
      const pitch = c.pitch_deg * Math.PI / 180.0;
      const roll = (c.roll_deg || 0.0) * Math.PI / 180.0;
      const f0 = [Math.sin(yaw), 0.0, Math.cos(yaw)];
      const r0 = [-Math.cos(yaw), 0.0, Math.sin(yaw)];
      const d0 = [0.0, -1.0, 0.0];
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const f1 = [cp*f0[0]+sp*d0[0], cp*f0[1]+sp*d0[1], cp*f0[2]+sp*d0[2]];
      const d1 = [-sp*f0[0]+cp*d0[0], -sp*f0[1]+cp*d0[1], -sp*f0[2]+cp*d0[2]];
      const cr = Math.cos(roll), sr = Math.sin(roll);
      const r2 = [cr*r0[0]+sr*d1[0], cr*r0[1]+sr*d1[1], cr*r0[2]+sr*d1[2]];
      const d2 = [-sr*r0[0]+cr*d1[0], -sr*r0[1]+cr*d1[1], -sr*r0[2]+cr*d1[2]];
      rawCamModels[cn] = { ...c, r_vec: r2, d_vec: d2, f_vec: f1 };
    }
  }

  // Project vehicle-frame 3D point `(xv, yv, zv)` into raw 960x720 tile pixel `(u_tile, v_tile, valid, zc)`!
  function projectVehToRawTile(xv, yv, zv, cn) {
    const cm = rawCamModels[cn];
    if (!cm) return null;
    const rx = xv - cm.pos[0], ry = yv - cm.pos[1], rz = zv - cm.pos[2];
    const xc = rx*cm.r_vec[0] + ry*cm.r_vec[1] + rz*cm.r_vec[2];
    const yc = rx*cm.d_vec[0] + ry*cm.d_vec[1] + rz*cm.d_vec[2];
    const zc = rx*cm.f_vec[0] + ry*cm.f_vec[1] + rz*cm.f_vec[2];
    let u, v, valid;
    if (cm.model === 'fisheye') {
      const rxy = Math.hypot(xc, yc);
      const theta = Math.atan2(rxy, zc);
      valid = (zc > -0.15) && (theta < 1.50);
      const t2 = theta * theta;
      const td = theta * (1.0 + (cm.k1||0)*t2 + (cm.k2||0)*t2*t2);
      const sc = rxy > 1e-7 ? td / rxy : 1.0;
      u = cm.cx + cm.fx * sc * xc;
      v = cm.cy + cm.fy * sc * yc;
    } else {
      valid = zc > 0.15;
      const zs = Math.max(zc, 0.12);
      const xn = xc / zs, yn = yc / zs;
      const r2 = xn*xn + yn*yn;
      valid = valid && (r2 < 2.2);
      const rad = 1.0 + (cm.k1||0)*r2 + (cm.k2||0)*r2*r2;
      u = cm.cx + cm.fx * xn * rad;
      v = cm.cy + cm.fy * yn * rad;
    }
    const un = u / 1280.0, vn = v / 960.0;
    valid = valid && (un >= (cm.u_min||0)) && (un <= (cm.u_max||1)) && (vn >= (cm.v_min||0)) && (vn <= (cm.v_max||1));
    return [u * 0.75, v * 0.75, valid, zc];
  }

  function classifyLaneName(xLat, actYaw, egoPsi) {
    if (rawAiResp && rawAiResp.is_neural_route1 && typeof actYaw === 'number' && typeof egoPsi === 'number') {
      let dy = (actYaw - egoPsi) * 180.0 / Math.PI;
      while (dy > 180) dy -= 360;
      while (dy < -180) dy += 360;
      const ady = Math.abs(dy);
      if (ady <= 35) return `同向 (${dy >= 0 ? '+' : ''}${Math.round(dy)}° OA模型)`;
      if (ady >= 145) return `对向 (${Math.round(dy)}° OA模型)`;
      return `横向转向 (${dy >= 0 ? '+' : ''}${Math.round(dy)}° OA模型)`;
    }
    const ll = (rawAiResp && rawAiResp.lane_lats) ? rawAiResp.lane_lats : null;
    if (ll && ll.has_yellow_divider === false) {
      const lSame = (typeof ll.left_same_dashed === 'number') ? ll.left_same_dashed : 1.65;
      const rEdge = (typeof ll.nb_dashed === 'number') ? ll.nb_dashed : -1.72;
      if (xLat > lSame) return '同向左侧超车道';
      if (xLat >= rEdge) return '自车直行车道';
      return '同向右侧车道';
    }
    const ly = ll ? ll.yellow_center : 2.02;
    const nd = ll ? ll.nb_dashed : -1.78;
    const nb = ll ? ll.nb_bike_solid : -5.22;
    const sd = ll ? ll.sb_dashed : 5.52;
    if (xLat > sd) return '对向外侧车道';
    if (xLat > ly) return '对向内侧车道';
    if (xLat >= nd) return '自车直行车道';
    if (xLat >= nb) return '同向右侧机动车道';
    return '右侧非机动车道';
  }

  window.setPreset = function(az, h, d, sx, sy, btn) {
    camState = { az, h, d, sx, sy };
    userCamOverride = !(btn && btn.id === 'btn_default');
    document.querySelectorAll('#bar button').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
  };

  function togglePlay() {
    playing = !playing;
    pl.textContent = playing ? '⏸ 暂停' : '▶ 播放';
    if (viewMode !== '3d') {
      if (playing) { rawVid.currentTime = curFrame / M.fps; rawVid.play().catch(()=>{}); }
      else rawVid.pause();
    }
  }
  pl.onclick = togglePlay;
  sl.oninput = () => {
    curFrame = parseFloat(sl.value);
    if (viewMode !== '3d') rawVid.currentTime = curFrame / M.fps;
  };

  // Click on Raw Video AI Canvas -> Pinpoint & Lock 3D Target!
  aiCanvas.addEventListener('click', e => {
    const rect = aiCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let bestAid = -1, bestArea = 1e12;
    for (const hb of lastRawHitBoxes) {
      if (mx >= hb.x0 - 6 && mx <= hb.x1 + 6 && my >= hb.y0 - 6 && my <= hb.y1 + 6) {
        const ar = (hb.x1 - hb.x0) * (hb.y1 - hb.y0);
        if (ar < bestArea && hb.aid >= 0) { bestArea = ar; bestAid = hb.aid; }
      }
    }
    if (bestAid >= 0) {
      selectedActorId = bestAid;
    }
  });
  aiCanvas.addEventListener('dblclick', e => {
    const rect = aiCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    if (singleCamIdx >= 0) {
      singleCamIdx = -1;
    } else {
      const col = (mx > rect.width * 0.5) ? 1 : 0;
      const row = (my > rect.height * 0.5) ? 1 : 0;
      singleCamIdx = row * 2 + col;
    }
    const zEl = document.getElementById('tg_camzoom');
    zEl.textContent = CAM_LABELS[singleCamIdx + 1];
    zEl.classList.toggle('on', singleCamIdx >= 0);
  });

  // Draggable Split View Curtain & Difix3D+ Slider Interactions
  const splitLineEl = document.getElementById('split_line');
  let splitDrag = false;
  if (splitLineEl) {
    splitLineEl.addEventListener('pointerdown', e => {
      e.stopPropagation();
      splitLineEl.setPointerCapture(e.pointerId);
      splitDrag = true;
    });
    splitLineEl.addEventListener('pointermove', e => {
      if (!splitDrag) return;
      e.stopPropagation();
      const rect = wrap.getBoundingClientRect();
      splitRatio = Math.max(0.06, Math.min(0.94, (e.clientX - rect.left) / Math.max(1, rect.width)));
      splitLineEl.style.left = (splitRatio * 100).toFixed(2) + '%';
    });
    splitLineEl.addEventListener('pointerup', e => { e.stopPropagation(); splitDrag = false; });
  }

  const difixBox = document.getElementById('difix_cmp_box');
  const difixRawClip = document.getElementById('difix_raw_clip');
  const difixDiv = document.getElementById('difix_div');
  let difixDrag = false;
  function setDifixRatio(r) {
    const pct = Math.max(4, Math.min(96, r * 100));
    if (difixDiv) difixDiv.style.left = pct.toFixed(2) + '%';
    if (difixRawClip) difixRawClip.style.clipPath = `inset(0 ${(100 - pct).toFixed(2)}% 0 0)`;
  }
  if (difixBox) {
    difixBox.addEventListener('pointerdown', e => {
      difixBox.setPointerCapture(e.pointerId);
      difixDrag = true;
      const rc = difixBox.getBoundingClientRect();
      setDifixRatio((e.clientX - rc.left) / Math.max(1, rc.width));
    });
    difixBox.addEventListener('pointermove', e => {
      if (!difixDrag) return;
      const rc = difixBox.getBoundingClientRect();
      setDifixRatio((e.clientX - rc.left) / Math.max(1, rc.width));
    });
    difixBox.addEventListener('pointerup', () => { difixDrag = false; });
  }

  // Smooth direct GPU mouse drag / wheel / pan + Click-to-Select 3D Target!
  let drag = null;
  let downPos = null;
  const dom = renderer.domElement;
  dom.addEventListener('pointerdown', e => {
    dom.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
    downPos = { x: e.clientX, y: e.clientY };
  });
  const raycaster = new THREE.Raycaster();
  const ndcClick = new THREE.Vector2();
  const gndPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  const gndHit = new THREE.Vector3();

  dom.addEventListener('pointerup', e => {
    if (downPos && Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) < 5 && e.button === 0) {
      const rect = dom.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      if (freeDriveOn) {
        // Tap-to-Go: raycast click onto Y=0 road plane & clamp safely inside corridor!
        ndcClick.set((mx / Math.max(1, rect.width)) * 2 - 1, -(my / Math.max(1, rect.height)) * 2 + 1);
        raycaster.setFromCamera(ndcClick, camera);
        if (raycaster.ray.intersectPlane(gndPlane, gndHit)) {
          const dClick = Math.hypot(gndHit.x - fd.x, gndHit.z - fd.z);
          if (dClick > 1.5 && dClick < 150.0) {
            const pr = projectToCorridorSpine(gndHit.x, gndHit.z);
            const latCl = Math.max(-7.8, Math.min(7.8, pr.lat));
            const cpS = Math.cos(pr.psi), spS = Math.sin(pr.psi);
            const tx = pr.sx + latCl * cpS + Math.max(-6, Math.min(6, pr.lon)) * spS;
            const tz = pr.sz - latCl * spS + Math.max(-6, Math.min(6, pr.lon)) * cpS;
            fd.tapTarget = { x: tx, z: tz };
          }
        }
      } else {
        // Pick closest projected 3D vehicle center to mouse click!
        let bestId = -1, bestD = 42.0;
        const vTmp = new THREE.Vector3();
        for (const act of lastActiveActors) {
          vTmp.set(act.xw, 0.85, act.zw).project(camera);
          if (vTmp.z > -1 && vTmp.z < 1) {
            const sx = (vTmp.x * 0.5 + 0.5) * rect.width;
            const sy = (-vTmp.y * 0.5 + 0.5) * rect.height;
            const dPx = Math.hypot(mx - sx, my - sy);
            if (dPx < bestD) { bestD = dPx; bestId = act.aid; }
          }
        }
        if (bestId >= 0) selectedActorId = bestId;
      }
    }
    drag = null;
  });
  dom.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) > 1.5) userCamOverride = true;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) {
      const a = camState.az * Math.PI / 180.0;
      const scale = Math.max(0.02, camState.d * 0.0022);
      camState.sx -= (dx * Math.cos(a) + dy * Math.sin(a)) * scale;
      camState.sy += (-dx * Math.sin(a) + dy * Math.cos(a)) * scale;
    } else {
      camState.az = (camState.az + dx * 0.32) % 360.0;
      camState.h = Math.max(1.4, Math.min(165.0, camState.h + dy * 0.065 * Math.max(1.0, camState.h / 11.0)));
    }
  });
  dom.addEventListener('contextmenu', e => e.preventDefault());
  dom.addEventListener('wheel', e => {
    e.preventDefault();
    userCamOverride = true;
    camState.d = Math.max(3.8, Math.min(170.0, camState.d * (e.deltaY > 0 ? 1.08 : 0.925)));
  }, { passive: false });
  window.addEventListener('keyup', e => { keysDown.delete(e.code); });
  window.addEventListener('blur', () => { keysDown.clear(); });
  window.addEventListener('keydown', e => {
    if (document.activeElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) {
      if (e.code === 'Escape') {
        window.toggleClipDrawer(false);
        window.toggleMapMode(false);
      }
      return;
    }
    keysDown.add(e.code);
    if (e.code === 'KeyM') { e.preventDefault(); window.toggleMapMode(); return; }
    if (mapModeOpen) {
      if (e.code === 'Escape') { window.toggleMapMode(false); }
      return;
    }
    if (e.code === 'KeyF') { e.preventDefault(); window.toggleFreeDrive(); return; }
    if (e.code === 'KeyC') { e.preventDefault(); window.cycleCarModel(); return; }
    if (e.code === 'KeyO') { e.preventDefault(); window.toggleClipDrawer(); return; }
    if (e.code === 'KeyG') { e.preventDefault(); window.toggleSplitCurtain(); return; }
    if (e.code === 'KeyJ') { e.preventDefault(); window.toggleAutoJunction(); return; }
    if (e.code === 'KeyV') {
      const nxt = viewMode === '3d' ? 'split' : (viewMode === 'split' ? 'raw' : '3d');
      window.setViewMode(nxt);
      return;
    }
    if (e.code === 'Escape') {
      document.getElementById('difix_overlay').style.display = 'none';
      window.toggleClipDrawer(false);
      window.clearSelectedTarget();
      if (freeDriveOn) window.toggleFreeDrive();
      return;
    }
    if (freeDriveOn) {
      if (['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space'].includes(e.code)) e.preventDefault();
      return;
    }
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    if (e.code === 'ArrowRight') {
      curFrame = Math.min(M.ego_frames.length - 1, curFrame + 2);
      sl.value = Math.round(curFrame);
      if (viewMode !== '3d') rawVid.currentTime = curFrame / M.fps;
    }
    if (e.code === 'ArrowLeft') {
      curFrame = Math.max(0, curFrame - 2);
      sl.value = Math.round(curFrame);
      if (viewMode !== '3d') rawVid.currentTime = curFrame / M.fps;
    }
  });

  // =========================================================================
  // 5. DASHCAM DIRECTORY SCANNER, MAP MODEL PICKER & MULTI-CLIP SWITCHER
  // =========================================================================
  const clipDrawer = document.getElementById('clip_drawer');
  const clipListEl = document.getElementById('clip_list');
  const scanStatEl = document.getElementById('scan_stat');
  const mapOverlayEl = document.getElementById('map_overlay');
  let scannedEvents = [];
  let activeCat = 'all';
  let hasScannedOnce = false;
  let mapModeOpen = false;
  let mapPicker = null;

  function ensureMapPicker() {
    if (mapPicker || !window.TeslaCamMapPicker) return mapPicker;
    mapPicker = new window.TeslaCamMapPicker({
      overlayEl: mapOverlayEl,
      viewportEl: document.getElementById('map_viewport'),
      planeEl: document.getElementById('map_plane'),
      tileCanvas: document.getElementById('map_tile_canvas'),
      overlayCanvas: document.getElementById('map_ov_canvas'),
      markerLayer: document.getElementById('map_markers'),
      hoverCardEl: document.getElementById('map_hover_card'),
      inspectorEl: document.getElementById('map_inspector'),
      statusEl: document.getElementById('map_status_txt'),
      coordEl: document.getElementById('map_coord_txt'),
      regionBarEl: document.getElementById('map_region_bar'),
      getActiveClipId: () => activeClipId,
      getActiveClipPrefix: () => M.clip_prefix || '',
      onOpenCached: (cached) => {
        const vw = cached.mode === 'fast_raw' ? 'raw' : (cached.has_nsr_bake ? '3d' : 'split');
        location.href = '/?clip=' + encodeURIComponent(cached.clip_id) + '&view=' + vw;
      },
      onLaunchSegment: (ev, seg, mode, startSec, durSec) => {
        const targetView = mode === 'fast_raw' ? 'raw' : (mode === 'full_3d_nsr' ? '3d' : 'split');
        window.toggleMapMode(false);
        window.startClipBuild(seg.prefix, startSec, durSec, mode, targetView, `${ev.title} (${seg.stem})`);
      },
      onSwitchToList: () => {
        window.toggleMapMode(false);
        window.toggleClipDrawer(true);
      }
    });
    return mapPicker;
  }

  window.toggleMapMode = async function(forceOpen, focusCur) {
    const nextOpen = (typeof forceOpen === 'boolean') ? forceOpen : !mapModeOpen;
    mapModeOpen = nextOpen;
    mapOverlayEl.style.display = nextOpen ? 'flex' : 'none';
    if (nextOpen) {
      clipDrawer.style.display = 'none';
      const mp = ensureMapPicker();
      if (mp) mp.setVisible(true);
      if (!hasScannedOnce) {
        await window.scanDirectory();
      } else if (mp) {
        mp.setEvents(scannedEvents);
      }
      if (focusCur && mp) {
        mp.focusCurrentClip();
      }
    } else if (mapPicker) {
      mapPicker.setVisible(false);
    }
  };

  window.syncAndScanFromMap = async function() {
    const v = (document.getElementById('mp_dir_inp').value || '').trim();
    if (v) document.getElementById('dir_inp').value = v;
    const btn = document.getElementById('mp_scan_btn');
    if (btn) { btn.disabled = true; btn.textContent = '⏳...'; }
    await window.scanDirectory();
    if (btn) { btn.disabled = false; btn.textContent = '🔄 扫描'; }
  };

  window.onMapSearch = function(val) {
    if (mapPicker) mapPicker.setSearch(val);
  };

  window.setMapCat = function(cat, el) {
    document.querySelectorAll('[data-mcat]').forEach(p => p.classList.toggle('on', p === el));
    if (mapPicker) mapPicker.setCategory(cat);
  };

  window.setMapStyle = function(st, el) {
    ['mp_st_dark', 'mp_st_sat', 'mp_st_std'].forEach(id => {
      const n = document.getElementById(id);
      if (n) n.classList.toggle('on', n === el);
    });
    if (mapPicker) mapPicker.setStyleMode(st);
  };

  window.toggleMap25D = function(el) {
    const next = !el.classList.contains('on');
    el.classList.toggle('on', next);
    if (mapPicker) mapPicker.set25D(next);
  };

  window.toggleMapRoute = function(el) {
    const next = !el.classList.contains('on');
    el.classList.toggle('on', next);
    if (mapPicker) mapPicker.setShowRoute(next);
  };

  window.mapZoomStep = function(delta) {
    if (mapPicker) mapPicker.zoomBy(delta);
  };

  window.mapLocateCurrent = function() {
    if (mapPicker) mapPicker.focusCurrentClip();
  };

  function escHtml(s) {
    return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }

  window.openTechPage = function() {
    location.href = '/tech?clip=' + encodeURIComponent(activeClipId) + '&view=' + encodeURIComponent(viewMode);
  };

  window.toggleClipDrawer = function(forceOpen) {
    const isOpen = clipDrawer.style.display === 'flex';
    const nextOpen = (typeof forceOpen === 'boolean') ? forceOpen : !isOpen;
    clipDrawer.style.display = nextOpen ? 'flex' : 'none';
    if (nextOpen && !hasScannedOnce) {
      window.scanDirectory();
    }
  };

  window.setClipCat = function(cat, el) {
    activeCat = cat;
    document.querySelectorAll('.cat_pill').forEach(p => p.classList.toggle('on', p === el));
    window.renderClipList();
  };

  window.scanDirectory = async function() {
    const rootVal = document.getElementById('dir_inp').value.trim();
    const btn = document.getElementById('btn_scan_dir');
    btn.disabled = true;
    btn.textContent = '⏳ 扫描中...';
    scanStatEl.textContent = '正在扫描目录与解析 event.json / 四路 MP4 视频段...';
    try {
      const resp = await fetch('/api/scan_dir?root=' + encodeURIComponent(rootVal));
      const data = await resp.json();
      if (!data.ok) {
        scanStatEl.textContent = '❌ ' + (data.error || '目录扫描失败');
        scannedEvents = [];
        clipListEl.innerHTML = `<div style="padding:20px;color:#fda4af;text-align:center">${escHtml(data.error || '无法读取该目录')}</div>`;
        return;
      }
      hasScannedOnce = true;
      scannedEvents = data.events || [];
      if (data.scan_root) {
        document.getElementById('dir_inp').value = data.scan_root;
        const mpDir = document.getElementById('mp_dir_inp');
        if (mpDir) mpDir.value = data.scan_root;
      }
      const c = data.counts || {};
      scanStatEl.textContent = `✅ 扫描完成 (${data.scan_ms}ms)：共 ${data.total_events} 组事件 / ${data.total_segments} 段四路录像 (地图定位 ${c.geolocated||0} · 已缓存 ${c.cached||0} · Saved ${c.saved||0} · Recent ${c.recent||0} · Sentry ${c.sentry||0})`;
      document.querySelector('[data-cat="all"]').textContent = `全部 (${data.total_events})`;
      document.querySelector('[data-cat="cached"]').textContent = `⭐ 已缓存 (${c.cached||0})`;
      document.querySelector('[data-cat="saved"]').textContent = `📌 Saved (${c.saved||0})`;
      document.querySelector('[data-cat="recent"]').textContent = `🕒 Recent (${c.recent||0})`;
      document.querySelector('[data-cat="sentry"]').textContent = `🛡️ Sentry (${c.sentry||0})`;
      const mpAll = document.querySelector('[data-mcat="all"]');
      const mpCac = document.querySelector('[data-mcat="cached"]');
      const mpSav = document.querySelector('[data-mcat="saved"]');
      const mpSen = document.querySelector('[data-mcat="sentry"]');
      if (mpAll) mpAll.textContent = `全部 (${c.geolocated||0})`;
      if (mpCac) mpCac.textContent = `🌟 已建3D (${scannedEvents.filter(e=>e.has_geo && e.has_cached).length})`;
      if (mpSav) mpSav.textContent = `📌 驾驶 (${scannedEvents.filter(e=>e.has_geo && (e.category==='saved'||e.category==='custom')).length})`;
      if (mpSen) mpSen.textContent = `🛡️ 哨兵 (${scannedEvents.filter(e=>e.has_geo && e.category==='sentry').length})`;
      window.renderClipList();
      if (mapPicker) mapPicker.setEvents(scannedEvents);
    } catch (err) {
      scanStatEl.textContent = '❌ 扫描请求异常: ' + err;
    } finally {
      btn.disabled = false;
      btn.textContent = '🔄 扫描目录';
    }
  };

  window.onSegSelectChange = function(evIdx) {
    const ev = scannedEvents[evIdx];
    const sel = document.getElementById('seg_sel_' + evIdx);
    const cacheBtn = document.getElementById('btn_cache_' + evIdx);
    if (!ev || !sel || !cacheBtn) return;
    const seg = ev.segments[parseInt(sel.value, 10) || 0];
    if (seg && seg.cached) {
      cacheBtn.style.display = 'inline-block';
      cacheBtn.textContent = '▶ 秒开 ' + seg.cached.label;
    } else {
      cacheBtn.style.display = 'none';
    }
  };

  window.openCachedSegment = function(evIdx) {
    const ev = scannedEvents[evIdx];
    const sel = document.getElementById('seg_sel_' + evIdx);
    if (!ev || !sel) return;
    const seg = ev.segments[parseInt(sel.value, 10) || 0];
    if (seg && seg.cached) {
      const vw = seg.cached.mode === 'fast_raw' ? 'raw' : (seg.cached.has_nsr_bake ? '3d' : 'split');
      location.href = '/?clip=' + encodeURIComponent(seg.cached.clip_id) + '&view=' + vw;
    }
  };

  window.playSelectedSegment = function(evIdx, mode) {
    const ev = scannedEvents[evIdx];
    const sel = document.getElementById('seg_sel_' + evIdx);
    if (!ev || !sel) return;
    const seg = ev.segments[parseInt(sel.value, 10) || 0];
    if (!seg) return;
    const startSec = mode === 'fast_raw' ? 0.0 : parseFloat(document.getElementById('sel_start_sec').value || '6');
    const durSec = mode === 'fast_raw' ? 58.0 : parseFloat(document.getElementById('sel_dur_sec').value || '16');
    const targetView = mode === 'fast_raw' ? 'raw' : (mode === 'full_3d_nsr' ? '3d' : 'split');
    window.startClipBuild(seg.prefix, startSec, durSec, mode, targetView, `${ev.title} (${seg.stem})`);
  };

  window.upgradeCurrentWindowTo3D = function() {
    if (!M.clip_prefix) return;
    const curSec = Math.max(0, Math.floor((M.start_sec || 0) + curFrame / M.fps - 2));
    window.startClipBuild(M.clip_prefix, curSec, 16.0, 'full_3d_ai', 'split', M.scene_title);
  };

  window.upgradeCurrentClipToNsr = function() {
    if (!M.clip_prefix) return;
    window.startClipBuild(M.clip_prefix, M.start_sec || 6.0, Math.round(M.duration_sec || 16.0), 'full_3d_nsr', '3d', M.scene_title);
  };

  window.startClipBuild = async function(clipPrefix, startSec, durationSec, mode, targetView, labelTitle) {
    const modal = document.getElementById('build_modal');
    const bmTitle = document.getElementById('bm_title');
    const bmFill = document.getElementById('bm_fill');
    const bmMsg = document.getElementById('bm_msg');
    const bmPct = document.getElementById('bm_pct');

    playing = false;
    pl.textContent = '▶ 播放';
    rawVid.pause();

    bmTitle.textContent = (
      mode === 'fast_raw' ? '⚡ 正在极速合成四路原片与遥测: ' :
      (mode === 'full_3d_nsr' ? '🌟 NeuralSRender 5B 正在烘焙写实 3D 世界: ' : '🌐 RTX GPU 正在三维重建街区与 AI 识别: ')
    ) + (labelTitle || '');
    bmFill.style.width = '6%';
    bmPct.textContent = '6%';
    bmMsg.textContent = '正在提交任务至本地显卡工作站...';
    modal.style.display = 'flex';

    try {
      const resp = await fetch('/api/build_clip', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          clip_prefix: clipPrefix,
          start_sec: startSec,
          duration_sec: durationSec,
          mode: mode,
          target_view: targetView || (mode === 'fast_raw' ? 'raw' : 'split')
        })
      });
      const res = await resp.json();
      if (!res.ok) {
        bmMsg.textContent = '❌ ' + (res.error || '启动失败');
        setTimeout(() => { modal.style.display = 'none'; }, 2600);
        return;
      }
      if (res.instant && res.clip_id) {
        bmFill.style.width = '100%';
        bmPct.textContent = '100%';
        bmMsg.textContent = '✅ 已命中本地缓存，立即跳转播放...';
        location.href = '/?clip=' + encodeURIComponent(res.clip_id) + '&view=' + encodeURIComponent(targetView || 'split');
        return;
      }
      // Poll `/api/job_status` until complete
      while (true) {
        await new Promise(r => setTimeout(r, 450));
        const sr = await fetch('/api/job_status');
        const st = await sr.json();
        const pct = Math.max(5, Math.min(100, st.pct || 8));
        bmFill.style.width = pct + '%';
        bmPct.textContent = pct + '%';
        bmMsg.textContent = (st.msg || '处理中...') + (st.elapsed_sec ? ` (${st.elapsed_sec}s)` : '');
        if (st.error) {
          bmMsg.textContent = '❌ 重建出错: ' + st.error;
          setTimeout(() => { modal.style.display = 'none'; }, 3500);
          return;
        }
        if (st.done && st.clip_id) {
          location.href = '/?clip=' + encodeURIComponent(st.clip_id) + '&view=' + encodeURIComponent(st.target_view || targetView || 'split');
          return;
        }
      }
    } catch (err) {
      bmMsg.textContent = '❌ 网络异常: ' + err;
      setTimeout(() => { modal.style.display = 'none'; }, 3000);
    }
  };

  window.renderClipList = function() {
    const q = (document.getElementById('clip_search').value || '').trim().toLowerCase();
    const matched = [];
    for (let i = 0; i < scannedEvents.length; i++) {
      const ev = scannedEvents[i];
      if (activeCat === 'cached' && !ev.has_cached) continue;
      if (activeCat === 'saved' && ev.category !== 'saved' && ev.category !== 'custom') continue;
      if (activeCat === 'recent' && ev.category !== 'recent') continue;
      if (activeCat === 'sentry' && ev.category !== 'sentry') continue;
      if (q) {
        const hay = `${ev.title} ${ev.folder_name} ${ev.reason} ${ev.timestamp}`.toLowerCase();
        if (!hay.includes(q)) continue;
      }
      matched.push({ ev, idx: i });
      if (matched.length >= 90) break;
    }
    if (!matched.length) {
      clipListEl.innerHTML = '<div style="padding:24px;text-align:center;color:#7e92b2">没有匹配的记录仪视频片段</div>';
      return;
    }
    const html = [];
    for (const { ev, idx } of matched) {
      const recSeg = ev.segments[ev.recommended_idx] || ev.segments[0];
      const isCur = ev.segments.some(s => (s.cached && s.cached.clip_id === activeClipId) || (M.clip_prefix && s.prefix.toLowerCase() === M.clip_prefix.toLowerCase()));
      const thumbHtml = ev.has_thumb
        ? `<img class="ev_thumb" loading="lazy" src="/api/thumb?path=${encodeURIComponent(ev.thumb_path)}" alt="thumb">`
        : `<div class="ev_thumb">🎥</div>`;

      let bdgHtml = '';
      if (isCur) bdgHtml += `<span class="bdg_cur">🟢 当前播放</span>`;
      if (recSeg && recSeg.cached) {
        const clsB = recSeg.cached.has_nsr_bake ? 'bdg_nsr' : (recSeg.cached.mode === 'fast_raw' ? 'bdg_fast' : 'bdg_3d');
        bdgHtml += `<span class="${clsB}">${escHtml(recSeg.cached.label)}</span>`;
      }

      const optsHtml = ev.segments.map((s, si) => {
        const tag = (s.cached ? ` [⭐${s.cached.label}]` : (si === ev.recommended_idx ? ' [★触发段]' : ''));
        const selAttr = (si === ev.recommended_idx) ? ' selected' : '';
        return `<option value="${si}"${selAttr}>第${si+1}/${ev.segment_count}段 · ${escHtml(s.stem)} (${s.size_mb}MB)${escHtml(tag)}</option>`;
      }).join('');

      const showCacheBtn = (recSeg && recSeg.cached) ? 'inline-block' : 'none';
      const cacheBtnLbl = (recSeg && recSeg.cached) ? ('▶ 秒开 ' + recSeg.cached.label) : '▶ 秒开缓存';

      html.push(
        `<div class="ev_card${isCur ? ' is_cur' : ''}">` +
          thumbHtml +
          `<div class="ev_body">` +
            `<div class="ev_top"><span class="ev_title">${escHtml(ev.title)}</span>${bdgHtml}</div>` +
            `<div class="ev_meta"><span>🕒 ${escHtml(ev.timestamp)}</span><span>${escHtml(ev.reason)}</span><span>📁 ${ev.segment_count} 段四路视频</span></div>` +
            `<select id="seg_sel_${idx}" class="cd_sel" onchange="onSegSelectChange(${idx})">${optsHtml}</select>` +
            `<div class="ev_act">` +
              `<button id="btn_cache_${idx}" class="btn_cache_go" style="display:${showCacheBtn}" onclick="openCachedSegment(${idx})">${escHtml(cacheBtnLbl)}</button>` +
              `<button class="btn_nsr_go" onclick="playSelectedSegment(${idx},'full_3d_nsr')">🌟 神经烘焙3D</button>` +
              `<button class="btn_3d_go" onclick="playSelectedSegment(${idx},'full_3d_ai')">🌐 3D世界 + AI识别</button>` +
              `<button class="btn_fast_go" onclick="playSelectedSegment(${idx},'fast_raw')">⚡ 四路原片极速直放</button>` +
            `</div>` +
          `</div>` +
        `</div>`
      );
    }
    clipListEl.innerHTML = html.join('');
  };

  // Optional 1-click NVIDIA Difix3D+ CUDA Neural Enhancement on any paused 360 view!
  window.runDifixCurrentView = async function() {
    const btn = document.getElementById('btn_difix');
    const origTxt = btn.textContent;
    playing = false; pl.textContent = '▶ 播放';
    btn.textContent = '⚡ RTX Difix3D+ 推理中...';
    btn.disabled = true;
    try {
      renderer.render(scene, camera);
      const dataUrl = renderer.domElement.toDataURL('image/jpeg', 0.94);
      const resp = await fetch('/difix_enhance', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl })
      });
      const res = await resp.json();
      if (res.image) {
        document.getElementById('difix_raw_img').src = dataUrl;
        document.getElementById('difix_img').src = res.image;
        setDifixRatio(0.5);
        document.getElementById('difix_overlay').style.display = 'flex';
      }
    } catch (err) {
      console.error(err);
    } finally {
      btn.textContent = origTxt;
      btn.disabled = false;
    }
  };

  function updateWorldAtFrame(fFloat, dtSec) {
    const nTot = M.ego_frames.length;
    const i0 = Math.max(0, Math.min(nTot - 1, Math.floor(fFloat)));
    const i1 = Math.min(nTot - 1, i0 + 1);
    const fr = fFloat - i0;
    const e0 = M.ego_frames[i0], e1 = M.ego_frames[i1];

    const recT = e0[0] * (1 - fr) + e1[0] * fr;
    let ex = e0[1] * (1 - fr) + e1[1] * fr;
    let ez = e0[2] * (1 - fr) + e1[2] * fr;
    let dpsi = e1[3] - e0[3];
    if (dpsi > Math.PI) dpsi -= 2 * Math.PI;
    if (dpsi < -Math.PI) dpsi += 2 * Math.PI;
    let psi = e0[3] + dpsi * fr;
    let spd = e0[4] * (1 - fr) + e1[4] * fr;
    const steer = e0[5] * (1 - fr) + e1[5] * fr;
    let brk = e0[6];
    let bL = e0[7] || 0;
    let bR = e0[8] || 0;
    let deltaRad = -(steer / M.steer_ratio) * Math.PI / 180.0;
    let tSec = recT;

    if (freeDriveOn) {
      fd.clock += dtSec;
      tSec = fd.clock;
      const kGas = keysDown.has('KeyW') || keysDown.has('ArrowUp');
      const kBrk = keysDown.has('KeyS') || keysDown.has('ArrowDown');
      const kLeft = keysDown.has('KeyA') || keysDown.has('ArrowLeft');
      const kRight = keysDown.has('KeyD') || keysDown.has('ArrowRight');
      const kHand = keysDown.has('Space');
      const manualAct = kGas || kBrk || kLeft || kRight || kHand;
      if (manualAct) fd.tapTarget = null;

      let tgtSteer = 0.0;
      fd.brk = 0;
      if (fd.tapTarget) {
        const dxT = fd.tapTarget.x - fd.x;
        const dzT = fd.tapTarget.z - fd.z;
        const distT = Math.hypot(dxT, dzT);
        if (distT < 1.35) {
          fd.tapTarget = null;
          fd.v *= Math.exp(-dtSec * 6.0);
          fd.brk = 1;
        } else {
          let alp = Math.atan2(dxT, dzT) - fd.psi;
          while (alp > Math.PI) alp -= 2 * Math.PI;
          while (alp < -Math.PI) alp += 2 * Math.PI;
          const ld = Math.max(3.5, Math.min(12.0, distT));
          tgtSteer = Math.max(-0.54, Math.min(0.54, Math.atan2(2.0 * 2.88 * Math.sin(alp), ld)));
          const desV = Math.min(13.5, Math.max(2.4, distT * 0.78)) * Math.max(0.35, Math.cos(alp));
          if (fd.v < desV) fd.v = Math.min(desV, fd.v + 7.5 * dtSec);
          else { fd.v = Math.max(desV, fd.v - 9.0 * dtSec); fd.brk = (fd.v - desV > 1.2) ? 1 : 0; }
        }
      } else {
        const steerIn = (kLeft ? 1 : 0) - (kRight ? 1 : 0);
        const maxSt = 0.56 / (1.0 + Math.abs(fd.v) * 0.032);
        tgtSteer = steerIn * maxSt;
        if (kHand) {
          fd.v *= Math.exp(-dtSec * 9.5);
          if (Math.abs(fd.v) < 0.15) fd.v = 0.0;
          fd.brk = 1;
        } else if (kGas) {
          fd.v = Math.min(18.5, fd.v + 9.8 * dtSec);
        } else if (kBrk) {
          if (fd.v > 0.3) { fd.v = Math.max(0.0, fd.v - 13.5 * dtSec); fd.brk = 1; }
          else { fd.v = Math.max(-5.5, fd.v - 5.5 * dtSec); }
        } else {
          fd.v *= Math.exp(-dtSec * 1.65);
          if (Math.abs(fd.v) < 0.06) fd.v = 0.0;
        }
      }

      fd.steerRad += (tgtSteer - fd.steerRad) * Math.min(1.0, dtSec * 8.5);
      const ds = fd.v * dtSec;
      const dPsiFd = ds * Math.tan(fd.steerRad) / 2.88;
      fd.x += ds * Math.sin(fd.psi + 0.5 * dPsiFd);
      fd.z += ds * Math.cos(fd.psi + 0.5 * dPsiFd);
      fd.psi += dPsiFd;
      while (fd.psi > Math.PI) fd.psi -= 2 * Math.PI;
      while (fd.psi < -Math.PI) fd.psi += 2 * Math.PI;

      // Corridor Soft-Boundary Guard (prevents driving through walls or into empty void!)
      const prC = projectToCorridorSpine(fd.x, fd.z);
      const maxLat = 8.2;
      let hitEdge = false;
      if (Math.abs(prC.lat) > maxLat) {
        const clLat = Math.sign(prC.lat) * maxLat;
        const cpS = Math.cos(prC.psi), spS = Math.sin(prC.psi);
        fd.x = prC.sx + clLat * cpS + prC.lon * spS;
        fd.z = prC.sz - clLat * spS + prC.lon * cpS;
        fd.v *= 0.85;
        hitEdge = true;
      }
      if ((prC.atStart && prC.lon < -3.0) || (prC.atEnd && prC.lon > 4.0)) {
        const clLon = prC.atStart ? -3.0 : 4.0;
        const cpS = Math.cos(prC.psi), spS = Math.sin(prC.psi);
        fd.x = prC.sx + Math.max(-maxLat, Math.min(maxLat, prC.lat)) * cpS + clLon * spS;
        fd.z = prC.sz - Math.max(-maxLat, Math.min(maxLat, prC.lat)) * spS + clLon * cpS;
        fd.v = 0.0;
        fd.tapTarget = null;
        hitEdge = true;
      }
      if (hitEdge) fd.edgeWarn = 1.6;
      else fd.edgeWarn = Math.max(0.0, fd.edgeWarn - dtSec);

      ex = fd.x; ez = fd.z; psi = fd.psi; spd = fd.v; deltaRad = fd.steerRad; brk = fd.brk;
      bL = (fd.steerRad > 0.14) ? 1 : 0;
      bR = (fd.steerRad < -0.14) ? 1 : 0;

      // Update Tap-to-Go Beacon & Free-Drive HUD Pill
      if (fd.tapTarget) {
        tapBeacon.visible = true;
        tapBeacon.position.set(fd.tapTarget.x, 0.0, fd.tapTarget.z);
        tapRingMesh.rotation.z = fd.clock * 3.0;
        const pulse = 1.0 + 0.12 * Math.sin(fd.clock * 5.0);
        tapRingMesh.scale.set(pulse, pulse, 1);
      } else {
        tapBeacon.visible = false;
      }
      const dh = document.getElementById('drive_hud');
      if (dh) {
        if (fd.edgeWarn > 0.05) {
          dh.textContent = '⚠ 已接近重建走廊边界，自动辅助回正 · WASD驾驶 · F退出';
        } else if (fd.tapTarget) {
          const dRem = Math.hypot(fd.tapTarget.x - fd.x, fd.tapTarget.z - fd.z);
          dh.textContent = `🎯 FSD 自动前往点击目标 (${dRem.toFixed(1)}m) · WASD随时接管 · C换车 · F退出`;
        } else {
          dh.textContent = `🎮 自由试驾中 (${CAR_PRESETS[carPresetIdx].id.toUpperCase()}) · WASD驾驶 · 点击路面 Tap-to-Go · C换车 · F退出`;
        }
      }
    }

    uEgoPos.value.set(ex, 0.0, ez);
    hudSpd.textContent = Math.round(Math.abs(spd) * 3.6);

    // Update Hero Tesla pose, brake lights, turn blinkers & spinning/steering 4-wheel rig
    egoGrp.position.set(ex, 0.0, ez);
    egoGrp.rotation.set(0, psi, 0);
    egoTailMat.uniforms.u_emissive.value.set(brk ? 2.15 : 0.72, brk ? 0.10 : 0.04, brk ? 0.05 : 0.03);
    const blinkOn = Math.sin(tSec * 14.0) > 0.0;
    egoBlinkerLMat.uniforms.u_emissive.value.set((bL && blinkOn) ? 2.2 : 0.0, (bL && blinkOn) ? 1.1 : 0.0, 0.0);
    egoBlinkerRMat.uniforms.u_emissive.value.set((bR && blinkOn) ? 2.2 : 0.0, (bR && blinkOn) ? 1.1 : 0.0, 0.0);
    if (playing || freeDriveOn) wheelSpin += (spd * dtSec) / 0.345;
    for (const wr of egoWheelRigs) {
      wr.steerPivot.rotation.y = wr.isFront ? deltaRad : 0.0;
      wr.spinPivot.rotation.x = wheelSpin;
    }

    // Update FSD v15 Path Carpet Ribbon (live predicted steering arc in Free Drive, or 36Hz SEI ahead!)
    carpetMat.uniforms.u_time.value = tSec;
    const posArr = carpetGeo.attributes.position.array;
    const uvArr = carpetGeo.attributes.uv.array;
    let segK = 0;
    if (freeDriveOn) {
      let sxF = ex, szF = ez, spF = psi;
      const stepM = 0.72;
      const stCurve = fd.tapTarget ? fd.steerRad : (Math.abs(fd.steerRad) > 0.01 ? fd.steerRad : 0.0);
      for (let k = 0; k <= MAX_CARPET_SEGS; k++) {
        const dUse = 2.5 + k * stepM;
        const nSteps = (k === 0) ? 3 : 1;
        for (let r = 0; r < nSteps; r++) {
          const dsP = (k === 0 ? 2.5 / 3.0 : stepM);
          let stStep = stCurve;
          if (fd.tapTarget) {
            const dxT = fd.tapTarget.x - sxF, dzT = fd.tapTarget.z - szF;
            const dRem = Math.hypot(dxT, dzT);
            if (dRem < 1.0) break;
            let alp = Math.atan2(dxT, dzT) - spF;
            while (alp > Math.PI) alp -= 2 * Math.PI;
            while (alp < -Math.PI) alp += 2 * Math.PI;
            stStep = Math.max(-0.54, Math.min(0.54, Math.atan2(2.0 * 2.88 * Math.sin(alp), Math.max(3.2, dRem))));
          }
          const dpP = dsP * Math.tan(stStep) / 2.88;
          sxF += dsP * Math.sin(spF + 0.5 * dpP);
          szF += dsP * Math.cos(spF + 0.5 * dpP);
          spF += dpP;
        }
        const cj = Math.cos(spF), sj = Math.sin(spF);
        const hw = 0.76 * (1.0 - 0.22 * Math.min(1.0, (dUse - 2.5) / 21.0));
        const b = segK * 6, bu = segK * 4;
        posArr[b]   = sxF + hw * cj; posArr[b+1] = 0.038; posArr[b+2] = szF - hw * sj;
        posArr[b+3] = sxF - hw * cj; posArr[b+4] = 0.038; posArr[b+5] = szF + hw * sj;
        uvArr[bu] = -1.0; uvArr[bu+1] = dUse;
        uvArr[bu+2] = 1.0; uvArr[bu+3] = dUse;
        segK++;
        if (dUse >= 23.5) break;
      }
    } else {
      let distAcc = 0.0, px = ex, pz = ez;
      for (let j = i0; j < Math.min(nTot, i0 + 160) && segK <= MAX_CARPET_SEGS; j += 2) {
        const ej = M.ego_frames[j];
        distAcc += Math.hypot(ej[1] - px, ej[2] - pz);
        px = ej[1]; pz = ej[2];
        if (distAcc < 2.5 && j > i0) continue;
        const dUse = Math.max(2.5, distAcc);
        const cj = Math.cos(ej[3]), sj = Math.sin(ej[3]);
        const hw = 0.74 * (1.0 - 0.22 * Math.min(1.0, (dUse - 2.5) / 21.0));
        const b = segK * 6, bu = segK * 4;
        posArr[b]   = ej[1] + hw * cj; posArr[b+1] = 0.038; posArr[b+2] = ej[2] - hw * sj;
        posArr[b+3] = ej[1] - hw * cj; posArr[b+4] = 0.038; posArr[b+5] = ej[2] + hw * sj;
        uvArr[bu] = -1.0; uvArr[bu+1] = dUse;
        uvArr[bu+2] = 1.0; uvArr[bu+3] = dUse;
        segK++;
        if (dUse >= 23.5) break;
      }
    }
    if (segK > 0) {
      const lastB = (segK - 1) * 6, lastU = (segK - 1) * 4;
      for (let k = segK; k <= MAX_CARPET_SEGS; k++) {
        const b = k * 6, bu = k * 4;
        posArr[b]=posArr[lastB]; posArr[b+1]=posArr[lastB+1]; posArr[b+2]=posArr[lastB+2];
        posArr[b+3]=posArr[lastB+3]; posArr[b+4]=posArr[lastB+4]; posArr[b+5]=posArr[lastB+5];
        uvArr[bu]=uvArr[lastU]; uvArr[bu+1]=uvArr[lastU+1]; uvArr[bu+2]=uvArr[lastU+2]; uvArr[bu+3]=uvArr[lastU+3];
      }
      carpetGeo.attributes.position.needsUpdate = true;
      carpetGeo.attributes.uv.needsUpdate = true;
      carpetMesh.visible = (segK >= 2);
    } else {
      carpetMesh.visible = false;
    }

    // Update all 35+ 4D Real Vehicles, Riders & Pedestrians with smooth sub-frame interpolation!
    const acts0 = M.frames_actors[i0];
    const acts1Map = new Map();
    for (const a1 of M.frames_actors[i1]) acts1Map.set(a1[0], a1);

    const usedCounts = { 0:0, 1:0, 2:0, 3:0, 4:0, 5:0 };
    lastActiveActors = [];
    let foundLocked = null;
    const cp = Math.cos(psi), sp = Math.sin(psi);

    for (let ai = 0; ai < acts0.length; ai++) {
      const a = acts0[ai];
      const [aid, cId, x0, z0, y0, pr, pg, pb, slotId, hr, hf, hs, brkA] = a;
      let xw = x0, zw = z0, yaw = y0, spdKmh = 0.0;
      const a1 = acts1Map.get(aid);
      if (a1) {
        const dtF = Math.max(0.01, e1[0] - e0[0]);
        spdKmh = Math.hypot(a1[2] - x0, a1[3] - z0) / dtF * 3.6;
        if (fr > 0.001) {
          xw = x0 + (a1[2] - x0) * fr;
          zw = z0 + (a1[3] - z0) * fr;
          let dy = a1[4] - y0;
          if (dy > Math.PI) dy -= 2 * Math.PI;
          if (dy < -Math.PI) dy += 2 * Math.PI;
          yaw = y0 + dy * fr;
        }
      }
      const dxE = xw - ex, dzE = zw - ez;
      const xvE = dxE * cp - dzE * sp, zvE = dxE * sp + dzE * cp;
      const actObj = { aid, cId, xw, zw, yaw, xvE, zvE, spdKmh };
      lastActiveActors.push(actObj);
      if (aid === selectedActorId) foundLocked = actObj;

      const pool = pools[cId];
      const idx = usedCounts[cId]++;
      while (pool.length <= idx) pool.push(createActorRig(cId));
      const rig = pool[idx];
      rig.grp.visible = !(freeDriveOn && Math.hypot(dxE, dzE) < 4.0);
      rig.grp.position.set(xw, 0.0, zw);
      rig.grp.rotation.set(0, yaw, 0);

      if (cId === 4) {
        const jCol = (aid % 4 === 0) ? [0.88,0.68,0.08] : ((aid % 2 === 0) ? [0.15,0.23,0.37] : [0.20,0.21,0.24]);
        rig.bodyMat.uniforms.u_base_color.value.set(...jCol);
      } else {
        rig.bodyMat.uniforms.u_base_color.value.set(pr, pg, pb);
      }
      if (rig.isCar) {
        rig.bodyMat.uniforms.u_slot.value = slotId;
        rig.bodyMat.uniforms.u_face_flags.value.set(hr, hf, hs);
        if (rig.tailMesh) rig.tailMesh.material = brkA ? sharedTailBrake : sharedTailNormal;
        if (rig.plateMesh) rig.plateMesh.material = (aid % 3 === 0) ? sharedPlateGreen : sharedPlateBlue;
      }

      // Optional 3D Wireframe Bounding Box in 3D World!
      while (box3DPool.length <= ai) {
        const ln = new THREE.LineSegments(unitBoxGeo, boxMatSame);
        scene.add(ln);
        box3DPool.push(ln);
      }
      const b3 = box3DPool[ai];
      if (layers.boxes3d || aid === selectedActorId) {
        const [bw, bh, bl] = ALL_DIMS[cId] || [1.86, 1.48, 4.66];
        b3.visible = true;
        b3.position.set(xw, bh * 0.5 + 0.02, zw);
        b3.rotation.set(0, yaw, 0);
        b3.scale.set(bw + 0.06, bh + 0.04, bl + 0.06);
        b3.material = (aid === selectedActorId) ? boxMatLock : ((Math.cos(yaw - psi) < 0) ? boxMatOnc : boxMatSame);
      } else {
        b3.visible = false;
      }
    }
    for (let k = acts0.length; k < box3DPool.length; k++) box3DPool[k].visible = false;
    for (let c = 0; c < 6; c++) {
      const pool = pools[c];
      for (let k = usedCounts[c]; k < pool.length; k++) pool[k].grp.visible = false;
    }

    // Update 3D Target Lock Beacon & Precision Telemetry Card!
    if (foundLocked) {
      lockBeacon.visible = true;
      lockBeacon.position.set(foundLocked.xw, 0.0, foundLocked.zw);
      ringMesh.rotation.z = tSec * 2.5;
      targetCard.style.display = 'block';
      tcTitle.textContent = `🎯 已精准锁定目标 #${foundLocked.aid} (${CLS_CN[foundLocked.cId]})`;
      const distM = Math.hypot(foundLocked.xvE, foundLocked.zvE);
      // Determine which cameras currently see this target
      const visCams = [];
      for (const [ci, cn] of CAM_NAMES.entries()) {
        const p = projectVehToRawTile(foundLocked.xvE, 0.75, foundLocked.zvE, cn);
        if (p && p[2]) visCams.push(['前视','后视','左后','右后'][ci]);
      }
      tcBody.innerHTML =
        `<div>距自车: <b>${distM.toFixed(2)} m</b></div>` +
        `<div>实时车速: <b>${foundLocked.spdKmh.toFixed(1)} km/h</b></div>` +
        `<div>纵向 Z: <b>${foundLocked.zvE >= 0 ? '+' : ''}${foundLocked.zvE.toFixed(2)} m</b></div>` +
        `<div>横向 X: <b>${foundLocked.xvE >= 0 ? '+' : ''}${foundLocked.xvE.toFixed(2)} m</b></div>` +
        `<div>AI朝向/车道: <b>${classifyLaneName(foundLocked.xvE, foundLocked.yaw, psi)}</b></div>` +
        `<div>识别相机: <b>${visCams.length ? visCams.join('+') : '盲区保持'}</b></div>`;
    } else {
      lockBeacon.visible = false;
      if (selectedActorId >= 0) targetCard.style.display = 'none';
    }

    // Junction Auto Bird's-Eye Camera & 3D Glowing Sky Turn Chevrons!
    const tW = freeDriveOn ? 0.0 : (turnIntensityArr[i0] || 0.0);
    const tSgn = turnSignArr[i0] || 1.0;
    const tDeg = turnPeakDegArr[i0] || 0.0;
    const jPill = document.getElementById('junction_pill');
    if (!freeDriveOn && autoJunctionOn && tW > 0.14) {
      skyTurnMat.uniforms.u_time.value = tSec;
      skyTurnMat.uniforms.u_alpha.value = Math.min(1.0, (tW - 0.10) / 0.35);
      // Neon sky-blue for left turn, luminous cyan-amber accent for right turn
      if (tSgn > 0) skyTurnMat.uniforms.u_color.value.set(0.16, 0.78, 1.0);
      else skyTurnMat.uniforms.u_color.value.set(0.24, 0.88, 0.72);
      let sDistA = 0.0, sxP = ex, szP = ez, sK = 0;
      const stPos = skyTurnGeo.attributes.position.array;
      const stUV = skyTurnGeo.attributes.uv.array;
      for (let j = i0; j < Math.min(nTot, i0 + 200) && sK <= MAX_SKY_SEGS; j += 2) {
        const ej = M.ego_frames[j];
        sDistA += Math.hypot(ej[1] - sxP, ej[2] - szP);
        sxP = ej[1]; szP = ej[2];
        if (sDistA < 3.4 && j > i0) continue;
        const dU = Math.max(3.4, sDistA);
        const cj = Math.cos(ej[3]), sj = Math.sin(ej[3]);
        const hwS = 1.38 * (1.0 - 0.18 * Math.min(1.0, (dU - 3.4) / 30.0));
        const b = sK * 6, bu = sK * 4;
        const ySky = 4.35 + 0.45 * Math.sin(Math.min(1.0, dU / 28.0) * Math.PI);
        stPos[b]   = ej[1] + hwS * cj; stPos[b+1] = ySky; stPos[b+2] = ej[2] - hwS * sj;
        stPos[b+3] = ej[1] - hwS * cj; stPos[b+4] = ySky; stPos[b+5] = ej[2] + hwS * sj;
        stUV[bu] = -1.0; stUV[bu+1] = dU;
        stUV[bu+2] = 1.0; stUV[bu+3] = dU;
        sK++;
        if (dU >= 34.0) break;
      }
      if (sK >= 2) {
        const lB = (sK - 1) * 6, lU = (sK - 1) * 4;
        for (let k = sK; k <= MAX_SKY_SEGS; k++) {
          const b = k * 6, bu = k * 4;
          stPos[b]=stPos[lB]; stPos[b+1]=stPos[lB+1]; stPos[b+2]=stPos[lB+2];
          stPos[b+3]=stPos[lB+3]; stPos[b+4]=stPos[lB+4]; stPos[b+5]=stPos[lB+5];
          stUV[bu]=stUV[lU]; stUV[bu+1]=stUV[lU+1]; stUV[bu+2]=stUV[lU+2]; stUV[bu+3]=stUV[lU+3];
        }
        skyTurnGeo.attributes.position.needsUpdate = true;
        skyTurnGeo.attributes.uv.needsUpdate = true;
        skyTurnMesh.visible = true;
      } else {
        skyTurnMesh.visible = false;
      }
      if (jPill) {
        if (tW > 0.22) {
          jPill.textContent = `${tSgn > 0 ? '↰ 前方路口左转' : '↱ 前方路口右转'} (${Math.round(tDeg)}°) · 鸟瞰视角自动展开`;
          jPill.classList.add('show');
        } else {
          jPill.classList.remove('show');
        }
      }
    } else {
      skyTurnMesh.visible = false;
      if (jPill) jPill.classList.remove('show');
    }

    if (!freeDriveOn && autoJunctionOn && !userCamOverride) {
      const tgtAz = -tSgn * 14.0 * tW;
      const tgtH = 10.6 + 15.2 * tW;
      const tgtD = 12.7 + 12.0 * tW;
      const tgtSx = tSgn * 4.5 * tW;
      const tgtSy = 10.8 + 4.2 * tW;
      const blend = 1.0 - Math.exp(-Math.max(0.016, dtSec) * 2.6);
      camState.az += (tgtAz - camState.az) * blend;
      camState.h  += (tgtH  - camState.h)  * blend;
      camState.d  += (tgtD  - camState.d)  * blend;
      camState.sx += (tgtSx - camState.sx) * blend;
      camState.sy += (tgtSy - camState.sy) * blend;
    }

    // Update Free-Orbit 360 Camera Pose anchored smoothly to Hero Blue Model Y
    const azRad = camState.az * Math.PI / 180.0;
    const eyeLx = camState.sx + camState.d * Math.sin(azRad);
    const eyeLz = (camState.sy - 10.8) - camState.d * Math.cos(azRad);
    const tgtLx = camState.sx;
    const tgtLz = camState.sy;

    camera.position.set(ex + eyeLx * cp + eyeLz * sp, camState.h, ez - eyeLx * sp + eyeLz * cp);
    camera.lookAt(ex + tgtLx * cp + tgtLz * sp, 0.90, ez - tgtLx * sp + tgtLz * cp);

    // Render Live Synchronized 4-Camera Raw Video + AI Lane Lines / Contours / 3D Boxes!
    if (viewMode !== '3d') {
      renderRawVideoAIOverlay(i0, ex, ez, psi, cp, sp);
    }
  }

  const BOX_EDGES = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];

  function renderRawVideoAIOverlay(frameIdx, ex, ez, psi, cp, sp) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = aiCanvas.width, ch = aiCanvas.height;
    aiCtx.clearRect(0, 0, cw, ch);
    lastRawHitBoxes = [];

    // Compute exact letterboxed rectangle where 4:3 `<video>` renders inside `rawWrap`!
    const boxW = rawWrap.clientWidth, boxH = rawWrap.clientHeight;
    if (boxW < 10 || boxH < 10) return;
    const vidW = rawVid.videoWidth || 1920, vidH = rawVid.videoHeight || 1440;
    const vidAspect = vidW / Math.max(1.0, vidH);
    let dispW = boxW, dispH = boxW / vidAspect;
    if (dispH > boxH) { dispH = boxH; dispW = boxH * vidAspect; }
    const offX = (boxW - dispW) * 0.5;
    const offY = (boxH - dispH) * 0.5;

    // Hardware GPU video-to-canvas blit: supports both 1920x1440 (`full_3d_ai`) and 1280x960 (`fast_raw`)!
    if (rawVid.readyState >= 2) {
      if (singleCamIdx >= 0) {
        const qCol = singleCamIdx % 2, qRow = Math.floor(singleCamIdx / 2);
        const qW = vidW * 0.5, qH = vidH * 0.5;
        aiCtx.drawImage(rawVid, qCol * qW, qRow * qH, qW, qH, offX * dpr, offY * dpr, dispW * dpr, dispH * dpr);
      } else {
        aiCtx.drawImage(rawVid, 0, 0, vidW, vidH, offX * dpr, offY * dpr, dispW * dpr, dispH * dpr);
      }
    }

    if (!rawAiResp) return;
    aiCtx.save();
    aiCtx.scale(dpr, dpr);

    // Nearest keyframe index for 2D AI segmentation contours (`3` for 12Hz default, `6` for 6Hz live clips)
    const kfSt = rawAiResp.ai_kf_stride || 3;
    const maxKf = Math.max(0, Math.floor((M.ego_frames.length - 1) / kfSt) * kfSt);
    const kfKey = String(Math.min(maxKf, Math.round(frameIdx / kfSt) * kfSt));
    const kfDets = (rawAiResp.ai_keyframes && rawAiResp.ai_keyframes[kfKey]) ? rawAiResp.ai_keyframes[kfKey] : [];

    const camsToDraw = (singleCamIdx >= 0) ? [singleCamIdx] : [0, 1, 2, 3];
    for (const ci of camsToDraw) {
      const cn = CAM_NAMES[ci];
      const tileW = (singleCamIdx >= 0) ? dispW : dispW * 0.5;
      const tileH = (singleCamIdx >= 0) ? dispH : dispH * 0.5;
      const tileX = (singleCamIdx >= 0) ? offX : (offX + (ci % 2) * tileW);
      const tileY = (singleCamIdx >= 0) ? offY : (offY + Math.floor(ci / 2) * tileH);
      const sx = tileW / 960.0, sy = tileH / 720.0;

      aiCtx.save();
      aiCtx.beginPath();
      aiCtx.rect(tileX, tileY, tileW, tileH);
      aiCtx.clip();

      // 1) Draw Calibrated 3D AI Lane Polylines + Ego FSD Path Corridor directly on Raw Camera!
      if (layers.lanes && rawAiResp.ai_lanes_3d) {
        // Ego FSD path center ribbon in front camera
        if (ci === 0) {
          aiCtx.beginPath();
          let started = false;
          for (let d = 3.0; d <= 26.0; d += 1.5) {
            const p = projectVehToRawTile(0.0, 0.02, d, cn);
            if (p && p[2]) {
              const px = tileX + p[0] * sx, py = tileY + p[1] * sy;
              if (!started) { aiCtx.moveTo(px, py); started = true; } else aiCtx.lineTo(px, py);
            }
          }
          if (started) {
            aiCtx.strokeStyle = 'rgba(35, 165, 255, 0.42)';
            aiCtx.lineWidth = Math.max(8, 16 * sx);
            aiCtx.lineCap = 'round';
            aiCtx.stroke();
          }
        }

        for (const ln of rawAiResp.ai_lanes_3d) {
          aiCtx.strokeStyle = ln.color;
          aiCtx.lineWidth = Math.max(1.5, ln.width * sx);
          aiCtx.setLineDash(ln.dashed ? [10 * sx, 8 * sx] : []);
          aiCtx.beginPath();
          let penDown = false, prevX = 0, prevY = 0;
          for (let k = 0; k < ln.pts.length; k++) {
            const dx = ln.pts[k][0] - ex, dz = ln.pts[k][1] - ez;
            const xv = dx * cp - dz * sp, zv = dx * sp + dz * cp;
            if (Math.hypot(xv, zv) > 54.0) { penDown = false; continue; }
            const p = projectVehToRawTile(xv, 0.0, zv, cn);
            if (p && p[2]) {
              const px = tileX + p[0] * sx, py = tileY + p[1] * sy;
              if (!penDown || Math.hypot(px - prevX, py - prevY) > 150 * sx) {
                aiCtx.moveTo(px, py);
                penDown = true;
              } else {
                aiCtx.lineTo(px, py);
              }
              prevX = px; prevY = py;
            } else {
              penDown = false;
            }
          }
          aiCtx.stroke();
        }
        aiCtx.setLineDash([]);
      }

      // 2) Draw Pixel-Exact 2D AI Instance Segmentation Contours (`SegFormer + YOLO11s` on Raw 1280x960!)
      if (layers.contours) {
        for (const det of kfDets) {
          if (det[0] !== ci) continue;
          const [ , clsId, conf, x1, y1, x2, y2, uL, uR, vBot, mAid, poly] = det;
          const isLocked = (mAid >= 0 && mAid === selectedActorId);
          const strokeC = isLocked ? '#ffd43b' : (clsId <= 3 ? '#00f5a0' : '#ff9f43');
          const fillC = isLocked ? 'rgba(255,212,59,0.24)' : (clsId <= 3 ? 'rgba(0,245,160,0.14)' : 'rgba(255,159,67,0.18)');

          if (poly && poly.length >= 4) {
            aiCtx.beginPath();
            aiCtx.moveTo(tileX + poly[0][0] * sx, tileY + poly[0][1] * sy);
            for (let p = 1; p < poly.length; p++) aiCtx.lineTo(tileX + poly[p][0] * sx, tileY + poly[p][1] * sy);
            aiCtx.closePath();
            aiCtx.fillStyle = fillC;
            aiCtx.fill();
            aiCtx.strokeStyle = strokeC;
            aiCtx.lineWidth = isLocked ? 2.4 : 1.5;
            aiCtx.stroke();
          }

          // Glowing tire-road contact measurement chord `(uL..uR, vBot)`
          aiCtx.beginPath();
          aiCtx.moveTo(tileX + uL * sx, tileY + vBot * sy);
          aiCtx.lineTo(tileX + uR * sx, tileY + vBot * sy);
          aiCtx.strokeStyle = isLocked ? '#ffd43b' : '#ff4757';
          aiCtx.lineWidth = Math.max(2.0, 2.8 * sx);
          aiCtx.stroke();

          if (mAid >= 0) {
            lastRawHitBoxes.push({ aid: mAid, x0: tileX + x1 * sx, y0: tileY + y1 * sy, x1: tileX + x2 * sx, y1: tileY + y2 * sy });
          }
          if (!layers.boxes3d) {
            aiCtx.fillStyle = 'rgba(10,15,24,0.78)';
            const tx = tileX + x1 * sx, ty = Math.max(tileY + 18, tileY + y1 * sy - 4);
            aiCtx.font = `600 ${Math.max(10, Math.round(12 * sx))}px 'Segoe UI',sans-serif`;
            const lbl = `${CLS_EN[clsId]} ${(conf*100).toFixed(0)}%${mAid>=0 ? ' #'+mAid : ''}`;
            const tw = aiCtx.measureText(lbl).width;
            aiCtx.fillRect(tx, ty - 13, tw + 8, 15);
            aiCtx.fillStyle = strokeC;
            aiCtx.fillText(lbl, tx + 4, ty - 2);
          }
        }
      }

      // 3) Draw 1:1 Projected 3D Bounding Boxes + Tire-Ground Contact Baseline + Precision Distance Tags!
      if (layers.boxes3d) {
        for (const act of lastActiveActors) {
          const [bw, bh, bl] = ALL_DIMS[act.cId] || [1.86, 1.48, 4.66];
          const hw = bw * 0.5, hl = bl * 0.5;
          const cy = Math.cos(act.yaw), sy_a = Math.sin(act.yaw);
          const corners = [
            [-hw,0,-hl],[hw,0,-hl],[hw,0,hl],[-hw,0,hl],
            [-hw,bh,-hl],[hw,bh,-hl],[hw,bh,hl],[-hw,bh,hl]
          ];
          const p2 = [];
          let visCnt = 0, allPosZ = true;
          let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
          for (const [lx, ly, lz] of corners) {
            const xwC = act.xw + lx * cy + lz * sy_a;
            const zwC = act.zw - lx * sy_a + lz * cy;
            const dx = xwC - ex, dz = zwC - ez;
            const pr = projectVehToRawTile(dx * cp - dz * sp, ly, dx * sp + dz * cp, cn);
            if (!pr || pr[3] <= 0.30) { allPosZ = false; break; }
            if (pr[2]) visCnt++;
            const px = tileX + pr[0] * sx, py = tileY + pr[1] * sy;
            p2.push([px, py]);
            if (px < minX) minX = px; if (px > maxX) maxX = px;
            if (py < minY) minY = py; if (py > maxY) maxY = py;
          }
          if (!allPosZ || visCnt < 3 || p2.length < 8) continue;

          const isLocked = (act.aid === selectedActorId);
          const oncoming = Math.cos(act.yaw - psi) < 0;
          const boxCol = isLocked ? '#ffd43b' : (oncoming ? '#2ee6ff' : '#4ef58a');

          aiCtx.strokeStyle = boxCol;
          aiCtx.lineWidth = isLocked ? Math.max(2.4, 3.0 * sx) : Math.max(1.4, 1.9 * sx);
          aiCtx.beginPath();
          for (const [e0, e1] of BOX_EDGES) {
            if (Math.hypot(p2[e0][0] - p2[e1][0], p2[e0][1] - p2[e1][1]) < tileW * 0.85) {
              aiCtx.moveTo(p2[e0][0], p2[e0][1]);
              aiCtx.lineTo(p2[e1][0], p2[e1][1]);
            }
          }
          aiCtx.stroke();

          // Highlight bottom tire-ground contact baseline `[0-1-2-3]` in coral-red / gold!
          aiCtx.strokeStyle = isLocked ? '#ffd43b' : '#ff4757';
          aiCtx.lineWidth = Math.max(2.0, 2.7 * sx);
          aiCtx.beginPath();
          for (const [b0, b1] of [[0,1],[1,2],[2,3],[3,0]]) {
            if (Math.hypot(p2[b0][0] - p2[b1][0], p2[b0][1] - p2[b1][1]) < tileW * 0.85) {
              aiCtx.moveTo(p2[b0][0], p2[b0][1]);
              aiCtx.lineTo(p2[b1][0], p2[b1][1]);
            }
          }
          aiCtx.stroke();

          lastRawHitBoxes.push({
            aid: act.aid,
            x0: Math.max(tileX, minX), y0: Math.max(tileY, minY),
            x1: Math.min(tileX + tileW, maxX), y1: Math.min(tileY + tileH, maxY)
          });

          const distM = Math.hypot(act.xvE, act.zvE);
          const lbl = `${isLocked ? '🎯' : ''}#${act.aid} ${distM.toFixed(1)}m ${act.spdKmh > 1.2 ? Math.round(act.spdKmh)+'km/h' : '静止'}`;
          aiCtx.font = `700 ${Math.max(10, Math.round(11.5 * sx))}px 'Segoe UI',sans-serif`;
          const tw = aiCtx.measureText(lbl).width;
          const lx = Math.max(tileX + 4, Math.min(tileX + tileW - tw - 10, (minX + maxX) * 0.5 - tw * 0.5));
          const ly = Math.max(tileY + 26, minY - 5);
          aiCtx.fillStyle = isLocked ? 'rgba(40,30,5,0.92)' : 'rgba(10,15,24,0.82)';
          aiCtx.fillRect(lx - 3, ly - 13, tw + 8, 16);
          aiCtx.fillStyle = boxCol;
          aiCtx.fillText(lbl, lx + 1, ly - 1);
        }
      }

      // Tile Header Badge & Quadrant Divider Border
      aiCtx.strokeStyle = 'rgba(90,130,195,0.35)';
      aiCtx.lineWidth = 1;
      aiCtx.strokeRect(tileX + 0.5, tileY + 0.5, tileW - 1, tileH - 1);
      aiCtx.fillStyle = 'rgba(10,14,22,0.76)';
      aiCtx.fillRect(tileX + 8, tileY + 7, Math.min(tileW - 16, 252), 21);
      aiCtx.fillStyle = '#cbe0ff';
      aiCtx.font = '600 11.5px "Segoe UI",sans-serif';
      aiCtx.fillText(CAM_TITLES[ci] + ' (双击放大)', tileX + 14, tileY + 21);

      aiCtx.restore();
    }
    aiCtx.restore();
  }

  let lastTs = performance.now();
  let fpsSmooth = 60.0;
  let frameCounter = 0;

  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.1, Math.max(0.0005, (now - lastTs) / 1000.0));
    lastTs = now;
    fpsSmooth = fpsSmooth * 0.90 + (1.0 / dt) * 0.10;

    if (playing) {
      if (viewMode !== '3d' && !rawVid.paused && rawVid.readyState >= 2) {
        curFrame = Math.min(M.ego_frames.length - 1, Math.max(0.0, rawVid.currentTime * M.fps));
      } else {
        curFrame += dt * M.fps;
        if (curFrame >= M.ego_frames.length - 1) {
          curFrame = 0.0;
          if (viewMode !== '3d') rawVid.currentTime = 0.0;
        }
      }
      sl.value = Math.round(curFrame);
    }

    updateWorldAtFrame(curFrame, dt);
    if (viewMode !== 'raw') {
      if (splitCurtainOn) {
        const w = Math.max(1, wrap.clientWidth);
        const h = Math.max(1, wrap.clientHeight);
        const sx = Math.max(1, Math.min(w - 1, Math.round(w * splitRatio)));
        const lMode = getActivePrimaryMode();
        renderer.setViewport(0, 0, w, h);
        renderer.setScissorTest(true);

        applySceneVisualMode(lMode, false);
        if ((lMode === 'inurec' || lMode === 'hybrid') && inurecSortFn) inurecSortFn(false);
        renderer.setScissor(0, 0, sx, h);
        renderer.render(scene, camera);

        applySceneVisualMode(splitRightMode, false);
        if ((splitRightMode === 'inurec' || splitRightMode === 'hybrid') && inurecSortFn) inurecSortFn(false);
        renderer.setScissor(sx, 0, w - sx, h);
        renderer.render(scene, camera);

        renderer.setScissorTest(false);
        applySceneVisualMode(lMode, false);
      } else {
        if ((inurecOn || hybridOn) && inurecSortFn) inurecSortFn(false);
        renderer.render(scene, camera);
      }
    }

    if ((frameCounter++ % 8) === 0) {
      infoEl.textContent = `Frame ${Math.round(curFrame)}/${M.ego_frames.length-1} | t=${(curFrame/M.fps).toFixed(1)}s | az=${camState.az.toFixed(0)}° h=${camState.h.toFixed(1)}m | ${fpsSmooth.toFixed(0)} FPS (GPU)`;
    }
  }
  const initialView = initViewParam || M.default_view_mode || '3d';
  if (M.has_inurec || M.has_nsr_bake) {
    applyRenderLayerState();
  }
  if (initialView === 'map') {
    window.toggleMapMode(true);
  } else if (initialView !== '3d') {
    window.setViewMode(initialView);
  }
  requestAnimationFrame(animate);
})();
</script>
</body>
</html>
"""


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def dump_orbit_showcase(scene_json: str, gs4d_npz: str, calib_json: str, out_jpg: str):
    renderer = FSD15WorldRenderer4DGS(
        scene_json_path=scene_json,
        gs4d_npz_path=gs4d_npz,
        calib_path=calib_json,
        difix_dir=None,
        render_w=1280,
        render_h=720,
        out_w=1280,
        out_h=720,
        ssaa_w=1280,
        ssaa_h=720,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_jpg)), exist_ok=True)
    specs = [
        (240, 0.0, 10.6, 12.7, 0.0, 10.8, "VIEW 1: FSD v15 DEFAULT CHASE CAM (az=0 deg, h=10.6m)"),
        (240, 36.0, 9.2, 16.5, 0.0, 5.5, "VIEW 2: REAR-LEFT 36 deg HELICOPTER ORBIT (az=+36 deg, h=9.2m)"),
        (240, -138.0, 8.8, 19.5, 0.0, 3.0, "VIEW 3: FRONT-RIGHT 138 deg ONCOMING ORBIT (az=-138 deg, h=8.8m)"),
        (360, 0.0, 62.0, 24.0, 0.0, 22.0, "VIEW 4: 62m SATELLITE BIRD'S-EYE FULL CORRIDOR MAP (z=18..160m)"),
    ]
    tiles = []
    for eidx, az_deg, h_m, d_m, sx, sz, title in specs:
        ef = renderer.scene["ego_frames"][eidx]
        ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
        c, s = math.cos(psi), math.sin(psi)
        az = math.radians(az_deg)
        eye_lx, eye_lz = sx + d_m * math.sin(az), (sz - 10.8) - d_m * math.cos(az)
        eye_w = (ex + eye_lx * c + eye_lz * s, h_m, ez - eye_lx * s + eye_lz * c)
        tgt_w = (ex + sx * c + sz * s, 0.90, ez - sx * s + sz * c)
        acts = query_4d_actors_at_frame(renderer.actor_nodes, int(ef["f"]), ex, ez, psi)
        b_rgb, b_z = renderer.manifold_gl.render_base_and_real_actors(ef, acts, eye_w, tgt_w, 47.0)
        e_rgb, e_a, e_z = renderer.manifold_gl.render_ego(ef, 1.0 / renderer.fps, eye_w, tgt_w, 47.0)
        vis_e = np.where(e_z < b_z + 0.18, e_a, 0.0)[:, :, None]
        im = cv2.cvtColor(np.clip((b_rgb * (1.0 - vis_e) + e_rgb * vis_e) * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.rectangle(im, (0, 0), (680, 36), (18, 22, 30), -1)
        cv2.putText(im, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90, 225, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    cv2.imwrite(out_jpg, np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])]), [cv2.IMWRITE_JPEG_QUALITY, 94])
    renderer.release()
    print(f"[360-World-Viewer] Saved 4-View Showcase -> {out_jpg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-json", default=os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json"))
    ap.add_argument("--gs4d-npz", default=os.path.join(ROOT_DIR, "output", "poc_route1_4dgs", "jiaoda_4dgs_clean.npz"))
    ap.add_argument("--calib-json", default=os.path.join(ROOT_DIR, "config", "calibration.json"))
    ap.add_argument("--hd-meta", default=None, help="Optional HD rebake metadata JSON path (or 'none' to disable)")
    ap.add_argument("--difix-dir", default=os.path.join(ROOT_DIR, "models", "difix_ref"))
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--dump-orbit-showcase", default="")
    args = ap.parse_args()

    if args.dump_orbit_showcase:
        dump_orbit_showcase(args.scene_json, args.gs4d_npz, args.calib_json, args.dump_orbit_showcase)
        return

    default_bundle = build_webgl_gpu_bundle(args.scene_json, args.gs4d_npz, args.calib_json, args.hd_meta, clip_id="default_jiaoda")
    three_js_path = os.path.join(ROOT_DIR, "viewer_static", "three.min.js")
    three_js_bytes = open(three_js_path, "rb").read()
    map_js_path = os.path.join(ROOT_DIR, "viewer_static", "dashcam_map.js")
    map_js_bytes = open(map_js_path, "rb").read() if os.path.isfile(map_js_path) else b""
    tile_cache_dir = os.path.join(ROOT_DIR, "output", "map_tile_cache")
    os.makedirs(tile_cache_dir, exist_ok=True)
    tile_mem_lock = threading.Lock()
    tile_mem_lru: "OrderedDict[str, tuple]" = OrderedDict()
    MAX_TILE_MEM = 1500
    fallback_tile_png = _make_solid_image_bytes([0.06, 0.09, 0.14], ".png", 256)

    def fetch_map_tile(style: str, z: int, x: int, y: int) -> tuple:
        if style not in ("std", "sat", "lbl"):
            return None, None
        if z < 0 or z > 18:
            return None, None
        max_xy = (1 << z) - 1
        if x < 0 or x > max_xy or y < 0 or y > max_xy:
            return None, None
        key = f"{style}/{z}/{x}/{y}"
        with tile_mem_lock:
            hit = tile_mem_lru.get(key)
            if hit is not None:
                tile_mem_lru.move_to_end(key)
                return hit
        disk_p = os.path.join(tile_cache_dir, style, str(z), f"{x}_{y}.tile")
        ctype = "image/jpeg" if style == "sat" else "image/png"
        if os.path.isfile(disk_p):
            try:
                raw = open(disk_p, "rb").read()
                if len(raw) > 64:
                    with tile_mem_lock:
                        tile_mem_lru[key] = (raw, ctype)
                        while len(tile_mem_lru) > MAX_TILE_MEM:
                            tile_mem_lru.popitem(last=False)
                    return raw, ctype
            except OSError:
                pass
        sub = ((x + y) & 3) + 1
        if style == "sat":
            url = f"https://webst0{sub}.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}"
        elif style == "lbl":
            url = f"https://webst0{sub}.is.autonavi.com/appmaptile?style=8&x={x}&y={y}&z={z}"
        else:
            url = f"https://webrd0{sub}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=4.5) as resp:
                raw = resp.read()
                rc = resp.headers.get("Content-Type") or ctype
            if len(raw) > 64:
                try:
                    os.makedirs(os.path.dirname(disk_p), exist_ok=True)
                    with open(disk_p, "wb") as wf:
                        wf.write(raw)
                except OSError:
                    pass
                with tile_mem_lock:
                    tile_mem_lru[key] = (raw, rc)
                    while len(tile_mem_lru) > MAX_TILE_MEM:
                        tile_mem_lru.popitem(last=False)
                return raw, rc
        except Exception:
            pass
        return fallback_tile_png, "image/png"
    page_bytes = WEBGL_HTML.encode("utf-8")
    tech_page_bytes = TECH_PAGE_HTML.encode("utf-8")
    mrv_page_bytes = MRV_PAGE_HTML.encode("utf-8")
    mrv_out_dir = os.path.join(ROOT_DIR, "output", "mrv_route_a")
    nsr_page_bytes = NSR_PAGE_HTML.encode("utf-8")
    nsr_out_dir = os.path.join(ROOT_DIR, "output", "neuralsrender_poc")
    nsr_media_map = {
        "jiaoda_v2_4panel": os.path.join(nsr_out_dir, "jiaoda_v2_clean_vehmat", "nsr_v2_jiaoda_81f_4panel_compare.mp4"),
        "jiaoda_v2_pure": os.path.join(nsr_out_dir, "jiaoda_v2_clean_vehmat", "nsr_v2_jiaoda_81f_out.mp4"),
        "jiaoda_v2_sheet": os.path.join(nsr_out_dir, "jiaoda_v2_clean_vehmat", "nsr_v2_jiaoda_81f_comparison_sheet.jpg"),
        "jiaoda_v2_gbuf": os.path.join(nsr_out_dir, "jiaoda_v2_clean_vehmat", "gbuffer_audit.jpg"),
        "lgy_v2_4panel": os.path.join(nsr_out_dir, "laiguangying_v2_vehmat", "nsr_v2_laiguangying_81f_4panel_compare.mp4"),
        "lgy_v2_pure": os.path.join(nsr_out_dir, "laiguangying_v2_vehmat", "nsr_v2_laiguangying_81f_out.mp4"),
        "lgy_v2_sheet": os.path.join(nsr_out_dir, "laiguangying_v2_vehmat", "nsr_v2_laiguangying_81f_comparison_sheet.jpg"),
        "lgy_v2_gbuf": os.path.join(nsr_out_dir, "laiguangying_v2_vehmat", "gbuffer_audit.jpg"),
        "ab_cosmos_mp4": os.path.join(ROOT_DIR, "output", "cosmos_transfer25_poc", "832x480_81f", "world_model_ab_81f_compare.mp4"),
        "ab_cosmos_sheet": os.path.join(ROOT_DIR, "output", "cosmos_transfer25_poc", "832x480_81f", "world_model_ab_81f_sheet.jpg"),
        "cosmos_pure": os.path.join(ROOT_DIR, "output", "cosmos_transfer25_poc", "832x480_81f", "cosmos_jiaoda_81f_out.mp4"),
        "cosmos_sheet": os.path.join(ROOT_DIR, "output", "cosmos_transfer25_poc", "832x480_81f", "cosmos_jiaoda_81f_sheet.jpg"),
        "jiaoda_v1_master_mp4": os.path.join(nsr_out_dir, "832x480_81f_camera", "nsrender_jiaoda_81f_master_showcase.mp4"),
        "jiaoda_v1_3ch_mp4": os.path.join(nsr_out_dir, "832x480_81f_camera", "nsrender_jiaoda_81f_3ch_out.mp4"),
        "jiaoda_v1_master_sheet": os.path.join(nsr_out_dir, "832x480_81f_camera", "nsrender_jiaoda_81f_master_sheet.jpg"),
        "jiaoda_v1_gbuf": os.path.join(nsr_out_dir, "832x480_81f_camera", "gbuffer_audit.jpg"),
    }

    clip_engine = LiveClipEngine(ROOT_DIR, args.calib_json)
    bundle_lock = threading.Lock()
    bundles_lru: "OrderedDict[str, dict]" = OrderedDict()
    bundles_lru["default_jiaoda"] = default_bundle
    MAX_BUNDLES = 3

    def get_clip_bundle(clip_id: str) -> dict:
        cid = (clip_id or "default_jiaoda").strip()
        with bundle_lock:
            if cid in bundles_lru:
                bundles_lru.move_to_end(cid)
                return bundles_lru[cid]
        resolved = clip_engine.resolve_clip_paths(cid)
        if not resolved:
            return bundles_lru["default_jiaoda"]
        built = build_webgl_gpu_bundle(
            resolved["scene_json"],
            resolved.get("gs4d_npz", ""),
            args.calib_json,
            resolved.get("hd_meta"),
            clip_id=cid,
        )
        with bundle_lock:
            bundles_lru[cid] = built
            bundles_lru.move_to_end(cid)
            while len(bundles_lru) > MAX_BUNDLES:
                for k_old in list(bundles_lru.keys()):
                    if k_old != "default_jiaoda" and k_old != cid:
                        bundles_lru.pop(k_old, None)
                        break
                else:
                    break
        return built

    allowed_thumb_roots = {os.path.normcase(os.path.abspath(ROOT_DIR))}
    if os.path.exists(r"F:\TeslaCam"):
        allowed_thumb_roots.add(os.path.normcase(os.path.abspath(r"F:\TeslaCam")))

    job_lock = threading.Lock()
    job_state = {
        "running": False,
        "done": False,
        "pct": 0,
        "msg": "",
        "clip_id": "",
        "mode": "",
        "target_view": "split",
        "error": "",
        "t_start": 0.0,
    }

    # Lazy-loaded CUDA Difix3D+ on RTX PRO 4500 for the optional 1-click "✨ Difix3D+ 超分当前帧" button!
    difix_lock = threading.Lock()
    difix_holder = {"model": None}

    def run_difix_on_data_url(data_url: str) -> str:
        header, b64 = data_url.split(",", 1)
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        h_orig, w_orig = bgr.shape[:2]
        rgb_720 = cv2.cvtColor(cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        with difix_lock:
            if difix_holder["model"] is None:
                difix_holder["model"] = DifixRestorer(args.difix_dir, device="cuda", use_fp16=True)
            out_720 = difix_holder["model"].restore(rgb_720, ref_rgb_u8=None)
        out_full = cv2.resize(cv2.cvtColor(out_720, cv2.COLOR_RGB2BGR), (w_orig, h_orig), interpolation=cv2.INTER_LANCZOS4)
        _, jpg = cv2.imencode(".jpg", out_full, [cv2.IMWRITE_JPEG_QUALITY, 94])
        return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, body: bytes, ctype: str, extra_headers=None):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: dict):
            self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", {"Cache-Control": "no-store"})

        def do_GET(self):
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            req_clip = qs.get("clip", ["default_jiaoda"])[0]
            try:
                if u.path in ("/", "/index.html"):
                    self._send(page_bytes, "text/html; charset=utf-8", {"Cache-Control": "no-store"})
                elif u.path in ("/tech", "/tech.html"):
                    self._send(tech_page_bytes, "text/html; charset=utf-8", {"Cache-Control": "no-store"})
                elif u.path in ("/nsr", "/nsr.html"):
                    self._send(nsr_page_bytes, "text/html; charset=utf-8", {"Cache-Control": "no-store"})
                elif u.path == "/api/nsr_metrics":
                    mp = os.path.join(nsr_out_dir, "nsr_showcase_metrics.json")
                    if os.path.isfile(mp):
                        self._send(open(mp, "rb").read(), "application/json; charset=utf-8", {"Cache-Control": "no-store"})
                    else:
                        self._send_json({})
                elif u.path.startswith("/nsr_media/"):
                    alias = u.path[len("/nsr_media/"):].strip("/")
                    fpath = nsr_media_map.get(alias, "")
                    if not fpath or not os.path.isfile(fpath):
                        self.send_error(404)
                        return
                    if fpath.endswith(".mp4"):
                        raw_b = open(fpath, "rb").read()
                        total = len(raw_b)
                        rng = self.headers.get("Range")
                        if rng and rng.startswith("bytes="):
                            s_part = rng[6:].split(",")[0].strip()
                            p0, p1 = s_part.split("-", 1)
                            start = max(0, min(int(p0) if p0 else 0, total - 1))
                            end = max(start, min(int(p1) if p1 else (total - 1), total - 1))
                            chunk = memoryview(raw_b)[start : end + 1]
                            self.send_response(206)
                            self.send_header("Content-Type", "video/mp4")
                            self.send_header("Accept-Ranges", "bytes")
                            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                            self.send_header("Content-Length", str(len(chunk)))
                            self.end_headers()
                            self.wfile.write(chunk)
                        else:
                            self._send(raw_b, "video/mp4", {"Accept-Ranges": "bytes"})
                    else:
                        ct = "image/png" if fpath.endswith(".png") else "image/jpeg"
                        self._send(open(fpath, "rb").read(), ct, {"Cache-Control": "no-store"})
                elif u.path in ("/mrv", "/mrv.html"):
                    self._send(mrv_page_bytes, "text/html; charset=utf-8", {"Cache-Control": "no-store"})
                elif u.path == "/api/mrv_metrics":
                    mp = os.path.join(mrv_out_dir, "mrv_metrics.json")
                    if os.path.isfile(mp):
                        self._send(open(mp, "rb").read(), "application/json; charset=utf-8", {"Cache-Control": "no-store"})
                    else:
                        self._send_json({})
                elif u.path.startswith("/mrv_media/"):
                    fname = os.path.basename(u.path[len("/mrv_media/"):])
                    fpath = os.path.join(mrv_out_dir, fname)
                    if not (fname.endswith((".mp4", ".jpg", ".jpeg", ".png")) and os.path.isfile(fpath)):
                        self.send_error(404)
                        return
                    if fname.endswith(".mp4"):
                        raw_b = open(fpath, "rb").read()
                        total = len(raw_b)
                        rng = self.headers.get("Range")
                        if rng and rng.startswith("bytes="):
                            s_part = rng[6:].split(",")[0].strip()
                            p0, p1 = s_part.split("-", 1)
                            start = max(0, min(int(p0) if p0 else 0, total - 1))
                            end = max(start, min(int(p1) if p1 else (total - 1), total - 1))
                            chunk = memoryview(raw_b)[start : end + 1]
                            self.send_response(206)
                            self.send_header("Content-Type", "video/mp4")
                            self.send_header("Accept-Ranges", "bytes")
                            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                            self.send_header("Content-Length", str(len(chunk)))
                            self.end_headers()
                            self.wfile.write(chunk)
                        else:
                            self._send(raw_b, "video/mp4", {"Accept-Ranges": "bytes"})
                    else:
                        ct = "image/png" if fname.endswith(".png") else "image/jpeg"
                        self._send(open(fpath, "rb").read(), ct, {"Cache-Control": "no-store"})
                elif u.path == "/api/runtime_info":
                    has_cuda = torch.cuda.is_available()
                    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
                    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if has_cuda else 0.0
                    cache_dir = os.path.join(ROOT_DIR, "output", "clip_cache")
                    n_cached = 1
                    if os.path.isdir(cache_dir):
                        n_cached += sum(1 for e in os.scandir(cache_dir) if e.is_dir() and os.path.exists(os.path.join(e.path, "cache_info.json")))
                    self._send_json({
                        "gpu_name": gpu_name,
                        "vram_gb": vram_gb,
                        "torch_ver": torch.__version__,
                        "has_yolo": os.path.isfile(os.path.join(ROOT_DIR, "yolo11s.pt")),
                        "has_difix": os.path.isfile(os.path.join(args.difix_dir, "model_index.json")),
                        "cached_scenes": n_cached,
                    })
                elif u.path == "/static/three.min.js":
                    self._send(three_js_bytes, "application/javascript; charset=utf-8", {"Cache-Control": "public, max-age=3600"})
                elif u.path == "/static/dashcam_map.js":
                    self._send(map_js_bytes, "application/javascript; charset=utf-8", {"Cache-Control": "no-store"})
                elif u.path == "/api/map_tile":
                    st = qs.get("style", ["std"])[0]
                    try:
                        tz = int(qs.get("z", ["-1"])[0])
                        tx = int(qs.get("x", ["-1"])[0])
                        ty = int(qs.get("y", ["-1"])[0])
                    except ValueError:
                        self.send_error(400)
                        return
                    tb, tct = fetch_map_tile(st, tz, tx, ty)
                    if tb is None:
                        self.send_error(400)
                        return
                    self._send(tb, tct, {"Cache-Control": "public, max-age=86400"})
                elif u.path == "/api/scan_dir":
                    default_root = r"F:\TeslaCam" if os.path.exists(r"F:\TeslaCam") else os.path.join(ROOT_DIR, "output")
                    scan_root = qs.get("root", [default_root])[0].strip() or default_root
                    res = scan_teslacam_directory(scan_root, ROOT_DIR)
                    if res.get("ok") and res.get("scan_root"):
                        allowed_thumb_roots.add(os.path.normcase(os.path.abspath(res["scan_root"])))
                    self._send_json(res)
                elif u.path == "/api/thumb":
                    tpath = qs.get("path", [""])[0]
                    norm_t = os.path.normcase(os.path.abspath(tpath)) if tpath else ""
                    ext_ok = norm_t.endswith((".png", ".jpg", ".jpeg"))
                    root_ok = any(norm_t.startswith(rt) for rt in allowed_thumb_roots)
                    if ext_ok and root_ok and os.path.isfile(tpath):
                        ct = "image/png" if norm_t.endswith(".png") else "image/jpeg"
                        self._send(open(tpath, "rb").read(), ct, {"Cache-Control": "public, max-age=3600"})
                    else:
                        self.send_error(404)
                elif u.path == "/api/job_status":
                    with job_lock:
                        st = dict(job_state)
                    st["elapsed_sec"] = round(time.time() - st["t_start"], 1) if st["t_start"] > 0 else 0.0
                    self._send_json(st)
                elif u.path == "/world_scene.json":
                    b = get_clip_bundle(req_clip)
                    self._send(b["json_gz"], "application/json; charset=utf-8", {"Content-Encoding": "gzip", "Cache-Control": "no-store"})
                elif u.path == "/world_pack.bin":
                    b = get_clip_bundle(req_clip)
                    self._send(b["bin_blob"], "application/octet-stream", {"Cache-Control": "no-store"})
                elif u.path == "/raw_ai_overlay.json":
                    b = get_clip_bundle(req_clip)
                    if b["raw_ai_gz_bytes"]:
                        self._send(b["raw_ai_gz_bytes"], "application/json; charset=utf-8", {"Content-Encoding": "gzip", "Cache-Control": "no-store"})
                    else:
                        self.send_error(404)
                elif u.path == "/raw_4cam.mp4":
                    b = get_clip_bundle(req_clip)
                    mp4_bytes = b["raw_mp4_bytes"]
                    total = len(mp4_bytes)
                    if total == 0:
                        self.send_error(404)
                        return
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        s_part = rng[6:].split(",")[0].strip()
                        p0, p1 = s_part.split("-", 1)
                        start = int(p0) if p0 else 0
                        end = int(p1) if p1 else (total - 1)
                        start = max(0, min(start, total - 1))
                        end = max(start, min(end, total - 1))
                        chunk = memoryview(mp4_bytes)[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Type", "video/mp4")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                    else:
                        self._send(mp4_bytes, "video/mp4", {"Accept-Ranges": "bytes"})
                else:
                    b = get_clip_bundle(req_clip)
                    if u.path in b["tex_cache"]:
                        tb, ct = b["tex_cache"][u.path]
                        self._send(tb, ct, {"Cache-Control": "no-store"})
                    else:
                        self._send(b"", "text/plain")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/difix_enhance":
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                out_url = run_difix_on_data_url(req["image"])
                resp = json.dumps({"image": out_url}).encode("utf-8")
                self._send(resp, "application/json; charset=utf-8")
            elif u.path == "/api/build_clip":
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                clip_prefix = str(req.get("clip_prefix", "")).strip()
                start_sec = float(req.get("start_sec", 6.0))
                duration_sec = float(req.get("duration_sec", 16.0))
                mode = str(req.get("mode", "full_3d_ai"))
                target_view = str(req.get("target_view", "raw" if mode == "fast_raw" else ("3d" if mode == "full_3d_nsr" else "split")))

                if not clip_prefix or not os.path.isfile(f"{clip_prefix}-front.mp4"):
                    self._send_json({"ok": False, "error": f"未找到四路视频文件: {clip_prefix}-front.mp4"})
                    return

                with job_lock:
                    if job_state["running"]:
                        self._send_json({"ok": False, "error": "当前已有另一段视频正在 GPU 重建中，请稍候..."})
                        return
                    job_state.update({
                        "running": True,
                        "done": False,
                        "pct": 6,
                        "msg": "正在准备视频流与 SEI 车辆遥测...",
                        "clip_id": "",
                        "mode": mode,
                        "target_view": target_view,
                        "error": "",
                        "t_start": time.time(),
                    })

                def _worker():
                    def _prog(msg_s: str, pct_i: int):
                        with job_lock:
                            job_state["msg"] = msg_s
                            job_state["pct"] = min(96, int(pct_i))

                    try:
                        if mode == "full_3d_nsr":
                            def _prog_base(msg_s: str, pct_i: int):
                                _prog(f"[1/2 基础3D] {msg_s}", 4 + int(pct_i * 0.18))

                            cid = clip_engine.build_clip(
                                clip_prefix=clip_prefix,
                                start_sec=start_sec,
                                duration_sec=duration_sec,
                                mode="full_3d_ai",
                                progress_cb=_prog_base,
                            )
                            cdir = os.path.join(ROOT_DIR, "output", "clip_cache", cid)
                            nsr_meta_p = os.path.join(cdir, "nsr_rebake_meta.json")
                            if not os.path.exists(nsr_meta_p) and os.path.isdir(cdir):
                                _prog("[2/2 NeuralSRender 5B] 正在启动独立 GPU 神经重烘焙子进程...", 22)
                                orch_script = os.path.join(ROOT_DIR, "scripts", "run_clip_neural_rebake.py")
                                env_sub = os.environ.copy()
                                env_sub["PYTHONUNBUFFERED"] = "1"
                                proc = subprocess.Popen(
                                    [sys.executable, orch_script, "--clip-dir", cdir, "--quality", "fast"],
                                    cwd=ROOT_DIR,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT,
                                    text=True,
                                    encoding="utf-8",
                                    errors="replace",
                                    bufsize=1,
                                    env=env_sub,
                                )
                                tail_lines = []
                                assert proc.stdout is not None
                                for raw_ln in proc.stdout:
                                    ln = raw_ln.strip()
                                    if not ln:
                                        continue
                                    if ln.startswith("PROGRESS|"):
                                        parts = ln.split("|", 2)
                                        if len(parts) == 3:
                                            try:
                                                p_sub = int(parts[1])
                                            except ValueError:
                                                p_sub = 50
                                            _prog(f"[2/2 NeuralSRender 5B] {parts[2]}", 22 + int(p_sub * 0.74))
                                    else:
                                        tail_lines.append(ln)
                                        if len(tail_lines) > 15:
                                            tail_lines.pop(0)
                                rc = proc.wait()
                                if rc != 0:
                                    raise RuntimeError(f"NeuralSRender 5B 重烘焙失败 (code={rc}): " + " | ".join(tail_lines[-4:]))
                            with job_lock:
                                job_state["target_view"] = "3d"
                        else:
                            cid = clip_engine.build_clip(
                                clip_prefix=clip_prefix,
                                start_sec=start_sec,
                                duration_sec=duration_sec,
                                mode=mode,
                                progress_cb=_prog,
                            )
                        with job_lock:
                            job_state["msg"] = "正在打包三维几何与纹理至 WebGL2 显存缓冲..."
                            job_state["pct"] = 98
                        with bundle_lock:
                            if cid != "default_jiaoda":
                                bundles_lru.pop(cid, None)
                        get_clip_bundle(cid)
                        with job_lock:
                            job_state["clip_id"] = cid
                            job_state["pct"] = 100
                            job_state["msg"] = "🌟 神经烘焙 3D 世界已就绪！" if mode == "full_3d_nsr" else "三维世界与四路 AI 识别准备就绪！"
                            job_state["done"] = True
                            job_state["running"] = False
                    except Exception as exc:
                        with job_lock:
                            job_state["error"] = str(exc)
                            job_state["running"] = False

                threading.Thread(target=_worker, daemon=True).start()
                self._send_json({"ok": True, "started": True})
            else:
                self.send_error(404)

    chosen_port = args.port
    srv = None
    for cp in (args.port, args.port + 1, args.port + 2):
        try:
            srv = ExclusiveThreadingHTTPServer((args.host, cp), Handler)
            chosen_port = cp
            break
        except OSError:
            print(f"[WebGL2-GPU-Viewer] Port {cp} busy, trying {cp+1}...", flush=True)
    if srv is None:
        raise RuntimeError(f"Could not bind ports {args.port}..{args.port+2}")

    print(f"[WebGL2-GPU-Viewer] RTX WebGL2 Direct GPU 3D World LIVE at http://{args.host}:{chosen_port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
