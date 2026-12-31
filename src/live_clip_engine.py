"""
On-Demand Single-Pass RTX GPU 3D World + 4-Camera Raw AI Perception Clip Engine (`src/live_clip_engine.py`).

Enables selecting and playing ANY dashcam clip from `F:\\TeslaCam` (or any scanned directory) in two modes:
  1. `fast_raw` (~3-4s for a full 60s clip):
     Parses 36Hz SEI vehicle telemetry (`speed, steering, gear, brake, blinkers`), integrates the 3D ego
     trajectory & curved AI lane lines, encodes a synchronized `1280x960` 2x2 4-camera H.264 stream with
     `ffmpeg -preset ultrafast`, and opens immediately in 4-Cam Raw + AI Lane + 3D Ego Path mode!
  2. `full_3d_ai` (~16-24s on warm RTX PRO 4500 Blackwell GPU, cached permanently for <0.4s instant reload):
     Single-pass fused pipeline that decodes the 4 MP4s ONCE while simultaneously:
       - Encoding `raw_4cam_sync.mp4` (`1600x1200` crisp 2x2 H.264, GOP=12, privacy-masked rear bumper)
       - Running warm FP16 `Depth-Anything-V2-Metric-Outdoor` + `SegFormer-B2` + `YOLO11s`
       - Reconstructing ground orthophoto, discrete 3D street building blocks + MVS facade textures,
         V6 non-holonomic zero-drift 4D vehicle/rider/pedestrian trajectories, 2D AI segmentation contours,
         and curved 3D/2D AI lane polylines (with automatic day/dusk/night sky adaptation!).
"""

import gzip
import json
import math
import os
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.ops

from bev_memory import build_cam_mask, camera_basis, project_world_to_cam
from camera_rectify import RectifiedCameraRig
from gs4d_scene_engine import consolidate_4d_tracks, query_4d_actors_at_frame
from neural_route1_models import (
    MetaVGGT3DWorld,
    Neural3DLaneFieldAccumulator,
    Neural3DVehicleTracker,
    OrientAnything3DPose,
    YOLOPv2NeuralLanes,
)
from real3d_mesh_reconstruct import _inpaint_rgba_texture, _segment_architectural_blocks
from real3d_reconstruct import (
    COCO_TO_FSD,
    CS_BICYCLE,
    CS_BUILDING,
    CS_BUS,
    CS_CAR,
    CS_FENCE,
    CS_MOTORCYCLE,
    CS_PERSON,
    CS_RIDER,
    CS_ROAD,
    CS_SIDEWALK,
    CS_SKY,
    CS_TRUCK,
    CS_VEGETATION,
    CS_WALL,
    DYNAMIC_CS_IDS,
    _wrap_angle,
    anchor_depth_to_ground_plane,
    compute_depth_edge_mask,
    veh_to_world_pts,
)
from sei_parser import SynchronizedTeslaClip, TelemetryFrame
from teslacam_scanner import make_clip_id
from vehicle_tracker_v5 import (
    CANONICAL_DIMS,
    MultiCam4DVehicleTrackerV5,
    RoadCorridorTopology,
    fit_3d_vehicle_box_aligned,
)


def _apply_back_privacy_mask(back_bgr: np.ndarray) -> np.ndarray:
    out = back_bgr.copy()
    h, w = out.shape[:2]
    poly = np.array(
        [
            [0, int(0.75 * h)],
            [int(0.22 * w), int(0.86 * h)],
            [int(0.40 * w), int(0.92 * h)],
            [int(0.60 * w), int(0.92 * h)],
            [int(0.78 * w), int(0.86 * h)],
            [w, int(0.75 * h)],
            [w, h],
            [0, h],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(out, [poly], (22, 24, 28), cv2.LINE_AA)
    cv2.polylines(out, [poly[:6]], False, (48, 54, 66), 2, cv2.LINE_AA)
    return out


def _raw_pixel_to_ground_veh(u: float, v: float, cam_cfg: dict) -> Optional[Tuple[float, float, float]]:
    fx, fy = float(cam_cfg["fx"]), float(cam_cfg["fy"])
    cx, cy = float(cam_cfg["cx"]), float(cam_cfg["cy"])
    k1, k2 = float(cam_cfg.get("k1", 0.0)), float(cam_cfg.get("k2", 0.0))
    dx_n = (u - cx) / fx
    dy_n = (v - cy) / fy

    if cam_cfg["model"] == "fisheye":
        theta_d = math.hypot(dx_n, dy_n)
        if theta_d > math.radians(86.0):
            return None
        theta = theta_d
        for _ in range(5):
            t2 = theta * theta
            f_val = theta * (1.0 + k1 * t2 + k2 * t2 * t2) - theta_d
            df_val = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2 * t2
            theta -= f_val / max(df_val, 1e-6)
        if theta < 1e-8:
            dir_c = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            sin_t = math.sin(theta)
            dir_c = np.array([sin_t * dx_n / theta_d, sin_t * dy_n / theta_d, math.cos(theta)], dtype=np.float64)
    else:
        r_d = math.hypot(dx_n, dy_n)
        r = r_d
        for _ in range(5):
            r2 = r * r
            f_val = r * (1.0 + k1 * r2 + k2 * r2 * r2) - r_d
            df_val = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
            r -= f_val / max(df_val, 1e-6)
        sc = (r / r_d) if r_d > 1e-8 else 1.0
        v_raw = np.array([dx_n * sc, dy_n * sc, 1.0], dtype=np.float64)
        dir_c = v_raw / np.linalg.norm(v_raw)

    r_vec, d_vec, f_vec = camera_basis(cam_cfg["yaw_deg"], cam_cfg["pitch_deg"], cam_cfg["roll_deg"])
    ray_veh = dir_c[0] * r_vec + dir_c[1] * d_vec + dir_c[2] * f_vec
    if ray_veh[1] >= -0.020:
        return None
    pos = np.array(cam_cfg["pos"], dtype=np.float64)
    t_hit = -pos[1] / ray_veh[1]
    if t_hit < 1.2 or t_hit > 60.0:
        return None
    p_g = pos + t_hit * ray_veh
    return float(p_g[0]), float(p_g[2]), float(math.hypot(p_g[0] - pos[0], p_g[2] - pos[2]))


def _refined_raw_cameras(calib: dict) -> dict:
    rc = {k: dict(v) for k, v in calib["cameras"].items()}
    rc["front"]["yaw_deg"] = 0.0
    rc["front"]["pitch_deg"] = 0.85
    rc["back"]["yaw_deg"] = 180.2
    rc["back"]["pitch_deg"] = 28.8
    rc["left_repeater"]["yaw_deg"] = 146.2
    rc["left_repeater"]["pitch_deg"] = -10.2
    rc["right_repeater"]["yaw_deg"] = -146.0
    rc["right_repeater"]["pitch_deg"] = -10.8
    return rc


def _integrate_clip_spine_and_ego(
    clip: SynchronizedTeslaClip,
    calib: dict,
    start_sec: float,
    duration_sec: float,
) -> Tuple[dict, List[dict], dict, int, int, int, int]:
    fps = float(clip.fps)
    dt = 1.0 / fps
    wheelbase = float(calib["vehicle"].get("wheelbase", 2.88))
    steer_ratio = float(calib["vehicle"].get("steering_ratio", 14.5))

    max_dur = max(2.0, clip.total_frames / fps - 0.2)
    start_sec = float(np.clip(start_sec, 0.0, max(0.0, max_dur - 3.0)))
    duration_sec = float(np.clip(duration_sec, 3.0, max_dur - start_sec + 0.1))

    f_start = max(0, int(round(start_sec * fps)))
    f_end = min(clip.total_frames, max(f_start + int(3 * fps), int(round((start_sec + duration_sec) * fps))))
    f_p0 = max(0, f_start - int(1.0 * fps))
    f_p1 = min(clip.total_frames, f_end + int(1.0 * fps))

    ego_poses: Dict[int, Tuple[float, float, float, float]] = {}
    ex, ez, psi, s_dist = 0.0, 0.0, 0.0, 0.0
    ego_frames = []

    for fidx in range(f_p0, f_p1):
        t_idx = min(fidx, len(clip.telemetry) - 1) if clip.telemetry else 0
        tel = clip.telemetry[t_idx] if clip.telemetry else TelemetryFrame(fidx, fidx * dt)
        ego_poses[fidx] = (ex, ez, psi, s_dist)
        if f_start <= fidx < f_end:
            ego_frames.append(
                {
                    "f": fidx,
                    "t": round((fidx - f_start) * dt, 4),
                    "ex": round(ex, 4),
                    "ez": round(ez, 4),
                    "psi": round(psi, 5),
                    "v": round(float(tel.speed_mps), 3),
                    "steer": round(float(tel.steering_deg), 2),
                    "gear": int(tel.gear),
                    "bL": 1 if tel.blinker_left else 0,
                    "bR": 1 if tel.blinker_right else 0,
                    "brk": 1 if tel.brake_applied else 0,
                }
            )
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

    raw_s = np.array([ego_poses[f][3] for f in range(f_p0, f_p1)], dtype=np.float64)
    raw_x = np.array([ego_poses[f][0] for f in range(f_p0, f_p1)], dtype=np.float64)
    raw_z = np.array([ego_poses[f][1] for f in range(f_p0, f_p1)], dtype=np.float64)
    raw_p = np.unwrap(np.array([ego_poses[f][2] for f in range(f_p0, f_p1)], dtype=np.float64))

    # Deduplicate monotonic `raw_s` knots so `np.interp` works cleanly even when car stops at red lights!
    uniq_mask = np.concatenate([[True], np.diff(raw_s) > 1e-4])
    u_s, u_x, u_z, u_p = raw_s[uniq_mask], raw_x[uniq_mask], raw_z[uniq_mask], raw_p[uniq_mask]

    s_min_ext = -18.0
    s_max_ext = float(u_s[-1]) + 44.0
    spine_s = np.arange(s_min_ext, s_max_ext + 0.5, 1.0, dtype=np.float64)
    n_sp = len(spine_s)
    spine_x = np.zeros(n_sp, dtype=np.float64)
    spine_z = np.zeros(n_sp, dtype=np.float64)
    spine_p = np.zeros(n_sp, dtype=np.float64)

    for i, sv in enumerate(spine_s):
        if sv <= u_s[0]:
            d = u_s[0] - sv
            spine_x[i] = u_x[0] - d * math.sin(u_p[0])
            spine_z[i] = u_z[0] - d * math.cos(u_p[0])
            spine_p[i] = u_p[0]
        elif sv >= u_s[-1]:
            d = sv - u_s[-1]
            spine_x[i] = u_x[-1] + d * math.sin(u_p[-1])
            spine_z[i] = u_z[-1] + d * math.cos(u_p[-1])
            spine_p[i] = u_p[-1]
        else:
            spine_x[i] = float(np.interp(sv, u_s, u_x))
            spine_z[i] = float(np.interp(sv, u_s, u_z))
            spine_p[i] = float(np.interp(sv, u_s, u_p))

    spine = {
        "s": [round(float(v), 2) for v in spine_s],
        "x": [round(float(v), 3) for v in spine_x],
        "z": [round(float(v), 3) for v in spine_z],
        "psi": [round(float(v), 4) for v in spine_p],
    }
    return ego_poses, ego_frames, spine, f_start, f_end, f_p0, f_p1


def _build_3d_ai_lanes_payload(topo: RoadCorridorTopology, raw_cams: dict, ai_keyframes: dict, ai_kf_stride: int = 6) -> dict:
    s_pts = np.arange(float(topo.ss[0]), float(topo.ss[-1]) + 0.1, 1.5)

    def _pl(lat_off: float):
        return [[round(x, 3), round(z, 3)] for x, z, _ in (topo.frenet_to_world(float(sv), lat_off) for sv in s_pts)]

    if topo.has_yellow_divider:
        lane_lats = {
            "has_yellow_divider": True,
            "yellow_center": round(float(topo.lat_yellow), 3),
            "left_same_dashed": 999.0,
            "nb_dashed": round(float(topo.lat_yellow - 3.65), 3),
            "nb_bike_solid": round(float(topo.lat_yellow - 7.10), 3),
            "nb_curb": -8.45,
            "sb_dashed": round(float(topo.lat_yellow + 3.50), 3),
            "sb_outer": round(float(topo.lat_yellow + 6.95), 3),
        }
        ai_lanes_3d = [
            {"id": "yellow_l", "label": "双黄中心线", "color": "#ffd400", "dashed": False, "width": 2.6, "pts": _pl(lane_lats["yellow_center"] + 0.08)},
            {"id": "yellow_r", "label": "双黄中心线", "color": "#ffd400", "dashed": False, "width": 2.6, "pts": _pl(lane_lats["yellow_center"] - 0.08)},
            {"id": "nb_dash", "label": "同向车道虚线", "color": "#7ce8ff", "dashed": True, "width": 2.0, "pts": _pl(lane_lats["nb_dashed"])},
            {"id": "nb_bike", "label": "右侧边线", "color": "#45b8ff", "dashed": False, "width": 1.8, "pts": _pl(lane_lats["nb_bike_solid"])},
            {"id": "sb_dash", "label": "对向车道虚线", "color": "#ffb36b", "dashed": True, "width": 1.8, "pts": _pl(lane_lats["sb_dashed"])},
            {"id": "sb_outer", "label": "对向外侧边线", "color": "#c98bff", "dashed": False, "width": 1.6, "pts": _pl(lane_lats["sb_outer"])},
        ]
    else:
        # One-way / median-divided multi-lane carriageway (e.g. 来广营北路, 北清路, 高速/主干路): all lanes same-direction!
        r_mark = round(float(topo.right_lane_mark), 3)
        l_mark = round(float(topo.left_lane_mark), 3)
        ol_mark = round(float(topo.outer_left_mark), 3)
        or_mark = round(float(r_mark - (l_mark - r_mark)), 3)
        lane_lats = {
            "has_yellow_divider": False,
            "yellow_center": 999.0,
            "left_same_dashed": l_mark,
            "nb_dashed": r_mark,
            "nb_bike_solid": or_mark,
            "nb_curb": r_mark if topo.right_is_curb else or_mark,
            "sb_dashed": 999.0,
            "sb_outer": ol_mark,
        }
        ai_lanes_3d = [
            {
                "id": "right_edge",
                "label": "右侧路缘实线" if topo.right_is_curb else "同向右侧虚线",
                "color": "#e2eeff" if topo.right_is_curb else "#7ce8ff",
                "dashed": not topo.right_is_curb,
                "width": 2.3 if topo.right_is_curb else 2.0,
                "pts": _pl(r_mark),
            },
            {
                "id": "left_same_dash",
                "label": "同向左侧车道虚线",
                "color": "#7ce8ff",
                "dashed": True,
                "width": 2.1,
                "pts": _pl(l_mark),
            },
            {
                "id": "left_outer_edge",
                "label": "左侧道路边线",
                "color": "#60a5fa",
                "dashed": False,
                "width": 2.1,
                "pts": _pl(ol_mark),
            },
        ]
        if not topo.right_is_curb:
            ai_lanes_3d.append(
                {"id": "right_outer_edge", "label": "右侧外道边线", "color": "#45b8ff", "dashed": False, "width": 1.8, "pts": _pl(or_mark)}
            )

    return {
        "raw_cameras": raw_cams,
        "lane_lats": lane_lats,
        "lane_centers": [round(float(x), 3) for x in topo.lane_centers],
        "ai_lanes_3d": ai_lanes_3d,
        "ai_kf_stride": ai_kf_stride,
        "ai_keyframes": ai_keyframes,
    }


class LiveClipEngine:
    """
    Warm-GPU Singleton Reconstructor & Cache Manager for switching across arbitrary TeslaCam clips.
    """

    def __init__(self, project_root: str, calib_path: str):
        self.project_root = project_root
        self.calib_path = calib_path
        self.cache_root = os.path.join(project_root, "output", "clip_cache")
        os.makedirs(self.cache_root, exist_ok=True)

        self._lock = threading.Lock()
        self._models_loaded = False
        self._depth_proc = None
        self._depth_model = None
        self._seg_proc = None
        self._seg_model = None
        self._yolo_model = None
        self._yolop_lanes: Optional[YOLOPv2NeuralLanes] = None
        self._orient_pose: Optional[OrientAnything3DPose] = None
        self._vggt_world: Optional[MetaVGGT3DWorld] = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = torch.float16 if self._device.type == "cuda" else torch.float32

    def _ensure_fast_neural_models(self):
        self._ensure_yolo_only()
        if self._yolop_lanes is None:
            self._yolop_lanes = YOLOPv2NeuralLanes(self.project_root, self._device)
        if self._orient_pose is None:
            self._orient_pose = OrientAnything3DPose(self.project_root, self._device)

    def _ensure_models_warm(self, progress_cb: Optional[Callable[[str, int], None]] = None):
        if self._models_loaded:
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SegformerForSemanticSegmentation
        from ultralytics import YOLO

        _orig_nms = torchvision.ops.nms
        def _safe_nms(boxes, scores, iou_threshold):
            try:
                return _orig_nms(boxes, scores, iou_threshold)
            except NotImplementedError:
                return _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
        torchvision.ops.nms = _safe_nms

        if progress_cb:
            progress_cb("正在预热 RTX GPU 深度估计 / 语义分割 / 目标检测模型 (首次仅需 3 秒)...", 8)
        depth_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
        seg_id = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
        yolo_p = os.path.join(self.project_root, "yolo11s.pt")

        self._depth_proc = AutoImageProcessor.from_pretrained(depth_id, local_files_only=True)
        self._depth_model = AutoModelForDepthEstimation.from_pretrained(depth_id, torch_dtype=self._dtype, local_files_only=True).to(self._device).eval()
        self._seg_proc = AutoImageProcessor.from_pretrained(seg_id, local_files_only=True)
        self._seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_id, torch_dtype=self._dtype, local_files_only=True).to(self._device).eval()
        self._yolo_model = YOLO(yolo_p if os.path.exists(yolo_p) else "yolo11s.pt")
        if self._yolop_lanes is None:
            self._yolop_lanes = YOLOPv2NeuralLanes(self.project_root, self._device)
        if self._orient_pose is None:
            self._orient_pose = OrientAnything3DPose(self.project_root, self._device)
        if self._vggt_world is None:
            if progress_cb:
                progress_cb("正在载入 Meta VGGT-1B (10亿参数多视角 3D 几何大模型)...", 10)
            self._vggt_world = MetaVGGT3DWorld(self.project_root, self._device)
        self._models_loaded = True

    def resolve_clip_paths(self, clip_id: str) -> Optional[dict]:
        """Resolve `(scene_json, gs4d_npz, hd_meta)` for `default_jiaoda` or any cached `clip_id`."""
        if not clip_id or clip_id == "default_jiaoda":
            return {
                "clip_id": "default_jiaoda",
                "scene_json": os.path.join(self.project_root, "output", "real3d_city_jiaoda_mesh_scene.json"),
                "gs4d_npz": os.path.join(self.project_root, "output", "poc_route1_4dgs", "jiaoda_4dgs_clean.npz"),
                "hd_meta": os.path.join(self.project_root, "output", "hd_rebake", "hd_rebake_meta.json"),
            }
        cdir = os.path.join(self.cache_root, os.path.basename(clip_id))
        cinfo_p = os.path.join(cdir, "cache_info.json")
        if os.path.exists(cinfo_p):
            info = json.load(open(cinfo_p, "r", encoding="utf-8"))
            return {
                "clip_id": info["clip_id"],
                "scene_json": info["scene_json"],
                "gs4d_npz": info.get("gs4d_npz", ""),
                "hd_meta": info["hd_meta"],
            }
        return None

    def build_clip(
        self,
        clip_prefix: str,
        start_sec: float = 6.0,
        duration_sec: float = 18.0,
        mode: str = "full_3d_ai",
        force_rebuild: bool = False,
        progress_cb: Optional[Callable[[str, int], None]] = None,
    ) -> str:
        """
        Build (or return cached) 3D + 4-Cam Raw AI bundle for `clip_prefix`.
        `mode`:
          - `"fast_raw"`: ~3-4s ultrafast 4-camera video + 36Hz SEI 3D ego corridor & AI lane lines
          - `"full_3d_ai"`: ~18-25s single-pass RTX GPU 3D street + MVS facades + orthophoto + zero-drift V6 cars + 4-cam AI contours
        Returns `clip_id`.
        """
        with self._lock:
            # Check if this exact clip matches `default_jiaoda`
            def_sc = os.path.join(self.project_root, "output", "real3d_city_jiaoda_mesh_scene.json")
            if os.path.exists(def_sc) and mode == "full_3d_ai" and not force_rebuild:
                try:
                    m0 = json.load(open(def_sc, "r", encoding="utf-8")).get("meta", {})
                    if (
                        os.path.normcase(os.path.abspath(m0.get("clip_path", ""))) == os.path.normcase(os.path.abspath(clip_prefix))
                        and abs(float(m0.get("start_sec", 6.0)) - start_sec) < 2.5
                    ):
                        if progress_cb:
                            progress_cb("已命中 8K 超清默认缓存场景，正在直接载入...", 100)
                        return "default_jiaoda"
                except Exception:
                    pass

            tag_mode = "fast" if mode == "fast_raw" else "3dai"
            clip_id = f"{tag_mode}_{make_clip_id(clip_prefix, start_sec, duration_sec)}"
            cdir = os.path.join(self.cache_root, clip_id)
            cinfo_p = os.path.join(cdir, "cache_info.json")
            if os.path.exists(cinfo_p) and not force_rebuild:
                if progress_cb:
                    progress_cb("已命中本地缓存，秒速切换中...", 100)
                return clip_id

            os.makedirs(cdir, exist_ok=True)
            if mode == "fast_raw":
                return self._build_fast_raw_preview(clip_id, cdir, clip_prefix, start_sec, duration_sec, progress_cb)
            return self._build_full_3d_ai(clip_id, cdir, clip_prefix, start_sec, duration_sec, progress_cb)

    def _ensure_yolo_only(self):
        if self._yolo_model is not None:
            return
        from ultralytics import YOLO
        _orig_nms = torchvision.ops.nms
        def _safe_nms(boxes, scores, iou_threshold):
            try:
                return _orig_nms(boxes, scores, iou_threshold)
            except NotImplementedError:
                return _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
        torchvision.ops.nms = _safe_nms
        yolo_p = os.path.join(self.project_root, "yolo11s.pt")
        self._yolo_model = YOLO(yolo_p if os.path.exists(yolo_p) else "yolo11s.pt")

    def _build_fast_raw_preview(
        self,
        clip_id: str,
        cdir: str,
        clip_prefix: str,
        start_sec: float,
        duration_sec: float,
        progress_cb: Optional[Callable[[str, int], None]],
    ) -> str:
        if progress_cb:
            progress_cb("正在启动 YOLOPv2 车道线模型 + Orient-Anything 3D 姿态大模型 + YOLO11s...", 12)
        self._ensure_fast_neural_models()
        calib = json.load(open(self.calib_path, "r", encoding="utf-8"))
        raw_cams = _refined_raw_cameras(calib)
        cam_order = ("front", "back", "left_repeater", "right_repeater")
        raw_valid_masks = {c: build_cam_mask(raw_cams[c], 1280, 960, feather_px=10.0) > 0.35 for c in cam_order}
        cls_to_id = {"sedan": 0, "suv": 1, "truck": 2, "bus": 3, "rider": 4, "pedestrian": 5}

        clip = SynchronizedTeslaClip(clip_prefix)
        fps = float(clip.fps)
        dt = 1.0 / fps

        ego_poses, ego_frames, spine, f_start, f_end, _, _ = _integrate_clip_spine_and_ego(clip, calib, start_sec, duration_sec)
        sx_sp, sz_sp = np.array(spine["x"], dtype=np.float64), np.array(spine["z"], dtype=np.float64)
        lane_acc = Neural3DLaneFieldAccumulator(
            float(sx_sp.min() - 22.0), float(sx_sp.max() + 22.0),
            float(sz_sp.min() - 22.0), float(sz_sp.max() + 22.0),
            cell_m=0.14,
        )
        lane_acc.prepare_camera_luts(raw_cams, raw_valid_masks, _raw_pixel_to_ground_veh)
        neural_tracker = Neural3DVehicleTracker(fps=fps, ego_pose_by_frame=ego_poses)

        raw_mp4_path = os.path.join(cdir, "raw_4cam_sync.mp4")
        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1280x960", "-pix_fmt", "bgr24",
            "-r", f"{fps:.4f}", "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-g", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            raw_mp4_path,
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clip.seek_frame(f_start)
        n_tot = len(ego_frames)
        sky_lumas = []
        raw_ai_kfs_temp: Dict[int, list] = {}
        fast_stride = 4
        try:
            for ei, ef in enumerate(ego_frames):
                fidx = int(ef["f"])
                frs, _ = clip.read_at(fidx)
                if frs is None:
                    break
                if ei % 30 == 0:
                    sky_lumas.append(float(frs["front"][:220, :, :].mean()))
                frs["back"] = _apply_back_privacy_mask(frs["back"])
                tf = cv2.resize(frs["front"], (640, 480), interpolation=cv2.INTER_AREA)
                tb = cv2.resize(frs["back"], (640, 480), interpolation=cv2.INTER_AREA)
                tl = cv2.resize(frs["left_repeater"], (640, 480), interpolation=cv2.INTER_AREA)
                tr = cv2.resize(frs["right_repeater"], (640, 480), interpolation=cv2.INTER_AREA)
                ff_proc.stdin.write(np.vstack([np.hstack([tf, tb]), np.hstack([tl, tr])]).tobytes())

                if ei % fast_stride == 0:
                    px, pz, ppsi, _ = ego_poses[fidx]
                    ce, se = math.cos(ppsi), math.sin(ppsi)
                    y_raw = self._yolo_model.predict(
                        [frs[c] for c in cam_order],
                        imgsz=960,
                        conf=0.25,
                        classes=list(COCO_TO_FSD.keys()),
                        device=0 if self._device.type == "cuda" else "cpu",
                        verbose=False,
                    )
                    kf_list = []
                    tick_dets = []
                    tick_crops = []
                    veh_boxes_by_ci: Dict[int, List[Tuple[int, int, int, int]]] = {0: [], 1: [], 2: [], 3: []}
                    for ci, c_name in enumerate(cam_order):
                        ry = y_raw[ci]
                        if ry.boxes is None or len(ry.boxes) == 0:
                            continue
                        vm = raw_valid_masks[c_name]
                        img_c = frs[c_name]
                        for box, cf, cid in zip(ry.boxes.xyxy.cpu().numpy(), ry.boxes.conf.cpu().numpy(), ry.boxes.cls.cpu().numpy().astype(int)):
                            bcls = COCO_TO_FSD.get(int(cid))
                            if bcls is None:
                                continue
                            x1, y1, x2, y2 = [int(np.clip(round(v), 0, 1279 if k % 2 == 0 else 959)) for k, v in enumerate(box)]
                            bw_px, bh_px = x2 - x1, y2 - y1
                            if bw_px < 16 or bh_px < 16 or float(vm[y1:y2, x1:x2].mean()) < 0.55:
                                continue
                            veh_boxes_by_ci[ci].append((x1, y1, x2, y2))
                            fcls = ("suv" if bh_px > 0.78 * bw_px else "sedan") if bcls == "car" else bcls
                            u_L, u_R = float(x1 + 0.12 * bw_px), float(x2 - 0.12 * bw_px)
                            v_bot = float(y2)
                            bx0, by0, bx1, by1 = int(round(x1 * 0.75)), int(round(y1 * 0.75)), int(round(x2 * 0.75)), int(round(y2 * 0.75))
                            poly960 = [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]
                            kf_list.append([
                                ci, cls_to_id.get(fcls, 0), round(float(cf), 2),
                                bx0, by0, bx1, by1,
                                int(round(u_L * 0.75)), int(round(u_R * 0.75)), int(round(v_bot * 0.75)),
                                -1, poly960,
                            ])
                            g_hit = _raw_pixel_to_ground_veh(0.5 * (x1 + x2), v_bot, raw_cams[c_name])
                            if g_hit is not None:
                                xv_g, zv_g, dist_g = g_hit
                                max_d = 52.0 if c_name == "front" else (30.0 if c_name == "back" else 22.0)
                                if 1.8 < dist_g < max_d and abs(xv_g) <= 13.0:
                                    _, _, L_c = CANONICAL_DIMS.get(fcls, (1.86, 1.48, 4.66))
                                    rn = max(0.5, math.hypot(xv_g, zv_g))
                                    xv_c = xv_g + (xv_g / rn) * (0.42 * L_c)
                                    zv_c = zv_g + (zv_g / rn) * (0.42 * L_c)
                                    xw_c = px + xv_c * ce + zv_c * se
                                    zw_c = pz - xv_c * se + zv_c * ce
                                    patch_bgr = img_c[max(0, y1 + bh_px//4):min(960, y2 - bh_px//5), max(0, x1 + bw_px//4):min(1280, x2 - bw_px//4)]
                                    rgb_m = [int(v) for v in patch_bgr.mean(axis=(0, 1))[::-1]] if patch_bgr.size > 0 else [160, 165, 172]
                                    unclip = (x1 > 14) and (x2 < 1265) and (y2 < 946)
                                    qw = float(cf) * (1.0 if unclip else 0.35) / (1.0 + (dist_g / 14.0) ** 2) * math.sqrt(max(bw_px * bh_px, 100))
                                    tick_crops.append(img_c[y1:y2, x1:x2])
                                    tick_dets.append({
                                        "cls": fcls, "xw": xw_c, "zw": zw_c, "xv": xv_c, "zv": zv_c,
                                        "dist": dist_g, "unclipped": unclip, "qual_w": qw,
                                        "cam": c_name, "cam_pos": raw_cams[c_name]["pos"], "rgb": rgb_m, "braking": False,
                                    })
                    if tick_dets:
                        oa_preds = self._orient_pose.predict_crops_azimuth_deg(tick_crops)
                        for d_item, (az_d, _, oa_cf) in zip(tick_dets, oa_preds):
                            d_item["neural_yaw"] = self._orient_pose.local_azimuth_to_world_yaw(
                                az_d, d_item["xv"], d_item["zv"], d_item["cam_pos"], ppsi
                            )
                            d_item["oa_conf"] = oa_cf
                    if ei % (fast_stride * 2) == 0:
                        ll_p, _ = self._yolop_lanes.segment_4cam_lanes([frs[c] for c in cam_order])
                        lane_acc.accumulate_frame(cam_order, frs, ll_p, (px, pz, ppsi), veh_boxes_by_ci)
                    raw_ai_kfs_temp[ei] = kf_list
                    neural_tracker.step(fidx, fast_stride * dt, tick_dets)

                if progress_cb and (ei % 90 == 0 or ei == n_tot - 1):
                    progress_cb(f"正在运行 YOLOPv2 车道模型与 Orient-Anything 3D 姿态检测 ({ei+1}/{n_tot} 帧)...", 18 + int(72 * (ei + 1) / max(1, n_tot)))
        finally:
            clip.close()
            if ff_proc.stdin:
                ff_proc.stdin.close()
            ff_proc.wait()

        v6_tracks = neural_tracker.finalize_tracks(f_start, f_end, CANONICAL_DIMS)
        actor_nodes = consolidate_4d_tracks(v6_tracks, ego_frames, fps=fps)

        # Link 3D track IDs onto raw 2D detections so clicking any vehicle in `fast_raw` shows live telemetry!
        ai_keyframes: Dict[str, list] = {}
        for ei, det_list in raw_ai_kfs_temp.items():
            ef = ego_frames[ei]
            ex_f, ez_f, psi_f = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
            ce_f, se_f = math.cos(psi_f), math.sin(psi_f)
            cur_3d = query_4d_actors_at_frame(actor_nodes, int(ef["f"]), ex_f, ez_f, psi_f)
            proj_by_ci: Dict[int, List[Tuple[int, bool, Tuple[float, float, float, float]]]] = {0: [], 1: [], 2: [], 3: []}
            for a3 in cur_3d:
                w3, h3, l3 = CANONICAL_DIMS.get(a3["cls"], (1.86, 1.48, 4.66))
                hw, hl = 0.5 * w3, 0.5 * l3
                cl = np.array([[-hw,0,-hl],[hw,0,-hl],[hw,0,hl],[-hw,0,hl],[-hw,h3,-hl],[hw,h3,-hl],[hw,h3,hl],[-hw,h3,hl]], dtype=np.float64)
                cy_a, sy_a = math.cos(a3["yaw"]), math.sin(a3["yaw"])
                dx = a3["xw"] + cl[:,0]*cy_a + cl[:,2]*sy_a - ex_f
                dz = a3["zw"] - cl[:,0]*sy_a + cl[:,2]*cy_a - ez_f
                pv = np.stack([dx*ce_f - dz*se_f, cl[:,1], dx*se_f + dz*ce_f], axis=1)
                is_v3 = a3["cls"] in ("sedan", "suv", "truck", "bus")
                for ci, cn in enumerate(cam_order):
                    u8, v8, val8, zc8 = project_world_to_cam(pv, raw_cams[cn], 1280, 960)
                    if np.all(zc8 > 0.30) and np.count_nonzero(val8) >= 3:
                        b960 = (float(np.clip(u8.min()*0.75, 0, 959)), float(np.clip(v8.min()*0.75, 0, 719)),
                                float(np.clip(u8.max()*0.75, 0, 959)), float(np.clip(v8.max()*0.75, 0, 719)))
                        proj_by_ci[ci].append((int(a3["id"]), is_v3, b960))
            for det in det_list:
                ci_d, cls_d, _, x1, y1, x2, y2 = det[0], det[1], det[2], det[3], det[4], det[5], det[6]
                is_vd = cls_d <= 3
                best_id, best_iou = -1, 0.15
                for aid3, iv3, b3 in proj_by_ci[ci_d]:
                    if iv3 != is_vd:
                        continue
                    inter = max(0.0, min(x2, b3[2]) - max(x1, b3[0])) * max(0.0, min(y2, b3[3]) - max(y1, b3[1]))
                    au = max(1.0, (x2 - x1) * (y2 - y1) + (b3[2] - b3[0]) * (b3[3] - b3[1]) - inter)
                    if inter / au > best_iou:
                        best_iou = inter / au
                        best_id = aid3
                det[10] = best_id
            ai_keyframes[str(ei)] = det_list

        mean_sky = float(np.mean(sky_lumas)) if sky_lumas else 120.0
        fog_col = [0.775, 0.798, 0.828] if mean_sky >= 75 else ([0.22, 0.26, 0.34] if mean_sky >= 40 else [0.06, 0.08, 0.13])

        # Clean dark/asphalt placeholder ortho + simple street blocks for fast preview
        ortho_png = os.path.join(cdir, "fast_ortho.png")
        asph_val = 112 if mean_sky >= 60 else 58
        o_im = np.full((256, 256, 4), asph_val, dtype=np.uint8)
        o_im[:, :, 3] = 255
        cv2.imwrite(ortho_png, o_im)

        fac_png = os.path.join(cdir, "fast_facade.png")
        f_im = np.full((128, 512, 4), 125 if mean_sky >= 60 else 48, dtype=np.uint8)
        f_im[:, :, 3] = 255
        cv2.imwrite(fac_png, f_im)

        sx_a, sz_a = np.array(spine["x"]), np.array(spine["z"])
        n_sp = len(sx_a)
        blocks = [{"i0": 2, "i1": max(4, n_sp - 3), "lat": 14.5, "height": 14.0, "depth": 14.0, "side_rgb": [0.45, 0.44, 0.46]}]
        fac_entry = {"png": "fast_facade.png", "h_tex_max": 16.0, "blocks": blocks}

        ev_city = clip.event_meta.get("city", "")
        ev_street = clip.event_meta.get("street", "")
        scene_out = {
            "meta": {
                "clip_path": clip_prefix,
                "clip_name": os.path.basename(clip_prefix),
                "city": ev_city,
                "street": ev_street,
                "fps": round(fps, 4),
                "f_start": f_start,
                "f_end": f_end,
                "start_sec": start_sec,
                "duration_sec": round(len(ego_frames) / fps, 2),
                "ortho_png": "fast_ortho.png",
                "ortho_bounds": [float(sx_a.min() - 25), float(sx_a.max() + 25), float(sz_a.min() - 25), float(sz_a.max() + 25)],
                "fog_col": fog_col,
                "is_fast_preview": True,
            },
            "spine": spine,
            "facades": {"left": fac_entry, "right": fac_entry},
            "trees": [],
            "ego_frames": ego_frames,
            "tracks": v6_tracks,
        }
        scene_json_p = os.path.join(cdir, "scene.json")
        json.dump(scene_out, open(scene_json_p, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

        npz_p = os.path.join(cdir, "actors_4dgs.npz")
        np.savez_compressed(
            npz_p,
            st_pos=np.zeros((0, 3), dtype=np.float32),
            st_rgb=np.zeros((0, 3), dtype=np.float32),
            actors_json=np.array(json.dumps(actor_nodes)),
        )

        overlay_gz_p = os.path.join(cdir, "raw_ai_overlay.json.gz")
        ov_payload = {
            "is_neural_route1": True,
            "raw_cameras": raw_cams,
            "ai_lanes_3d": lane_acc.extract_3d_polylines(),
            "ai_kf_stride": fast_stride,
            "ai_keyframes": ai_keyframes,
        }
        with gzip.open(overlay_gz_p, "wb", compresslevel=6) as gf:
            gf.write(json.dumps(ov_payload, separators=(",", ":")).encode("utf-8"))

        hd_meta_p = os.path.join(cdir, "hd_meta.json")
        hd_out = {
            "source_scene_json": "scene.json",
            "ortho_hd_png": ortho_png,
            "ortho_hd_bounds": scene_out["meta"]["ortho_bounds"],
            "facade_left_8k": fac_png,
            "facade_right_8k": fac_png,
            "raw_4cam_mp4": raw_mp4_path,
            "raw_ai_overlay_gz": overlay_gz_p,
            "fog_col": fog_col,
            "default_view_mode": "raw",
        }
        json.dump(hd_out, open(hd_meta_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

        cinfo = {
            "clip_id": clip_id,
            "clip_prefix": clip_prefix,
            "start_sec": start_sec,
            "duration_sec": duration_sec,
            "mode": "fast_raw",
            "scene_json": scene_json_p,
            "gs4d_npz": npz_p,
            "hd_meta": hd_meta_p,
        }
        json.dump(cinfo, open(os.path.join(cdir, "cache_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        if progress_cb:
            progress_cb("极速四路原片与遥测准备就绪！", 100)
        return clip_id

    def _build_full_3d_ai(
        self,
        clip_id: str,
        cdir: str,
        clip_prefix: str,
        start_sec: float,
        duration_sec: float,
        progress_cb: Optional[Callable[[str, int], None]],
    ) -> str:
        t0 = time.time()
        self._ensure_models_warm(progress_cb)

        if progress_cb:
            progress_cb("正在解析四路录像与 36Hz SEI 车辆运动轨迹...", 12)
        calib = json.load(open(self.calib_path, "r", encoding="utf-8"))
        raw_cams = _refined_raw_cameras(calib)
        clip = SynchronizedTeslaClip(clip_prefix)
        fps = float(clip.fps)
        dt = 1.0 / fps

        ego_poses, ego_frames, spine, f_start, f_end, f_p0, f_p1 = _integrate_clip_spine_and_ego(
            clip, calib, start_sec, duration_sec
        )
        topo_init = RoadCorridorTopology(spine, default_yellow_lat=999.0)
        neural_tracker = Neural3DVehicleTracker(fps=fps, ego_pose_by_frame=ego_poses)

        rect_w, rect_h = 640, 480
        rig = RectifiedCameraRig(calib, rect_w=rect_w, rect_h=rect_h)
        cam_order = ("front", "back", "left_repeater", "right_repeater")
        prev_ab = {c: None for c in cam_order}
        raw_valid_masks = {c: build_cam_mask(raw_cams[c], 1280, 960, feather_px=10.0) > 0.35 for c in cam_order}

        sx_a = np.array(spine["x"], dtype=np.float64)
        sz_a = np.array(spine["z"], dtype=np.float64)
        sp_a = np.array(spine["psi"], dtype=np.float64)
        ss_a = np.array(spine["s"], dtype=np.float64)
        n_sp = len(sx_a)

        x_min, x_max = float(sx_a.min()) - 26.0, float(sx_a.max()) + 26.0
        z_min, z_max = float(sz_a.min()) - 26.0, float(sz_a.max()) + 26.0
        span = max(48.0, x_max - x_min, z_max - z_min)
        cx_b, cz_b = 0.5 * (x_min + x_max), 0.5 * (z_min + z_max)
        x_min, x_max = cx_b - 0.5 * span, cx_b + 0.5 * span
        z_min, z_max = cz_b - 0.5 * span, cz_b + 0.5 * span

        ortho_res = 1536
        ortho_rgb_sum = np.zeros((ortho_res, ortho_res, 3), dtype=np.float32)
        ortho_w_sum = np.zeros((ortho_res, ortho_res), dtype=np.float32)
        bldg_lat_samples: Dict[str, List[List[float]]] = {"left": [[] for _ in range(n_sp)], "right": [[] for _ in range(n_sp)]}
        bldg_h_samples: Dict[str, List[List[float]]] = {"left": [[] for _ in range(n_sp)], "right": [[] for _ in range(n_sp)]}
        baked_keyframes = []
        vggt_views_by_cam: Dict[str, List[dict]] = {"front": [], "left_repeater": [], "right_repeater": []}
        lane_acc = Neural3DLaneFieldAccumulator(x_min, x_max, z_min, z_max, cell_m=0.14)
        lane_acc.prepare_camera_luts(raw_cams, raw_valid_masks, _raw_pixel_to_ground_veh)

        raw_mp4_path = os.path.join(cdir, "raw_4cam_sync.mp4")
        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1920x1440", "-pix_fmt", "bgr24",
            "-r", f"{fps:.4f}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-g", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            raw_mp4_path,
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        stride = 4
        dilate_dyn_k = np.ones((13, 13), np.uint8)
        cls_to_id = {"sedan": 0, "suv": 1, "truck": 2, "bus": 3, "rider": 4, "pedestrian": 5}
        raw_ai_kfs_temp: Dict[int, list] = {}
        sky_lumas = []

        clip.seek_frame(f_p0)
        total_span = max(1, f_p1 - f_p0)

        try:
            with torch.inference_mode():
                for fidx in range(f_p0, f_p1):
                    frs, _ = clip.read_at(fidx)
                    if frs is None:
                        break
                    frs["back"] = _apply_back_privacy_mask(frs["back"])

                    # Encode every in-window frame `[f_start .. f_end)` to `raw_4cam_sync.mp4`
                    in_play_win = f_start <= fidx < f_end
                    ei = fidx - f_start
                    if in_play_win:
                        if ei % 30 == 0:
                            sky_lumas.append(float(frs["front"][:220, :, :].mean()))
                        tf = cv2.resize(frs["front"], (960, 720), interpolation=cv2.INTER_AREA)
                        tb = cv2.resize(frs["back"], (960, 720), interpolation=cv2.INTER_AREA)
                        tl = cv2.resize(frs["left_repeater"], (960, 720), interpolation=cv2.INTER_AREA)
                        tr = cv2.resize(frs["right_repeater"], (960, 720), interpolation=cv2.INTER_AREA)
                        ff_proc.stdin.write(np.vstack([np.hstack([tf, tb]), np.hstack([tl, tr])]).tobytes())

                    is_ai_kf = in_play_win and (ei % 6 == 0)
                    is_3d_tick = ((fidx - f_p0) % stride == 0)
                    if not is_3d_tick and not is_ai_kf:
                        continue

                    px, pz, ppsi, ps = ego_poses[fidx]

                    # 1) 3D Reconstruction & V6 Zero-Drift Vehicle Tracking on `stride=4` ticks
                    if is_3d_tick:
                        rect_bgrs = {c: rig.rectify_frame(c, frs[c]) for c in cam_order}
                        d_pils = [Image.fromarray(cv2.cvtColor(cv2.resize(rect_bgrs[c], (518, 392), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)) for c in cam_order]
                        d_inp = self._depth_proc(images=d_pils, return_tensors="pt").to(self._device)
                        if self._dtype == torch.float16:
                            d_inp["pixel_values"] = d_inp["pixel_values"].to(torch.float16)
                        d_out = self._depth_model(**d_inp).predicted_depth
                        d_res = torch.nn.functional.interpolate(
                            d_out.unsqueeze(1).float(), size=(rect_h, rect_w), mode="bilinear", align_corners=False
                        ).squeeze(1).cpu().numpy()

                        s_pils = [Image.fromarray(cv2.cvtColor(cv2.resize(rect_bgrs[c], (512, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)) for c in cam_order]
                        s_inp = self._seg_proc(images=s_pils, return_tensors="pt", do_resize=False).to(self._device)
                        if self._dtype == torch.float16:
                            s_inp["pixel_values"] = s_inp["pixel_values"].to(torch.float16)
                        s_logits = self._seg_model(**s_inp).logits
                        s_up = torch.nn.functional.interpolate(
                            s_logits.float(), size=(rect_h, rect_w), mode="bilinear", align_corners=False
                        ).argmax(dim=1).cpu().numpy()

                        y_res = self._yolo_model.predict(
                            [rect_bgrs[c] for c in cam_order],
                            imgsz=640,
                            conf=0.32,
                            classes=list(COCO_TO_FSD.keys()),
                            device=0 if self._device.type == "cuda" else "cpu",
                            verbose=False,
                        )

                        tick_dets = []
                        tick_crops = []
                        tick_masks = []
                        kf_imgs, kf_masks = {}, {}
                        tick_idx = (fidx - f_p0) // stride
                        ce_p, se_p = math.cos(ppsi), math.sin(ppsi)

                        for ci, c_name in enumerate(cam_order):
                            cam_info = rig.cams[c_name]
                            img_bgr = rect_bgrs[c_name]
                            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                            rmask = cam_info["rect_mask"] > 0.45
                            seg = s_up[ci]

                            road_m = seg == CS_ROAD
                            ground_m = (seg == CS_ROAD) | (seg == CS_SIDEWALK)
                            bldg_m = (seg == CS_BUILDING) | (seg == CS_WALL) | (seg == CS_FENCE)
                            veg_m = seg == CS_VEGETATION
                            dyn_m = np.isin(seg, list(DYNAMIC_CS_IDS))

                            depth_m, prev_ab[c_name] = anchor_depth_to_ground_plane(
                                d_res[ci], cam_info["ground_z"], cam_info["ground_valid"], road_m, prev_ab[c_name]
                            )
                            edge_m = compute_depth_edge_mask(depth_m, rel_thresh=0.09)

                            ry = y_res[ci]
                            if ry.boxes is not None and len(ry.boxes) > 0:
                                xyxy = ry.boxes.xyxy.cpu().numpy()
                                confs = ry.boxes.conf.cpu().numpy()
                                clss = ry.boxes.cls.cpu().numpy().astype(int)
                                for b_i, (box, cf, cid) in enumerate(zip(xyxy, confs, clss)):
                                    fit = fit_3d_vehicle_box_aligned(
                                        box_xyxy=box, conf=float(cf), raw_coco_cls=int(cid),
                                        seg_map=seg, depth_m=depth_m, edge_mask=edge_m, img_bgr=img_bgr,
                                        cam_name=c_name, rig=rig, ego_pose=(px, pz, ppsi), topo=topo_init,
                                        all_2d_boxes=xyxy, box_idx=b_i,
                                    )
                                    if fit is not None:
                                        x1_c = int(np.clip(round(box[0]), 0, rect_w - 1))
                                        y1_c = int(np.clip(round(box[1]), 0, rect_h - 1))
                                        x2_c = int(np.clip(round(box[2]), x1_c + 1, rect_w))
                                        y2_c = int(np.clip(round(box[3]), y1_c + 1, rect_h))
                                        fit["cam_pos"] = cam_info["pos"]
                                        tick_crops.append(img_bgr[y1_c:y2_c, x1_c:x2_c])
                                        tick_masks.append(dyn_m[y1_c:y2_c, x1_c:x2_c])
                                        tick_dets.append(fit)

                            # Ground orthophoto accumulation
                            dyn_dil = cv2.dilate(dyn_m.astype(np.uint8), dilate_dyn_k) > 0

                            # Sample clean static overlapping multi-view sequences per camera stream for Meta VGGT-1B 360° 3D world reconstruction!
                            if in_play_win and (tick_idx % 4 == 0) and c_name in vggt_views_by_cam:
                                rgb_518 = cv2.resize(img_rgb, (518, 392), interpolation=cv2.INTER_AREA)
                                st_518 = cv2.resize(((rmask & (~dyn_dil) & (seg != CS_SKY)).astype(np.uint8)), (518, 392), interpolation=cv2.INTER_NEAREST) > 0
                                rd_518 = cv2.resize(((rmask & (~dyn_dil) & ground_m).astype(np.uint8)), (518, 392), interpolation=cv2.INTER_NEAREST) > 0
                                cp_v = cam_info["pos"]
                                cp_w = np.array([px + cp_v[0]*ce_p + cp_v[2]*se_p, cp_v[1], pz - cp_v[0]*se_p + cp_v[2]*ce_p], dtype=np.float64)
                                def _v2w(vec_v):
                                    return np.array([vec_v[0]*ce_p + vec_v[2]*se_p, vec_v[1], -vec_v[0]*se_p + vec_v[2]*ce_p], dtype=np.float64)
                                vggt_views_by_cam[c_name].append({
                                    "rgb_518x392": rgb_518,
                                    "static_mask": st_518,
                                    "road_mask": rd_518,
                                    "cam_pos_w": cp_w,
                                    "cam_r_w": _v2w(cam_info["r_vec"]),
                                    "cam_d_w": _v2w(cam_info["d_vec"]),
                                    "cam_f_w": _v2w(cam_info["f_vec"]),
                                })
                            max_gz = 17.5 if c_name in ("front", "back") else 12.0
                            g_ok = ground_m & (~dyn_dil) & cam_info["ground_valid"] & (cam_info["ground_z"] < max_gz)
                            if np.any(g_ok):
                                zg = cam_info["ground_z"][g_ok]
                                pg_v = cam_info["pos"][None, :] + zg[:, None] * cam_info["ray_z1"][g_ok]
                                lat_ok = np.abs(pg_v[:, 0]) < 14.0
                                if np.any(lat_ok):
                                    pg_w = veh_to_world_pts(pg_v[lat_ok], px, pz, ppsi)
                                    u_o = (pg_w[:, 0] - x_min) / max(1e-3, x_max - x_min)
                                    v_o = (pg_w[:, 2] - z_min) / max(1e-3, z_max - z_min)
                                    ok_uv = (u_o >= 0.0) & (u_o < 1.0) & (v_o >= 0.0) & (v_o < 1.0)
                                    if np.any(ok_uv):
                                        px_i = (u_o[ok_uv] * (ortho_res - 1)).astype(np.int32)
                                        py_i = (v_o[ok_uv] * (ortho_res - 1)).astype(np.int32)
                                        c_bst = 2.0 if c_name == "front" else (1.3 if c_name == "back" else 0.85)
                                        w_o = (c_bst / (0.25 + 0.12 * zg[lat_ok][ok_uv] ** 2)).astype(np.float32)
                                        np.add.at(ortho_rgb_sum, (py_i, px_i), img_rgb[g_ok][lat_ok][ok_uv].astype(np.float32) * w_o[:, None])
                                        np.add.at(ortho_w_sum, (py_i, px_i), w_o)

                            # Building setback & facade keyframe cache (every 2nd tick)
                            if ((fidx - f_p0) // stride) % 2 == 0 and c_name in ("left_repeater", "right_repeater", "front"):
                                b_ok = bldg_m & rmask & (~edge_m) & (depth_m > 3.0) & (depth_m < 32.0)
                                b_sub = np.zeros_like(b_ok)
                                b_sub[::6, ::6] = b_ok[::6, ::6]
                                if np.any(b_sub):
                                    pb_v = cam_info["pos"][None, :] + depth_m[b_sub][:, None] * cam_info["ray_z1"][b_sub]
                                    vb = (np.abs(pb_v[:, 0]) >= 7.5) & (np.abs(pb_v[:, 0]) <= 22.0) & (pb_v[:, 1] >= 1.5) & (pb_v[:, 1] <= 24.0)
                                    for bx, by, bz in pb_v[vb][::2]:
                                        si = int(round(ps + bz - float(ss_a[0])))
                                        if 0 <= si < n_sp:
                                            sk = "left" if bx > 0 else "right"
                                            bldg_lat_samples[sk][si].append(abs(float(bx)))
                                            bldg_h_samples[sk][si].append(float(by))
                                kf_imgs[c_name] = img_rgb
                                good_f = rmask & (~dyn_dil) & (seg != CS_SKY)
                                kf_masks[c_name] = np.where(bldg_m & good_f, 255, np.where(good_f & (~veg_m), 100, np.where(good_f, 8, 0))).astype(np.uint8)

                        if kf_imgs:
                            baked_keyframes.append((px, pz, ppsi, ps, kf_imgs, kf_masks))
                        if tick_dets:
                            oa_preds = self._orient_pose.predict_crops_azimuth_deg(tick_crops, tick_masks)
                            for d_item, (az_d, _, oa_cf) in zip(tick_dets, oa_preds):
                                d_item["neural_yaw"] = self._orient_pose.local_azimuth_to_world_yaw(
                                    az_d, d_item["xv"], d_item["zv"], d_item["cam_pos"], ppsi
                                )
                                d_item["oa_conf"] = oa_cf
                        neural_tracker.step(fidx, stride * dt, tick_dets)

                    # 2) Full-FOV Raw 1280x960 AI Contours + YOLOPv2 Neural Lane Segmentation on `ei % 6 == 0`
                    if is_ai_kf:
                        y_raw = self._yolo_model.predict(
                            [frs[c] for c in cam_order],
                            imgsz=960,
                            conf=0.32,
                            classes=list(COCO_TO_FSD.keys()),
                            device=0 if self._device.type == "cuda" else "cpu",
                            verbose=False,
                        )
                        sr_pils = [Image.fromarray(cv2.cvtColor(cv2.resize(frs[c], (512, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)) for c in cam_order]
                        sr_in = self._seg_proc(images=sr_pils, return_tensors="pt", do_resize=False).to(self._device)
                        if self._dtype == torch.float16:
                            sr_in["pixel_values"] = sr_in["pixel_values"].to(torch.float16)
                        sr_up = torch.nn.functional.interpolate(
                            self._seg_model(**sr_in).logits.float(), size=(960, 1280), mode="bilinear", align_corners=False
                        ).argmax(dim=1).cpu().numpy()

                        kf_list = []
                        veh_boxes_by_ci: Dict[int, List[Tuple[int, int, int, int]]] = {0: [], 1: [], 2: [], 3: []}
                        for ci, c_name in enumerate(cam_order):
                            ry = y_raw[ci]
                            if ry.boxes is None or len(ry.boxes) == 0:
                                continue
                            seg1280 = sr_up[ci]
                            vm = raw_valid_masks[c_name]
                            for box, cf, cid in zip(ry.boxes.xyxy.cpu().numpy(), ry.boxes.conf.cpu().numpy(), ry.boxes.cls.cpu().numpy().astype(int)):
                                bcls = COCO_TO_FSD.get(int(cid))
                                if bcls is None:
                                    continue
                                x1, y1, x2, y2 = [int(np.clip(round(v), 0, 1279 if k % 2 == 0 else 959)) for k, v in enumerate(box)]
                                if (x2 - x1) < 18 or (y2 - y1) < 18 or float(vm[y1:y2, x1:x2].mean()) < 0.58:
                                    continue
                                veh_boxes_by_ci[ci].append((x1, y1, x2, y2))
                                is_v = bcls in ("car", "truck", "bus")
                                p_s = seg1280[y1:y2, x1:x2]
                                inst_p = (np.isin(p_s, [CS_CAR, CS_TRUCK, CS_BUS]) if is_v else np.isin(p_s, [CS_PERSON, CS_RIDER, CS_BICYCLE, CS_MOTORCYCLE])) & vm[y1:y2, x1:x2]
                                if is_v and float(inst_p.mean()) < 0.25:
                                    continue
                                fcls = ("sedan" if bcls == "car" else bcls)
                                poly960 = []
                                if np.count_nonzero(inst_p) >= 35:
                                    cnts, _ = cv2.findContours(inst_p.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                    if cnts:
                                        bg = max(cnts, key=cv2.contourArea)
                                        ap = cv2.approxPolyDP(bg, max(2.2, 0.02 * cv2.arcLength(bg, True)), True)[:, 0, :]
                                        if 4 <= len(ap) <= 20:
                                            poly960 = [[int(round((x1 + int(pt[0])) * 0.75)), int(round((y1 + int(pt[1])) * 0.75))] for pt in ap]
                                    ys_m, xs_m = np.where(inst_p)
                                    v_bot = float(y1 + np.percentile(ys_m, 97))
                                    lb = ys_m >= np.percentile(ys_m, 80)
                                    u_L = float(x1 + np.percentile(xs_m[lb], 8))
                                    u_R = float(x1 + np.percentile(xs_m[lb], 92))
                                else:
                                    v_bot = float(y2)
                                    u_L, u_R = float(x1 + 0.12 * (x2 - x1)), float(x2 - 0.12 * (x2 - x1))
                                kf_list.append([
                                    ci, cls_to_id.get(fcls, 0), round(float(cf), 2),
                                    int(round(x1 * 0.75)), int(round(y1 * 0.75)), int(round(x2 * 0.75)), int(round(y2 * 0.75)),
                                    int(round(u_L * 0.75)), int(round(u_R * 0.75)), int(round(v_bot * 0.75)),
                                    -1, poly960,
                                ])
                        raw_ai_kfs_temp[ei] = kf_list
                        ll_probs, _ = self._yolop_lanes.segment_4cam_lanes([frs[c] for c in cam_order])
                        lane_acc.accumulate_frame(cam_order, frs, ll_probs, (px, pz, ppsi), veh_boxes_by_ci)

                    if progress_cb and ((fidx - f_p0) % 45 == 0):
                        pct = 15 + int(62 * (fidx - f_p0) / total_span)
                        progress_cb(f"RTX GPU 正在执行 Orient-Anything 3D 车辆姿态与 YOLOPv2 车道推理 ({fidx - f_p0}/{total_span} 帧)...", pct)
        finally:
            clip.close()
            if ff_proc.stdin:
                ff_proc.stdin.close()
            ff_proc.wait()

        if progress_cb:
            progress_cb("正在运行 Meta VGGT-1B (10亿参数多视角 3D 几何大模型) 360° 三流前馈重建三维世界...", 80)

        # Run homogeneous overlapping multi-view sequences per camera stream (`front`, `left_repeater`, `right_repeater`)
        # so VGGT-1B self-attention maintains continuous visual overlap (~8s total for 360° 165k metric 3D splats on Blackwell!)
        stream_specs = (("front", 18, 95000), ("left_repeater", 14, 42000), ("right_repeater", 14, 42000))
        pos_parts, rgb_parts = [], []
        for s_cam, max_v, max_pts_cam in stream_specs:
            pool_c = vggt_views_by_cam.get(s_cam, [])
            if len(pool_c) < 2:
                continue
            if len(pool_c) > max_v:
                idx_v = np.linspace(0, len(pool_c) - 1, max_v).round().astype(int)
                views_c = [pool_c[k] for k in idx_v]
            else:
                views_c = pool_c
            p_c, c_c = self._vggt_world.reconstruct_metric_3d_world(views_c, max_points=max_pts_cam)
            if len(p_c) > 0:
                pos_parts.append(p_c)
                rgb_parts.append(c_c)
        if pos_parts:
            vggt_pos = np.concatenate(pos_parts, axis=0)
            vggt_rgb = np.concatenate(rgb_parts, axis=0)
        else:
            vggt_pos = np.zeros((0, 3), dtype=np.float32)
            vggt_rgb = np.zeros((0, 3), dtype=np.float32)

        if progress_cb:
            progress_cb("正在合成正射路面、提取 YOLOPv2 真实 3D 车道折线与 Orient-Anything 4D 轨迹...", 90)

        # Finalize Ground Orthophoto
        ortho_rgb, ortho_alpha = _inpaint_rgba_texture(
            ortho_rgb_sum, ortho_w_sum, max_blur_passes=(3, 7, 15, 31), close_holes_ksize=35, sharpen_amt=0.22
        )
        ortho_png = os.path.join(cdir, "ortho.png")
        cv2.imwrite(ortho_png, cv2.cvtColor(np.dstack([ortho_rgb, ortho_alpha]), cv2.COLOR_RGBA2BGRA))

        # Bake Fast Best-View MVS 3D Building Facades (`1536x320`)
        FAC_W, FAC_H, H_TEX_MAX = 1536, 320, 17.2
        facades_out = {}
        for side_k, side_sign in (("left", +1.0), ("right", -1.0)):
            lats = np.full(n_sp, np.nan, dtype=np.float64)
            heights = np.full(n_sp, np.nan, dtype=np.float64)
            counts = np.zeros(n_sp, dtype=np.int32)
            for i in range(n_sp):
                counts[i] = len(bldg_lat_samples[side_k][i])
                if counts[i] >= 3:
                    lats[i] = float(np.median(bldg_lat_samples[side_k][i]))
                    heights[i] = float(np.percentile(bldg_h_samples[side_k][i], 85))
            blocks, lat_wall = _segment_architectural_blocks(lats, heights, counts, h_tex_max=H_TEX_MAX)
            u_lin = np.linspace(0.0, n_sp - 1.0, FAC_W, dtype=np.float64)
            y_lin = np.linspace(H_TEX_MAX, 0.0, FAC_H, dtype=np.float64)
            sx_u = np.interp(u_lin, np.arange(n_sp), sx_a)
            sz_u = np.interp(u_lin, np.arange(n_sp), sz_a)
            sp_u = np.interp(u_lin, np.arange(n_sp), sp_a)
            lat_u = np.interp(u_lin, np.arange(n_sp), lat_wall) * side_sign
            s_val_u = np.interp(u_lin, np.arange(n_sp), ss_a)
            wx_col = sx_u + lat_u * np.cos(sp_u)
            wz_col = sz_u - lat_u * np.sin(sp_u)
            wall_wx = np.broadcast_to(wx_col[None, :], (FAC_H, FAC_W))
            wall_wz = np.broadcast_to(wz_col[None, :], (FAC_H, FAC_W))
            wall_wy = np.broadcast_to(y_lin[:, None], (FAC_H, FAC_W))

            pref_cam = "left_repeater" if side_sign > 0 else "right_repeater"
            fac_rgb_sum = np.zeros((FAC_H, FAC_W, 3), dtype=np.float32)
            fac_w_sum = np.zeros((FAC_H, FAC_W), dtype=np.float32)
            for (kpx, kpz, kpsi, kps, k_imgs, k_masks) in baked_keyframes:
                for cname in (pref_cam, "front"):
                    if cname not in k_masks:
                        continue
                    cmask = (s_val_u >= kps - 22.0) & (s_val_u <= kps + 10.0) if cname == pref_cam else (s_val_u >= kps + 4.0) & (s_val_u <= kps + 34.0)
                    cidx = np.where(cmask)[0]
                    if len(cidx) == 0:
                        continue
                    dx, dz = wall_wx[:, cidx] - kpx, wall_wz[:, cidx] - kpz
                    ck, sk = math.cos(kpsi), math.sin(kpsi)
                    xv, zv = dx * ck - dz * sk, dx * sk + dz * ck
                    u_p, v_p, zc = rig.project_veh_to_rect(cname, np.stack([xv.ravel(), wall_wy[:, cidx].ravel(), zv.ravel()], axis=1))
                    nc = len(cidx)
                    u2, v2, zc2 = u_p.reshape(FAC_H, nc).astype(np.float32), v_p.reshape(FAC_H, nc).astype(np.float32), zc.reshape(FAC_H, nc).astype(np.float32)
                    in_v = (zc2 > 3.8) & (zc2 < 34.0) & (u2 >= 4) & (u2 < rect_w - 4) & (v2 >= 4) & (v2 < rect_h - 4)
                    if not np.any(in_v):
                        continue
                    sw = cv2.remap(k_masks[cname].astype(np.float32) * (1.0 / 255.0), u2, v2, cv2.INTER_LINEAR)
                    cam_b = 2.6 if cname == pref_cam else 0.7
                    w_sh = np.where(in_v, sw * cam_b / (1.0 + 0.015 * np.maximum(zc2, 1.0) ** 2), 0.0).astype(np.float32)
                    s_rgb = cv2.remap(k_imgs[cname], u2, v2, cv2.INTER_LINEAR).astype(np.float32)
                    fac_rgb_sum[:, cidx] += s_rgb * w_sh[:, :, None]
                    fac_w_sum[:, cidx] += w_sh

            f_rgb, f_al = _inpaint_rgba_texture(fac_rgb_sum, fac_w_sum, max_blur_passes=(3, 7, 15, 31), sharpen_amt=0.25)
            fac_p = os.path.join(cdir, f"facade_{side_k}.png")
            cv2.imwrite(fac_p, cv2.cvtColor(np.dstack([f_rgb, f_al]), cv2.COLOR_RGBA2BGRA))
            for b in blocks:
                b["side_rgb"] = [0.54, 0.50, 0.48]
            bldg_ratio = round(float((counts >= 3).mean()), 3) if len(counts) > 0 else 0.0
            facades_out[side_k] = {"png": os.path.basename(fac_p), "h_tex_max": H_TEX_MAX, "bldg_ratio": bldg_ratio, "blocks": blocks}

        # Finalize Pure Model-Driven `Orient-Anything` 3D Vehicle Trajectories & Link `best_aid` onto Raw 2D Contours!
        v6_tracks = neural_tracker.finalize_tracks(f_start, f_end, CANONICAL_DIMS)
        actor_nodes = consolidate_4d_tracks(v6_tracks, ego_frames, fps=fps)

        ai_keyframes: Dict[str, list] = {}
        for ei, det_list in raw_ai_kfs_temp.items():
            ef = ego_frames[ei]
            ex_f, ez_f, psi_f = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
            ce_f, se_f = math.cos(psi_f), math.sin(psi_f)
            cur_3d = query_4d_actors_at_frame(actor_nodes, int(ef["f"]), ex_f, ez_f, psi_f)
            proj_by_ci: Dict[int, List[Tuple[int, bool, Tuple[float, float, float, float]]]] = {0: [], 1: [], 2: [], 3: []}
            for a3 in cur_3d:
                w3, h3, l3 = CANONICAL_DIMS.get(a3["cls"], (1.86, 1.48, 4.66))
                hw, hl = 0.5 * w3, 0.5 * l3
                cl = np.array([[-hw,0,-hl],[hw,0,-hl],[hw,0,hl],[-hw,0,hl],[-hw,h3,-hl],[hw,h3,-hl],[hw,h3,hl],[-hw,h3,hl]], dtype=np.float64)
                cy, sy = math.cos(a3["yaw"]), math.sin(a3["yaw"])
                dx = a3["xw"] + cl[:,0]*cy + cl[:,2]*sy - ex_f
                dz = a3["zw"] - cl[:,0]*sy + cl[:,2]*cy - ez_f
                pv = np.stack([dx*ce_f - dz*se_f, cl[:,1], dx*se_f + dz*ce_f], axis=1)
                is_v3 = a3["cls"] in ("sedan", "suv", "truck", "bus")
                for ci, cn in enumerate(cam_order):
                    u8, v8, val8, zc8 = project_world_to_cam(pv, raw_cams[cn], 1280, 960)
                    if np.all(zc8 > 0.30) and np.count_nonzero(val8) >= 3:
                        b960 = (float(np.clip(u8.min()*0.75, 0, 959)), float(np.clip(v8.min()*0.75, 0, 719)),
                                float(np.clip(u8.max()*0.75, 0, 959)), float(np.clip(v8.max()*0.75, 0, 719)))
                        proj_by_ci[ci].append((int(a3["id"]), is_v3, b960))
            for det in det_list:
                ci_d, cls_d, _, x1, y1, x2, y2 = det[0], det[1], det[2], det[3], det[4], det[5], det[6]
                is_vd = cls_d <= 3
                best_id, best_iou = -1, 0.18
                for aid3, iv3, b3 in proj_by_ci[ci_d]:
                    if iv3 != is_vd:
                        continue
                    inter = max(0.0, min(x2, b3[2]) - max(x1, b3[0])) * max(0.0, min(y2, b3[3]) - max(y1, b3[1]))
                    au = max(1.0, (x2 - x1) * (y2 - y1) + (b3[2] - b3[0]) * (b3[3] - b3[1]) - inter)
                    if inter / au > best_iou:
                        best_iou = inter / au
                        best_id = aid3
                det[10] = best_id
            ai_keyframes[str(ei)] = det_list

        mean_sky = float(np.mean(sky_lumas)) if sky_lumas else 120.0
        fog_col = [0.775, 0.798, 0.828] if mean_sky >= 75 else ([0.22, 0.26, 0.34] if mean_sky >= 40 else [0.06, 0.08, 0.13])

        scene_out = {
            "meta": {
                "pipeline_version": "route1_neural_v1",
                "has_vggt_world": 1 if len(vggt_pos) > 0 else 0,
                "vggt_point_count": int(len(vggt_pos)),
                "clip_path": clip_prefix,
                "clip_name": os.path.basename(clip_prefix),
                "city": clip.event_meta.get("city", ""),
                "street": clip.event_meta.get("street", ""),
                "fps": round(fps, 4),
                "f_start": f_start,
                "f_end": f_end,
                "start_sec": start_sec,
                "duration_sec": round(len(ego_frames) / fps, 2),
                "ortho_png": "ortho.png",
                "ortho_bounds": [round(x_min, 3), round(x_max, 3), round(z_min, 3), round(z_max, 3)],
                "fog_col": fog_col,
            },
            "spine": spine,
            "facades": facades_out,
            "trees": [],
            "ego_frames": ego_frames,
            "tracks": v6_tracks,
        }
        scene_json_p = os.path.join(cdir, "scene.json")
        json.dump(scene_out, open(scene_json_p, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

        npz_p = os.path.join(cdir, "actors_4dgs.npz")
        np.savez_compressed(
            npz_p,
            st_pos=vggt_pos.astype(np.float32),
            st_rgb=vggt_rgb.astype(np.float32),
            actors_json=np.array(json.dumps(actor_nodes)),
        )

        neural_lanes_3d = lane_acc.extract_3d_polylines()
        overlay_gz_p = os.path.join(cdir, "raw_ai_overlay.json.gz")
        ov_payload = {
            "is_neural_route1": True,
            "raw_cameras": raw_cams,
            "ai_lanes_3d": neural_lanes_3d,
            "ai_kf_stride": 6,
            "ai_keyframes": ai_keyframes,
        }
        with gzip.open(overlay_gz_p, "wb", compresslevel=6) as gf:
            gf.write(json.dumps(ov_payload, separators=(",", ":")).encode("utf-8"))

        hd_meta_p = os.path.join(cdir, "hd_meta.json")
        hd_out = {
            "source_scene_json": "scene.json",
            "ortho_hd_png": ortho_png,
            "ortho_hd_bounds": scene_out["meta"]["ortho_bounds"],
            "facade_left_8k": os.path.join(cdir, "facade_left.png"),
            "facade_right_8k": os.path.join(cdir, "facade_right.png"),
            "overpass_z": -999.0,  # Only render overpass on scenes that explicitly have one!
            "raw_4cam_mp4": raw_mp4_path,
            "raw_ai_overlay_gz": overlay_gz_p,
            "fog_col": fog_col,
        }
        json.dump(hd_out, open(hd_meta_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

        cinfo = {
            "clip_id": clip_id,
            "clip_prefix": clip_prefix,
            "start_sec": start_sec,
            "duration_sec": duration_sec,
            "mode": "full_3d_ai",
            "scene_json": scene_json_p,
            "gs4d_npz": npz_p,
            "hd_meta": hd_meta_p,
            "build_sec": round(time.time() - t0, 1),
        }
        json.dump(cinfo, open(os.path.join(cdir, "cache_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        if progress_cb:
            progress_cb(f"三维街区与四路 AI 识别重建完成 (共 {len(actor_nodes)} 个目标，耗时 {time.time()-t0:.1f}s)！", 100)
        return clip_id
