"""
Tesla FSD 15 Style 4-Camera 3D World Perception, Tracking & Map Reconstruction Engine.

Processes synchronized 4-camera TeslaCam video (front, back, left_repeater, right_repeater)
+ 36Hz SEI protobuf telemetry into a persistent, zero-jitter Global 3D World Map:
  - Integrated ego-vehicle 3D trajectory (X_w, Z_w, Yaw_w) at 36Hz
  - Multi-camera YOLO11 detection + calibrated inverse-fisheye/pinhole 3D localization
  - Cross-camera 3D fusion + zero-phase smoothed global multi-object tracking
    (sedan, suv, truck, bus, rider/e-bike, pedestrian, orange cone, traffic light w/ R/Y/G state)
  - Lead-vehicle identification & real-time target brake-light glow detection
  - BEV lane-line, yellow-centerline, curb & crosswalk extraction anchored to the road spine
  - Roadside 3D architectural building skyline & street-tree reconstruction from side repeaters
"""

from dataclasses import dataclass, field
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from bev_memory import build_cam_mask, camera_basis, project_world_to_cam
from sei_parser import SynchronizedTeslaClip, TelemetryFrame


# COCO class ID -> FSD semantic class
COCO_TO_FSD = {
    0: "pedestrian",
    1: "rider",      # bicycle
    2: "car",        # split into sedan / suv
    3: "rider",      # motorcycle / e-bike
    5: "bus",
    7: "truck",
    9: "traffic_light",
}

# Physical height priors (meters) & radial center offset from front/back bumper
HEIGHT_PRIORS = {
    "sedan": 1.46,
    "suv": 1.68,
    "truck": 2.90,
    "bus": 3.10,
    "rider": 1.55,
    "pedestrian": 1.68,
    "cone": 0.70,
    "traffic_light": 0.95,
}

HALF_DEPTH_PRIORS = {
    "sedan": 1.85,
    "suv": 1.95,
    "truck": 2.80,
    "bus": 4.20,
    "rider": 0.65,
    "pedestrian": 0.25,
    "cone": 0.18,
    "traffic_light": 0.20,
}


def unproject_pixel_to_ray(u: float, v: float, cam_cfg: dict) -> np.ndarray:
    """Exact inverse pinhole / Kannala-Brandt fisheye unprojection -> unit ray in vehicle frame."""
    fx, fy = cam_cfg["fx"], cam_cfg["fy"]
    cx, cy = cam_cfg["cx"], cam_cfg["cy"]
    k1, k2 = cam_cfg.get("k1", 0.0), cam_cfg.get("k2", 0.0)

    xd = (u - cx) / fx
    yd = (v - cy) / fy
    rd = math.hypot(xd, yd)

    if cam_cfg["model"] == "fisheye":
        theta = rd
        for _ in range(5):
            t2 = theta * theta
            f_val = theta * (1.0 + k1 * t2 + k2 * t2 * t2) - rd
            df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2 * t2
            theta -= f_val / max(df, 1e-5)
        theta = max(0.0, min(theta, math.radians(87.0)))
        if rd > 1e-8:
            s = math.sin(theta) / rd
            dx_c, dy_c, dz_c = xd * s, yd * s, math.cos(theta)
        else:
            dx_c, dy_c, dz_c = 0.0, 0.0, 1.0
    else:
        r = rd
        for _ in range(5):
            r2 = r * r
            f_val = r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd
            df = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
            r -= f_val / max(df, 1e-5)
        sc = (r / rd) if rd > 1e-8 else 1.0
        xn, yn = xd * sc, yd * sc
        inv = 1.0 / math.sqrt(xn * xn + yn * yn + 1.0)
        dx_c, dy_c, dz_c = xn * inv, yn * inv, inv

    r_vec, d_vec, f_vec = camera_basis(cam_cfg["yaw_deg"], cam_cfg["pitch_deg"], cam_cfg["roll_deg"])
    ray = dx_c * r_vec + dy_c * d_vec + dz_c * f_vec
    ray /= np.linalg.norm(ray) + 1e-12
    return ray


def localize_detection_3d(
    cam_name: str,
    cam_cfg: dict,
    bbox_xyxy: Tuple[float, float, float, float],
    cls_name: str,
    img_w: int = 1280,
    img_h: int = 960,
) -> Optional[Tuple[float, float, float]]:
    """
    Estimate 3D vehicle-frame position (x_v, y_v, z_v) of an object center
    by fusing calibrated ground-contact ray intersection with physical height prior.
    """
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    uc = 0.5 * (x1 + x2)
    vb = min(float(img_h - 2), y2)

    cam_pos = np.array(cam_cfg["pos"], dtype=np.float64)

    # Traffic lights are overhead (~5.4m high) -> estimate distance from pixel height
    if cls_name == "traffic_light":
        if cam_name != "front":
            return None
        ray_c = unproject_pixel_to_ray(uc, 0.5 * (y1 + y2), cam_cfg)
        if ray_c[2] < 0.3:
            return None
        # Also constrain via height y ~ 5.2m above ground
        d_size = (cam_cfg["fy"] * HEIGHT_PRIORS["traffic_light"]) / max(bh, 12.0)
        d_size = float(np.clip(d_size, 10.0, 58.0))
        pt = cam_pos + ray_c * d_size
        return (float(pt[0]), 0.0, float(pt[2]))

    # Ground-contact ray from bottom-center of bounding box
    ray_b = unproject_pixel_to_ray(uc, vb, cam_cfg)
    ray_c = unproject_pixel_to_ray(uc, 0.5 * (y1 + y2), cam_cfg)

    # Apparent physical height distance estimate
    h_prior = HEIGHT_PRIORS.get(cls_name, 1.55)
    # Effective focal length for angular size
    d_size = (cam_cfg["fy"] * h_prior) / max(bh, 10.0)
    if cam_cfg["model"] == "fisheye":
        # Mild fisheye angular scaling correction near periphery
        d_size *= 0.92

    # Ground plane intersection distance (y = 0)
    clipped_bottom = (y2 > img_h * 0.96) or (cam_name == "front" and y2 > img_h * 0.91) or (cam_name == "back" and y2 > img_h * 0.77)
    d_ray = None
    if ray_b[1] < -0.018:
        t_g = -cam_pos[1] / ray_b[1]
        if 1.0 < t_g < 75.0:
            d_ray = float(t_g)

    if d_ray is None:
        dist = float(np.clip(d_size, 2.5, 55.0))
    elif clipped_bottom:
        dist = float(np.clip(min(d_ray, d_size * 1.15), 2.2, 48.0))
    else:
        # Fuse ray-ground (very accurate close/mid range) with size prior (stabilizes far range)
        if d_ray < 16.0 and 0.55 * d_size < d_ray < 1.85 * d_size:
            dist = 0.78 * d_ray + 0.22 * d_size
        elif 0.45 * d_size < d_ray < 2.2 * d_size:
            dist = 0.55 * d_ray + 0.45 * d_size
        else:
            # Ray likely hit an occluding bumper/curb -> trust size prior clamped safely
            dist = float(np.clip(d_size, 3.0, 52.0))

    if dist > 56.0 or dist < 1.8:
        return None

    # Use horizontal direction of ray_c projected to ground, stepped out by dist + half object depth
    dir_h = np.array([ray_c[0], 0.0, ray_c[2]], dtype=np.float64)
    n_h = np.linalg.norm(dir_h)
    if n_h < 1e-6:
        return None
    dir_h /= n_h

    # Push slightly behind visible face to get true 3D object center
    half_d = HALF_DEPTH_PRIORS.get(cls_name, 1.2)
    if cam_name in ("left_repeater", "right_repeater") and cls_name in ("sedan", "suv", "truck", "bus"):
        # Side repeaters often see flanks -> smaller half-width push
        half_d *= 0.65

    pt = np.array([cam_pos[0], 0.0, cam_pos[2]]) + dir_h * (dist + half_d)
    xv, zv = float(pt[0]), float(pt[2])

    # Reject ego-car self footprint & crazy lateral outliers
    if abs(xv) < 1.32 and abs(zv) < 2.65:
        return None
    if abs(xv) > 26.0 or zv > 56.0 or zv < -36.0:
        return None
    return (xv, 0.0, zv)


def classify_traffic_light_color(img_bgr: np.ndarray, bbox) -> str:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = img_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size < 18:
        return "green"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    bright = (V > 140) & (S > 75)
    red_px = np.count_nonzero(bright & ((H < 12) | (H > 165)))
    yel_px = np.count_nonzero(bright & (H >= 12) & (H <= 36))
    grn_px = np.count_nonzero(bright & (H >= 42) & (H <= 100))
    mx = max(red_px, yel_px, grn_px)
    if mx < 2:
        return "green"
    if red_px == mx:
        return "red"
    if yel_px == mx:
        return "yellow"
    return "green"


def detect_brake_lights(img_bgr: np.ndarray, bbox) -> bool:
    """Check whether a vehicle ahead has illuminated crimson brake lights."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = img_bgr.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 28 or bh < 24:
        return False
    # Taillights sit roughly 32%..68% down from top of car bbox
    ry1 = max(0, y1 + int(bh * 0.30))
    ry2 = min(h, y1 + int(bh * 0.68))
    rx1 = max(0, x1 + int(bw * 0.06))
    rx2 = min(w, x2 - int(bw * 0.06))
    roi = img_bgr[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return False
    b, g, r = roi[:, :, 0].astype(np.int16), roi[:, :, 1].astype(np.int16), roi[:, :, 2].astype(np.int16)
    red_glow = (r > 185) & ((r - np.maximum(g, b)) > 75)
    ratio = float(np.count_nonzero(red_glow)) / max(1, roi.shape[0] * roi.shape[1])
    return ratio > 0.018


def detect_orange_cones(img_bgr: np.ndarray, cam_name: str, cam_cfg: dict, mask_f: np.ndarray) -> List[Tuple[float, float, float]]:
    """Fast HSV orange traffic-cone detector projected to vehicle 3D coordinates."""
    h, w = img_bgr.shape[:2]
    # Search lower half of image where road cones sit
    y_start = int(h * (0.42 if cam_name == "front" else 0.35))
    y_end = int(h * (0.92 if cam_name == "front" else 0.80))
    roi = img_bgr[y_start:y_end, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (4, 155, 130), (19, 255, 255))
    # Mask out car body
    m_roi = (mask_f[y_start:y_end, :] > 0.4).astype(np.uint8) * 255
    orange = cv2.bitwise_and(orange, m_roi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    orange = cv2.morphologyEx(orange, cv2.MORPH_OPEN, kernel)
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 90 or area > 12000:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        ar = bh / max(1.0, bw)
        if not (1.05 <= ar <= 3.6):
            continue
        bbox = (bx, by + y_start, bx + bw, by + bh + y_start)
        loc = localize_detection_3d(cam_name, cam_cfg, bbox, "cone", w, h)
        if loc is not None and math.hypot(loc[0], loc[2]) < 24.0:
            out.append(loc)
    return out


def veh_to_world(xv: float, zv: float, ex: float, ez: float, psi: float) -> Tuple[float, float]:
    c, s = math.cos(psi), math.sin(psi)
    xw = ex + xv * c + zv * s
    zw = ez - xv * s + zv * c
    return xw, zw


def world_to_veh(xw: float, zw: float, ex: float, ez: float, psi: float) -> Tuple[float, float]:
    dx, dz = xw - ex, zw - ez
    c, s = math.cos(psi), math.sin(psi)
    return dx * c - dz * s, dx * s + dz * c


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _smooth_series(vals: List[float], window: int = 7) -> List[float]:
    """Zero-phase Gaussian-like moving average smoothing."""
    n = len(vals)
    if n < 3 or window < 3:
        return list(vals)
    half = window // 2
    sigma = max(1.0, half * 0.65)
    k = np.array([math.exp(-0.5 * (i / sigma) ** 2) for i in range(-half, half + 1)], dtype=np.float64)
    k /= k.sum()
    arr = np.pad(np.array(vals, dtype=np.float64), (half, half), mode="edge")
    sm = np.convolve(arr, k, mode="valid")
    return sm.tolist()


def _smooth_angles(angles: List[float], window: int = 9) -> List[float]:
    cs = _smooth_series([math.cos(a) for a in angles], window)
    sn = _smooth_series([math.sin(a) for a in angles], window)
    return [math.atan2(s, c) for s, c in zip(sn, cs)]


@dataclass
class WorldTrack:
    tid: int
    cls: str
    xw: float
    zw: float
    vx: float = 0.0
    vz: float = 0.0
    yaw_w: float = 0.0
    hits: int = 1
    missed: int = 0
    braking: bool = False
    tl_color: str = "green"
    # Recorded raw history: list of (frame_idx, xw, zw, yaw_w, braking, tl_color)
    history: List[Tuple[int, float, float, float, bool, str]] = field(default_factory=list)


class GlobalObjectTracker:
    def __init__(self):
        self.tracks: List[WorldTrack] = []
        self.finished_tracks: List[WorldTrack] = []
        self.next_id = 1

    def update(self, frame_idx: int, dt_step: float, ego_pose: Tuple[float, float, float], dets: List[dict]):
        ex, ez, psi = ego_pose

        # 1. Predict all active tracks forward in global world space
        for tr in self.tracks:
            tr.xw += tr.vx * dt_step
            tr.zw += tr.vz * dt_step
            if tr.missed > 0:
                tr.vx *= 0.88
                tr.vz *= 0.88
            tr.missed += 1

        # 2. Deduplicate overlapping multi-camera detections of same object in this tick
        # Priority: front(0) > back(1) > repeaters(2)
        dets_sorted = sorted(dets, key=lambda d: (d["cam_prio"], -d["conf"]))
        fused_dets: List[dict] = []
        for d in dets_sorted:
            merged = False
            merge_r = 2.4 if d["cls"] in ("sedan", "suv", "truck", "bus") else 1.15
            for fd in fused_dets:
                same_group = (fd["cls"] == d["cls"]) or (
                    fd["cls"] in ("sedan", "suv") and d["cls"] in ("sedan", "suv")
                )
                if same_group and math.hypot(fd["xw"] - d["xw"], fd["zw"] - d["zw"]) < merge_r:
                    # Keep higher-priority detection but allow brake/color update
                    fd["braking"] = fd["braking"] or d["braking"]
                    merged = True
                    break
            if not merged:
                fused_dets.append(dict(d))

        # 3. Greedy nearest-neighbor matching to existing tracks
        used_tracks = set()
        for d in fused_dets:
            best_i = -1
            max_gate = 4.0 if d["cls"] in ("sedan", "suv", "truck", "bus") else 2.0
            best_dist = max_gate
            for i, tr in enumerate(self.tracks):
                if i in used_tracks:
                    continue
                compat = (tr.cls == d["cls"]) or (
                    tr.cls in ("sedan", "suv") and d["cls"] in ("sedan", "suv")
                )
                if not compat:
                    continue
                dist = math.hypot(tr.xw - d["xw"], tr.zw - d["zw"])
                if dist < best_dist:
                    best_dist = dist
                    best_i = i

            if best_i >= 0:
                used_tracks.add(best_i)
                tr = self.tracks[best_i]
                # Alpha-beta Kalman update
                rx = d["xw"] - tr.xw
                rz = d["zw"] - tr.zw
                alpha = 0.42
                beta = 0.16 / max(dt_step, 0.05)
                tr.xw += alpha * rx
                tr.zw += alpha * rz
                tr.vx = float(np.clip(tr.vx + beta * rx * dt_step, -32.0, 32.0))
                tr.vz = float(np.clip(tr.vz + beta * rz * dt_step, -32.0, 32.0))
                tr.hits += 1
                tr.missed = 0
                tr.braking = d["braking"]
                if d["cls"] == "traffic_light":
                    tr.tl_color = d.get("tl_color", tr.tl_color)

                # Update heading from world velocity ONLY if vehicle is steadily moving fast (not noisy parked drift!)
                spd = math.hypot(tr.vx, tr.vz)
                if tr.cls in ("sedan", "suv", "truck", "bus", "rider") and spd > 3.5 and tr.hits >= 6:
                    vel_yaw = math.atan2(tr.vx, tr.vz)
                    # Only deviate strongly from road axis if genuinely turning; otherwise align cleanly with road!
                    diff_fwd = abs(_wrap_angle(vel_yaw - psi))
                    diff_opp = abs(_wrap_angle(vel_yaw - (psi + math.pi)))
                    if min(diff_fwd, diff_opp) < math.radians(38.0):
                        diff = _wrap_angle(vel_yaw - tr.yaw_w)
                        tr.yaw_w = _wrap_angle(tr.yaw_w + 0.20 * diff)
                elif tr.cls == "pedestrian" and spd > 0.6 and tr.hits >= 3:
                    vel_yaw = math.atan2(tr.vx, tr.vz)
                    tr.yaw_w = _wrap_angle(tr.yaw_w + 0.3 * _wrap_angle(vel_yaw - tr.yaw_w))
            else:
                # Spawn new track: initial yaw parallel to ego road (or opposing on far left)
                xv, zv = world_to_veh(d["xw"], d["zw"], ex, ez, psi)
                init_yaw = psi + math.pi if (xv > 3.4 and d["cls"] in ("sedan", "suv", "truck", "bus")) else psi
                tr = WorldTrack(
                    tid=self.next_id,
                    cls=d["cls"],
                    xw=d["xw"],
                    zw=d["zw"],
                    yaw_w=_wrap_angle(init_yaw),
                    braking=d["braking"],
                    tl_color=d.get("tl_color", "green"),
                )
                self.next_id += 1
                self.tracks.append(tr)
                used_tracks.add(len(self.tracks) - 1)

        # 4. Record history & prune stale tracks
        alive = []
        for tr in self.tracks:
            max_miss = 6 if tr.hits >= 3 else 2
            if tr.missed <= max_miss:
                tr.history.append((frame_idx, tr.xw, tr.zw, tr.yaw_w, tr.braking, tr.tl_color))
                alive.append(tr)
            else:
                if tr.hits >= 3:
                    self.finished_tracks.append(tr)
        self.tracks = alive

    def finalize_smoothed_tracks(self, f_start: int, f_end: int) -> List[dict]:
        """
        Apply zero-phase smoothing to every confirmed track and produce dense
        per-frame interpolated trajectories for silky-smooth 36Hz FSD rendering.
        """
        all_tracks = self.finished_tracks + [t for t in self.tracks if t.hits >= 3]
        out_tracks = []
        for tr in all_tracks:
            if len(tr.history) < 3:
                continue
            fidxs = [h[0] for h in tr.history]
            xws = _smooth_series([h[1] for h in tr.history], window=7)
            zws = _smooth_series([h[2] for h in tr.history], window=7)
            yaws = _smooth_angles([h[3] for h in tr.history], window=9)
            brks = [h[4] for h in tr.history]
            tlcs = [h[5] for h in tr.history]

            # Refine vehicle heading ONLY if vehicle travelled > 5.0m consistently (avoids rotating parked cars sideways!)
            total_disp = math.hypot(xws[-1] - xws[0], zws[-1] - zws[0])
            dt_span = max(0.1, (fidxs[-1] - fidxs[0]) / 36.0)
            avg_spd = total_disp / dt_span
            if tr.cls in ("sedan", "suv", "truck", "bus", "rider") and total_disp > 5.5 and avg_spd > 2.6:
                vel_yaws = []
                for k in range(len(xws)):
                    k0 = max(0, k - 3)
                    k1 = min(len(xws) - 1, k + 3)
                    dx = xws[k1] - xws[k0]
                    dz = zws[k1] - zws[k0]
                    if math.hypot(dx, dz) > 0.8:
                        cand = math.atan2(dx, dz)
                        # Reject noisy >45deg jumps against initial road direction
                        if abs(_wrap_angle(cand - yaws[k])) < math.radians(48.0):
                            vel_yaws.append(cand)
                        else:
                            vel_yaws.append(yaws[k])
                    else:
                        vel_yaws.append(yaws[k])
                yaws = _smooth_angles(vel_yaws, window=13)

            # Build compact per-keyframe list (renderer interpolates linearly between perception ticks!)
            kfs = []
            for k in range(len(fidxs)):
                if f_start - 12 <= fidxs[k] <= f_end + 12:
                    kfs.append([
                        int(fidxs[k]),
                        round(xws[k], 3),
                        round(zws[k], 3),
                        round(yaws[k], 3),
                        1 if brks[k] else 0,
                        tlcs[k],
                    ])
            if len(kfs) >= 2:
                out_tracks.append({
                    "id": tr.tid,
                    "cls": tr.cls,
                    "kfs": kfs,
                })
        return out_tracks


class RoadAndCityMapper:
    """
    Reconstructs the persistent 3D World Map along the ego vehicle trajectory:
      - Road surface & smooth multi-lane vector markings (white dashed/solid + yellow centerline)
      - Crosswalks (zebra stripes) detected on front BEV
      - Left/Right roadside 3D architectural buildings & street trees measured from side repeaters!
    """

    def __init__(self, calib: dict):
        self.calib = calib
        # Precompute fast front-camera BEV LUT for lane & crosswalk detection
        # x in [-8m, +8m] (320px = 5cm/px), z in [4m, 20m] (320px = 5cm/px)
        self.bev_w = 320
        self.bev_h = 320
        xs = np.linspace(8.0, -8.0, self.bev_w, dtype=np.float64)
        zs = np.linspace(20.0, 4.0, self.bev_h, dtype=np.float64)
        gx, gz = np.meshgrid(xs, zs)
        pts = np.stack([gx.ravel(), np.zeros(gx.size), gz.ravel()], axis=1)
        u, v, valid, _ = project_world_to_cam(pts, calib["cameras"]["front"], 1280, 960)
        self.front_mx = u.reshape(self.bev_h, self.bev_w).astype(np.float32)
        self.front_my = v.reshape(self.bev_h, self.bev_w).astype(np.float32)
        self.front_val = valid.reshape(self.bev_h, self.bev_w)

        # Accumulators along road spine
        self.yellow_hist = np.zeros(self.bev_w, dtype=np.float64)
        self.white_hist = np.zeros(self.bev_w, dtype=np.float64)
        self.n_lane_obs = 0

        # Detected world features
        self.crosswalks: List[dict] = []
        self.buildings: List[dict] = []
        self.trees: List[dict] = []
        self.streetlights: List[dict] = []

        self._last_bldg_s = -100.0
        self._last_tree_s = -100.0
        self._last_lamp_s = -100.0
        self._last_xwalk_s = -100.0

    def observe(self, s_travel: float, ego_pose: Tuple[float, float, float], frames_bgr: Dict[str, np.ndarray]):
        ex, ez, psi = ego_pose
        front = frames_bgr["front"]

        # 1. Front BEV lane marking & crosswalk detection
        bev = cv2.remap(front, self.front_mx, self.front_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)

        # Local high-pass contrast to isolate painted lines from asphalt regardless of shadows
        blur = cv2.GaussianBlur(gray, (21, 5), 0)
        diff = gray.astype(np.int16) - blur.astype(np.int16)

        white_mask = (diff > 18) & (gray > 115) & (hsv[:, :, 1] < 65) & self.front_val
        yellow_mask = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 95) & self.front_val

        # Focus on reliable near-mid road band (rows 100..295 -> z = 5.2m..15m)
        self.white_hist += white_mask[100:295, :].sum(axis=0)
        self.yellow_hist += yellow_mask[100:295, :].sum(axis=0)
        self.n_lane_obs += 1

        # Crosswalk detection: strong horizontal density of white stripes across road width
        if s_travel - self._last_xwalk_s > 28.0:
            row_white = white_mask[140:260, 80:240].mean(axis=1)
            if row_white.max() > 0.24 and np.count_nonzero(row_white > 0.18) >= 14:
                best_r = 140 + int(np.argmax(row_white))
                z_xw = 20.0 - (best_r / (self.bev_h - 1)) * 16.0
                xw, zw = veh_to_world(0.0, z_xw, ex, ez, psi)
                self.crosswalks.append({"xw": round(xw, 2), "zw": round(zw, 2), "yaw": round(psi, 3)})
                self._last_xwalk_s = s_travel

        # 2. Roadside 3D Architectural Building Skyline Extraction (distinct city blocks with clean spacing!)
        if s_travel - self._last_bldg_s >= 14.5:
            self._last_bldg_s = s_travel
            for side_name, side_sign in (("left_repeater", +1.0), ("right_repeater", -1.0)):
                img = frames_bgr[side_name]
                bldg = self._extract_roadside_building(img, side_sign, s_travel, ex, ez, psi)
                if bldg is not None:
                    self.buildings.append(bldg)

        # 3. Roadside 3D Street Trees from Repeaters (foliage/branch canopy detection)
        if s_travel - self._last_tree_s >= 6.8:
            self._last_tree_s = s_travel
            for side_name, side_sign in (("left_repeater", +1.0), ("right_repeater", -1.0)):
                img = frames_bgr[side_name]
                if self._detect_roadside_tree(img, side_sign):
                    lat = side_sign * (8.2 + (hash((int(s_travel), int(side_sign))) % 10) * 0.14)
                    # Repeater looks slightly backward (~-4m behind ego)
                    xw, zw = veh_to_world(lat, -3.5, ex, ez, psi)
                    scale = 0.85 + ((int(s_travel * 13) + (1 if side_sign > 0 else 7)) % 5) * 0.10
                    self.trees.append({"xw": round(xw, 2), "zw": round(zw, 2), "scale": round(scale, 2)})

        # 4. Minimalist Streetlights spaced evenly along curbs
        if s_travel - self._last_lamp_s >= 22.0:
            self._last_lamp_s = s_travel
            for side_sign in (+1.0, -1.0):
                xw, zw = veh_to_world(side_sign * 7.6, 12.0, ex, ez, psi)
                yaw_l = psi if side_sign < 0 else _wrap_angle(psi + math.pi)
                self.streetlights.append({"xw": round(xw, 2), "zw": round(zw, 2), "yaw": round(yaw_l, 3)})

    def _extract_roadside_building(self, img_bgr: np.ndarray, side_sign: float, s_travel: float, ex: float, ez: float, psi: float) -> Optional[dict]:
        """
        Inspect the central roadside column of left_repeater or right_repeater:
        measure sky-to-structure horizon height & urban facade texture to place
        authentic 3D architectural building volumes on the Tesla FSD world map!
        """
        h, w = img_bgr.shape[:2]
        # Central band facing outward perpendicular to the street
        x0 = int(w * (0.42 if side_sign > 0 else 0.18))
        x1 = int(w * (0.82 if side_sign > 0 else 0.58))
        crop = img_bgr[20 : int(h * 0.62), x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # Sky pixels: bright, low texture gradient, typically blue or overcast light-gray
        gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        edge = (np.abs(gx) + np.abs(gy))
        is_sky = (hsv[:, :, 2] > 145) & (edge < 35) & ((hsv[:, :, 1] < 55) | ((hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 135)))

        # Find row where sky coverage drops below 45% (building skyline!)
        row_sky = is_sky.mean(axis=1)
        non_sky_rows = np.where(row_sky < 0.45)[0]
        if len(non_sky_rows) < 25:
            return None  # Open sky / highway / no tall roadside buildings!

        skyline_row = int(non_sky_rows[0]) + 20
        # Check building facade structural density (strong vertical/horizontal architectural lines)
        facade_band = edge[max(0, non_sky_rows[0]) : min(crop.shape[0], non_sky_rows[0] + 180), :]
        if facade_band.mean() < 16.0:
            return None  # Smooth hillside/open sky rather than urban buildings

        # Convert skyline pixel row -> airy architectural city-map building height (6m..18m)
        elev_px = max(40.0, 620.0 - skyline_row)
        bldg_h = float(np.clip(11.5 * math.tan(elev_px / 700.0), 5.5, 18.5))

        # Distinct architectural city blocks with generous setbacks & airy gaps between buildings
        seed_i = int(s_travel * 3) + (0 if side_sign > 0 else 5)
        depth = 8.5 + (seed_i % 4) * 2.0
        length = 7.5 + (seed_i % 3) * 1.8
        setback = 13.8 + (seed_i % 3) * 1.4
        lat_center = side_sign * (setback + depth * 0.5)
        xw, zw = veh_to_world(lat_center, -4.0, ex, ez, psi)
        return {
            "xw": round(xw, 2),
            "zw": round(zw, 2),
            "yaw": round(psi, 3),
            "w": round(depth, 2),
            "h": round(bldg_h, 2),
            "d": round(length, 2),
        }

    def _detect_roadside_tree(self, img_bgr: np.ndarray, side_sign: float) -> bool:
        """Detect roadside tree canopy/branches in side repeater cameras."""
        h, w = img_bgr.shape[:2]
        x0 = int(w * (0.25 if side_sign > 0 else 0.15))
        x1 = int(w * (0.85 if side_sign > 0 else 0.75))
        crop = img_bgr[40 : int(h * 0.52), x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Green/autumn foliage OR fine high-frequency bare winter branches against bright sky!
        foliage = ((hsv[:, :, 0] >= 22) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] > 42) & (hsv[:, :, 2] > 35)).mean()
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_16S)).mean()
        return (foliage > 0.06) or (lap > 18.0)

    def summarize_lanes(self) -> List[dict]:
        """
        Extract clean, consistent lane marking offsets (x in meters relative to ego center)
        from the accumulated BEV lane histograms.
        Returns list of {"offset_m": float, "color": "white"|"yellow", "style": "solid"|"dashed"}.
        """
        lanes: List[dict] = []
        if self.n_lane_obs < 1:
            return [
                {"offset_m": 1.85, "color": "yellow", "style": "solid"},
                {"offset_m": -1.85, "color": "white", "style": "dashed"},
                {"offset_m": -5.35, "color": "white", "style": "solid"},
                {"offset_m": 5.35, "color": "white", "style": "solid"},
            ]

        xs = np.linspace(8.0, -8.0, self.bev_w)
        # Smooth histograms
        k = np.ones(7) / 7.0
        yh = np.convolve(self.yellow_hist / self.n_lane_obs, k, mode="same")
        wh = np.convolve(self.white_hist / self.n_lane_obs, k, mode="same")

        # 1. Check for strong yellow centerline peak
        y_peak_idx = int(np.argmax(yh))
        y_offset = None
        if yh[y_peak_idx] > 8.0 and abs(xs[y_peak_idx]) < 5.5:
            y_offset = float(xs[y_peak_idx])
            lanes.append({"offset_m": round(y_offset, 2), "color": "yellow", "style": "solid"})

        # 2. Find local peaks in white lane histogram separated by at least 2.4m (48 px)
        wh_copy = wh.copy()
        if y_offset is not None:
            # Suppress white detections right on top of yellow line
            wh_copy[np.abs(xs - y_offset) < 1.2] = 0.0

        found_w = []
        for _ in range(4):
            idx = int(np.argmax(wh_copy))
            if wh_copy[idx] < 6.0:
                break
            off = float(xs[idx])
            if abs(off) < 7.2:
                found_w.append((off, float(wh_copy[idx])))
            wh_copy[max(0, idx - 46) : min(self.bev_w, idx + 47)] = 0.0

        # Style heuristic: innermost lane dividers are dashed, outer curb edges solid
        for off, strength in sorted(found_w, key=lambda t: abs(t[0])):
            style = "dashed" if abs(off) < 3.4 else "solid"
            lanes.append({"offset_m": round(off, 2), "color": "white", "style": style})

        # Ensure a complete, realistic multi-lane urban road grid even if one side was occluded by parked cars
        def has_near(target_x):
            return any(abs(ln["offset_m"] - target_x) < 1.45 for ln in lanes)

        # Standard 3.5m lane width completion
        if not has_near(1.85):
            lanes.append({"offset_m": 1.85, "color": "yellow" if y_offset is None else "white", "style": "solid" if y_offset is None else "dashed"})
        if not has_near(-1.85):
            lanes.append({"offset_m": -1.85, "color": "white", "style": "dashed"})
        if not has_near(5.35):
            lanes.append({"offset_m": 5.35, "color": "white", "style": "solid"})
        if not has_near(-5.35):
            lanes.append({"offset_m": -5.35, "color": "white", "style": "solid"})

        return sorted(lanes, key=lambda d: -d["offset_m"])


def build_fsd_world_scene(
    clip_path: str,
    calib_path: str,
    start_sec: float = 0.0,
    duration_sec: float = 24.0,
    detect_stride: int = 3,
    yolo_weights: str = "yolo11s.pt",
    cache_json: Optional[str] = None,
) -> dict:
    """
    Run full 4-camera perception, SEI ego-odometry, multi-object tracking,
    and world-map reconstruction, returning a self-contained FSD World Scene dict.
    """
    from ultralytics import YOLO

    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)

    clip = SynchronizedTeslaClip(clip_path)
    fps = clip.fps
    dt = 1.0 / fps
    wheelbase = float(calib["vehicle"].get("wheelbase", 2.88))
    steer_ratio = float(calib["vehicle"].get("steering_ratio", 14.5))

    f_start = max(0, int(round(start_sec * fps)))
    f_end = min(clip.total_frames, int(round((start_sec + duration_sec) * fps)))
    # Run perception slightly ahead & behind for zero-lag track warm-in and roadside map preview
    f_perc_start = max(0, f_start - int(2.0 * fps))
    f_perc_end = min(clip.total_frames, f_end + int(2.0 * fps))

    print(f"[FSD-Perception] Clip: {clip.event_meta.get('clip_name', '')} | frames {f_start}..{f_end} ({(f_end-f_start)/fps:.1f}s @ {fps:.1f}fps)")

    # 1. Integrate exact 36Hz SEI ego-vehicle world trajectory across perception span
    ego_poses: Dict[int, Tuple[float, float, float, float]] = {}  # fidx -> (ex, ez, psi, s_travel)
    ex, ez, psi, s_travel = 0.0, 0.0, 0.0, 0.0
    ego_telemetry_out = []

    for fidx in range(f_perc_start, f_perc_end):
        t_idx = min(fidx, len(clip.telemetry) - 1) if clip.telemetry else 0
        tel = clip.telemetry[t_idx] if clip.telemetry else TelemetryFrame(fidx, fidx * dt)
        ego_poses[fidx] = (ex, ez, psi, s_travel)
        if f_start <= fidx < f_end:
            ego_telemetry_out.append({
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
                "ap": int(tel.autopilot_state),
            })
        v = float(tel.speed_mps)
        if tel.gear == 2 and v > 0:
            v = -v
        ds = v * dt
        delta = -math.radians(float(tel.steering_deg) / steer_ratio)
        dpsi = ds * math.tan(delta) / wheelbase
        psi_mid = psi + 0.5 * dpsi
        ex += ds * math.sin(psi_mid)
        ez += ds * math.cos(psi_mid)
        psi = _wrap_angle(psi + dpsi)
        s_travel += abs(ds)

    # 2. Build continuous global road spine every ~1.5m (with smooth 65m forward & 35m rear extension!)
    spine_pts = []
    last_s = -999.0
    for fidx in range(f_perc_start, f_perc_end):
        px, pz, ppsi, ps = ego_poses[fidx]
        if ps - last_s >= 1.5 or not spine_pts:
            spine_pts.append((px, pz, ppsi, ps))
            last_s = ps

    # Extend backward 35m and forward 75m cleanly along start/end headings
    x0, z0, psi0, s0 = spine_pts[0]
    back_ext = [
        (x0 - d * math.sin(psi0), z0 - d * math.cos(psi0), psi0, s0 - d)
        for d in np.arange(36.0, 0.5, -2.0)
    ]
    x1, z1, psi1, s1 = spine_pts[-1]
    fwd_ext = [
        (x1 + d * math.sin(psi1), z1 + d * math.cos(psi1), psi1, s1 + d)
        for d in np.arange(2.0, 82.0, 2.0)
    ]
    full_spine = back_ext + spine_pts + fwd_ext

    # 3. Load YOLO11 model and run batched 4-camera perception every `detect_stride` frames
    print(f"[FSD-Perception] Loading {yolo_weights} for 4-cam 3D detection (stride={detect_stride})...")
    model = YOLO(yolo_weights)
    cam_order = ("front", "back", "left_repeater", "right_repeater")
    cam_prios = {"front": 0, "back": 1, "left_repeater": 2, "right_repeater": 2}
    cam_masks = {c: build_cam_mask(calib["cameras"][c], 1280, 960, feather_px=16.0) for c in cam_order}

    tracker = GlobalObjectTracker()
    mapper = RoadAndCityMapper(calib)

    clip.seek_frame(f_perc_start)
    t0 = time.time()
    n_ticks = 0
    total_ticks = (f_perc_end - f_perc_start + detect_stride - 1) // detect_stride

    for fidx in range(f_perc_start, f_perc_end, detect_stride):
        frs, _ = clip.read_at(fidx)
        if frs is None:
            break
        px, pz, ppsi, ps = ego_poses[fidx]
        ego_pose = (px, pz, ppsi)

        # Observe lanes, crosswalks, buildings, and trees on the world map
        mapper.observe(ps, ego_pose, frs)

        # Batched 4-camera YOLO inference
        batch_imgs = [frs[c] for c in cam_order]
        results = model.predict(
            batch_imgs,
            imgsz=640,
            conf=0.28,
            classes=list(COCO_TO_FSD.keys()),
            verbose=False,
        )

        tick_dets = []
        for cam_name, res in zip(cam_order, results):
            cam_cfg = calib["cameras"][cam_name]
            img_bgr = frs[cam_name]
            mask_f = cam_masks[cam_name]

            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()

                for box, cid, cf in zip(xyxy, clss, confs):
                    base_cls = COCO_TO_FSD.get(int(cid))
                    if base_cls is None:
                        continue
                    x1, y1, x2, y2 = box
                    # Ignore detections sitting inside masked ego-car mirror/hood/bumper
                    uc_i = int(np.clip(0.5 * (x1 + x2), 0, 1279))
                    vc_i = int(np.clip(0.75 * y2 + 0.25 * y1, 0, 959))
                    if mask_f[vc_i, uc_i] < 0.25:
                        continue

                    if base_cls == "car":
                        # Heuristic split: taller aspect ratio rear/front -> SUV, sleeker -> sedan
                        ar = (y2 - y1) / max(1.0, x2 - x1)
                        fsd_cls = "suv" if (ar > 0.84 and cam_name in ("front", "back")) else "sedan"
                    else:
                        fsd_cls = base_cls

                    loc = localize_detection_3d(cam_name, cam_cfg, (x1, y1, x2, y2), fsd_cls, 1280, 960)
                    if loc is None:
                        continue
                    xv, _, zv = loc
                    xw, zw = veh_to_world(xv, zv, px, pz, ppsi)

                    braking = False
                    if cam_name == "front" and fsd_cls in ("sedan", "suv", "truck", "bus") and 3.0 < zv < 35.0:
                        braking = detect_brake_lights(img_bgr, (x1, y1, x2, y2))

                    tl_col = "green"
                    if fsd_cls == "traffic_light":
                        tl_col = classify_traffic_light_color(img_bgr, (x1, y1, x2, y2))

                    tick_dets.append({
                        "cls": fsd_cls,
                        "xw": xw,
                        "zw": zw,
                        "conf": float(cf),
                        "cam_prio": cam_prios[cam_name],
                        "braking": braking,
                        "tl_color": tl_col,
                    })

            # Also add orange cones
            for (cxv, _, czv) in detect_orange_cones(img_bgr, cam_name, cam_cfg, mask_f):
                cxw, czw = veh_to_world(cxv, czv, px, pz, ppsi)
                tick_dets.append({
                    "cls": "cone",
                    "xw": cxw,
                    "zw": czw,
                    "conf": 0.7,
                    "cam_prio": cam_prios[cam_name],
                    "braking": False,
                    "tl_color": "green",
                })

        tracker.update(fidx, detect_stride * dt, ego_pose, tick_dets)
        n_ticks += 1
        if n_ticks % 40 == 0 or n_ticks == total_ticks:
            el = time.time() - t0
            print(f"  [Perception {n_ticks:3d}/{total_ticks}] {n_ticks/max(el,1e-3):.1f} ticks/s | active tracks={len(tracker.tracks)} | bldgs={len(mapper.buildings)} trees={len(mapper.trees)}")

    clip.close()

    smoothed_tracks = tracker.finalize_smoothed_tracks(f_start, f_end)
    lanes = mapper.summarize_lanes()

    # Deduplicate overlapping buildings/trees so city skyline looks clean and architectural
    def dedup_spatial(items, min_dist):
        kept = []
        for it in items:
            if all(math.hypot(it["xw"] - k["xw"], it["zw"] - k["zw"]) >= min_dist for k in kept):
                kept.append(it)
        return kept

    buildings = dedup_spatial(mapper.buildings, 13.5)
    trees = dedup_spatial(mapper.trees, 7.2)
    lamps = dedup_spatial(mapper.streetlights, 20.0)

    # Extend roadside buildings/trees slightly ahead along fwd_ext if street is urban
    if len(buildings) >= 3:
        avg_h = float(np.mean([b["h"] for b in buildings]))
        for d in np.arange(10.0, 72.0, 15.5):
            for side_sign in (+1.0, -1.0):
                bx, bz = veh_to_world(side_sign * 19.0, d, x1, z1, psi1)
                if all(math.hypot(bx - k["xw"], bz - k["zw"]) >= 13.5 for k in buildings):
                    buildings.append({
                        "xw": round(bx, 2), "zw": round(bz, 2), "yaw": round(psi1, 3),
                        "w": 9.5, "h": round(avg_h * (0.72 + 0.42 * ((int(d) % 3) / 2.0)), 2), "d": 8.5,
                    })
    if len(trees) >= 4:
        for d in np.arange(8.0, 60.0, 8.5):
            for side_sign in (+1.0, -1.0):
                tx, tz = veh_to_world(side_sign * 8.4, d, x1, z1, psi1)
                if all(math.hypot(tx - k["xw"], tz - k["zw"]) >= 6.0 for k in trees):
                    trees.append({"xw": round(tx, 2), "zw": round(tz, 2), "scale": 1.0})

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
        },
        "ego_frames": ego_telemetry_out,
        "road_spine": [[round(p[0], 3), round(p[1], 3), round(p[2], 4), round(p[3], 2)] for p in full_spine],
        "lanes": lanes,
        "crosswalks": mapper.crosswalks,
        "buildings": buildings,
        "trees": trees,
        "streetlights": lamps,
        "tracks": smoothed_tracks,
    }

    if cache_json:
        os.makedirs(os.path.dirname(os.path.abspath(cache_json)), exist_ok=True)
        with open(cache_json, "w", encoding="utf-8") as f:
            json.dump(scene, f, ensure_ascii=False, separators=(",", ":"))
        print(f"[FSD-Perception] Saved 3D World Scene -> {cache_json} ({os.path.getsize(cache_json)/1024:.1f} KB)")

    # Print summary breakdown
    cls_counts: Dict[str, int] = {}
    for tr in smoothed_tracks:
        cls_counts[tr["cls"]] = cls_counts.get(tr["cls"], 0) + 1
    print(f"[FSD-Perception] Summary: {len(smoothed_tracks)} smoothed 3D tracks {cls_counts} | lanes={len(lanes)} | bldgs={len(buildings)} | trees={len(trees)} | xwalks={len(mapper.crosswalks)}")
    return scene


if __name__ == "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_fsd_world_scene(
        clip_path=r"F:\TeslaCam\SavedClips\2026-12-13_16-08-15\2026-12-13_16-06-46",
        calib_path=os.path.join(_root, "config", "calibration.json"),
        start_sec=6.0,
        duration_sec=20.0,
        detect_stride=3,
        yolo_weights="yolo11s.pt",
        cache_json=os.path.join(_root, "output", "scene_jiaoda_east.json"),
    )
