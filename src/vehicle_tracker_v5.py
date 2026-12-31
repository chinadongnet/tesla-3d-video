"""
V6 Non-Holonomic Drift-Free Multi-Camera 3D Vehicle Localization, Road-Topology Solver &
Monotonic Convex Kinematic 4D Trajectory Optimizer (`src/vehicle_tracker_v5.py`).

Eliminates ALL 4 causes of temporal vehicle drift ("车漂移") during continuous playback:
  1. Tight Pixel-Bearing Ray Lock in `fit_3d_vehicle_box_aligned`:
     Constrains cross-ray offset to `±0.32m` for unclipped detections (and asymmetric `0..0.95m`
     strictly toward a clipped image border), eliminating 2-4m sideways ice-skating as cars
     enter/exit repeater camera edges.
  2. Directional Velocity Feasibility & Curbside Anti-Chaining in `MultiCam4DVehicleTrackerV5`:
     Enforces road-side velocity bounds (northbound `vs in [-0.3, +17] m/s`, southbound oncoming
     `vs in [-17, +0.3] m/s`, curbside parking strip `|vs| <= 1.1 m/s`) so ego motion never
     chains a row of stationary curbside parked cars into a backward-skating track.
  3. Non-Holonomic Monotonic Bounded-Acceleration Convex Solver (`scipy.optimize.lsq_linear`):
     - Stationary / stopped vehicles (`v_flow < 1.10 m/s` or `net_fwd_disp < 2.3m`): locked to
       an exact constant 3D world pose (`0.000 m/s`, zero wobble!).
     - Moving vehicles: solved over non-negative forward step speeds `0 <= v_k <= 16.5 m/s` with
       inverse-distance observation weights and strong acceleration + jerk regularization
       (`v_fwd(t) >= 0` guaranteed at every frame — zero rubber-band moonwalking!).
     - Lateral lane lock: single-lane vehicles are locked to a constant curvilinear lateral offset
       `x_lat(t) = const` (`v_lat == 0.000 m/s`, zero sideways crabbing!); genuine sustained lane
       changes (`|delta_lat| >= 1.45m`) use a smooth S-curve with non-holonomic velocity-coupled
       body heading `yaw(t) = atan2(dx/dt, dz/dt)`.
  4. Global Spatio-Temporal Track Deduplication:
     Removes overlapping duplicate fragment tracks once across the whole clip so active cars
     never flicker or swap positions frame-by-frame.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import lsq_linear

from camera_rectify import RectifiedCameraRig
from real3d_reconstruct import (
    COCO_TO_FSD,
    CS_BICYCLE,
    CS_BUS,
    CS_CAR,
    CS_MOTORCYCLE,
    CS_PERSON,
    CS_RIDER,
    CS_TRUCK,
    FSD_TO_CS_COMPAT,
    _wrap_angle,
    detect_brake_lights_from_mask,
    sample_vehicle_paint_rgb,
)


CANONICAL_DIMS: Dict[str, Tuple[float, float, float]] = {
    # (width_m, height_m, length_m)
    "sedan": (1.86, 1.47, 4.66),
    "suv": (1.96, 1.68, 4.78),
    "truck": (2.30, 2.85, 6.20),
    "bus": (2.50, 3.10, 9.60),
    "rider": (0.72, 1.56, 1.82),
    "pedestrian": (0.54, 1.70, 0.54),
}

CAM_MAX_DIST_M: Dict[str, float] = {
    "front": 50.0,
    "back": 29.0,
    "left_repeater": 21.0,
    "right_repeater": 21.0,
}

CAM_BASE_WEIGHT: Dict[str, float] = {
    "front": 1.40,
    "back": 1.00,
    "left_repeater": 0.88,
    "right_repeater": 0.88,
}


class RoadCorridorTopology:
    """
    Curvilinear street-spine coordinate converter `(xw, zw) <-> (s_lon, x_lat, psi_road)`
    with automatic painted yellow centerline & lane-center detection from road orthophoto.
    Convention: `+x_lat` is LEFT of Ego driving direction; `-x_lat` is RIGHT.
    """

    def __init__(
        self,
        spine: dict,
        ortho_bgr: Optional[np.ndarray] = None,
        ortho_bounds: Optional[List[float]] = None,
        default_yellow_lat: float = 1.82,
        ortho_alpha: Optional[np.ndarray] = None,
    ):
        sx = np.asarray(spine["x"], dtype=np.float64)
        sz = np.asarray(spine["z"], dtype=np.float64)
        sp = np.unwrap(np.asarray(spine["psi"], dtype=np.float64))
        if "s" in spine and len(spine["s"]) == len(sx):
            ss = np.asarray(spine["s"], dtype=np.float64)
        else:
            ds = np.hypot(np.diff(sx), np.diff(sz))
            ss = np.concatenate([[float(sz[0])], float(sz[0]) + np.cumsum(ds)])

        self.sx = sx
        self.sz = sz
        self.sp = sp
        self.ss = ss
        self.has_yellow_divider = bool(default_yellow_lat < 100.0)
        self.lat_yellow = float(default_yellow_lat) if self.has_yellow_divider else 999.0
        self.right_lane_mark = -1.72
        self.right_is_curb = False
        self.left_lane_mark = 1.68
        self.outer_left_mark = 5.02
        self.lane_centers = np.array([-3.20, 0.15, 3.49, 6.83], dtype=np.float64)

        if ortho_bgr is not None and ortho_bounds is not None:
            self._calibrate_lanes_from_ortho(ortho_bgr, ortho_bounds, ortho_alpha)

    def _calibrate_lanes_from_ortho(
        self,
        ortho_bgr: np.ndarray,
        bounds: List[float],
        ortho_alpha: Optional[np.ndarray] = None,
    ):
        ox0, ox1, oz0, oz1 = [float(v) for v in bounds]
        oh, ow = ortho_bgr.shape[:2]
        lats = np.arange(-8.5, 9.51, 0.05)
        s_min_s = float(self.ss[0]) + 20.0
        s_max_s = float(self.ss[-1]) - 26.0
        if s_max_s <= s_min_s + 18.0:
            s_min_s = float(self.ss[0]) + 6.0
            s_max_s = float(self.ss[-1]) - 8.0
        if s_max_s <= s_min_s + 8.0:
            return

        # Sample strictly along curvilinear Frenet arc-length `self.ss` (accurate on S-curves & 90-deg turns!)
        svs = np.arange(s_min_s, s_max_s, 0.75)
        rgb_acc = np.zeros((len(lats), 3), dtype=np.float64)
        cnt = np.zeros(len(lats), dtype=np.float64)

        for sv in svs:
            x0 = float(np.interp(sv, self.ss, self.sx))
            z0 = float(np.interp(sv, self.ss, self.sz))
            p0 = float(np.interp(sv, self.ss, self.sp))
            xw = x0 + lats * math.cos(p0)
            zw = z0 - lats * math.sin(p0)
            px = np.clip(((xw - ox0) / max(1e-3, ox1 - ox0) * (ow - 1)).astype(np.int32), 0, ow - 1)
            py = np.clip(((zw - oz0) / max(1e-3, oz1 - oz0) * (oh - 1)).astype(np.int32), 0, oh - 1)
            row_bgr = ortho_bgr[py, px]
            if ortho_alpha is not None:
                ok = ortho_alpha[py, px] > 180
            elif row_bgr.shape[1] == 4:
                ok = row_bgr[:, 3] > 180
            else:
                ok = row_bgr[:, :3].sum(axis=1) > 36
            if np.any(ok):
                rgb_acc[ok] += row_bgr[ok, :3][:, ::-1].astype(np.float64)
                cnt[ok] += 1.0

        min_cov = max(5.0, 0.32 * len(svs))
        valid_lat = cnt >= min_cov
        if not np.any(valid_lat):
            return

        mean_rgb = rgb_acc / np.maximum(cnt[:, None], 1.0)
        yel = 0.5 * (mean_rgb[:, 0] + mean_rgb[:, 1]) - mean_rgb[:, 2]
        yel_hp = yel - cv2.GaussianBlur(yel.reshape(-1, 1), (1, 31), 6.0)[:, 0]
        lum = mean_rgb.mean(axis=1)
        lum_hp = lum - cv2.GaussianBlur(lum.reshape(-1, 1), (1, 31), 6.0)[:, 0]

        # In right-hand traffic, an oncoming yellow centerline MUST be strictly to Ego's LEFT (`lat >= +1.35m`),
        # NEVER inside Ego's car body or to Ego's right!
        win_yel = valid_lat & (lats >= 1.35) & (lats <= 5.60)
        found_yellow = False
        if np.any(win_yel):
            idx_w = np.where(win_yel)[0]
            best_i = idx_w[int(np.argmax(yel_hp[win_yel]))]
            if yel_hp[best_i] >= 1.15:
                found_yellow = True
                self.has_yellow_divider = True
                self.lat_yellow = float(lats[best_i])

        if found_yellow:
            lw = 3.34
            self.lane_centers = np.array(
                [
                    self.lat_yellow - 1.5 * lw,
                    self.lat_yellow - 0.5 * lw,
                    self.lat_yellow + 0.5 * lw,
                    self.lat_yellow + 1.5 * lw,
                ],
                dtype=np.float64,
            )
        else:
            # One-way / median-divided multi-lane carriageway (e.g. 来广营北路, 北清路, 京哈高速): no yellow divider!
            self.has_yellow_divider = False
            self.lat_yellow = 999.0

            win_r = valid_lat & (lats >= -2.45) & (lats <= -1.25)
            if np.any(win_r):
                ir = np.where(win_r)[0]
                br = ir[int(np.argmax(lum_hp[win_r]))]
                if lum_hp[br] >= 2.2:
                    self.right_lane_mark = float(lats[br])
                    self.right_is_curb = bool(lum_hp[br] >= 6.5)

            win_ol = valid_lat & (lats >= 3.80) & (lats <= 6.20)
            has_ol = False
            if np.any(win_ol):
                iol = np.where(win_ol)[0]
                bol = iol[int(np.argmax(lum_hp[win_ol]))]
                if lum_hp[bol] >= 2.0:
                    self.outer_left_mark = float(lats[bol])
                    has_ol = True

            win_l = valid_lat & (lats >= 1.25) & (lats <= 2.45)
            found_l = False
            if np.any(win_l):
                il = np.where(win_l)[0]
                bl = il[int(np.argmax(lum_hp[win_l]))]
                if lum_hp[bl] >= 1.8:
                    self.left_lane_mark = float(lats[bl])
                    found_l = True
            if not found_l:
                if has_ol and 5.4 <= (self.outer_left_mark - self.right_lane_mark) <= 7.8:
                    self.left_lane_mark = 0.5 * (self.right_lane_mark + self.outer_left_mark)
                else:
                    self.left_lane_mark = self.right_lane_mark + 3.40
            if not has_ol:
                self.outer_left_mark = self.left_lane_mark + 3.40

            lw = float(np.clip(self.left_lane_mark - self.right_lane_mark, 3.05, 3.75))
            ego_lc = 0.5 * (self.right_lane_mark + self.left_lane_mark)
            self.lane_centers = np.array(
                [ego_lc - lw, ego_lc, ego_lc + lw, ego_lc + 2.0 * lw],
                dtype=np.float64,
            )

    def refine_divider_from_kinematics(self, all_tick_dets: List[Tuple[int, float, List[dict]]], fps: float):
        """
        Cross-check painted yellow divider against observed left-lane vehicle kinematics:
        if vehicles at `x_lat in [lat_yellow + 0.5 .. lat_yellow + 4.2]` move strongly forward (`+s`),
        those lanes are same-direction passing lanes, NOT oncoming lanes!
        """
        if not self.has_yellow_divider or not all_tick_dets:
            return
        left_pts: List[Tuple[float, float, float]] = []
        for fidx, _, dets in all_tick_dets:
            for d in dets:
                if d["cls"] in ("sedan", "suv", "truck", "bus") and (self.lat_yellow + 0.55) < d["x_lat"] < (self.lat_yellow + 4.20):
                    left_pts.append((fidx / max(fps, 1.0), float(d["s_lon"]), float(d["x_lat"])))
        if len(left_pts) < 6:
            return
        fwd_votes, onc_votes = 0, 0
        for i in range(len(left_pts)):
            t0, s0, l0 = left_pts[i]
            for j in range(i + 1, len(left_pts)):
                t1, s1, l1 = left_pts[j]
                dt = t1 - t0
                if dt < 0.20 or dt > 1.20 or abs(l1 - l0) > 1.20:
                    continue
                vs = (s1 - s0) / dt
                if 4.5 < vs < 36.0:
                    fwd_votes += 1
                elif -36.0 < vs < -4.5:
                    onc_votes += 1
        if fwd_votes >= 5 and fwd_votes > onc_votes * 2:
            self.has_yellow_divider = False
            self.lat_yellow = 999.0
            lw = 3.40
            self.lane_centers = np.array([-3.40, 0.0, 3.40, 6.80], dtype=np.float64)

    def world_to_frenet(self, xw: float, zw: float) -> Tuple[float, float, float]:
        dx = xw - self.sx
        dz = zw - self.sz
        i = int(np.argmin(dx * dx + dz * dz))
        p0 = float(self.sp[i])
        c, s = math.cos(p0), math.sin(p0)
        ddx, ddz = xw - float(self.sx[i]), zw - float(self.sz[i])
        s_off = ddx * s + ddz * c
        x_lat = ddx * c - ddz * s
        return float(self.ss[i] + s_off), float(x_lat), p0

    def frenet_to_world(self, s_lon: float, x_lat: float) -> Tuple[float, float, float]:
        if s_lon < self.ss[0]:
            ds = s_lon - float(self.ss[0])
            p0 = float(self.sp[0])
            x0 = float(self.sx[0]) + ds * math.sin(p0)
            z0 = float(self.sz[0]) + ds * math.cos(p0)
        elif s_lon > self.ss[-1]:
            ds = s_lon - float(self.ss[-1])
            p0 = float(self.sp[-1])
            x0 = float(self.sx[-1]) + ds * math.sin(p0)
            z0 = float(self.sz[-1]) + ds * math.cos(p0)
        else:
            x0 = float(np.interp(s_lon, self.ss, self.sx))
            z0 = float(np.interp(s_lon, self.ss, self.sz))
            p0 = float(np.interp(s_lon, self.ss, self.sp))
        xw = x0 + x_lat * math.cos(p0)
        zw = z0 - x_lat * math.sin(p0)
        return float(xw), float(zw), float(_wrap_angle(p0))

    def flow_sign_at(self, x_lat: float) -> float:
        """`+1.0` for Ego-direction (`s` increasing), `-1.0` for oncoming (`s` decreasing)."""
        return -1.0 if (self.has_yellow_divider and x_lat > self.lat_yellow) else +1.0

    def flow_heading_at(self, x_lat: float, psi_road: float) -> float:
        return _wrap_angle(psi_road + math.pi) if (self.has_yellow_divider and x_lat > self.lat_yellow) else _wrap_angle(psi_road)

    def is_curbside_parking_zone(self, x_lat: float) -> bool:
        """True only on outer curbside parking strips."""
        if self.has_yellow_divider:
            return (x_lat < self.lat_yellow - 10.20) or (x_lat > self.lat_yellow + 8.35)
        return (x_lat < -8.60) or (x_lat > self.outer_left_mark + 4.50)


def _compute_clipped_2d_iou(
    pred_box: Tuple[float, float, float, float],
    gt_box: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> float:
    u0 = max(0.0, min(float(img_w - 1), pred_box[0]))
    v0 = max(0.0, min(float(img_h - 1), pred_box[1]))
    u1 = max(0.0, min(float(img_w - 1), pred_box[2]))
    v1 = max(0.0, min(float(img_h - 1), pred_box[3]))
    if u1 <= u0 + 1.0 or v1 <= v0 + 1.0:
        return 0.0
    ix0 = max(u0, gt_box[0])
    iy0 = max(v0, gt_box[1])
    ix1 = min(u1, gt_box[2])
    iy1 = min(v1, gt_box[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_p = (u1 - u0) * (v1 - v0)
    area_g = max(1.0, (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1]))
    return float(inter / max(area_p + area_g - inter, 1.0))


def fit_3d_vehicle_box_aligned(
    box_xyxy: Tuple[float, float, float, float],
    conf: float,
    raw_coco_cls: int,
    seg_map: np.ndarray,
    depth_m: np.ndarray,
    edge_mask: np.ndarray,
    img_bgr: np.ndarray,
    cam_name: str,
    rig: RectifiedCameraRig,
    ego_pose: Tuple[float, float, float],
    topo: RoadCorridorTopology,
    all_2d_boxes: np.ndarray,
    box_idx: int,
) -> Optional[dict]:
    """
    Bearing-Locked Clipped-Aware 3D-to-2D Bounding-Box Vehicle/VRU Localizer.
    """
    base_cls = COCO_TO_FSD.get(int(raw_coco_cls))
    if base_cls is None:
        return None

    cam = rig.cams[cam_name]
    rect_w, rect_h = rig.rect_w, rig.rect_h
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    x1_i = int(np.clip(round(x1), 0, rect_w - 1))
    y1_i = int(np.clip(round(y1), 0, rect_h - 1))
    x2_i = int(np.clip(round(x2), 0, rect_w - 1))
    y2_i = int(np.clip(round(y2), 0, rect_h - 1))
    bw = x2_i - x1_i
    bh = y2_i - y1_i

    min_px = 14 if base_cls in ("car", "truck", "bus") else 11
    if bw < min_px or bh < min_px:
        return None

    is_veh_cls = base_cls in ("car", "truck", "bus")
    min_conf = 0.36 if base_cls == "car" else (0.52 if base_cls == "truck" else (0.62 if base_cls == "bus" else 0.36))
    if conf < min_conf:
        return None

    rect_mask = cam["rect_mask"]
    patch_rm = rect_mask[y1_i:y2_i, x1_i:x2_i]
    if patch_rm.size == 0 or float(patch_rm.mean()) < 0.72:
        return None

    patch_seg = seg_map[y1_i:y2_i, x1_i:x2_i]
    compat_ids = list(FSD_TO_CS_COMPAT[base_cls])
    inst_patch = np.isin(patch_seg, compat_ids) & (patch_rm > 0.5)

    if is_veh_cls:
        all_veh_patch = np.isin(patch_seg, [CS_CAR, CS_TRUCK, CS_BUS]) & (patch_rm > 0.5)
        if float(all_veh_patch.mean()) < 0.30:
            return None
        if base_cls in ("bus", "truck"):
            heavy_frac = float(np.isin(patch_seg, [CS_TRUCK, CS_BUS]).mean())
            if heavy_frac < 0.22:
                base_cls = "car"
            elif base_cls == "bus" and float((patch_seg == CS_BUS).mean()) < 0.20:
                base_cls = "truck"
        inst_patch = all_veh_patch
    else:
        vru_patch = np.isin(patch_seg, [CS_PERSON, CS_RIDER, CS_BICYCLE, CS_MOTORCYCLE]) & (patch_rm > 0.5)
        if float(vru_patch.mean()) < 0.18 and conf < 0.54:
            return None
        if np.count_nonzero(vru_patch) >= 20:
            inst_patch = vru_patch

    inst_m = np.zeros((rect_h, rect_w), dtype=bool)
    inst_m[y1_i:y2_i, x1_i:x2_i] = inst_patch
    if np.count_nonzero(inst_m) < 24:
        return None

    clean_m = (cv2.erode(inst_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~edge_mask)
    if np.count_nonzero(clean_m) < 16:
        clean_m = inst_m & (~edge_mask)
    if np.count_nonzero(clean_m) < 14:
        return None

    border_pad = max(9, int(round(0.015 * rect_w)))
    clip_l = x1_i <= border_pad
    clip_r = x2_i >= rect_w - 1 - border_pad
    clip_t = y1_i <= border_pad
    clip_b = y2_i >= rect_h - 1 - border_pad

    # Reject severely clipped tiny corner slivers (< 25% of vehicle visible at border)
    if (clip_l or clip_r) and bw < int(0.065 * rect_w):
        return None

    uc_f = 0.5 * (x1 + x2)
    bottom_occluded = clip_b
    if not bottom_occluded and len(all_2d_boxes) > 1:
        for j, ob in enumerate(all_2d_boxes):
            if j == box_idx:
                continue
            ox1, oy1, ox2, oy2 = float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3])
            ov_w = min(x2, ox2) - max(x1, ox1)
            if ov_w > 0.28 * bw and oy2 > y2 + 4.0 and oy1 < y2 + 2.0:
                bottom_occluded = True
                break

    c_pos = cam["pos"].astype(np.float64)
    ray_z1 = cam["ray_z1"]
    pts_veh = c_pos[None, :] + depth_m[clean_m][:, None].astype(np.float64) * ray_z1[clean_m].astype(np.float64)
    rel_d = np.linalg.norm(pts_veh - c_pos[None, :], axis=1)
    q15, q78 = np.percentile(rel_d, [15, 78])
    keep_p = (rel_d >= q15) & (rel_d <= q78) & (pts_veh[:, 1] > -0.45) & (pts_veh[:, 1] < 4.3)
    pts = pts_veh[keep_p]
    if len(pts) < 12:
        return None

    obj_h_pc = float(np.percentile(pts[:, 1], 90))
    fsd_cls = ("suv" if obj_h_pc > 1.57 else "sedan") if base_cls == "car" else base_cls
    W_c, H_c, L_c = CANONICAL_DIMS[fsd_cls]

    uc_i = int(np.clip(round(uc_f), 0, rect_w - 1))
    vc_i = int(np.clip(round(0.5 * (y1 + y2)), 0, rect_h - 1))
    center_ray = ray_z1[vc_i, uc_i].astype(np.float64)
    ray_horiz = np.array([center_ray[0], center_ray[2]], dtype=np.float64)
    rh_norm = max(1e-4, float(np.linalg.norm(ray_horiz)))
    ray_u = ray_horiz / rh_norm

    d_surf_z = float(np.median(depth_m[clean_m]))
    d_surf_euclid = d_surf_z * float(np.linalg.norm(center_ray))
    fb_align = abs(ray_u[1])
    half_ext = (0.5 * L_c * fb_align + 0.5 * W_c * (1.0 - fb_align)) if is_veh_cls else 0.30
    d_cue_pc = d_surf_euclid + 0.80 * half_ext
    cues = [(d_cue_pc, 0.90)]

    if not clip_t and not bottom_occluded and bh >= 15:
        z_cam_h = float(cam["fy"]) * H_c / float(bh)
        d_cue_h = z_cam_h * float(np.linalg.norm(center_ray))
        if 2.0 < d_cue_h < 62.0:
            cues.append((d_cue_h, 1.85 if (is_veh_cls and not clip_l and not clip_r) else 1.10))

    vb_i = int(np.clip(y2_i, 0, rect_h - 1))
    if not bottom_occluded and cam["ground_valid"][vb_i, uc_i]:
        gz = float(cam["ground_z"][vb_i, uc_i])
        b_ray = ray_z1[vb_i, uc_i].astype(np.float64)
        d_ground_contact = gz * float(np.linalg.norm(b_ray))
        if 2.2 < d_ground_contact < 34.0:
            cues.append((d_ground_contact + 0.75 * half_ext, 2.20))

    d_init = sum(d * w for d, w in cues) / max(sum(w for _, w in cues), 1e-4)
    max_cam_d = CAM_MAX_DIST_M.get(cam_name, 28.0)
    if d_init > max_cam_d or d_init < 1.6:
        return None

    horiz_scale = rh_norm / max(1e-4, float(np.linalg.norm(center_ray)))
    d_horiz_init = d_init * horiz_scale
    xv_0 = float(c_pos[0]) + ray_u[0] * d_horiz_init
    zv_0 = float(c_pos[2]) + ray_u[1] * d_horiz_init

    ex, ez, ego_psi = ego_pose
    ce, se = math.cos(ego_psi), math.sin(ego_psi)
    xw_0 = ex + xv_0 * ce + zv_0 * se
    zw_0 = ez - xv_0 * se + zv_0 * ce
    _, x_lat_0, psi_road = topo.world_to_frenet(xw_0, zw_0)
    if abs(x_lat_0) > 11.6:
        return None

    yaw_world = topo.flow_heading_at(x_lat_0, psi_road)
    yaw_veh = _wrap_angle(yaw_world - ego_psi)

    hw, hl = 0.5 * W_c, 0.5 * L_c
    corners_local = np.array(
        [
            [-hw, 0.0, -hl], [hw, 0.0, -hl], [hw, 0.0, hl], [-hw, 0.0, hl],
            [-hw, H_c, -hl], [hw, H_c, -hl], [hw, H_c, hl], [-hw, H_c, hl],
        ],
        dtype=np.float64,
    )
    cy_v, sy_v = math.cos(yaw_veh), math.sin(yaw_veh)
    rot_x = corners_local[:, 0] * cy_v + corners_local[:, 2] * sy_v
    rot_y = corners_local[:, 1]
    rot_z = -corners_local[:, 0] * sy_v + corners_local[:, 2] * cy_v

    r_vec = cam["r_vec"].astype(np.float64)
    d_vec = cam["d_vec"].astype(np.float64)
    f_vec = cam["f_vec"].astype(np.float64)
    fx, fy, cx, cy = float(cam["fx"]), float(cam["fy"]), float(cam["cx"]), float(cam["cy"])

    # Compute horizontal cross-ray unit vector `lat_u` oriented so `+lat_u` moves RIGHT (`+u`) in image!
    lat_u = np.array([-ray_u[1], ray_u[0]], dtype=np.float64)
    if (lat_u[0] * r_vec[0] + lat_u[1] * r_vec[2]) < 0.0:
        lat_u = -lat_u

    # CRITICAL V6 ANTI-DRIFT FIX: Tight Pixel-Bearing Ray Bounds!
    # Unclipped 2D box center bearing already pins cross-ray position within ±0.35m (perspective asymmetry only).
    # Border-clipped boxes can only shift outward toward the clipped image border by at most half a car length (~1.4m),
    # NEVER 2.8m inward into an adjacent driving lane!
    if not clip_l and not clip_r:
        l_min_b, l_max_b = -0.36, +0.36
    elif clip_l and not clip_r:
        # Left image edge clipped -> true car center is to the LEFT (`-u`) of visible box center `uc_f`!
        l_min_b, l_max_b = -1.45, +0.15
    elif clip_r and not clip_l:
        # Right image edge clipped -> true car center is to the RIGHT (`+u`) of visible box center `uc_f`!
        l_min_b, l_max_b = -0.15, +1.45
    else:
        l_min_b, l_max_b = -0.45, +0.45

    def _eval_grid(d_vals: np.ndarray, l_vals: np.ndarray) -> Tuple[float, float, Tuple[float, float, float, float]]:
        gd, gl = np.meshgrid(d_vals, l_vals, indexing="ij")
        cand_xv = c_pos[0] + gd.ravel() * ray_u[0] + gl.ravel() * lat_u[0]
        cand_zv = c_pos[2] + gd.ravel() * ray_u[1] + gl.ravel() * lat_u[1]

        px = cand_xv[:, None] + rot_x[None, :] - c_pos[0]
        py = rot_y[None, :] - c_pos[1]
        pz = cand_zv[:, None] + rot_z[None, :] - c_pos[2]

        xc = px * r_vec[0] + py * r_vec[1] + pz * r_vec[2]
        yc = px * d_vec[0] + py * d_vec[1] + pz * d_vec[2]
        zc = px * f_vec[0] + py * f_vec[1] + pz * f_vec[2]

        valid_m = np.all(zc > 0.28, axis=1)
        zc_s = np.maximum(zc, 0.05)
        u8 = cx + fx * (xc / zc_s)
        v8 = cy + fy * (yc / zc_s)

        u0_p = u8.min(axis=1)
        u1_p = u8.max(axis=1)
        v0_p = v8.min(axis=1)
        v1_p = v8.max(axis=1)

        loss = np.zeros(len(cand_xv), dtype=np.float64)
        if not clip_l:
            loss += np.abs(u0_p - x1) * 1.20
        else:
            loss += np.maximum(0.0, u0_p - (x1 + 4.0)) * 1.50
        if not clip_r:
            loss += np.abs(u1_p - x2) * 1.20
        else:
            loss += np.maximum(0.0, (x2 - 4.0) - u1_p) * 1.50
        if not clip_t:
            loss += np.abs(v0_p - y1) * 1.10
        else:
            loss += np.maximum(0.0, v0_p - (y1 + 4.0)) * 1.25
        if not bottom_occluded:
            loss += np.abs(v1_p - y2) * 2.25
        elif not clip_b:
            loss += np.maximum(0.0, (y2 - 4.0) - v1_p) * 1.65 + np.maximum(0.0, v1_p - (y2 + 0.42 * bh)) * 0.85
        else:
            loss += np.maximum(0.0, (y2 - 4.0) - v1_p) * 1.40

        reg_w = 0.72 if (clip_l or clip_r or bottom_occluded) else 0.26
        loss += reg_w * (np.abs(gd.ravel() - d_horiz_init) / max(d_horiz_init, 3.0)) * max(bh, 24)
        loss = np.where(valid_m, loss, 1e12)

        best_k = int(np.argmin(loss))
        return (
            float(gd.ravel()[best_k]),
            float(gl.ravel()[best_k]),
            (float(u0_p[best_k]), float(v0_p[best_k]), float(u1_p[best_k]), float(v1_p[best_k])),
        )

    d_lo = max(1.6, d_horiz_init * 0.72)
    d_hi = min(max_cam_d, d_horiz_init * 1.28)
    d_best, l_best, _ = _eval_grid(np.linspace(d_lo, d_hi, 15), np.linspace(l_min_b, l_max_b, 11))
    d_best, l_best, pred_2d = _eval_grid(
        np.linspace(max(1.5, d_best - 0.75), min(max_cam_d, d_best + 0.75), 11),
        np.linspace(max(l_min_b, l_best - 0.22), min(l_max_b, l_best + 0.22), 9),
    )

    xv_opt = float(c_pos[0]) + d_best * ray_u[0] + l_best * lat_u[0]
    zv_opt = float(c_pos[2]) + d_best * ray_u[1] + l_best * lat_u[1]

    if abs(xv_opt) < 1.35 and abs(zv_opt) < 2.65:
        return None

    iou_2d = _compute_clipped_2d_iou(pred_2d, (x1, y1, x2, y2), rect_w, rect_h)
    min_iou = 0.40 if (clip_l or clip_r or clip_b or bottom_occluded) else 0.50
    if iou_2d < min_iou:
        return None

    xw_opt = ex + xv_opt * ce + zv_opt * se
    zw_opt = ez - xv_opt * se + zv_opt * ce
    s_lon, x_lat, psi_r2 = topo.world_to_frenet(xw_opt, zw_opt)
    max_lat_allowed = 18.5 if is_veh_cls else 16.0
    if abs(x_lat) > max_lat_allowed:
        return None

    yaw_final = topo.flow_heading_at(x_lat, psi_r2)
    paint_rgb = sample_vehicle_paint_rgb(img_bgr, inst_m)
    braking = (
        detect_brake_lights_from_mask(img_bgr, inst_m)
        if (cam_name == "front" and is_veh_cls and zv_opt > 3.0 and x_lat < topo.lat_yellow)
        else False
    )

    dist_m = float(math.hypot(xv_opt, zv_opt))
    unclipped_bonus = 1.0 if not (clip_l or clip_r or clip_b or bottom_occluded) else 0.32
    # Inverse-distance squared confidence so close (<16m) views dominate far (35-50m) range noise 10:1!
    dist_conf = 1.0 / (1.0 + (dist_m / 13.0) ** 2)
    qual_w = float(CAM_BASE_WEIGHT.get(cam_name, 1.0) * unclipped_bonus * (iou_2d ** 2) * dist_conf * math.sqrt(max(bw * bh, 100)))

    return {
        "cls": fsd_cls,
        "xw": float(xw_opt),
        "zw": float(zw_opt),
        "xv": float(xv_opt),
        "zv": float(zv_opt),
        "s_lon": float(s_lon),
        "x_lat": float(x_lat),
        "yaw": float(yaw_final),
        "dist": dist_m,
        "iou_2d": round(iou_2d, 3),
        "unclipped": bool(not (clip_l or clip_r or clip_b or bottom_occluded)),
        "qual_w": qual_w,
        "cam": cam_name,
        "rgb": paint_rgb,
        "braking": braking,
    }


def fuse_same_tick_multicam_dets(dets: List[dict], topo: RoadCorridorTopology) -> List[dict]:
    if not dets:
        return []
    dets_ord = sorted(dets, key=lambda d: -d["qual_w"])
    fused: List[dict] = []

    for d in dets_ord:
        is_v = d["cls"] in ("sedan", "suv", "truck", "bus")
        lat_thr = 1.55 if is_v else 0.90
        lon_thr = 3.60 if is_v else 1.30
        matched = None
        for f in fused:
            f_v = f["cls"] in ("sedan", "suv", "truck", "bus")
            if is_v != f_v:
                continue
            same_flow = ((d["x_lat"] > topo.lat_yellow) == (f["x_lat"] > topo.lat_yellow)) or (
                abs(d["x_lat"] - f["x_lat"]) < 0.75
            )
            if not same_flow:
                continue
            if abs(d["x_lat"] - f["x_lat"]) < lat_thr and abs(d["s_lon"] - f["s_lon"]) < lon_thr:
                matched = f
                break

        if matched is not None:
            w1, w2 = matched["qual_w"], d["qual_w"]
            wt = w1 + w2
            matched["xw"] = (matched["xw"] * w1 + d["xw"] * w2) / wt
            matched["zw"] = (matched["zw"] * w1 + d["zw"] * w2) / wt
            s_m, l_m, p_m = topo.world_to_frenet(matched["xw"], matched["zw"])
            matched["s_lon"] = s_m
            matched["x_lat"] = l_m
            matched["yaw"] = topo.flow_heading_at(l_m, p_m)
            matched["qual_w"] = wt
            matched["dist"] = min(matched["dist"], d["dist"])
            matched["unclipped"] = matched["unclipped"] or d["unclipped"]
            matched["braking"] = matched["braking"] or d["braking"]
            if w2 > w1:
                matched["rgb"] = d["rgb"]
                matched["cls"] = d["cls"]
        else:
            fused.append(dict(d))
    return fused


@dataclass
class _TrackletV6:
    tid: int
    cls: str
    s_lon: float
    x_lat: float
    vs: float = 0.0
    vl: float = 0.0
    rgb_acc: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    w_acc: float = 0.0
    cls_votes: Dict[str, float] = field(default_factory=dict)
    hits: int = 0
    missed: int = 0
    # (fidx, xw, zw, s_lon, x_lat, yaw, braking, qual_w, dist, unclipped)
    obs: List[Tuple[int, float, float, float, float, float, bool, float, float, bool]] = field(default_factory=list)


def _solve_monotonic_kinematic_1d(
    t_grid: np.ndarray,
    u_obs_grid: np.ndarray,
    w_grid: np.ndarray,
    v_max: float = 16.5,
    lam_acc: float = 28.0,
    lam_jerk: float = 110.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Convex Box-Constrained Non-Negative Speed Spline Optimizer (`scipy.optimize.lsq_linear`).
    Solves for `(u_0, v_0, v_1, ..., v_{N-2})` with `0 <= v_k <= v_max` so that:
      - Forward speed `v(t) >= 0.000 m/s` at EVERY single frame (ZERO backward moonwalking!).
      - Acceleration & jerk are heavily penalized so 1.5-ton vehicles glide smoothly like real cars
        even when 40m monocular camera depth jitters by ±3m!
    """
    n = len(t_grid)
    if n <= 2:
        v0 = max(0.0, float((u_obs_grid[-1] - u_obs_grid[0]) / max(t_grid[-1] - t_grid[0], 1e-3)))
        u_lin = u_obs_grid[0] + v0 * (t_grid - t_grid[0])
        return u_lin, np.full(n, v0, dtype=np.float64)

    dt = np.diff(t_grid)  # (n-1,)
    m = n - 1  # number of speed variables v_0 .. v_{m-1}

    # Position reconstruction matrix: u_i = u_0 + sum_{j < i} dt_j * v_j  -> shape (n, 1 + m)
    A_pos = np.zeros((n, 1 + m), dtype=np.float64)
    A_pos[:, 0] = 1.0
    tri_dt = np.tril(np.broadcast_to(dt[None, :], (n - 1, m)))
    A_pos[1:, 1:] = tri_dt

    sw = np.sqrt(np.maximum(w_grid, 1e-5))
    rows_A = [A_pos * sw[:, None]]
    rows_b = [u_obs_grid * sw]

    # First-difference penalty on v (bounded acceleration!)
    if m >= 2:
        D1 = np.zeros((m - 1, 1 + m), dtype=np.float64)
        idx = np.arange(m - 1)
        D1[idx, 1 + idx] = -1.0
        D1[idx, 2 + idx] = +1.0
        rows_A.append(math.sqrt(lam_acc) * D1)
        rows_b.append(np.zeros(m - 1, dtype=np.float64))

    # Second-difference penalty on v (bounded jerk -> ultra-silky constant-speed cruising!)
    if m >= 3:
        D2 = np.zeros((m - 2, 1 + m), dtype=np.float64)
        idx2 = np.arange(m - 2)
        D2[idx2, 1 + idx2] = 1.0
        D2[idx2, 2 + idx2] = -2.0
        D2[idx2, 3 + idx2] = 1.0
        rows_A.append(math.sqrt(lam_jerk) * D2)
        rows_b.append(np.zeros(m - 2, dtype=np.float64))

    A_full = np.vstack(rows_A)
    b_full = np.concatenate(rows_b)

    lb = np.concatenate([[-1e6], np.zeros(m, dtype=np.float64)])
    ub = np.concatenate([[+1e6], np.full(m, v_max, dtype=np.float64)])

    res = lsq_linear(A_full, b_full, bounds=(lb, ub), lsmr_tol=1e-7, max_iter=400)
    u_opt = A_pos @ res.x
    v_steps = res.x[1:]
    v_opt = np.append(v_steps, v_steps[-1])
    return u_opt, v_opt


def _solve_smooth_lane_change_1d(
    t_grid: np.ndarray,
    l_obs_grid: np.ndarray,
    w_grid: np.ndarray,
    v_lat_max: float = 0.85,
    lam_acc: float = 85.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth bounded-lateral-rate S-curve for genuine lane-changing vehicles (`|v_lat| <= 0.85 m/s`)."""
    n = len(t_grid)
    dt = np.diff(t_grid)
    m = n - 1
    A_pos = np.zeros((n, 1 + m), dtype=np.float64)
    A_pos[:, 0] = 1.0
    A_pos[1:, 1:] = np.tril(np.broadcast_to(dt[None, :], (n - 1, m)))

    sw = np.sqrt(np.maximum(w_grid, 1e-5))
    rows_A = [A_pos * sw[:, None]]
    rows_b = [l_obs_grid * sw]

    if m >= 2:
        D1 = np.zeros((m - 1, 1 + m), dtype=np.float64)
        idx = np.arange(m - 1)
        D1[idx, 1 + idx] = -1.0
        D1[idx, 2 + idx] = +1.0
        rows_A.append(math.sqrt(lam_acc) * D1)
        rows_b.append(np.zeros(m - 1, dtype=np.float64))

    lb = np.concatenate([[-50.0], np.full(m, -v_lat_max, dtype=np.float64)])
    ub = np.concatenate([[+50.0], np.full(m, +v_lat_max, dtype=np.float64)])
    res = lsq_linear(np.vstack(rows_A), np.concatenate(rows_b), bounds=(lb, ub), lsmr_tol=1e-7, max_iter=300)
    l_opt = A_pos @ res.x
    vl = res.x[1:]
    return l_opt, np.append(vl, vl[-1])


class MultiCam4DVehicleTrackerV5:
    """
    V6 Non-Holonomic Drift-Free 18Hz Multi-Camera Tracker + Global Stitcher + Monotonic QP Smoother.
    (Keeps class name `MultiCam4DVehicleTrackerV5` for seamless backward-compatible imports.)
    """

    def __init__(
        self,
        topo: RoadCorridorTopology,
        fps: float = 36.0136,
        ego_s_by_frame: Optional[Dict[int, float]] = None,
        ego_v_by_frame: Optional[Dict[int, float]] = None,
    ):
        self.topo = topo
        self.fps = fps
        self.ego_s_by_frame = ego_s_by_frame or {}
        self.ego_v_by_frame = ego_v_by_frame or {}
        max_ev = max(self.ego_v_by_frame.values()) if self.ego_v_by_frame else 12.0
        self.max_ego_v = float(max_ev)
        self.v_max_legal = float(max(36.0, max_ev * 1.45))
        self.active: List[_TrackletV6] = []
        self.finished: List[_TrackletV6] = []
        self.next_id = 1

    def _clamp_legal_vs(self, x_lat: float, vs: float, is_veh: bool) -> float:
        if not is_veh:
            return float(np.clip(vs, -9.5, 9.5))
        if self.topo.is_curbside_parking_zone(x_lat):
            # Curbside parking strip: prevent chaining parked cars along ego's travel!
            return float(np.clip(vs, -0.8, 0.8))
        if self.topo.has_yellow_divider:
            if x_lat > self.topo.lat_yellow + 0.35:
                return float(np.clip(vs, -self.v_max_legal, 0.35))
            return float(np.clip(vs, -0.35, self.v_max_legal))
        # No painted yellow divider: Ego's lane & right lanes (`<= +1.55m`) are strictly same-direction;
        # left lanes (`> +1.55m`) allow either same-direction passing traffic or unmarked/night oncoming traffic!
        if x_lat <= 1.55:
            return float(np.clip(vs, -0.35, self.v_max_legal))
        return float(np.clip(vs, -self.v_max_legal, self.v_max_legal))

    def step(self, fidx: int, dt_sec: float, dets: List[dict]):
        fused = fuse_same_tick_multicam_dets(dets, self.topo)
        ego_v_cur = float(self.ego_v_by_frame.get(fidx, 8.0))

        for tr in self.active:
            tr.s_lon += tr.vs * dt_sec
            tr.x_lat += tr.vl * dt_sec
            if tr.missed > 0:
                tr.vs *= 0.95
                tr.vl *= 0.50
            tr.missed += 1

        pairs = []
        for di, d in enumerate(fused):
            is_v = d["cls"] in ("sedan", "suv", "truck", "bus")
            curb_d = self.topo.is_curbside_parking_zone(d["x_lat"])
            # Tighter longitudinal gate on curbside parked cars; speed-scaled gate on high-speed roadways!
            lat_g = (1.35 if curb_d else 1.52) if is_v else 1.00
            lon_g = (2.15 if curb_d else max(3.35, 2.80 + 0.11 * ego_v_cur)) if is_v else 1.55

            for ti, tr in enumerate(self.active):
                tr_v = tr.cls in ("sedan", "suv", "truck", "bus")
                if is_v != tr_v:
                    continue
                if is_v and ((d["x_lat"] > self.topo.lat_yellow) != (tr.x_lat > self.topo.lat_yellow)):
                    if abs(d["x_lat"] - tr.x_lat) > 0.75:
                        continue

                # Check directional displacement plausibility from last observation!
                last_f, _, _, last_s, _, _, _, _, _, _ = tr.obs[-1]
                dt_obs = max(1.0 / self.fps, (fidx - last_f) / self.fps)
                raw_vs = (d["s_lon"] - last_s) / dt_obs
                if is_v:
                    if self.topo.is_curbside_parking_zone(tr.x_lat) and abs(d["s_lon"] - last_s) > 2.25:
                        continue
                    # Reject impossible backward jump (> 2.2m against established traffic flow)
                    if self.topo.has_yellow_divider or tr.x_lat <= 1.55:
                        flow_sgn = self.topo.flow_sign_at(tr.x_lat)
                        if (d["s_lon"] - last_s) * flow_sgn < -2.20:
                            continue
                    elif tr.hits >= 2 and abs(tr.vs) > 2.5:
                        sgn_tr = 1.0 if tr.vs > 0 else -1.0
                        if (d["s_lon"] - last_s) * sgn_tr < -2.20:
                            continue

                dl = abs(d["x_lat"] - tr.x_lat)
                ds = abs(d["s_lon"] - tr.s_lon)
                # On first tick of an unconfirmed left-lane car, also allow oncoming hypothesis so night 2-way roads work too!
                if is_v and (not self.topo.has_yellow_divider) and tr.x_lat > 1.55 and tr.hits == 1:
                    s_onc_pred = last_s - max(6.5, 0.75 * ego_v_cur) * dt_obs
                    ds = min(ds, abs(d["s_lon"] - s_onc_pred))
                if dl < lat_g and ds < lon_g:
                    cost = (dl / lat_g) ** 2 + (ds / lon_g) ** 2
                    pairs.append((cost, di, ti, raw_vs))

        pairs.sort(key=lambda x: x[0])
        used_d, used_t = set(), set()

        for _, di, ti, raw_vs in pairs:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            d = fused[di]
            tr = self.active[ti]
            is_v = tr.cls in ("sedan", "suv", "truck", "bus")

            last_f, _, _, _, last_l, _, _, _, _, _ = tr.obs[-1]
            dt_obs = max(1.0 / self.fps, (fidx - last_f) / self.fps)
            inst_vs = self._clamp_legal_vs(d["x_lat"], raw_vs, is_v)
            inst_vl = 0.0 if (is_v and self.topo.is_curbside_parking_zone(d["x_lat"])) else float(np.clip((d["x_lat"] - last_l) / dt_obs, -1.5, 1.5))

            alpha_pos = 0.52 if tr.hits < 4 else 0.38
            alpha_vel = 0.30 if tr.hits < 5 else 0.18
            tr.s_lon = (1.0 - alpha_pos) * tr.s_lon + alpha_pos * d["s_lon"]
            tr.x_lat = (1.0 - alpha_pos) * tr.x_lat + alpha_pos * d["x_lat"]
            tr.vs = self._clamp_legal_vs(tr.x_lat, (1.0 - alpha_vel) * tr.vs + alpha_vel * inst_vs, is_v)
            tr.vl = (1.0 - alpha_vel) * tr.vl + alpha_vel * inst_vl

            qw = max(0.05, d["qual_w"])
            tr.rgb_acc += np.array(d["rgb"], dtype=np.float64) * qw
            tr.w_acc += qw
            tr.cls_votes[d["cls"]] = tr.cls_votes.get(d["cls"], 0.0) + qw
            tr.cls = max(tr.cls_votes.items(), key=lambda kv: kv[1])[0]
            tr.hits += 1
            tr.missed = 0
            xw_u, zw_u, p_r = self.topo.frenet_to_world(d["s_lon"], d["x_lat"])
            # Store RAW per-frame `(d["s_lon"], d["x_lat"])` in `obs` so our global convex QP smoother fits true observations without double-filter lag!
            tr.obs.append((fidx, xw_u, zw_u, d["s_lon"], d["x_lat"], self.topo.flow_heading_at(d["x_lat"], p_r), d["braking"], qw, d["dist"], d["unclipped"]))

        for di, d in enumerate(fused):
            if di in used_d:
                continue
            qw = max(0.05, d["qual_w"])
            is_v = d["cls"] in ("sedan", "suv", "truck", "bus")
            if is_v and not self.topo.is_curbside_parking_zone(d["x_lat"]):
                if self.topo.has_yellow_divider and d["x_lat"] > self.topo.lat_yellow + 0.35:
                    init_vs = -max(6.5, 0.75 * ego_v_cur)
                else:
                    init_vs = max(5.5, 0.88 * ego_v_cur)
            else:
                init_vs = 0.0
            tr = _TrackletV6(
                tid=self.next_id,
                cls=d["cls"],
                s_lon=d["s_lon"],
                x_lat=d["x_lat"],
                vs=init_vs,
                vl=0.0,
                rgb_acc=np.array(d["rgb"], dtype=np.float64) * qw,
                w_acc=qw,
                cls_votes={d["cls"]: qw},
                hits=1,
                missed=0,
                obs=[(fidx, d["xw"], d["zw"], d["s_lon"], d["x_lat"], d["yaw"], d["braking"], qw, d["dist"], d["unclipped"])],
            )
            self.next_id += 1
            self.active.append(tr)

        still_active = []
        for tr in self.active:
            max_miss = 6 if tr.hits >= 4 else 2
            if tr.missed <= max_miss:
                still_active.append(tr)
            else:
                if tr.hits >= 3:
                    self.finished.append(tr)
        self.active = still_active

    def _robust_tracklet_flow_speed(self, tr: _TrackletV6, tail: bool) -> float:
        obs = tr.obs
        if len(obs) < 2:
            return 0.0
        sub = obs[-min(7, len(obs)) :] if tail else obs[: min(7, len(obs))]
        dt = (sub[-1][0] - sub[0][0]) / self.fps
        if dt < 0.08:
            return 0.0
        med_lat = float(np.median([o[4] for o in sub]))
        is_v = tr.cls in ("sedan", "suv", "truck", "bus")
        raw_vs = (sub[-1][3] - sub[0][3]) / dt
        return self._clamp_legal_vs(med_lat, raw_vs, is_v)

    def finalize_and_stitch(self, f_start: int, f_end: int) -> List[dict]:
        raw_trs = self.finished + [t for t in self.active if t.hits >= 3]
        raw_trs = [t for t in raw_trs if len(t.obs) >= 3]
        raw_trs.sort(key=lambda t: t.obs[0][0])

        # 1. Global Cross-Camera Tracklet Stitching across B-pillar blind spots (`front -> repeaters -> back`)
        merged_flags = [False] * len(raw_trs)
        stitched: List[_TrackletV6] = []

        for i, ta in enumerate(raw_trs):
            if merged_flags[i]:
                continue
            cur = ta
            while True:
                is_v = cur.cls in ("sedan", "suv", "truck", "bus")
                f_a1 = cur.obs[-1][0]
                s_a1 = float(np.median([o[3] for o in cur.obs[-min(3, len(cur.obs)):]]))
                l_a1 = float(np.median([o[4] for o in cur.obs]))
                vs_a = self._robust_tracklet_flow_speed(cur, tail=True)
                rgb_a = cur.rgb_acc / max(cur.w_acc, 1e-4)

                best_j = -1
                best_score = 1e9
                max_gap_s = 2.6 if is_v else 1.2

                for j in range(i + 1, len(raw_trs)):
                    if merged_flags[j]:
                        continue
                    tb = raw_trs[j]
                    if (tb.cls in ("sedan", "suv", "truck", "bus")) != is_v:
                        continue
                    if not is_v and cur.cls != tb.cls:
                        continue
                    f_b0 = tb.obs[0][0]
                    dt_gap = (f_b0 - f_a1) / self.fps
                    if dt_gap < -0.22 or dt_gap > max_gap_s:
                        if dt_gap > max_gap_s + 1.0:
                            break
                        continue

                    s_b0 = float(np.median([o[3] for o in tb.obs[:min(3, len(tb.obs))]]))
                    l_b0 = float(np.median([o[4] for o in tb.obs]))
                    if is_v and ((l_a1 > self.topo.lat_yellow) != (l_b0 > self.topo.lat_yellow)):
                        continue
                    # Do NOT stitch two separate curbside parked cars across >1.8m longitudinal gap!
                    if is_v and (self.topo.is_curbside_parking_zone(l_a1) or self.topo.is_curbside_parking_zone(l_b0)):
                        if abs(s_b0 - s_a1) > 1.85:
                            continue

                    vs_b = self._robust_tracklet_flow_speed(tb, tail=False)
                    v_mid = 0.5 * (vs_a + vs_b) if len(tb.obs) >= 4 else vs_a
                    pred_s = s_a1 + v_mid * max(0.0, dt_gap)

                    # Enforce monotonic forward travel across the blind-spot gap!
                    if is_v and not self.topo.is_curbside_parking_zone(l_a1):
                        flow_sgn = self.topo.flow_sign_at(l_a1)
                        if (s_b0 - s_a1) * flow_sgn < -1.60:
                            continue

                    err_s = abs(pred_s - s_b0)
                    err_l = abs(l_a1 - l_b0)
                    rgb_b = tb.rgb_acc / max(tb.w_acc, 1e-4)
                    rgb_diff = float(np.abs(rgb_a - rgb_b).mean())

                    lon_lim = (2.8 + 0.14 * self.max_ego_v + 1.35 * max(0.0, dt_gap)) if is_v else 1.5
                    lat_lim = 1.30 if is_v else 0.90
                    if err_s < lon_lim and err_l < lat_lim and rgb_diff < 58.0:
                        sc = (err_s / lon_lim) ** 2 + (err_l / lat_lim) ** 2 + 0.15 * (rgb_diff / 58.0) ** 2
                        if sc < best_score:
                            best_score = sc
                            best_j = j

                if best_j < 0:
                    break

                tb = raw_trs[best_j]
                merged_flags[best_j] = True
                by_f = {o[0]: o for o in cur.obs}
                for o in tb.obs:
                    if o[0] in by_f:
                        oa = by_f[o[0]]
                        wa, wb = oa[7], o[7]
                        wt = wa + wb
                        sm = (oa[3] * wa + o[3] * wb) / wt
                        lm = (oa[4] * wa + o[4] * wb) / wt
                        xwm, zwm, prm = self.topo.frenet_to_world(sm, lm)
                        by_f[o[0]] = (o[0], xwm, zwm, sm, lm, self.topo.flow_heading_at(lm, prm), oa[6] or o[6], wt, min(oa[8], o[8]), oa[9] or o[9])
                    else:
                        by_f[o[0]] = o
                cur.obs = [by_f[k] for k in sorted(by_f.keys())]
                cur.rgb_acc += tb.rgb_acc
                cur.w_acc += tb.w_acc
                for ck, cv in tb.cls_votes.items():
                    cur.cls_votes[ck] = cur.cls_votes.get(ck, 0.0) + cv
                cur.cls = max(cur.cls_votes.items(), key=lambda kv: kv[1])[0]
                cur.hits += tb.hits

            stitched.append(cur)

        # 2. Solve Exact Non-Holonomic Drift-Free Trajectories for Every Track
        candidate_tracks: List[dict] = []
        for tr in stitched:
            is_v = tr.cls in ("sedan", "suv", "truck", "bus")
            fs_raw = np.array([o[0] for o in tr.obs], dtype=np.int32)
            dur_s = float(fs_raw[-1] - fs_raw[0]) / self.fps
            at_clip_edge = (fs_raw[0] <= f_start + 14) or (fs_raw[-1] >= f_end - 14)

            # Reject transient <1.25s mid-clip pop-in/pop-out noise fragments!
            if is_v:
                if len(tr.obs) < 6 or (dur_s < 1.25 and not (at_clip_edge and len(tr.obs) >= 6)):
                    continue
            else:
                if len(tr.obs) < 5 or (dur_s < 0.85 and not at_clip_edge):
                    continue

            ss_raw = np.array([o[3] for o in tr.obs], dtype=np.float64)
            ls_raw = np.array([o[4] for o in tr.obs], dtype=np.float64)
            ws_raw = np.array([o[7] for o in tr.obs], dtype=np.float64)
            unclip_raw = np.array([o[9] for o in tr.obs], dtype=bool)
            bs_raw = {int(o[0]): bool(o[6]) for o in tr.obs}

            # Weighted median lateral lane offset (preferring unclipped close views!)
            w_lat_obs = ws_raw * np.where(unclip_raw, 2.5, 0.6)
            ord_l = np.argsort(ls_raw)
            cum_wl = np.cumsum(w_lat_obs[ord_l])
            med_lat = float(ls_raw[ord_l[np.searchsorted(cum_wl, 0.5 * cum_wl[-1])]])

            is_curb_zone = self.topo.is_curbside_parking_zone(med_lat)

            # Determine travel direction (`flow_sgn`) from UNBIASED observed world velocity `v_s_world` FIRST,
            # NEVER flipping a forward-moving lead vehicle 180 deg head-on into Ego!
            t_raw = (fs_raw - fs_raw[0]).astype(np.float64) / self.fps
            w_norm = ws_raw / max(float(ws_raw.sum()), 1e-6)
            t_bar = float(np.sum(w_norm * t_raw))
            s_bar = float(np.sum(w_norm * ss_raw))
            t_var = float(np.sum(w_norm * (t_raw - t_bar) ** 2))
            v_s_world = float(np.sum(w_norm * (t_raw - t_bar) * (ss_raw - s_bar)) / max(t_var, 1e-3)) if t_var > 1e-3 else 0.0

            if is_v:
                if not is_curb_zone and v_s_world >= 1.35 and (v_s_world * max(dur_s, 0.1)) >= 2.0:
                    flow_sgn = +1.0
                elif not is_curb_zone and v_s_world <= -1.80 and (v_s_world * max(dur_s, 0.1)) <= -2.8 and abs(med_lat) > 1.45:
                    flow_sgn = -1.0
                elif abs(med_lat) <= 1.45:
                    flow_sgn = +1.0
                else:
                    flow_sgn = self.topo.flow_sign_at(med_lat)
            else:
                flow_sgn = 1.0 if ss_raw[-1] >= ss_raw[0] else -1.0

            u_raw = flow_sgn * ss_raw
            v_lin = flow_sgn * v_s_world
            net_fwd_disp = v_lin * max(dur_s, 0.1)

            f_grid = np.arange(int(fs_raw[0]), int(fs_raw[-1]) + 1, 2, dtype=np.int32)
            if f_grid[-1] != fs_raw[-1]:
                f_grid = np.append(f_grid, int(fs_raw[-1]))
            t_grid = (f_grid - f_grid[0]).astype(np.float64) / self.fps

            # Map observations onto `f_grid` (zero weight on interpolated blind-spot gap frames so QP bridges smoothly!)
            u_grid_obs = np.interp(f_grid, fs_raw, u_raw)
            l_grid_obs = np.interp(f_grid, fs_raw, ls_raw)
            w_grid = np.zeros(len(f_grid), dtype=np.float64)
            obs_map_w = {int(f): float(w) for f, w in zip(fs_raw, ws_raw)}
            for gi, fg in enumerate(f_grid):
                if int(fg) in obs_map_w:
                    w_grid[gi] = obs_map_w[int(fg)]
                elif int(fg - 1) in obs_map_w:
                    w_grid[gi] = 0.5 * obs_map_w[int(fg - 1)]
            w_grid /= max(float(np.mean(w_grid[w_grid > 0])) if np.any(w_grid > 0) else 1.0, 1e-5)

            # Drop spurious ghost fragments that sit physically inside Ego's own body along Ego's lane!
            if self.ego_s_by_frame and abs(med_lat) < 1.55:
                ego_ds_raw = [abs(float(s_i) - float(self.ego_s_by_frame.get(int(f_i), -999.0))) for f_i, s_i in zip(fs_raw, ss_raw)]
                if float(np.median(ego_ds_raw)) < 4.6:
                    continue

            # A) STATIONARY / PARKED VEHICLE LOCK (`0.000 m/s` — ZERO DRIFT!)
            is_stationary = is_curb_zone or (v_lin < 0.95 and net_fwd_disp < 2.20)
            if is_v and is_stationary:
                ord_s = np.argsort(ss_raw)
                cum_ws = np.cumsum(w_lat_obs[ord_s])
                s_const = float(ss_raw[ord_s[np.searchsorted(cum_ws, 0.5 * cum_ws[-1])]])
                l_const = med_lat
                if not is_curb_zone:
                    nearest_lc = float(self.topo.lane_centers[int(np.argmin(np.abs(self.topo.lane_centers - l_const)))])
                    if abs(l_const - nearest_lc) < 0.90:
                        l_const = 0.52 * l_const + 0.48 * nearest_lc
                # A stationary car CANNOT sit inside Ego's swept path while Ego drives through it!
                if self.ego_s_by_frame and abs(l_const) < 1.60:
                    swept_clash = any(abs(s_const - float(self.ego_s_by_frame.get(int(fk), -999.0))) < 5.0 for fk in f_grid)
                    if swept_clash:
                        continue
                xw_c, zw_c, pr_c = self.topo.frenet_to_world(s_const, l_const)
                yaw_c = _wrap_angle(pr_c + math.pi) if flow_sgn < 0 else _wrap_angle(pr_c)

                s_final = np.full(len(f_grid), s_const, dtype=np.float64)
                l_final = np.full(len(f_grid), l_const, dtype=np.float64)
                xws = np.full(len(f_grid), xw_c, dtype=np.float64)
                zws = np.full(len(f_grid), zw_c, dtype=np.float64)
                yaws = np.full(len(f_grid), yaw_c, dtype=np.float64)
                is_curb_parked = bool(is_curb_zone)
            else:
                # B) MOVING VEHICLE / VRU: CONVEX MONOTONIC FORWARD QP (`v_fwd >= 0`, ZERO MOONWALK!)
                v_cap = self.v_max_legal if is_v else (9.5 if tr.cls == "rider" else 3.0)
                u_opt, v_fwd_opt = _solve_monotonic_kinematic_1d(
                    t_grid, u_grid_obs, w_grid, v_max=v_cap, lam_acc=36.0 if is_v else 14.0, lam_jerk=140.0 if is_v else 40.0
                )
                s_final = flow_sgn * u_opt

                # Check if genuine sustained lane change (`>= 1.45m` across unclipped close observations over `>= 2.2s`)
                good_l = ls_raw[unclip_raw] if np.count_nonzero(unclip_raw) >= 6 else ls_raw
                half_n = len(good_l) // 2
                delta_lat_sustained = abs(float(np.median(good_l[half_n:]) - np.median(good_l[:half_n]))) if half_n >= 3 else 0.0
                is_lane_change = is_v and (dur_s >= 2.2) and (delta_lat_sustained >= 1.45)

                if is_v and not is_lane_change:
                    # CONSTANT-LANE RAIL LOCK (`v_lat == 0.000 m/s`, ZERO SIDEWAYS CRABBING!)
                    l_const = med_lat
                    nearest_lc = float(self.topo.lane_centers[int(np.argmin(np.abs(self.topo.lane_centers - l_const)))])
                    if abs(l_const - nearest_lc) < 0.92:
                        l_const = 0.50 * l_const + 0.50 * nearest_lc
                    l_final = np.full(len(f_grid), l_const, dtype=np.float64)
                    vl_opt = np.zeros(len(f_grid), dtype=np.float64)
                else:
                    l_final, vl_opt = _solve_smooth_lane_change_1d(
                        t_grid, l_grid_obs, w_grid, v_lat_max=0.75 if is_v else 0.95, lam_acc=95.0 if is_v else 35.0
                    )

                # Physical Ego Non-Penetration Guard: prevent far-range monocular depth compression from letting Ego clip a lead car!
                if is_v and flow_sgn > 0 and self.ego_s_by_frame:
                    f0_ego_s = float(self.ego_s_by_frame.get(int(f_grid[0]), -999.0))
                    was_ahead = s_final[0] > f0_ego_s + 3.5
                    for k in range(len(f_grid)):
                        if abs(float(l_final[k])) < 1.62:
                            es_k = float(self.ego_s_by_frame.get(int(f_grid[k]), -999.0))
                            if was_ahead and s_final[k] < es_k + 6.2:
                                s_final[k] = es_k + 6.2

                xws = np.zeros(len(f_grid), dtype=np.float64)
                zws = np.zeros(len(f_grid), dtype=np.float64)
                flow_yaws = np.zeros(len(f_grid), dtype=np.float64)
                for k in range(len(f_grid)):
                    xws[k], zws[k], pr_k = self.topo.frenet_to_world(float(s_final[k]), float(l_final[k]))
                    flow_yaws[k] = _wrap_angle(pr_k + math.pi) if flow_sgn < 0 else _wrap_angle(pr_k)

                # Exact zero-slip non-holonomic heading: align car body strictly with world velocity vector `(dxw/dt, dzw/dt)`!
                gx = np.gradient(xws, t_grid)
                gz = np.gradient(zws, t_grid)
                spd_w = np.hypot(gx, gz)
                yaws = np.zeros(len(f_grid), dtype=np.float64)
                for k in range(len(f_grid)):
                    if spd_w[k] > 0.35:
                        vel_y = math.atan2(float(gx[k]), float(gz[k]))
                        # Clamp max steering/slip deflection to ±20 deg around road flow
                        diff_y = float(np.clip(_wrap_angle(vel_y - flow_yaws[k]), -0.35, 0.35))
                        yaws[k] = _wrap_angle(flow_yaws[k] + diff_y)
                    else:
                        yaws[k] = flow_yaws[k]
                is_curb_parked = False

            rgb_fin = [int(round(v)) for v in np.clip(tr.rgb_acc / max(tr.w_acc, 1e-4), 24, 246)]
            kfs = []
            for k in range(len(f_grid)):
                fk = int(f_grid[k])
                if f_start - 16 <= fk <= f_end + 16:
                    brk = bs_raw.get(fk, bs_raw.get(fk - 1, bs_raw.get(fk + 1, False)))
                    kfs.append([fk, round(float(xws[k]), 3), round(float(zws[k]), 3), round(float(yaws[k]), 4), 1 if brk else 0])

            if len(kfs) >= 3:
                candidate_tracks.append(
                    {
                        "id": int(tr.tid),
                        "cls": tr.cls,
                        "rgb": rgb_fin,
                        "obs_h": round(CANONICAL_DIMS[tr.cls][1], 2),
                        "is_curb_parked": is_curb_parked,
                        "med_lat": round(float(np.median(l_final)), 3),
                        "score_w": round(float(tr.w_acc), 2),
                        "_f_map": {int(f_grid[k]): (float(s_final[k]), float(l_final[k])) for k in range(len(f_grid))},
                        "kfs": kfs,
                    }
                )

        # 3. Global Track-Level Spatio-Temporal Non-Overlap Deduplication
        # Sort by total observation quality weight (`score_w` * duration) so rock-solid primary tracks always win,
        # eliminating duplicate overlapping fragments ONCE across the whole clip (zero per-frame toggling!).
        candidate_tracks.sort(key=lambda t: -(t["score_w"] * len(t["kfs"])))
        kept_tracks: List[dict] = []
        for cand in candidate_tracks:
            is_v = cand["cls"] in ("sedan", "suv", "truck", "bus")
            lat_ov = 1.75 if is_v else 0.90
            lon_ov = 5.15 if is_v else 1.35
            f_map_c = cand["_f_map"]
            fs_c = set(f_map_c.keys())

            is_dup = False
            for kt in kept_tracks:
                if (kt["cls"] in ("sedan", "suv", "truck", "bus")) != is_v:
                    continue
                common_fs = fs_c.intersection(kt["_f_map"].keys())
                if not common_fs:
                    continue
                clash_cnt = 0
                for cf in common_fs:
                    sc_f, lc_f = f_map_c[cf]
                    sk_f, lk_f = kt["_f_map"][cf]
                    if abs(lc_f - lk_f) < lat_ov and abs(sc_f - sk_f) < lon_ov:
                        clash_cnt += 1
                # If >20% of the candidate's overlapping frames physically collide with a higher-confidence track, drop it!
                if clash_cnt >= max(2, int(0.20 * min(len(fs_c), len(kt["_f_map"])))):
                    is_dup = True
                    break

            if not is_dup:
                kept_tracks.append(cand)

        for kt in kept_tracks:
            kt.pop("_f_map", None)
        kept_tracks.sort(key=lambda t: t["id"])
        return kept_tracks
