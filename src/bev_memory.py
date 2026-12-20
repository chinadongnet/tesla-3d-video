"""
GPU/SIMD-Accelerated Temporal Ground-Plane Memory ("记忆路面 / 透明底盘")
& Inter-Camera Exposure/Color Gain Equalizer.

Continuously projects calibrated Tesla camera views onto a high-resolution vehicle-centric
ground plane (Y = 0) and warps historical ground observations backward using exact SEI
bicycle-model ego-motion (speed_mps, steering_deg). This seamlessly fills:
  1. Front-left and front-right lateral ground blind zones (HW3 lacks pillar cams)
  2. Directly under the Tesla chassis ("透明底盘" transparent chassis mode)
"""

import json
import math
import os
from typing import Dict, Tuple
import cv2
import numpy as np

from sei_parser import TelemetryFrame


def camera_basis(yaw_deg: float, pitch_deg: float, roll_deg: float):
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    f0 = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float64)
    r0 = np.array([-math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float64)
    d0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    f1 = math.cos(pitch) * f0 + math.sin(pitch) * d0
    d1 = -math.sin(pitch) * f0 + math.cos(pitch) * d0

    r2 = math.cos(roll) * r0 + math.sin(roll) * d1
    d2 = -math.sin(roll) * r0 + math.cos(roll) * d1
    return r2, d2, f1


def build_cam_mask(cam_cfg: dict, img_w: int = 1280, img_h: int = 960, feather_px: float = 36.0) -> np.ndarray:
    """Build smooth [0..1] float32 mask excluding car body, mirrors, trunk lip, license plate."""
    mask = np.ones((img_h, img_w), dtype=np.float32)
    u0 = int(cam_cfg.get("u_min", 0.0) * img_w)
    u1 = int(cam_cfg.get("u_max", 1.0) * img_w)
    v0 = int(cam_cfg.get("v_min", 0.0) * img_h)
    v1 = int(cam_cfg.get("v_max", 1.0) * img_h)
    mask[:v0, :] = 0.0
    mask[v1:, :] = 0.0
    mask[:, :u0] = 0.0
    mask[:, u1:] = 0.0

    for poly in cam_cfg.get("mask_polys", []):
        pts = np.array([[int(p[0] * img_w), int(p[1] * img_h)] for p in poly], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 0.0)

    bin_mask = (mask > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    return np.clip(dist / feather_px, 0.0, 1.0).astype(np.float32)


def project_world_to_cam(pts_xyz: np.ndarray, cam_cfg: dict, img_w: int = 1280, img_h: int = 960):
    pos = np.array(cam_cfg["pos"], dtype=np.float64)
    r_vec, d_vec, f_vec = camera_basis(cam_cfg["yaw_deg"], cam_cfg["pitch_deg"], cam_cfg["roll_deg"])

    rel = pts_xyz - pos[None, :]
    xc = rel @ r_vec
    yc = rel @ d_vec
    zc = rel @ f_vec

    fx, fy = cam_cfg["fx"], cam_cfg["fy"]
    cx, cy = cam_cfg["cx"], cam_cfg["cy"]
    k1, k2 = cam_cfg.get("k1", 0.0), cam_cfg.get("k2", 0.0)

    if cam_cfg["model"] == "fisheye":
        r_xy = np.sqrt(xc * xc + yc * yc)
        theta = np.arctan2(r_xy, zc)
        valid = (zc > -0.2) & (theta < math.radians(86.0))
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2 * t2)
        scale = np.where(r_xy > 1e-8, theta_d / np.maximum(r_xy, 1e-8), 1.0)
        u = cx + fx * scale * xc
        v = cy + fy * scale * yc
    else:
        valid = zc > 0.1
        zc_safe = np.maximum(zc, 0.1)
        xn = xc / zc_safe
        yn = yc / zc_safe
        r2 = xn * xn + yn * yn
        valid &= r2 < 2.2
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        u = cx + fx * xn * radial
        v = cy + fy * yn * radial

    un = u / img_w
    vn = v / img_h
    valid &= (
        (un >= cam_cfg.get("u_min", 0.0))
        & (un <= cam_cfg.get("u_max", 1.0))
        & (vn >= cam_cfg.get("v_min", 0.0))
        & (vn <= cam_cfg.get("v_max", 1.0))
    )
    return u, v, valid, zc


class TemporalBEVMemory:
    """
    Maintains a rolling ego-motion-warped ground texture (RGB + confidence alpha)
    in vehicle coordinates: x in [+extent_m, -extent_m], z in [+extent_m, -extent_m].
    """

    def __init__(self, calib: dict, extent_m: float = 18.0, res: int = 768, img_w: int = 1280, img_h: int = 960):
        self.calib = calib
        self.extent_m = float(extent_m)
        self.res = int(res)
        self.scale_m_per_px = (2.0 * self.extent_m) / (self.res - 1)
        self.wheelbase = float(calib["vehicle"].get("wheelbase", 2.88))
        self.steer_ratio = float(calib["vehicle"].get("steering_ratio", 14.5))

        # Precompute world grid and per-camera remap LUTs
        xs = np.linspace(self.extent_m, -self.extent_m, self.res, dtype=np.float64)
        zs = np.linspace(self.extent_m, -self.extent_m, self.res, dtype=np.float64)
        self.gx, self.gz = np.meshgrid(xs, zs)
        pts = np.stack([self.gx.ravel(), np.zeros(self.gx.size), self.gz.ravel()], axis=1)

        self.cam_luts: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.cam_masks: Dict[str, np.ndarray] = {}

        for cam_name, cam_cfg in calib["cameras"].items():
            mask = build_cam_mask(cam_cfg, img_w, img_h, feather_px=40.0)
            self.cam_masks[cam_name] = mask
            u, v, valid, _ = project_world_to_cam(pts, cam_cfg, img_w, img_h)
            mx = u.reshape(self.res, self.res).astype(np.float32)
            my = v.reshape(self.res, self.res).astype(np.float32)
            m_bev = cv2.remap(mask, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            val_2d = valid.reshape(self.res, self.res)
            m_bev = np.where(val_2d, m_bev, 0.0).astype(np.float32)

            # Restrict injection range so distant stretched/tall objects don't smear into ground memory
            cam_pos = cam_cfg["pos"]
            dist = np.sqrt((self.gx - cam_pos[0]) ** 2 + (self.gz - cam_pos[2]) ** 2).astype(np.float32)

            if cam_name == "front":
                # Keep crisp road 3.2m .. 14.5m ahead; taper smoothly near edges
                r_win = np.clip((15.0 - self.gz) / 4.5, 0.0, 1.0) * np.clip((self.gz - 3.0) / 0.8, 0.0, 1.0)
                lat_win = np.clip((10.0 - np.abs(self.gx)) / 3.0, 0.0, 1.0)
                w_inj = (m_bev ** 1.5) * r_win.astype(np.float32) * lat_win.astype(np.float32)
            elif cam_name == "back":
                r_win = np.clip((11.0 + self.gz) / 4.0, 0.0, 1.0) * np.clip((-self.gz - 2.3) / 0.6, 0.0, 1.0)
                lat_win = np.clip((8.0 - np.abs(self.gx)) / 3.0, 0.0, 1.0)
                w_inj = (m_bev ** 1.5) * r_win.astype(np.float32) * lat_win.astype(np.float32) * 0.7
            else:
                # Left/right repeaters: useful close to car sides (-1.5m..-9m, lateral 1..7m)
                r_win = np.clip((10.0 - dist) / 3.5, 0.0, 1.0)
                # Exclude very near blind hood/mirror boundary
                z_win = np.clip((-self.gz + 0.5) / 1.5, 0.0, 1.0)
                w_inj = (m_bev ** 1.5) * r_win * z_win.astype(np.float32) * 0.65

            self.cam_luts[cam_name] = (mx, my, w_inj.astype(np.float32))

        # Persistent memory buffers (BGR float32 [0..255], confidence [0..1])
        self.mem_bgr = np.zeros((self.res, self.res, 3), dtype=np.float32)
        self.mem_conf = np.zeros((self.res, self.res), dtype=np.float32)

        # Sub-pixel motion accumulator to avoid repeated resampling blur when slow/stopped
        self._acc_ds = 0.0
        self._acc_dpsi = 0.0

        # Per-camera RGB gain equalization (BGR order) smoothed via EMA
        self.cam_gains: Dict[str, np.ndarray] = {
            c: np.ones(3, dtype=np.float32) for c in calib["cameras"]
        }

    def reset(self):
        self.mem_bgr.fill(0.0)
        self.mem_conf.fill(0.0)
        self._acc_ds = 0.0
        self._acc_dpsi = 0.0
        for c in self.cam_gains:
            self.cam_gains[c] = np.ones(3, dtype=np.float32)

    def _warp_memory(self, ds: float, dpsi: float):
        """Rigidly warp persistent ground memory by ego displacement (ds, dpsi)."""
        c = math.cos(dpsi)
        s = math.sin(dpsi)
        dx_c = ds * math.sin(0.5 * dpsi)
        dz_c = ds * math.cos(0.5 * dpsi)
        c0 = 0.5 * (self.res - 1)
        inv_scale = 1.0 / self.scale_m_per_px

        tx = c0 * (1.0 - c - s) - dx_c * inv_scale
        ty = c0 * (1.0 - c + s) - dz_c * inv_scale

        M = np.array([[c, s, tx], [-s, c, ty]], dtype=np.float32)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP

        # Warp premultiplied color + confidence so borders don't bleed black halos
        premul = self.mem_bgr * self.mem_conf[:, :, None]
        premul_w = cv2.warpAffine(premul, M, (self.res, self.res), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        conf_w = cv2.warpAffine(self.mem_conf, M, (self.res, self.res), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        # Gentle decay with distance traveled so stale artifacts fade cleanly
        decay = math.exp(-abs(ds) / 28.0)
        self.mem_conf = np.clip(conf_w * decay, 0.0, 1.0)
        valid = self.mem_conf > 1e-3
        self.mem_bgr = np.where(valid[:, :, None], premul_w / np.maximum(conf_w[:, :, None], 1e-4), 0.0)

    def _update_color_gains(self, sampled: Dict[str, np.ndarray], weights: Dict[str, np.ndarray]):
        """
        Compute smooth exposure & white-balance gain factors for back/left/right
        relative to front/average road luminance in overlapping ground regions.
        """
        # Compute mean road BGR for each camera in its high-confidence ground area
        means = {}
        for cam_name in ("front", "back", "left_repeater", "right_repeater"):
            w = weights[cam_name]
            mask = w > 0.35
            if np.count_nonzero(mask) > 500:
                means[cam_name] = sampled[cam_name][mask].mean(axis=0).astype(np.float32)

        if len(means) < 2:
            return

        # Reference target = blend of front (if available) and overall mean so brightness stays natural
        all_mean = np.mean(list(means.values()), axis=0)
        ref = 0.55 * means["front"] + 0.45 * all_mean if "front" in means else all_mean

        for cam_name, m in means.items():
            raw_gain = np.clip(ref / np.maximum(m, 15.0), 0.78, 1.30)
            # Soften chroma adjustment slightly (blend 70% luma gain + 30% per-channel gain)
            luma_g = float(np.mean(raw_gain))
            target_g = 0.55 * luma_g + 0.45 * raw_gain
            self.cam_gains[cam_name] = 0.90 * self.cam_gains[cam_name] + 0.10 * target_g

    def step(self, frames: Dict[str, np.ndarray], tel: TelemetryFrame, dt: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Advance temporal ground memory by one frame.
        Returns:
          - mem_rgba_u8: (res, res, 4) uint8 RGBA texture (for OpenGL upload; RGB + confidence alpha)
          - mem_bgr_u8:  (res, res, 3) uint8 BGR preview
          - cam_gains_rgb: dict of RGB gain vec3 per camera for matching live 3D bowl shader
        """
        # 1. Compute bicycle-model ego-motion
        v = float(tel.speed_mps)
        # Ensure sign matches gear if SEI speed is unsigned in rare firmware
        if tel.gear == 2 and v > 0:
            v = -v
        ds = v * dt
        # Positive Tesla steering_deg = right turn = negative yaw around +Y
        delta_rad = -math.radians(float(tel.steering_deg) / self.steer_ratio)
        dpsi = ds * math.tan(delta_rad) / self.wheelbase

        self._acc_ds += ds
        self._acc_dpsi += dpsi

        # Warp when accumulated motion exceeds ~0.8 pixel or ~0.2 deg
        if abs(self._acc_ds) >= 0.038 or abs(self._acc_dpsi) >= 0.0035:
            self._warp_memory(self._acc_ds, self._acc_dpsi)
            self._acc_ds = 0.0
            self._acc_dpsi = 0.0

        # 2. Sample all 4 cameras onto the BEV ground grid
        sampled = {}
        weights = {}
        for cam_name in ("front", "back", "left_repeater", "right_repeater"):
            mx, my, w_inj = self.cam_luts[cam_name]
            s_img = cv2.remap(frames[cam_name], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            sampled[cam_name] = s_img.astype(np.float32)
            weights[cam_name] = w_inj

        self._update_color_gains(sampled, weights)

        # 3. Blend current observations into the persistent BEV memory
        # Front gets strongest write priority when driving forward; back when reversing
        moving_rev = (tel.gear == 2) or (v < -0.2)
        cam_order = ("left_repeater", "right_repeater", "front", "back") if moving_rev else ("left_repeater", "right_repeater", "back", "front")

        for cam_name in cam_order:
            gain = self.cam_gains[cam_name]
            img_corr = np.clip(sampled[cam_name] * gain[None, None, :], 0.0, 255.0)
            w = weights[cam_name]

            # Update rate: crisp instant write where memory is empty, fast refresh where fresh view sees ground
            if cam_name == "front":
                alpha = np.clip(w * 0.85, 0.0, 0.92)
            elif cam_name == "back":
                alpha = np.clip(w * (0.85 if moving_rev else 0.55), 0.0, 0.85)
            else:
                alpha = np.clip(w * 0.45, 0.0, 0.65)

            # Where memory currently has low confidence, write immediately
            empty_boost = np.where(self.mem_conf < 0.2, np.clip(w * 2.0, 0.0, 1.0), alpha)
            eff_a = np.maximum(alpha, empty_boost)

            self.mem_bgr = self.mem_bgr * (1.0 - eff_a[:, :, None]) + img_corr * eff_a[:, :, None]
            self.mem_conf = np.clip(np.maximum(self.mem_conf, w), 0.0, 1.0)

        # Build RGBA uint8 for OpenGL texture upload (convert BGR -> RGB)
        bgr_u8 = np.clip(self.mem_bgr, 0, 255).astype(np.uint8)
        rgb_u8 = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
        a_u8 = np.clip(self.mem_conf * 255.0, 0, 255).astype(np.uint8)
        rgba_u8 = np.dstack([rgb_u8, a_u8])

        gains_rgb = {k: v[::-1].copy() for k, v in self.cam_gains.items()}
        return rgba_u8, bgr_u8, gains_rgb


if __name__ == "__main__":
    import time
    from sei_parser import SynchronizedTeslaClip

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root_dir, "config", "calibration.json"), "r", encoding="utf-8") as f:
        calib = json.load(f)

    clip = SynchronizedTeslaClip(r"F:\TeslaCam\SavedClips\2026-10-02_12-43-14\2026-10-02_12-42-00")
    mem = TemporalBEVMemory(calib, extent_m=18.0, res=768)

    # Warmup from t=21s to t=25s (144 frames) and save result!
    start_f = int(21.0 * clip.fps)
    end_f = int(25.0 * clip.fps)
    clip.seek_frame(start_f)
    t0 = time.time()
    last_bgr = None
    for fidx in range(start_f, end_f + 1):
        frs, tel = clip.read_at(fidx)
        _, last_bgr, gains = mem.step(frs, tel, 1.0 / clip.fps)
    elapsed = time.time() - t0
    print(f"Processed {end_f - start_f + 1} frames in {elapsed:.2f}s ({(end_f - start_f + 1)/elapsed:.1f} fps)")
    print("Color gains (RGB):", {k: [round(float(x), 3) for x in v] for k, v in gains.items()})

    # Draw car outline on BEV memory preview
    vis = last_bgr.copy()
    E = mem.extent_m
    R = mem.res
    def w2p(x, z):
        return int((E - x) / (2 * E) * R), int((E - z) / (2 * E) * R)
    cv2.rectangle(vis, w2p(0.925, 2.36), w2p(-0.925, -2.36), (0, 230, 255), 2)
    out_dir = os.path.join(root_dir, "output", "calibration_debug")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "bev_temporal_memory_test.jpg")
    cv2.imwrite(out, vis)
    print(f"Saved temporal BEV memory test -> {out}")
    clip.close()
