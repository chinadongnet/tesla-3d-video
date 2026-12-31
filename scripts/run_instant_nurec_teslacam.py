"""
Calibrated F:\\TeslaCam -> NVIDIA Instant-NuRec Feed-Forward True 3DGS Pipeline
(`scripts/run_instant_nurec_teslacam.py`).

Feeds calibrated TeslaCam frames (`pa-multiview`: front + left_repeater + right_repeater x 18 = 54 views @ 504x280,
or `pa-front`: front x 18 views @ 784x448) + exact per-pixel world rays + 36Hz SEI ego trajectory directly into
NVIDIA's official `KelvinStaticCore` (Depth-Anything-V3 ViT + DPT 3DGS heads), producing:
  1. `inurec_splats.bin`     : Compact packed WebGL2 binary (N x 32 bytes: pos 3xf32, scale 3xf16, quat_xyzw 4xi8, rgba 4xu8)
  2. `inurec_sky_pano.png`   : Seamless 2048x512 equirectangular sky dome (`el in [-6, +64] deg`)
  3. `inurec_meta.json`      : Stats, timing, VRAM, horizon fog color, model variant
  4. `inurec_scene.ply`      : Standard 3DGS PLY compatible with SuperSplat / 3DGUT
  5. `inurec_audit.jpg`      : 4-panel visual audit (Real GT | Top-Down 3DGS | FSD Elevated Chase | Front View 3DGS)

Zero Docker, zero WSL2 bloat, zero `nvidia-ncore` install required (type-annotation shim only).
"""

import argparse
import json
import math
import os
import sys
import time
import types
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INUREC_REPO = os.path.join(ROOT_DIR, "external_repos", "instant-nurec")
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, INUREC_REPO)


def _install_ncore_type_shims():
    """Minimal auto-stubbing shim for unused `ncore.*` / `torch_scatter` / `pcu` imports inside Instant-NuRec."""
    class _DummyType:
        def __init__(self, *a, **kw): pass
        def __call__(self, *a, **kw): return None
        def __mro_entries__(self, bases): return (object,)
        def __class_getitem__(cls, item): return cls

    class _StubModule(types.ModuleType):
        def __init__(self, name):
            super().__init__(name)
            self.__path__ = []
        def __getattr__(self, item):
            if item.startswith("__") and item.endswith("__"):
                raise AttributeError(item)
            val = _DummyType
            setattr(self, item, val)
            return val

    class _StubFinder:
        PREFIXES = ("ncore", "torch_scatter", "point_cloud_utils", "shortuuid", "zarr", "numcodecs", "pandas", "upath", "universal_pathlib", "wandb")
        def find_spec(self, fullname, path, target=None):
            if any(fullname == p or fullname.startswith(p + ".") for p in self.PREFIXES):
                import importlib.machinery
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None
        def create_module(self, spec):
            return _StubModule(spec.name)
        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _StubFinder())


_install_ncore_type_shims()

from camera_rectify import RectifiedCameraRig
from real3d_reconstruct import SynchronizedTeslaClip
from instant_nurec.config_schema.models import KelvinModelConfig
from instant_nurec.model.static_core import KelvinStaticCore
from instant_nurec.pretrained import MODEL_PROFILES


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Vectorized (N, 4) wxyz -> (N, 3, 3) rotation matrices."""
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Vectorized (N, 3, 3) -> (N, 4) normalized xyzw quaternions (Shepperd's method)."""
    n = R.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    r00, r11, r22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    tr = r00 + r11 + r22
    c3 = (tr > r00) & (tr > r11) & (tr > r22)
    c0 = (~c3) & (r00 > r11) & (r00 > r22)
    c1 = (~c3) & (~c0) & (r11 > r22)
    c2 = (~c3) & (~c0) & (~c1)
    if c3.any():
        s = np.sqrt(np.maximum(1.0 + tr[c3], 1e-12)) * 2.0
        q[c3, 0] = (R[c3, 2, 1] - R[c3, 1, 2]) / s
        q[c3, 1] = (R[c3, 0, 2] - R[c3, 2, 0]) / s
        q[c3, 2] = (R[c3, 1, 0] - R[c3, 0, 1]) / s
        q[c3, 3] = 0.25 * s
    if c0.any():
        s = np.sqrt(np.maximum(1.0 + r00[c0] - r11[c0] - r22[c0], 1e-12)) * 2.0
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (R[c0, 0, 1] + R[c0, 1, 0]) / s
        q[c0, 2] = (R[c0, 0, 2] + R[c0, 2, 0]) / s
        q[c0, 3] = (R[c0, 2, 1] - R[c0, 1, 2]) / s
    if c1.any():
        s = np.sqrt(np.maximum(1.0 + r11[c1] - r00[c1] - r22[c1], 1e-12)) * 2.0
        q[c1, 0] = (R[c1, 0, 1] + R[c1, 1, 0]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (R[c1, 1, 2] + R[c1, 2, 1]) / s
        q[c1, 3] = (R[c1, 0, 2] - R[c1, 2, 0]) / s
    if c2.any():
        s = np.sqrt(np.maximum(1.0 + r22[c2] - r00[c2] - r11[c2], 1e-12)) * 2.0
        q[c2, 0] = (R[c2, 0, 2] + R[c2, 2, 0]) / s
        q[c2, 1] = (R[c2, 1, 2] + R[c2, 2, 1]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (R[c2, 1, 0] - R[c2, 0, 1]) / s
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return q.astype(np.float32)


def load_instant_nurec_model(ckpt_path: str, device: torch.device) -> KelvinStaticCore:
    t0 = time.time()
    print(f"[Instant-NuRec] Loading checkpoint: {ckpt_path}", flush=True)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        sd = raw["state_dict"]
    elif isinstance(raw, dict) and "model" in raw:
        sd = raw["model"]
    else:
        sd = raw

    # Strip potential DDP / wrapper prefixes (`model.static_core.`, `static_core.`, `model.`, `module.`)
    cleaned = {}
    for k, v in sd.items():
        nk = k
        for pref in ("module.", "model.static_core.", "static_core.", "model."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        # Released checkpoints intentionally omit learned sky.* head
        if nk.startswith("sky.") or nk == "cuboids_dims_padding":
            continue
        cleaned[nk] = v

    cfg = KelvinModelConfig()
    model = KelvinStaticCore(cfg)
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"[Instant-NuRec] Loaded in {time.time()-t0:.2f}s | keys={len(cleaned)} | missing={len(missing)} | unexpected={len(unexpected)}", flush=True)
    if len(missing) > 10:
        print("  [WARN] Sample missing keys:", missing[:12], flush=True)
    if len(unexpected) > 10:
        print("  [WARN] Sample unexpected keys:", unexpected[:12], flush=True)
    return model.to(device).eval()


def load_egomask_for_rig(
    rig: RectifiedCameraRig,
    cam_names: List[str],
    out_w: int,
    out_h: int,
    egomask_dir: str,
    erode_px: int = 3,
) -> Dict[str, np.ndarray]:
    """
    Build per-camera boolean valid-scene mask at `(out_w, out_h)` combining `RectifiedCameraRig.rect_mask`
    with optional multi-clip `config/egomasks/{cam}.png`, eroded by `erode_px` to kill border halo pixels.
    """
    masks: Dict[str, np.ndarray] = {}
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1)) if erode_px > 0 else None
    for cn in cam_names:
        cm = rig.cams[cn]
        rect_m = cm["rect_mask"].copy()
        ego_fp = os.path.join(egomask_dir, f"{cn}.png") if egomask_dir else ""
        if ego_fp and os.path.exists(ego_fp):
            raw_m = cv2.imread(ego_fp, cv2.IMREAD_GRAYSCALE)
            if raw_m is not None:
                if raw_m.shape[1] != 1280 or raw_m.shape[0] != 960:
                    raw_m = cv2.resize(raw_m, (1280, 960), interpolation=cv2.INTER_NEAREST)
                remapped = cv2.remap(
                    raw_m.astype(np.float32) / 255.0,
                    cm["map_x"],
                    cm["map_y"],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                rect_m = np.minimum(rect_m, remapped)
        m_out = cv2.resize(rect_m, (out_w, out_h), interpolation=cv2.INTER_AREA)
        valid_u8 = (m_out > 0.72).astype(np.uint8)
        if k_ero is not None:
            valid_u8 = cv2.erode(valid_u8, k_ero)
        masks[cn] = valid_u8 > 0
    return masks


def compute_cross_cam_color_norm(
    frames_cache: dict,
    rig: RectifiedCameraRig,
    cam_names: List[str],
    out_w: int,
    out_h: int,
    valid_masks: Dict[str, np.ndarray],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Input-side photometric white-balance & exposure alignment relative to `front` (`--color-norm`).
    Uses lower-half unmasked road/scene pixels to estimate safe clamped gain/bias per RGB channel.
    """
    gains: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        cn: (np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)) for cn in cam_names
    }
    if len(cam_names) <= 1 or "front" not in cam_names:
        return gains

    v0 = int(out_h * 0.52)
    v1 = int(out_h * 0.90)
    cam_stats = {}
    for cn in cam_names:
        m_roi = valid_masks[cn][v0:v1, :]
        meds, iqrs = [], []
        for _, raw_frs in frames_cache.values():
            rect_bgr = rig.rectify_frame(cn, raw_frs[cn])
            if rect_bgr.shape[1] != out_w or rect_bgr.shape[0] != out_h:
                rect_bgr = cv2.resize(rect_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            roi = rgb[v0:v1, :, :]
            lum = 0.299 * roi[..., 0] + 0.587 * roi[..., 1] + 0.114 * roi[..., 2]
            sel = m_roi & (lum > 0.08) & (lum < 0.88)
            if int(sel.sum()) > 250:
                px = roi[sel]
                meds.append(np.median(px, axis=0))
                iqrs.append(np.percentile(px, 75, axis=0) - np.percentile(px, 25, axis=0))
        if meds:
            cam_stats[cn] = (np.median(np.stack(meds, axis=0), axis=0), np.median(np.stack(iqrs, axis=0), axis=0))

    if "front" not in cam_stats:
        return gains
    ref_med, ref_iqr = cam_stats["front"]
    for cn in cam_names:
        if cn == "front" or cn not in cam_stats:
            continue
        c_med, c_iqr = cam_stats[cn]
        # Blend ratio-of-medians and contrast-ratio safely, clamped so colors never blow up
        g_med = ref_med / np.maximum(c_med, 0.08)
        g_iqr = ref_iqr / np.maximum(c_iqr, 0.04)
        gain = np.clip(0.75 * g_med + 0.25 * np.clip(g_iqr, 0.80, 1.25), 0.80, 1.25).astype(np.float32)
        bias = np.clip(ref_med - c_med * gain, -0.06, 0.06).astype(np.float32)
        gains[cn] = (gain, bias)
    return gains


def build_chunk_inputs(
    clip: SynchronizedTeslaClip,
    rig: RectifiedCameraRig,
    ego_frames: List[dict],
    sample_indices: List[int],
    cam_names: List[str],
    out_w: int,
    out_h: int,
    valid_masks: Dict[str, np.ndarray],
    use_color_norm: bool = True,
) -> Tuple[dict, dict, np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """
    Build calibrated Instant-NuRec tensors in a chunk-local `ncore_world` frame anchored at
    `ego_frames[sample_indices[0]]` (`+X right, +Y down, +Z forward`).
    Also returns per-pixel valid scene boolean mask `(V*H*W,)` for post-forward egomask filtering.
    """
    ef0 = ego_frames[sample_indices[0]]
    ex0, ez0, psi0 = float(ef0["ex"]), float(ef0["ez"]), float(ef0["psi"])
    c0, s0 = math.cos(psi0), math.sin(psi0)

    # Proper rotation diag(-1, -1, +1) maps our_local (+X left, +Y up, +Z fwd) -> ncore (+X right, +Y down, +Z fwd)
    def our_world_to_ncore_local_pts(pw: np.ndarray) -> np.ndarray:
        dx = pw[..., 0] - ex0
        dz = pw[..., 2] - ez0
        xl = dx * c0 - dz * s0
        yl = pw[..., 1]
        zl = dx * s0 + dz * c0
        return np.stack([-xl, -yl, zl], axis=-1).astype(np.float32)

    def our_world_to_ncore_local_vec(vw: np.ndarray) -> np.ndarray:
        xl = vw[..., 0] * c0 - vw[..., 2] * s0
        yl = vw[..., 1]
        zl = vw[..., 0] * s0 + vw[..., 2] * c0
        return np.stack([-xl, -yl, zl], axis=-1).astype(np.float32)

    rgbs, c2ws, fovs, rays_all, d2d_all, cam_idxs, pix_masks = [], [], [], [], [], [], []
    front_gt_mid = None

    # Precompute per-camera unit rays in vehicle frame scaled cleanly to `(out_w, out_h)`
    sx = out_w / float(rig.rect_w)
    sy = out_h / float(rig.rect_h)
    cam_cache = {}
    for ci, cn in enumerate(cam_names):
        cm = rig.cams[cn]
        fx_o, fy_o = cm["fx"] * sx, cm["fy"] * sy
        cx_o, cy_o = cm["cx"] * sx, cm["cy"] * sy
        fov_w = 2.0 * math.atan2(out_w * 0.5, fx_o)
        fov_h = 2.0 * math.atan2(out_h * 0.5, fy_o)
        us = np.arange(out_w, dtype=np.float32) + 0.5
        vs = np.arange(out_h, dtype=np.float32) + 0.5
        gu, gv = np.meshgrid(us, vs)
        xn = (gu - cx_o) / fx_o
        yn = (gv - cy_o) / fy_o
        # In camera coords, z=1 ray direction normalized -> `d2d = 1 / sqrt(xn^2 + yn^2 + 1)`
        r_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
        r_norm = np.linalg.norm(r_cam, axis=-1, keepdims=True)
        r_cam_unit = r_cam / np.maximum(r_norm, 1e-6)
        d2d = r_cam_unit[..., 2:3].astype(np.float32)
        ray_veh_unit = (
            r_cam_unit[..., 0:1] * cm["r_vec"][None, None, :]
            + r_cam_unit[..., 1:2] * cm["d_vec"][None, None, :]
            + r_cam_unit[..., 2:3] * cm["f_vec"][None, None, :]
        ).astype(np.float32)
        cam_cache[cn] = {
            "ci": ci,
            "pos_v": cm["pos"].astype(np.float32),
            "r_v": cm["r_vec"].astype(np.float32),
            "d_v": cm["d_vec"].astype(np.float32),
            "f_v": cm["f_vec"].astype(np.float32),
            "fov": np.array([fov_w, fov_h], dtype=np.float32),
            "ray_v": ray_veh_unit,
            "d2d": d2d,
        }

    # Instant-NuRec requires camera_idxs grouped contiguously by camera: [0..0, 1..1, 2..2]
    frames_cache = {}
    for fi_pos, ei in enumerate(sample_indices):
        ef = ego_frames[ei]
        raw_frs, _ = clip.read_at(int(ef["f"]))
        frames_cache[fi_pos] = (ef, raw_frs)

    color_gains = (
        compute_cross_cam_color_norm(frames_cache, rig, cam_names, out_w, out_h, valid_masks)
        if use_color_norm
        else {cn: (np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)) for cn in cam_names}
    )

    for cn in cam_names:
        cc = cam_cache[cn]
        gain, bias = color_gains[cn]
        vm = valid_masks[cn]
        for fi_pos, ei in enumerate(sample_indices):
            ef, raw_frs = frames_cache[fi_pos]
            ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
            ce, se = math.cos(psi), math.sin(psi)

            def veh_to_our_world_vec(vv: np.ndarray) -> np.ndarray:
                return np.stack([
                    vv[..., 0] * ce + vv[..., 2] * se,
                    vv[..., 1],
                    -vv[..., 0] * se + vv[..., 2] * ce,
                ], axis=-1)

            def veh_to_our_world_pt(pv: np.ndarray) -> np.ndarray:
                w = veh_to_our_world_vec(pv)
                w[..., 0] += ex
                w[..., 2] += ez
                return w

            rect_bgr = rig.rectify_frame(cn, raw_frs[cn])
            if rect_bgr.shape[1] != out_w or rect_bgr.shape[0] != out_h:
                rect_bgr = cv2.resize(rect_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if cn != "front":
                rgb = np.clip(rgb * gain[None, None, :] + bias[None, None, :], 0.0, 1.0)
            if cn == "front" and fi_pos == len(sample_indices) // 2:
                front_gt_mid = (rgb * 255.0).astype(np.uint8)

            pos_w = veh_to_our_world_pt(cc["pos_v"])
            pos_n = our_world_to_ncore_local_pts(pos_w)
            r_n = our_world_to_ncore_local_vec(veh_to_our_world_vec(cc["r_v"]))
            d_n = our_world_to_ncore_local_vec(veh_to_our_world_vec(cc["d_v"]))
            f_n = our_world_to_ncore_local_vec(veh_to_our_world_vec(cc["f_v"]))

            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, 0] = r_n
            c2w[:3, 1] = d_n
            c2w[:3, 2] = f_n
            c2w[:3, 3] = pos_n

            ray_d_n = our_world_to_ncore_local_vec(veh_to_our_world_vec(cc["ray_v"]))
            ray_o_n = np.broadcast_to(pos_n[None, None, :], ray_d_n.shape).copy()
            rays6 = np.concatenate([ray_o_n, ray_d_n], axis=-1)

            rgbs.append(rgb)
            c2ws.append(c2w)
            fovs.append(cc["fov"])
            rays_all.append(rays6)
            d2d_all.append(cc["d2d"])
            cam_idxs.append(cc["ci"])
            pix_masks.append(vm)

    # Sanity assertion on frame 0 front camera!
    c2w0 = c2ws[0]
    assert -2.5 < c2w0[1, 3] < -0.5, f"Unexpected front cam Y in ncore frame: {c2w0[1, 3]:.3f} (expected ~ -1.4m)"
    assert c2w0[2, 2] > 0.85, f"Unexpected front cam +Z fwd alignment: {c2w0[:3, 2]}"

    tensors = {
        "rgb": torch.from_numpy(np.stack(rgbs, axis=0)).unsqueeze(0),
        "c2w": torch.from_numpy(np.stack(c2ws, axis=0)).unsqueeze(0),
        "fov": torch.from_numpy(np.stack(fovs, axis=0)).unsqueeze(0),
        "rays": torch.from_numpy(np.stack(rays_all, axis=0)).unsqueeze(0),
        "d2d": torch.from_numpy(np.stack(d2d_all, axis=0)).unsqueeze(0),
        "cam_idxs": torch.tensor(cam_idxs, dtype=torch.int64).unsqueeze(0),
    }
    base_pose = {"ex0": ex0, "ez0": ez0, "psi0": psi0}
    pix_valid_flat = np.stack(pix_masks, axis=0).reshape(-1)
    return tensors, base_pose, front_gt_mid, pix_valid_flat, color_gains


def anchor_chunk_road_to_y0(
    pos_w: np.ndarray,
    R_w: np.ndarray,
    sem: np.ndarray,
    op: np.ndarray,
    cam_id: np.ndarray,
    bp: dict,
    ego_frames: List[dict],
    sample_indices: List[int],
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Robust per-chunk semantic-road (`sem == 3`, `_SEMANTIC_ROAD`) `Y = 0` anchoring.
    Fits a conservative Huber vertical offset (`|dy| <= 0.35m`) + tiny longitudinal pitch
    correction (`|pitch| <= 1.2 deg`) on the reference camera (`cam_id == 0`, front) first,
    then aligns any auxiliary camera (`left_repeater` / `right_repeater`) residual vertical
    road bias to `Y = 0` so multi-view chunks never lift or double-layer the asphalt.
    """
    ex0, ez0, psi0 = bp["ex0"], bp["ez0"], bp["psi0"]
    c0, s0 = math.cos(psi0), math.sin(psi0)

    dx = pos_w[:, 0] - ex0
    dz = pos_w[:, 2] - ez0
    x_loc = dx * c0 - dz * s0
    z_loc = dx * s0 + dz * c0
    y_loc = pos_w[:, 1]

    # Prefer front reference camera (`cam_id == 0`) for chunk-level global vertical + pitch fit
    ref_cam = (cam_id == 0)
    road_sel = (
        ref_cam
        & (sem == 3)
        & (op >= 0.14)
        & (np.abs(x_loc) < 6.0)
        & (z_loc > -8.0)
        & (z_loc < 55.0)
        & (y_loc > -0.65)
        & (y_loc < 0.65)
    )
    if int(road_sel.sum()) < 400:
        road_sel = (
            (sem == 3)
            & (op >= 0.14)
            & (np.abs(x_loc) < 6.0)
            & (z_loc > -8.0)
            & (z_loc < 55.0)
            & (y_loc > -0.65)
            & (y_loc < 0.65)
        )
    if int(road_sel.sum()) < 400:
        road_sel = (
            (op >= 0.18)
            & (np.abs(x_loc) < 4.5)
            & (z_loc > -4.0)
            & (z_loc < 45.0)
            & (y_loc > -0.45)
            & (y_loc < 0.45)
        )
    if int(road_sel.sum()) < 200:
        return pos_w, R_w, 0.0, 0.0

    zs = z_loc[road_sel].astype(np.float64)
    ys = y_loc[road_sel].astype(np.float64)
    y0 = float(np.median(ys))
    k = 0.0
    if float(np.percentile(zs, 90) - np.percentile(zs, 10)) > 8.0:
        A = np.column_stack([np.ones_like(zs), zs])
        for _ in range(5):
            r = ys - (y0 + k * zs)
            delta = max(0.03, 1.4826 * float(np.median(np.abs(r))))
            w_h = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-6))
            Aw = A * w_h[:, None]
            sol, _, _, _ = np.linalg.lstsq(Aw, ys * w_h, rcond=None)
            y0, k = float(sol[0]), float(sol[1])

    max_slope = math.tan(math.radians(1.2))
    k = float(np.clip(k, -max_slope, max_slope))
    mad_flat = float(np.median(np.abs(ys - np.median(ys))))
    mad_tilt = float(np.median(np.abs(ys - (y0 + k * zs))))
    if mad_tilt >= mad_flat * 0.96:
        k = 0.0
        y0 = float(np.median(ys))

    y0 = float(np.clip(y0, -0.35, 0.35))
    alpha = math.atan(k)
    ca, sa = math.cos(alpha), math.sin(alpha)

    R_pitch_loc = np.array([
        [1.0, 0.0, 0.0],
        [0.0, ca, -sa],
        [0.0, sa, ca],
    ], dtype=np.float32)
    R_loc2w = np.array([
        [c0, 0.0, s0],
        [0.0, 1.0, 0.0],
        [-s0, 0.0, c0],
    ], dtype=np.float32)
    R_corr_w = (R_loc2w @ R_pitch_loc @ R_loc2w.T).astype(np.float32)

    anchor = np.array([ex0, 0.0, ez0], dtype=np.float32)
    pos_new = (pos_w - anchor[None, :]) @ R_corr_w.T + anchor[None, :]
    pos_new[:, 1] -= float(y0 * ca)
    R_new = np.einsum("ij,njk->nik", R_corr_w, R_w) if abs(alpha) > 1e-5 else R_w

    # Independently remove residual vertical road bias on auxiliary cameras (`cam_id > 0`)
    for cid in np.unique(cam_id):
        if int(cid) == 0:
            continue
        cm = cam_id == cid
        c_rd = cm & (sem == 3) & (op >= 0.14) & (pos_new[:, 1] > -0.65) & (pos_new[:, 1] < 0.65)
        if int(c_rd.sum()) >= 300:
            dy_aux = float(np.clip(np.median(pos_new[c_rd, 1]), -0.35, 0.35))
            pos_new[cm, 1] -= dy_aux

    # Gently settle near-ground semantic road splats to y ≈ -0.024m so their 2-sigma Gaussian tails
    # NEVER bleed upward onto Model Y's lower bumper, tires (y=0), or contact shadow (y=0.016m)
    rd_tight = (sem == 3) & (pos_new[:, 1] > -0.18) & (pos_new[:, 1] < 0.18)
    if rd_tight.any():
        pos_new[rd_tight, 1] = pos_new[rd_tight, 1] * 0.25 - 0.024

    return pos_new, R_new, y0, math.degrees(alpha)


def prune_corridor_floaters_gpu(
    pos_w: np.ndarray,
    scl: np.ndarray,
    op: np.ndarray,
    sem: np.ndarray,
    ego_frames: List[dict],
    device: torch.device,
    corridor_half_w: float = 1.28,
    corridor_y_lo: float = 0.10,
    corridor_y_hi: float = 2.55,
    max_needle_ratio: float = 6.5,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    GPU-accelerated TeslaCam Phase 1 cleanup:
      1. SEI Trajectory Corridor Floater Pruning (`--dehaze`): removes physically impossible
         airborne/near-bumper floaters inside the ego car's swept tunnel (`|lat|<1.28m, y∈[0.10, 2.55]m`,
         safely below overpasses at `y > 4.6m`).
      2. Near-tire/bumper low-opacity haze pruning (`y∈[0.02, 0.10]m` inside corridor).
      3. Precision Anti-Needle Filtering (`s_max / s_mid > max_needle_ratio`), preserving 100%
         of legitimate flat road/facade pancake surfels (`s_mid / s_min` untouched!) and softly
         clamping residual elongation (`s_max <= 4.2 * s_mid`) to suppress high-altitude streaking.
    """
    n = pos_w.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=bool), scl, {"corridor": 0, "bumper_haze": 0, "air_haze": 0, "needle": 0}

    # Subsample trajectory every ~0.4m (4 frames @ 36Hz) and extrapolate ±2.5m at both ends
    idx_sub = np.arange(0, len(ego_frames), 4)
    if idx_sub[-1] != len(ego_frames) - 1:
        idx_sub = np.append(idx_sub, len(ego_frames) - 1)
    tx_list = [float(ego_frames[i]["ex"]) for i in idx_sub]
    tz_list = [float(ego_frames[i]["ez"]) for i in idx_sub]
    tp_list = [float(ego_frames[i]["psi"]) for i in idx_sub]
    # Extend start backward and end forward by 2.5m so start/end car bodies are also cleared
    for sign, end_i in ((-1.0, 0), (+1.0, -1)):
        ex_e, ez_e, psi_e = tx_list[end_i], tz_list[end_i], tp_list[end_i]
        for step_m in (1.2, 2.4):
            nx = ex_e + sign * step_m * math.sin(psi_e)
            nz = ez_e + sign * step_m * math.cos(psi_e)
            if end_i == 0:
                tx_list.insert(0, nx); tz_list.insert(0, nz); tp_list.insert(0, psi_e)
            else:
                tx_list.append(nx); tz_list.append(nz); tp_list.append(psi_e)

    tx_t = torch.tensor(tx_list, device=device, dtype=torch.float32)
    tz_t = torch.tensor(tz_list, device=device, dtype=torch.float32)
    ct_t = torch.cos(torch.tensor(tp_list, device=device, dtype=torch.float32))
    st_t = torch.sin(torch.tensor(tp_list, device=device, dtype=torch.float32))

    x_lat = np.empty(n, dtype=np.float32)
    z_lon = np.empty(n, dtype=np.float32)
    chunk_sz = 200_000
    with torch.inference_mode():
        for k in range(0, n, chunk_sz):
            sl = slice(k, min(n, k + chunk_sz))
            px = torch.from_numpy(pos_w[sl, 0]).to(device)
            pz = torch.from_numpy(pos_w[sl, 2]).to(device)
            dx = px[:, None] - tx_t[None, :]
            dz = pz[:, None] - tz_t[None, :]
            d2 = dx * dx + dz * dz
            ni = torch.argmin(d2, dim=1)
            idx_r = torch.arange(px.shape[0], device=device)
            dx_n = dx[idx_r, ni]
            dz_n = dz[idx_r, ni]
            ct_n = ct_t[ni]
            st_n = st_t[ni]
            x_lat[sl] = (dx_n * ct_n - dz_n * st_n).cpu().numpy()
            z_lon[sl] = (dx_n * st_n + dz_n * ct_n).cpu().numpy()

    in_xy = (np.abs(x_lat) < corridor_half_w) & (np.abs(z_lon) < 2.6)
    py = pos_w[:, 1]
    # Protect grounded semantic road (`sem == 3`) below 0.22m so we never carve a hole in the center lane
    is_corr_floater = in_xy & (py <= corridor_y_hi) & (
        ((sem != 3) & (py >= corridor_y_lo))
        | ((sem == 3) & (py >= 0.22))
    )
    is_bumper_haze = in_xy & (py >= 0.02) & (py < corridor_y_lo) & ((sem != 3) | (op < 0.50))

    # Needle elongation ratio = s_max / s_mid (protects flat pancake surfels where s_mid / s_min is large!)
    s_sort = np.sort(scl, axis=1)
    s_mid = np.maximum(s_sort[:, 1], 1e-4)
    s_max = s_sort[:, 2]
    needle = s_max / s_mid
    max_nr = np.where(sem == 3, max_needle_ratio + 1.0, max_needle_ratio)
    is_needle = needle > max_nr

    # Airborne low-opacity giant haze blobs + saturated bloated discs (`s_mid >= 0.22m`) hovering over driving lanes
    is_air_haze = (py > 0.35) & (op < 0.14) & (s_max > 0.22)
    is_lane_bloated_disc = (
        (np.abs(x_lat) < 4.8)
        & (np.abs(z_lon) < 3.5)
        & (py >= 0.20)
        & (py <= 2.60)
        & (s_mid >= 0.22)
        & (s_max >= 0.27)
    )

    keep = (~is_corr_floater) & (~is_bumper_haze) & (~is_needle) & (~is_air_haze) & (~is_lane_bloated_disc)

    # Softly damp residual mild needles (`s_max > 4.2 * s_mid`) on kept splats to suppress oblique streaks
    scl_clean = scl.copy()
    damp_m = keep & (needle > 4.2)
    if damp_m.any():
        arg_max = np.argmax(scl_clean[damp_m], axis=1)
        cap_val = np.maximum(s_mid[damp_m] * 4.2, 0.02)
        rows = np.nonzero(damp_m)[0]
        scl_clean[rows, arg_max] = np.minimum(scl_clean[rows, arg_max], cap_val)

    # Cap road-level Gaussian footprint (`s_max <= 0.15m`) so near-ground splat 2-sigma tails
    # stay crisp and never bleed upward onto vehicle bumpers/wheels
    rd_cap_m = keep & (sem == 3) & (np.abs(py) < 0.25)
    if rd_cap_m.any():
        scl_clean[rd_cap_m] = np.minimum(scl_clean[rd_cap_m], 0.15)

    stats = {
        "corridor": int(is_corr_floater.sum()),
        "bumper_haze": int(is_bumper_haze.sum()),
        "air_haze": int(is_air_haze.sum()),
        "lane_bloated_disc": int(is_lane_bloated_disc.sum()),
        "needle": int(is_needle.sum()),
    }
    return keep, scl_clean, stats


def _voxel_select(pos_s: np.ndarray, score_s: np.ndarray, target_n: int, v_sizes=(0.08, 0.12, 0.16, 0.22, 0.30, 0.42)) -> np.ndarray:
    """Collision-free 21-bit spatial voxel thinning ranked by sharpness-aware quality score."""
    n = pos_s.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if n <= target_n:
        return np.arange(n, dtype=np.int64)
    order = np.argsort(-score_s)
    chosen = None
    for v_sz in v_sizes:
        qx = (np.floor(pos_s[:, 0] / v_sz).astype(np.int64) + (1 << 20)) & 0x1FFFFF
        qy = (np.floor(pos_s[:, 1] / v_sz).astype(np.int64) + (1 << 20)) & 0x1FFFFF
        qz = (np.floor(pos_s[:, 2] / v_sz).astype(np.int64) + (1 << 20)) & 0x1FFFFF
        keys = (qx << 42) | (qy << 21) | qz
        _, first_idx = np.unique(keys[order], return_index=True)
        keep = order[first_idx]
        if keep.shape[0] <= target_n * 1.15:
            chosen = keep
            break
    if chosen is None:
        chosen = order[:target_n]
    if chosen.shape[0] > target_n:
        sub = np.argsort(-score_s[chosen])[:target_n]
        chosen = chosen[sub]
    return chosen


def voxel_prune_gpu(
    pos: np.ndarray,
    scale: np.ndarray,
    quat_xyzw: np.ndarray,
    rgb: np.ndarray,
    opacity: np.ndarray,
    target_n: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified collision-free spatial voxel thinning reserving 40% budget for crisp road/ground surfels."""
    if pos.shape[0] <= target_n:
        return pos, scale, quat_xyzw, rgb, opacity
    # Sharpness-aware quality score: prefer compact opaque surfels over stretched or oversized blobs
    s_sort = np.sort(scale, axis=1)
    needle = s_sort[:, 2] / np.maximum(s_sort[:, 1], 1e-4)
    s_max = s_sort[:, 2]
    q_score = opacity / (1.0 + 0.14 * np.maximum(0.0, needle - 1.8) + 1.4 * np.maximum(0.0, s_max - 0.14))

    road_idx = np.nonzero(pos[:, 1] < 0.65)[0]
    up_idx = np.nonzero(pos[:, 1] >= 0.65)[0]
    road_cap = min(road_idx.shape[0], int(round(target_n * 0.40)))
    up_cap = min(up_idx.shape[0], target_n - road_cap)
    # Redistribute any unused budget so total stays close to `target_n`
    if road_cap + up_cap < target_n:
        extra_r = min(road_idx.shape[0] - road_cap, target_n - (road_cap + up_cap))
        road_cap += max(0, extra_r)
        extra_u = min(up_idx.shape[0] - up_cap, target_n - (road_cap + up_cap))
        up_cap += max(0, extra_u)

    sel_r = road_idx[_voxel_select(pos[road_idx], q_score[road_idx], road_cap, (0.07, 0.10, 0.13, 0.17, 0.23, 0.31))]
    sel_u = up_idx[_voxel_select(pos[up_idx], q_score[up_idx], up_cap, (0.10, 0.14, 0.18, 0.24, 0.32, 0.44))]
    chosen = np.concatenate([sel_r, sel_u], axis=0)
    print(f"[VoxelPrune] {pos.shape[0]:,} -> {chosen.shape[0]:,} static 3D Gaussians (road={sel_r.shape[0]:,}, above={sel_u.shape[0]:,})", flush=True)
    return pos[chosen], scale[chosen], quat_xyzw[chosen], rgb[chosen], opacity[chosen]


def build_sky_equirect_from_rays(sky_dirs_w: np.ndarray, sky_rgb: np.ndarray, W_p: int = 2048, H_p: int = 512) -> Tuple[np.ndarray, List[float]]:
    """Build smooth seamless sky dome directly from Instant-NuRec SKY-class rays in our viewer's Y-up world frame."""
    el_bins = np.linspace(-6.0, 64.0, 71)
    bin_rgb = np.zeros((70, 3), dtype=np.float64)
    bin_cnt = np.zeros((70,), dtype=np.float64)
    if sky_dirs_w.shape[0] > 50:
        d = sky_dirs_w / np.maximum(np.linalg.norm(sky_dirs_w, axis=1, keepdims=True), 1e-6)
        el_deg = np.degrees(np.arcsin(np.clip(d[:, 1], -1.0, 1.0)))
        bi = np.clip(((el_deg - (-6.0)) / 1.0).astype(np.int32), 0, 69)
        np.add.at(bin_rgb, bi, sky_rgb.astype(np.float64))
        np.add.at(bin_cnt, bi, 1.0)
    el_mid = (el_bins[:-1] + el_bins[1:]) * 0.5
    valid = bin_cnt > 12
    if valid.any():
        curve = np.zeros((70, 3), dtype=np.float32)
        for c in range(3):
            curve[:, c] = np.interp(el_mid, el_mid[valid], bin_rgb[valid, c] / bin_cnt[valid])
        obs_lum = float(curve.mean())
    else:
        obs_lum = 0.72
        curve = np.linspace([0.75, 0.78, 0.82], [0.55, 0.65, 0.78], 70).astype(np.float32)

    el_rows = np.linspace(64.0, -6.0, H_p, dtype=np.float32)
    pano = np.zeros((H_p, W_p, 3), dtype=np.float32)
    for c in range(3):
        pano[:, :, c] = np.interp(el_rows, el_mid, curve[:, c])[:, None]
    pano_u8 = np.clip(pano * 255.0, 0, 255).astype(np.uint8)
    hz_m = (el_mid >= 0.0) & (el_mid <= 8.0)
    hz_rgb = curve[hz_m].mean(axis=0) if hz_m.any() else np.array([0.75, 0.78, 0.82])
    fog_col = [round(float(np.clip(v, 0.04, 0.92)), 3) for v in hz_rgb]
    print(f"[SkyDome] Built {W_p}x{H_p} sky panorama (lum={obs_lum*255:.1f}) | inurec_fog_col={fog_col}", flush=True)
    return cv2.cvtColor(pano_u8, cv2.COLOR_RGB2BGR), fog_col


def render_splat_preview_cuda(
    pos: np.ndarray,
    rgb: np.ndarray,
    opacity: np.ndarray,
    eye_w: Tuple[float, float, float],
    tgt_w: Tuple[float, float, float],
    fog_col: List[float],
    W: int = 640,
    H: int = 360,
    fov_y: float = 52.0,
) -> np.ndarray:
    """Fast deterministic CUDA point-splat z-buffered preview for `inurec_audit.jpg`."""
    from renderer_gl import mat4_look_at, mat4_perspective
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    view = torch.from_numpy(mat4_look_at(eye_w, tgt_w).astype(np.float32)).to(dev)
    proj = torch.from_numpy(mat4_perspective(fov_y, W / float(H), 0.5, 220.0).astype(np.float32)).to(dev)
    vp = proj @ view

    pt = torch.from_numpy(pos).to(dev)
    ct = torch.from_numpy(rgb).to(dev)
    ones = torch.ones((pt.shape[0], 1), device=dev)
    ph = torch.cat([pt, ones], dim=1)
    pc = ph @ view.t()
    zc = -pc[:, 2]
    clip = ph @ vp.t()
    wc = torch.clamp(clip[:, 3], min=1e-5)
    px = (clip[:, 0] / wc * 0.5 + 0.5) * (W - 1)
    py = (0.5 - clip[:, 1] / wc * 0.5) * (H - 1)
    ok = (zc > 0.8) & (zc < 160.0) & (px >= 1) & (px < W - 1) & (py >= 1) & (py < H - 1)
    idx = torch.nonzero(ok, as_tuple=False).squeeze(1)
    bg = (np.array(fog_col, dtype=np.float32) * 255.0).clip(0, 255).astype(np.uint8)
    canvas = np.broadcast_to(bg[None, None, :], (H, W, 3)).copy()
    if idx.numel() == 0:
        return canvas
    # Sort far -> near for clean painter's order (3x3 splat for closer points)
    order = torch.argsort(zc[idx], descending=True)
    idx = idx[order]
    ix = torch.round(px[idx]).long().cpu().numpy()
    iy = torch.round(py[idx]).long().cpu().numpy()
    cols = (ct[idx].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    zs = zc[idx].cpu().numpy()
    for x, y, c, z in zip(ix, iy, cols, zs):
        if z < 18.0:
            canvas[max(0, y - 2) : min(H, y + 3), max(0, x - 2) : min(W, x + 3)] = c
        elif z < 45.0:
            canvas[max(0, y - 1) : min(H, y + 2), max(0, x - 1) : min(W, x + 2)] = c
        else:
            canvas[y, x] = c
    return canvas


def write_inurec_ply(path: str, pos: np.ndarray, scale: np.ndarray, quat_xyzw: np.ndarray, rgb: np.ndarray, opacity: np.ndarray):
    """Write standard 3DGS PLY (compatible with SuperSplat / 3DGUT)."""
    n = pos.shape[0]
    C0 = 0.28209479177387814
    f_dc = (rgb - 0.5) / C0
    log_s = np.log(np.clip(scale, 1e-4, 20.0))
    op_clip = np.clip(opacity, 1e-4, 1.0 - 1e-4)
    logit_o = np.log(op_clip / (1.0 - op_clip))
    # Standard 3DGS PLY stores rot_0..3 as wxyz
    rot_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
    dtype = np.dtype([
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ])
    arr = np.empty(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = pos[:, 0], pos[:, 1], pos[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    arr["opacity"] = logit_o
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = log_s[:, 0], log_s[:, 1], log_s[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = rot_wxyz[:, 0], rot_wxyz[:, 1], rot_wxyz[:, 2], rot_wxyz[:, 3]
    hdr = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(hdr.encode("ascii"))
        arr.tofile(f)


def write_packed_splats_bin(path: str, pos: np.ndarray, scale: np.ndarray, quat_xyzw: np.ndarray, rgb: np.ndarray, opacity: np.ndarray):
    """
    Pack N static 3D Gaussians into compact WebGL2 binary (N x 32 bytes):
      offset  0: pos (3 x float32 = 12 bytes)
      offset 12: scale (3 x float16 = 6 bytes)
      offset 18: pad (2 bytes)
      offset 20: quat_xyzw (4 x int8 = 4 bytes, normalized * 127)
      offset 24: rgba (4 x uint8 = 4 bytes)
      offset 28: pad (4 bytes)
    Total = 32 bytes/splat (`450K` splats = 14.4 MB).
    """
    n = pos.shape[0]
    buf = np.zeros((n, 32), dtype=np.uint8)
    buf[:, 0:12] = np.ascontiguousarray(pos.astype(np.float32)).view(np.uint8).reshape(n, 12)
    buf[:, 12:18] = np.ascontiguousarray(np.clip(scale, 0.004, 10.0).astype(np.float16)).view(np.uint8).reshape(n, 6)
    qn = np.clip(np.round(quat_xyzw * 127.0), -127, 127).astype(np.int8)
    buf[:, 20:24] = qn.view(np.uint8)
    rgba = np.concatenate([
        np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)[:, None],
    ], axis=1)
    buf[:, 24:28] = rgba
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", default="", help="Cached output/clip_cache/3dai_* directory")
    ap.add_argument("--default-jiaoda", action="store_true", help="Run on default_jiaoda scene and write to output/hd_rebake/")
    ap.add_argument("--model", choices=["pa-multiview", "pa-front"], default="pa-front")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--chunks", type=int, default=3, help="Number of overlapping 18-frame chunks")
    ap.add_argument("--max-splats", type=int, default=600000)
    ap.add_argument("--min-opacity", type=float, default=0.06)
    ap.add_argument("--egomask-dir", default=os.path.join(ROOT_DIR, "config", "egomasks"), help="Optional multi-clip egomask PNG folder")
    ap.add_argument("--no-egomask", action="store_true", help="Disable rect_mask/egomask output filtering")
    ap.add_argument("--no-dehaze", action="store_true", help="Disable SEI corridor floater & needle pruning")
    ap.add_argument("--no-anchor-road", action="store_true", help="Disable per-chunk semantic road Y=0 anchoring")
    ap.add_argument("--no-color-norm", action="store_true", help="Disable cross-camera input color normalization")
    ap.add_argument("--max-needle-ratio", type=float, default=6.5, help="Max allowed s_max/s_mid elongation ratio")
    ap.add_argument("--tag", default="", help="Optional output filename suffix for A/B testing")
    args = ap.parse_args()

    t_all = time.time()
    if args.default_jiaoda or not args.clip_dir:
        scene_path = os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json")
        out_dir = os.path.join(ROOT_DIR, "output", "hd_rebake")
    else:
        cdir = os.path.abspath(args.clip_dir)
        scene_path = os.path.join(cdir, "scene.json")
        out_dir = cdir

    scene = json.load(open(scene_path, "r", encoding="utf-8"))
    calib = json.load(open(os.path.join(ROOT_DIR, "config", "calibration.json"), "r", encoding="utf-8"))
    calib["cameras"]["left_repeater"]["pitch_deg"] = -10.4
    rig = RectifiedCameraRig(calib, rect_w=640, rect_h=480)

    profile = MODEL_PROFILES[args.model]
    cam_names = ["front"] if args.model == "pa-front" else ["front", "left_repeater", "right_repeater"]
    out_w, out_h = profile.frame_width, profile.frame_height
    n_frames_chunk = profile.n_frames_per_sample  # 18
    ckpt_path = args.ckpt or os.path.join(ROOT_DIR, "models", "instant-nurec", os.path.basename(profile.filename))
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    valid_masks = load_egomask_for_rig(
        rig,
        cam_names,
        out_w,
        out_h,
        egomask_dir="" if args.no_egomask else args.egomask_dir,
        erode_px=3,
    )
    if args.no_egomask:
        valid_masks = {cn: np.ones((out_h, out_w), dtype=bool) for cn in cam_names}
    else:
        mask_cov = {cn: round(float((~valid_masks[cn]).mean() * 100.0), 1) for cn in cam_names}
        print(f"[EgoMask] Loaded per-cam masked border % (dir={args.egomask_dir}): {mask_cov}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_instant_nurec_model(ckpt_path, device)
    scene_rescale = float(model.scene_rescale)

    ego_frames = scene["ego_frames"]
    n_ego = len(ego_frames)
    clip_path = scene["meta"]["clip_path"]
    clip = SynchronizedTeslaClip(clip_path)

    # Compute evenly overlapping chunk frame index windows covering the full clip
    n_chunks = max(1, int(args.chunks))
    chunk_windows = []
    if n_chunks == 1:
        chunk_windows.append(np.linspace(0, n_ego - 1, n_frames_chunk).round().astype(int).tolist())
    else:
        span = int(n_ego * 0.62)
        starts = np.linspace(0, max(0, n_ego - span), n_chunks).round().astype(int)
        for st in starts:
            ed = min(n_ego - 1, int(st) + span)
            chunk_windows.append(np.linspace(int(st), ed, n_frames_chunk).round().astype(int).tolist())

    all_pos, all_scl, all_q, all_rgb, all_op, all_sem = [], [], [], [], [], []
    all_sky_dirs, all_sky_rgb = [], []
    front_gt_vis = None
    t_fwd_total = 0.0
    egomask_pruned_total = 0
    chunk_anchor_logs = []
    last_color_gains = {}
    torch.cuda.reset_peak_memory_stats()

    try:
        for ci, s_idx in enumerate(chunk_windows):
            t_prep = time.time()
            tensors, bp, fg_mid, pix_valid_flat, color_gains = build_chunk_inputs(
                clip,
                rig,
                ego_frames,
                s_idx,
                cam_names,
                out_w,
                out_h,
                valid_masks,
                use_color_norm=(not args.no_color_norm),
            )
            last_color_gains = {
                cn: {"gain": [round(float(v), 3) for v in g], "bias": [round(float(v), 3) for v in b]}
                for cn, (g, b) in color_gains.items()
            }
            if ci == 0 and fg_mid is not None:
                front_gt_vis = fg_mid
            rgb_t = tensors["rgb"].to(device)
            c2w_t = tensors["c2w"].to(device).clone()
            c2w_t[:, :, :3, 3] *= scene_rescale
            fov_t = tensors["fov"].to(device)
            rays_t = tensors["rays"].to(device)
            d2d_t = tensors["d2d"].to(device)
            cidx_t = tensors["cam_idxs"].to(device)

            t_f0 = time.time()
            with torch.inference_mode():
                out = model(rgb_t, c2w_t, fov_t, rays_t, d2d_t, cidx_t, retain_features=False)
            torch.cuda.synchronize()
            dt_f = time.time() - t_f0
            t_fwd_total += dt_f
            print(f"[Instant-NuRec] Chunk {ci+1}/{n_chunks} ({len(s_idx)*len(cam_names)} views @ {out_w}x{out_h}): prep={t_f0-t_prep:.2f}s | FORWARD={dt_f:.2f}s!", flush=True)

            # Extract predictions (batch=0)
            pos_n = out.positions[0].reshape(-1, 3).float().cpu().numpy()
            rot_wxyz = out.rotations[0].reshape(-1, 4).float().cpu().numpy()
            scl = out.scales[0].reshape(-1, 3).float().cpu().numpy()
            op = out.densities[0].reshape(-1).float().cpu().numpy()
            col = out.rgb[0].reshape(-1, 3).float().cpu().numpy()
            sem_grid = out.semantic_class[0].cpu().numpy().astype(np.uint8)  # (V, H, W)
            sem = sem_grid.reshape(-1)
            ray_o_n = rays_t[0, ..., :3].reshape(-1, 3).float().cpu().numpy()
            ray_d_n = rays_t[0, ..., 3:].reshape(-1, 3).float().cpu().numpy()
            cam_dist = np.linalg.norm(pos_n - ray_o_n, axis=1)
            # Per-pixel camera index (0 = front reference, 1/2 = repeaters)
            cam_id_full = np.repeat(tensors["cam_idxs"][0].numpy(), out_h * out_w)

            # 2D semantic boundary dilation per view: kills moving-car smear halos (`sem==4`),
            # sky-branch bleed (`sem==2`), and ego-body halos (`sem==1`) across ALL lanes!
            k_mov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            k_sky = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            k_ego = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            halo_bad = np.zeros_like(sem_grid, dtype=bool)
            for vi in range(sem_grid.shape[0]):
                sg = sem_grid[vi]
                m_mov = cv2.dilate((sg == 4).astype(np.uint8), k_mov) > 0
                m_sky = cv2.dilate((sg == 2).astype(np.uint8), k_sky) > 0
                m_ego = cv2.dilate((sg == 1).astype(np.uint8), k_ego) > 0
                # Never dilate sky/mov downward into clean road (`sg == 3`) except tight mov border
                m_mov_tight = cv2.dilate((sg == 4).astype(np.uint8), k_ego) > 0
                halo_bad[vi] = m_ego | (m_sky & (sg != 3)) | (m_mov & (sg != 3)) | (m_mov_tight & (sg == 3))
            halo_bad_flat = halo_bad.reshape(-1)

            # Apply camera-0 (front) canonical->ISP white balance transform safely
            aff0 = out.affine_matrix[0, 0].float().cpu().numpy()  # (3, 4)
            col_isp = np.clip(col @ aff0[:, :3].T + aff0[:, 3][None, :], 0.0, 1.0)
            # Blend conservatively in case extreme affine shift occurs on out-of-distribution lens
            col = np.clip(0.55 * col + 0.45 * col_isp, 0.0, 1.0)

            # Proper rotation matrix `R_n_to_world`: first diag(-1, -1, +1) to our_local, then Ry(psi0) to our_world!
            ex0, ez0, psi0 = bp["ex0"], bp["ez0"], bp["psi0"]
            c0, s0 = math.cos(psi0), math.sin(psi0)
            R_n2w = np.array([
                [-c0, 0.0, s0],
                [0.0, -1.0, 0.0],
                [s0, 0.0, c0],
            ], dtype=np.float32)

            # Collect sky rays (`sem == 2` = SKY) for seamless sky panorama
            sky_m = (sem == 2) & pix_valid_flat & np.isfinite(ray_d_n).all(axis=1) & np.isfinite(col).all(axis=1)
            if sky_m.any():
                sd_sub = ray_d_n[sky_m][::4] @ R_n2w.T
                sc_sub = col[sky_m][::4]
                all_sky_dirs.append(sd_sub)
                all_sky_rgb.append(sc_sub)

            # Keep ONLY finite static environment Gaussians (exclude EGO=1, SKY=2, MOVABLE=4, near-lens <3.2m hood/wiper, and egomask pixels)
            # Check max(scale) > 0.005 so flat pancake road/asphalt Gaussians are NEVER discarded!
            base_ok = (
                np.isfinite(pos_n).all(axis=1)
                & np.isfinite(scl).all(axis=1)
                & np.isfinite(op)
                & (sem != 1) & (sem != 2) & (sem != 4)
                & (cam_dist >= 3.2)
                & (op >= args.min_opacity)
                & (scl.max(axis=1) < 3.5)
                & (scl.max(axis=1) > 0.005)
            )
            egomask_pruned_total += int((base_ok & ((~pix_valid_flat) | halo_bad_flat)).sum())
            ok = base_ok & pix_valid_flat & (~halo_bad_flat)
            pos_n = pos_n[ok]
            rot_wxyz = rot_wxyz[ok]
            scl = scl[ok]
            op = op[ok]
            col = col[ok]
            sem = sem[ok]
            cam_id = cam_id_full[ok]

            # Transform back to our global viewer world frame (+X left, +Y up, +Z fwd)
            pos_w = pos_n @ R_n2w.T
            pos_w[:, 0] += ex0
            pos_w[:, 2] += ez0
            # Filter crazy far-away background spikes & underground artifacts
            dist_xz = np.hypot(pos_w[:, 0] - ex0, pos_w[:, 2] - ez0)
            keep_m = (dist_xz < 135.0) & (pos_w[:, 1] > -1.2) & (pos_w[:, 1] < 48.0)
            pos_w, rot_wxyz, scl, op, col, sem, cam_id = (
                pos_w[keep_m], rot_wxyz[keep_m], scl[keep_m], op[keep_m], col[keep_m], sem[keep_m], cam_id[keep_m]
            )

            R_g = quat_wxyz_to_rotmat(rot_wxyz)
            R_w = np.einsum("ij,njk->nik", R_n2w, R_g)

            if not args.no_anchor_road:
                pos_w, R_w, dy_m, dpitch_deg = anchor_chunk_road_to_y0(pos_w, R_w, sem, op, cam_id, bp, ego_frames, s_idx)
                chunk_anchor_logs.append({"chunk": ci, "dy_m": round(dy_m, 4), "dpitch_deg": round(dpitch_deg, 3)})
                print(
                    f"  -> kept {pos_w.shape[0]:,} static Gaussians | road_anchor dy={dy_m:+.4f}m pitch={dpitch_deg:+.2f}deg | y=[{pos_w[:,1].min():.2f},{pos_w[:,1].max():.2f}]m",
                    flush=True,
                )
            else:
                print(f"  -> kept {pos_w.shape[0]:,} static Gaussians | y_range=[{pos_w[:,1].min():.2f}, {pos_w[:,1].max():.2f}]m | sky_px={int(sky_m.sum()):,}", flush=True)

            q_xyzw_w = rotmat_to_quat_xyzw(R_w)

            all_pos.append(pos_w)
            all_scl.append(scl)
            all_q.append(q_xyzw_w)
            all_rgb.append(col)
            all_op.append(op)
            all_sem.append(sem)
    finally:
        clip.close()

    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    pos_m = np.concatenate(all_pos, axis=0)
    scl_m = np.concatenate(all_scl, axis=0)
    q_m = np.concatenate(all_q, axis=0)
    rgb_m = np.concatenate(all_rgb, axis=0)
    op_m = np.concatenate(all_op, axis=0)
    sem_m = np.concatenate(all_sem, axis=0)
    raw_count_pre_dehaze = int(pos_m.shape[0])

    dehaze_stats = {"corridor": 0, "bumper_haze": 0, "air_haze": 0, "needle": 0}
    if not args.no_dehaze:
        t_dh = time.time()
        keep_dh, scl_clean, dehaze_stats = prune_corridor_floaters_gpu(
            pos_m,
            scl_m,
            op_m,
            sem_m,
            ego_frames,
            device=device,
            max_needle_ratio=args.max_needle_ratio,
        )
        pos_m = pos_m[keep_dh]
        scl_m = scl_clean[keep_dh]
        q_m = q_m[keep_dh]
        rgb_m = rgb_m[keep_dh]
        op_m = op_m[keep_dh]
        sem_m = sem_m[keep_dh]
        print(
            f"[Dehaze+AntiNeedle] {raw_count_pre_dehaze:,} -> {pos_m.shape[0]:,} in {time.time()-t_dh:.2f}s | "
            f"corridor={dehaze_stats['corridor']:,} bumper={dehaze_stats['bumper_haze']:,} "
            f"air_haze={dehaze_stats['air_haze']:,} needle={dehaze_stats['needle']:,}",
            flush=True,
        )

    pos_f, scl_f, q_f, rgb_f, op_f = voxel_prune_gpu(pos_m, scl_m, q_m, rgb_m, op_m, args.max_splats)

    # Measure final anchored road elevation stats for meta audit
    rd_chk = (pos_f[:, 1] > -0.45) & (pos_f[:, 1] < 0.45)
    road_y_med = float(np.median(pos_f[rd_chk, 1])) if rd_chk.any() else 0.0
    road_y_std = float(np.std(pos_f[rd_chk, 1])) if rd_chk.any() else 0.0

    sky_dirs_cat = np.concatenate(all_sky_dirs, axis=0) if all_sky_dirs else np.zeros((0, 3), dtype=np.float32)
    sky_rgb_cat = np.concatenate(all_sky_rgb, axis=0) if all_sky_rgb else np.zeros((0, 3), dtype=np.float32)
    sky_bgr, fog_col = build_sky_equirect_from_rays(sky_dirs_cat, sky_rgb_cat)

    sfx = f"_{args.tag}" if args.tag else ""
    p_bin = os.path.join(out_dir, f"inurec_splats{sfx}.bin")
    p_ply = os.path.join(out_dir, f"inurec_scene{sfx}.ply")
    p_sky = os.path.join(out_dir, f"inurec_sky_pano{sfx}.png")
    p_meta = os.path.join(out_dir, f"inurec_meta{sfx}.json")
    p_audit = os.path.join(out_dir, f"inurec_audit{sfx}.jpg")

    write_packed_splats_bin(p_bin, pos_f, scl_f, q_f, rgb_f, op_f)
    write_inurec_ply(p_ply, pos_f, scl_f, q_f, rgb_f, op_f)
    cv2.imwrite(p_sky, sky_bgr)

    # 4-panel visual audit sheet
    mid_ef = ego_frames[len(ego_frames) // 2]
    mex, mez, mpsi = float(mid_ef["ex"]), float(mid_ef["ez"]), float(mid_ef["psi"])
    mc, ms = math.cos(mpsi), math.sin(mpsi)
    def l2w(lx, ly, lz):
        return (mex + lx * mc + lz * ms, ly, mez - lx * ms + lz * mc)

    eye_chase = l2w(-3.8, 7.2, -13.0)
    tgt_chase = l2w(0.0, 1.2, 22.0)
    eye_front = l2w(0.0, 1.5, 0.5)
    tgt_front = l2w(0.0, 1.2, 30.0)
    eye_top = l2w(0.0, 68.0, -4.0)
    tgt_top = l2w(0.0, 0.0, 16.0)

    p1 = cv2.resize(front_gt_vis, (640, 360), interpolation=cv2.INTER_AREA) if front_gt_vis is not None else np.zeros((360, 640, 3), dtype=np.uint8)
    p2 = render_splat_preview_cuda(pos_f, rgb_f, op_f, eye_front, tgt_front, fog_col, 640, 360, 50.0)
    p3 = render_splat_preview_cuda(pos_f, rgb_f, op_f, eye_chase, tgt_chase, fog_col, 640, 360, 52.0)
    p4 = render_splat_preview_cuda(pos_f, rgb_f, op_f, eye_top, tgt_top, fog_col, 640, 360, 56.0)

    def lbl(im, txt):
        o = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.rectangle(o, (0, 0), (540, 28), (14, 18, 26), -1)
        cv2.putText(o, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (95, 240, 255), 1, cv2.LINE_AA)
        return o

    sheet = np.vstack([
        np.hstack([lbl(p1, "1. Real F:\\TeslaCam Front GT"), lbl(p2, f"2. Instant-NuRec ({args.model}) Front 3DGS")]),
        np.hstack([lbl(p3, "3. Elevated FSD Chase-Cam (True 3DGS, No Box Walls!)"), lbl(p4, f"4. Bird's-Eye Top-Down ({pos_f.shape[0]:,} splats)")]),
    ])
    cv2.imwrite(p_audit, sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])

    meta = {
        "model": args.model,
        "cameras": cam_names,
        "chunks": n_chunks,
        "splat_bin": p_bin,
        "splat_ply": p_ply,
        "sky_pano": p_sky,
        "audit_jpg": p_audit,
        "num_splats_raw": raw_count_pre_dehaze,
        "num_splats": int(pos_f.shape[0]),
        "bin_size_mb": round(os.path.getsize(p_bin) / 1e6, 2),
        "inurec_fog_col": fog_col,
        "road_y_median_m": round(road_y_med, 4),
        "road_y_std_m": round(road_y_std, 4),
        "phase1_cleanup": {
            "egomask_enabled": not args.no_egomask,
            "egomask_pruned": egomask_pruned_total,
            "anchor_road_enabled": not args.no_anchor_road,
            "chunk_anchors": chunk_anchor_logs,
            "dehaze_enabled": not args.no_dehaze,
            "dehaze_pruned": dehaze_stats,
            "max_needle_ratio": args.max_needle_ratio,
            "color_norm_enabled": not args.no_color_norm,
            "color_norm_gains": last_color_gains,
        },
        "forward_sec_total": round(t_fwd_total, 2),
        "total_sec": round(time.time() - t_all, 1),
        "peak_vram_gb": round(peak_gb, 2),
    }
    with open(p_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[INSTANT_NUREC_OK] meta={p_meta} | splats={pos_f.shape[0]:,} ({meta['bin_size_mb']} MB) | fwd={t_fwd_total:.2f}s | total={meta['total_sec']}s | vram={peak_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
