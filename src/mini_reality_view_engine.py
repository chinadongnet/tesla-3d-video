"""
Route A Engine (`src/mini_reality_view_engine.py`): `mini-reality-view` Paradigm for 4-Camera TeslaCam
  1. `HeroModelYSpriteRenderer` (ModernGL, zero DGGT deps):
     Renders our high-poly Deep Blue Metallic Tesla Model Y with spinning/steering 20" wheels
     and glowing red taillights/brake lights + exact linear depth buffer.
  2. `CleanedChaseSplatBuilder`:
     - Homogeneous 3-stream `MetaVGGT-1B` (`front` 16 keyframes, `left_repeater` 10, `right_repeater` 10)
       metric-aligned via full-rank 6-DoF Frame-Triad `Sim(3)` SVD to `36 Hz` SEI world meters
       (`X left, Y up, Z forward`), with `SegFormer-B2` road-plane `Y=0` anchoring.
     - Exact `mini-reality-view --clean` rules:
       * Pure black `(0, 0, 0)` background (no sky fill -> eliminates white halo lace).
       * Sobel relative depth-discontinuity flying-pixel culling (`|∇d|/max(d,0.5) > 0.085`) + bottom-20% confidence cull.
       * Ego-slot (`|x_v|<1.35, -3.0<z_v<2.6`) and tail-corridor (`|x_v|<1.9, -8.0<z_v<-2.3`) culling.
       * Dynamic actor separation (`CS_CAR/TRUCK/BUS/MOTORCYCLE/BICYCLE/PERSON/RIDER`) rendered per frame
         from the nearest keyframe timestamp so moving cars stay solid and smear-free.
     - Low chase camera (`eye_local=(0.0, 2.45, -7.5)`, `tgt_local=(steer_shift, 1.15, 18.0)`, `fov=54°`, `832×480`).
     - Composites crisp Deep Blue Model Y sprite with depth occlusion.
  3. `WanVACECausVidSynthesizer`:
     - Loads `models/Wan2.1-VACE-1.3B-diffusers` (`AutoencoderKLWan` fp32 + `WanVACEPipeline` bf16).
     - Exact CausVid LoRA key-remapping merge (`Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors`
       into diffusers `WanVACETransformer3DModel` base blocks, additive `lora_up @ lora_down` + `diff` + `diff_b`).
     - Supports both VACE mask conventions:
       * `reactive_scene_lock_ego`: `mask=0` on Blue Model Y only, `mask=255` elsewhere.
       * `inpaint_holes_lock_ego`: `mask=0` on Blue Model Y and observed dense splats (`alpha > 0.55`),
         `mask=255` on black holes & thin edges.
     - Optional crisp eroded-feather ego re-composite so Model Y bodywork & taillights stay razor-sharp
       while keeping VACE's natural asphalt contact shadow & reflections.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import moderngl
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
import torch.nn.functional as F

from camera_rectify import RectifiedCameraRig
from fsd_renderer import mat4_pos_yaw_scale, mat4_wheel_in_world
from gs4d_rasterizer import build_drone_camera_dict, normals_to_quats_np, rasterize_gaussians_cuda
from live_clip_engine import _integrate_clip_spine_and_ego
from neural_route1_models import MetaVGGT3DWorld
from real3d_reconstruct import CS_ROAD, CS_SIDEWALK, CS_SKY, DYNAMIC_CS_IDS
from renderer_gl import mat4_look_at, mat4_perspective
from sei_parser import SynchronizedTeslaClip
from tesla_model import build_tesla_model


# =============================================================================
# 1. HEADLESS MODERNGL HERO DEEP BLUE MODEL Y SPRITE RENDERER
# =============================================================================

_HERO_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_nrm;
uniform mat4 u_model;
uniform mat4 u_mvp;
out vec3 v_world_pos;
out vec3 v_world_nrm;
void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    v_world_nrm = mat3(u_model) * in_nrm;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

_HERO_FS = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_nrm;
out vec4 fragColor;

uniform vec3 u_cam_pos;
uniform vec3 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform float u_clearcoat;
uniform vec3 u_emissive;

void main() {
    vec3 N = normalize(v_world_nrm);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(vec3(-0.46, 0.82, 0.34));
    vec3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float fresnel = pow(1.0 - ndv, 4.0);
    vec3 R = reflect(-V, N);
    vec3 env_col = mix(vec3(0.22, 0.23, 0.26), vec3(0.76, 0.81, 0.88), smoothstep(-0.08, 0.45, R.y));
    float hemi = 0.56 + 0.44 * clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    float ground_ao = smoothstep(0.04, 0.48, v_world_pos.y) * 0.26 + 0.74;
    float spec = pow(ndh, mix(16.0, 110.0, 1.0 - u_roughness)) * (0.20 + 0.46 * u_metallic + 0.42 * u_clearcoat);
    vec3 col = mix(u_base_color * (0.72 * hemi + 0.48 * ndl) * ground_ao, env_col * (0.55 + 0.45 * u_base_color),
                   clamp((0.06 + 0.32 * fresnel) * u_clearcoat + 0.12 * u_metallic, 0.0, 0.50)) + vec3(spec) + u_emissive;
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


class HeroModelYSpriteRenderer:
    """Renders our high-poly Deep Blue Metallic Tesla Model Y with exact camera linear depth."""

    def __init__(self, width: int = 832, height: int = 480):
        self.w = int(width)
        self.h = int(height)
        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog = self.ctx.program(vertex_shader=_HERO_VS, fragment_shader=_HERO_FS)
        self.fbo_col = self.ctx.texture((self.w, self.h), 4, dtype="f4")
        self.fbo_dep = self.ctx.depth_texture((self.w, self.h))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.fbo_col], depth_attachment=self.fbo_dep)

        tesla = build_tesla_model()
        self.wheel_positions = tesla["wheel_positions"]
        self.static_vaos = []
        for pk, (v, n, f) in tesla["static_parts"].items():
            if len(v) == 0:
                continue
            buf = np.ascontiguousarray(np.hstack([v, n]).astype(np.float32))
            idx = np.ascontiguousarray(f.astype(np.uint32).ravel())
            vbo = self.ctx.buffer(buf.tobytes())
            ibo = self.ctx.buffer(idx.tobytes())
            vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "in_pos", "in_nrm")], ibo)
            self.static_vaos.append((pk, vao))

        self.wheel_vaos: Dict[str, List[Tuple[str, moderngl.VertexArray]]] = {"left": [], "right": []}
        for side, parts in tesla["wheel_meshes"].items():
            for pk, (v, n, f) in parts.items():
                if len(v) == 0:
                    continue
                buf = np.ascontiguousarray(np.hstack([v, n]).astype(np.float32))
                idx = np.ascontiguousarray(f.astype(np.uint32).ravel())
                vbo = self.ctx.buffer(buf.tobytes())
                ibo = self.ctx.buffer(idx.tobytes())
                vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "in_pos", "in_nrm")], ibo)
                self.wheel_vaos[side].append((pk, vao))

        self.specs = {
            "body": ([0.042, 0.152, 0.425], 0.62, 0.15, 1.00, [0.004, 0.015, 0.048]),
            "glass": ([0.040, 0.058, 0.090], 0.18, 0.04, 1.00, [0.0, 0.0, 0.0]),
            "trim": ([0.062, 0.068, 0.078], 0.24, 0.34, 0.32, [0.0, 0.0, 0.0]),
            "plate": ([0.17, 0.68, 0.35], 0.08, 0.34, 0.30, [0.01, 0.04, 0.02]),
            "headlights": ([0.95, 0.98, 1.00], 0.10, 0.10, 0.90, [1.15, 1.25, 1.45]),
            "taillights": ([0.62, 0.04, 0.04], 0.10, 0.14, 0.85, [0.85, 0.05, 0.04]),
            "blinker_l": ([0.24, 0.16, 0.06], 0.10, 0.15, 0.70, [0.0, 0.0, 0.0]),
            "blinker_r": ([0.24, 0.16, 0.06], 0.10, 0.15, 0.70, [0.0, 0.0, 0.0]),
            "tire": ([0.075, 0.080, 0.090], 0.0, 0.82, 0.0, [0.0, 0.0, 0.0]),
            "rim": ([0.20, 0.22, 0.26], 0.86, 0.22, 0.68, [0.0, 0.0, 0.0]),
            "caliper": ([0.76, 0.10, 0.10], 0.35, 0.28, 0.72, [0.0, 0.0, 0.0]),
        }

    def render_ego(
        self,
        ef: dict,
        wheel_spin: float,
        eye_w: Tuple[float, float, float],
        tgt_w: Tuple[float, float, float],
        fov_y_deg: float = 54.0,
        steer_ratio: float = 14.5,
        near: float = 0.4,
        far: float = 240.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        view = mat4_look_at(eye_w, tgt_w, (0.0, 1.0, 0.0))
        proj = mat4_perspective(fov_y_deg, self.w / float(self.h), near, far)
        vp = proj @ view

        ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
        m_ego = mat4_pos_yaw_scale(ex, 0.0, ez, psi, 1.0)
        self.prog["u_cam_pos"].value = tuple(float(v) for v in eye_w)

        def _draw(vao, model_m, pk):
            bc, met, rgh, cc, em = self.specs.get(pk, ([0.5, 0.5, 0.5], 0.2, 0.4, 0.3, [0.0, 0.0, 0.0]))
            if pk == "taillights" and ef.get("brk"):
                em = [2.25, 0.12, 0.06]
            self.prog["u_model"].write(np.ascontiguousarray(model_m.T.astype(np.float32)).tobytes())
            self.prog["u_mvp"].write(np.ascontiguousarray((vp @ model_m).T.astype(np.float32)).tobytes())
            self.prog["u_base_color"].value = tuple(bc)
            self.prog["u_metallic"].value = float(met)
            self.prog["u_roughness"].value = float(rgh)
            self.prog["u_clearcoat"].value = float(cc)
            self.prog["u_emissive"].value = tuple(em)
            vao.render()

        for pk, vao in self.static_vaos:
            _draw(vao, m_ego, pk)

        steer_rad = -math.radians(float(ef.get("steer", 0.0)) / steer_ratio)
        for wk, (lx, ly, lz, sgn, is_front) in self.wheel_positions.items():
            sk = "left" if sgn > 0 else "right"
            m_spin = mat4_wheel_in_world(ex, ez, psi, lx, ly, lz, steer_rad if is_front else 0.0, wheel_spin)
            m_fix = mat4_wheel_in_world(ex, ez, psi, lx, ly, lz, steer_rad if is_front else 0.0, 0.0)
            for pk, vao in self.wheel_vaos[sk]:
                _draw(vao, m_fix if pk == "caliper" else m_spin, pk)

        rgba = np.frombuffer(self.fbo_col.read(), dtype=np.float32).reshape(self.h, self.w, 4)
        dep_ndc = np.frombuffer(self.fbo_dep.read(), dtype=np.float32).reshape(self.h, self.w)
        rgba = np.flipud(rgba).copy()
        dep_ndc = np.flipud(dep_ndc).copy()
        z_ndc = dep_ndc * 2.0 - 1.0
        lin_z = (2.0 * near * far) / np.maximum(far + near - z_ndc * (far - near), 1e-4)
        lin_z = np.where(rgba[:, :, 3] > 0.05, lin_z, far)
        return rgba[:, :, :3], rgba[:, :, 3], lin_z

    def release(self):
        self.fbo.release()
        self.fbo_col.release()
        self.fbo_dep.release()
        self.ctx.release()


# =============================================================================
# 2. CLEANED LOW-CHASE 3DGS CONTROL BUILDER (`mini-reality-view --clean`)
# =============================================================================

def _solve_frame_triad_sim3(
    c2w: np.ndarray,
    views: List[dict],
    pts_vg: np.ndarray,
    conf: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Full-rank 6-DoF Frame-Triad `Sim(3)` SVD aligning VGGT-1B camera bases + centers
    to exact metric SEI world coordinates (`X left, Y up, Z forward`).
    """
    S = len(views)
    c_vg = c2w[:, :3, 3].astype(np.float64)
    c_gt = np.stack([v["cam_pos_w"] for v in views]).astype(np.float64)

    # Metric scale from pairwise camera-center distances (fallback: road-plane height)
    ratios = []
    if S >= 2:
        for i in range(S):
            for j in range(i + 1, S):
                d_gt = float(np.linalg.norm(c_gt[i] - c_gt[j]))
                d_vg = float(np.linalg.norm(c_vg[i] - c_vg[j]))
                if d_gt > 0.8 and d_vg > 1e-4:
                    ratios.append(d_gt / d_vg)
    if ratios:
        s_scale = float(np.median(ratios))
    else:
        # Parked / minimal motion fallback via ground plane camera height
        h_ratios = []
        for i, v in enumerate(views):
            rd = v["road_mask"] & v["valid_mask"]
            if np.count_nonzero(rd) > 100:
                ys = pts_vg[i][rd][:, 1]
                h_vg = float(np.median(ys) - c_vg[i, 1])
                if abs(h_vg) > 0.05:
                    h_ratios.append(float(v["cam_pos_w"][1]) / abs(h_vg))
        s_scale = float(np.median(h_ratios)) if h_ratios else 10.0
    s_scale = float(np.clip(s_scale, 0.2, 200.0))

    # Build paired directional triads (camera right, down, forward) weighted strongly
    src_vecs = []
    dst_vecs = []
    for i, v in enumerate(views):
        R_cv = c2w[i, :3, :3].astype(np.float64)
        # OpenCV camera axes in VGGT world: col0=right, col1=down, col2=forward
        for col_idx, dst_key in ((0, "cam_r_w"), (1, "cam_d_w"), (2, "cam_f_w")):
            src_vecs.append(R_cv[:, col_idx])
            dst_vecs.append(v[dst_key])
    A = np.stack(src_vecs, axis=0)  # (3S, 3)
    B = np.stack(dst_vecs, axis=0)  # (3S, 3)
    H_mat = A.T @ B
    U, _, Vt = np.linalg.svd(H_mat)
    R_align = Vt.T @ U.T
    if np.linalg.det(R_align) < 0:
        Vt[-1, :] *= -1.0
        R_align = Vt.T @ U.T

    t_align = np.mean(c_gt - (c_vg * s_scale) @ R_align.T, axis=0)
    return s_scale, R_align, t_align


def _build_chase_pose(
    ef: dict,
    eye_local: Tuple[float, float, float] = (0.0, 2.45, -7.5),
    tgt_local: Tuple[float, float, float] = (0.0, 1.15, 18.0),
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
    steer_shift = float(np.clip(-float(ef.get("steer", 0.0)) * 0.015, -0.8, 0.8))
    tl = (tgt_local[0] + steer_shift, tgt_local[1], tgt_local[2])
    c, s = math.cos(psi), math.sin(psi)
    eye_w = (ex + eye_local[0] * c + eye_local[2] * s, eye_local[1], ez - eye_local[0] * s + eye_local[2] * c)
    tgt_w = (ex + tl[0] * c + tl[2] * s, tl[1], ez - tl[0] * s + tl[2] * c)
    return eye_w, tgt_w


class CleanedChaseSplatBuilder:
    """
    Reconstructs a metric 3-stream VGGT-1B 3DGS world from real 4-camera `F:\\TeslaCam`,
    applies `mini-reality-view --clean` filtering (pure black bg, depth-edge cull,
    ego-slot & tail-corridor cull, dynamic actor separation), and renders `832×480`
    low chase-view control frames + embedded Deep Blue Metallic Model Y sprite.
    """

    def __init__(self, project_root: str, device: str = "cuda", width: int = 832, height: int = 480):
        self.project_root = project_root
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.width = int(width)
        self.height = int(height)

        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        t0 = time.time()
        print("[MRV-3DGS] Loading local Meta VGGT-1B + SegFormer-B2 + Hero Model Y GL...", flush=True)
        self.vggt = MetaVGGT3DWorld(project_root, self.device)
        seg_id = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
        self.seg_proc = AutoImageProcessor.from_pretrained(seg_id, local_files_only=True)
        self.seg_model = SegformerForSemanticSegmentation.from_pretrained(
            seg_id,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            local_files_only=True,
        ).to(self.device).eval()
        self.hero_gl = HeroModelYSpriteRenderer(self.width, self.height)
        print(f"[MRV-3DGS] Builders ready in {time.time() - t0:.1f}s", flush=True)

    def _build_road_ortho(
        self,
        ortho_views: List[dict],
        ego_frames_ext: List[dict],
        rig: RectifiedCameraRig,
        res_m: float = 0.08,
    ) -> dict:
        """
        Layer 1: Metric `Y = 0` photographed road & sidewalk orthophoto built from an extended
        ego window `[start_sec - 3.5, start_sec + dur + 3.5]` using `SegFormer-B2` road masks
        and exact calibrated `ray_z1` ground-plane intersection!
        """
        # Dynamic bounding box from ego trajectory + look-ahead so curving roads fit cleanly!
        exs = [float(ef["ex"]) for ef in ego_frames_ext]
        ezs = [float(ef["ez"]) for ef in ego_frames_ext]
        # Add forward look-ahead endpoints (52m ahead & 16m behind)
        for ef in (ego_frames_ext[0], ego_frames_ext[len(ego_frames_ext) // 2], ego_frames_ext[-1]):
            ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
            exs.extend([ex + 52.0 * math.sin(psi), ex - 16.0 * math.sin(psi)])
            ezs.extend([ez + 52.0 * math.cos(psi), ez - 16.0 * math.cos(psi)])
        x_min = float(min(exs)) - 26.0
        x_max = float(max(exs)) + 26.0
        z_min = float(min(ezs)) - 16.0
        z_max = float(max(ezs)) + 16.0
        # Cap atlas memory safely (~1800px max side)
        span = max(x_max - x_min, z_max - z_min)
        res_m = max(res_m, span / 1800.0)
        W_g = int(math.ceil((x_max - x_min) / res_m))
        H_g = int(math.ceil((z_max - z_min) / res_m))

        acc_rgb = np.zeros((H_g, W_g, 3), dtype=np.float32)
        acc_w = np.zeros((H_g, W_g), dtype=np.float32)

        # Precompute downsampled ray grids (320x240) per camera for fast, crisp splatting
        ray_cache = {}
        for cn in ("front", "left_repeater", "right_repeater"):
            ci = rig.cams[cn]
            r_ds = cv2.resize(ci["ray_z1"], (320, 240), interpolation=cv2.INTER_LINEAR)
            vm_ds = cv2.resize((ci["rect_mask"] > 0.50).astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST) > 0
            ray_cache[cn] = (ci["pos"].astype(np.float64), r_ds.astype(np.float64), vm_ds)

        # Run SegFormer-B2 in mini-batches of 12 across all camera frames
        batch_pils: List[Image.Image] = []
        batch_meta: List[Tuple[str, dict, np.ndarray]] = []
        for ov in ortho_views:
            cn = ov["cam"]
            rgb320 = cv2.resize(ov["rgb"], (320, 240), interpolation=cv2.INTER_AREA)
            batch_pils.append(Image.fromarray(cv2.resize(ov["rgb"], (512, 384), interpolation=cv2.INTER_AREA)))
            batch_meta.append((cn, ov["ef"], rgb320))

        def _flush(pils, metas):
            if not pils:
                return
            seg_in = self.seg_proc(images=pils, return_tensors="pt", do_resize=False).to(self.device)
            if self.device.type == "cuda":
                seg_in["pixel_values"] = seg_in["pixel_values"].to(torch.float16)
            with torch.inference_mode():
                logits = self.seg_model(**seg_in).logits
                preds = F.interpolate(logits.float(), size=(240, 320), mode="bilinear", align_corners=False).argmax(dim=1).cpu().numpy()
            for pred_m, (cn, ef, rgb320) in zip(preds, metas):
                pos_v, ray_v, vm_ds = ray_cache[cn]
                is_gnd = ((pred_m == CS_ROAD) | (pred_m == CS_SIDEWALK)) & vm_ds
                for d_cid in DYNAMIC_CS_IDS:
                    is_gnd &= (pred_m != d_cid)
                # Erode slightly away from car/curb boundaries so vehicle shadows don't smear into asphalt
                if cn == "front":
                    t_min, t_max = 2.2, 38.0
                else:
                    t_min, t_max = 1.5, 15.0

                ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
                ce, se = math.cos(psi), math.sin(psi)
                # Vehicle -> World rotation
                ry = ray_v[:, :, 1]
                valid_hit = is_gnd & (ry < -0.028)
                if not np.any(valid_hit):
                    continue
                t_hit = (-pos_v[1]) / np.minimum(ry[valid_hit], -1e-4)
                dist_ok = (t_hit > t_min) & (t_hit < t_max)
                if not np.any(dist_ok):
                    continue

                rv_ok = ray_v[valid_hit][dist_ok]
                th_ok = t_hit[dist_ok]
                rgb_ok = rgb320[valid_hit][dist_ok].astype(np.float32) / 255.0

                pv_x = pos_v[0] + th_ok * rv_ok[:, 0]
                pv_z = pos_v[2] + th_ok * rv_ok[:, 2]
                wx = ex + pv_x * ce + pv_z * se
                wz = ez - pv_x * se + pv_z * ce

                gx = np.round((wx - x_min) / res_m).astype(np.int32)
                gz = np.round((wz - z_min) / res_m).astype(np.int32)
                in_b = (gx >= 0) & (gx < W_g) & (gz >= 0) & (gz < H_g)
                if not np.any(in_b):
                    continue
                gx, gz, rgb_ok, th_ok = gx[in_b], gz[in_b], rgb_ok[in_b], th_ok[in_b]
                cam_gain = 1.25 if cn == "front" else 0.75
                w_ok = (cam_gain / (th_ok * th_ok + 4.0)).astype(np.float32)

                # Deposit 2x2 sub-splat kernel for zero pixel-grid holes at far range
                for ox, oz, wk in ((0, 0, 1.0), (1, 0, 0.45), (0, 1, 0.45), (1, 1, 0.25)):
                    gxo = np.clip(gx + ox, 0, W_g - 1)
                    gzo = np.clip(gz + oz, 0, H_g - 1)
                    np.add.at(acc_w, (gzo, gxo), w_ok * wk)
                    for c_i in range(3):
                        np.add.at(acc_rgb[:, :, c_i], (gzo, gxo), rgb_ok[:, c_i] * w_ok * wk)

        bs = 12
        for i0 in range(0, len(batch_pils), bs):
            _flush(batch_pils[i0 : i0 + bs], batch_meta[i0 : i0 + bs])

        obs_m = acc_w > 1e-5
        ortho_rgb = np.zeros((H_g, W_g, 3), dtype=np.float32)
        ortho_rgb[obs_m] = acc_rgb[obs_m] / acc_w[obs_m, None]
        ortho_u8 = np.clip(ortho_rgb * 255.0, 0, 255).round().astype(np.uint8)

        # Seal tiny residual <=1.2m holes strictly INSIDE the observed road footprint
        k_px = max(5, int(round(1.2 / res_m)) | 1)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min(k_px, 21), min(k_px, 21)))
        obs_u8 = obs_m.astype(np.uint8)
        closed_u8 = cv2.morphologyEx(obs_u8, cv2.MORPH_CLOSE, k_close)
        hole_m = ((obs_u8 == 0) & (closed_u8 > 0)).astype(np.uint8)
        if np.any(hole_m):
            ortho_u8 = cv2.inpaint(ortho_u8, hole_m, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        final_a = closed_u8.astype(np.float32)

        print(
            f"  [MRV-RoadOrtho] {W_g}x{H_g} @ {res_m:.3f}m/px | obs_cells={int(obs_u8.sum())} | "
            f"sealed={int(hole_m.sum())} | bbox X[{x_min:.1f},{x_max:.1f}] Z[{z_min:.1f},{z_max:.1f}]",
            flush=True,
        )
        return {
            "rgb_t": torch.from_numpy(ortho_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device),  # (1,3,H_g,W_g)
            "alpha_t": torch.from_numpy(final_a).unsqueeze(0).unsqueeze(0).to(self.device),  # (1,1,H_g,W_g)
            "x_min": x_min,
            "x_max": x_max,
            "z_min": z_min,
            "z_max": z_max,
        }

    def _render_road_ground(self, ortho: dict, cam: dict) -> Tuple[torch.Tensor, np.ndarray, torch.Tensor]:
        """Cast chase-camera rays onto `Y = 0` plane and bilinear-sample the road orthophoto on GPU."""
        W = int(cam["width"])
        H = int(cam["height"])
        fx, fy = float(cam["fx"]), float(cam["fy"])
        cx, cy = float(cam["cx"]), float(cam["cy"])

        vv, uu = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32) + 0.5,
            torch.arange(W, device=self.device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        xn = (uu - cx) / fx
        yn = (vv - cy) / fy

        r_w = torch.as_tensor(cam["r_w"], device=self.device, dtype=torch.float32)
        d_w = torch.as_tensor(cam["d_w"], device=self.device, dtype=torch.float32)
        f_w = torch.as_tensor(cam["f_w"], device=self.device, dtype=torch.float32)
        pos = torch.as_tensor(cam["pos_w"], device=self.device, dtype=torch.float32)

        # Ray direction with unit camera forward Z component (`z_cam == t_hit`!)
        ray_w = xn[..., None] * r_w + yn[..., None] * d_w + f_w
        ray_y = ray_w[..., 1]
        valid_ray = ray_y < -0.008
        t_hit = torch.where(valid_ray, -pos[1] / ray_y.clamp(max=-1e-4), torch.full_like(ray_y, 220.0))
        hit_ok = valid_ray & (t_hit > 1.0) & (t_hit < 115.0)

        wx = pos[0] + t_hit * ray_w[..., 0]
        wz = pos[2] + t_hit * ray_w[..., 2]
        nx = 2.0 * (wx - ortho["x_min"]) / max(ortho["x_max"] - ortho["x_min"], 1e-4) - 1.0
        nz = 2.0 * (wz - ortho["z_min"]) / max(ortho["z_max"] - ortho["z_min"], 1e-4) - 1.0
        grid = torch.stack([nx, nz], dim=-1).unsqueeze(0)  # (1, H, W, 2)

        rgb_s = F.grid_sample(ortho["rgb_t"], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]  # (3,H,W)
        alp_s = F.grid_sample(ortho["alpha_t"], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]  # (H,W)
        mask_ok = hit_ok & (alp_s >= 0.25)

        road_rgb_t = torch.where(mask_ok.unsqueeze(0), rgb_s, torch.zeros_like(rgb_s)).clamp(0.0, 1.0)
        road_alpha_t = torch.where(mask_ok, alp_s.clamp(0.0, 1.0), torch.zeros_like(alp_s))
        road_dep_t = torch.where(mask_ok, t_hit, torch.full_like(t_hit, 220.0))
        return road_rgb_t, road_alpha_t.cpu().numpy().astype(np.float32), road_dep_t

    @torch.inference_mode()
    def _reconstruct_stream(
        self,
        views: List[dict],
        cam_name: str,
        include_dynamic: bool = True,
        max_static_pts: int = 320000,
        max_dyn_per_frame: int = 48000,
    ) -> dict:
        from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        H, W = 392, 518
        imgs_np = np.stack([v["rgb_518x392"].transpose(2, 0, 1) for v in views]).astype(np.float32) / 255.0
        imgs_t = torch.from_numpy(imgs_np).to(self.device)  # (S, 3, H, W)

        t0 = time.time()
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=self.vggt.dtype):
            agg_list, ps_idx = self.vggt.model.aggregator(imgs_t[None])
            pose_enc = self.vggt.model.camera_head(agg_list)[-1]
            depth_t, conf_t = self.vggt.model.depth_head(agg_list, imgs_t[None], ps_idx)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        vggt_ms = (time.time() - t0) * 1000.0

        extrinsic_t, intrinsic_t = pose_encoding_to_extri_intri(pose_enc.float(), (H, W))
        extri = extrinsic_t.squeeze(0).float().cpu().numpy()
        intri = intrinsic_t.squeeze(0).float().cpu().numpy()
        depth_np = depth_t.squeeze(0).float().cpu().numpy()   # (S, H, W, 1)
        conf_np = conf_t.squeeze(0).float().cpu().numpy()     # (S, H, W)

        pts_vg = unproject_depth_map_to_point_map(depth_np, extri, intri)  # (S, H, W, 3)
        c2w = closed_form_inverse_se3(extri)  # (S, 4, 4)

        # SegFormer-B2 semantic masks (sky / road / dynamic actors)
        seg_pils = [Image.fromarray(cv2.resize(v["rgb_518x392"], (512, 384), interpolation=cv2.INTER_AREA)) for v in views]
        seg_in = self.seg_proc(images=seg_pils, return_tensors="pt", do_resize=False).to(self.device)
        if self.device.type == "cuda":
            seg_in["pixel_values"] = seg_in["pixel_values"].to(torch.float16)
        seg_logits = self.seg_model(**seg_in).logits
        seg_up = F.interpolate(seg_logits.float(), size=(H, W), mode="bilinear", align_corners=False).argmax(dim=1)
        is_sky = seg_up == CS_SKY
        is_road_seg = (seg_up == CS_ROAD) | (seg_up == CS_SIDEWALK)
        is_dyn_seg = torch.zeros_like(is_sky)
        for d_cid in DYNAMIC_CS_IDS:
            is_dyn_seg |= (seg_up == d_cid)

        s_scale, R_align, t_align = _solve_frame_triad_sim3(c2w, views, pts_vg, conf_np)
        R_t = torch.from_numpy(R_align.astype(np.float32)).to(self.device)
        t_t = torch.from_numpy(t_align.astype(np.float32)).to(self.device)
        pts_w_all = (torch.from_numpy(pts_vg.astype(np.float32)).to(self.device) * float(s_scale)) @ R_t.T + t_t

        # Anchor road plane strictly to Y = 0.00m
        road_ys = []
        for i, v in enumerate(views):
            sem_rd = is_road_seg[i] & torch.from_numpy(v["valid_mask"]).to(self.device) & (~is_dyn_seg[i])
            if int(sem_rd.sum()) < 200:
                sem_rd = torch.from_numpy(v["road_mask"] & v["valid_mask"]).to(self.device)
            if int(sem_rd.sum()) >= 50:
                road_ys.append(pts_w_all[i][sem_rd][:, 1])
        y_shift = float(torch.median(torch.cat(road_ys)).item()) if road_ys else 0.0
        pts_w_all[..., 1] -= y_shift

        # Exact camera metric intrinsics for isotropic depth-scaled Gaussian radii
        S = len(views)
        fx_mean = float(np.median(intri[:, 0, 0]))
        no_edge_list = []
        valid_list = []
        conf_keep_list = []
        ego_pos_list = []
        ego_cs_list = []
        for i, v in enumerate(views):
            d2d = np.maximum(depth_np[i, :, :, 0], 1e-3)
            gx = np.abs(cv2.Sobel(d2d, cv2.CV_32F, 1, 0, ksize=3))
            gy = np.abs(cv2.Sobel(d2d, cv2.CV_32F, 0, 1, ksize=3))
            # Tight `mini-reality-view --clean` Sobel edge filter: |∇d|/max(d,0.5) <= 0.085 (Sobel sums ~4x step)
            rel_grad = np.hypot(gx, gy) / (4.0 * np.maximum(d2d, 0.5))
            no_edge_list.append(rel_grad <= 0.085)
            valid_list.append(v["valid_mask"])
            c_i = conf_np[i]
            c_valid = c_i[v["valid_mask"]]
            thr = float(np.percentile(c_valid, 20.0)) if c_valid.size > 100 else 0.0
            conf_keep_list.append(c_i >= thr)
            ego_pos_list.append([v["ex"], v["ez"]])
            ego_cs_list.append([math.cos(v["psi"]), math.sin(v["psi"])])

        no_edge_t = torch.from_numpy(np.stack(no_edge_list)).to(self.device)
        valid_t = torch.from_numpy(np.stack(valid_list)).to(self.device)
        conf_t_mask = torch.from_numpy(np.stack(conf_keep_list)).to(self.device)
        cpos_t = torch.from_numpy(np.stack([v["cam_pos_w"] for v in views]).astype(np.float32)).to(self.device)

        # Ego-slot & tail-corridor culling in EVERY view's ego frame (prevents foreground "rain glacier"!)
        ex_t = torch.tensor([p[0] for p in ego_pos_list], device=self.device, dtype=torch.float32)[:, None, None]
        ez_t = torch.tensor([p[1] for p in ego_pos_list], device=self.device, dtype=torch.float32)[:, None, None]
        ce_t = torch.tensor([cs[0] for cs in ego_cs_list], device=self.device, dtype=torch.float32)[:, None, None]
        se_t = torch.tensor([cs[1] for cs in ego_cs_list], device=self.device, dtype=torch.float32)[:, None, None]
        dx_w = pts_w_all[..., 0] - ex_t
        dz_w = pts_w_all[..., 2] - ez_t
        x_v = dx_w * ce_t - dz_w * se_t
        z_v = dx_w * se_t + dz_w * ce_t
        in_ego_slot = (x_v.abs() < 1.35) & (z_v > -3.0) & (z_v < 2.6)
        in_tail_corridor = (x_v.abs() < 1.90) & (z_v > -8.0) & (z_v < -2.3)
        not_ego_or_tail = ~(in_ego_slot | in_tail_corridor)

        dists_c = torch.linalg.norm(pts_w_all - cpos_t[:, None, None, :], dim=-1)
        is_rep = cam_name != "front"
        if is_rep:
            # Repeaters contribute ONLY crisp roadside structures away from ego/chase camera (zero corner fog!)
            in_range = (
                (dists_c > 3.8)
                & (dists_c < 34.0)
                & (pts_w_all[..., 1] >= 0.55)
                & (pts_w_all[..., 1] < 22.0)
                & (x_v.abs() > 3.6)
            )
        else:
            # Above-ground static structures (Layer 1 handles crisp Y=0 road ground!)
            in_range = (dists_c > 2.0) & (dists_c < 72.0) & (pts_w_all[..., 1] >= 0.22) & (pts_w_all[..., 1] < 24.0)

        in_range_dyn = (dists_c > 1.8) & (dists_c < 72.0) & (pts_w_all[..., 1] > -0.15) & (pts_w_all[..., 1] < 6.0)

        rgb_src = imgs_t.permute(0, 2, 3, 1).clamp(0.0, 1.0)
        # Clean isotropic depth-scaled radii (no broken flat pancakes!)
        rad_s_all = (dists_c / max(fx_mean, 100.0) * 1.45).clamp(0.045, 0.22)
        rad_d_all = (dists_c / max(fx_mean, 100.0) * 1.55).clamp(0.045, 0.20)

        static_m = valid_t & no_edge_t & conf_t_mask & (~is_sky) & (~is_dyn_seg) & in_range & not_ego_or_tail
        st_pos = pts_w_all[static_m]
        st_rgb = rgb_src[static_m]
        st_rad = rad_s_all[static_m]

        n_raw_st = st_pos.shape[0]
        if n_raw_st > max_static_pts:
            boost = min(1.25, math.sqrt(n_raw_st / float(max_static_pts)) * 0.62)
            sel = torch.randperm(n_raw_st, device=self.device)[:max_static_pts]
            st_pos = st_pos[sel]
            st_rgb = st_rgb[sel]
            st_rad = (st_rad[sel] * boost).clamp(0.045, 0.24)
        st_scl = st_rad[:, None].expand(-1, 3).contiguous()

        dyn_frames: List[Optional[dict]] = []
        if include_dynamic:
            for i in range(S):
                dm_i = valid_t[i] & conf_t_mask[i] & (~is_sky[i]) & is_dyn_seg[i] & in_range_dyn[i] & not_ego_or_tail[i]
                n_d = int(dm_i.sum().item())
                if n_d < 15:
                    dyn_frames.append(None)
                    continue
                dp = pts_w_all[i][dm_i]
                dr = rgb_src[i][dm_i]
                drad = rad_d_all[i][dm_i]
                if n_d > max_dyn_per_frame:
                    sel = torch.randperm(n_d, device=self.device)[:max_dyn_per_frame]
                    dp, dr, drad = dp[sel], dr[sel], drad[sel]
                dscl = drad[:, None].expand(-1, 3).contiguous()
                dyn_frames.append({"pos": dp, "rgb": dr, "scl": dscl})

        print(
            f"  [MRV-VGGT {cam_name:13s}] {vggt_ms:.0f}ms | s={s_scale:.2f} y_shift={y_shift:.2f}m | "
            f"static={st_pos.shape[0]} (raw {n_raw_st}) | dyn_frames={sum(1 for d in dyn_frames if d is not None)}",
            flush=True,
        )
        return {
            "cam_name": cam_name,
            "vggt_ms": round(vggt_ms, 1),
            "s_scale": round(s_scale, 3),
            "y_shift": round(y_shift, 3),
            "st_pos": st_pos,
            "st_rgb": st_rgb,
            "st_scl": st_scl,
            "dyn_frames": dyn_frames,
            "timestamps": [float(v["t_sec"]) for v in views],
        }

    @torch.inference_mode()
    def build_control_sequence(
        self,
        clip_prefix: str,
        calib_path: str,
        start_sec: float,
        num_frames: int,
        render_fps: float = 16.0,
        num_front_kf: int = 24,
        num_rep_kf: int = 10,
        eye_local: Tuple[float, float, float] = (0.0, 2.45, -7.5),
        tgt_local: Tuple[float, float, float] = (0.0, 1.15, 18.0),
        fov_y_deg: float = 54.0,
    ) -> dict:
        t_start = time.time()
        duration_sec = (num_frames + 2) / float(render_fps)
        calib = json.load(open(calib_path, "r", encoding="utf-8"))
        rig = RectifiedCameraRig(calib, rect_w=640, rect_h=480)
        clip = SynchronizedTeslaClip(clip_prefix)
        src_fps = float(clip.fps)
        clip_dur = float(getattr(clip, "duration_sec", 60.0))

        # Extended window [start_sec - 3.5, start_sec + duration + 3.5] so asphalt beneath & behind ego is photographed!
        ext_start = max(0.5, start_sec - 3.5)
        ext_end = min(max(ext_start + duration_sec, clip_dur - 0.5), start_sec + duration_sec + 3.5)
        ext_dur = ext_end - ext_start
        _, ego_frames_ext, _, f_ext_start, _, _, _ = _integrate_clip_spine_and_ego(
            clip, calib, ext_start, ext_dur
        )
        t_ext0 = float(ego_frames_ext[0]["t"])
        t_act0 = t_ext0 + (start_sec - ext_start)
        t_act1 = t_act0 + duration_sec
        act_eis = [i for i, ef in enumerate(ego_frames_ext) if t_act0 - 1e-3 <= float(ef["t"]) <= t_act1 + 1e-3]
        if len(act_eis) < 4:
            act_eis = list(range(len(ego_frames_ext)))
        ego_frames = [ego_frames_ext[i] for i in act_eis]
        n_tot = len(ego_frames)

        front_idxs = np.linspace(0, n_tot - 1, min(num_front_kf, n_tot)).round().astype(int).tolist()
        rep_idxs = np.linspace(0, n_tot - 1, min(num_rep_kf, n_tot)).round().astype(int).tolist()
        out_eis = np.linspace(0, n_tot - 1, num_frames).round().astype(int).tolist()
        ortho_ext_idxs = np.linspace(0, len(ego_frames_ext) - 1, min(24, len(ego_frames_ext))).round().astype(int).tolist()

        needed_ext = sorted(
            {act_eis[i] for i in (set(front_idxs) | set(rep_idxs) | set(out_eis))}
            | set(ortho_ext_idxs)
        )

        def _make_view(cn: str, ef: dict, bgr_raw: np.ndarray) -> dict:
            ci = rig.cams[cn]
            rect_bgr = rig.rectify_frame(cn, bgr_raw)
            rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)
            rgb518 = cv2.resize(rgb, (518, 392), interpolation=cv2.INTER_AREA)
            vm = cv2.resize((ci["rect_mask"] > 0.45).astype(np.uint8), (518, 392), interpolation=cv2.INTER_NEAREST) > 0
            rd = np.zeros_like(vm)
            rd[245:385, 80:438] = vm[245:385, 80:438]
            ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
            ce, se = math.cos(psi), math.sin(psi)
            cp_v = ci["pos"]
            cp_w = np.array([ex + cp_v[0] * ce + cp_v[2] * se, cp_v[1], ez - cp_v[0] * se + cp_v[2] * ce], dtype=np.float64)

            def _v2w(vv):
                return np.array([vv[0] * ce + vv[2] * se, vv[1], -vv[0] * se + vv[2] * ce], dtype=np.float64)

            return {
                "t_sec": float(ef["t"]),
                "f": int(ef["f"]),
                "ex": ex,
                "ez": ez,
                "psi": psi,
                "rgb_518x392": rgb518,
                "valid_mask": vm,
                "road_mask": rd,
                "cam_pos_w": cp_w,
                "cam_r_w": _v2w(ci["r_vec"]),
                "cam_d_w": _v2w(ci["d_vec"]),
                "cam_f_w": _v2w(ci["f_vec"]),
            }

        act_map = {ext_i: local_i for local_i, ext_i in enumerate(act_eis)}
        front_views, left_views, right_views, ortho_views = [], [], [], []
        front_rgb_by_ei: Dict[int, np.ndarray] = {}
        front_set, rep_set, out_set, ortho_set = set(front_idxs), set(rep_idxs), set(out_eis), set(ortho_ext_idxs)
        clip.seek_frame(f_ext_start)
        try:
            for ext_i in needed_ext:
                ef = ego_frames_ext[ext_i]
                frs, _ = clip.read_at(int(ef["f"]))
                if frs is None:
                    continue
                if ext_i in ortho_set:
                    for cn in ("front", "left_repeater", "right_repeater"):
                        r_bgr = rig.rectify_frame(cn, frs[cn])
                        ortho_views.append({"cam": cn, "ef": ef, "rgb": cv2.cvtColor(r_bgr, cv2.COLOR_BGR2RGB)})
                ei = act_map.get(ext_i)
                if ei is not None:
                    if ei in front_set:
                        front_views.append(_make_view("front", ef, frs["front"]))
                    if ei in out_set:
                        f_rect = rig.rectify_frame("front", frs["front"])
                        f_rgb = cv2.cvtColor(f_rect, cv2.COLOR_BGR2RGB)
                        front_rgb_by_ei[ei] = cv2.resize(f_rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
                    if ei in rep_set:
                        left_views.append(_make_view("left_repeater", ef, frs["left_repeater"]))
                        right_views.append(_make_view("right_repeater", ef, frs["right_repeater"]))
        finally:
            clip.close()

        # Layer 1: Zero-hole Y=0 photographed road & sidewalk orthophoto
        road_ortho = self._build_road_ortho(ortho_views, ego_frames_ext, rig, res_m=0.08)

        # Layer 2: Fog-free above-ground 3DGS + dense per-frame dynamic actors
        # Chunk front VGGT-1B cleanly at 24 keyframes (or 16+8 if needed; Blackwell 32GB handles 24 easily!)
        st_front = self._reconstruct_stream(front_views, "front", include_dynamic=True, max_static_pts=320000, max_dyn_per_frame=48000)
        st_left = self._reconstruct_stream(left_views, "left_repeater", include_dynamic=False, max_static_pts=90000)
        st_right = self._reconstruct_stream(right_views, "right_repeater", include_dynamic=False, max_static_pts=90000)

        st_pos = torch.cat([st_front["st_pos"], st_left["st_pos"], st_right["st_pos"]], dim=0)
        st_rgb = torch.cat([st_front["st_rgb"], st_left["st_rgb"], st_right["st_rgb"]], dim=0)
        st_scl = torch.cat([st_front["st_scl"], st_left["st_scl"], st_right["st_scl"]], dim=0)
        st_op = torch.full((st_pos.shape[0],), 0.98, device=self.device, dtype=torch.float32)
        st_quat = torch.zeros((st_pos.shape[0], 4), device=self.device, dtype=torch.float32)
        st_quat[:, 0] = 1.0

        luma = float(np.mean([v["rgb_518x392"][:140].mean() for v in front_views]))
        is_night = luma < 65.0
        is_dusk = 65.0 <= luma < 105.0

        front_list, splat_list, control_list = [], [], []
        ego_alpha_list, splat_alpha_list, ego_rgb_list = [], [], []

        dyn_ts = st_front["timestamps"]
        wheel_spin = 0.0
        prev_t = float(ego_frames[out_eis[0]]["t"])
        k_slit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        for k, ei in enumerate(out_eis):
            ef = ego_frames[ei]
            t_cur = float(ef["t"])
            wheel_spin += float(ef["v"]) * max(0.0, t_cur - prev_t) / 0.345
            prev_t = t_cur

            eye_w, tgt_w = _build_chase_pose(ef, eye_local=eye_local, tgt_local=tgt_local)
            cam = build_drone_camera_dict(eye_w, tgt_w, fov_y_deg, self.width, self.height)

            # Layer 1 render (crisp Y=0 road ground + exact camera depth!)
            road_rgb_t, road_alpha_np, road_dep_t = self._render_road_ground(road_ortho, cam)
            road_dep_np = road_dep_t.cpu().numpy().astype(np.float32)

            near_di = int(np.argmin([abs(t - t_cur) for t in dyn_ts]))
            dyn_pack = st_front["dyn_frames"][near_di]
            if dyn_pack is not None:
                d_pos = dyn_pack["pos"]
                d_rgb = dyn_pack["rgb"]
                d_scl = dyn_pack["scl"]
                d_op = torch.full((d_pos.shape[0],), 0.99, device=self.device, dtype=torch.float32)
                d_q = torch.zeros((d_pos.shape[0], 4), device=self.device, dtype=torch.float32)
                d_q[:, 0] = 1.0
                means = torch.cat([st_pos, d_pos], dim=0)
                rgbs = torch.cat([st_rgb, d_rgb], dim=0)
                scls = torch.cat([st_scl, d_scl], dim=0)
                opas = torch.cat([st_op, d_op], dim=0)
                quats = torch.cat([st_quat, d_q], dim=0)
            else:
                means, rgbs, scls, opas, quats = st_pos, st_rgb, st_scl, st_op, st_quat

            ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
            ce, se = math.cos(psi), math.sin(psi)
            dx = means[:, 0] - ex
            dz = means[:, 2] - ez
            xv = dx * ce - dz * se
            zv = dx * se + dz * ce
            keep = ~(((xv.abs() < 1.32) & (zv > -2.9) & (zv < 2.55)) | ((xv.abs() < 1.85) & (zv > -7.8) & (zv < -2.35)))
            means_k = means[keep]
            rgbs_k = rgbs[keep]
            scls_k = scls[keep].contiguous()
            opas_k = opas[keep]
            quats_k = quats[keep]

            # Layer 2 rasterized directly over Layer 1 with near_z=4.2 (eliminates close-range fog clouds!)
            rgb_t, alpha_t, dep_t = rasterize_gaussians_cuda(
                means_k, scls_k, quats_k, opas_k, rgbs_k, cam,
                bg_image=road_rgb_t,
                bg_depth_map=road_dep_t,
                tile_size=8,
                k_per_tile=160,
                max_rad_px=38,
                eps_2d=0.35,
                near_z=4.2,
                far_z=220.0,
            )
            splat_u8 = (rgb_t.permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
            gs_alpha = alpha_t[0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
            gs_dep = dep_t[0].cpu().numpy().astype(np.float32)
            obs_alpha = np.maximum(gs_alpha, road_alpha_np)

            # Seal ONLY narrow <=4px interior slits/pinholes; leave large sky/blind spots pure black!
            obs_closed = cv2.morphologyEx(obs_alpha, cv2.MORPH_CLOSE, k_slit)
            slit_mask = ((obs_alpha < 0.45) & (obs_closed > 0.62)).astype(np.uint8)
            if np.any(slit_mask):
                splat_u8 = cv2.inpaint(splat_u8, slit_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
                obs_alpha = np.where(slit_mask > 0, np.maximum(obs_alpha, 0.85), obs_alpha)

            # Layer 3: Crisp Deep Blue Metallic Model Y with exact combined Z-depth test!
            comp_dep = np.minimum(gs_dep, road_dep_np)
            e_rgb_f, e_a_f, e_z = self.hero_gl.render_ego(ef, wheel_spin, eye_w, tgt_w, fov_y_deg)
            vis_e = np.where(e_z < comp_dep + 0.35, e_a_f, 0.0).astype(np.float32)
            e_u8 = np.clip(e_rgb_f * 255.0, 0, 255).round().astype(np.uint8)
            ctrl_f = (splat_u8.astype(np.float32) * (1.0 - vis_e[:, :, None])) + (e_rgb_f * 255.0 * vis_e[:, :, None])
            ctrl_u8 = np.clip(ctrl_f, 0, 255).round().astype(np.uint8)

            f_u8 = front_rgb_by_ei.get(ei)
            if f_u8 is None:
                f_u8 = np.zeros((self.height, self.width, 3), dtype=np.uint8)

            front_list.append(f_u8)
            splat_list.append(splat_u8)
            control_list.append(ctrl_u8)
            ego_alpha_list.append((np.clip(vis_e, 0.0, 1.0) * 255.0).round().astype(np.uint8))
            ego_rgb_list.append(e_u8)
            splat_alpha_list.append((np.clip(obs_alpha, 0.0, 1.0) * 255.0).round().astype(np.uint8))

        build_s = time.time() - t_start
        city = clip.event_meta.get("city", "")
        street = clip.event_meta.get("street", "")
        sp_a_arr = np.stack(splat_alpha_list, axis=0)
        road_bot_a = float(sp_a_arr[:, 260:460, :].mean() / 255.0)
        print(
            f"[MRV-3Layer] Built {num_frames} control frames @ {self.width}x{self.height} in {build_s:.1f}s | "
            f"static={st_pos.shape[0]} | luma={luma:.1f} | obs_alpha_mean={sp_a_arr.mean()/255.0:.3f} | "
            f"road_bot_a={road_bot_a:.3f}",
            flush=True,
        )
        return {
            "clip_prefix": clip_prefix,
            "city": city,
            "street": street,
            "luma": round(luma, 1),
            "is_night": bool(is_night),
            "is_dusk": bool(is_dusk),
            "build_sec": round(build_s, 2),
            "static_count": int(st_pos.shape[0]),
            "obs_alpha_mean": round(float(sp_a_arr.mean() / 255.0), 3),
            "road_bot_a": round(road_bot_a, 3),
            "src_fps": round(src_fps, 2),
            "render_fps": float(render_fps),
            "eye_local": list(eye_local),
            "tgt_local": list(tgt_local),
            "fov_y_deg": float(fov_y_deg),
            "front_u8": np.stack(front_list, axis=0),
            "splat_u8": np.stack(splat_list, axis=0),
            "control_u8": np.stack(control_list, axis=0),
            "ego_rgb_u8": np.stack(ego_rgb_list, axis=0),
            "ego_alpha_u8": np.stack(ego_alpha_list, axis=0),
            "splat_alpha_u8": sp_a_arr,
            "front_ref_u8": front_list[len(front_list) // 2],
        }

    def release(self):
        self.hero_gl.release()
        del self.vggt
        del self.seg_model
        del self.seg_proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# 3. WAN2.1-VACE-1.3B + CAUSVID LORA SYNTHESIZER
# =============================================================================

def _map_causvid_key_to_diffusers(key: str) -> Optional[Tuple[str, str]]:
    """
    Map Kijai/CausVid Wan2.1 1.3B LoRA key (`diffusion_model.*`) to diffusers
    `WanVACETransformer3DModel` `(param_base_name, suffix)`.
    `suffix` is one of `'lora_down'`, `'lora_up'`, `'diff'`, `'diff_b'`.
    """
    if not key.startswith("diffusion_model."):
        return None
    rest = key[len("diffusion_model."):]

    if rest.endswith(".lora_down.weight"):
        base, kind = rest[: -len(".lora_down.weight")], "lora_down"
    elif rest.endswith(".lora_up.weight"):
        base, kind = rest[: -len(".lora_up.weight")], "lora_up"
    elif rest.endswith(".diff_b"):
        base, kind = rest[: -len(".diff_b")], "diff_b"
    elif rest.endswith(".diff"):
        base, kind = rest[: -len(".diff")], "diff"
    else:
        return None

    m = re.match(r"^blocks\.(\d+)\.(.+)$", base)
    if m:
        bi, sub = m.group(1), m.group(2)
        rep = {
            "self_attn.q": f"blocks.{bi}.attn1.to_q",
            "self_attn.k": f"blocks.{bi}.attn1.to_k",
            "self_attn.v": f"blocks.{bi}.attn1.to_v",
            "self_attn.o": f"blocks.{bi}.attn1.to_out.0",
            "self_attn.norm_q": f"blocks.{bi}.attn1.norm_q",
            "self_attn.norm_k": f"blocks.{bi}.attn1.norm_k",
            "cross_attn.q": f"blocks.{bi}.attn2.to_q",
            "cross_attn.k": f"blocks.{bi}.attn2.to_k",
            "cross_attn.v": f"blocks.{bi}.attn2.to_v",
            "cross_attn.o": f"blocks.{bi}.attn2.to_out.0",
            "cross_attn.norm_q": f"blocks.{bi}.attn2.norm_q",
            "cross_attn.norm_k": f"blocks.{bi}.attn2.norm_k",
            "ffn.0": f"blocks.{bi}.ffn.net.0.proj",
            "ffn.2": f"blocks.{bi}.ffn.net.2",
            "norm3": f"blocks.{bi}.norm2",
        }
        if sub in rep:
            return rep[sub], kind
        return None

    non_block = {
        "head.head": "proj_out",
        "patch_embedding": "patch_embedding",
        "text_embedding.0": "condition_embedder.text_embedder.linear_1",
        "text_embedding.2": "condition_embedder.text_embedder.linear_2",
        "time_embedding.0": "condition_embedder.time_embedder.linear_1",
        "time_embedding.2": "condition_embedder.time_embedder.linear_2",
        "time_projection.1": "condition_embedder.time_proj",
    }
    if base in non_block:
        return non_block[base], kind
    return None


def _merge_causvid_lora_into_transformer(transformer: torch.nn.Module, lora_path: str, scale: float = 0.85) -> dict:
    """Directly merge `Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors` into base `WanVACETransformer3DModel`."""
    params = dict(transformer.named_parameters())
    grouped: Dict[str, Dict[str, torch.Tensor]] = {}
    unmapped = 0
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            mapped = _map_causvid_key_to_diffusers(k)
            if mapped is None:
                unmapped += 1
                continue
            base, kind = mapped
            grouped.setdefault(base, {})[kind] = f.get_tensor(k)

    merged_lora = 0
    merged_diff = 0
    merged_diff_b = 0
    skipped = 0
    with torch.no_grad():
        for base, parts in grouped.items():
            w_name = f"{base}.weight"
            b_name = f"{base}.bias"
            if "lora_down" in parts and "lora_up" in parts:
                if w_name in params:
                    p = params[w_name]
                    dn = parts["lora_down"].to(device=p.device, dtype=torch.float32)
                    up = parts["lora_up"].to(device=p.device, dtype=torch.float32)
                    if p.shape == (up.shape[0], dn.shape[1]):
                        delta = (up @ dn) * float(scale)
                        p.data.copy_((p.data.float() + delta).to(p.dtype))
                        merged_lora += 1
                    else:
                        skipped += 1
                else:
                    skipped += 1
            if "diff" in parts:
                if w_name in params and params[w_name].shape == parts["diff"].shape:
                    p = params[w_name]
                    d = parts["diff"].to(device=p.device, dtype=torch.float32) * float(scale)
                    p.data.copy_((p.data.float() + d).to(p.dtype))
                    merged_diff += 1
                else:
                    skipped += 1
            if "diff_b" in parts:
                if b_name in params and params[b_name].shape == parts["diff_b"].shape:
                    p = params[b_name]
                    db = parts["diff_b"].to(device=p.device, dtype=torch.float32) * float(scale)
                    p.data.copy_((p.data.float() + db).to(p.dtype))
                    merged_diff_b += 1
                else:
                    skipped += 1

    stats = {
        "merged_lora": merged_lora,
        "merged_diff": merged_diff,
        "merged_diff_b": merged_diff_b,
        "skipped": skipped,
        "unmapped": unmapped,
    }
    print(f"[MRV-CausVid] Merged LoRA (scale={scale}): {stats}", flush=True)
    return stats


def _build_driving_prompt(is_night: bool, is_dusk: bool, street: str = "") -> Tuple[str, str]:
    loc_txt = f"in Beijing ({street})" if street else "on a Beijing urban avenue"
    if is_night:
        lighting = "at night with warm streetlights, glowing white LED headlights, sharp red LED taillights, dark clear night sky, crisp reflections on dark asphalt"
    elif is_dusk:
        lighting = "at late afternoon dusk with soft cool blue-grey sky, subtle warm low sunlight, crisp shadows beneath every car"
    else:
        lighting = "in crisp natural overcast winter daylight, soft grounded shadows beneath every car and tire, clear grey-blue sky"
    prompt = (
        f"Photorealistic third-person low chase-cam driving video {loc_txt}, {lighting}, "
        "exact Tesla FSD v15 Reality View look. A glossy Deep Blue Metallic Tesla Model Y with dark panoramic glass roof, "
        "glowing red taillights, and green EV license plate cruises smoothly along the lane following the traffic flow. "
        "Real surrounding cars, SUVs, vans, trees, utility poles, lane markings, crosswalks, curbs, sidewalks, and urban buildings "
        "match the exact positions and motion of the scene cleanly and sharply. "
        "Natural weathered asphalt texture, crisp crisp vehicle edges, high-detail real-world photography, steady camera, zero artifacts."
    )
    neg_prompt = (
        "black void, missing holes, floating artifacts, smeared watercolor, melted cars, ghost duplicates, flickering, "
        "cartoon, anime, 3d clay render, low poly, blurry, text watermark, HUD overlay, oversaturated neon"
    )
    return prompt, neg_prompt


class WanVACECausVidSynthesizer:
    """
    Runs `Wan2.1-VACE-1.3B` (base quality OR CausVid fast distilled mode) on `CleanedChaseSplatBuilder` frames.
    """

    def __init__(self, project_root: str, use_causvid: bool = True, causvid_scale: float = 0.85):
        from diffusers import AutoencoderKLWan, WanVACEPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

        self.project_root = project_root
        self.use_causvid = bool(use_causvid)
        model_dir = os.path.join(project_root, "models", "Wan2.1-VACE-1.3B-diffusers")
        lora_path = os.path.join(project_root, "models", "wan_loras", "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        t0 = time.time()
        print(f"[MRV-VACE] Loading Wan2.1-VACE-1.3B (use_causvid={self.use_causvid})...", flush=True)
        vae = AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanVACEPipeline.from_pretrained(model_dir, vae=vae, torch_dtype=torch.bfloat16)
        flow_shift = 5.0 if self.use_causvid else 3.0
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config, flow_shift=flow_shift)
        self.causvid_stats = None
        if self.use_causvid:
            self.causvid_stats = _merge_causvid_lora_into_transformer(self.pipe.transformer, lora_path, scale=causvid_scale)
        self.pipe.enable_model_cpu_offload()
        try:
            self.pipe.vae.enable_tiling()
        except Exception:
            pass
        print(f"[MRV-VACE] Pipeline ready in {time.time() - t0:.1f}s", flush=True)

    def synthesize(
        self,
        control_pack: dict,
        mask_mode: str = "inpaint_holes_lock_ego",
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
        conditioning_scale: float = 1.0,
        use_ref_image: bool = True,
        recomposite_ego: bool = True,
        seed: int = 42,
    ) -> dict:
        ctrl_u8 = control_pack["control_u8"]  # (N, H, W, 3)
        ego_a_u8 = control_pack["ego_alpha_u8"]  # (N, H, W)
        ego_rgb_u8 = control_pack["ego_rgb_u8"]  # (N, H, W, 3)
        sp_a_u8 = control_pack["splat_alpha_u8"]  # (N, H, W)
        N, H, W = ctrl_u8.shape[:3]

        if steps is None:
            steps = 8 if self.use_causvid else 18
        if guidance is None:
            guidance = 1.0 if self.use_causvid else 3.5

        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        video_pils: List[Image.Image] = []
        mask_pils: List[Image.Image] = []
        for i in range(N):
            ego_m = ego_a_u8[i] > 127
            frame_rgb = ctrl_u8[i]
            if mask_mode == "reactive_scene_lock_ego":
                m_u8 = np.where(ego_m, 0, 255).astype(np.uint8)
            elif mask_mode == "inpaint_holes_lock_ego":
                keep = ego_m | (sp_a_u8[i] > 140)
                m_u8 = np.where(keep, 0, 255).astype(np.uint8)
            elif mask_mode == "inpaint_eroded_lock_ego":
                # Keep Blue Model Y + eroded interior core of dense observed splats;
                # zero out the ragged 4-5px silhouette border so VACE redraws crisp trees/buildings/curbs!
                dense = (sp_a_u8[i] > 165).astype(np.uint8)
                core = cv2.erode(dense, k_erode, iterations=1) > 0
                keep = ego_m | core
                m_u8 = np.where(keep, 0, 255).astype(np.uint8)
                frame_rgb = frame_rgb.copy()
                frame_rgb[m_u8 == 255] = 0
            else:
                raise ValueError(f"Unknown mask_mode: {mask_mode}")
            video_pils.append(Image.fromarray(frame_rgb))
            mask_pils.append(Image.fromarray(m_u8))

        ref_imgs = None
        if use_ref_image:
            ref_arr = control_pack.get("front_ref_u8")
            if ref_arr is None:
                ref_arr = control_pack["front_u8"][N // 2]
            ref_imgs = [Image.fromarray(ref_arr)]

        prompt, neg_prompt = _build_driving_prompt(
            is_night=control_pack.get("is_night", False),
            is_dusk=control_pack.get("is_dusk", False),
            street=control_pack.get("street", ""),
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        t0 = time.time()
        print(
            f"[MRV-VACE] Generating {N}f @ {W}x{H} | mode={mask_mode} | causvid={self.use_causvid} | "
            f"steps={steps} | cfg={guidance} | cond={conditioning_scale} | ref={use_ref_image}",
            flush=True,
        )
        out_frames = self.pipe(
            video=video_pils,
            mask=mask_pils,
            reference_images=ref_imgs,
            prompt=prompt,
            negative_prompt=neg_prompt if guidance > 1.0 else None,
            height=H,
            width=W,
            num_frames=N,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            conditioning_scale=float(conditioning_scale),
            generator=gen,
        ).frames[0]
        dt = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

        # Convert diffusers output (`list[PIL]` or `np.ndarray [N,H,W,3] in [0,1]`) -> uint8 [N,H,W,3]
        if isinstance(out_frames, np.ndarray):
            if out_frames.dtype != np.uint8:
                out_u8 = np.clip(out_frames * 255.0, 0, 255).round().astype(np.uint8)
            else:
                out_u8 = out_frames.copy()
        else:
            out_u8 = np.stack([np.asarray(fr.convert("RGB"), dtype=np.uint8) for fr in out_frames], axis=0)

        # Optional crisp eroded-feather ego re-composite (keeps VACE ground shadow & asphalt reflections intact!)
        raw_out_u8 = out_u8.copy()
        if recomposite_ego:
            kernel = np.ones((3, 3), dtype=np.uint8)
            for i in range(N):
                ea = ego_a_u8[i]
                if np.any(ea > 127):
                    er = cv2.erode(ea, kernel, iterations=1)
                    fe = cv2.GaussianBlur(er.astype(np.float32) / 255.0, (3, 3), 1.0)[:, :, None]
                    blended = out_u8[i].astype(np.float32) * (1.0 - fe) + ego_rgb_u8[i].astype(np.float32) * fe
                    out_u8[i] = np.clip(blended, 0, 255).round().astype(np.uint8)

        print(
            f"[MRV-VACE] DONE in {dt:.1f}s ({dt/max(N,1):.2f} s/f, {N/max(dt,1e-3):.2f} fps) | peak_vram={peak_gb:.2f} GB",
            flush=True,
        )
        return {
            "frames_u8": out_u8,
            "frames_raw_u8": raw_out_u8,
            "gen_sec": round(dt, 2),
            "sec_per_frame": round(dt / max(N, 1), 3),
            "gen_fps": round(N / max(dt, 1e-3), 2),
            "peak_vram_gb": round(peak_gb, 2),
            "mask_mode": mask_mode,
            "use_causvid": self.use_causvid,
            "steps": int(steps),
            "guidance": float(guidance),
            "conditioning_scale": float(conditioning_scale),
            "recomposite_ego": bool(recomposite_ego),
        }

    def release(self):
        del self.pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# 4. TRAINED `vace_blocks` LoRA + CAUSVID 0.70 / UNIPC 6-STEP SYNTHESIZER
# =============================================================================

_VACE_LORA_TARGET_RE = r"vace_blocks\.\d+\.(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2)|proj_out)"


class TrainedCausVidSynthesizer:
    """
    Runs our locally trained `F:\\TeslaCam` `vace_blocks` rank-16 LoRA (`models/mrv_vace_lora/latest.pt`)
    paired with `Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors` (`scale=0.70`) merged strictly
    into the disjoint NON-VACE base blocks, using zero text embeddings and `UniPC 6-step (flow_shift=5.0)`.

    Supports smooth long-clip (`81`-frame) generation via overlapping `17`-frame windows with
    fixed shared noise seed and linear crossfade blending (`mini-reality-view` joined-window recipe).
    """

    def __init__(
        self,
        project_root: str,
        lora_ckpt_path: Optional[str] = None,
        use_causvid: bool = True,
        causvid_scale: float = 0.70,
        vace_scale: float = 1.3,
    ):
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACETransformer3DModel
        from peft import LoraConfig

        self.project_root = project_root
        self.use_causvid = bool(use_causvid)
        self.vace_scale = float(vace_scale)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_dir = os.path.join(project_root, "models", "Wan2.1-VACE-1.3B-diffusers")
        causvid_path = os.path.join(project_root, "models", "wan_loras", "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors")
        if lora_ckpt_path is None:
            lora_ckpt_path = os.path.join(project_root, "models", "mrv_vace_lora", "latest.pt")
        if not os.path.isfile(lora_ckpt_path):
            raise FileNotFoundError(f"Missing trained vace_blocks LoRA: {lora_ckpt_path}")

        self.lora_ckpt_path = lora_ckpt_path
        self.model_dir = model_dir
        self._sched_cls = UniPCMultistepScheduler

        t0 = time.time()
        print(f"[MRV-Trained] Loading VAE + WanVACETransformer3DModel + LoRA ({os.path.basename(lora_ckpt_path)})...", flush=True)
        self.vae = AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(self.device).eval()
        self.vae.enable_tiling()

        self.tf = WanVACETransformer3DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=torch.bfloat16).to(self.device).eval()
        ckpt = torch.load(lora_ckpt_path, map_location="cpu", weights_only=False)
        self.lora_step = int(ckpt.get("step", 0))
        self.tf.add_adapter(
            LoraConfig(
                r=int(ckpt.get("rank", 16)),
                lora_alpha=int(ckpt.get("alpha", 16)),
                target_modules=ckpt.get("target_re", _VACE_LORA_TARGET_RE),
            )
        )
        params = dict(self.tf.named_parameters())
        loaded = 0
        with torch.no_grad():
            for k, v in ckpt["lora"].items():
                if k in params and params[k].shape == v.shape:
                    params[k].data.copy_(v.to(device=params[k].device, dtype=params[k].dtype))
                    loaded += 1
        print(f"[MRV-Trained] Loaded {loaded}/{len(ckpt['lora'])} vace_blocks LoRA tensors (step={self.lora_step})", flush=True)

        self.causvid_stats = None
        if self.use_causvid:
            self.causvid_stats = _merge_causvid_lora_into_transformer(self.tf, causvid_path, scale=causvid_scale)
        print(f"[MRV-Trained] Ready in {time.time() - t0:.1f}s (causvid={self.use_causvid}, scale={causvid_scale}, vace_scale={self.vace_scale})", flush=True)

    @torch.inference_mode()
    def _run_window(self, rgb_17: np.ndarray, cov_17: np.ndarray, steps: int, flow_shift: float, seed: int) -> np.ndarray:
        from types import SimpleNamespace
        from diffusers import WanVACEPipeline

        H, W = rgb_17.shape[1:3]
        codec = SimpleNamespace(
            vae=self.vae,
            vae_scale_factor_temporal=4,
            vae_scale_factor_spatial=8,
            transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
        )
        ct = torch.from_numpy(rgb_17).to(self.device).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0).to(torch.bfloat16)
        mt = torch.from_numpy(~cov_17).to(self.device)[None, None].to(torch.bfloat16)
        ct.masked_fill_(mt.bool(), 0.0)
        lat_v = WanVACEPipeline.prepare_video_latents(codec, ct, mt, reference_images=[[]], device=self.device)
        pm = WanVACEPipeline.prepare_masks(codec, mt, reference_images=[[]]).to(lat_v)
        ctx = torch.cat((lat_v, pm), dim=1).to(torch.bfloat16)

        text_zeros = torch.zeros((1, 1, 4096), device=self.device, dtype=torch.bfloat16)
        sc = torch.full((len(self.tf.vace_blocks),), self.vace_scale, device=self.device, dtype=torch.bfloat16)
        sched = self._sched_cls.from_config(self.model_dir, subfolder="scheduler", flow_shift=flow_shift)
        sched.set_timesteps(int(steps), device=self.device)

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        lat = torch.randn((1, 16, 5, H // 8, W // 8), device=self.device, generator=gen, dtype=torch.float32)
        for t_val in sched.timesteps:
            pred = self.tf(
                hidden_states=lat.to(torch.bfloat16),
                timestep=t_val.expand(1).long(),
                encoder_hidden_states=text_zeros,
                control_hidden_states=ctx,
                control_hidden_states_scale=sc,
            ).sample.float()
            lat = sched.step(pred, t_val, lat, return_dict=False)[0]

        lm = torch.tensor(self.vae.config.latents_mean, device=self.device, dtype=torch.float32).view(1, self.vae.config.z_dim, 1, 1, 1)
        ls = torch.tensor(self.vae.config.latents_std, device=self.device, dtype=torch.float32).view(1, self.vae.config.z_dim, 1, 1, 1)
        vid = self.vae.decode((lat * ls + lm).to(self.vae.dtype)).sample
        return ((vid[0].float().permute(1, 2, 3, 0).clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()

    def synthesize(
        self,
        control_pack: dict,
        steps: Optional[int] = None,
        flow_shift: Optional[float] = None,
        window_stride: int = 8,
        recomposite_ego: bool = True,
        ego_blend: float = 0.55,
        seed: int = 0,
    ) -> dict:
        ctrl_u8 = control_pack["control_u8"]  # (N, H, W, 3)
        ego_a_u8 = control_pack["ego_alpha_u8"]
        ego_rgb_u8 = control_pack["ego_rgb_u8"]
        sp_a_u8 = control_pack["splat_alpha_u8"]
        N, H, W = ctrl_u8.shape[:3]

        if steps is None:
            steps = 6 if self.use_causvid else 20
        if flow_shift is None:
            flow_shift = 5.0 if self.use_causvid else 3.0

        cov_all = (ego_a_u8 > 127) | (sp_a_u8 >= 26)
        win_len = 17
        starts = list(range(0, max(1, N - win_len + 1), max(1, window_stride)))
        if starts[-1] + win_len < N:
            starts.append(N - win_len)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        print(
            f"[MRV-Trained] Synthesizing {N}f @ {W}x{H} in {len(starts)} overlapping 17f windows "
            f"(stride={window_stride}, steps={steps}, shift={flow_shift}, vace_scale={self.vace_scale})...",
            flush=True,
        )

        acc_rgb = np.zeros((N, H, W, 3), dtype=np.float32)
        acc_w = np.zeros((N, 1, 1, 1), dtype=np.float32)
        # Smooth triangular ramp keeps window centers weighted strongly while eliminating seams!
        ramp = np.hanning(win_len + 2)[1:-1].astype(np.float32)
        ramp = np.maximum(ramp, 0.12)[:, None, None, None]

        for wi, s0 in enumerate(starts):
            s1 = s0 + win_len
            if s1 <= N:
                rgb_w = ctrl_u8[s0:s1]
                cov_w = cov_all[s0:s1]
            else:
                pad_n = s1 - N
                rgb_w = np.concatenate([ctrl_u8[s0:N], np.repeat(ctrl_u8[-1:], pad_n, axis=0)], axis=0)
                cov_w = np.concatenate([cov_all[s0:N], np.repeat(cov_all[-1:], pad_n, axis=0)], axis=0)
            out_w = self._run_window(rgb_w, cov_w, steps=steps, flow_shift=flow_shift, seed=seed)
            valid_n = min(win_len, N - s0)
            acc_rgb[s0 : s0 + valid_n] += out_w[:valid_n].astype(np.float32) * ramp[:valid_n]
            acc_w[s0 : s0 + valid_n] += ramp[:valid_n]
            print(f"  [Window {wi+1}/{len(starts)}] frames [{s0:02d}..{s0+valid_n-1:02d}] done ({time.time()-t0:.1f}s)", flush=True)

        out_u8 = np.clip(acc_rgb / np.maximum(acc_w, 1e-5), 0, 255).round().astype(np.uint8)
        raw_out_u8 = out_u8.copy()

        # Gentle feathered ego blend preserves VACE's grounded shadow/lighting while keeping taillights & plate crisp!
        if recomposite_ego and ego_blend > 0.0:
            kernel = np.ones((3, 3), dtype=np.uint8)
            for i in range(N):
                ea = ego_a_u8[i]
                if np.any(ea > 127):
                    er = cv2.erode(ea, kernel, iterations=1)
                    fe = cv2.GaussianBlur(er.astype(np.float32) / 255.0, (3, 3), 1.0)[:, :, None] * float(ego_blend)
                    blended = out_u8[i].astype(np.float32) * (1.0 - fe) + ego_rgb_u8[i].astype(np.float32) * fe
                    out_u8[i] = np.clip(blended, 0, 255).round().astype(np.uint8)

        dt = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        print(
            f"[MRV-Trained] DONE {N}f in {dt:.1f}s ({dt/max(N,1):.2f} s/f, {N/max(dt,1e-3):.2f} fps) | peak={peak_gb:.2f}GB",
            flush=True,
        )
        return {
            "frames_u8": out_u8,
            "frames_raw_u8": raw_out_u8,
            "gen_sec": round(dt, 2),
            "sec_per_frame": round(dt / max(N, 1), 3),
            "gen_fps": round(N / max(dt, 1e-3), 2),
            "peak_vram_gb": round(peak_gb, 2),
            "mask_mode": f"trained_vace_lora_step{self.lora_step}",
            "use_causvid": self.use_causvid,
            "steps": int(steps),
            "guidance": 1.0,
            "conditioning_scale": self.vace_scale,
            "recomposite_ego": bool(recomposite_ego),
        }

    def release(self):
        del self.tf, self.vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
