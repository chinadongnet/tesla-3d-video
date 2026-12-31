"""
Exact Hardware OpenGL Multi-Render-Target (MRT) 5-Channel G-Buffer Exporter for NeuralSRender
(`scripts/export_neuralsrender_gbuffers.py`).

Exports temporally flicker-free, pixel-aligned G-buffer sequences (`832x480` or `1280x704`, `4n+1` frames = `81` frames @ 16fps)
directly from our reconstructed `F:\\TeslaCam` physical 3D chase-view scene (`Beijing Jiaoda East Rd`):
  1. `basecolor.mp4` : Pure unlit PBR diffuse albedo (8K facades + 2.34cm/px HD orthophoto + 4K real vehicle atlas + Deep Blue Model Y; sky = 0)
  2. `depth.mp4`     : Globally normalized disparity/inverse-depth (near foreground = bright white, far/sky = 0)
  3. `normal.mp4`    : Camera-space / Simulator Z-up surface unit normals mapped to [0..255] (sky = 0)
  4. `metallic.mp4`  : Disney BRDF per-part metallic map (automotive clearcoat body/rims/chrome vs non-metallic asphalt/brick/tires; sky = 0)
  5. `roughness.mp4` : Disney BRDF per-part roughness map (glossy cabin glass & clearcoat vs matte asphalt/brick/tree bark; sky = 0)
Also exports:
  - `opengl_raw.mp4`   : Matching raw V4 OpenGL 3D chase render at identical timestamps & camera poses
  - `real_4cam_gt.mp4` : Synchronized undistorted 4-camera `F:\\TeslaCam` ground truth
  - `gbuffer_audit.jpg`: 5-channel G-Buffer diagnostic sheet across 4 keyframes
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import moderngl
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from camera_rectify import RectifiedCameraRig
from fsd15_renderer_4dgs import (
    FSD15HybridManifoldGL,
    _build_detailed_beijing_facade_mesh,
    _build_real_overpass_mesh,
    compute_fsd15_drone_camera,
)
from fsd_renderer import mat4_pos_yaw_scale, mat4_wheel_in_world
from gs4d_scene_engine import query_4d_actors_at_frame
from highpoly_traffic_assets import build_highpoly_traffic_assets
from renderer_gl import mat4_look_at, mat4_perspective
from sei_parser import SynchronizedTeslaClip
from tesla_model import build_tesla_model


# =============================================================================
# HARDWARE MRT G-BUFFER GLSL SHADERS (3 FLOAT32 COLOR TARGETS + DEPTH)
#   Target 0: out_bc  = vec4(unlit_albedo_rgb, 1.0)
#   Target 1: out_nrm = vec4(world_unit_normal_xyz, 1.0)
#   Target 2: out_mr  = vec4(metallic, roughness, 0.0, 1.0)
# =============================================================================

GBUF_ORTHO_VS = """
#version 330 core
in vec3 in_pos;
in vec2 in_uv;
uniform mat4 u_vp;
out vec3 v_wp;
out vec2 v_uv_wide;
void main() {
    v_wp = in_pos;
    v_uv_wide = in_uv;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

GBUF_ORTHO_FS = """
#version 330 core
in vec3 v_wp;
in vec2 v_uv_wide;

layout(location = 0) out vec4 out_bc;
layout(location = 1) out vec4 out_nrm;
layout(location = 2) out vec4 out_mr;

uniform sampler2D u_ortho_wide_rgb;
uniform sampler2D u_ortho_wide_a;
uniform sampler2D u_ortho_hd_rgba;
uniform float u_has_hd;
uniform vec4 u_hd_bounds;
uniform vec3 u_base_floor;
uniform float u_bg_mat_scale;

float hash2(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    float gr = (hash2(floor(v_wp.xz * 20.0)) - 0.5) * 0.020;
    vec3 col = u_base_floor + vec3(gr);

    if (v_uv_wide.x > 0.002 && v_uv_wide.x < 0.998 && v_uv_wide.y > 0.002 && v_uv_wide.y < 0.998) {
        vec3 wc = texture(u_ortho_wide_rgb, v_uv_wide).rgb;
        float wa = texture(u_ortho_wide_a, v_uv_wide).r;
        col = mix(col, wc, smoothstep(0.15, 0.85, wa));
    }

    if (u_has_hd > 0.5) {
        float hu = (v_wp.x - u_hd_bounds.x) / (u_hd_bounds.y - u_hd_bounds.x);
        float hv = (v_wp.z - u_hd_bounds.z) / (u_hd_bounds.w - u_hd_bounds.z);
        if (hu > 0.002 && hu < 0.998 && hv > 0.002 && hv < 0.998) {
            vec4 hd = texture(u_ortho_hd_rgba, vec2(hu, hv));
            float edge_f = smoothstep(0.0, 0.025, min(min(hu, 1.0 - hu), min(hv, 1.0 - hv)));
            col = mix(col, hd.rgb, smoothstep(0.10, 0.80, hd.a) * edge_f);
        }
    }

    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    // Painted lane markings slightly smoother (0.76) than weathered coarse asphalt aggregate (0.87)
    float rough = clamp(0.89 - 0.16 * smoothstep(0.48, 0.78, lum), 0.72, 0.91);

    out_bc  = vec4(clamp(col, 0.0, 1.0), 1.0);
    out_nrm = vec4(0.0, 1.0, 0.0, 1.0);
    out_mr  = vec4(0.0, rough * u_bg_mat_scale, 0.0, 1.0);
}
"""

GBUF_FACADE_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec3 in_tint;
in float in_is_tex;
uniform mat4 u_vp;
out vec3 v_wp;
out vec3 v_n;
out vec2 v_uv;
out vec3 v_tint;
out float v_is_tex;
void main() {
    v_wp = in_pos;
    v_n = normalize(in_normal);
    v_uv = in_uv;
    v_tint = in_tint;
    v_is_tex = in_is_tex;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

GBUF_FACADE_FS = """
#version 330 core
in vec3 v_wp;
in vec3 v_n;
in vec2 v_uv;
in vec3 v_tint;
in float v_is_tex;

layout(location = 0) out vec4 out_bc;
layout(location = 1) out vec4 out_nrm;
layout(location = 2) out vec4 out_mr;

uniform sampler2D u_tex_facade;
uniform vec3 u_eye_pos;
uniform float u_metallic_override;
uniform float u_roughness_override;
uniform float u_bg_mat_scale;

float h21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y);
}

void main() {
    float cam_d = length(u_eye_pos - v_wp);
    if (cam_d < 2.3) {
        discard;
    }

    vec3 N = normalize(v_n);
    if (dot(N, u_eye_pos - v_wp) < 0.0) {
        N = -N;
    }

    vec3 col;
    float met = u_metallic_override;
    float rough = u_roughness_override;

    if (v_is_tex > 0.5) {
        col = texture(u_tex_facade, v_uv).rgb;
        // Glass window panes in 8K facade texture are dark & bluish-neutral -> lower roughness so NeuralSRender adds real window reflections!
        float lum = dot(col, vec3(0.299, 0.587, 0.114));
        float is_win = (1.0 - smoothstep(0.14, 0.30, lum)) * step(0.12, fract(v_uv.y * 5.0));
        rough = mix(rough, 0.18, is_win * 0.75);
        met = mix(met, 0.12, is_win * 0.60);
    } else {
        if (abs(N.y) > 0.7) {
            float n1 = vnoise(v_wp.xz * 1.3);
            vec3 roof_base = mix(v_tint * 0.65, vec3(0.39, 0.40, 0.42), 0.72);
            col = roof_base * (0.90 + 0.16 * n1);
            rough = 0.90;
        } else {
            float brick_n = vnoise(vec2(v_wp.x + v_wp.z, v_wp.y * 2.4) * 4.0);
            col = v_tint * (0.84 + 0.12 * brick_n);
        }
    }

    out_bc  = vec4(clamp(col, 0.0, 1.0), 1.0);
    out_nrm = vec4(N, 1.0);
    out_mr  = vec4(clamp(met, 0.0, 1.0) * u_bg_mat_scale, clamp(rough, 0.0, 1.0) * u_bg_mat_scale, 0.0, 1.0);
}
"""

GBUF_VEH_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 u_vp;
uniform mat4 u_model;
out vec3 v_wp;
out vec3 v_wnrm;
out vec3 v_lpos;
out vec3 v_lnrm;
void main() {
    v_lpos = in_pos;
    v_lnrm = normalize(in_normal);
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_wp = wp.xyz;
    v_wnrm = normalize(mat3(u_model) * in_normal);
    gl_Position = u_vp * wp;
}
"""

GBUF_VEH_FS = """
#version 330 core
in vec3 v_wp;
in vec3 v_wnrm;
in vec3 v_lpos;
in vec3 v_lnrm;

layout(location = 0) out vec4 out_bc;
layout(location = 1) out vec4 out_nrm;
layout(location = 2) out vec4 out_mr;

uniform sampler2D u_veh_atlas;
uniform int u_slot;
uniform vec3 u_face_flags;
uniform vec3 u_veh_dims;
uniform float u_part_mode;

uniform vec3 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform vec3 u_emissive;
uniform vec3 u_eye_pos;
uniform float u_is_hero;

void main() {
    vec3 N = normalize(v_wnrm);
    if (dot(N, u_eye_pos - v_wp) < 0.0) {
        N = -N;
    }

    vec3 col = u_base_color;
    if (u_part_mode < 0.5 && u_slot >= 0) {
        float su0 = float(u_slot % 8) * 0.125;
        float sv0 = float(u_slot / 8) * 0.125;
        float bw = max(u_veh_dims.x, 1.0);
        float bh = max(u_veh_dims.y, 1.0);
        float bl = max(u_veh_dims.z, 2.0);

        float vp_y = clamp((bh * 0.92 - v_lpos.y) / max(bh * 0.92 - 0.18, 0.4), 0.025, 0.975);
        float fy_mask = smoothstep(0.04, 0.18, vp_y) * smoothstep(0.98, 0.84, vp_y);
        float tgt_lum = max(dot(u_base_color, vec3(0.299, 0.587, 0.114)), 0.10);

        float ur = clamp((v_lpos.x / (bw * 0.94)) + 0.5, 0.025, 0.975);
        float fx_r = smoothstep(0.04, 0.16, min(ur, 1.0 - ur));
        vec3 raw_r = texture(u_veh_atlas, vec2(su0 + ur * 0.0625, sv0 + vp_y * 0.0625)).rgb;
        vec3 tex_r = raw_r * clamp(mix(1.0, tgt_lum / max(dot(raw_r, vec3(0.299, 0.587, 0.114)), 0.08), 0.55), 0.72, 1.75);
        float has_r = u_face_flags.x * step(v_lnrm.z, -0.15) * fy_mask * fx_r;

        float uf = clamp(0.5 - (v_lpos.x / (bw * 0.94)), 0.025, 0.975);
        float fx_f = smoothstep(0.04, 0.16, min(uf, 1.0 - uf));
        vec3 raw_f = texture(u_veh_atlas, vec2(su0 + 0.0625 + uf * 0.0625, sv0 + vp_y * 0.0625)).rgb;
        vec3 tex_f = raw_f * clamp(mix(1.0, tgt_lum / max(dot(raw_f, vec3(0.299, 0.587, 0.114)), 0.08), 0.55), 0.72, 1.75);
        float has_f = u_face_flags.y * step(0.15, v_lnrm.z) * fy_mask * fx_f;

        float us = clamp((v_lpos.z / (bl * 0.94)) + 0.5, 0.020, 0.980);
        float fz_s = smoothstep(0.04, 0.14, min(us, 1.0 - us));
        vec3 raw_s = texture(u_veh_atlas, vec2(su0 + us * 0.125, sv0 + 0.0625 + vp_y * 0.0625)).rgb;
        vec3 tex_s = raw_s * clamp(mix(1.0, tgt_lum / max(dot(raw_s, vec3(0.299, 0.587, 0.114)), 0.08), 0.55), 0.72, 1.75);
        float has_s = u_face_flags.z * fy_mask * fz_s;

        vec3 an = abs(v_lnrm);
        float wx = pow(an.x, 3.2);
        float wy = pow(max(v_lnrm.y, 0.0), 3.0);
        float wz = pow(an.z, 3.2);
        float wsum = max(wx + wy + wz, 1e-4);

        vec3 photo_x = mix(u_base_color, tex_s, has_s * 0.78);
        float has_fb = (v_lnrm.z < 0.0) ? has_r : has_f;
        vec3 tex_fb = (v_lnrm.z < 0.0) ? tex_r : tex_f;
        vec3 photo_z = mix(u_base_color, tex_fb, has_fb * 0.80);

        col = (wx * photo_x + wz * photo_z + wy * u_base_color) / wsum;
    } else if (u_part_mode > 0.5 && u_part_mode < 1.5) {
        // Dark tinted automotive cabin glass albedo
        col = vec3(0.06, 0.08, 0.11);
    } else {
        col = clamp(u_base_color + u_emissive * 0.35, 0.0, 1.0);
    }

    out_bc  = vec4(clamp(col, 0.0, 1.0), 1.0);
    out_nrm = vec4(N, 1.0);
    out_mr  = vec4(clamp(u_metallic, 0.0, 1.0), clamp(u_roughness, 0.0, 1.0), u_is_hero, 1.0);
}
"""


class NeuralSRenderGBufferGL:
    """2x SSAA Hardware MRT G-Buffer Renderer sharing exact V4 3D world geometry."""

    def __init__(
        self,
        scene: dict,
        asset_dir: str,
        hd_meta: dict,
        out_w: int = 832,
        out_h: int = 480,
        ssaa: int = 2,
        steer_ratio: float = 14.5,
        include_jiaoda_props: bool = True,
    ):
        self.out_w = out_w
        self.out_h = out_h
        self.width = out_w * ssaa
        self.height = out_h * ssaa
        self.ssaa = ssaa
        self.steer_ratio = steer_ratio
        self.wheel_spin_rad = 0.0
        self.scene = scene
        self.hd_meta = hd_meta

        # Single standalone WGL context for Pass 1 G-Buffer export (Pass 2 renders lit OpenGL AFTER release())
        self.ctx = moderngl.create_standalone_context()
        self.prog_ortho = self.ctx.program(vertex_shader=GBUF_ORTHO_VS, fragment_shader=GBUF_ORTHO_FS)
        self.prog_facade = self.ctx.program(vertex_shader=GBUF_FACADE_VS, fragment_shader=GBUF_FACADE_FS)
        self.prog_veh = self.ctx.program(vertex_shader=GBUF_VEH_VS, fragment_shader=GBUF_VEH_FS)

        self.tex_bc = self.ctx.texture((self.width, self.height), 4, dtype="f4")
        self.tex_nrm = self.ctx.texture((self.width, self.height), 4, dtype="f4")
        self.tex_mr = self.ctx.texture((self.width, self.height), 4, dtype="f4")
        self.tex_dep = self.ctx.depth_texture((self.width, self.height))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.tex_bc, self.tex_nrm, self.tex_mr], depth_attachment=self.tex_dep)

        self.base_floor = (0.455, 0.465, 0.482)

        # 1. Orthophotos
        ortho_path = os.path.join(asset_dir, scene["meta"]["ortho_png"])
        o_bgra = cv2.imread(ortho_path, cv2.IMREAD_UNCHANGED)
        o_rgb = cv2.cvtColor(o_bgra[:, :, :3], cv2.COLOR_BGR2RGB)
        o_a = o_bgra[:, :, 3]
        oh, ow = o_rgb.shape[:2]
        self.tex_ortho_wide_rgb = self.ctx.texture((ow, oh), 3, data=o_rgb.tobytes())
        self.tex_ortho_wide_rgb.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex_ortho_wide_rgb.build_mipmaps()
        self.tex_ortho_wide_a = self.ctx.texture((ow, oh), 1, data=o_a.tobytes())

        self.has_hd_ortho = False
        self.hd_ortho_bounds = (-25.0, 23.0, -15.0, 225.0)
        if hd_meta and os.path.exists(hd_meta.get("ortho_hd_png", "")):
            hd_bgra = cv2.imread(hd_meta["ortho_hd_png"], cv2.IMREAD_UNCHANGED)
            hd_rgba = cv2.cvtColor(hd_bgra, cv2.COLOR_BGRA2RGBA)
            hh, hw = hd_rgba.shape[:2]
            self.tex_ortho_hd = self.ctx.texture((hw, hh), 4, data=hd_rgba.tobytes())
            self.tex_ortho_hd.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.tex_ortho_hd.build_mipmaps()
            self.tex_ortho_hd.anisotropy = 16.0
            self.tex_ortho_hd.repeat_x = False
            self.tex_ortho_hd.repeat_y = False
            self.hd_ortho_bounds = tuple(float(v) for v in hd_meta["ortho_hd_bounds"])
            self.has_hd_ortho = True
        else:
            self.tex_ortho_hd = self.ctx.texture((4, 4), 4)

        x_min, x_max, z_min, z_max = [float(v) for v in scene["meta"]["ortho_bounds"]]
        pad_g = 180.0
        gx0, gx1 = x_min - pad_g, x_max + pad_g
        gz0, gz1 = z_min - pad_g, z_max + pad_g
        u0, u1 = (gx0 - x_min) / (x_max - x_min), (gx1 - x_min) / (x_max - x_min)
        v0, v1 = (gz0 - z_min) / (z_max - z_min), (gz1 - z_min) / (z_max - z_min)
        ortho_q = np.array([
            gx0, 0.0, gz0, u0, v0,   gx1, 0.0, gz0, u1, v0,   gx1, 0.0, gz1, u1, v1,
            gx0, 0.0, gz0, u0, v0,   gx1, 0.0, gz1, u1, v1,   gx0, 0.0, gz1, u0, v1,
        ], dtype=np.float32)
        self.vao_ortho = self.ctx.vertex_array(self.prog_ortho, [(self.ctx.buffer(ortho_q.tobytes()), "3f 2f", "in_pos", "in_uv")])

        # 2. 8K Facades & Overpass
        self.active_spine = hd_meta.get("extended_spine", scene["spine"]) if hd_meta else scene["spine"]
        ext_facs = hd_meta.get("extended_facades", {}) if hd_meta else {}
        self.facade_vaos = {}
        self.facade_texs = {}
        for side_k, side_sign in (("left", +1.0), ("right", -1.0)):
            f_cfg = ext_facs.get(side_k, scene["facades"][side_k])
            hd_f_path = hd_meta.get(f"facade_{side_k}_8k", "") if hd_meta else ""
            f_path = hd_f_path if (hd_f_path and os.path.exists(hd_f_path)) else os.path.join(asset_dir, scene["facades"][side_k]["png"])
            f_bgra = cv2.imread(f_path, cv2.IMREAD_UNCHANGED)
            f_rgba = cv2.cvtColor(f_bgra, cv2.COLOR_BGRA2RGBA)
            fh, fw = f_rgba.shape[:2]
            ftex = self.ctx.texture((fw, fh), 4, data=f_rgba.tobytes())
            ftex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            ftex.build_mipmaps()
            ftex.anisotropy = 16.0
            ftex.repeat_x = False
            ftex.repeat_y = False
            self.facade_texs[side_k] = ftex
            fmesh = _build_detailed_beijing_facade_mesh(self.active_spine, f_cfg, side_sign, extrude_depth=15.5)
            self.facade_vaos[side_k] = self.ctx.vertex_array(
                self.prog_facade,
                [(self.ctx.buffer(fmesh.tobytes()), "3f 3f 2f 3f 1f", "in_pos", "in_normal", "in_uv", "in_tint", "in_is_tex")],
            )

        self.overpass_vao = None
        self.overpass_tex = None
        if hd_meta and os.path.exists(hd_meta.get("overpass_hd_png", "")):
            ov_bgr = cv2.imread(hd_meta["overpass_hd_png"], cv2.IMREAD_COLOR)
            ov_rgba = np.dstack([cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB), np.full(ov_bgr.shape[:2], 255, np.uint8)])
            oh_b, ow_b = ov_rgba.shape[:2]
            self.overpass_tex = self.ctx.texture((ow_b, oh_b), 4, data=ov_rgba.tobytes())
            self.overpass_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.overpass_tex.build_mipmaps()
            omesh = _build_real_overpass_mesh(self.active_spine, float(hd_meta.get("overpass_z", 161.2)))
            self.overpass_vao = self.ctx.vertex_array(
                self.prog_facade,
                [(self.ctx.buffer(omesh.tobytes()), "3f 3f 2f 3f 1f", "in_pos", "in_normal", "in_uv", "in_tint", "in_is_tex")],
            )

        # 3. Vehicle Atlas & 3D Assets
        self.vehicle_slots = hd_meta.get("vehicle_slots", {}) if hd_meta else {}
        if hd_meta and os.path.exists(hd_meta.get("vehicles_mega_atlas", "")):
            va_bgr = cv2.imread(hd_meta["vehicles_mega_atlas"], cv2.IMREAD_COLOR)
            va_rgb = cv2.cvtColor(va_bgr, cv2.COLOR_BGR2RGB)
            vh_a, vw_a = va_rgb.shape[:2]
            self.tex_veh_atlas = self.ctx.texture((vw_a, vh_a), 3, data=va_rgb.tobytes())
            self.tex_veh_atlas.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.tex_veh_atlas.build_mipmaps()
        else:
            self.tex_veh_atlas = self.ctx.texture((8, 8), 3)

        raw_assets = build_highpoly_traffic_assets()
        self.veh_vaos = {}
        for cn in ("sedan", "suv", "truck", "bus", "rider", "pedestrian", "winter_tree", "shared_bike"):
            self.veh_vaos[cn] = {
                pk: self._make_vao(self.prog_veh, v, n, f)
                for pk, (v, n, f) in raw_assets[cn].items()
                if len(v) > 0
            }

        if include_jiaoda_props:
            self.avenue_trees = FSD15HybridManifoldGL._generate_calibrated_avenue_trees(None, self.active_spine)
            self.sidewalk_bikes = FSD15HybridManifoldGL._generate_sidewalk_bike_placements(None, self.active_spine)
        else:
            raw_trees = scene.get("trees", []) or []
            self.avenue_trees = [
                (float(t["x"]), float(t["z"]))
                for t in raw_trees
                if isinstance(t, dict) and "x" in t and "z" in t
            ]
            self.sidewalk_bikes = []

        self.tesla = build_tesla_model()
        self.ego_vaos = {k: self._make_vao(self.prog_veh, v, n, f) for k, (v, n, f) in self.tesla["static_parts"].items() if len(v) > 0}
        self.wheel_vaos = {
            side: {pk: self._make_vao(self.prog_veh, v, n, f) for pk, (v, n, f) in parts.items() if len(v) > 0}
            for side, parts in self.tesla["wheel_meshes"].items()
        }

    def _make_vao(self, prog, v, n, f):
        inter = np.hstack([v, n]).astype(np.float32)
        vbo = self.ctx.buffer(inter.tobytes())
        ibo = self.ctx.buffer(f.astype(np.uint32).tobytes())
        return self.ctx.vertex_array(prog, [(vbo, "3f 3f", "in_pos", "in_normal")], index_buffer=ibo)

    def _set_mat(self, part_mode: float, base_col, metallic=0.2, roughness=0.3, emissive=(0.0, 0.0, 0.0), is_hero: float = 0.0):
        self.prog_veh["u_part_mode"].value = float(part_mode)
        self.prog_veh["u_base_color"].value = base_col
        self.prog_veh["u_metallic"].value = float(metallic)
        self.prog_veh["u_roughness"].value = float(roughness)
        self.prog_veh["u_emissive"].value = emissive
        self.prog_veh["u_is_hero"].value = float(is_hero)

    def render_frame_gbuffers(
        self,
        ef: dict,
        dt: float,
        active_objs: List[dict],
        eye_w: Tuple[float, float, float],
        tgt_w: Tuple[float, float, float],
        fov_y_deg: float,
        normal_mode: str = "camera",
        mat_mode: str = "vehicles_only",
        hide_trees: bool = False,
        hide_bikes: bool = False,
        near: float = 0.45,
        far: float = 260.0,
    ) -> Dict[str, np.ndarray]:
        bg_mat_scale = 0.0 if mat_mode in ("vehicles_only", "zero") else 1.0
        veh_mat_scale = 0.0 if mat_mode == "zero" else 1.0

        ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
        t_sec = float(ef["t"])
        self.wheel_spin_rad += (float(ef["v"]) * dt) / 0.345
        delta_rad = -math.radians(float(ef["steer"]) / self.steer_ratio)

        aspect = self.width / float(self.height)
        proj = mat4_perspective(fov_y_deg, aspect, near, far)
        view = mat4_look_at(eye_w, tgt_w)
        vp = proj @ view
        vp_bytes = vp.T.astype(np.float32).tobytes()

        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)
        # Clear all 3 MRT attachments to 0.0 (exact black sky convention!) and depth to 1.0
        self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        # 1. Ground Orthophoto
        self.tex_ortho_wide_rgb.use(location=0)
        self.tex_ortho_wide_a.use(location=1)
        self.tex_ortho_hd.use(location=2)
        self.prog_ortho["u_vp"].write(vp_bytes)
        self.prog_ortho["u_ortho_wide_rgb"].value = 0
        self.prog_ortho["u_ortho_wide_a"].value = 1
        self.prog_ortho["u_ortho_hd_rgba"].value = 2
        self.prog_ortho["u_has_hd"].value = 1.0 if self.has_hd_ortho else 0.0
        self.prog_ortho["u_hd_bounds"].value = self.hd_ortho_bounds
        self.prog_ortho["u_base_floor"].value = self.base_floor
        self.prog_ortho["u_bg_mat_scale"].value = bg_mat_scale
        self.vao_ortho.render(moderngl.TRIANGLES)

        # 2. 8K Beijing Brick Facades & Pedestrian Overpass
        self.prog_facade["u_vp"].write(vp_bytes)
        self.prog_facade["u_eye_pos"].value = tuple(float(v) for v in eye_w)
        self.prog_facade["u_metallic_override"].value = 0.0
        self.prog_facade["u_roughness_override"].value = 0.87
        self.prog_facade["u_bg_mat_scale"].value = bg_mat_scale
        for side_k in ("left", "right"):
            self.facade_texs[side_k].use(location=3)
            self.prog_facade["u_tex_facade"].value = 3
            self.facade_vaos[side_k].render(moderngl.TRIANGLES)

        if self.overpass_vao is not None and self.overpass_tex is not None:
            self.overpass_tex.use(location=3)
            self.prog_facade["u_tex_facade"].value = 3
            self.prog_facade["u_metallic_override"].value = 0.35
            self.prog_facade["u_roughness_override"].value = 0.52
            self.overpass_vao.render(moderngl.TRIANGLES)

        # 3. Trees, Shared Bikes & Dynamic/Parked Traffic Vehicles
        self.tex_veh_atlas.use(location=4)
        self.prog_veh["u_veh_atlas"].value = 4
        self.prog_veh["u_vp"].write(vp_bytes)
        self.prog_veh["u_eye_pos"].value = tuple(float(v) for v in eye_w)

        self.prog_veh["u_slot"].value = -1
        self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
        self.prog_veh["u_veh_dims"].value = (1.0, 1.0, 1.0)
        if not hide_trees:
            for t_idx, (tx, tz) in enumerate(self.avenue_trees):
                if math.hypot(tx - ex, tz - ez) > 105.0 or math.hypot(tx - eye_w[0], tz - eye_w[2]) < 7.2:
                    continue
                tyaw = (t_idx * 1.618) % (2.0 * math.pi)
                hsc = 0.92 + 0.18 * ((t_idx * 7) % 5) / 4.0
                m_t = mat4_pos_yaw_scale(tx, 0.0, tz, tyaw, 0.92, hsc, 0.92)
                self.prog_veh["u_model"].write(m_t.T.astype(np.float32).tobytes())
                self._set_mat(3.0, (0.31, 0.285, 0.265), metallic=0.0, roughness=0.92 * bg_mat_scale)
                self.veh_vaos["winter_tree"]["trunk"].render(moderngl.TRIANGLES)

        if not hide_bikes:
            for bx, bz, byaw, bcol in self.sidewalk_bikes:
                if abs(bz - ez) > 78.0:
                    continue
                mb = mat4_pos_yaw_scale(bx, 0.0, bz, byaw)
                self.prog_veh["u_model"].write(mb.T.astype(np.float32).tobytes())
                self._set_mat(2.0, bcol, metallic=0.35 * bg_mat_scale, roughness=0.28 * bg_mat_scale)
                self.veh_vaos["shared_bike"]["body"].render(moderngl.TRIANGLES)
                self._set_mat(2.0, (0.11, 0.12, 0.14), metallic=0.10 * bg_mat_scale, roughness=0.75 * bg_mat_scale)
                self.veh_vaos["shared_bike"]["trim"].render(moderngl.TRIANGLES)

        v_dims_map = {
            "sedan": (1.88, 1.48, 4.66),
            "suv":   (1.98, 1.70, 4.80),
            "truck": (2.34, 2.92, 6.40),
            "bus":   (2.52, 3.12, 9.60),
        }
        for obj in active_objs:
            cls = obj["cls"]
            if cls not in self.veh_vaos:
                continue
            vaos = self.veh_vaos[cls]
            m = mat4_pos_yaw_scale(obj["xw"], 0.0, obj["zw"], obj["yaw"])
            self.prog_veh["u_model"].write(m.T.astype(np.float32).tobytes())

            r_c, g_c, b_c = [v / 255.0 for v in obj["rgb"]]
            lum_c = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
            sat_c = max(r_c, g_c, b_c) - min(r_c, g_c, b_c)
            if cls in v_dims_map:
                if sat_c < 0.085:
                    if lum_c >= 0.49:
                        paint_col = (0.91, 0.92, 0.94)
                    elif lum_c >= 0.40:
                        paint_col = (0.72, 0.74, 0.77)
                    elif lum_c >= 0.30:
                        paint_col = (0.43, 0.45, 0.48)
                    else:
                        paint_col = (0.11, 0.12, 0.14)
                else:
                    gain_c = min(1.42, max(1.12, 0.58 / max(lum_c, 0.18)))
                    mean_c = (r_c + g_c + b_c) / 3.0
                    paint_col = (
                        float(np.clip(mean_c * gain_c + (r_c - mean_c) * 1.45, 0.08, 0.94)),
                        float(np.clip(mean_c * gain_c + (g_c - mean_c) * 1.45, 0.08, 0.94)),
                        float(np.clip(mean_c * gain_c + (b_c - mean_c) * 1.45, 0.08, 0.95)),
                    )
            else:
                paint_col = (
                    float(np.clip(r_c * 0.96 + 0.01, 0.05, 0.95)),
                    float(np.clip(g_c * 0.96 + 0.01, 0.05, 0.95)),
                    float(np.clip(b_c * 0.96 + 0.02, 0.06, 0.96)),
                )

            if cls in v_dims_map:
                slot_info = self.vehicle_slots.get(str(obj["id"]))
                if slot_info is not None:
                    slot_id = int(slot_info["slot"])
                    has_r = 1.0 if slot_info.get("has_rear") else 0.0
                    has_f = 1.0 if slot_info.get("has_front") else 0.0
                    has_s = 1.0 if slot_info.get("has_side") else 0.0
                else:
                    slot_id = -1
                    has_r = has_f = has_s = 0.0

                self.prog_veh["u_slot"].value = slot_id
                self.prog_veh["u_face_flags"].value = (has_r, has_f, has_s)
                self.prog_veh["u_veh_dims"].value = v_dims_map[cls]

                self._set_mat(0.0, paint_col, metallic=0.45 * veh_mat_scale, roughness=0.16 * veh_mat_scale)
                vaos["body"].render(moderngl.TRIANGLES)

                self._set_mat(1.0, (0.06, 0.08, 0.11), metallic=0.15 * veh_mat_scale, roughness=0.05 * veh_mat_scale)
                vaos["glass"].render(moderngl.TRIANGLES)

                self.prog_veh["u_slot"].value = -1
                self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
                if "trim" in vaos:
                    self._set_mat(2.0, (0.08, 0.085, 0.095), metallic=0.25 * veh_mat_scale, roughness=0.38 * veh_mat_scale)
                    vaos["trim"].render(moderngl.TRIANGLES)
                self._set_mat(2.0, (0.08, 0.085, 0.095), metallic=0.0, roughness=0.85 * veh_mat_scale)
                vaos["wheels"].render(moderngl.TRIANGLES)
                if "rims" in vaos:
                    self._set_mat(2.0, (0.65, 0.68, 0.72), metallic=0.88 * veh_mat_scale, roughness=0.18 * veh_mat_scale)
                    vaos["rims"].render(moderngl.TRIANGLES)
                if "headlights" in vaos:
                    self._set_mat(2.0, (0.95, 0.98, 1.00), metallic=0.15 * veh_mat_scale, roughness=0.08 * veh_mat_scale, emissive=(0.5, 0.55, 0.65))
                    vaos["headlights"].render(moderngl.TRIANGLES)
                brk_em = (1.4, 0.08, 0.04) if obj["braking"] else (0.35, 0.03, 0.02)
                self._set_mat(2.0, (0.68, 0.06, 0.05), metallic=0.10 * veh_mat_scale, roughness=0.12 * veh_mat_scale, emissive=brk_em)
                vaos["taillights"].render(moderngl.TRIANGLES)
                if "plate" in vaos:
                    is_ev = (int(obj["id"]) % 3 == 0)
                    p_col = (0.18, 0.70, 0.36) if is_ev else (0.11, 0.28, 0.68)
                    self._set_mat(2.0, p_col, metallic=0.08 * veh_mat_scale, roughness=0.35 * veh_mat_scale)
                    vaos["plate"].render(moderngl.TRIANGLES)
            elif cls == "rider":
                self.prog_veh["u_slot"].value = -1
                self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
                rid = int(obj["id"])
                j_col = (0.88, 0.68, 0.08) if (rid % 4 == 0) else ((0.15, 0.23, 0.37) if (rid % 2 == 0) else (0.20, 0.21, 0.24))
                self._set_mat(2.0, j_col, metallic=0.05 * veh_mat_scale, roughness=0.62 * veh_mat_scale)
                vaos["body"].render(moderngl.TRIANGLES)
                if "trim" in vaos:
                    self._set_mat(2.0, (0.12, 0.13, 0.15), metallic=0.20 * veh_mat_scale, roughness=0.40 * veh_mat_scale)
                    vaos["trim"].render(moderngl.TRIANGLES)
                self._set_mat(2.0, (0.09, 0.095, 0.105), metallic=0.0, roughness=0.85 * veh_mat_scale)
                vaos["wheels"].render(moderngl.TRIANGLES)
                self._set_mat(2.0, (0.76, 0.10, 0.08), metallic=0.10 * veh_mat_scale, roughness=0.15 * veh_mat_scale, emissive=(0.45, 0.04, 0.03))
                vaos["taillights"].render(moderngl.TRIANGLES)
            elif cls == "pedestrian":
                self.prog_veh["u_slot"].value = -1
                self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
                self._set_mat(2.0, paint_col, metallic=0.0, roughness=0.78 * veh_mat_scale)
                vaos["body"].render(moderngl.TRIANGLES)
                if "trim" in vaos:
                    self._set_mat(2.0, (0.12, 0.13, 0.15), metallic=0.0, roughness=0.82 * veh_mat_scale)
                    vaos["trim"].render(moderngl.TRIANGLES)

        # 4. Hero Deep Blue Metallic Tesla Model Y + 36Hz Spinning/Steering Wheels
        self.prog_veh["u_slot"].value = -1
        self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
        self.prog_veh["u_veh_dims"].value = (1.92, 1.62, 4.75)

        for _, (lx, ly, lz, side_sign, is_front) in self.tesla["wheel_positions"].items():
            sk = "left" if side_sign > 0 else "right"
            m_w = mat4_wheel_in_world(ex, ez, psi, lx, ly, lz, delta_rad if is_front else 0.0, self.wheel_spin_rad)
            self.prog_veh["u_model"].write(m_w.T.astype(np.float32).tobytes())
            self._set_mat(2.0, (0.075, 0.080, 0.090), metallic=0.0, roughness=0.84 * veh_mat_scale, is_hero=1.0)
            self.wheel_vaos[sk]["tire"].render(moderngl.TRIANGLES)
            self._set_mat(2.0, (0.28, 0.30, 0.34), metallic=0.88 * veh_mat_scale, roughness=0.20 * veh_mat_scale, is_hero=1.0)
            self.wheel_vaos[sk]["rim"].render(moderngl.TRIANGLES)
            self._set_mat(2.0, (0.76, 0.10, 0.10), metallic=0.40 * veh_mat_scale, roughness=0.28 * veh_mat_scale, is_hero=1.0)
            self.wheel_vaos[sk]["caliper"].render(moderngl.TRIANGLES)

        blink_wave = 1.0 if (math.sin(t_sec * 2.0 * math.pi * 1.65) > -0.1) else 0.0
        bl_on = (ef.get("bL", 0) == 1 and blink_wave > 0.5)
        br_on = (ef.get("bR", 0) == 1 and blink_wave > 0.5)
        brk_on = (ef.get("brk", 0) == 1)

        m_ego = mat4_pos_yaw_scale(ex, 0.0, ez, psi)
        self.prog_veh["u_model"].write(m_ego.T.astype(np.float32).tobytes())
        ego_mats = {
            "trim":       (2.0, (0.068, 0.074, 0.084), 0.25 * veh_mat_scale, 0.36 * veh_mat_scale, (0.0, 0.0, 0.0)),
            "plate":      (2.0, (0.17, 0.68, 0.35),    0.08 * veh_mat_scale, 0.34 * veh_mat_scale, (0.0, 0.0, 0.0)),
            "body":       (2.0, (0.065, 0.205, 0.540), 0.65 * veh_mat_scale, 0.15 * veh_mat_scale, (0.0, 0.0, 0.0)),
            "glass":      (1.0, (0.060, 0.080, 0.110), 0.18 * veh_mat_scale, 0.04 * veh_mat_scale, (0.0, 0.0, 0.0)),
            "headlights": (2.0, (0.95, 0.98, 1.00),    0.12 * veh_mat_scale, 0.08 * veh_mat_scale, (0.6, 0.65, 0.75)),
            "taillights": (2.0, (0.72, 0.06, 0.05),    0.10 * veh_mat_scale, 0.12 * veh_mat_scale, (1.4, 0.08, 0.04) if brk_on else (0.45, 0.03, 0.02)),
            "blinker_l":  (2.0, (0.96, 0.55, 0.05) if bl_on else (0.24, 0.16, 0.06), 0.10 * veh_mat_scale, 0.15 * veh_mat_scale, (1.4, 0.7, 0.03) if bl_on else (0.0, 0.0, 0.0)),
            "blinker_r":  (2.0, (0.96, 0.55, 0.05) if br_on else (0.24, 0.16, 0.06), 0.10 * veh_mat_scale, 0.15 * veh_mat_scale, (1.4, 0.7, 0.03) if br_on else (0.0, 0.0, 0.0)),
        }
        for pk, (pmode, col, met, rough, em) in ego_mats.items():
            if pk in self.ego_vaos:
                self._set_mat(pmode, col, metallic=met, roughness=rough, emissive=em, is_hero=1.0)
                self.ego_vaos[pk].render(moderngl.TRIANGLES)

        # Read back 2x SSAA float32 buffers
        bc_raw = np.flipud(np.frombuffer(self.tex_bc.read(), dtype=np.float32).reshape((self.height, self.width, 4)))
        nrm_raw = np.flipud(np.frombuffer(self.tex_nrm.read(), dtype=np.float32).reshape((self.height, self.width, 4)))
        mr_raw = np.flipud(np.frombuffer(self.tex_mr.read(), dtype=np.float32).reshape((self.height, self.width, 4)))
        dep_buf = np.flipud(np.frombuffer(self.tex_dep.read(), dtype=np.float32).reshape((self.height, self.width)))

        valid_hi = (dep_buf < 0.99985) & (bc_raw[:, :, 3] > 0.5)
        ndc_z = dep_buf * 2.0 - 1.0
        z_cam = (2.0 * near * far) / np.maximum(far + near - ndc_z * (far - near), 1e-5)

        # 1. Disparity / Inverse Depth normalized globally [0..1] (near=bright white, sky=0 black)
        inv_d = 1.0 / (z_cam + 3.8)
        d_lo = 1.0 / (165.0 + 3.8)
        d_hi = 1.0 / (4.2 + 3.8)
        dep_norm_hi = np.clip((inv_d - d_lo) / (d_hi - d_lo), 0.0, 1.0)
        dep_norm_hi = np.power(dep_norm_hi, 0.82)
        dep_norm_hi[~valid_hi] = 0.0

        # 2. World Normal -> OpenGL Camera Space (+X right, +Y up, +Z toward camera)
        R_view = view[:3, :3].astype(np.float32)  # rows: s (+X_cam), u (+Y_cam), -f (+Z_cam)
        nw = nrm_raw[:, :, :3]
        nc = np.einsum("ij,hwj->hwi", R_view, nw)
        n_len = np.linalg.norm(nc, axis=-1, keepdims=True)
        nc = np.where(n_len > 1e-4, nc / np.maximum(n_len, 1e-4), 0.0)

        if normal_mode == "ue5":
            # UE5 GenReal-City Stage-I G-buffer projector convention (+Z_cam -> R, -X_cam -> G, +Y_cam -> B)
            n_enc = np.stack([nc[:, :, 2], -nc[:, :, 0], nc[:, :, 1]], axis=-1)
        else:
            # DiffusionRenderer GenReal-DV Stage-II camera-space convention (+X_cam -> R, +Y_cam -> G, +Z_cam -> B)
            n_enc = nc
        nrm_rgb_hi = np.where(valid_hi[:, :, None], np.clip(n_enc * 0.5 + 0.5, 0.0, 1.0), 0.0)

        bc_rgb_hi = np.where(valid_hi[:, :, None], np.clip(bc_raw[:, :, :3], 0.0, 1.0), 0.0)
        met_hi = np.where(valid_hi, np.clip(mr_raw[:, :, 0], 0.0, 1.0), 0.0)
        rgh_hi = np.where(valid_hi, np.clip(mr_raw[:, :, 1], 0.0, 1.0), 0.0)

        # Clean SSAA downsample to (out_w, out_h)
        bc_u8 = np.clip(cv2.resize(bc_rgb_hi, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).round().astype(np.uint8)
        dep_u8_1 = np.clip(cv2.resize(dep_norm_hi, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).round().astype(np.uint8)
        dep_u8 = np.repeat(dep_u8_1[:, :, None], 3, axis=2)

        # Re-normalize downsampled normals on valid foreground mask so edges don't get dark averaged vectors
        valid_lo = cv2.resize(valid_hi.astype(np.float32), (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) > 0.45
        n_enc_lo = cv2.resize(n_enc, (self.out_w, self.out_h), interpolation=cv2.INTER_NEAREST)
        n_enc_lo_aa = cv2.resize(n_enc, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
        n_aa_len = np.linalg.norm(n_enc_lo_aa, axis=-1, keepdims=True)
        n_use = np.where(n_aa_len > 0.75, n_enc_lo_aa / np.maximum(n_aa_len, 1e-4), n_enc_lo)
        nrm_u8 = np.where(valid_lo[:, :, None], np.clip((n_use * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8), 0)

        met_u8_1 = np.clip(cv2.resize(met_hi, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).round().astype(np.uint8)
        met_u8 = np.repeat(met_u8_1[:, :, None], 3, axis=2)
        rgh_u8_1 = np.clip(cv2.resize(rgh_hi, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).round().astype(np.uint8)
        rgh_u8 = np.repeat(rgh_u8_1[:, :, None], 3, axis=2)

        # Exact metric depth (meters, 0.0 = sky) & hero vehicle mask for inverse-projective neural texture baking
        z_metric_hi = np.where(valid_hi, z_cam, 0.0).astype(np.float32)
        z_metric_lo = cv2.resize(z_metric_hi, (self.out_w, self.out_h), interpolation=cv2.INTER_NEAREST).astype(np.float16)
        hero_hi = (valid_hi & (mr_raw[:, :, 2] > 0.5)).astype(np.uint8)
        hero_lo = (cv2.resize(hero_hi.astype(np.float32), (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) > 0.1).astype(np.uint8)

        return {
            "basecolor": bc_u8,
            "depth": dep_u8,
            "normal": nrm_u8,
            "metallic": met_u8,
            "roughness": rgh_u8,
            "depth_m": z_metric_lo,
            "hero_mask": hero_lo,
        }

    def release(self):
        self.ctx.release()


def render_lit_opengl_pass(
    scene: dict,
    asset_dir: str,
    hd_meta: dict,
    frame_records: List[tuple],
    out_w: int,
    out_h: int,
    dt_out: float,
    steer_ratio: float,
    include_jiaoda_props: bool,
) -> List[np.ndarray]:
    """Pass 2: Standalone WGL context for crisp uncorrupted lit OpenGL comparison frames."""
    lit_gl = FSD15HybridManifoldGL(
        scene=scene,
        asset_dir=asset_dir,
        hd_meta=hd_meta,
        width=out_w * 2,
        height=out_h * 2,
        steer_ratio=steer_ratio,
    )
    if not include_jiaoda_props:
        raw_trees = scene.get("trees", []) or []
        lit_gl.avenue_trees = [
            (float(t["x"]), float(t["z"]))
            for t in raw_trees
            if isinstance(t, dict) and "x" in t and "z" in t
        ]
        lit_gl.sidewalk_bikes = []

    out_frames: List[np.ndarray] = []
    try:
        for ef, active_objs, eye_w, tgt_w, fov_y_deg in frame_records:
            base_rgb, base_z = lit_gl.render_base_and_real_actors(ef, active_objs, eye_w, tgt_w, fov_y_deg)
            ego_rgb, ego_a, ego_z = lit_gl.render_ego(ef, dt_out, eye_w, tgt_w, fov_y_deg)
            vis_ego = np.where(ego_z < base_z + 0.18, ego_a, 0.0)[:, :, None]
            lit_comp = np.clip((base_rgb * (1.0 - vis_ego) + ego_rgb * vis_ego) * 255.0, 0, 255).astype(np.uint8)
            out_frames.append(cv2.resize(lit_comp, (out_w, out_h), interpolation=cv2.INTER_AREA))
    finally:
        lit_gl.release()
    return out_frames


def write_rgb_mp4(frames: List[np.ndarray], out_path: str, fps: float = 16.0, crf: int = 15):
    H, W = frames[0].shape[:2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
        "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path}")


def make_4cam_tile(rig: RectifiedCameraRig, raw_frs: dict, ef: dict, out_w: int, out_h: int) -> np.ndarray:
    tw, th = out_w // 2, out_h // 2
    cams = [("front", "FRONT GT"), ("back", "BACK GT"), ("left_repeater", "LEFT GT"), ("right_repeater", "RIGHT GT")]
    tiles = []
    for ck, lbl in cams:
        bgr = cv2.resize(rig.rectify_frame(ck, raw_frs[ck]), (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(bgr, (0, 0), (tw, 22), (18, 22, 28), -1)
        cv2.putText(bgr, f"{lbl} t={ef['t']:.1f}s", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 230, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    if grid.shape[1] != out_w or grid.shape[0] != out_h:
        grid = cv2.resize(grid, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return grid


def label_panel(rgb: np.ndarray, text: str) -> np.ndarray:
    out = rgb.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], len(text) * 10 + 18), 26), (16, 20, 28), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 246, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", default="", help="Optional generic output/clip_cache/3dai_* directory")
    ap.add_argument("--scene-json", default=os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json"))
    ap.add_argument("--gs4d-npz", default=os.path.join(ROOT_DIR, "output", "poc_route1_4dgs", "jiaoda_4dgs_clean.npz"))
    ap.add_argument("--hd-meta", default=os.path.join(ROOT_DIR, "output", "hd_rebake", "hd_rebake_meta.json"))
    ap.add_argument("--calib-json", default=os.path.join(ROOT_DIR, "config", "calibration.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "output", "neuralsrender_poc"))
    ap.add_argument("--out-tag", default="", help="Explicit output subfolder name under --out-dir")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--num-frames", type=int, default=81, help="Must satisfy 4n + 1 (e.g. 17, 49, 81)")
    ap.add_argument("--fps", type=float, default=16.0)
    ap.add_argument("--start-sec", type=float, default=1.5, help="Start offset within reconstructed 3D drive")
    ap.add_argument("--normal-mode", choices=["camera", "ue5"], default="camera")
    ap.add_argument("--mat-mode", choices=["vehicles_only", "full", "zero"], default="vehicles_only")
    ap.add_argument("--clean-static-bake", action="store_true", help="Hide dynamic traffic & bikes; save float16 depth_m.npy + hero_mask.npy for exact neural texture re-baking")
    ap.add_argument("--hide-trees", action="store_true", help="Hide avenue trees during export so building facades are unoccluded")
    ap.add_argument("--fov-override", type=float, default=0.0, help="Override chase camera vertical FOV in degrees when > 0")
    ap.add_argument("--skip-opengl-raw", action="store_true", help="Skip Pass 2 opengl_raw.mp4 rendering (faster for batch bake passes)")
    ap.add_argument("--batch-starts", default="", help="Optional comma-separated start_sec values to export multiple passes in one persistent GL session")
    ap.add_argument("--batch-tags", default="", help="Optional comma-separated output subfolder tags matching --batch-starts")
    args = ap.parse_args()

    assert (args.num_frames - 1) % 4 == 0, f"num_frames ({args.num_frames}) must satisfy 4n + 1!"
    os.makedirs(args.out_dir, exist_ok=True)

    if args.batch_starts:
        batch_starts = [float(x.strip()) for x in args.batch_starts.split(",") if x.strip() != ""]
        batch_tags = [x.strip() for x in args.batch_tags.split(",") if x.strip()] if args.batch_tags else [f"pass_{i}" for i in range(len(batch_starts))]
        if len(batch_tags) != len(batch_starts):
            raise ValueError(f"--batch-tags count ({len(batch_tags)}) must match --batch-starts ({len(batch_starts)})")
    else:
        batch_starts = [float(args.start_sec)]
        batch_tags = [args.out_tag if args.out_tag else f"{args.width}x{args.height}_{args.num_frames}f_{args.normal_mode}_{args.mat_mode}"]

    include_jiaoda_props = True
    if args.clip_dir:
        cdir = os.path.abspath(args.clip_dir)
        args.scene_json = os.path.join(cdir, "scene.json")
        args.gs4d_npz = os.path.join(cdir, "actors_4dgs.npz")
        args.hd_meta = os.path.join(cdir, "hd_meta.json")
        include_jiaoda_props = False

    scene = json.load(open(args.scene_json, "r", encoding="utf-8"))
    hd_meta = json.load(open(args.hd_meta, "r", encoding="utf-8")) if os.path.exists(args.hd_meta) else {}
    calib = json.load(open(args.calib_json, "r", encoding="utf-8"))
    calib["cameras"]["left_repeater"]["pitch_deg"] = -10.4
    rig = RectifiedCameraRig(calib, rect_w=640, rect_h=480)

    gs_data = np.load(args.gs4d_npz, allow_pickle=False)
    actor_nodes = json.loads(str(gs_data["actors_json"]))

    fps_src = float(scene["meta"]["fps"])
    ego_frames = scene["ego_frames"]
    asset_dir = os.path.dirname(os.path.abspath(args.scene_json))
    steer_ratio = float(calib["vehicle"].get("steering_ratio", 14.5))

    renderer = NeuralSRenderGBufferGL(
        scene=scene,
        asset_dir=asset_dir,
        hd_meta=hd_meta,
        out_w=args.width,
        out_h=args.height,
        ssaa=2,
        steer_ratio=steer_ratio,
        include_jiaoda_props=include_jiaoda_props,
    )

    clip_path = scene["meta"]["clip_path"]
    has_clip = os.path.exists(clip_path + "-front.mp4") or os.path.exists(clip_path)
    clip = SynchronizedTeslaClip(clip_path) if has_clip else None
    raw_sync_cap = None
    raw_sync_path = os.path.join(asset_dir, "raw_4cam_sync.mp4")
    if clip is None and os.path.exists(raw_sync_path) and not args.skip_opengl_raw:
        raw_sync_cap = cv2.VideoCapture(raw_sync_path)

    dt_out = 1.0 / args.fps
    max_start = max(0.0, (len(ego_frames) - 1) / fps_src - (args.num_frames - 1) * dt_out)
    t_all = time.time()

    try:
        for b_idx, (tag, req_start) in enumerate(zip(batch_tags, batch_starts)):
            streams = {k: [] for k in ("basecolor", "depth", "normal", "metallic", "roughness", "opengl_raw", "gt_4cam")}
            depth_m_list = []
            hero_mask_list = []
            bake_frames_meta = []
            frame_records = []
            start_sec = min(max(0.0, req_start), max_start)
            if clip is not None and not args.skip_opengl_raw:
                idx0 = min(len(ego_frames) - 1, max(0, int(round(start_sec * fps_src))))
                clip.seek_frame(int(ego_frames[idx0]["f"]))
            t0 = time.time()

            print(
                f"[GBuffer-Export] [{b_idx+1}/{len(batch_tags)} {tag}] {args.num_frames} frames @ {args.width}x{args.height} "
                f"(normal={args.normal_mode}, mat={args.mat_mode}, clean_bake={args.clean_static_bake}, "
                f"hide_trees={args.hide_trees}, fov_ov={args.fov_override}, jiaoda_props={include_jiaoda_props}, "
                f"start={start_sec:.2f}s) from {clip_path}...",
                flush=True,
            )

            for k in range(args.num_frames):
                t_rel = start_sec + k * dt_out
                ego_idx = min(len(ego_frames) - 1, max(0, int(round(t_rel * fps_src))))
                ef = ego_frames[ego_idx]
                ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])

                eye_l, tgt_l, fov_y = compute_fsd15_drone_camera(ego_frames, ego_idx)
                if args.fov_override > 0.0:
                    fov_y = float(args.fov_override)
                c, s = math.cos(psi), math.sin(psi)
                eye_w = (ex + eye_l[0] * c + eye_l[2] * s, eye_l[1], ez - eye_l[0] * s + eye_l[2] * c)
                tgt_w = (ex + tgt_l[0] * c + tgt_l[2] * s, tgt_l[1], ez - tgt_l[0] * s + tgt_l[2] * c)

                active_objs = [] if args.clean_static_bake else query_4d_actors_at_frame(actor_nodes, int(ef["f"]), ex, ez, psi)
                frame_records.append((ef, active_objs, eye_w, tgt_w, fov_y))
                bake_frames_meta.append({
                    "k": k,
                    "f": int(ef["f"]),
                    "t": round(float(ef["t"]), 4),
                    "ex": round(ex, 4),
                    "ez": round(ez, 4),
                    "psi": round(psi, 6),
                    "eye_w": [round(float(v), 5) for v in eye_w],
                    "tgt_w": [round(float(v), 5) for v in tgt_w],
                    "fov_y": round(float(fov_y), 4),
                })
                res = renderer.render_frame_gbuffers(
                    ef, dt_out, active_objs, eye_w, tgt_w, fov_y,
                    normal_mode=args.normal_mode,
                    mat_mode=args.mat_mode,
                    hide_trees=args.hide_trees,
                    hide_bikes=args.clean_static_bake,
                )

                for key in ("basecolor", "depth", "normal", "metallic", "roughness"):
                    streams[key].append(res[key])
                if args.clean_static_bake:
                    depth_m_list.append(res["depth_m"])
                    hero_mask_list.append(res["hero_mask"])

                if not args.skip_opengl_raw:
                    if clip is not None:
                        raw_frs, _ = clip.read_at(int(ef["f"]))
                        streams["gt_4cam"].append(make_4cam_tile(rig, raw_frs, ef, args.width, args.height))
                    elif raw_sync_cap is not None:
                        raw_sync_cap.set(cv2.CAP_PROP_POS_FRAMES, ego_idx)
                        ok, bgr = raw_sync_cap.read()
                        if ok:
                            rgb = cv2.cvtColor(cv2.resize(bgr, (args.width, args.height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                            streams["gt_4cam"].append(rgb)

                if (k + 1) % 20 == 0 or k == args.num_frames - 1:
                    print(f"  [{tag} {k+1:3d}/{args.num_frames}] t={ef['t']:.2f}s z={ez:.1f}m actors={len(active_objs)}", flush=True)

            sub_dir = os.path.join(args.out_dir, tag)
            os.makedirs(sub_dir, exist_ok=True)
            if args.skip_opengl_raw:
                # Batch fast bake mode: skip redundant opengl_raw.mp4 & audit JPG
                for key in ("basecolor", "depth", "normal", "metallic", "roughness"):
                    write_rgb_mp4(streams[key], os.path.join(sub_dir, f"{key}.mp4"), fps=args.fps, crf=14)
            else:
                print("[GBuffer-Export] Pass 2: Rendering clean standalone lit opengl_raw.mp4...", flush=True)
                streams["opengl_raw"] = render_lit_opengl_pass(
                    scene=scene,
                    asset_dir=asset_dir,
                    hd_meta=hd_meta,
                    frame_records=frame_records,
                    out_w=args.width,
                    out_h=args.height,
                    dt_out=dt_out,
                    steer_ratio=steer_ratio,
                    include_jiaoda_props=include_jiaoda_props,
                )
                for key in ("basecolor", "depth", "normal", "metallic", "roughness", "opengl_raw"):
                    write_rgb_mp4(streams[key], os.path.join(sub_dir, f"{key}.mp4"), fps=args.fps, crf=14)
                if streams["gt_4cam"]:
                    write_rgb_mp4(streams["gt_4cam"], os.path.join(sub_dir, "real_4cam_gt.mp4"), fps=args.fps, crf=16)

            bake_meta_path = os.path.join(sub_dir, "bake_meta.json")
            with open(bake_meta_path, "w", encoding="utf-8") as f:
                json.dump({
                    "width": args.width,
                    "height": args.height,
                    "fps": args.fps,
                    "num_frames": args.num_frames,
                    "start_sec": round(start_sec, 4),
                    "clip_path": clip_path,
                    "scene_json": os.path.abspath(args.scene_json),
                    "hd_meta": os.path.abspath(args.hd_meta) if os.path.exists(args.hd_meta) else "",
                    "clean_static_bake": args.clean_static_bake,
                    "hide_trees": args.hide_trees,
                    "fov_override": args.fov_override,
                    "near": 0.45,
                    "far": 260.0,
                    "frames": bake_frames_meta,
                }, f, indent=2)
            if args.clean_static_bake:
                np.save(os.path.join(sub_dir, "depth_m.npy"), np.stack(depth_m_list, axis=0))
                np.save(os.path.join(sub_dir, "hero_mask.npy"), np.stack(hero_mask_list, axis=0))

            if not args.skip_opengl_raw:
                audit_rows = []
                sample_indices = [0, args.num_frames // 3, (2 * args.num_frames) // 3, args.num_frames - 1]
                for si in sample_indices:
                    row = np.hstack([
                        label_panel(streams["opengl_raw"][si], f"3D Chase Raw (f={si})"),
                        label_panel(streams["basecolor"][si], "G-Buf: BaseColor"),
                        label_panel(streams["depth"][si], "G-Buf: Depth"),
                        label_panel(streams["normal"][si], f"G-Buf: Normal ({args.normal_mode})"),
                        label_panel(streams["metallic"][si], "G-Buf: Metallic"),
                        label_panel(streams["roughness"][si], "G-Buf: Roughness"),
                    ])
                    audit_rows.append(row)
                audit_jpg = os.path.join(sub_dir, "gbuffer_audit.jpg")
                cv2.imwrite(audit_jpg, cv2.cvtColor(np.vstack(audit_rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
                print(f"[GBUFFER_EXPORT_OK] {sub_dir} in {time.time()-t0:.1f}s | audit -> {audit_jpg}", flush=True)
            else:
                print(f"[GBUFFER_EXPORT_OK] {sub_dir} in {time.time()-t0:.1f}s (fast batch)", flush=True)
    finally:
        if clip is not None:
            clip.close()
        if raw_sync_cap is not None:
            raw_sync_cap.release()
        renderer.release()
    print(f"[GBUFFER_BATCH_DONE] {len(batch_tags)} pass(es) in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
